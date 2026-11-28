"""Response times on the NVIDIA L4 (thesis 5.3.1, Tables 5.1 and 5.2) from the raw records.

latency_records_L4.jsonl is the raw output of the latency profiler: one line per
executed question, with the timeline of the pipeline functions and of every Qwen
call. Tables, shares, correlations and the decomposition of the comparison
queries are recomputed here; the measurement is NOT run again (it needs an L4
and hours of Qwen). The reading rules are those of the analysis of 23 November
2026 (comparison_dual_read events; "structured" if a read_structured_* call is
inside; a page selection is "followed" if a reading comes before the next step).
"""
from __future__ import annotations

import io
import json
import re
import statistics as st
import zipfile
from pathlib import Path

from .. import provenance as prov
from .. import thesis_reference as T

RECORDS = "latency_records_L4.jsonl"
REPORTS = [2023, 2024, 2025]
CATEGORIES = ("AT", "AV", "CT", "CV")


def find_records(evaluation: Path):
    """The records written by the profiler on Drive, or a zip of its results folder."""
    for p in (evaluation / "latenza_L4" / RECORDS, evaluation / RECORDS):
        if p.is_file():
            return p
    zips = sorted(evaluation.glob("latenza_L4*.zip")) + sorted((evaluation / "latenza_L4").glob("*.zip"))
    return zips[-1] if zips else None


def load(path: Path) -> list:
    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.endswith(RECORDS))
            text = z.read(name).decode("utf-8")
    else:
        text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in io.StringIO(text) if line.strip()]


def target_years(question: str) -> list:
    """Replica of comparison_target_years on the question text."""
    years = {int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b", question)}
    intervals = re.findall(r"\bdal(?:l['’])?\s*((?:19|20)\d{2})\s+(?:al|fino\s+al)\s+((?:19|20)\d{2})\b",
                           question, flags=re.I) \
        + re.findall(r"\b((?:19|20)\d{2})\s*[-–]\s*((?:19|20)\d{2})\b", question)
    for a, b in intervals:
        if 0 < int(b) - int(a) <= 8:
            years.update(range(int(a), int(b) + 1))
    relative = re.search(r"\bultim[ie]\s+(due|tre|2|3)\s+(?:esercizi|anni|bilanci)\b", question, re.I)
    if relative:
        years.update(REPORTS[-{"due": 2, "tre": 3, "2": 2, "3": 3}[relative.group(1).lower()]:])
    return sorted(y for y in years if y in set(REPORTS) | {min(REPORTS) - 1})


def decompose(record: dict) -> dict:
    """Seconds of one comparison query by operation (the rows of Table 5.2)."""
    timeline = sorted(record["timeline"], key=lambda t: (t["start"], t["depth"]))
    qwen = [t for t in timeline if t["kind"] == "qwen"]
    steps = []
    for t in (t for t in timeline if t["kind"] == "fn"):
        name, a, b = t["name"], t["start"], t["start"] + t["dur"]
        inner = [q for q in qwen if a - 1e-6 <= q["start"] <= b + 1e-6]
        if name == "comparison_dual_read":
            kind = "Z" if not inner else ("V" if any(q["name"].startswith("read_structured") for q in inner)
                                          else "M")
            steps.append({"k": kind, "s": a, "d": t["dur"]})
        elif name == "comparison_retrieve_report":
            steps.append({"k": "R", "s": a, "d": t["dur"]})
        elif name == "comparison_candidate_pages" and steps and steps[-1]["k"] == "R":
            steps[-1]["d"] += t["dur"]
        elif name == "comparison_primary_statement_candidates":
            steps.append({"k": "P", "s": a, "d": t["dur"]})
        elif name == "comparison_sibling_page":
            steps.append({"k": "s", "s": a, "d": t["dur"]})
        elif name == "comparison_visual_evidence":
            steps.append({"k": "E", "s": a, "d": t["dur"]})
    for q in qwen:
        if q["name"].startswith("final_answer"):
            steps.append({"k": "A", "s": q["start"], "d": q["dur"]})
    steps.sort(key=lambda t: t["s"])
    followed, not_followed = [], []
    for i, step in enumerate(steps):
        if step["k"] != "R":
            continue
        j, read = i + 1, False
        while j < len(steps) and steps[j]["k"] in "VMZ":
            read = read or steps[j]["k"] in "VM"
            j += 1
        (followed if read else not_followed).append(step)
    total = lambda kind: sum(t["d"] for t in steps if t["k"] == kind)
    out = {"readings_structured": total("V"), "readings_without_match": total("M"),
           "selection_followed": sum(t["d"] for t in followed),
           "selection_not_followed": sum(t["d"] for t in not_followed),
           "final_answer": total("A")}
    out["visual_and_other"] = record["total_s"] - sum(out.values())
    out["n_structured"] = sum(t["k"] == "V" for t in steps)
    out["n_without_match"] = sum(t["k"] == "M" for t in steps)
    return out


def _same(runs, field):
    """None (not True) when the records do not carry the hash: no evidence either way."""
    values = [r.get(field) for r in runs]
    return None if any(v is None for v in values) else len(set(values)) == 1


def analyse(records: list) -> dict:
    import numpy as np
    import pandas as pd
    main = [r for r in records if r["repetition"] == 1 and r["condition"] == "warm" and not r.get("error")]
    rows = []
    for category in list(CATEGORIES) + ["Overall"]:
        group = [r for r in main if category in ("Overall", r["category"])]
        times = [r["total_s"] for r in group]
        rows.append({"categoria": category, "domande": len(group), "media_s": float(np.mean(times)),
                     "mediana_s": float(np.median(times)), "p95_s": float(np.percentile(times, 95)),
                     "chiamate_qwen_medie": float(np.mean([r["n_qwen_calls"] for r in group]))})
    table_51 = pd.DataFrame(rows)

    def share(component, category=None):
        group = [r for r in main if category in (None, r["category"])]
        return 100 * sum(r["component_s"].get(component, 0.0) for r in group) / sum(r["total_s"] for r in group)

    shares = {("qwen_inference", None): share("qwen_inference"), ("qwen_inference", "CT"): share("qwen_inference", "CT"),
              ("qwen_inference", "CV"): share("qwen_inference", "CV"), ("qwen_input_prep", None): share("qwen_input_prep"),
              ("text_retrieval", None): share("text_retrieval"), ("visual_retrieval", None): share("visual_retrieval"),
              ("classification", None): share("classification")}
    times = np.array([r["total_s"] for r in main])
    correlations = {}
    for key, field in (("tokens", "qwen_new_tokens"), ("calls", "n_qwen_calls")):
        correlations[key] = float(np.corrcoef(times, [r[field] for r in main])[0, 1])
    repeated = {}
    for r in records:
        if r["repetition"] >= 1 and not r.get("error"):
            repeated.setdefault(r["id"], []).append(r)
    repeats = []
    for case, runs in sorted(repeated.items()):
        if len(runs) > 1:
            values = [r["total_s"] for r in runs]
            repeats.append({"id": case, "esecuzioni": len(runs), "media_s": st.mean(values),
                            "cv_pct": 100 * st.stdev(values) / st.mean(values),
                            "stesse_chiamate": _same(runs, "call_sequence_sha1"),
                            "stessa_risposta": _same(runs, "answer_sha1")})
    comparisons = [r for r in main if r["category"] in ("CT", "CV")]
    parts = pd.DataFrame([{"id": r["id"], "totale": r["total_s"], "anni": len(target_years(r["query"])),
                           **decompose(r)} for r in comparisons])
    return {"main": main, "table_51": table_51, "shares": shares, "correlations": correlations,
            "repeats": pd.DataFrame(repeats), "parts": parts, "all": records}


def verify(w, paths) -> None:
    import pandas as pd
    path = find_records(Path(paths.evaluation))
    if path is None:
        w.add("Tabelle 5.1 e 5.2", "MANCANTE", thesis_ref="Tab. 5.1-5.2",
              note=f"{RECORDS} non trovato in TESI/evaluation/latenza_L4/ (né uno zip latenza_L4*.zip)")
        return
    w.input(path, "record grezzi della latenza su L4")
    result = analyse(load(path))
    source, origin = f"record grezzi {path.name}", prov.SU_SALVATI
    t51 = result["table_51"]
    f1 = w.save_df(t51.round(1), "tabella_5_1.csv", "Tabella 5.1 ricalcolata dai record grezzi")
    indexed = t51.set_index("categoria")
    for category, (n, mean, median, p95, calls) in T.TABLE_5_1.items():
        row = indexed.loc[category]
        w.compare(f"domande {category}", n, int(row["domande"]), source, origin=origin)
        for label, value, column in (("media", mean, "media_s"), ("mediana", median, "mediana_s"),
                                     ("P95", p95, "p95_s"), ("chiamate Qwen medie", calls, "chiamate_qwen_medie")):
            w.compare(f"{label} {category}", value, float(row[column]), source, origin=origin, decimals=1)
    for (component, category), value in T.LATENCY_SHARES.items():
        w.compare(f"quota {component} {category or 'totale'} (%)", value,
                  float(result["shares"][(component, category)]), source, origin=origin,
                  decimals=len(str(value).split(".")[1]))
    for key, value in T.LATENCY_CORRELATIONS.items():
        w.compare(f"correlazione di Pearson latenza-{key}", value, result["correlations"][key], source,
                  origin=origin, decimals=4)
    try:
        from scipy.stats import pearsonr
    except ImportError:
        pearsonr = None
    for key, field in (("tokens", "qwen_new_tokens"), ("calls", "n_qwen_calls")):
        p_value = None if pearsonr is None else float(pearsonr(
            [r["total_s"] for r in result["main"]], [r[field] for r in result["main"]])[1])
        w.compare(f"p < 0,001 per la correlazione latenza-{key}", True,
                  None if p_value is None else bool(p_value < 0.001), source, origin=origin)
    repeats = result["repeats"]
    f2 = w.save_df(repeats.round(3), "ripetibilita.csv", "Domande eseguite tre volte")
    w.compare("domande ripetute tre volte", T.LATENCY_REPEATS["queries"], int(len(repeats)), source, origin=origin)
    w.compare("coefficiente di variazione minimo (%)", T.LATENCY_REPEATS["cv_min"], float(repeats["cv_pct"].min()),
              source, origin=origin, decimals=2)
    w.compare("coefficiente di variazione massimo (%)", T.LATENCY_REPEATS["cv_max"], float(repeats["cv_pct"].max()),
              source, origin=origin, decimals=2)
    flags = list(repeats["stesse_chiamate"]) + list(repeats["stessa_risposta"])
    w.compare("ripetizioni con stesse chiamate e stessa risposta", True,
              None if not flags or any(v is None for v in flags) else bool(all(flags)), source, origin=origin)
    w.compare("esecuzioni misurate (senza quella di riscaldamento)", T.LATENCY_REPEATS["measured_runs"],
              int(sum(r["repetition"] >= 1 for r in result["all"])), source, origin=origin)

    parts = result["parts"]
    w.save_df(parts.round(2), "scomposizione_per_domanda.csv")
    means = parts.drop(columns=["id"]).mean()
    total = float(means["totale"])
    rows = [{"operazione": label, "media_s": float(means[key]), "quota_pct": 100 * float(means[key]) / total}
            for key, label in T.TABLE_5_2_LABELS.items()]
    rows.append({"operazione": "Total", "media_s": total, "quota_pct": 100.0})
    f3 = w.save_df(pd.DataFrame(rows).round(1), "tabella_5_2.csv", "Tabella 5.2 ricalcolata dai record grezzi")
    for key, (seconds, pct) in T.TABLE_5_2.items():
        observed = total if key == "totale" else float(means[key])
        label = "totale" if key == "totale" else T.TABLE_5_2_LABELS[key]
        w.compare(f"Tab. 5.2 secondi: {label}", seconds, observed, source, origin=origin, decimals=1)
        w.compare(f"Tab. 5.2 quota %: {label}", pct, 100 * observed / total, source, origin=origin, decimals=1)
    structured, without = int(parts["n_structured"].sum()), int(parts["n_without_match"].sum())
    facts = T.COMPARISON_READINGS
    for label, value, observed, decimals in (
            ("confronti analizzati", facts["queries"], len(parts), None),
            ("letture di pagina", facts["readings"], structured + without, None),
            ("letture con trascrizione strutturata", facts["structured"], structured, None),
            ("letture senza voce trovata", facts["without_match"], without, None),
            ("esercizi richiesti in totale", facts["years"], int(parts["anni"].sum()), None),
            ("letture per esercizio richiesto", facts["per_year"],
             (structured + without) / int(parts["anni"].sum()), 1),
            ("quota del tempo dei confronti spesa nelle letture (%, 'circa 92')", facts["reading_share"],
             100 * float(parts["readings_structured"].sum() + parts["readings_without_match"].sum())
             / float(parts["totale"].sum()), 0),
            ("durata media di una lettura strutturata (s)", facts["structured_s"],
             float(parts["readings_structured"].sum()) / structured, 1),
            ("durata media di una lettura senza voce (s)", facts["without_match_s"],
             float(parts["readings_without_match"].sum()) / without, 1)):
        w.compare(label, value, observed, source, origin=origin, decimals=decimals)
    w.add("Tabelle 5.1 e 5.2 ricalcolate dai record grezzi (misura su L4 NON rieseguita)", "GENERATO",
          [f1.name, f2.name, f3.name, "scomposizione_per_domanda.csv"], "Tab. 5.1-5.2", source=str(path),
          origin=origin)
