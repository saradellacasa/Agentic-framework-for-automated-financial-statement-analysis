"""Visual retrieval evaluation (thesis 4.4, Table 4.5).

Three files of TESI/evaluation, each with one role:
- visual_retrieval_benchmark_30_revisionato.csv      the 30 questions, route and target years;
- visual_retrieval_qrels_pdf_confirmed_targeted.csv  the relevant pages, confirmed on the PDFs;
- visual_retrieval_results_30.jsonl                  the saved rankings: for each question
                                                     the LAST line of the file is used.

The metric function is the one of original cell 271 (binary relevance, as in
thesis 4.4); the case hash of cell 270 proves that each saved ranking was
produced for the current text, years, weights and cut-off of its question.
When the pipeline is loaded, the 30 rankings are also generated again with the
same call as cell 270 and evaluated with the same ground truth.

A saved visual_retrieval_metrics.csv is never used to compute the table: it
comes from cell 271, which reads the relevant pages of the benchmark file.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .. import provenance as prov
from .. import thesis_reference as T
from . import common

BENCHMARK = "visual_retrieval_benchmark_30_revisionato.csv"
QRELS = "visual_retrieval_qrels_pdf_confirmed_targeted.csv"
RESULTS = "visual_retrieval_results_30.jsonl"
SAVED_METRICS = "visual_retrieval_metrics.csv"
HEADLINE = ["Hit@5", "MRR@5", "nDCG@5", "Complete Visual Evidence@5"]


class VisualInputError(RuntimeError):
    pass


def original_functions() -> dict:
    """The original metric function (271), hash and retrieval settings (270)."""
    import numpy as np
    ns = {"np": np, "json": json, "hashlib": hashlib}
    common.cell_definitions(271, ["visual_ranking_metrics"], ns)
    common.cell_definitions(270, ["VISUAL_TOP_K", "VISUAL_WEIGHTS", "visual_case_hash"], ns)
    return ns


def read_runs(path: Path):
    """All lines of the jsonl and, per question, the last one (as load_visual_results in cell 270)."""
    runs = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    latest, history = {}, {}
    for record in runs:
        key = str(record["id"])
        history.setdefault(key, []).append(str(record.get("status")))
        latest[key] = record
    return runs, latest, history


def _pages(value) -> set:
    data = json.loads(value) if isinstance(value, str) else value
    return {(int(y), int(p)) for y, pages in data.items() for p in pages}


def load_inputs(evaluation: Path):
    """Read and cross-check the three files. Raises VisualInputError if the table cannot be computed."""
    import pandas as pd
    missing = [n for n in (BENCHMARK, QRELS, RESULTS) if not (evaluation / n).is_file()]
    if missing:
        raise VisualInputError("file mancanti in TESI/evaluation: " + ", ".join(missing))
    bench = pd.read_csv(evaluation / BENCHMARK, encoding="utf-8-sig").fillna("")
    qrels = pd.read_csv(evaluation / QRELS, encoding="utf-8-sig").fillna("")
    for name, df in ((BENCHMARK, bench), (QRELS, qrels)):
        df["id"] = df["id"].astype(str)
        if len(df) != 30 or not df["id"].is_unique:
            raise VisualInputError(f"{name}: attese 30 domande con id unici, trovate {len(df)} righe")
    _, latest, history = read_runs(evaluation / RESULTS)
    if set(bench["id"]) != set(qrels["id"]):
        raise VisualInputError("benchmark e qrels non hanno gli stessi id: "
                               f"{sorted(set(bench['id']) ^ set(qrels['id']))}")
    absent = sorted(set(bench["id"]) - set(latest))
    if absent:
        raise VisualInputError(f"domande senza risultati nel jsonl: {absent}")
    failed = sorted(i for i in bench["id"] if latest[i].get("status") != "completed")
    if failed:
        raise VisualInputError(f"l'ultima esecuzione non è 'completed' per: {failed} (non si ripiega su una "
                               "esecuzione precedente)")
    return bench, qrels.set_index("id"), latest, history


def audit_inputs(bench, qrels, latest, history, fns):
    """One row per question with every consistency check; problems are reported, never repaired."""
    import pandas as pd
    rows = []
    for _, b in bench.iterrows():
        case = b["id"]
        q, run = qrels.loc[case], latest[case]
        years = {int(y) for y in json.loads(b["target_years"])}
        ranking = [(int(y), int(p)) for y, p in run["retrieved_pages"]]
        relevant = _pages(q["relevant_pages"])
        problems = []
        if "question" in qrels.columns and str(q["question"]).strip() != str(b["question"]).strip():
            problems.append("domanda diversa tra benchmark e qrels")
        if "target_years" in qrels.columns and {int(y) for y in json.loads(q["target_years"])} != years:
            problems.append("anni diversi tra benchmark e qrels")
        if "expected_route" in qrels.columns and str(q["expected_route"]) != str(b["expected_route"]):
            problems.append("percorso diverso tra benchmark e qrels")
        if str(run.get("question", b["question"])) != str(b["question"]):
            problems.append("il ranking salvato è di una domanda con testo diverso")
        hash_ok = run.get("case_hash") == fns["visual_case_hash"](b)
        if not hash_ok:
            problems.append("case_hash diverso: ranking prodotto con testo, anni, pesi o top-k diversi")
        if len(ranking) != len(set(ranking)):
            problems.append("pagine duplicate nel ranking")
        if len(ranking) > fns["VISUAL_TOP_K"]:
            problems.append("ranking più lungo di top-k")
        if any(y not in years for y, _ in ranking):
            problems.append("pagine di anni non richiesti nel ranking")
        if not relevant:
            problems.append("nessuna pagina rilevante nei qrels")
        if {y for y, _ in relevant} != years:
            problems.append("gli anni delle pagine rilevanti non coincidono con gli anni richiesti")
        if "annotation_status" in qrels.columns and str(q["annotation_status"]).upper() != "VERIFIED":
            problems.append(f"annotation_status nei qrels: {q['annotation_status']}")
        rows.append({"id": case, "esecuzioni_nel_file": len(history[case]),
                     "stati": " > ".join(history[case]), "case_hash_coerente": hash_ok,
                     "pagine_nel_ranking": len(ranking), "pagine_rilevanti": len(relevant),
                     "problemi": "; ".join(problems)})
    return pd.DataFrame(rows)


def per_question(bench, rankings: dict, relevant_pages: dict, fns):
    """Metrics of the original function for each question."""
    import pandas as pd
    rows = []
    for _, b in bench.iterrows():
        case = b["id"]
        pages = relevant_pages[case]
        pages = json.loads(pages) if isinstance(pages, str) else pages
        rows.append({"id": case, "query_type": b["expected_route"],
                     **fns["visual_ranking_metrics"](rankings[case], pages, json.loads(b["target_years"]))})
    return pd.DataFrame(rows)


def table_4_5(details):
    import pandas as pd
    overall = details[HEADLINE].mean().to_frame("Overall").T
    by = details.groupby("query_type")[HEADLINE].mean().rename(index={"AV": "Annual", "CV": "Comparison"})
    return pd.concat([overall, by])


def compare_table(w, table, details, origin, source, suffix=""):
    for scope, values in T.TABLE_4_5.items():
        for metric, value in zip(HEADLINE, values):
            observed = float(table.loc[scope, metric]) if scope in table.index else None
            # percentages are printed with two decimals (0.8667), MRR and nDCG with three
            w.compare(f"{metric} {scope}{suffix}", value, observed, source, origin=origin,
                      decimals=4 if metric in ("Hit@5", "Complete Visual Evidence@5") else 3)
    groups = {"Overall": details, "Annual": details[details["query_type"] == "AV"],
              "Comparison": details[details["query_type"] == "CV"]}
    for (scope, metric), (hits, total) in T.TABLE_4_5_COUNTS.items():
        group = groups[scope]
        w.compare(f"domande con {metric} {scope}{suffix} (su {total})", hits, int(group[metric].sum()), source,
                  origin=origin)


def evaluate_saved(w, evaluation: Path):
    """Table 4.5 from the three files. Returns the context needed by the rerun, or None."""
    fns = original_functions()
    try:
        bench, qrels, latest, history = load_inputs(evaluation)
    except VisualInputError as exc:
        w.add("Tabella 4.5 - valutazione del retrieval visuale", "MANCANTE", thesis_ref="Tab. 4.5", note=str(exc))
        return None
    for name, role in ((BENCHMARK, "benchmark visuale"), (QRELS, "qrels visuali confermati sul PDF"),
                       (RESULTS, "ranking visuali salvati")):
        w.input(evaluation / name, role)
    audit = audit_inputs(bench, qrels, latest, history, fns)
    f_audit = w.save_df(audit, "controlli_coerenza_file_visuali.csv")
    bad = audit[audit["problemi"] != ""]
    rerun_ids = audit[audit["esecuzioni_nel_file"] > 1]["id"].tolist()
    w.add("Controlli di coerenza tra benchmark, qrels e ranking salvati", "ATTENZIONE" if len(bad) else "GENERATO",
          [f_audit.name], "Tab. 4.5", origin=prov.SU_SALVATI,
          note=(f"{len(bad)} domande con problemi: vedi il file. " if len(bad) else "nessun problema. ")
               + f"Domande eseguite più volte (si usa l'ultima): {rerun_ids or 'nessuna'}")
    rankings = {i: latest[i]["retrieved_pages"] for i in bench["id"]}
    details = per_question(bench, rankings, {i: qrels.loc[i, "relevant_pages"] for i in bench["id"]}, fns)
    w.save_df(details.round(4), "metriche_per_domanda.csv", "Retrieval visuale: metriche per domanda")
    table = table_4_5(details)
    w.save_df(table.round(4).reset_index().rename(columns={"index": "Query type"}), "tabella_4_5.csv",
              "Tabella 4.5 (ranking salvati, qrels confermati sul PDF)")
    source = f"{QRELS} + ultima esecuzione per domanda di {RESULTS}"
    routes = bench["expected_route"].value_counts()
    for route, n in (("AV", 15), ("CV", 15)):
        w.compare(f"domande del benchmark visuale {route} (Tab. 4.1)", n, int(routes.get(route, 0)), BENCHMARK,
                  origin=prov.SU_SALVATI)
    compare_table(w, table, details, prov.SU_SALVATI, source)
    w.add("Tabella 4.5 ricalcolata: ranking salvati valutati sui qrels confermati sul PDF (funzione della cella 271)",
          "ATTENZIONE" if len(bad) else "GENERATO",
          ["tabella_4_5.csv", "metriche_per_domanda.csv"], "Tab. 4.5", source=source, origin=prov.SU_SALVATI)
    try:
        _diagnostics(w, evaluation, bench, rankings, details, table, fns)
    except Exception as exc:     # diagnostics only: the table above does not depend on them
        w.add("Diagnostica facoltativa della Tabella 4.5", "MANCANTE", note=f"errore: {type(exc).__name__}: {exc}")
    return {"fns": fns, "bench": bench, "qrels": qrels, "latest": latest}


def _diagnostics(w, evaluation, bench, rankings, details, table, fns):
    """What the other files would give. Shown only to explain differences: never used for the table."""
    import pandas as pd
    if "relevant_pages" in bench.columns and bench["relevant_pages"].astype(str).str.strip().ne("").all():
        other = per_question(bench, rankings, dict(zip(bench["id"], bench["relevant_pages"])), fns)
        both = table_4_5(other).join(table, lsuffix=" (pagine del benchmark)", rsuffix=" (qrels)")
        w.save_df(both.round(4).reset_index().rename(columns={"index": "Query type"}),
                  "diagnostica_pagine_del_benchmark_non_usata.csv")
        changed = int(((other[HEADLINE] - details[HEADLINE]).abs() > 1e-9).any(axis=1).sum())
        w.add("Diagnostica (non usata): le stesse classifiche con le pagine rilevanti del file di benchmark",
              "GENERATO", ["diagnostica_pagine_del_benchmark_non_usata.csv"], origin=prov.SU_SALVATI,
              note=f"{changed} domande cambiano rispetto ai qrels confermati sul PDF")
    saved = evaluation / SAVED_METRICS
    if saved.is_file():
        w.input(saved, "metriche per domanda salvate (non usate)")
        old = pd.read_csv(saved)
        old["id"] = old["id"].astype(str)
        merged = details.merge(old, on="id", suffixes=("_ricalcolato", "_file_salvato"), how="outer")
        diff = 0
        for metric in HEADLINE:
            if metric in old.columns:
                diff += int(((merged[f"{metric}_ricalcolato"] - merged[f"{metric}_file_salvato"]).abs()
                             > 1e-6).sum())
        w.save_df(merged.round(4), "diagnostica_metriche_salvate_non_usate.csv")
        w.add(f"Diagnostica (non usata): confronto con {SAVED_METRICS}", "ATTENZIONE" if diff else "GENERATO",
              ["diagnostica_metriche_salvate_non_usate.csv"], source=str(saved), origin=prov.DRIVE,
              note=(f"il file salvato differisce in {diff} valori: è obsoleto o calcolato con altre annotazioni"
                    if diff else "coincide con il ricalcolo"))


def rerun(w, paths, session, context) -> None:
    """Generate the 30 rankings again with the loaded pipeline (same call as cell 270) and evaluate them."""
    import pandas as pd
    reason = common.missing_stage(session, "09_visual_retrieval")
    if reason or context is None:
        w.add("Ranking visuali rigenerati con la pipeline attuale", "PREDISPOSTO", thesis_ref="Tab. 4.5",
              note=reason or "mancano i file di valutazione")
        return
    fns, bench = context["fns"], context["bench"]
    retrieve = session["retrieve_visual_descriptions"]
    active = session["df_visual_kb_active"]
    rankings, rows = {}, []
    with common.qwen_blocked(session):
        for _, b in bench.iterrows():
            documents = retrieve(query=str(b["question"]), k=fns["VISUAL_TOP_K"], candidate_k=len(active),
                                 target_years=json.loads(b["target_years"]), **fns["VISUAL_WEIGHTS"])
            new = common.page_list(documents)[:fns["VISUAL_TOP_K"]]
            old = [(int(y), int(p)) for y, p in context["latest"][b["id"]]["retrieved_pages"]]
            rankings[b["id"]] = new
            rows.append({"id": b["id"], "top5_identico": new[:5] == old[:5], "top10_identico": new == old,
                         "pagine_top5_comuni": len(set(new[:5]) & set(old[:5])),
                         "salvato": str(old), "rigenerato": str(new)})
    diff = pd.DataFrame(rows)
    w.save_df(diff, "ranking_rigenerati_contro_salvati.csv")
    source = "retrieve_visual_descriptions di questa sessione (parametri della cella 270)"
    w.compare("pagine attive nella Visual KB usata per rigenerare i ranking", T.VISUAL_KB_ACTIVE, int(len(active)),
              source, origin=prov.RICALCOLATO)
    w.check("domande con Top 5 rigenerato identico a quello salvato (su 30)", 30,
            int(diff["top5_identico"].sum()), source, origin=prov.RICALCOLATO)
    w.check("domande con Top 10 rigenerato identico a quello salvato (su 30)", 30,
            int(diff["top10_identico"].sum()), source, origin=prov.RICALCOLATO)
    qrels = context["qrels"]
    in_kb = {(int(r["year"]), int(r["page"])) for _, r in active.iterrows()}
    outside = {i: sorted(_pages(qrels.loc[i, "relevant_pages"]) - in_kb) for i in bench["id"]}
    outside = {i: pages for i, pages in outside.items() if pages}
    w.check("domande con pagine rilevanti assenti dalla Visual KB attiva (controllo della cella 271)", 0,
            len(outside), source, origin=prov.RICALCOLATO)
    if outside:
        w.add("Pagine rilevanti dei qrels assenti dalla Visual KB attiva", "ATTENZIONE", origin=prov.RICALCOLATO,
              note=f"la cella originale 271 si fermerebbe: {outside}")
    details = per_question(bench, rankings, {i: qrels.loc[i, "relevant_pages"] for i in bench["id"]}, fns)
    table = table_4_5(details)
    w.save_df(details.round(4), "metriche_per_domanda_ranking_rigenerati.csv")
    w.save_df(table.round(4).reset_index().rename(columns={"index": "Query type"}),
              "tabella_4_5_ranking_rigenerati.csv", "Tabella 4.5 (ranking rigenerati)")
    compare_table(w, table, details, prov.RICALCOLATO, source, suffix=" [ranking rigenerati]")
    same = int(diff["top5_identico"].sum())
    w.add("Ranking visuali RIGENERATI con la pipeline attuale e valutati sugli stessi qrels",
          "GENERATO" if same == 30 else "ATTENZIONE",
          ["tabella_4_5_ranking_rigenerati.csv", "ranking_rigenerati_contro_salvati.csv"], "Tab. 4.5",
          source=source, origin=prov.RICALCOLATO, note=f"Top 5 identico per {same} domande su 30")


def plot(w, table, title, filename):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5))
    table.T.plot(kind="bar", ax=ax, rot=20, width=0.75)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Mean score")
    ax.set_title(title)
    w.save_fig(fig, filename)
