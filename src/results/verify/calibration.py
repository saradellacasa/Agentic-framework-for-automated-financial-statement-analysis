"""Calibration of the hybrid retriever (thesis 3.4.3, Table 3.2).

The original cells are executed again, unchanged, on the knowledge base, indexes
and classifiers of the current session: grid search on C01-C24 (cell 115), A/B
and five-configuration validation on the 30 reviewed questions (cells 121, 123,
124) and the threshold calibration (cell 126). None of them uses Qwen.
The saved tables of the original run are kept next to them as HISTORICAL values.
Weights and threshold of the pipeline are never changed by these checks.
"""
from __future__ import annotations

import re
import sys
import types
from pathlib import Path

from .. import provenance as prov
from .. import thesis_reference as T
from . import common

REVIEWED_FILE = "retrieval_validation_30_reviewed.csv"
GRID_METRICS = ["year_hit@1", "year_hit@3", "year_hit@5", "year_hit@10", "mrr", "complete@5",
                "comparison_complete@5", "comparison_complete@10", "selected_coverage", "selected_complete",
                "min_family_hit@5", "macro_family_hit@5", "min_style_hit@5", "macro_style_hit@5", "objective"]
THRESHOLD_METRICS = ["selected_coverage", "selected_complete", "comparison_complete", "precision",
                     "avg_n_selected", "avg_fallbacks", "objective"]
CONFIG_METRICS = ["faiss_weight", "bm25_weight", "metadata_weight", "year_hit@1", "year_hit@3", "year_hit@5",
                  "mrr", "complete@5", "comparison_complete@5", "selected_complete", "objective"]


def reviewed_path(paths) -> Path:
    return paths.tesi / REVIEWED_FILE


def _stub_colab_files():
    """Cell 118 imports google.colab.files; it is never used, because the file is checked first."""
    from ..phases_05_11 import _stub_colab
    _stub_colab()
    try:
        from google.colab import files  # noqa: F401  on Colab the real module is left untouched
        return
    except ImportError:
        pass

    def refuse(*a, **k):
        raise RuntimeError("Nessun caricamento manuale durante la verifica")

    sys.modules["google.colab"].files = types.SimpleNamespace(upload=refuse, download=lambda *a, **k: None)


def _historical_table(name):
    from ..phases_05_11 import REFERENCE_DIR
    folder, file = name
    return REFERENCE_DIR / folder / f"tabella_{file}.csv"


def _save_comparison(w, table, filename, what, source):
    n_diff = int((~table["uguale"]).sum())
    w.save_df(table, filename, f"{what}: rieseguito contro storico")
    w.check(f"{what}: valori diversi dalla tabella storica (su {len(table)})", 0, n_diff, source,
            origin=prov.RICALCOLATO)
    return n_diff


def printed_rankings(text: str) -> dict:
    """{(case, configuration): [(year, page), ...]} printed by the original cell 129."""
    out, case, config = {}, None, None
    for line in text.splitlines():
        m = re.match(r"CASE: (C\d+)", line)
        if m:
            case = m.group(1)
            continue
        m = re.match(r"\s*([AB]) - (Operational|Grid)", line)
        if m:
            config = m.group(1)
            continue
        m = re.match(r"\d+\. Year=(\d+) \| Page=(\d+) ", line)
        if m and case:
            out.setdefault((case, config), []).append((int(m.group(1)), int(m.group(2))))
    return out


def historical_printed_rankings(project) -> dict:
    import json
    nb_path = Path(project) / "references" / "notebook_originale_tesi.ipynb"
    saved = Path(__file__).resolve().parents[3] / "results" / "notebook_originale" / "c129_top5_casi" / "output.txt"
    if saved.is_file():
        return printed_rankings(saved.read_text(encoding="utf-8"))
    if not nb_path.is_file():
        return {}
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    return printed_rankings("".join("".join(o.get("text", "")) for o in nb["cells"][129].get("outputs", [])))


def rank_table(cache, cases, configurations):
    """First rank of an annotated page, per question, year and configuration (same scoring as cell 115)."""
    import pandas as pd
    rows = []
    for case_id, data in cache.items():
        for name, (wf, wb, wm) in configurations.items():
            ranked = sorted(data["docs"], key=lambda d: wf * float(d.get("faiss_score", 0))
                            + wb * float(d.get("bm25_score", 0)) + wm * float(d.get("metadata_score", 0)),
                            reverse=True)
            for year in data["target_years"]:
                relevant = {int(p) for p in data["relevant_pages"].get(int(year), [])}
                rank = next((i for i, d in enumerate(ranked, 1)
                             if int(d["year"]) == int(year) and int(d["page"]) in relevant), None)
                rows.append({"id": case_id, "domanda": data["query"], "anno": int(year), "configurazione": name,
                             "primo_rank_rilevante": rank,
                             "top5": str(common.page_list(ranked[:5]))})
    return pd.DataFrame(rows)


def verify(w, paths, session, historical_keys) -> bool:
    """Returns True when grid search and threshold were executed again."""
    from ..phases_05_11 import copy_reference
    for key in historical_keys:
        copy_reference(w, key, "par. 3.4.3, Tab. 3.2")
    reason = common.missing_stage(session, "07_hybrid_retrieval")
    if reason:
        w.add("Riesecuzione di grid search, validazione e soglia", "PREDISPOSTO", note=reason)
        _historical_only(w)
        return False
    with common.qwen_blocked(session):
        _rerun(w, paths, session)
    return True


def _historical_only(w, include_threshold=True):
    """No new run: the thesis values are only matched with the saved outputs, which proves nothing new."""
    import csv

    def rows(name):
        with open(_historical_table(name), newline="", encoding="utf-8") as f:
            return list(csv.reader(f))

    table = rows(("c124_tabella_3_2", "configurazioni"))
    objective = table[0].index("objective")
    saved = {r[0][0]: common.to_float(r[objective]) for r in table[1:] if r[0][:1] in "ABCDE" and r[objective]}
    for config, *_, value in T.TABLE_3_2:
        w.compare(f"Tab. 3.2 obiettivo configurazione {config}", value, saved.get(config),
                  "output salvato della cella 124", decimals=4, origin=prov.NOTEBOOK)
    if not include_threshold:
        return
    soglie = rows(("c126_soglia", "soglie"))
    t_col, o_col = soglie[0].index("threshold"), soglie[0].index("objective")
    for threshold, value in (T.THRESHOLD_BEST, T.THRESHOLD_FINAL):
        old = next((float(r[o_col]) for r in soglie[1:] if abs(float(r[t_col]) - threshold) < 1e-9), None)
        w.compare(f"obiettivo con soglia {threshold:.2f}", value, old, "output salvato della cella 126",
                  decimals=4, origin=prov.NOTEBOOK)


def _rerun(w, paths, session):
    import pandas as pd
    ns = common.isolated_namespace(session)
    folder = w.path("calibrazione_rieseguita/.keep").parent
    log = []

    def execute(number, replacements=None):
        try:
            log.append(f"\n########## cella originale {number}\n" + common.run_cell(number, ns, replacements))
        finally:   # the output of the cells already run is kept even if one of them fails
            (folder / "output_celle_originali.txt").write_text("\n".join(log), encoding="utf-8")

    with common.working_directory(folder):
        for number in (109, 110, 111, 112, 113, 115, 116, 126, 129, 131):
            execute(number)
    source = "celle originali rieseguite sulla KB e sui classificatori di questa sessione"

    # ---------------------------------------------------------------- grid search
    grid, cases = ns["df_weight_grid"], ns["weight_calibration_cases"]
    f_grid = w.save_df(grid.round(4), "calibrazione_rieseguita/grid_search_120_combinazioni.csv")
    w.compare("combinazioni della grid search", T.GRID_COMBINATIONS, int(len(grid)), source, origin=prov.RICALCOLATO)
    w.compare("domande di calibrazione", T.GRID_QUERIES, int(len(cases)), source, origin=prov.RICALCOLATO)
    best = grid.iloc[0]
    best_weights = "/".join(f"{best[c]:.2f}" for c in ("faiss_weight", "bm25_weight", "metadata_weight"))
    w.compare("pesi migliori della grid search (FAISS/BM25/metadati)", T.GRID_BEST_WEIGHTS, best_weights, source,
              origin=prov.RICALCOLATO)
    table = common.compare_tables(_historical_table(("c115_grid_search", "top15")), grid,
                                  ["faiss_weight", "bm25_weight", "metadata_weight"], GRID_METRICS)
    _save_comparison(w, table, "calibrazione_rieseguita/confronto_grid_search_top15.csv", "grid search, prime 15",
                     source)
    old = pd.read_csv(_historical_table(("c115_grid_search", "top15")))
    keys = ["faiss_weight", "bm25_weight", "metadata_weight"]
    same_place = (old[keys].round(2).to_numpy() == grid.head(len(old))[keys].round(2).to_numpy()).all(axis=1)
    w.check("grid search: configurazioni nella stessa posizione tra le prime 15", len(old), int(same_place.sum()),
            source, origin=prov.RICALCOLATO)

    configurations = {"A": tuple(ns["FINAL_HYBRID_WEIGHTS"][k] for k in
                                 ("faiss_weight", "bm25_weight", "metadata_weight")),
                      "migliore_griglia": (float(best["faiss_weight"]), float(best["bm25_weight"]),
                                           float(best["metadata_weight"]))}
    w.save_df(rank_table(ns["weight_retrieval_cache"], cases, configurations),
              "calibrazione_rieseguita/ranking_per_domanda_C01_C24.csv")
    old_top5 = historical_printed_rankings(paths.project)
    if old_top5:
        new_top5 = printed_rankings("\n".join(log))
        rows = [{"domanda": c, "configurazione": cfg, "storico": str(v), "rieseguito": str(new_top5.get((c, cfg))),
                 "uguale": new_top5.get((c, cfg)) == v} for (c, cfg), v in sorted(old_top5.items())]
        w.save_df(pd.DataFrame(rows), "calibrazione_rieseguita/confronto_top5_stampati_cella_129.csv")
        w.check("Top 5 stampati nel notebook originale riottenuti identici", len(rows),
                int(sum(r["uguale"] for r in rows)), source, origin=prov.RICALCOLATO)

    # ---------------------------------------------------------------- threshold
    thresholds = ns["df_threshold_results"]
    w.save_df(thresholds.round(4), "calibrazione_rieseguita/soglie_13_valori.csv", "Soglia: 13 valori rieseguiti")
    table = common.compare_tables(_historical_table(("c126_soglia", "soglie")), thresholds, ["threshold"],
                                  THRESHOLD_METRICS)
    _save_comparison(w, table, "calibrazione_rieseguita/confronto_soglie.csv", "calibrazione della soglia", source)
    at = thresholds.set_index(thresholds["threshold"].round(2))
    w.compare("valori di soglia provati", T.THRESHOLD_VALUES, int(len(thresholds)), source, origin=prov.RICALCOLATO)
    w.compare("soglia con obiettivo più alto", T.THRESHOLD_BEST[0], float(thresholds.iloc[0]["threshold"]), source,
              origin=prov.RICALCOLATO, decimals=2)
    for threshold, value in (T.THRESHOLD_BEST, T.THRESHOLD_FINAL):
        w.compare(f"obiettivo con soglia {threshold:.2f}", value, float(at.loc[threshold, "objective"]), source,
                  origin=prov.RICALCOLATO, decimals=4)
    same = all(abs(float(at.loc[0.40, c]) - float(at.loc[0.45, c])) < 1e-12
               for c in ("selected_coverage", "selected_complete"))
    w.compare("copertura e completezza identiche tra soglia 0.40 e 0.45", True, bool(same), source,
              origin=prov.RICALCOLATO)

    bonus = [abs(float(d.get("scope_bonus", 0))) > 0 for data in ns["weight_retrieval_cache"].values()
             for d in data["docs"]]
    w.add("Calibrazione e retrieval operativo non usano lo stesso punteggio", "ATTENZIONE", thesis_ref="par. 3.4.3",
          origin=prov.RICALCOLATO,
          note=("le celle di calibrazione sommano solo FAISS, BM25 e metadati; il retrieval operativo aggiunge il "
                f"bonus di perimetro contabile (non nullo nel {100 * sum(bonus) / max(len(bonus), 1):.1f}% dei "
                "candidati in cache). È il comportamento del notebook originale: non è stato modificato"))
    done = ["calibrazione_rieseguita/" + Path(f_grid).name, "calibrazione_rieseguita/soglie_13_valori.csv",
            "calibrazione_rieseguita/confronto_grid_search_top15.csv", "calibrazione_rieseguita/confronto_soglie.csv"]
    w.add("Grid search e calibrazione della soglia RIESEGUITE (celle originali 109-116, 126, 129, 131)", "GENERATO",
          done, "par. 3.4.3", source=source, origin=prov.RICALCOLATO)

    # ---------------------------------------------------------------- validation on the 30 reviewed questions
    path = reviewed_path(paths)
    if not path.is_file():
        w.add("Validazione A/B e Tabella 3.2 (30 domande riviste)", "MANCANTE", thesis_ref="Tab. 3.2",
              note=f"{path} non trovato: la validazione non è stata rieseguita; restano solo gli output storici")
        _historical_only(w, include_threshold=False)     # the threshold has just been executed again
    else:
        w.input(path, "30 domande di validazione riviste a mano")
        _stub_colab_files()
        with common.working_directory(folder):
            execute(118, {"/content/drive/MyDrive/TESI": str(paths.tesi)})
            for number in (119, 121):
                execute(number)
            first_ab = ns["df_validation_results"].copy()
            for number in (123, 124):
                execute(number)
        ab = first_ab.drop(columns=[c for c in first_ab.columns if first_ab[c].dtype == object]).T
        ab.index.name = "configuration"
        ab = ab.reset_index()
        table = common.compare_tables(_historical_table(("c121_validazione_ab", "metriche")), ab,
                                      ["configuration"], ["A - Operational", "B - Grid Search"])
        _save_comparison(w, table, "calibrazione_rieseguita/confronto_validazione_ab.csv", "validazione A/B", source)
        five = ns["df_validation_5"].reset_index()
        w.save_df(five[["configuration"] + CONFIG_METRICS].round(4),
                  "calibrazione_rieseguita/tabella_3_2_rieseguita.csv", "Tabella 3.2 rieseguita")
        table = common.compare_tables(_historical_table(("c124_tabella_3_2", "configurazioni")),
                                      five.rename(columns={"configuration": ""}), [""], CONFIG_METRICS)
        _save_comparison(w, table, "calibrazione_rieseguita/confronto_tabella_3_2.csv", "cinque configurazioni",
                         source)
        by_letter = {str(r["configuration"])[0]: r for _, r in five.iterrows()}
        for config, *_, value in T.TABLE_3_2:
            w.compare(f"Tab. 3.2 obiettivo configurazione {config}", value, float(by_letter[config]["objective"]),
                      source, origin=prov.RICALCOLATO, decimals=4)
        order = "".join(str(c)[0] for c in five["configuration"])
        w.compare("ordine delle configurazioni in Tab. 3.2", "".join(r[0] for r in T.TABLE_3_2), order, source,
                  origin=prov.RICALCOLATO)
        top = five.iloc[0]
        chosen = all(abs(float(top[k]) - float(session["FINAL_HYBRID_WEIGHTS"][k])) < 1e-9 for k in T.TEXT_WEIGHTS)
        w.compare("la migliore configurazione sulla validazione coincide con i pesi operativi", True, bool(chosen),
                  source, origin=prov.RICALCOLATO)
        w.add("Validazione A/B e Tabella 3.2 RIESEGUITE (celle originali 118-124)", "GENERATO",
              ["calibrazione_rieseguita/tabella_3_2_rieseguita.csv",
               "calibrazione_rieseguita/confronto_tabella_3_2.csv",
               "calibrazione_rieseguita/confronto_validazione_ab.csv"], "Tab. 3.2", source=str(path),
              origin=prov.RICALCOLATO, note="le annotazioni delle pagine sono quelle del file rivisto a mano")
