"""Textual retrieval (thesis 4.3, Tables 4.3 and 4.4): regeneration of the saved rankings.

Tables 4.3 and 4.4 are computed by the thesis cells over
retrieval_source_judgments_900_provisional.csv and
text_evidence_selection_results.csv. No cell of the original notebook creates
those two files. The procedure below is therefore a RECONSTRUCTION:
- Final Hybrid: retrieve_documents_smart_v2 with the operational weights,
  candidate_k=300, the target years of the question; first 5 distinct pages;
- BM25: retrieve_documents_bm25_years, same years; first 5 distinct pages;
- pool and selection: select_hybrid_evidence(candidate_k=300, same years).
It counts as a reproduction only where the regenerated pages equal the saved ones.
"""
from __future__ import annotations

import json
from pathlib import Path

from .. import provenance as prov
from .. import thesis_reference as T
from . import common

QRELS = "QRELS_60_CT_CORREZIONI_PDF_CONFERMATE.csv"
RANKING = "retrieval_source_judgments_900_provisional.csv"
SELECTION = "text_evidence_selection_results.csv"


def regenerate(session, qrels):
    """(rankings DataFrame in the format of the saved file, selection DataFrame)."""
    import pandas as pd
    weights = dict(session["FINAL_HYBRID_WEIGHTS"])
    smart, bm25 = session["retrieve_documents_smart_v2"], session["retrieve_documents_bm25_years"]
    select = session["select_hybrid_evidence"]
    ranking_rows, selection_rows = [], []
    with common.qwen_blocked(session):
        for _, row in qrels.iterrows():
            query, years = str(row["question"]), [int(y) for y in json.loads(row["target_years"])]
            runs = {"Final Hybrid": smart(query=query, k=600, candidate_k=300, target_years=years, **weights),
                    "BM25": bm25(query, k=300, target_years=years)}
            for system, documents in runs.items():
                if system == "BM25":
                    documents = [_with_metadata(session, d) for d in documents]
                for rank, (year, page) in enumerate(common.page_list(documents)[:5], 1):
                    ranking_rows.append({"evaluation": "TEXT", "system": system, "id": row["id"], "rank": rank,
                                         "retrieved_year": year, "retrieved_page": page, "source_preview": ""})
            pool, selected, _ = select(query=query, candidate_k=300, target_years=years)
            selection_rows.append({"id": row["id"],
                                   "pool_pages": json.dumps([list(p) for p in common.page_list(pool)]),
                                   "selected_pages": json.dumps([list(p) for p in common.page_list(selected)])})
    return pd.DataFrame(ranking_rows), pd.DataFrame(selection_rows)


def _with_metadata(session, document):
    """BM25 results carry the row index of the knowledge base when year and page are not included."""
    if "year" in document and "page" in document:
        return document
    row = session["df_kb"].iloc[int(document["doc_idx"])]
    return {"year": row["year"], "page": row["page"]}


def agreement(saved_ranking, new_ranking, saved_selection, new_selection):
    import pandas as pd
    rows = []

    def ranked(df, system, case):
        part = df[(df["system"] == system) & (df["id"] == case)].sort_values("rank")
        return list(zip(part["retrieved_year"].astype(int), part["retrieved_page"].astype(int)))

    def pairs(value):
        return {(int(y), int(p)) for y, p in json.loads(value)}

    old_sel = saved_selection.set_index("id")
    for _, r in new_selection.iterrows():
        case = r["id"]
        record = {"id": case}
        for system, name in (("BM25", "bm25"), ("Final Hybrid", "hybrid")):
            old, new = ranked(saved_ranking, system, case), ranked(new_ranking, system, case)
            record[f"{name}_top5_identico"] = old == new
            record[f"{name}_pagine_comuni"] = len(set(old) & set(new))
            record[f"{name}_salvato"], record[f"{name}_rigenerato"] = str(old), str(new)
        for column in ("pool_pages", "selected_pages"):
            if column in old_sel.columns:
                record[f"{column}_identico"] = pairs(old_sel.loc[case, column]) == pairs(r[column])
        rows.append(record)
    return pd.DataFrame(rows)


def independence(w, paths, qrels, reviewed_path):
    """Thesis 4.1: no exact normalised overlap between the 60 queries and the calibration sets (cell 253)."""
    import re
    import unicodedata
    import pandas as pd
    ns = {"re": re, "unicodedata": unicodedata, "pd": pd}
    common.cell_definitions(253, ["normalize_retrieval_question"], ns)
    cases_ns = {"pd": pd, "display": lambda *a, **k: None}
    common.run_cell(109, cases_ns)
    before = cases_ns["weight_calibration_cases"]["query"].tolist()
    common.run_cell(112, cases_ns)
    sets = {"calibrazione C01-C24": before + cases_ns["weight_calibration_cases"]["query"].tolist()}
    missing = []
    for label, path, column in (("validazione 30 domande riviste", reviewed_path, "query"),
                                ("calibrazione storica 12 domande", paths.tesi / "qrels_calibration_12_queries.csv",
                                 "query")):
        if path.is_file():
            w.input(path, label)
            sets[label] = pd.read_csv(path, encoding="utf-8-sig")[column].dropna().tolist()
        else:
            missing.append(label)
    benchmark = {ns["normalize_retrieval_question"](q) for q in qrels["question"]}
    rows = [{"insieme": label, "domande": len(set(values)),
             "in_comune": len(benchmark & {ns["normalize_retrieval_question"](q) for q in values})}
            for label, values in sets.items()]
    table = pd.DataFrame(rows)
    f = w.save_df(table, "indipendenza_benchmark_testuale.csv", "Domande in comune con i set di calibrazione")
    w.compare("domande del benchmark testuale uguali a quelle di calibrazione/validazione", 0,
              int(table["in_comune"].sum()) if not missing else None,
              "funzione della cella 253" + (f"; insiemi mancanti: {missing}" if missing else ""),
              origin=prov.RICALCOLATO)
    w.add("Indipendenza del benchmark testuale dai set di calibrazione (par. 4.1)",
          "ATTENZIONE" if missing or table["in_comune"].sum() else "GENERATO", [f.name], "par. 4.1",
          origin=prov.RICALCOLATO,
          note=f"non controllati (file mancanti): {', '.join(missing)}" if missing else "")
