# Verbatim copy of the original thesis notebook (TESI_DELLACASA_METRICHE_FINALI), cell 250:
# 4.3.3 load saved rankings (no retrieval)
# Executed unchanged by src/results/phases_05_11.py on the saved evaluation files.
# Do not edit: the logic must stay identical to the thesis evaluation.


# ============================================================
# 4.3.3 TEXTUAL RETRIEVAL - LOAD SAVED RANKINGS
# BM25 vs Final Hybrid | Unified VERIFIED Ground Truth
# NO RETRIEVAL EXECUTION
# ============================================================

import numpy as np
import pandas as pd
from IPython.display import display

TOP_K = 5

# Rankings already loaded in the validation cell:
# ranktext -> saved BM25 and Final Hybrid results
# df_text_eval -> 60 validated questions

saved_rankings = ranktext.copy()

saved_rankings["rank"] = saved_rankings["rank"].astype(int)
saved_rankings = saved_rankings.sort_values(
    ["system", "id", "rank"]
)

text_retrieval_results = []

for _, row in df_text_eval.iterrows():

    qid = row["id"]

    for system in ["BM25", "Final Hybrid"]:

        subset = saved_rankings[
            (saved_rankings["id"] == qid) &
            (saved_rankings["system"] == system)
        ].sort_values("rank")

        if len(subset) != TOP_K:
            raise ValueError(
                f"{qid} - {system}: "
                f"attese {TOP_K} pagine, trovate {len(subset)}"
            )

        retrieved_pages = list(zip(
            subset["retrieved_year"].astype(int),
            subset["retrieved_page"].astype(int)
        ))

        if len(set(retrieved_pages)) != TOP_K:
            raise ValueError(
                f"{qid} - {system}: pagine duplicate nel ranking"
            )

        text_retrieval_results.append({
            "id": qid,
            "question": row["question"],
            "query_type": row["expected_route"],
            "system": system,
            "target_years": row["years_parsed"],
            "relevant_pages": row["qrels_parsed"],
            "retrieved_pages": retrieved_pages,
            "retrieval_time_s": np.nan
        })

df_text_retrieval_results = pd.DataFrame(
    text_retrieval_results
)

assert len(df_text_retrieval_results) == 120

print("SAVED TEXTUAL RETRIEVAL RESULTS LOADED")
print("Questions:", df_text_eval["id"].nunique())
print("System-query results:", len(df_text_retrieval_results))
print("Ground truth: UNIFIED VERIFIED")
print("Retrieval executed: NO")

display(
    df_text_retrieval_results[
        [
            "id",
            "system",
            "target_years",
            "relevant_pages",
            "retrieved_pages"
        ]
    ].head(12)
)

