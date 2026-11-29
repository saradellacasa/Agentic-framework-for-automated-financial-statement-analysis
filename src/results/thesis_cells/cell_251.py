# Verbatim copy of the original thesis notebook (TESI_DELLACASA_METRICHE_FINALI), cell 251:
# 4.3.4 textual retrieval metrics (Tab. 4.3)
# Executed unchanged by src/results/phases_05_11.py on the saved evaluation files.
# Do not edit: the logic must stay identical to the thesis evaluation.


# ============================================================
# 4.3.4 TEXTUAL RETRIEVAL - METRICS
# BM25 vs Final Hybrid | Unified VERIFIED Ground Truth
# OFFLINE RE-EVALUATION - NO RETRIEVAL EXECUTION
# ============================================================

import numpy as np
import pandas as pd
from IPython.display import display


def evaluate_page_ranking(retrieved, qrels, k=5):
    """
    Evaluate page-level rankings against the unified ground truth.

    Each relevant page is identified by (year, page).

    Metrics:
    - Hit@1
    - Hit@5
    - MRR@5
    - nDCG@5
    - Recall@5
    - Year Coverage@5
    - Complete Evidence@5
    """

    relevant = {
        (int(year), int(page))
        for year, pages in qrels.items()
        for page in pages
    }

    ranking = retrieved[:k]

    hits = [
        int(page_key in relevant)
        for page_key in ranking
    ]

    # --------------------------------------------------------
    # Hit@1 and Hit@5
    # --------------------------------------------------------

    hit_at_1 = float(hits[0]) if hits else 0.0
    hit_at_k = float(any(hits))

    # --------------------------------------------------------
    # MRR@5
    # --------------------------------------------------------

    first_relevant_rank = next(
        (
            rank
            for rank, hit in enumerate(hits, start=1)
            if hit
        ),
        None
    )

    reciprocal_rank = (
        1.0 / first_relevant_rank
        if first_relevant_rank is not None
        else 0.0
    )

    # --------------------------------------------------------
    # nDCG@5
    # --------------------------------------------------------

    dcg = sum(
        hit / np.log2(rank + 1)
        for rank, hit in enumerate(hits, start=1)
    )

    ideal_hits = min(len(relevant), k)

    idcg = sum(
        1.0 / np.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )

    ndcg = dcg / idcg if idcg else 0.0

    # --------------------------------------------------------
    # Recall@5
    # --------------------------------------------------------

    retrieved_set = set(ranking)

    recall = (
        len(retrieved_set & relevant) / len(relevant)
        if relevant else 0.0
    )

    # --------------------------------------------------------
    # Year Coverage@5
    # At least one relevant page for each target year
    # --------------------------------------------------------

    year_hits = [
        any(
            (int(year), int(page)) in retrieved_set
            for page in pages
        )
        for year, pages in qrels.items()
    ]

    year_coverage = (
        float(np.mean(year_hits))
        if year_hits else 0.0
    )

    # --------------------------------------------------------
    # Complete Evidence@5
    # All target years represented by relevant pages
    # --------------------------------------------------------

    complete_evidence = float(
        all(year_hits) and bool(year_hits)
    )

    return {
        "Hit@1": hit_at_1,
        "Hit@5": hit_at_k,
        "MRR@5": reciprocal_rank,
        "nDCG@5": ndcg,
        "Recall@5": recall,
        "Year Coverage@5": year_coverage,
        "Complete Evidence@5": complete_evidence
    }


# ============================================================
# 1. COMPUTE METRICS FOR ALL SAVED RANKINGS
# ============================================================

metric_rows = []

for _, row in df_text_retrieval_results.iterrows():

    metrics = evaluate_page_ranking(
        retrieved=row["retrieved_pages"],
        qrels=row["relevant_pages"],
        k=TOP_K
    )

    metric_rows.append({
        "id": row["id"],
        "query_type": row["query_type"],
        "system": row["system"],
        **metrics
    })

df_text_retrieval_metrics = pd.DataFrame(metric_rows)

assert len(df_text_retrieval_metrics) == 120, (
    "Expected 120 system-query evaluations."
)

metric_columns = [
    "Hit@1",
    "Hit@5",
    "MRR@5",
    "nDCG@5",
    "Recall@5",
    "Year Coverage@5",
    "Complete Evidence@5"
]


# ============================================================
# 2. OVERALL PERFORMANCE
# ============================================================

df_text_retrieval_summary = (
    df_text_retrieval_metrics
    .groupby("system")[metric_columns]
    .mean()
    .reindex(["BM25", "Final Hybrid"])
)

print("OVERALL TEXTUAL RETRIEVAL PERFORMANCE")
display(df_text_retrieval_summary.round(4))


# ============================================================
# 3. PERFORMANCE BY QUERY TYPE (AT vs CT)
# ============================================================

df_text_retrieval_by_type = (
    df_text_retrieval_metrics
    .groupby(["query_type", "system"])[metric_columns]
    .mean()
)

print("\nPERFORMANCE BY QUERY TYPE")
display(df_text_retrieval_by_type.round(4))


# ============================================================
# 4. FINAL HYBRID MINUS BM25
# ============================================================

improvement = (
    df_text_retrieval_summary.loc[
        "Final Hybrid", metric_columns
    ]
    -
    df_text_retrieval_summary.loc[
        "BM25", metric_columns
    ]
)

print("\nFINAL HYBRID MINUS BM25")
display(
    improvement.to_frame("Absolute Difference").round(4)
)


# ============================================================
# 5. SAVE RESULTS TO GOOGLE DRIVE
# ============================================================

OUT.mkdir(parents=True, exist_ok=True)

df_text_retrieval_metrics.to_csv(
    OUT / "text_retrieval_metrics_by_question_verified.csv",
    index=False,
    encoding="utf-8-sig"
)

df_text_retrieval_summary.to_csv(
    OUT / "text_retrieval_metrics_summary_verified.csv",
    encoding="utf-8-sig"
)

df_text_retrieval_by_type.to_csv(
    OUT / "text_retrieval_metrics_by_type_verified.csv",
    encoding="utf-8-sig"
)

improvement.to_frame("Absolute Difference").to_csv(
    OUT / "text_retrieval_improvement_verified.csv",
    encoding="utf-8-sig"
)

print("\nMETRICS RECALCULATION COMPLETED")
print("Questions evaluated: 60")
print("System-query evaluations: 120")
print("Ground truth: UNIFIED VERIFIED")
print("Retrieval executed: NO")
print(f"Results saved to: {OUT}")

