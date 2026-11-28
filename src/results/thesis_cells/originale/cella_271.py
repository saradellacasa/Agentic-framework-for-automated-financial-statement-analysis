
# ============================================================
# 4.4.3 VISUAL RETRIEVAL - QUANTITATIVE METRICS
# ============================================================

import json
import numpy as np
import pandas as pd
from IPython.display import display

df_visual_eval = pd.read_csv(
    VISUAL_BENCHMARK_PATH,
    encoding="utf-8-sig"
).fillna("")

results = load_visual_results(VISUAL_RESULTS_PATH)

def visual_ranking_metrics(ranking, relevant_pages, target_years):

    relevant = {
        (int(year), int(page))
        for year, pages in relevant_pages.items()
        for page in pages
    }

    retrieved = [
        (int(year), int(page))
        for year, page in ranking
    ]

    def hit_at(k):
        return float(
            any(page in relevant for page in retrieved[:k])
        )

    def mrr_at(k):
        for rank, page in enumerate(retrieved[:k], 1):
            if page in relevant:
                return 1.0 / rank
        return 0.0

    def ndcg_at(k):

        hits = [
            int(page in relevant)
            for page in retrieved[:k]
        ]

        dcg = sum(
            hit / np.log2(rank + 1)
            for rank, hit in enumerate(hits, 1)
        )

        ideal_count = min(len(relevant), k)

        idcg = sum(
            1.0 / np.log2(rank + 1)
            for rank in range(1, ideal_count + 1)
        )

        return dcg / idcg if idcg else 0.0

    retrieved_set = set(retrieved[:5])

    relevant_years_covered = [
        any(
            (int(year), int(page)) in retrieved_set
            for page in relevant_pages.get(str(year), [])
        )
        for year in target_years
    ]

    return {
        "Hit@1": hit_at(1),
        "Hit@5": hit_at(5),
        "MRR@5": mrr_at(5),
        "nDCG@5": ndcg_at(5),
        "Year Evidence Coverage@5": float(
            np.mean(relevant_years_covered)
        ),
        "Complete Visual Evidence@5": float(
            all(relevant_years_covered)
        )
    }


metric_rows = []
skipped = []

for _, row in df_visual_eval.iterrows():

    case_id = str(row["id"])
    status = str(row["annotation_status"]).upper()

    if status != "VERIFIED":
        skipped.append(case_id)
        continue

    qrels = json.loads(row["relevant_pages"])
    years = json.loads(row["target_years"])

    if not qrels or set(map(int, qrels)) != set(map(int, years)):
        raise ValueError(f"Invalid relevant pages for {case_id}")

    relevant_keys = {
        (int(year), int(page))
        for year, pages in qrels.items()
        for page in pages
    }

    if not relevant_keys:
        raise ValueError(f"No relevant pages for {case_id}")

    # Every reference page must exist in the active Visual KB
    if not relevant_keys.issubset(kb_keys):
        raise ValueError(
            f"Reference pages absent from Visual KB: "
            f"{case_id}, {relevant_keys - kb_keys}"
        )

    result = results.get(case_id)

    if not result or result["status"] != "completed":
        raise ValueError(
            f"Missing successful retrieval result for {case_id}"
        )

    metrics = visual_ranking_metrics(
        result["retrieved_pages"],
        qrels,
        years
    )

    metric_rows.append({
        "id": case_id,
        "query_type": row["expected_route"],
        "execution_time_s": result["execution_time_s"],
        **metrics
    })

if not metric_rows:
    print(
        "No verified ground truth available yet. "
        "The retrieval results have been saved and can be "
        "evaluated after manual annotation."
    )
else:
    df_visual_metrics = pd.DataFrame(metric_rows)

    metric_cols = [
        "Hit@1", "Hit@5", "MRR@5", "nDCG@5",
        "Year Evidence Coverage@5",
        "Complete Visual Evidence@5"
    ]

    print("VISUAL RETRIEVAL PERFORMANCE")
    print("Evaluated questions:", len(df_visual_metrics))
    print("Pending annotations:", len(skipped))

    display(
        df_visual_metrics[metric_cols]
        .mean()
        .to_frame("Mean")
        .round(4)
    )

    print("\nANNUAL VS COMPARATIVE")
    display(
        df_visual_metrics
        .groupby("query_type")[metric_cols]
        .mean()
        .round(4)
    )

    df_visual_metrics.to_csv(
        VISUAL_EVAL_DIR / "visual_retrieval_metrics.csv",
        index=False
    )
