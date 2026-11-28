
# ============================================================
# 11.V5 - MULTI-CONFIGURATION VALIDATION
# 5 candidate weighting schemes, 30 reviewed queries
# ============================================================

import pandas as pd

CONFIGURATIONS = {
    "A - Operational": (0.15, 0.50, 0.35),
    "B - Grid Best": (0.15, 0.25, 0.60),
    "C - Grid Rank 3": (0.15, 0.30, 0.55),
    "D - Grid Rank 5": (0.20, 0.30, 0.50),
    "E - Grid Rank 7": (0.10, 0.40, 0.50)
}

assert len(validation_retrieval_cache) == 30
assert len(reviewed) == 30

original_cache = weight_retrieval_cache
original_cases = weight_calibration_cases

try:
    weight_retrieval_cache = validation_retrieval_cache
    weight_calibration_cases = reviewed

    results = []

    for name, weights in CONFIGURATIONS.items():
        row = evaluate_weights(*weights)
        row["configuration"] = name

        # Same weighted objective used in the previous comparison
        row["objective"] = (
            0.30 * row["year_hit@5"]
            + 0.25 * row["mrr"]
            + 0.20 * row["complete@5"]
            + 0.15 * row["comparison_complete@5"]
            + 0.10 * row["selected_complete"]
        )

        results.append(row)

    df_validation_5 = (
        pd.DataFrame(results)
        .set_index("configuration")
        .sort_values("objective", ascending=False)
    )

finally:
    weight_retrieval_cache = original_cache
    weight_calibration_cases = original_cases

cols = [
    "faiss_weight",
    "bm25_weight",
    "metadata_weight",
    "year_hit@1",
    "year_hit@3",
    "year_hit@5",
    "mrr",
    "complete@5",
    "comparison_complete@5",
    "selected_complete",
    "objective"
]

print("VALIDATION OF 5 CANDIDATE CONFIGURATIONS")
display(df_validation_5[cols].round(4))

df_validation_5.to_csv(
    "validation_5_configurations.csv",
    index=True
)
