# ============================================================
# 11.V2 - INDEPENDENT WEIGHT VALIDATION
# No grid search, no retrieval calls
# ============================================================

import pandas as pd

assert len(validation_retrieval_cache) == 30

VALIDATION_CONFIGS = {
    "A - Operational": (0.15, 0.50, 0.35),
    "B - Grid Search": (0.15, 0.25, 0.60)
}

# Save original calibration objects
_original_cache = weight_retrieval_cache
_original_cases = weight_calibration_cases

try:
    # Temporarily use independent validation data
    weight_retrieval_cache = validation_retrieval_cache
    weight_calibration_cases = validation_cases

    validation_results = []

    for name, weights in VALIDATION_CONFIGS.items():

        result = evaluate_weights(*weights)
        result["configuration"] = name

        # Same objective as the original grid search
        result["objective"] = (
            0.30 * result["year_hit@5"]
            + 0.25 * result["mrr"]
            + 0.20 * result["complete@5"]
            + 0.15 * result["comparison_complete@5"]
            + 0.10 * result["selected_complete"]
        )

        validation_results.append(result)

    df_validation_results = pd.DataFrame(
        validation_results
    ).set_index("configuration")

finally:
    # Restore original calibration objects
    weight_retrieval_cache = _original_cache
    weight_calibration_cases = _original_cases

metrics = [
    "year_hit@1",
    "year_hit@3",
    "year_hit@5",
    "year_hit@10",
    "mrr",
    "complete@5",
    "comparison_complete@5",
    "comparison_complete@10",
    "selected_coverage",
    "selected_complete",
    "objective"
]

print("=" * 75)
print("INDEPENDENT VALIDATION: 30 NEW QUESTIONS")
print("=" * 75)

display(
    df_validation_results[metrics].T.round(4)
)

difference = (
    df_validation_results.loc["B - Grid Search", metrics]
    - df_validation_results.loc["A - Operational", metrics]
)

print("\nDIFFERENCE: B MINUS A")
display(
    difference.to_frame("B - A").round(4)
)

df_validation_results.to_csv(
    "independent_weight_validation_results.csv"
)

print("\nOriginal calibration cache restored.")
print("Results saved.")
