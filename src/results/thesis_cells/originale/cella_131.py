# Historical threshold-selection summary; do not change production settings.
# Requires df_threshold_results from the immediately preceding experiment.
BEST_CALIBRATED_THRESHOLD = float(df_threshold_results.iloc[0]["threshold"])
operational_rows = df_threshold_results[
    df_threshold_results["threshold"].round(2) == FINAL_HYBRID_THRESHOLD
]
if len(operational_rows) != 1:
    raise ValueError("Selected operational threshold is absent from the calibration grid")
operational_objective = float(operational_rows.iloc[0]["objective"])
best_objective = float(df_threshold_results["objective"].max())
print("Final operational text retrieval weights:", FINAL_HYBRID_WEIGHTS)
print("Selected operational threshold:", FINAL_HYBRID_THRESHOLD)
print("Best threshold on the historical grid:", BEST_CALIBRATED_THRESHOLD)
print("Operational objective:", round(operational_objective, 4))
print("Best experimental objective:", round(best_objective, 4))
print("Objective gap:", round(best_objective - operational_objective, 4))
print("NOTE: Production configuration remains unchanged.")