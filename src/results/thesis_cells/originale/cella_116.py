
# ============================================================
# 11.9B - OPERATIONAL VS GRID SEARCH BEST
# ============================================================

configs = {
    "Operational": (0.15, 0.50, 0.35),
    "Grid Search Best": (0.15, 0.25, 0.60),
}

rows = []

for name, weights in configs.items():
    result = evaluate_weights(*weights)
    result["configuration"] = name
    rows.append(result)

comparison = pd.DataFrame(rows).set_index("configuration")

comparison["objective"] = (
    0.30 * comparison["year_hit@5"]
    + 0.25 * comparison["mrr"]
    + 0.20 * comparison["complete@5"]
    + 0.15 * comparison["comparison_complete@5"]
    + 0.10 * comparison["selected_complete"]
)

columns = [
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
    "objective",
]

display(comparison[columns].T.round(4))
