
# ============================================================
# 11.11 - HYBRID THRESHOLD CALIBRATION
# Fixed weights: 0.15 / 0.50 / 0.35
# ============================================================

import numpy as np
import pandas as pd
import ast

assert len(weight_retrieval_cache) == 24
assert len(weight_calibration_cases) == 24

THRESHOLD_VALUES = np.round(np.arange(0.20, 0.81, 0.05), 2)
POOL_K = 30
MAX_DOCS = 6

weights = FINAL_HYBRID_WEIGHTS

def normalize_scores(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return values
    lo, hi = values.min(), values.max()
    if np.isclose(lo, hi):
        return np.ones_like(values)
    return (values - lo) / (hi - lo)

def parse_pages(value):
    if isinstance(value, str):
        value = ast.literal_eval(value)
    return {
        int(year): set(map(int, pages))
        for year, pages in value.items()
    }

# Prepare ranking once for every query
threshold_pools = {}

for _, case in weight_calibration_cases.iterrows():
    cid = case["id"]
    years = list(map(int, case["target_years"]))
    docs = weight_retrieval_cache[cid]["docs"]

    ranked = []

    for doc in docs:
        if int(doc.get("year", -1)) not in years:
            continue

        d = doc.copy()
        d["calibrated_score"] = (
            weights["faiss_weight"] * float(d.get("faiss_score", 0))
            + weights["bm25_weight"] * float(d.get("bm25_score", 0))
            + weights["metadata_weight"] * float(d.get("metadata_score", 0))
        )
        ranked.append(d)

    ranked.sort(
        key=lambda d: d["calibrated_score"],
        reverse=True
    )

    pool = ranked[:POOL_K]
    scores = normalize_scores(
        [d["calibrated_score"] for d in pool]
    )

    for d, score in zip(pool, scores):
        d["hybrid_score_normalized"] = float(score)

    threshold_pools[cid] = pool

def select_at_threshold(cid, years, threshold):
    pool = threshold_pools[cid]

    selected = [
        dict(d, selection_reason="above_threshold")
        for d in pool
        if d["hybrid_score_normalized"] >= threshold
    ]

    represented = {int(d["year"]) for d in selected}
    fallbacks = []

    for year in years:
        if year not in represented:
            candidate = next(
                (d for d in pool if int(d["year"]) == year),
                None
            )
            if candidate is not None:
                fallbacks.append(
                    dict(candidate, selection_reason="temporal_fallback")
                )

    merged = {}
    for d in selected + fallbacks:
        key = (int(d["year"]), int(d["page"]))
        if (
            key not in merged
            or d["hybrid_score_normalized"]
            > merged[key]["hybrid_score_normalized"]
        ):
            merged[key] = d

    fallback_keys = {
        (int(d["year"]), int(d["page"]))
        for d in fallbacks
    }

    mandatory = [
        d for key, d in merged.items()
        if key in fallback_keys
    ]
    optional = [
        d for key, d in merged.items()
        if key not in fallback_keys
    ]

    optional.sort(
        key=lambda d: d["hybrid_score_normalized"],
        reverse=True
    )

    result = mandatory + optional[
        :max(0, MAX_DOCS - len(mandatory))
    ]

    return sorted(
        result,
        key=lambda d: d["hybrid_score_normalized"],
        reverse=True
    )

def evaluate_threshold_v13(threshold):
    records = []

    for _, case in weight_calibration_cases.iterrows():
        cid = case["id"]
        refs = parse_pages(case["relevant_pages"])
        years = list(map(int, case["target_years"]))

        selected = select_at_threshold(cid, years, threshold)
        selected_keys = {
            (int(d["year"]), int(d["page"]))
            for d in selected
        }

        hits = [
            any((year, page) in selected_keys for page in pages)
            for year, pages in refs.items()
        ]

        relevant_keys = {
            (year, page)
            for year, pages in refs.items()
            for page in pages
        }

        records.append({
            "coverage": float(np.mean(hits)),
            "complete": float(all(hits)),
            "comparison": len(refs) > 1,
            "precision": (
                len(selected_keys & relevant_keys) / len(selected_keys)
                if selected_keys else 0.0
            ),
            "n_selected": len(selected),
            "n_fallback": sum(
                d.get("selection_reason") == "temporal_fallback"
                for d in selected
            )
        })

    detail = pd.DataFrame(records)
    comp = detail[detail["comparison"]]

    result = {
        "threshold": float(threshold),
        "selected_coverage": detail["coverage"].mean(),
        "selected_complete": detail["complete"].mean(),
        "comparison_complete": (
            comp["complete"].mean() if len(comp) else np.nan
        ),
        "precision": detail["precision"].mean(),
        "avg_n_selected": detail["n_selected"].mean(),
        "avg_fallbacks": detail["n_fallback"].mean()
    }

    result["objective"] = (
        0.40 * result["selected_coverage"]
        + 0.30 * result["selected_complete"]
        + 0.15 * result["comparison_complete"]
        + 0.15 * result["precision"]
    )

    return result

df_threshold_results = pd.DataFrame([
    evaluate_threshold_v13(t)
    for t in THRESHOLD_VALUES
]).sort_values(
    ["objective", "selected_coverage",
     "selected_complete", "precision"],
    ascending=False
).reset_index(drop=True)

best_threshold = df_threshold_results.iloc[0]
threshold_plateau = df_threshold_results[
    df_threshold_results["objective"]
    >= best_threshold["objective"] - 0.01
].copy()

print("=" * 75)
print("THRESHOLD GRID SEARCH - OPERATIONAL WEIGHTS")
print("=" * 75)
display(df_threshold_results.round(4))

print("\nBEST THRESHOLD:", best_threshold["threshold"])
print("OBJECTIVE:", round(best_threshold["objective"], 4))

print("\nPLATEAU WITHIN 0.01:")
display(threshold_plateau.round(4))

df_threshold_results.to_csv(
    "threshold_calibration_operational_A.csv",
    index=False
)
