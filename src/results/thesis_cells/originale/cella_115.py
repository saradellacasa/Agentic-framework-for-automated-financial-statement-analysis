# ============================================================
# 11.9 GRID SEARCH HYBRID WEIGHTS
# ============================================================

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIG
# ============================================================

POOL_K = 30
MAX_DOCS = 6
FIXED_THRESHOLD = 0.40

WEIGHT_VALUES = np.arange(0.10, 0.81, 0.05)


# ============================================================
# 2. HELPERS
# ============================================================

def relevant_page(doc, relevant_pages):
    year = int(doc.get("year", -1))
    page = int(doc.get("page", -1))

    return (
        year in relevant_pages
        and page in relevant_pages[year]
    )


def best_rank_for_year(scored_docs, year, relevant_pages):

    valid_pages = set(
        int(p)
        for p in relevant_pages.get(year, [])
    )

    for rank, doc in enumerate(scored_docs, start=1):

        if (
            int(doc.get("year", -1)) == int(year)
            and int(doc.get("page", -1)) in valid_pages
        ):
            return rank

    return None


def normalize_pool(pool):

    if not pool:
        return []

    scores = np.array(
        [d["calibrated_score"] for d in pool],
        dtype=float
    )

    if np.isclose(scores.max(), scores.min()):
        norm = np.ones_like(scores)

    else:
        norm = (
            scores - scores.min()
        ) / (
            scores.max() - scores.min()
        )

    out = []

    for doc, score in zip(pool, norm):
        d = doc.copy()
        d["normalized_score"] = float(score)
        out.append(d)

    return out


# ============================================================
# 3. EVALUATE ONE WEIGHT CONFIGURATION
# ============================================================

def evaluate_weights(
    faiss_weight,
    bm25_weight,
    metadata_weight
):

    rows = []

    for test_id, data in weight_retrieval_cache.items():

        target_years = [
            int(y)
            for y in data["target_years"]
        ]

        relevant_pages = data["relevant_pages"]

        # ----------------------------------------------------
        # score candidate
        # ----------------------------------------------------

        scored_docs = []

        for doc in data["docs"]:

            d = doc.copy()

            d["calibrated_score"] = (
                faiss_weight
                * float(doc.get("faiss_score", 0))
                +
                bm25_weight
                * float(doc.get("bm25_score", 0))
                +
                metadata_weight
                * float(doc.get("metadata_score", 0))
            )

            scored_docs.append(d)

        scored_docs.sort(
            key=lambda d: d["calibrated_score"],
            reverse=True
        )

        # ====================================================
        # A. RANKING QUALITY
        # ====================================================

        ranks_by_year = {
            year:
                best_rank_for_year(
                    scored_docs,
                    year,
                    relevant_pages
                )
            for year in target_years
        }

        valid_ranks = [
            r for r in ranks_by_year.values()
            if r is not None
        ]

        year_hit_1 = np.mean([
            r is not None and r <= 1
            for r in ranks_by_year.values()
        ])

        year_hit_3 = np.mean([
            r is not None and r <= 3
            for r in ranks_by_year.values()
        ])

        year_hit_5 = np.mean([
            r is not None and r <= 5
            for r in ranks_by_year.values()
        ])

        year_hit_10 = np.mean([
            r is not None and r <= 10
            for r in ranks_by_year.values()
        ])

        year_mrr = np.mean([
            1 / r if r is not None else 0
            for r in ranks_by_year.values()
        ])

        complete_1 = all(
            r is not None and r <= 1
            for r in ranks_by_year.values()
        )

        complete_3 = all(
            r is not None and r <= 3
            for r in ranks_by_year.values()
        )

        complete_5 = all(
            r is not None and r <= 5
            for r in ranks_by_year.values()
        )

        complete_10 = all(
            r is not None and r <= 10
            for r in ranks_by_year.values()
        )

        # ====================================================
        # B. OPERATIONAL EVIDENCE SELECTION
        # Top30 -> normalize -> threshold
        # -> fallback one source/year if missing
        # -> max 6
        # ====================================================

        pool = normalize_pool(
            scored_docs[:POOL_K]
        )

        selected = [
            d.copy()
            for d in pool
            if d["normalized_score"] >= FIXED_THRESHOLD
        ]

        represented_years = {
            int(d.get("year"))
            for d in selected
        }

        fallback_docs = []

        for year in target_years:

            if year in represented_years:
                continue

            best_year_doc = next(
                (
                    d for d in pool
                    if int(d.get("year", -1)) == year
                ),
                None
            )

            if best_year_doc is not None:
                fallback_docs.append(
                    best_year_doc.copy()
                )

        # merge unique
        def key(d):
            return (
                str(d.get("document_id")),
                int(d.get("year", -1)),
                int(d.get("page", -1)),
                int(d.get("chunk", -1))
            )

        merged = {}

        for d in selected + fallback_docs:
            merged[key(d)] = d

        fallback_keys = {
            key(d)
            for d in fallback_docs
        }

        mandatory = [
            d for d in merged.values()
            if key(d) in fallback_keys
        ]

        normal = sorted(
            [
                d for d in merged.values()
                if key(d) not in fallback_keys
            ],
            key=lambda d: d["normalized_score"],
            reverse=True
        )

        remaining_slots = max(
            0,
            MAX_DOCS - len(mandatory)
        )

        selected_docs = (
            mandatory
            + normal[:remaining_slots]
        )

        selected_docs.sort(
            key=lambda d: d["normalized_score"],
            reverse=True
        )

        # ----------------------------------------------------
        # operational relevance
        # ----------------------------------------------------

        selected_year_hit = {}

        for year in target_years:

            valid_pages = set(
                int(p)
                for p in relevant_pages[year]
            )

            selected_year_hit[year] = any(
                int(d.get("year", -1)) == year
                and int(d.get("page", -1)) in valid_pages
                for d in selected_docs
            )

        selected_coverage = np.mean(
            list(selected_year_hit.values())
        )

        selected_complete = all(
            selected_year_hit.values()
        )

        rows.append({
            "id": test_id,
            "source_family": data["source_family"],
            "query_style": data["query_style"],

            "year_hit@1": year_hit_1,
            "year_hit@3": year_hit_3,
            "year_hit@5": year_hit_5,
            "year_hit@10": year_hit_10,
            "year_mrr": year_mrr,

            "complete@1": complete_1,
            "complete@3": complete_3,
            "complete@5": complete_5,
            "complete@10": complete_10,

            "selected_coverage":
                selected_coverage,

            "selected_complete":
                selected_complete
        })

    df = pd.DataFrame(rows)

    # ========================================================
    # GLOBAL METRICS
    # ========================================================

    comparison_mask = (
        weight_calibration_cases
        .set_index("id")["target_years"]
        .apply(len)
        .reindex(df["id"])
        .values
        == 2
    )

    family_perf = (
        df.groupby("source_family")["year_hit@5"]
        .mean()
    )

    style_perf = (
        df.groupby("query_style")["year_hit@5"]
        .mean()
    )

    return {
        "faiss_weight": faiss_weight,
        "bm25_weight": bm25_weight,
        "metadata_weight": metadata_weight,

        "year_hit@1": df["year_hit@1"].mean(),
        "year_hit@3": df["year_hit@3"].mean(),
        "year_hit@5": df["year_hit@5"].mean(),
        "year_hit@10": df["year_hit@10"].mean(),

        "mrr": df["year_mrr"].mean(),

        "complete@5":
            df["complete@5"].mean(),

        "comparison_complete@5":
            df.loc[
                comparison_mask,
                "complete@5"
            ].mean(),

        "comparison_complete@10":
            df.loc[
                comparison_mask,
                "complete@10"
            ].mean(),

        "selected_coverage":
            df["selected_coverage"].mean(),

        "selected_complete":
            df["selected_complete"].mean(),

        "min_family_hit@5":
            family_perf.min(),

        "macro_family_hit@5":
            family_perf.mean(),

        "min_style_hit@5":
            style_perf.min(),

        "macro_style_hit@5":
            style_perf.mean()
    }


# ============================================================
# 4. GRID SEARCH
# ============================================================

results = []

for wf in WEIGHT_VALUES:
    for wb in WEIGHT_VALUES:

        wm = round(
            1.0 - wf - wb,
            10
        )

        if wm < 0.10 or wm > 0.80:
            continue

        if not np.isclose(
            wf + wb + wm,
            1.0
        ):
            continue

        results.append(
            evaluate_weights(
                faiss_weight=round(wf, 2),
                bm25_weight=round(wb, 2),
                metadata_weight=round(wm, 2)
            )
        )


df_weight_grid = pd.DataFrame(results)


# ============================================================
# 5. COMPOSITE SCORE
# Ranking prima, selection dopo
# ============================================================

df_weight_grid["objective"] = (

    0.30 * df_weight_grid["year_hit@5"]
    +
    0.25 * df_weight_grid["mrr"]
    +
    0.20 * df_weight_grid["complete@5"]
    +
    0.15 * df_weight_grid["comparison_complete@5"]
    +
    0.10 * df_weight_grid["selected_complete"]
)


df_weight_grid = (
    df_weight_grid
    .sort_values(
        [
            "objective",
            "year_hit@5",
            "mrr",
            "comparison_complete@5"
        ],
        ascending=False
    )
    .reset_index(drop=True)
)


# ============================================================
# 6. OUTPUT
# ============================================================

print("=" * 100)
print("WEIGHT GRID SEARCH")
print("=" * 100)

print(
    "\nConfigurazioni testate:",
    len(df_weight_grid)
)

display(
    df_weight_grid.head(15).round(4)
)


# ============================================================
# 7. BEST + PLATEAU
# ============================================================

best = df_weight_grid.iloc[0]

plateau = df_weight_grid[
    df_weight_grid["objective"]
    >= best["objective"] - 0.01
].copy()

print("\nBEST RAW:")
print(
    f"FAISS={best['faiss_weight']:.2f} | "
    f"BM25={best['bm25_weight']:.2f} | "
    f"META={best['metadata_weight']:.2f}"
)

print(
    f"Hit@5={best['year_hit@5']:.3f} | "
    f"MRR={best['mrr']:.3f} | "
    f"Complete@5={best['complete@5']:.3f} | "
    f"CompComplete@5="
    f"{best['comparison_complete@5']:.3f}"
)

print(
    "\nPlateau entro 0.01 dal best:",
    len(plateau)
)

display(
    plateau[
        [
            "faiss_weight",
            "bm25_weight",
            "metadata_weight",
            "objective",
            "year_hit@5",
            "mrr",
            "complete@5",
            "comparison_complete@5",
            "selected_complete",
            "min_family_hit@5",
            "min_style_hit@5"
        ]
    ].head(20).round(4)
)