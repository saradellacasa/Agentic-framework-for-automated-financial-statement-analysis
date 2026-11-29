# Verbatim copy of the original thesis notebook (TESI_DELLACASA_METRICHE_FINALI), cell 258:
# 4.3.9 final evidence selection (Tab. 4.4)
# Executed unchanged by src/results/phases_05_11.py on the saved evaluation files.
# Do not edit: the logic must stay identical to the thesis evaluation.


# ============================================================
# 4.3.9 FINAL EVIDENCE SELECTION
# Re-evaluation using VERIFIED ground truth
# No model execution required
# ============================================================

import json
import pandas as pd
from IPython.display import display

verified = qrels.copy()

def evaluate_verified_selection(row):
    qrel = json.loads(row["relevant_pages"])
    years = [int(y) for y in json.loads(row["target_years"])]

    relevant = {
        (int(year), int(page))
        for year, pages in qrel.items()
        for page in pages
    }

    pool = {
        tuple(map(int, pair))
        for pair in json.loads(row["pool_pages"])
    }

    selected = {
        tuple(map(int, pair))
        for pair in json.loads(row["selected_pages"])
    }

    pool_hit = bool(pool & relevant)
    selected_hit = bool(selected & relevant)

    complete = all(
        any(
            (year, int(page)) in selected
            for page in qrel.get(str(year), [])
        )
        for year in years
    )

    return pd.Series({
        "Pool Hit": float(pool_hit),
        "Selected Hit": float(selected_hit),
        "Complete Evidence": float(complete),
        "Pool-to-Selection Loss": float(
            pool_hit and not selected_hit
        )
    })

metrics = verified.apply(
    evaluate_verified_selection, axis=1
)

results = pd.concat(
    [
        verified[["id", "expected_route"]],
        metrics
    ],
    axis=1
)

assert len(results) == 60

print("FINAL EVIDENCE SELECTION - VERIFIED RESULTS")

display(
    results.groupby("expected_route")[
        ["Pool Hit", "Selected Hit",
         "Complete Evidence", "Pool-to-Selection Loss"]
    ].mean().round(4)
)

print("\nOVERALL")
display(
    results[
        ["Pool Hit", "Selected Hit",
         "Complete Evidence", "Pool-to-Selection Loss"]
    ].mean().round(4)
)

output_path = (
    OUT / "final_evidence_selection_verified.csv"
)

results.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)

print("\nSaved:", output_path)

