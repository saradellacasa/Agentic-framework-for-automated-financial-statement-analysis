
# ============================================================
# 11.V4 - FINAL A/B VALIDATION WITH REVIEWED ANNOTATIONS
# ============================================================

import pandas as pd

if "validation_retrieval_cache" not in globals():
    print("ATTENZIONE: cache non presente nel runtime.")
    print("Occorre rieseguire la cella 11.V1.")
else:
    assert len(reviewed) == 30
    assert len(validation_retrieval_cache) == 30

    # Aggiorna le pagine corrette, senza rifare il retrieval
    for _, row in reviewed.iterrows():
        validation_retrieval_cache[row["id"]]["relevant_pages"] = (
            row["relevant_pages"]
        )

    original_cache = weight_retrieval_cache
    original_cases = weight_calibration_cases

    try:
        weight_retrieval_cache = validation_retrieval_cache
        weight_calibration_cases = reviewed

        results = []

        for name, weights in [
            ("A - Operational", (0.15, 0.50, 0.35)),
            ("B - Grid Search", (0.15, 0.25, 0.60))
        ]:
            r = evaluate_weights(*weights)
            r["configuration"] = name
            results.append(r)

        revised_results = pd.DataFrame(
            results
        ).set_index("configuration")

    finally:
        weight_retrieval_cache = original_cache
        weight_calibration_cases = original_cases

    print("=" * 65)
    print("FINAL VALIDATION - REVIEWED ANNOTATIONS")
    print("=" * 65)

    display(revised_results.T.round(4))

    print("\nDIFFERENCE: B MINUS A")
    display(
        (
            revised_results.loc["B - Grid Search"]
            - revised_results.loc["A - Operational"]
        ).select_dtypes(include="number")
        if False else
        (
            revised_results.select_dtypes(include="number")
            .loc["B - Grid Search"]
            -
            revised_results.select_dtypes(include="number")
            .loc["A - Operational"]
        ).to_frame("B - A").round(4)
    )
