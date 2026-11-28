
# ============================================================
# 11.8B - CORREZIONE ANNOTAZIONI VERIFICATE
# ============================================================

# Pagine aggiuntive individuate dall'analisi degli errori.
# Le annotazioni originali vengono conservate.

verified_additions = {
    "C03": {2023: [284]},
    "C04": {2023: [148]},
    "C05": {2023: [88]},
    "C10": {2024: [151]},
    "C16": {2025: [154]},
}

for case_id, year_pages in verified_additions.items():

    mask = weight_calibration_cases["id"] == case_id

    row_idx = weight_calibration_cases.index[mask][0]

    current = weight_calibration_cases.at[
        row_idx, "relevant_pages"
    ].copy()

    for year, pages in year_pages.items():
        current[year] = sorted(
            set(current.get(year, [])) | set(pages)
        )

    weight_calibration_cases.at[
        row_idx, "relevant_pages"
    ] = current

    weight_retrieval_cache[case_id][
        "relevant_pages"
    ] = current.copy()

print("Annotazioni aggiornate:")
display(
    weight_calibration_cases[
        weight_calibration_cases["id"].isin(
            verified_additions
        )
    ][["id", "query", "relevant_pages"]]
)
