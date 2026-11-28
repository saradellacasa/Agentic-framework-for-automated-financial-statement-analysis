# ============================================================
# FIX C20 / C22 / C24
# ============================================================

comparison_query_fix = {
    "C20": "Confronta i premi contabilizzati dei rami Danni tra il 2023 e il 2024",
    "C22": "Confronta i premi contabilizzati dei rami Danni tra il 2023 e il 2025",
    "C24": "Confronta i premi contabilizzati dei rami Danni tra il 2024 e il 2025"
}

for test_id, new_query in comparison_query_fix.items():

    mask = weight_calibration_cases["id"] == test_id

    weight_calibration_cases.loc[
        mask,
        "query"
    ] = new_query


display(
    weight_calibration_cases[
        weight_calibration_cases["id"].isin(
            ["C20", "C22", "C24"]
        )
    ][
        ["id", "query", "relevant_pages"]
    ]
)