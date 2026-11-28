# ============================================================
# 11.7 WEIGHT CALIBRATION SET - C01:C24
# QUERY + VERIFIED RELEVANT PAGE GROUPS
# ============================================================

import pandas as pd
from itertools import combinations


# ============================================================
# 1. PAGINE RILEVANTI VERIFICATE
# ============================================================

PAGES = {

    # Risultati societari / approvazione bilancio
    "gestione_result": {
        2023: [283, 285],
        2024: [310, 312],
        2025: [313, 314]
    },

    # Sezione conto tecnico rami Danni
    "conto_tecnico_danni": {
        2023: [99, 100],
        2024: [91, 92],
        2025: [94, 95]
    },

    # Criteri / riserve tecniche Vita
    "riserve_vita": {
        2023: [38, 39],
        2024: [39, 40],
        2025: [40]
    }
}


# ============================================================
# 2. TEMI SINGLE-YEAR
# 6 temi × 3 anni = 18 casi
# ============================================================

SINGLE_THEMES = [

    {
        "query": "Qual è il risultato della Gestione Danni nel {year}?",
        "pages_key": "gestione_result",
        "source_family": "numeric_narrative",
        "query_style": "semantic"
    },

    {
        "query": "Qual è il risultato della Gestione Vita nel {year}?",
        "pages_key": "gestione_result",
        "source_family": "numeric_narrative",
        "query_style": "semantic"
    },

    {
        "query": "Qual è l'utile netto complessivo nel {year}?",
        "pages_key": "gestione_result",
        "source_family": "numeric_narrative",
        "query_style": "lexical"
    },

    {
        "query": "Qual è il risultato del conto tecnico dei rami Danni nel {year}?",
        "pages_key": "conto_tecnico_danni",
        "source_family": "structured",
        "query_style": "structured"
    },

    {
        "query": "Quali premi contabilizzati sono riportati per i rami Danni nel {year}?",
        "pages_key": "conto_tecnico_danni",
        "source_family": "structured",
        "query_style": "structured"
    },

    {
        "query": "Come vengono valutate le riserve tecniche del ramo Vita nel {year}?",
        "pages_key": "riserve_vita",
        "source_family": "narrative",
        "query_style": "semantic"
    }
]


# ============================================================
# 3. SINGLE-YEAR CASES
# ============================================================

years = sorted(PAGES["gestione_result"].keys())

cases = []

for year in years:

    for theme in SINGLE_THEMES:

        cases.append({
            "query": theme["query"].format(year=year),

            "target_years": [year],

            "source_family":
                theme["source_family"],

            "query_style":
                theme["query_style"],

            "relevant_pages": {
                year:
                    PAGES[
                        theme["pages_key"]
                    ][year]
            }
        })


# ============================================================
# 4. COMPARISON
# 2 temi × 3 coppie = 6 casi
# ============================================================

COMPARISON_THEMES = [

    {
        "query":
            "Come è cambiato il risultato della Gestione Danni "
            "tra il {year_a} e il {year_b}?",

        "pages_key":
            "gestione_result",

        "source_family":
            "numeric_narrative",

        "query_style":
            "semantic"
    },

    {
        "query":
            "Confronta il conto tecnico dei rami Danni "
            "tra il {year_a} e il {year_b}",

        "pages_key":
            "conto_tecnico_danni",

        "source_family":
            "structured",

        "query_style":
            "structured"
    }
]


for year_a, year_b in combinations(years, 2):

    for theme in COMPARISON_THEMES:

        cases.append({
            "query":
                theme["query"].format(
                    year_a=year_a,
                    year_b=year_b
                ),

            "target_years": [
                year_a,
                year_b
            ],

            "source_family":
                theme["source_family"],

            "query_style":
                theme["query_style"],

            "relevant_pages": {
                year_a:
                    PAGES[
                        theme["pages_key"]
                    ][year_a],

                year_b:
                    PAGES[
                        theme["pages_key"]
                    ][year_b]
            }
        })


# ============================================================
# 5. DATAFRAME C01:C24
# ============================================================

weight_calibration_cases = pd.DataFrame(cases)

weight_calibration_cases.insert(
    0,
    "id",
    [
        f"C{i:02d}"
        for i in range(
            1,
            len(weight_calibration_cases) + 1
        )
    ]
)


# ============================================================
# 6. CHECK
# ============================================================

assert len(weight_calibration_cases) == 24
assert weight_calibration_cases["id"].nunique() == 24

print("=" * 90)
print("WEIGHT CALIBRATION SET C01-C24")
print("=" * 90)

print(
    "\nSingle-year / comparison:"
)

print(
    weight_calibration_cases[
        "target_years"
    ]
    .apply(len)
    .value_counts()
    .sort_index()
)

print(
    "\nSource family:"
)

print(
    weight_calibration_cases[
        "source_family"
    ].value_counts()
)

print(
    "\nQuery style:"
)

print(
    weight_calibration_cases[
        "query_style"
    ].value_counts()
)

display(
    weight_calibration_cases
)