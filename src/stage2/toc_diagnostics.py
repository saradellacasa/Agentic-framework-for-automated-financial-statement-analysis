"""Original notebook cell 18; migrated without changing algorithms.
Requires stage runner context; not intended for standalone import.
"""
# ============================================================
# 2.2C DIAGNOSTICA OCR / TESTO PAGINE INIZIALI
# ============================================================
#
# Scopo:
# vedere ESATTAMENTE cosa contiene df_pages
# dopo la 2.2B.
#
# NON modifica nulla.
# ============================================================

import pandas as pd


# ============================================================
# 1. CONFIGURAZIONE
# ============================================================

PAGES_TO_CHECK = 12

PREVIEW_CHARS = 1500


# ============================================================
# 2. RIEPILOGO PAGINE INIZIALI
# ============================================================

print(
    "=" * 110
)

print(
    "DIAGNOSTICA TESTO PAGINE INIZIALI"
)

print(
    "=" * 110
)


diagnostic_rows = []


for year in sorted(
    df_pages["year"].unique()
):

    df_year = (
        df_pages[
            df_pages["year"] == year
        ]
        .sort_values("page")
        .head(PAGES_TO_CHECK)
        .copy()
    )


    for _, row in df_year.iterrows():

        text = str(
            row.get(
                "text",
                ""
            )
        )


        diagnostic_rows.append({

            "year":
                int(year),

            "page":
                int(row["page"]),

            "n_chars":
                len(text),

            "n_words":
                len(text.split()),

            "page_extraction_method":
                row.get(
                    "page_extraction_method",
                    "n.d."
                ),

            "text_preview":
                text[:300]
                .replace("\n", " | ")
        })


df_toc_debug = pd.DataFrame(
    diagnostic_rows
)


display(
    df_toc_debug
)


# ============================================================
# 3. STAMPA TESTO COMPLETO DELLE PAGINE
#    CHE CI INTERESSANO DAVVERO
# ============================================================

TARGET_PAGES = {
    2022: [5, 69, 70],
    2023: [4, 5, 6],
    2024: [5, 6, 7],
    2025: [6, 7, 8]
}


print(
    "\n"
    + "=" * 110
)

print(
    "TESTO EFFETTIVO USATO DALLA 2.3"
)

print(
    "=" * 110
)


for year, pages in TARGET_PAGES.items():

    print(
        f"\n\n{'#' * 40}"
    )

    print(
        f"BILANCIO {year}"
    )

    print(
        f"{'#' * 40}"
    )


    for page in pages:

        match = df_pages[
            (
                df_pages["year"] == year
            )
            &
            (
                df_pages["page"] == page
            )
        ]


        if match.empty:

            print(
                f"\nPAGINA {page}: NON TROVATA"
            )

            continue


        row = match.iloc[0]


        text = str(
            row["text"]
        )


        method = row.get(
            "page_extraction_method",
            "n.d."
        )


        print(
            "\n"
            + "-" * 100
        )

        print(
            f"ANNO {year} | "
            f"PAGINA {page} | "
            f"CARATTERI {len(text)} | "
            f"METODO {method}"
        )

        print(
            "-" * 100
        )


        print(
            text[:PREVIEW_CHARS]
        )


        if len(text) > PREVIEW_CHARS:

            print(
                "\n[... testo troncato ...]"
            )


# ============================================================
# 4. TEST SPECIFICO:
#    IL TESTO CONTIENE I TITOLI CHE CI ASPETTIAMO?
# ============================================================

EXPECTED_TOC_TERMS = [
    "prospetti contabili",
    "nota integrativa",
    "rendiconto finanziario",
    "elenco"
]


print(
    "\n"
    + "=" * 110
)

print(
    "TEST TERMINI DEL SOMMARIO"
)

print(
    "=" * 110
)


term_rows = []


for year, pages in TARGET_PAGES.items():

    for page in pages:

        match = df_pages[
            (
                df_pages["year"] == year
            )
            &
            (
                df_pages["page"] == page
            )
        ]


        if match.empty:
            continue


        text = normalize_text(
            match.iloc[0]["text"]
        )


        result = {
            "year":
                year,
            "page":
                page
        }


        for term in EXPECTED_TOC_TERMS:

            result[
                term
            ] = (
                term in text
            )


        # Conta anche i puntini consecutivi
        result[
            "contains_3_dots"
        ] = (
            "..." in text
        )


        term_rows.append(
            result
        )


df_toc_terms_debug = pd.DataFrame(
    term_rows
)


display(
    df_toc_terms_debug
)