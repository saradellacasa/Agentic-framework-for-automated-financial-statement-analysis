"""Original notebook cell 23; migrated without changing algorithms.
Requires stage runner context; not intended for standalone import.
"""
# ============================================================
# 2.6B APPLICAZIONE CORREZIONI LLM
# ============================================================
#
# Usa df_llm_validation prodotto dalla 2.6.
#
# Regole:
#
# 1. CORRECT + confidence sufficiente
#    -> applica la pagina proposta
#
# 2. MISSING_SECTION + CONFIRM + pagina valida
#    -> considera la sezione trovata e applica la pagina
#
# 3. UNSURE / PARSE_ERROR
#    -> non modifica nulla
#
# OUTPUT:
# - df_pages aggiornato
# - structure_boundaries_final
#
# ============================================================

import pandas as pd


# ============================================================
# 1. CONFIGURAZIONE
# ============================================================

LLM_APPLY_MIN_CONFIDENCE = 0.70


# ============================================================
# 2. SELEZIONA DECISIONI APPLICABILI
# ============================================================

def is_applicable_llm_decision(row):

    status = str(
        row["llm_status"]
    ).upper()

    alert_type = str(
        row["alert_type"]
    ).upper()

    confidence = float(
        row["llm_confidence"]
    )

    selected_page = row[
        "llm_selected_page"
    ]


    if pd.isna(selected_page):
        return False


    if confidence < LLM_APPLY_MIN_CONFIDENCE:
        return False


    # --------------------------------------------------------
    # Correzione esplicita
    # --------------------------------------------------------

    if status == "CORRECT":
        return True


    # --------------------------------------------------------
    # Sezione mancante trovata dall'LLM
    #
    # Qwen può usare CONFIRM per dire:
    # "sì, il candidato proposto è corretto"
    # --------------------------------------------------------

    if (
        alert_type == "MISSING_SECTION"
        and
        status == "CONFIRM"
    ):
        return True


    return False


df_llm_apply = (
    df_llm_validation[
        df_llm_validation.apply(
            is_applicable_llm_decision,
            axis=1
        )
    ]
    .copy()
    .reset_index(drop=True)
)


print(
    "=" * 110
)

print(
    "2.6B - CORREZIONI LLM DA APPLICARE"
)

print(
    "=" * 110
)


if df_llm_apply.empty:

    print(
        "\nNessuna correzione LLM da applicare."
    )

else:

    display(
        df_llm_apply[
            [
                "year",
                "section",
                "alert_type",
                "detected_page",
                "llm_status",
                "llm_selected_page",
                "llm_confidence",
                "llm_reason"
            ]
        ]
    )


# ============================================================
# 3. RECUPERA STRUTTURA CORRENTE
# ============================================================

current_boundaries = []


for year in sorted(
    df_pages["year"].unique()
):

    df_year = (
        df_pages[
            df_pages["year"] == year
        ]
        .sort_values("page")
        .copy()
    )


    previous_section = None


    for _, row in df_year.iterrows():

        section = row.get(
            "section",
            None
        )

        page = int(
            row["page"]
        )


        if pd.isna(section):
            continue


        section = str(section)


        if (
            previous_section is None
            or
            section != previous_section
        ):

            current_boundaries.append(
                {
                    "year": int(year),
                    "page": page,
                    "section": section
                }
            )

            previous_section = section


df_current_boundaries = (
    pd.DataFrame(
        current_boundaries
    )
)


# ============================================================
# 4. APPLICA LE DECISIONI LLM AI CONFINI
# ============================================================

boundaries_final = []


for year in sorted(
    df_pages["year"].unique()
):

    year = int(year)


    df_year_boundaries = (
        df_current_boundaries[
            df_current_boundaries["year"] == year
        ]
        .copy()
    )


    # --------------------------------------------------------
    # Trasforma in dizionario:
    # section -> page
    # --------------------------------------------------------

    section_to_page = {
        str(row["section"]):
            int(row["page"])
        for _, row
        in df_year_boundaries.iterrows()
    }


    # --------------------------------------------------------
    # Correzioni LLM di quell'anno
    # --------------------------------------------------------

    year_corrections = (
        df_llm_apply[
            df_llm_apply["year"] == year
        ]
    )


    for _, correction in (
        year_corrections.iterrows()
    ):

        section = str(
            correction["section"]
        )

        selected_page = int(
            correction["llm_selected_page"]
        )


        old_page = section_to_page.get(
            section,
            None
        )


        section_to_page[
            section
        ] = selected_page


        print(
            f"{year} | {section}: "
            f"{old_page} -> {selected_page}"
        )


    # --------------------------------------------------------
    # Ricrea lista ordinata
    # --------------------------------------------------------

    year_final = [
        {
            "year":
                year,
            "page":
                page,
            "section":
                section
        }
        for section, page
        in section_to_page.items()
    ]


    year_final = sorted(
        year_final,
        key=lambda x: x["page"]
    )


    boundaries_final.extend(
        year_final
    )


# ============================================================
# 5. DATAFRAME CONFINI FINALI
# ============================================================

structure_boundaries_final = (
    pd.DataFrame(
        boundaries_final
    )
    .sort_values(
        [
            "year",
            "page"
        ]
    )
    .reset_index(
        drop=True
    )
)


# ============================================================
# 6. RIASSEGNA section A TUTTE LE PAGINE
# ============================================================

df_pages[
    "section"
] = None


df_pages[
    "section_transition"
] = False


for year in sorted(
    df_pages["year"].unique()
):

    year = int(year)


    year_boundaries = (
        structure_boundaries_final[
            structure_boundaries_final[
                "year"
            ] == year
        ]
        .sort_values(
            "page"
        )
        .reset_index(
            drop=True
        )
    )


    df_year_index = (
        df_pages[
            df_pages[
                "year"
            ] == year
        ]
        .sort_values(
            "page"
        )
        .index
    )


    for idx in df_year_index:

        page = int(
            df_pages.loc[
                idx,
                "page"
            ]
        )


        valid_boundaries = (
            year_boundaries[
                year_boundaries[
                    "page"
                ] <= page
            ]
        )


        if valid_boundaries.empty:

            current_section = (
                "Introduzione"
            )

        else:

            current_section = str(
                valid_boundaries.iloc[-1][
                    "section"
                ]
            )


        df_pages.loc[
            idx,
            "section"
        ] = current_section


    # --------------------------------------------------------
    # Marca transizioni
    # --------------------------------------------------------

    for _, boundary in (
        year_boundaries.iterrows()
    ):

        page = int(
            boundary[
                "page"
            ]
        )


        mask = (
            (
                df_pages[
                    "year"
                ] == year
            )
            &
            (
                df_pages[
                    "page"
                ] == page
            )
        )


        df_pages.loc[
            mask,
            "section_transition"
        ] = True


# ============================================================
# 7. STAMPA STRUTTURA FINALE
# ============================================================

print(
    "\n"
    + "=" * 110
)

print(
    "STRUTTURA FINALE DOPO VALIDAZIONE LLM"
)

print(
    "=" * 110
)


for year in sorted(
    structure_boundaries_final[
        "year"
    ].unique()
):

    print(
        f"\nBILANCIO {year}"
    )

    print(
        "-" * 70
    )


    df_year = (
        structure_boundaries_final[
            structure_boundaries_final[
                "year"
            ] == year
        ]
        .sort_values(
            "page"
        )
    )


    for _, row in (
        df_year.iterrows()
    ):

        print(
            f"Pagina "
            f"{int(row['page']):>3} "
            f"-> "
            f"{row['section']}"
        )


print(
    "\nCorrezioni LLM applicate."
)