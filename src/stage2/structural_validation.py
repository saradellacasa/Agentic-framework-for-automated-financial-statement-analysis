"""Original notebook cell 19; migrated without changing algorithms.
Requires stage runner context; not intended for standalone import.
"""
# ============================================================
# 2.5 VALIDAZIONE STRUTTURALE DELLA SEGMENTAZIONE - V2
# ============================================================
#
# Obiettivo:
#
# controllare i confini prodotti dalla 2.3 senza modificarli.
#
# Controlli:
#
# 1. sezioni presenti nel documento ma non segmentate
# 2. evidenza testuale del boundary rilevato
# 3. ricerca di eventuale heading vicino al boundary
# 4. ricerca globale di sezioni mancanti
# 5. controlli di plausibilità strutturale
#
# OUTPUT:
#
# df_boundary_validation
# df_alerts
#
# La 2.6 utilizzerà SOLO gli alert severity == ERROR.
#
# df_pages NON viene modificato.
# ============================================================

import re
import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURAZIONE
# ============================================================

BOUNDARY_RADIUS = 3

MIN_HEADING_EVIDENCE = 0.70

MIN_MISSING_SECTION_SCORE = 0.80


FINAL_SECTIONS = {
    "Relazione Collegio Sindacale",
    "Relazione Società di Revisione",
    "Verbale assemblea"
}


ACCOUNTING_SECTIONS = [
    "Premessa",
    "Prospetti contabili",
    "Nota integrativa",
    "Rendiconto finanziario",
    "Elenco titoli e immobili"
]


# ============================================================
# 2. CONTROLLI PRELIMINARI
# ============================================================

required_columns = {
    "year",
    "page",
    "text",
    "section"
}


missing_columns = (
    required_columns
    - set(df_pages.columns)
)


if missing_columns:

    raise RuntimeError(
        "df_pages non contiene le colonne necessarie: "
        + ", ".join(
            sorted(
                missing_columns
            )
        )
    )


if "SECTION_PATTERNS" not in globals():

    raise RuntimeError(
        "SECTION_PATTERNS non trovato. "
        "Esegui prima la 2.3."
    )


# ============================================================
# 3. NORMALIZZAZIONE LOCALE
# ============================================================

def validation_normalize_text(text):

    if pd.isna(text):
        return ""

    text = str(text).lower()

    text = (
        text
        .replace("’", "'")
        .replace("–", "-")
        .replace("—", "-")
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ============================================================
# 4. EVIDENZA HEADING
# ============================================================

def evaluate_heading_evidence(
    text,
    section
):

    """
    Valuta quanto fortemente la pagina supporta
    l'inizio della sezione richiesta.

    Score:
        1.00 -> heading molto vicino all'inizio
        0.80 -> heading nella parte iniziale
        0.45 -> heading più avanti
        0.20 -> semplice citazione nel corpo
        0.00 -> nessuna evidenza
    """

    norm = validation_normalize_text(
        text
    )

    if not norm:
        return 0.0

    patterns = SECTION_PATTERNS.get(
        section,
        [section]
    )

    best_score = 0.0

    for pattern in patterns:

        pattern_norm = (
            validation_normalize_text(
                pattern
            )
        )

        pos = norm.find(
            pattern_norm
        )

        if pos < 0:
            continue

        if pos <= 80:

            score = 1.00

        elif pos <= 220:

            score = 0.80

        elif pos <= 700:

            score = 0.45

        else:

            score = 0.20

        best_score = max(
            best_score,
            score
        )

    return float(
        best_score
    )


# ============================================================
# 5. TESTO DI UNA PAGINA
# ============================================================

def get_validation_page_text(
    year,
    page
):

    rows = df_pages[
        (
            df_pages["year"] == year
        )
        &
        (
            df_pages["page"] == page
        )
    ]

    if rows.empty:
        return ""

    return str(
        rows.iloc[0][
            "text"
        ]
    )


# ============================================================
# 6. RICERCA HEADING VICINO AL BOUNDARY
# ============================================================

def search_nearby_heading(
    year,
    section,
    boundary_page,
    radius=BOUNDARY_RADIUS
):

    df_year = (
        df_pages[
            df_pages["year"] == year
        ]
        .sort_values("page")
    )

    max_page = int(
        df_year["page"].max()
    )

    candidates = []

    for page in range(
        max(
            1,
            int(boundary_page) - radius
        ),
        min(
            max_page,
            int(boundary_page) + radius
        ) + 1
    ):

        text = get_validation_page_text(
            year,
            page
        )

        score = evaluate_heading_evidence(
            text,
            section
        )

        candidates.append(
            {
                "page": page,
                "score": score,
                "distance": abs(
                    page
                    - int(boundary_page)
                )
            }
        )

    if not candidates:
        return None

    candidates = sorted(
        candidates,
        key=lambda x: (
            -x["score"],
            x["distance"],
            x["page"]
        )
    )

    best = candidates[0]

    if best["score"] <= 0:
        return None

    return best


# ============================================================
# 7. PLAUSIBILITÀ POSIZIONALE
# ============================================================

def is_position_plausible(
    section,
    page,
    total_pages
):

    if total_pages <= 0:
        return True

    rel = (
        float(page)
        /
        float(total_pages)
    )

    if section == "Premessa":

        return (
            rel <= 0.45
        )

    if section == "Prospetti contabili":

        return (
            rel <= 0.55
        )

    if section == "Nota integrativa":

        return (
            0.03
            <= rel
            <= 0.80
        )

    if section == "Rendiconto finanziario":

        return (
            rel >= 0.35
        )

    if section == "Elenco titoli e immobili":

        return (
            rel >= 0.45
        )

    if section == "Relazione sulla gestione":

        # La gestione può trovarsi sia
        # all'inizio sia dopo il bilancio.

        return True

    if section in FINAL_SECTIONS:

        return (
            rel >= 0.65
        )

    return True


# ============================================================
# 8. RICERCA GLOBALE DEL MIGLIOR HEADING
# ============================================================

def find_global_section_candidates(
    year,
    section
):

    df_year = (
        df_pages[
            df_pages["year"] == year
        ]
        .sort_values("page")
        .copy()
    )

    if df_year.empty:
        return []

    total_pages = int(
        df_year["page"].max()
    )

    candidates = []

    for _, row in (
        df_year.iterrows()
    ):

        page = int(
            row["page"]
        )

        text = str(
            row["text"]
        )

        score = (
            evaluate_heading_evidence(
                text,
                section
            )
        )

        if score <= 0:
            continue

        plausible = (
            is_position_plausible(
                section,
                page,
                total_pages
            )
        )

        candidates.append(
            {
                "page":
                    page,

                "score":
                    float(score),

                "plausible":
                    bool(plausible)
            }
        )

    return sorted(
        candidates,
        key=lambda x: (
            not x["plausible"],
            -x["score"],
            x["page"]
        )
    )


# ============================================================
# 9. SUGGERIMENTO PER SEZIONE MANCANTE
# ============================================================

def suggest_missing_section_page(
    year,
    section
):

    candidates = (
        find_global_section_candidates(
            year,
            section
        )
    )

    if not candidates:
        return None

    candidates = [
        candidate
        for candidate in candidates
        if (
            candidate["plausible"]
            and
            candidate["score"]
            >= MIN_MISSING_SECTION_SCORE
        )
    ]

    if not candidates:
        return None

    return int(
        candidates[0][
            "page"
        ]
    )


# ============================================================
# 10. ESTRAZIONE BOUNDARY DA df_pages
# ============================================================

def extract_detected_boundaries(
    df_document
):

    df_document = (
        df_document
        .sort_values("page")
        .copy()
    )

    boundaries = []

    previous_section = None

    for _, row in (
        df_document.iterrows()
    ):

        section = row[
            "section"
        ]

        if pd.isna(section):
            continue

        section = str(
            section
        )

        if (
            previous_section is None
            or
            section != previous_section
        ):

            boundaries.append(
                {
                    "page":
                        int(
                            row["page"]
                        ),

                    "section":
                        section
                }
            )

            previous_section = (
                section
            )

    return boundaries


# ============================================================
# 11. VALIDAZIONE DEL SINGO BOUNDARY
# ============================================================

def validate_boundary(
    year,
    section,
    detected_page,
    total_pages
):

    text = get_validation_page_text(
        year,
        detected_page
    )

    direct_score = (
        evaluate_heading_evidence(
            text,
            section
        )
    )

    nearby = (
        search_nearby_heading(
            year,
            section,
            detected_page
        )
    )

    nearby_page = None
    nearby_score = 0.0

    if nearby is not None:

        nearby_page = int(
            nearby["page"]
        )

        nearby_score = float(
            nearby["score"]
        )

    position_ok = (
        is_position_plausible(
            section,
            detected_page,
            total_pages
        )
    )

    # ========================================================
    # Confine supportato direttamente
    # ========================================================

    if (
        direct_score
        >= MIN_HEADING_EVIDENCE
        and position_ok
    ):

        return {
            "status":
                "OK",

            "direct_score":
                direct_score,

            "nearby_page":
                nearby_page,

            "nearby_score":
                nearby_score,

            "position_ok":
                position_ok,

            "suggested_page":
                np.nan
        }

    # ========================================================
    # Heading nelle pagine immediatamente vicine
    # ========================================================

    if (
        nearby is not None
        and
        nearby_score
        >= MIN_HEADING_EVIDENCE
        and
        position_ok
    ):

        return {
            "status":
                "NEARBY",

            "direct_score":
                direct_score,

            "nearby_page":
                nearby_page,

            "nearby_score":
                nearby_score,

            "position_ok":
                position_ok,

            "suggested_page":
                nearby_page
        }

    # ========================================================
    # Nessuna evidenza locale forte
    # ========================================================

    return {
        "status":
            "CHECK",

        "direct_score":
            direct_score,

        "nearby_page":
            nearby_page,

        "nearby_score":
            nearby_score,

        "position_ok":
            position_ok,

        "suggested_page":
            np.nan
    }


# ============================================================
# 12. VALIDAZIONE DI TUTTI I DOCUMENTI
# ============================================================

validation_rows = []

alerts = []


for year in sorted(
    df_pages["year"].unique()
):

    year = int(
        year
    )

    df_year = (
        df_pages[
            df_pages["year"] == year
        ]
        .sort_values("page")
        .copy()
    )

    total_pages = int(
        df_year["page"].max()
    )

    boundaries = (
        extract_detected_boundaries(
            df_year
        )
    )

    detected_sections = {
        item["section"]
        for item in boundaries
    }

    # ========================================================
    # A. CONTROLLO SEZIONI MANCANTI
    # ========================================================

    for section in (
        SECTION_PATTERNS.keys()
    ):

        if section in detected_sections:
            continue

        suggested_page = (
            suggest_missing_section_page(
                year,
                section
            )
        )

        # Nessuna evidenza forte:
        # non inventiamo una sezione.

        if suggested_page is None:
            continue

        alerts.append(
            {
                "year":
                    year,

                "severity":
                    "ERROR",

                "type":
                    "MISSING_SECTION",

                "section":
                    section,

                "detected_page":
                    np.nan,

                "suggested_page":
                    float(
                        suggested_page
                    ),

                "message":
                    (
                        "Sezione non rilevata. "
                        "Possibile candidato: "
                        f"pagina {suggested_page}."
                    )
            }
        )

    # ========================================================
    # B. CONTROLLO DEI BOUNDARY ESISTENTI
    # ========================================================

    for item in boundaries:

        section = item[
            "section"
        ]

        detected_page = int(
            item[
                "page"
            ]
        )

        if section == "Introduzione":
            continue

        result = (
            validate_boundary(
                year=
                    year,

                section=
                    section,

                detected_page=
                    detected_page,

                total_pages=
                    total_pages
            )
        )

        validation_rows.append(
            {
                "year":
                    year,

                "section":
                    section,

                "detected_page":
                    detected_page,

                "direct_score":
                    result[
                        "direct_score"
                    ],

                "nearby_page":
                    result[
                        "nearby_page"
                    ],

                "nearby_score":
                    result[
                        "nearby_score"
                    ],

                "position_ok":
                    result[
                        "position_ok"
                    ],

                "status":
                    result[
                        "status"
                    ],

                "suggested_page":
                    result[
                        "suggested_page"
                    ]
            }
        )

        if (
            result["status"]
            ==
            "OK"
        ):

            continue

        # ----------------------------------------------------
        # Heading leggermente spostato:
        # WARNING, non ERROR.
        # ----------------------------------------------------

        if (
            result["status"]
            ==
            "NEARBY"
        ):

            alerts.append(
                {
                    "year":
                        year,

                    "severity":
                        "WARNING",

                    "type":
                        "BOUNDARY_CHECK",

                    "section":
                        section,

                    "detected_page":
                        float(
                            detected_page
                        ),

                    "suggested_page":
                        float(
                            result[
                                "suggested_page"
                            ]
                        ),

                    "message":
                        (
                            "Il confine rilevato "
                            "non coincide esattamente "
                            "con l'heading più forte "
                            "nelle pagine vicine."
                        )
                }
            )

            continue

        # ----------------------------------------------------
        # Boundary finale:
        # manteniamo WARNING per evitare correzioni
        # aggressive su relazioni/verbali.
        # ----------------------------------------------------

        if (
            section
            in FINAL_SECTIONS
            and
            result[
                "position_ok"
            ]
        ):

            alerts.append(
                {
                    "year":
                        year,

                    "severity":
                        "WARNING",

                    "type":
                        "BOUNDARY_CHECK",

                    "section":
                        section,

                    "detected_page":
                        float(
                            detected_page
                        ),

                    "suggested_page":
                        (
                            float(
                                result[
                                    "nearby_page"
                                ]
                            )
                            if (
                                result[
                                    "nearby_page"
                                ]
                                is not None
                            )
                            else
                            float(
                                detected_page
                            )
                        ),

                    "message":
                        (
                            "Confine finale con "
                            "evidenza testuale debole. "
                            "Richiede solo controllo "
                            "manuale."
                        )
                }
            )

            continue

        # ----------------------------------------------------
        # Tutti gli altri boundary senza evidenza forte
        # diventano ERROR.
        # ----------------------------------------------------

        alerts.append(
            {
                "year":
                    year,

                "severity":
                    "ERROR",

                "type":
                    "BOUNDARY_CHECK",

                "section":
                    section,

                "detected_page":
                    float(
                        detected_page
                    ),

                "suggested_page":
                    np.nan,

                "message":
                    (
                        "Nessuna evidenza testuale "
                        "forte del confine rilevato "
                        "nelle pagine vicine."
                    )
            }
        )


# ============================================================
# 13. DATAFRAME VALIDAZIONE BOUNDARY
# ============================================================

df_boundary_validation = pd.DataFrame(
    validation_rows
)


# ============================================================
# 14. DATAFRAME ALERT
# ============================================================

alert_columns = [
    "year",
    "severity",
    "type",
    "section",
    "detected_page",
    "suggested_page",
    "message"
]


df_alerts = pd.DataFrame(
    alerts,
    columns=alert_columns
)


if not df_alerts.empty:

    severity_order = {
        "ERROR": 0,
        "WARNING": 1
    }

    df_alerts[
        "_severity_order"
    ] = (
        df_alerts[
            "severity"
        ]
        .map(
            severity_order
        )
        .fillna(
            9
        )
    )

    df_alerts = (
        df_alerts
        .sort_values(
            [
                "year",
                "_severity_order",
                "detected_page",
                "suggested_page"
            ],
            na_position="last"
        )
        .drop(
            columns=[
                "_severity_order"
            ]
        )
        .reset_index(
            drop=True
        )
    )


# ============================================================
# 15. OUTPUT
# ============================================================

print(
    "=" * 110
)

print(
    "2.5 - VALIDAZIONE STRUTTURALE DELLA SEGMENTAZIONE - V2"
)

print(
    "=" * 110
)


for year in sorted(
    df_pages["year"].unique()
):

    year_alerts = (
        df_alerts[
            df_alerts["year"] == year
        ]
        if not df_alerts.empty
        else pd.DataFrame()
    )

    print(
        f"\nBILANCIO {int(year)}"
    )

    if year_alerts.empty:

        print(
            "  Nessun alert."
        )

        continue

    for _, row in (
        year_alerts.iterrows()
    ):

        detected = (
            "-"
            if pd.isna(
                row[
                    "detected_page"
                ]
            )
            else int(
                row[
                    "detected_page"
                ]
            )
        )

        suggested = (
            "-"
            if pd.isna(
                row[
                    "suggested_page"
                ]
            )
            else int(
                row[
                    "suggested_page"
                ]
            )
        )

        print(
            f"  [{row['severity']}] "
            f"{row['type']} | "
            f"{row['section']} | "
            f"detected={detected} | "
            f"suggested={suggested}"
        )


print(
    "\n"
    + "=" * 110
)

print(
    "RIEPILOGO ALERT"
)

print(
    "=" * 110
)


if df_alerts.empty:

    print(
        "\nNessun alert strutturale."
    )

else:

    print(
        f"\nAlert totali: "
        f"{len(df_alerts)}"
    )

    print(
        "ERROR:",
        int(
            (
                df_alerts[
                    "severity"
                ]
                ==
                "ERROR"
            ).sum()
        )
    )

    print(
        "WARNING:",
        int(
            (
                df_alerts[
                    "severity"
                ]
                ==
                "WARNING"
            ).sum()
        )
    )

    display(
        df_alerts
    )


print(
    "\nNOTA: df_pages NON è stato modificato."
)