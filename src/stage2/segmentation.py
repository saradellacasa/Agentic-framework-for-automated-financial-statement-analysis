"""Original notebook cell 17; migrated without changing algorithms.
Requires stage runner context; not intended for standalone import.
"""
# ============================================================
# 2.3 SEGMENTAZIONE IBRIDA SOMMARIO + HEADING - V4
# ============================================================
#
# SOMMARIO:
# usa df_pages["toc_text"]
#
# HEADING:
# usa df_pages["text"]
#
# Il sommario è un segnale forte ma NON deve contenere
# necessariamente tutte le sezioni.
#
# ============================================================

import re
import unicodedata
import pandas as pd

from collections import Counter
from difflib import SequenceMatcher


# ============================================================
# 1. CONFIGURAZIONE
# ============================================================

TOC_FIRST_PAGES = 12

HEADING_SEARCH_RADIUS = 5

MIN_HEADING_SCORE = 0.75


# ============================================================
# 2. SEZIONI
# ============================================================

SECTION_PATTERNS = {

    "Premessa": [
        "premessa"
    ],

    "Prospetti contabili": [
        "prospetti contabili",
        "prospetti di bilancio"
    ],

    "Nota integrativa": [
        "nota integrativa"
    ],

    "Rendiconto finanziario": [
        "rendiconto finanziario"
    ],

    "Elenco titoli e immobili": [
        "elenco titoli e immobili",
        "elenco dei titoli e degli immobili",
        "elenco titoli",
        "elenco degli immobili"
    ],

    "Relazione sulla gestione": [
        "relazione sulla gestione",
        "relazione del consiglio di amministrazione sulla gestione",
        "i nostri risultati"
    ],

    "Relazione Collegio Sindacale": [
        "relazione del collegio sindacale",
        "relazione collegio sindacale"
    ],

    "Relazione Società di Revisione": [
        "relazione della societa di revisione",
        "relazione societa di revisione",
        "relazione della societa di revisione indipendente"
    ],

    "Verbale assemblea": [
        "verbale di assemblea",
        "verbale assemblea",
        "verbale di assemblea ordinaria",
        "verbale di assemblea ordinaria e straordinaria"
    ]
}


ALL_SECTIONS = list(
    SECTION_PATTERNS.keys()
)


# ============================================================
# 3. NORMALIZZAZIONE
# ============================================================

def normalize_text(
    text
):

    if pd.isna(text):
        return ""


    text = str(
        text
    )


    text = unicodedata.normalize(
        "NFKD",
        text
    )


    text = "".join(
        c
        for c in text
        if not unicodedata.combining(c)
    )


    text = text.lower()


    text = (
        text
        .replace(
            "’",
            "'"
        )
        .replace(
            "–",
            "-"
        )
    )


    text = re.sub(
        r"\s+",
        " ",
        text
    )


    return text.strip()


# ============================================================
# 4. HEADING SCORE
# ============================================================

def heading_score(
    text,
    section,
    max_chars=1000
):

    norm = normalize_text(
        str(text)[
            :max_chars
        ]
    )


    if not norm:
        return 0.0


    best = 0.0


    for pattern in (
        SECTION_PATTERNS[
            section
        ]
    ):

        p = normalize_text(
            pattern
        )


        pos = norm.find(
            p
        )


        if pos >= 0:

            if pos <= 100:
                score = 1.0

            elif pos <= 300:
                score = 0.90

            elif pos <= 600:
                score = 0.80

            else:
                score = 0.60


            best = max(
                best,
                score
            )


        first_words = " ".join(
            norm.split()[:20]
        )


        ratio = (
            SequenceMatcher(
                None,
                first_words,
                p
            )
            .ratio()
        )


        if ratio >= 0.84:

            best = max(
                best,
                ratio
            )


    return float(
        best
    )


# ============================================================
# 5. ESTRAZIONE ENTRY DAL SOMMARIO
# ============================================================

def extract_toc_entries(
    text
):

    """
    Non richiede più necessariamente i puntini.

    Una entry deve contenere:
    - nome sezione
    - numero plausibile vicino

    La ricerca viene fatta SOLO in toc_text
    delle prime pagine, quindi il rischio
    di confondere normali pagine è molto minore.
    """

    text = str(
        text
    )


    norm = normalize_text(
        text
    )


    entries = []


    for section in ALL_SECTIONS:

        for pattern in (
            SECTION_PATTERNS[
                section
            ]
        ):

            p = normalize_text(
                pattern
            )


            start = norm.find(
                p
            )


            if start < 0:
                continue


            # ------------------------------------------------
            # Prendiamo solo una piccola finestra
            # dopo il nome della sezione.
            # ------------------------------------------------

            window = norm[
                start:
                start + 180
            ]


            numbers = re.findall(
                r"\b([1-9]\d{0,2})\b",
                window
            )


            if not numbers:
                continue


            # Il primo numero plausibile dopo il titolo
            printed_page = int(
                numbers[0]
            )


            entries.append({
                "section":
                    section,
                "printed_page":
                    printed_page
            })


            break


    return entries


# ============================================================
# 6. TROVA SOMMARI NELLE PRIME PAGINE
# ============================================================

def find_document_toc(
    df_document
):

    rows = []


    for _, row in (
        df_document
        .sort_values(
            "page"
        )
        .iterrows()
    ):

        page = int(
            row[
                "page"
            ]
        )


        if page > TOC_FIRST_PAGES:
            continue


        toc_text = str(
            row.get(
                "toc_text",
                ""
            )
        )


        entries = (
            extract_toc_entries(
                toc_text
            )
        )


        # ====================================================
        # Deve contenere almeno 3 sezioni diverse.
        # Così una normale pagina non viene presa.
        # ====================================================

        sections_found = set(
            x[
                "section"
            ]
            for x in entries
        )


        if len(
            sections_found
        ) < 3:

            continue


        for entry in entries:

            rows.append({
                "toc_page":
                    page,
                "section":
                    entry[
                        "section"
                    ],
                "printed_page":
                    entry[
                        "printed_page"
                    ]
            })


    if not rows:

        return pd.DataFrame(
            columns=[
                "toc_page",
                "section",
                "printed_page"
            ]
        )


    return (
        pd.DataFrame(
            rows
        )
        .drop_duplicates()
        .reset_index(
            drop=True
        )
    )


# ============================================================
# 7. HEADING CANDIDATI
# ============================================================

def find_heading_candidates(
    df_document
):

    results = []


    for _, row in (
        df_document
        .sort_values(
            "page"
        )
        .iterrows()
    ):

        page = int(
            row[
                "page"
            ]
        )


        text = row[
            "text"
        ]


        for section in ALL_SECTIONS:

            score = heading_score(
                text,
                section
            )


            if (
                score
                >= MIN_HEADING_SCORE
            ):

                results.append({
                    "section":
                        section,
                    "page":
                        page,
                    "score":
                        score
                })


    return pd.DataFrame(
        results
    )


# ============================================================
# 8. STIMA OFFSET
# ============================================================

def estimate_offset(
    df_toc,
    df_candidates
):

    offsets = []


    if df_toc.empty:
        return None


    for _, toc_row in (
        df_toc.iterrows()
    ):

        section = (
            toc_row[
                "section"
            ]
        )


        printed = int(
            toc_row[
                "printed_page"
            ]
        )


        candidates = (
            df_candidates[
                df_candidates[
                    "section"
                ] == section
            ]
        )


        for _, candidate in (
            candidates.iterrows()
        ):

            physical = int(
                candidate[
                    "page"
                ]
            )


            diff = (
                physical
                - printed
            )


            # Offset realistico
            if abs(
                diff
            ) <= 20:

                offsets.append(
                    diff
                )


    if not offsets:

        return None


    return int(
        Counter(
            offsets
        )
        .most_common(
            1
        )[0][0]
    )


# ============================================================
# 9. RISOLUZIONE DAL SOMMARIO
# ============================================================

def resolve_from_toc(
    section,
    df_toc,
    df_candidates,
    offset
):

    toc_rows = (
        df_toc[
            df_toc[
                "section"
            ] == section
        ]
    )


    if toc_rows.empty:
        return None


    candidates = (
        df_candidates[
            df_candidates[
                "section"
            ] == section
        ]
        .copy()
    )


    best = None


    for _, toc_row in (
        toc_rows.iterrows()
    ):

        printed = int(
            toc_row[
                "printed_page"
            ]
        )


        expected = (
            printed
            + offset
        )


        local = candidates[
            (
                candidates[
                    "page"
                ]
                >= expected
                - HEADING_SEARCH_RADIUS
            )
            &
            (
                candidates[
                    "page"
                ]
                <= expected
                + HEADING_SEARCH_RADIUS
            )
        ].copy()


        if not local.empty:

            local[
                "distance"
            ] = (
                local[
                    "page"
                ]
                - expected
            ).abs()


            local = (
                local
                .sort_values(
                    [
                        "distance",
                        "score"
                    ],
                    ascending=[
                        True,
                        False
                    ]
                )
            )


            row = (
                local.iloc[
                    0
                ]
            )


            result = {
                "section":
                    section,
                "page":
                    int(
                        row[
                            "page"
                        ]
                    ),
                "source":
                    "toc+heading",
                "printed_page":
                    printed
            }


        else:

            result = {
                "section":
                    section,
                "page":
                    expected,
                "source":
                    "toc_only",
                "printed_page":
                    printed
            }


        if best is None:

            best = result


    return best


# ============================================================
# 10. FALLBACK HEADING
# ============================================================

def resolve_from_heading(
    section,
    df_candidates,
    total_pages
):

    candidates = (
        df_candidates[
            df_candidates[
                "section"
            ] == section
        ]
        .copy()
    )


    if candidates.empty:
        return None


    def plausible(
        page
    ):

        rel = (
            page
            / total_pages
        )


        if section == "Premessa":
            return (
                rel <= 0.40
            )


        if section == (
            "Prospetti contabili"
        ):

            return (
                rel <= 0.45
            )


        if section == (
            "Nota integrativa"
        ):

            return (
                0.03
                <= rel
                <= 0.70
            )


        if section == (
            "Rendiconto finanziario"
        ):

            return (
                rel >= 0.45
            )


        if section == (
            "Elenco titoli e immobili"
        ):

            return (
                rel >= 0.50
            )


        if section in {
            "Relazione Collegio Sindacale",
            "Relazione Società di Revisione",
            "Verbale assemblea"
        }:

            return (
                rel >= 0.75
            )


        if section == (
            "Relazione sulla gestione"
        ):

            return (
                rel <= 0.40
                or rel >= 0.55
            )


        return True


    candidates[
        "plausible"
    ] = (
        candidates[
            "page"
        ]
        .apply(
            plausible
        )
    )


    candidates = (
        candidates[
            candidates[
                "plausible"
            ]
        ]
        .copy()
    )


    if candidates.empty:
        return None


    candidates = (
        candidates
        .sort_values(
            [
                "score",
                "page"
            ],
            ascending=[
                False,
                True
            ]
        )
    )


    row = (
        candidates.iloc[
            0
        ]
    )


    return {
        "section":
            section,
        "page":
            int(
                row[
                    "page"
                ]
            ),
        "source":
            "heading_fallback",
        "printed_page":
            None
    }


# ============================================================
# 11. SEGMENTAZIONE
# ============================================================

def segment_document(
    df_document
):

    df_document = (
        df_document
        .sort_values(
            "page"
        )
        .copy()
    )


    total_pages = int(
        df_document[
            "page"
        ].max()
    )


    df_toc = (
        find_document_toc(
            df_document
        )
    )


    df_candidates = (
        find_heading_candidates(
            df_document
        )
    )


    offset = estimate_offset(
        df_toc,
        df_candidates
    )


    resolved = []


    for section in ALL_SECTIONS:

        result = None


        if offset is not None:

            result = (
                resolve_from_toc(
                    section,
                    df_toc,
                    df_candidates,
                    offset
                )
            )


        if result is None:

            result = (
                resolve_from_heading(
                    section,
                    df_candidates,
                    total_pages
                )
            )


        if result is not None:

            resolved.append(
                result
            )


    # ========================================================
    # Introduzione
    # ========================================================

    boundaries = [
        {
            "section":
                "Introduzione",
            "page":
                1,
            "source":
                "default",
            "printed_page":
                None
        }
    ]


    boundaries.extend(
        resolved
    )


    # ========================================================
    # Deduplica per sezione
    # ========================================================

    unique = {}


    for item in boundaries:

        section = item[
            "section"
        ]


        if section not in unique:

            unique[
                section
            ] = item


    boundaries = list(
        unique.values()
    )


    # ========================================================
    # Deduplica pagina
    # ========================================================

    priority = {
        "toc+heading": 3,
        "toc_only": 2,
        "heading_fallback": 1,
        "default": 0
    }


    boundaries = sorted(
        boundaries,
        key=lambda x: (
            x["page"],
            -priority[
                x["source"]
            ]
        )
    )


    clean_boundaries = []

    pages_used = set()


    for item in boundaries:

        page = int(
            item[
                "page"
            ]
        )


        if (
            page in pages_used
            and page != 1
        ):

            continue


        pages_used.add(
            page
        )


        clean_boundaries.append(
            item
        )


    boundaries = (
        clean_boundaries
    )


    # ========================================================
    # Assegnazione
    # ========================================================

    page_to_section = {}


    for i, boundary in enumerate(
        boundaries
    ):

        start = int(
            boundary[
                "page"
            ]
        )


        if (
            i + 1
            < len(
                boundaries
            )
        ):

            end = (
                int(
                    boundaries[
                        i + 1
                    ][
                        "page"
                    ]
                )
                - 1
            )


        else:

            end = (
                total_pages
            )


        for page in range(
            start,
            end + 1
        ):

            page_to_section[
                page
            ] = (
                boundary[
                    "section"
                ]
            )


    df_document[
        "section"
    ] = (
        df_document[
            "page"
        ]
        .map(
            page_to_section
        )
    )


    df_document[
        "section_transition"
    ] = (
        df_document[
            "section"
        ]
        !=
        df_document[
            "section"
        ]
        .shift(1)
    )


    df_document.loc[
        df_document.index[0],
        "section_transition"
    ] = True


    return (
        df_document,
        df_toc,
        offset,
        pd.DataFrame(
            boundaries
        )
    )


# ============================================================
# 12. ESECUZIONE
# ============================================================

segmented_documents = []

toc_segmentation_diagnostics = {}


print(
    "=" * 110
)

print(
    "SEGMENTAZIONE IBRIDA SOMMARIO + HEADING - V4"
)

print(
    "=" * 110
)


for year in sorted(
    df_pages[
        "year"
    ].unique()
):

    df_year = (
        df_pages[
            df_pages[
                "year"
            ] == year
        ]
        .copy()
    )


    (
        df_segmented,
        df_toc,
        offset,
        boundaries
    ) = segment_document(
        df_year
    )


    segmented_documents.append(
        df_segmented
    )


    toc_segmentation_diagnostics[
        int(year)
    ] = {
        "toc_entries":
            df_toc,
        "offset":
            offset,
        "boundaries":
            boundaries
    }


    print(
        f"\nBILANCIO {year}"
    )


    if df_toc.empty:

        print(
            "Sommario utilizzabile: NO"
        )

    else:

        print(
            "Sommario utilizzabile: SI"
        )

        display(
            df_toc
        )


    print(
        "Offset:",
        offset
    )


    print(
        "\nConfini:"
    )


    for _, row in (
        boundaries.iterrows()
    ):

        print(
            f"  p.{int(row['page']):<4} "
            f"{row['section']:<35} "
            f"| {row['source']}"
        )


# ============================================================
# 13. RICOSTRUZIONE df_pages
# ============================================================

df_pages = (
    pd.concat(
        segmented_documents,
        ignore_index=True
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
# 14. RIEPILOGO
# ============================================================

df_boundaries_summary = (
    df_pages[
        df_pages[
            "section_transition"
        ] == True
    ][
        [
            "year",
            "page",
            "section"
        ]
    ]
    .reset_index(
        drop=True
    )
)


print(
    "\n"
    + "=" * 110
)

print(
    "RIEPILOGO CONFINI"
)

print(
    "=" * 110
)


display(
    df_boundaries_summary
)