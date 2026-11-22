"""Original notebook cell 16; migrated without changing algorithms.
Requires stage runner context; not intended for standalone import.
"""
# ============================================================
# 2.2B OCR SOMMARI CON CANDIDATA ±1
# ============================================================
#
# Strategia:
#
# 1. OCR leggero sulle prime pagine
# 2. trova la pagina con score più alto
# 3. aggiunge pagina precedente e successiva
# 4. OCR forte SOLO su quel blocco
#
# NON modifica df_pages["text"]
# CREA / AGGIORNA df_pages["toc_text"]
# ============================================================

import fitz
import pytesseract
import re
import pandas as pd

from PIL import (
    Image,
    ImageOps,
    ImageEnhance
)

from io import BytesIO


# ============================================================
# 1. CONFIGURAZIONE
# ============================================================

FAST_SCAN_PAGES = 12

FAST_DPI = 170

STRONG_DPI = 400


# ============================================================
# 2. LINGUA OCR
# ============================================================

available_languages = (
    pytesseract.get_languages(
        config=""
    )
)


if (
    "ita" in available_languages
    and "eng" in available_languages
):

    OCR_LANGUAGE = "ita+eng"

elif "ita" in available_languages:

    OCR_LANGUAGE = "ita"

else:

    OCR_LANGUAGE = "eng"


print(
    "Lingua OCR sommari:",
    OCR_LANGUAGE
)


# ============================================================
# 3. SCORE SOMMARIO
# ============================================================

TOC_KEYWORDS = [
    "prospetti",
    "contabili",
    "nota",
    "integrativa",
    "allegati",
    "rendiconto",
    "finanziario",
    "elenco",
    "titoli",
    "immobili"
]


def score_toc_text(
    text
):

    text = str(
        text
    )

    norm = (
        text
        .lower()
        .replace("\n", " ")
    )


    score = 0.0


    # --------------------------------------------------------
    # Keyword
    # --------------------------------------------------------

    for keyword in TOC_KEYWORDS:

        if keyword in norm:

            score += 20


    # --------------------------------------------------------
    # Numeri plausibili di pagina
    # --------------------------------------------------------

    numbers = re.findall(
        r"\b([1-9]\d{0,2})\b",
        norm
    )


    score += min(
        len(numbers),
        12
    ) * 3


    # --------------------------------------------------------
    # Sequenze di puntini
    # --------------------------------------------------------

    dot_groups = re.findall(
        r"\.{3,}",
        text
    )


    score += (
        len(dot_groups)
        * 15
    )


    # --------------------------------------------------------
    # Bonus combinazioni forti
    # --------------------------------------------------------

    if (
        "prospetti" in norm
        and "contabili" in norm
    ):

        score += 20


    if (
        "nota" in norm
        and "integrativa" in norm
    ):

        score += 20


    if (
        "rendiconto" in norm
        and "finanziario" in norm
    ):

        score += 20


    if (
        "elenco" in norm
        and "titoli" in norm
    ):

        score += 20


    return float(
        score
    )


# ============================================================
# 4. RENDER PAGINA
# ============================================================

def render_pdf_page(
    pdf_path,
    page_number,
    dpi
):

    doc = fitz.open(
        pdf_path
    )


    page = doc.load_page(
        page_number - 1
    )


    pix = page.get_pixmap(
        dpi=dpi,
        alpha=False
    )


    image = Image.open(
        BytesIO(
            pix.tobytes(
                "png"
            )
        )
    )


    doc.close()


    return image


# ============================================================
# 5. PREPROCESS
# ============================================================

def preprocess_image(
    image,
    contrast=1.8
):

    image = ImageOps.grayscale(
        image
    )


    image = ImageOps.autocontrast(
        image
    )


    image = (
        ImageEnhance.Contrast(
            image
        )
        .enhance(
            contrast
        )
    )


    return image


# ============================================================
# 6. OCR LEGGERO
# ============================================================

def fast_ocr_page(
    pdf_path,
    page_number
):

    image = render_pdf_page(
        pdf_path,
        page_number,
        FAST_DPI
    )


    image = preprocess_image(
        image,
        contrast=1.5
    )


    text = (
        pytesseract.image_to_string(
            image,
            lang=OCR_LANGUAGE,
            config="--oem 3 --psm 11"
        )
        .strip()
    )


    return text


# ============================================================
# 7. OCR FORTE
# ============================================================

def strong_ocr_page(
    pdf_path,
    page_number
):

    image = render_pdf_page(
        pdf_path,
        page_number,
        STRONG_DPI
    )


    image = preprocess_image(
        image,
        contrast=2.0
    )


    width, height = image.size


    # ========================================================
    # A. PAGINA INTERA
    # ========================================================

    full_text = (
        pytesseract.image_to_string(
            image,
            lang=OCR_LANGUAGE,
            config="--oem 3 --psm 6"
        )
        .strip()
    )


    # ========================================================
    # B. CROP CENTRALE
    # ========================================================

    center_crop = image.crop(
        (
            int(width * 0.08),
            int(height * 0.20),
            int(width * 0.95),
            int(height * 0.75)
        )
    )


    center_text = (
        pytesseract.image_to_string(
            center_crop,
            lang=OCR_LANGUAGE,
            config="--oem 3 --psm 6"
        )
        .strip()
    )


    # ========================================================
    # C. CROP CENTRO-DESTRA
    # ========================================================

    right_crop = image.crop(
        (
            int(width * 0.30),
            int(height * 0.20),
            int(width * 0.98),
            int(height * 0.75)
        )
    )


    right_text = (
        pytesseract.image_to_string(
            right_crop,
            lang=OCR_LANGUAGE,
            config="--oem 3 --psm 6"
        )
        .strip()
    )


    candidates = [
        full_text,
        center_text,
        right_text
    ]


    best_text = max(
        candidates,
        key=score_toc_text
    )


    return best_text


# ============================================================
# 8. CREA / RESET toc_text
# ============================================================

df_pages[
    "toc_text"
] = ""


# ============================================================
# 9. FASE 1
# OCR LEGGERO PRIME PAGINE
# ============================================================

fast_scan_rows = []


print(
    "=" * 110
)

print(
    "FASE 1 - OCR LEGGERO E SCORE"
)

print(
    "=" * 110
)


for year in sorted(
    df_pages[
        "year"
    ].unique()
):

    year = int(
        year
    )


    print(
        f"\nBILANCIO {year}"
    )


    # ========================================================
    # 2022
    #
    # Il testo nativo è già affidabile.
    # Cerchiamo gli indici direttamente fino a p80.
    # ========================================================

    if year == 2022:

        df_scan = (
            df_pages[
                (
                    df_pages[
                        "year"
                    ] == year
                )
                &
                (
                    df_pages[
                        "page"
                    ] <= 80
                )
            ]
            .copy()
        )


        for _, row in (
            df_scan.iterrows()
        ):

            page_number = int(
                row[
                    "page"
                ]
            )


            text = str(
                row[
                    "text"
                ]
            )


            score = (
                score_toc_text(
                    text
                )
            )


            fast_scan_rows.append({
                "year":
                    year,
                "page":
                    page_number,
                "score":
                    score,
                "fast_text":
                    text,
                "source":
                    "native"
            })


        continue


    # ========================================================
    # 2023-2025
    # OCR leggero prime 12 pagine
    # ========================================================

    pdf_path = (
        documents_registry[
            year
        ][
            "pdf_path"
        ]
    )


    for page_number in range(
        1,
        FAST_SCAN_PAGES + 1
    ):

        try:

            fast_text = (
                fast_ocr_page(
                    pdf_path,
                    page_number
                )
            )


            score = (
                score_toc_text(
                    fast_text
                )
            )


            fast_scan_rows.append({
                "year":
                    year,
                "page":
                    page_number,
                "score":
                    score,
                "fast_text":
                    fast_text,
                "source":
                    "fast_ocr"
            })


            print(
                f"  p.{page_number:<3} "
                f"score={score:.1f}"
            )


        except Exception as e:

            print(
                f"  p.{page_number:<3} "
                f"ERRORE: {e}"
            )


# ============================================================
# 10. DATAFRAME SCAN
# ============================================================

df_toc_fast_scan = (
    pd.DataFrame(
        fast_scan_rows
    )
)


# ============================================================
# 11. TROVA PAGINA MIGLIORE
#     + PAGINA PRECEDENTE E SUCCESSIVA
# ============================================================

candidate_rows = []


print(
    "\n"
    + "=" * 110
)

print(
    "PAGINE CANDIDATE PER OCR FORTE"
)

print(
    "=" * 110
)


for year in sorted(
    df_toc_fast_scan[
        "year"
    ].unique()
):

    df_year = (
        df_toc_fast_scan[
            df_toc_fast_scan[
                "year"
            ] == year
        ]
        .copy()
    )


    print(
        f"\nBILANCIO {year}"
    )


    # ========================================================
    # 2022
    #
    # Manteniamo le due migliori pagine native,
    # perché sappiamo che possono esserci più indici.
    # ========================================================

    if year == 2022:

        best_native = (
            df_year
            .sort_values(
                "score",
                ascending=False
            )
            .head(2)
        )


        for _, row in (
            best_native.iterrows()
        ):

            candidate_rows.append({
                "year":
                    year,
                "page":
                    int(
                        row[
                            "page"
                        ]
                    ),
                "initial_score":
                    float(
                        row[
                            "score"
                        ]
                    ),
                "candidate_reason":
                    "top_native"
            })


            print(
                f"  p.{int(row['page']):<3} "
                f"score={row['score']:.1f} "
                f"| native"
            )


        continue


    # ========================================================
    # 2023-2025
    # prende la pagina con score più alto
    # ========================================================

    best_row = (
        df_year
        .sort_values(
            "score",
            ascending=False
        )
        .iloc[0]
    )


    best_page = int(
        best_row[
            "page"
        ]
    )


    # ========================================================
    # ±1
    # ========================================================

    candidate_pages = sorted(
        set([
            max(
                1,
                best_page - 1
            ),
            best_page,
            min(
                FAST_SCAN_PAGES,
                best_page + 1
            )
        ])
    )


    for page_number in (
        candidate_pages
    ):

        scan_match = (
            df_year[
                df_year[
                    "page"
                ] == page_number
            ]
        )


        if scan_match.empty:
            continue


        initial_score = float(
            scan_match.iloc[0][
                "score"
            ]
        )


        if page_number == best_page:

            reason = (
                "best_score"
            )

        elif page_number < best_page:

            reason = (
                "previous_page"
            )

        else:

            reason = (
                "next_page"
            )


        candidate_rows.append({
            "year":
                year,
            "page":
                page_number,
            "initial_score":
                initial_score,
            "candidate_reason":
                reason
        })


        print(
            f"  p.{page_number:<3} "
            f"score={initial_score:.1f} "
            f"| {reason}"
        )


df_toc_candidates = (
    pd.DataFrame(
        candidate_rows
    )
)


# ============================================================
# 12. FASE 2
# OCR FORTE SOLO SUI CANDIDATI
# ============================================================

print(
    "\n"
    + "=" * 110
)

print(
    "FASE 2 - OCR FORTE SOLO SUI CANDIDATI"
)

print(
    "=" * 110
)


strong_results = []


for _, candidate in (
    df_toc_candidates
    .iterrows()
):

    year = int(
        candidate[
            "year"
        ]
    )


    page_number = int(
        candidate[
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
            ] == page_number
        )
    )


    # ========================================================
    # 2022
    # testo nativo
    # ========================================================

    if year == 2022:

        native_text = str(
            df_pages.loc[
                mask,
                "text"
            ].iloc[0]
        )


        final_score = (
            score_toc_text(
                native_text
            )
        )


        df_pages.loc[
            mask,
            "toc_text"
        ] = native_text


        strong_results.append({
            "year":
                year,
            "page":
                page_number,
            "final_score":
                final_score,
            "source":
                "native"
        })


        print(
            f"{year} p.{page_number}: "
            f"native "
            f"| score={final_score:.1f}"
        )


        continue


    pdf_path = (
        documents_registry[
            year
        ][
            "pdf_path"
        ]
    )


    try:

        strong_text = (
            strong_ocr_page(
                pdf_path,
                page_number
            )
        )


        strong_score = (
            score_toc_text(
                strong_text
            )
        )


        # ====================================================
        # Recupera OCR leggero
        # ========================================================

        fast_match = (
            df_toc_fast_scan[
                (
                    df_toc_fast_scan[
                        "year"
                    ] == year
                )
                &
                (
                    df_toc_fast_scan[
                        "page"
                    ] == page_number
                )
            ]
        )


        if not fast_match.empty:

            fast_text = str(
                fast_match.iloc[0][
                    "fast_text"
                ]
            )


            fast_score = (
                score_toc_text(
                    fast_text
                )
            )

        else:

            fast_text = ""

            fast_score = 0.0


        # ====================================================
        # Sceglie il migliore tra OCR leggero e forte
        # ========================================================

        if (
            strong_score
            >= fast_score
        ):

            best_text = (
                strong_text
            )

            final_score = (
                strong_score
            )

            source = (
                "strong_ocr"
            )

        else:

            best_text = (
                fast_text
            )

            final_score = (
                fast_score
            )

            source = (
                "fast_ocr"
            )


        df_pages.loc[
            mask,
            "toc_text"
        ] = best_text


        strong_results.append({
            "year":
                year,
            "page":
                page_number,
            "final_score":
                final_score,
            "source":
                source
        })


        print(
            f"{year} p.{page_number}: "
            f"{source} "
            f"| score={final_score:.1f}"
        )


    except Exception as e:

        print(
            f"{year} p.{page_number}: "
            f"ERRORE {e}"
        )


# ============================================================
# 13. RISULTATI FINALI OCR
# ============================================================

df_toc_strong_results = (
    pd.DataFrame(
        strong_results
    )
)


print(
    "\n"
    + "=" * 110
)

print(
    "RISULTATI FINALI PAGINE CANDIDATE"
)

print(
    "=" * 110
)


display(
    df_toc_strong_results
    .sort_values(
        [
            "year",
            "final_score"
        ],
        ascending=[
            True,
            False
        ]
    )
)


print(
    "\nOCR mirato completato."
)

print(
    "df_pages['text'] NON è stato modificato."
)