import os
import pandas as pd
import pytesseract
from PIL import Image
import fitz


OCR_DPI = 200
MIN_NATIVE_PAGE_CHARS = 60


def load_existing_ocr(ocr_path):
    if ocr_path is None:
        return None
    if not os.path.isfile(ocr_path):
        return None
    ext = os.path.splitext(ocr_path)[1].lower()
    if ext == ".pkl":
        df = pd.read_pickle(ocr_path)
    elif ext == ".csv":
        df = pd.read_csv(ocr_path)
    else:
        raise ValueError(
            f"Formato OCR non supportato: {ocr_path}"
        )
    if "page" not in df.columns:
        df["page"] = range(1, len(df) + 1)
    if "text" not in df.columns:
        raise ValueError(
            f"{ocr_path} non contiene la colonna 'text'."
        )
    return df[
        ["page", "text"]
    ].copy()


def ocr_single_page(page, dpi=OCR_DPI):
    zoom = dpi / 72
    matrix = fitz.Matrix(
        zoom,
        zoom
    )
    pix = page.get_pixmap(
        matrix=matrix,
        alpha=False
    )
    image = Image.frombytes(
        "RGB",
        [pix.width, pix.height],
        pix.samples
    )
    text = pytesseract.image_to_string(
        image,
        lang="ita"
    )
    return text


def extract_hybrid_pdf(pdf_path, debug=False):
    doc = fitz.open(pdf_path)
    rows = []
    native_pages = 0
    hybrid_pages = 0
    for page_idx, page in enumerate(doc):
        native_text = (
            page.get_text("text") or ""
        ).strip()
        if len(native_text) >= MIN_NATIVE_PAGE_CHARS:
            final_text = native_text
            page_method = "native"
            native_pages += 1
        else:
            ocr_text = ocr_single_page(
                page
            ).strip()
            parts = []
            if native_text:
                parts.append(native_text)
            if ocr_text:
                parts.append(ocr_text)
            final_text = "\n".join(parts)
            page_method = "native_plus_ocr"
            hybrid_pages += 1
        rows.append({
            "page": page_idx + 1,
            "text": final_text,
            "page_extraction_method": page_method
        })
    doc.close()
    if debug:
        print(
            f"   Pagine solo native: {native_pages}"
        )
        print(
            f"   Pagine native + OCR: {hybrid_pages}"
        )
    return pd.DataFrame(rows)



def process_document_adaptive(year, document_info, debug=False):
    pdf_path = document_info["pdf_path"]
    document_name = document_info[
        "document_name"
    ]
    ocr_path = document_info.get(
        "ocr_path"
    )
    print("\n" + "=" * 90)
    print(
        f"ANNO {year} | {document_name}"
    )
    print("=" * 90)
    df_cached = load_existing_ocr(
        ocr_path
    )
    if df_cached is not None:
        if debug:
            print(
                f"OCR già disponibile: {ocr_path}"
            )
            print(
                "-> Carico OCR esistente."
            )
            print(
                "-> Tesseract NON viene rilanciato."
            )
        df_document = (
            df_cached.copy()
        )
        df_document[
            "page_extraction_method"
        ] = "ocr_cached"
        extraction_method = (
            "ocr_cached"
        )
    else:
        if debug:
            print(
                "Nessun OCR preesistente."
            )

            print(
                "-> Estrazione adattiva pagina per pagina."
            )
        df_document = extract_hybrid_pdf(
            pdf_path
        )
        extraction_method = (
            "hybrid_native_ocr"
        )
    df_document["year"] = int(
        year
    )
    df_document["source"] = (
        document_name
    )
    df_document[
        "extraction_method"
    ] = extraction_method
    df_document = df_document[
        [
            "year",
            "source",
            "page",
            "text",
            "extraction_method",
            "page_extraction_method"
        ]
    ].copy()
    if debug:
        print(
            f"Metodo finale documento: "
            f"{extraction_method}"
        )
        print(
            f"Pagine: {len(df_document)}"
        )
    return df_document


def exctract_ocr(documents_registry, debug=False):
    all_documents = []
    for year in sorted(
        documents_registry.keys()
    ):

        df_year = process_document_adaptive(
            year=year,
            document_info=documents_registry[
                year
            ]
        )

        all_documents.append(
            df_year
        )


    # ============================================================
    # 7. DATAFRAME COMPLETO
    # ============================================================

    df_pages = pd.concat(
        all_documents,
        ignore_index=True
    )


    df_pages = (
        df_pages
        .sort_values(
            ["year", "page"]
        )
        .reset_index(drop=True)
    )


    if debug:
        print("\n" + "=" * 90)
        print("RIEPILOGO ESTRAZIONE")
        print("=" * 90)


        summary_extraction = (
            df_pages
            .groupby(
                [
                    "year",
                    "extraction_method",
                    "page_extraction_method"
                ]
            )
            .size()
            .reset_index(
                name="n_pages"
            )
        )


        display(
            summary_extraction
        )

    return df_pages