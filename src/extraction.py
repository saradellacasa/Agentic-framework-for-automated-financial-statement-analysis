"""Indice 2, estrazione nativa+OCR: porting delle funzioni del notebook."""
from pathlib import Path
import pandas as pd
import pymupdf as fitz
from PIL import Image
import pytesseract

MIN_NATIVE_PAGE_CHARS = 60
OCR_DPI = 200


def load_existing_ocr(ocr_path):
    if ocr_path is None or not Path(ocr_path).is_file():
        return None
    path = Path(ocr_path)
    if path.suffix.lower() == '.pkl':
        df = pd.read_pickle(path)  # Solo OCR pickle fidati: pickle può eseguire codice.
    elif path.suffix.lower() == '.csv':
        df = pd.read_csv(path)
    else:
        raise ValueError(f'Formato OCR non supportato: {path}')
    if 'page' not in df:
        df['page'] = range(1, len(df) + 1)
    if 'text' not in df:
        raise ValueError(f'Colonna text mancante: {path}')
    return df[['page', 'text']].copy()


def ocr_single_page(page, dpi=OCR_DPI):
    zoom = dpi / 72
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    img = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
    return pytesseract.image_to_string(img, lang='ita')


def extract_hybrid_pdf(pdf_path):
    rows = []
    with fitz.open(pdf_path) as doc:
        for i, page in enumerate(doc):
            native = (page.get_text('text') or '').strip()
            if len(native) >= MIN_NATIVE_PAGE_CHARS:
                text, method = native, 'native'
            else:
                ocr = ocr_single_page(page).strip()
                text, method = '\n'.join(p for p in (native, ocr) if p), 'native_plus_ocr'
            rows.append({'page': i + 1, 'text': text, 'page_extraction_method': method})
    return pd.DataFrame(rows)


def process_document_adaptive(year, document_info):
    cached = load_existing_ocr(document_info.get('ocr_path'))
    if cached is not None:
        print("cached")
        df = cached.copy()
        df['page_extraction_method'] = 'ocr_cached'
        method = 'ocr_cached'
    else:
        print("not cached")
        df = extract_hybrid_pdf(document_info['pdf_path'])
        method = 'hybrid_native_ocr'
    df['year'] = int(year)
    df['source'] = document_info['document_name']
    df['extraction_method'] = method
    return df[['year','source','page','text','extraction_method','page_extraction_method']].copy()


def extract_all(registry):
    frames = [process_document_adaptive(year, registry[year]) for year in sorted(registry)]
    return pd.concat(frames, ignore_index=True).sort_values(['year', 'page']).reset_index(drop=True)


def quality_report(df):
    data = df.copy()
    data['text'] = data['text'].fillna('').astype(str)
    data['n_chars'] = data['text'].str.len()
    data['n_words'] = data['text'].str.split().str.len()
    data['is_empty'] = data['n_chars'] == 0
    data['is_very_short'] = data['n_chars'] < 50
    return data
