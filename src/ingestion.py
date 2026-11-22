"""Indice 1: discovery PDF e associazione OCR, senza input interattivi Colab."""
from pathlib import Path
import re


def extract_year_from_filename(filename: str) -> int:
    match = re.search(r'(20\d{2})', Path(filename).name)
    if not match:
        raise ValueError(f'Anno non trovato nel nome: {filename}')
    return int(match.group(1))


def build_registry(pdf_dir: str | Path, ocr_dir: str | Path | None = None) -> dict[int, dict]:
    pdf_dir = Path(pdf_dir)
    if not pdf_dir.is_dir():
        raise FileNotFoundError(f'Cartella PDF inesistente: {pdf_dir}')
    registry = {}
    for pdf in sorted(pdf_dir.glob('*.pdf')):
        year = extract_year_from_filename(pdf.name)
        if year in registry:
            raise ValueError(f'Due PDF per l’anno {year}: {registry[year]["pdf_path"]}, {pdf}')
        ocr_candidates = []
        if ocr_dir and Path(ocr_dir).exists():
            for p in Path(ocr_dir).iterdir():
                if p.suffix.lower() in ('.csv', '.pkl'):
                    try:
                        if extract_year_from_filename(p.name) == year:
                            ocr_candidates.append(p)
                    except ValueError:
                        continue
        if len(ocr_candidates) > 1:
            raise ValueError(f'OCR multipli per {year}: {ocr_candidates}')
        registry[year] = dict(year=year, pdf_path=str(pdf.resolve()), document_name=pdf.name,
                              ocr_path=str(ocr_candidates[0].resolve()) if ocr_candidates else None)
    if not registry:
        raise ValueError(f'Nessun PDF trovato in {pdf_dir}')
    return registry
