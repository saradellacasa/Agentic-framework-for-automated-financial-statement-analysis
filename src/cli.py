import argparse
import json
from pathlib import Path
from .ingestion import build_registry
from .extraction import extract_all, quality_report


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='stage', required=True)
    for name in ['import', 'extract']:
        cmd = sub.add_parser(name)
        cmd.add_argument('--pdf-dir', default='res/raw')
        cmd.add_argument('--ocr-dir', default='res/ocr')
        cmd.add_argument('--out', default='out/processed')
    args = parser.parse_args()
    registry = build_registry(args.pdf_dir, args.ocr_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'documents_registry.json').write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Indice 1 OK: {len(registry)} bilanci, anni {list(registry)}')
    if args.stage == 'extract':
        df = extract_all(registry)
        report = quality_report(df)
        df.to_pickle(out / 'df_pages.pkl')
        report[['year','source','page','page_extraction_method','n_chars','n_words','is_empty','is_very_short']].to_csv(out / 'quality.csv', index=False)
        print(f'Indice 2 (estrazione OCR) OK: {len(df)} pagine; output in {out}')
        print('NOTA: segmentazione strutturale e validazione Qwen non ancora migrate.')

if __name__ == '__main__':
    main()
