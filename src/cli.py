"""CLI for phases 01-02: python -m src.cli <stage> (import, extract, segment, validate, qwen-validate, analyze)."""
import argparse
from .pipeline import run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["import", "extract", "segment", "validate", "qwen-validate", "analyze"])
    parser.add_argument("--pdf-dir", default="data/raw")
    parser.add_argument("--ocr-dir", default="data/ocr")
    parser.add_argument("--out", default="data/processed")
    args = parser.parse_args()
    run(args.stage, args.pdf_dir, args.ocr_dir, args.out)


if __name__ == "__main__":
    main()
