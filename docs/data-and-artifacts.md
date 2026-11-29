# Data, checkpoints and artifacts

None of the files below is in the repository: PDFs, OCR outputs, datasets, model weights, indexes and evaluation files live in two Google Drive folders. This page lists **every external file the code expects**, at the exact path it looks for, with the checks it must pass.

Paths are relative to `/content/drive/MyDrive/` (the Colab mount point). The two roots are configurable: `Paths(project, final, tesi)` in `src/results/paths.py`, `--final` / `--tesi` for `python -m src.results.export`, `--drive-root` for `python -m src.full_pipeline`. File and folder names must not be changed.

## Drive layout

```
TESI FINAL/
├── inputs/
│   ├── raw/        AnnualReport2023.pdf  AnnualReport2024.pdf  AnnualReport2025.pdf
│   ├── ocr/        ocr_2023.pkl  ocr_2024.pkl  ocr_2025.pkl
│   └── datasets/   topic_classifier.csv  intent_classifier.csv  intent_challenge.csv
├── test_segmentazione_2025/
│   └── df_pages_corretto_verifica_pdf.pkl        
├── processed/                                    
├── artifacts/models/topic/                       
├── artifacts_segmentazione_corretta/             
├── logs_segmentazione_corretta/                 
└── risultati_tesi_segmentazione_corretta/        

TESI/
├── final_artifacts/classifiers/topic/             original Topic classifier of the thesis
├── final_artifacts/classifiers/intent/            original Intent classifier of the thesis
├── visual_page_screening_2023.csv  …_2024.csv  …_2025.csv
├── visual_descriptions_kb.csv
├── table_localization_map_final.csv
├── localized_table_crops/
├── retrieval_validation_30_reviewed.csv
├── qrels_calibration_12_queries.csv
├── routing_benchmark_120_verifica_bilanci.csv
└── evaluation/                                    
    └── e2e_rerun_manuale_<date>/                  
```
## Local layout for the command line

`src.cli` and `src.full_pipeline` default to a `data/` folder in the repository root (ignored by Git):

```
data/
├── raw/        AnnualReport2023.pdf  AnnualReport2024.pdf  AnnualReport2025.pdf
├── ocr/        ocr_2023.pkl  ocr_2024.pkl  ocr_2025.pkl        (optional: reuse the saved OCR)
├── datasets/   topic_classifier.csv  intent_classifier.csv  intent_challenge.csv
└── processed/  documents_registry.json, phase-2 checkpoints (df_pages_final.pkl, …)
```

If `data/processed/df_pages_final.pkl` and `documents_registry.json` exist, OCR is not repeated. All `.pkl` files are pickles: load only files you trust.
