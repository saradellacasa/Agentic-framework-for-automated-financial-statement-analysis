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
│   └── df_pages_corretto_verifica_pdf.pkl        corrected segmentation (input of phases 03–10)
├── processed/                                     phase-2 checkpoints of the earlier run (see below)
├── artifacts/models/topic/                        Topic model used so far (compared with the original)
├── artifacts_segmentazione_corretta/             ← written by Part B (KB, indexes, status)
├── logs_segmentazione_corretta/                  ← written by Part B (one log per session)
└── risultati_tesi_segmentazione_corretta/        ← written by Part A (one folder per phase)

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
└── evaluation/                                    evaluation files of chapters 4–5 (listed below)
    └── e2e_rerun_manuale_<date>/                  ← written by Part C (only when enabled)
```

## Inputs of the pipeline (Part B)

| Phase | Path | Checks before use |
|---|---|---|
| setup | `TESI FINAL/inputs/raw/AnnualReport{2023,2024,2025}.pdf`, `inputs/ocr/ocr_{2023,2024,2025}.pkl`, `inputs/datasets/{topic_classifier,intent_classifier,intent_challenge}.csv` | must exist; copied into `data/` of the runtime. The registry `data/processed/documents_registry.json` is rebuilt with `python -m src.cli import` and must point to existing PDFs. |
| 02 | `TESI FINAL/test_segmentazione_2025/df_pages_corretto_verifica_pdf.pkl` | 939 pages (309 / 314 / 316) without duplicates; expected columns; the 30 section boundaries equal to those of the thesis. If `TESI FINAL/processed/df_pages_final.pkl` exists: identical texts, the `method` column is kept, sections changed on 286 pages (90 in 2024, 196 in 2025). |
| 05 | `TESI/final_artifacts/classifiers/topic/` | files present; the 13 labels equal to those of phase 05 in `labels.json` and `config.json`; 13-class head; complete `model.safetensors`; no missing or randomly initialized weight on loading. |
| 05 | `TESI FINAL/artifacts/models/topic/` | compared with the original by SHA256, on the file and on the weights alone (name, dtype, shape and content of every tensor). Used only if the weights are identical; otherwise the original is loaded with its own tokenizer. Never modified. |
| 06 | `TESI/final_artifacts/classifiers/intent/` | files present; the 6 labels equal in `labels.json` and `config.json`; 6-class head; complete `model.safetensors`; weights different from the re-trained model of the earlier run; no missing or randomly initialized weight. Optional `EXPECTED_INTENT_SHA256` (notebook) / `--intent-sha256` (CLI): without it the checks prove that the checkpoint has the right structure and is not the re-trained one, not that it is exactly the thesis file. |
| 09 | `TESI/visual_page_screening_{2023,2024,2025}.csv`, `TESI/visual_descriptions_kb.csv`, `TESI/table_localization_map_final.csv`, `TESI/localized_table_crops/` | screening must be complete (309 / 314 / 316 pages) and the visual KB present: phase 09 reuses them and never repeats the Qwen screening. |

If a check fails, execution stops with the reason. Phase 02 is never re-run and no training starts. After phase 03 the counts must be **1,439 initial chunks, 93 excluded, 1,346 final** (also per year), otherwise the run stops before writing `df_kb.pkl`.

The output folder `artifacts_segmentazione_corretta/` remembers which inputs built it (`input_verificati.json`): it refuses different inputs, and the code refuses the artifact folders of the earlier run.

To compare the two Topic checkpoints by hand in a Colab cell:

```bash
!sha256sum "/content/drive/MyDrive/TESI/final_artifacts/classifiers/topic/model.safetensors" "/content/drive/MyDrive/TESI FINAL/artifacts/models/topic/model.safetensors"
```

## Files read by Part A (verification)

A missing file makes the corresponding result `MANCANTE` (*missing*); it is never replaced by another value. Phase 00 of Part A lists all of them with a present/absent flag (`file_attesi_per_fase.csv`).

| Phase | Path | Used for |
|---|---|---|
| 07 | `TESI/retrieval_validation_30_reviewed.csv` | A/B validation and Table 3.2 (30 hand-reviewed validation questions) |
| 07 | `TESI/qrels_calibration_12_queries.csv` | historical 12-question calibration set (independence checks) |
| 07 | `TESI/evaluation/QRELS_60_CT_CORREZIONI_PDF_CONFERMATE.csv` | ground truth of the textual retrieval (Tables 4.3–4.4) |
| 07 | `TESI/evaluation/retrieval_source_judgments_900_provisional.csv` | saved BM25 / hybrid rankings (Table 4.3) |
| 07 | `TESI/evaluation/text_evidence_selection_results.csv` | saved candidate pool and final selection (Table 4.4) |
| 09 | `TESI/evaluation/visual_retrieval_benchmark_30_revisionato.csv` | the 30 visual-retrieval questions (Table 4.5) |
| 09 | `TESI/evaluation/visual_retrieval_qrels_pdf_confirmed_targeted.csv` | relevant pages confirmed on the PDFs (Table 4.5) |
| 09 | `TESI/evaluation/visual_retrieval_results_30.jsonl` | saved visual rankings; the latest run per question is used (Table 4.5) |
| 10 | `TESI/routing_benchmark_120_verifica_bilanci.csv` | the 120 routing questions |
| 10 | `TESI/evaluation/routing_predictions_provisional.csv` | saved routing predictions (Table 4.2, Figure 4.3) |
| 11 | `TESI/evaluation/e2e_thesis_corrected_v3/benchmark_30_v3.csv` | the 30 end-to-end questions of the thesis (also the input of Part C) |
| 11 | `TESI/evaluation/e2e_thesis_corrected_v3/judge_scores_30_v3.csv` | saved Gemini scores (Table 4.6) |
| 11 | `TESI/evaluation/e2e_thesis_corrected_v3/judgments_30_v3.jsonl`, `responses_30_v3.jsonl` | raw judgments and answers, checked against the scores |
| 11 | `TESI/evaluation/e2e_showcase_4_5_4/showcase_15_v3_runs.jsonl` | case studies of §4.5.4 |
| 12 | `TESI/evaluation/latenza_L4/latency_records_L4.jsonl` (or the results zip in the same folder) | raw latency records (Tables 5.1–5.2) |
| 05–06 | `TESI/final_artifacts/classifiers/{topic,intent}/config.json` and weights | inference-only recomputation of the classifier metrics |

The classifier datasets (`inputs/datasets/*.csv`) are compared with known SHA256 values; a different hash is reported as `ATTENZIONE` (*warning*).

## Outputs

| Folder | Written by | Content |
|---|---|---|
| `TESI FINAL/artifacts_segmentazione_corretta/` | Part B | `df_kb.pkl`, `text_index.faiss`, `visual_index.faiss`, `execution_status.json` (informative only), `input_verificati.json` |
| `TESI FINAL/logs_segmentazione_corretta/pipeline_<date>.log` | Part B | log of the session; Part A splits it by phase |
| `TESI FINAL/risultati_tesi_segmentazione_corretta/NN_<phase>/` | Part A | `report_fase_NN.pdf`, `LEGGIMI.md` (file guide), `confronto_tesi.csv` (comparison with the origin of every value), `input_usati.csv`, `stato_output.csv`; the previous content goes to `_archivio/` |
| `TESI FINAL/risultati_tesi_segmentazione_corretta/` (root) | Part A | `INDICE_risultati_tesi.pdf`, `indice_risultati.csv`, `provenienza_metriche.csv`, `input_usati.csv`, `ambiente_esecuzione.json`; `_tracciabilita/` keeps files that are not presented as results |
| `TESI/evaluation/e2e_rerun_manuale_<date>/` | Part C | `qwen_responses_30.jsonl`, `routing_visual_audit_30.csv`, `evidence_packets/`, `gemini_judgments_30.jsonl`, `e2e_30_all_results.csv`, `e2e_30_category_metrics.csv`, `frozen_manifest_30.csv`, SHA256 of the benchmark |

Part A never writes into `TESI/`. Part C writes only inside its own new folder.

## Artifacts of the earlier run: do not reuse

An earlier execution (commit `558457c`) used a segmentation with wrong sections on 286 pages and a re-trained Intent classifier. Its files are kept on Drive, untouched, but **must not be reused** as results:

| File or folder (in `TESI FINAL/`) | Why |
|---|---|
| `processed/df_pages_final.pkl` (and `df_pages_2_3.pkl`, if present) | wrong sections on 286 pages; kept only to compare the texts |
| `processed/df_pages_final__structure_boundaries_final.pkl`, `__df_llm_validation.pkl`, `__df_llm_corrections.pkl`, `df_pages_segmented*.pkl`, `df_pages_structurally_checked*.pkl` | intermediate steps of the old segmentation; marked `ATTENZIONE` in the reports |
| `artifacts/df_kb.pkl` | contains `section`, `title`, `chunk_type` and the financial metadata derived from them |
| `artifacts/text_index.faiss` | the embedded text includes SECTION and CONTENT TYPE |
| `artifacts/execution_status.json`, `last_completed_stage.txt` | describe the old run |
| `artifacts/models/intent/` (with `training/`) | re-trained model, not the thesis one |
| `logs/pipeline_*.log` | outputs of phases 03–10 with the old metadata and Intent model; only values that do not depend on the sections may be taken from them, and this must be declared |
| answers, comparisons or tests produced by the old pipeline; the whole `risultati_tesi/` folder if generated by the previous version | depend on the old metadata or Intent model; new reports go to `risultati_tesi_segmentazione_corretta/` |

**Reusable:** PDFs, OCR and datasets; the visual files in `TESI/` (screening, `visual_descriptions_kb.csv`, table maps and crops), because they derive from the page images and their prompts include at most the page number; the evaluation files of the thesis in `TESI/evaluation/`.

`artifacts/visual_index.faiss` does not depend on the sections (embeddings of year, page and description), but phase 09 rebuilds it in memory anyway and saves the new copy in `artifacts_segmentazione_corretta/`. `artifacts/models/topic/` does not depend on the segmentation; it is used only if its weights are identical to the original.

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
