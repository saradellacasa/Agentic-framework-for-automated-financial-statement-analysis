# Architecture and migration status

**Status:** a source-faithful migration bridge from the thesis notebook, not an independent stage-by-stage pipeline.

## Phases and modules

| Phase | Thesis | Module | Role |
|---|---|---|---|
| 01 | §3.1 | `src/ingestion.py`, `src/pipeline.py` (`import`) | discover the three PDFs, associate the OCR files, write `documents_registry.json` |
| 02 | §3.3.1–3.3.2 | `src/extraction.py`, `src/stage2/` (`extract`, `segment`, `validate`, `qwen-validate`, `analyze`) | native text + OCR, ToC-based hybrid segmentation, structural validation, Qwen-assisted correction of alerts, exploratory analysis |
| 03 | §3.3.3 | `src/operational/03_knowledge_base.py` | chunking, conservative cleaning, structural and financial metadata (1,346 chunks) |
| 04 | §3.4.1 | `04_text_index.py` | MiniLM embeddings, FAISS and BM25 indexes |
| 05 | §4.2 | `05_topic_classifier.py` | DeBERTa topic classifier (13 classes), loaded from the thesis checkpoint |
| 06 | §4.2 | `06_intent_classifier.py` | DeBERTa intent classifier (6 classes), loaded from the thesis checkpoint |
| 07 | §3.4.2–3.4.3 | `07_hybrid_retrieval.py` | hybrid scoring FAISS / BM25 / metadata (0.15 / 0.50 / 0.35), evidence threshold 0.40 |
| 08 | §3.5 | `08_text_generation.py` | Qwen3.5-9B (4-bit NF4) multimodal generator, textual RAG prompts |
| 09 | §3.6 | `09_visual_retrieval.py` | visual page screening and descriptions (reused from Drive), visual index, table localization |
| 10 | §3.7–3.8 | `10_agent_orchestration.py` | tools, planner, visual-page resolver, annual agent, Comparison Agent with structured table reading and validators |

The modules in `src/stage2/` and `src/operational/` are migrated from the original notebook cells without changing algorithms, parameters or prompts. Their comments and messages are kept in Italian, as in the source.

## How the phases are executed

- `src/pipeline.py` runs import, OCR, segmentation, structural validation and Qwen validation up to the checkpoint `df_pages_final.pkl`. In the thesis configuration this output is **not** used by phases 03–10, which read the corrected segmentation from Drive.
- `src/full_pipeline.py` reads the corrected segmentation through `src/drive_inputs.py`, loads modules 03–10 into **one shared Python namespace** in the original order, and stores indexes in a configurable folder. `_bootstrap` defines the globals that the original notebook created in earlier cells (`documents_registry`, `available_years`, `pytesseract`, …).
- `src/phases.py` (`PipelineSession`) runs the same modules one phase per notebook cell, with the same checks, and refuses to run a phase twice in a session.
- The Topic and Intent classifiers are the thesis checkpoints and are only loaded: no option trains them. The Topic model used in the earlier run is kept only if its weights are identical to the original.
- `execution_status.json` is descriptive and never authorizes skipping a stage, because Python objects and functions created by the modules are not fully serializable.

## Verification layer (Part A)

`src/results/` compares the outputs with the thesis without altering the pipeline:

- `export.py` runs one exporter per phase (`phases_01_04.py`, `phases_05_11.py`) and writes one folder per phase with a PDF report, a file guide and `confronto_tesi.csv`;
- `provenance.py` defines the origin labels and the rules that decide when an agreement with the thesis proves reproducibility;
- `thesis_reference.py` holds the values reported in the thesis, used only for comparison;
- `thesis_cells/originale/` holds verbatim copies of the original thesis cells (calibration, routing, retrieval evaluation), re-executed in a copy of the namespace with Qwen generation blocked; `manifest.json` records their SHA256, and a fidelity test (run when the original notebook, not distributed, is available) checks that they match it byte for byte;
- `verify/` recomputes classifiers, calibration, textual and visual retrieval, visual-KB counts, routing and latency;
- `e2e_preflight.py` checks the prerequisites of Part C without running anything.

## What is missing for a truly autonomous stage runner

1. Make inputs and outputs of every module explicit and refactor the functions that depend on shared globals.
2. Define a verifiable loader for each stage, including functions, weights, metadata and model versions.
3. Complete atomic saving and compatibility checks of the checkpoints.
4. Migrate benchmarks, LLM judges and evaluation variants from the notebook as separate modules, excluding the material marked «DA BUTTARE» (*to be discarded*) in the original notebook.

## Reproducibility practice

For every experiment record the Git commit, Python / PyTorch / CUDA versions, models and configurations, together with the input data (Part A does this in `ambiente_esecuzione.json` and `input_usati.csv`). Do not replace earlier scientific results with those of this migration without a quantitative check.
