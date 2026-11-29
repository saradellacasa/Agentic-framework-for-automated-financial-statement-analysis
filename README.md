# Agentic framework for automated financial statement analysis

Code and verification notebook of the master's thesis

> **Agentic framework for automated financial statement analysis, benchmarking and executive decision support**
> Sara Dellacasa — Università Cattolica del Sacro Cuore (Milan), Faculty of Economics, MSc in Data Analytics for Business, A.Y. 2025/2026. Supervisor: Prof. Andrea Belli.

The framework answers questions about the annual financial statements of **Generali Italia (2023, 2024, 2025)** with an agentic, multimodal retrieval-augmented generation (RAG) pipeline: OCR and structural segmentation of the reports, a textual knowledge base with financial metadata, hybrid retrieval (FAISS + BM25 + metadata), DeBERTa topic and intent classifiers for routing, visual retrieval over charts and tables, Qwen3.5-9B for generation, and an orchestrating agent with a dedicated multi-year *Comparison Agent*.

This repository has two purposes:

1. **Run the final pipeline** (phases 01–10), extracted from the thesis notebook without changing its methodology, models or parameters.
2. **Verify the thesis results** and state, for every number, whether it was re-obtained by running code, recomputed on saved results, or only copied. Nothing here re-tunes the system on its benchmarks.

> **Status in one paragraph.** The code-level test suite passes. Several thesis figures have been re-obtained locally from the raw data (corpus statistics, chunking counts, visual-KB counts, latency tables). Figures that depend on files stored only on Google Drive (classifier metrics, calibration, retrieval and routing tables) are wired for verification but **have not yet been verified**. The end-to-end LLM-as-a-Judge evaluation (Part C) has **not been completed** in this revision. See [Reproducibility status](#reproducibility-status) and [`docs/reproducibility.md`](docs/reproducibility.md).

---

## Contents

- [Architecture](#architecture)
- [Repository layout](#repository-layout)
- [The notebook: Parts B, A and C](#the-notebook-parts-b-a-and-c)
- [Requirements](#requirements)
- [External data and checkpoints](#external-data-and-checkpoints)
- [Running on Google Colab](#running-on-google-colab)
- [Running from the command line](#running-from-the-command-line)
- [Tests](#tests)
- [Reproducibility status](#reproducibility-status)
- [Limitations](#limitations)
- [Language note](#language-note)
- [Citation and license](#citation-and-license)

## Architecture

```
            OFFLINE (build once)                                   ONLINE (per question)
 ┌──────────────────────────────────────────┐      ┌─────────────────────────────────────────────────┐
 │ 01 import       three annual-report PDFs │      │ 10 planner: topic + intent classifiers,         │
 │ 02 extraction   OCR, ToC-based           │      │    target years, textual vs visual evidence     │
 │                 segmentation, validation │      │        │                                        │
 │ 03 knowledge    chunks + financial       │      │        ├─ annual agent (one year)               │
 │    base         metadata (1,346 chunks)  │ ───▶ │        │    07 hybrid retrieval → 08 Qwen answer │
 │ 04 indexes      MiniLM embeddings,       │      │        │    09 visual evidence (page / table)    │
 │                 FAISS, BM25              │      │        └─ Comparison Agent (several years)      │
 │ 05 topic        DeBERTa, 13 classes      │      │             structured table reading, validator │
 │ 06 intent       DeBERTa, 6 classes       │      │        ▼                                        │
 │ 09 visual KB    page screening, Qwen     │      │    grounded answer with [year, page] citations  │
 │                 descriptions, table maps │      └─────────────────────────────────────────────────┘
 └──────────────────────────────────────────┘
```

Key fixed choices (unchanged from the thesis): hybrid weights FAISS / BM25 / metadata = **0.15 / 0.50 / 0.35** with evidence threshold **0.40**; generator **Qwen/Qwen3.5-9B** in 4-bit NF4; embedding model `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`; fine-tuned DeBERTa topic and intent classifiers (the topic classifier starts from `osiria/deberta-base-italian`), loaded from the thesis checkpoints.

The operational modules `src/operational/03…10` are a **source-faithful extraction** of the thesis notebook: they share one Python namespace and run in the original order, because the research code relies on shared globals. It is a migration bridge, not a stateless refactor; see [`docs/architecture.md`](docs/architecture.md).

## Repository layout

| Path | Content |
|---|---|
| `notebooks/thesis_pipeline_and_results.ipynb` | **Main notebook**: setup, Part B (pipeline), Part A (verification), Part C (end-to-end evaluation, disabled). Saved without outputs. |
| `src/pipeline.py`, `src/cli.py`, `src/stage2/` | Phases 01–02: import, OCR, segmentation, structural and Qwen validation, exploratory analysis. |
| `src/operational/` | Phases 03–10, extracted from the thesis notebook (Italian comments and messages kept as in the source). |
| `src/phases.py`, `src/full_pipeline.py` | Runners for phases 03–10: one phase per notebook cell (`PipelineSession`) or a single CLI command. |
| `src/drive_inputs.py` | Paths and integrity checks of the inputs read from Google Drive (corrected segmentation, original classifiers). |
| `src/results/` | Part A: one exporter per phase, provenance labels, re-runs of the original thesis cells (`thesis_cells/`, verbatim copies), verification code (`verify/`), Part C pre-flight check. |
| `results/notebook_originale/` | Historical outputs (tables, figures, logs) extracted from the original thesis notebook; used as the reference values for comparisons. |
| `references/` | Launcher notebook of an earlier Colab run, kept for provenance (see [`references/README.md`](references/README.md)). The original research notebook of the thesis is **not** distributed: the parts needed here are in `src/` and `results/notebook_originale/`. |
| `tools/` | Offline test suites and the scripts that regenerate `thesis_cells/` and `results/notebook_originale/`. |
| `docs/` | Architecture, data and artifacts, reproducibility status. |

## The notebook: Parts B, A and C

Run it top to bottom in the order **Setup → B → A → C** (the letters are historical labels used throughout the documentation).

| Part | What it does | Writes to | GPU |
|---|---|---|---|
| **Setup** | Clones the repository, mounts Drive, installs Tesseract and the requirements, copies inputs, verifies the Drive inputs (read-only). | — | — |
| **B. Pipeline, phases 01–10** | Runs the operational modules one phase per cell on the corrected segmentation and the original classifiers. It **never trains** classifiers and **never repeats** the visual screening: if an input is missing or fails a check, it stops. | `TESI FINAL/artifacts_segmentazione_corretta/`, `TESI FINAL/logs_segmentazione_corretta/` | T4 or L4 |
| **A. Verification against the thesis** | Phases 00–12: recomputes what can be recomputed, compares it with the thesis, and labels the origin of every value. With the Part B session it also re-runs calibration, rankings and routing (Qwen blocked). Ends with an overview of what is reproduced, different, missing or only copied. | `TESI FINAL/risultati_tesi_segmentazione_corretta/` (one folder per phase, previous content moved to `_archivio/`) | recommended |
| **C. End-to-end, LLM-as-a-Judge** | The thesis protocol: 30 questions (8 AT, 7 AV, 8 CT, 7 CV), answers from the final pipeline, Gemini judge with a visual-aware rubric scoring Correctness, Faithfulness, Completeness and Citation Quality (1–5). **Disabled** unless `RUN_LLM_JUDGE = True`; a pre-flight cell checks the prerequisites without calling any model. | a new folder `TESI/evaluation/e2e_rerun_manuale_<date>/` (thesis results never overwritten) | NVIDIA L4 |

Part A can also run alone after the setup (e.g. on CPU): the re-runs that need the pipeline are then reported as `PREDISPOSTO` (*prepared, not executed*).

## Requirements

- **Python 3** as provided by Google Colab (the last recorded Colab run used Python 3.13). The offline tests were run with Python 3.11; no minimum version has been established.
- **Python packages:** `requirements.txt`. Versions are **not pinned**, except `transformers>=4.57.0`: the exact versions of the thesis run cannot be reconstructed, and no version was pinned after the fact. Every Part A export records the versions actually used in `ambiente_esecuzione.json`.
- **System:** Tesseract OCR with Italian and English language data (`tesseract-ocr`, `tesseract-ocr-ita`, `tesseract-ocr-eng`), installed by the setup cell on Colab.
- **GPU:** Parts B and C load Qwen3.5-9B (4-bit). The thesis experiments and latency measurements used an **NVIDIA L4 (24 GB, bfloat16)**. A T4 is enough for Part B but not for Part C (out of memory; float16 instead of bfloat16).
- **Part C only:** a Gemini API key (Colab secret `GEMINI_API_KEY`) and the `google-genai` package, installed by the cell on first use. Running Part C incurs API and GPU costs.
- Optional: `causal-conv1d` (CUDA build) for the fast path of some Qwen layers; not required.

Hugging Face models are downloaded at run time without a pinned revision (MiniLM-L12, the `osiria/deberta-base-italian` tokenizer, Qwen3.5-9B).

## External data and checkpoints

**No data, model weights or indexes are stored in this repository.** The pipeline expects two Google Drive folders, mounted at `/content/drive/MyDrive/`:

- `TESI FINAL/` — inputs (PDFs, OCR, datasets), the corrected segmentation, phase-2 checkpoints, new artifacts, logs and Part A results;
- `TESI/` — the original classifiers, the visual knowledge base and table maps, and all evaluation files of chapters 4–5.

The exact list of expected files, which checks they must pass, which artifacts of an earlier run must **not** be reused, and the local `data/` layout for the CLI are in **[`docs/data-and-artifacts.md`](docs/data-and-artifacts.md)**.

The annual reports of Generali Italia are public documents but are not redistributed here; place the three PDFs as `AnnualReport2023.pdf`, `AnnualReport2024.pdf`, `AnnualReport2025.pdf`. Checkpoints in `data/processed/` and on Drive are pickle files: load only files you trust.

## Running on Google Colab

1. Prepare the Drive folders described in [`docs/data-and-artifacts.md`](docs/data-and-artifacts.md).
2. Open `notebooks/thesis_pipeline_and_results.ipynb` in Colab and select a GPU runtime (L4 to match the thesis).
3. Run the **Setup** cells. The repository is cloned from `REPO_URL` (public, no token needed; for a private fork set the Colab secret `GIT_KEY`). Record the commit printed by the second cell together with your results.
4. Run **Part B**, then **Part A** in the same session. Read the *Final overview* cell at the end of Part A.
5. Run **Part C** only deliberately: set `RUN_LLM_JUDGE = True`, add `GEMINI_API_KEY`, use an L4. To resume an interrupted run, set `RESUME_RUN_ID` to the name of its folder.

Phases must run in order and only once per session; to start again use *Runtime → Restart session* and rerun the setup. If Colab disconnects, files already written to Drive are kept, but the run must be restarted manually.

## Running from the command line

From the repository root, with the inputs in `data/` (see the data guide):

```bash
pip install -r requirements.txt

# Phases 01–02 (import, OCR, segmentation, validation, Qwen validation, exploratory analysis)
python -m src.cli import
python -m src.cli extract
python -m src.cli segment
python -m src.cli validate
python -m src.cli qwen-validate
python -m src.cli analyze

# Phases 03–10 in one process, with the Drive layout of the thesis
python -m src.full_pipeline run --drive-root "/content/drive/MyDrive/TESI FINAL"

# Part A exports that do not need a pipeline session
python -m src.results.export --fasi 00-12
```

Notes:
- The thesis pipeline does **not** use the phase-02 output of `src.cli` for phases 03–10: it reads the corrected segmentation from Drive (`TESI FINAL/test_segmentazione_2025/df_pages_corretto_verifica_pdf.pkl`). Phases 01–02 are kept for completeness.
- `src.full_pipeline` reloads the original classifiers and refuses to train them. It does not include the visual-screening checks of the notebook: **for phase 09 onwards use the notebook**. `execution_status.json` is informative only; stages cannot be skipped reliably because they share in-memory state.
- `src.results.export` without a session reports the re-runs as `PREDISPOSTO`. Options: `--project`, `--final`, `--tesi`, `--fasi`, `--senza-verifica-modelli` (skip classifier inference), `--senza-eda`.

## Tests

The tests run offline in a few seconds: no Drive, no GPU, no model downloads, no API calls. They use synthetic data and fake agents.

```bash
python tools/test_input_drive.py          # input checks on the Drive files (72 tests)
python tools/test_verifiche.py            # provenance rules, fidelity of the copied thesis cells, Table 4.5 metric, notebook structure (37 tests)
python tools/test_namespace_e_report.py   # global names of modules 03–10, temporal routing, historical reports, Part C cells 2–3 with a fake agent (18 tests)
```

The fidelity test of the copied thesis cells needs the original thesis notebook, which is not distributed: it is skipped unless the notebook is placed at `references/notebook_originale_tesi.ipynb`. `tools/test_fase03_valori_mancanti.py` is a one-off check of the phase-03 fix that needs the real OCR files and the pre-fix module (usage in its docstring). `tools/estrai_celle_originali.py` and `tools/estrai_output_notebook_originale.py` regenerate `src/results/thesis_cells/originale/` and `results/notebook_originale/` from the original notebook, so they also need it.

## Reproducibility status

Part A labels each value with its **origin** and an **outcome**. Only the outcome «uguale: riprodotto» (*equal: reproduced*) means that the thesis value was obtained again by re-running code. Summary as of 29 November 2026 (details, per table and figure, in [`docs/reproducibility.md`](docs/reproducibility.md)):

| Status | Results |
|---|---|
| **Re-obtained locally from raw data, identical to the thesis** | page counts of the three reports (Table 3.1) and pages without native text; OCR corpus statistics; 1,439 / 93 / 1,346 chunks and their statistics; 598 candidate pages, 596 in the visual KB, 22 charts and 9 mixed pages; Tables 5.1 and 5.2 on latency (recomputed from the raw records — the measurement itself was not repeated). |
| **Wired for verification, not yet verified** (data only on Drive) | Table 4.5 (visual retrieval); topic and intent classifiers (Table 4.2, Figures 4.1–4.2); grid search, Table 3.2 and threshold; Tables 4.3, 4.4 and 4.6; routing. |
| **Historical only / not reproducible from this repository** | manual audit (21 PASS, 5 WARNING, 4 FAIL), Table 4.7, Figure 4.4 (no data file exists); test on the 358-page 2021 report (§3.3.2); construction of the corrected segmentation; origin of the saved text rankings and of part of the saved Gemini judgments; Figure 3.5 (shown, not redrawn). |
| **Incomplete** | Part C, the end-to-end LLM-as-a-Judge re-run: one attempt on a T4 completed 6 of 30 answers (24 out-of-memory failures). The thesis end-to-end figures rest on saved results. |

A local test of the calibration with **re-trained** classifiers (not the thesis checkpoints) kept the same choices (best grid configuration and threshold) but gave different objective values (0.483 instead of 0.537); the cause is not proven. With the original checkpoints the thesis values are expected to return; if they do not, that part of the thesis needs an explanation. See `docs/reproducibility.md`.

## Limitations

- The operational modules keep the side effects and cross-stage dependencies of the research notebook, for fidelity. A stage cannot be run in isolation.
- The corrected segmentation is an input: how it was produced is not in this repository, and its acceptance check against the thesis section boundaries is circular.
- The calibration cells score candidates without the accounting-perimeter bonus applied by the operational retrieval function (as in the original notebook).
- Package versions and model revisions are not pinned.
- No end-to-end run with a GPU was completed during this revision.

## Language note

The thesis and this documentation are in English. The research code in `src/operational/` and `src/stage2/`, the Part A exporters and their reports (PDF, CSV and file names) and the runtime messages are in **Italian**, the working language of the experiments; they were not translated to preserve traceability with the thesis notebook and with results already stored on Drive. A glossary of the labels is in [`docs/reproducibility.md`](docs/reproducibility.md#glossary).

## Citation and license

Please cite the thesis (see also [`CITATION.cff`](CITATION.cff)):

```bibtex
@mastersthesis{dellacasa_agentic_framework,
  author = {Dellacasa, Sara},
  title  = {Agentic framework for automated financial statement analysis, benchmarking and executive decision support},
  school = {Universit{\`a} Cattolica del Sacro Cuore, Milan},
  type   = {Master's thesis, MSc in Data Analytics for Business},
  note   = {Academic Year 2025/2026. Supervisor: Prof. Andrea Belli}
}
```

No license file is included yet: until one is added, all rights are reserved by the author. Third-party models (Qwen, DeBERTa, MiniLM, Gemini) and the Generali Italia annual reports are subject to their own terms.
