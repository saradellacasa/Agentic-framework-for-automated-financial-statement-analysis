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
- [The notebook](#the-notebook-parts-b-a-and-c)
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
| `notebooks/pipeline.ipynb` | **Main notebook**: setup, pipeline,verification, end-to-end evaluation |
| `src/pipeline.py`, `src/cli.py`, `src/stage2/` | Phases 01–02: import, OCR, segmentation, structural and Qwen validation, exploratory analysis. |
| `src/operational/` | Phases 03–10, extracted from the thesis notebook|
| `src/phases.py`, `src/full_pipeline.py` | Runners for phases 03–10: one phase per notebook cell (`PipelineSession`) or a single CLI command. |
| `src/drive_inputs.py` | Paths and integrity checks of the inputs read from Google Drive (corrected segmentation, original classifiers). |
| `src/results/` | Part A: one exporter per phase, provenance labels, re-runs of the original thesis cells (`thesis_cells/`, verbatim copies), verification code (`verify/`), Part C pre-flight check. |
| `tools/` | Offline test suites and the scripts that regenerate `thesis_cells/` and `results/notebook_originale/`. |
| `docs/` | Architecture, data and artifacts, reproducibility status. |


## Requirements

- **Python 3** 
- **Python packages:** `requirements.txt`
- **System:** Tesseract OCR with Italian and English language data (`tesseract-ocr`, `tesseract-ocr-ita`, `tesseract-ocr-eng`)
- **Gemini API key:** Colab secret `GEMINI_API_KEY` and the `google-genai` package
Hugging Face models are downloaded at run time 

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


