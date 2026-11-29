# Reproducibility of the thesis results

Status as of **29 November 2026**. This page says, result by result, where each thesis number comes from today, whether it has been verified, and what is still missing. It does not add new results: every value quoted here is either a thesis value or the outcome of a check described in the text.

## Contents

- [How to read the outcomes](#how-to-read-the-outcomes)
- [Summary](#summary)
- [Map of the results](#map-of-the-results)
- [Rules applied to the outcomes](#rules-applied-to-the-outcomes)
- [Calibration: findings](#calibration-findings)
- [End-to-end evaluation (Part C): status and GPU memory](#end-to-end-evaluation-part-c-status-and-gpu-memory)
- [Environment](#environment)
- [How the re-runs are made](#how-the-re-runs-are-made)
- [Checks performed during the revision](#checks-performed-during-the-revision)
- [Revision notes](#revision-notes)
- [Glossary](#glossary)

## How to read the outcomes

Part A writes, for every compared value, an **origin** and an **outcome** (`confronto_tesi.csv`, `provenienza_metriche.csv`).

- Only **«uguale: riprodotto»** (*equal: reproduced*) means that the number was obtained again by re-running the code.
- **«uguale: ricalcolata su dati salvati»** (*equal: recomputed on saved data*) recomputes the metric, not the experiment.
- A **consistency check** (for example, 30 identical rankings) is counted separately, never as a reproduction.
- **«coincide: NON prova la riproducibilità»** (*matches: does NOT prove reproducibility*) is a copied number.

## Summary

**Re-obtained locally, identical to the thesis** (re-run on 28 November 2026 on real data):
- pages of the three reports and pages without native text (from the PDFs);
- 1,439 / 93 / 1,346 chunks and their statistics (from local copies of the OCR; sections rebuilt from the thesis boundaries, because the corrected file is on Drive);
- 598 candidate pages, 596 in the visual knowledge base, 22 charts and 9 mixed pages (from the saved screening files);
- **Tables 5.1 and 5.2 on latency**, from the raw records (the measurement was not repeated).

**Not yet verified.** The evaluation files and the original classifiers are only on Drive. The code is ready, but these numbers **have not been checked**:
- Table 4.5 (86.67% · 0.6140 · 0.4580 · 66.67%);
- Topic and Intent classifiers;
- grid search, Table 3.2 and threshold;
- Tables 4.3, 4.4 and 4.6; routing.

**Not reproducible from this repository today:**

| Result | What would be needed |
|---|---|
| Manual audit (21 PASS, 5 WARNING, 4 FAIL), Table 4.7, Figure 4.4 | the log of the 30 manual judgments |
| Test on the 358-page 2021 report (§3.3.2) | document, code and results |
| Construction of the corrected segmentation | the procedure that created the file; today the boundaries can only be compared circularly |
| Origin of the saved text rankings and of part of the judgments | the missing cells or scripts |
| Figure 3.5 | it is not redrawn: the original is shown |

**Incomplete: the end-to-end evaluation (Part C).** It was started once on Colab with a **T4**: 6 answers completed and 24 attempts failed because the GPU ran out of memory. It still has to be run on an L4 (see below). Unknown until then: whether the Gemini API accepts the model `gemini-3.8-flash`, the quota, and the behaviour on the GPU.

**Known risks**
- **Calibration.** With classifiers re-trained locally, the choices are the same but the values differ (details below). With the original checkpoints the thesis values must return; if they do not, that part of the thesis needs to be explained. The calibration also uses a score slightly different from the final system, which adds an accounting-perimeter bonus; this was already the case in the original notebook.
- **Tables 4.3 and 4.4.** They start from two files that no cell of the original notebook creates. The verification rebuilds them: it counts only where the pages coincide.
- **End-to-end judgments.** Part of the 30 saved Gemini judgments comes from a zip uploaded by hand: how they were generated cannot be reconstructed. A new complete run of Part C would replace them with 30 judgments from the same run.
- **Versions.** Libraries and models were not pinned. Every export now records those used.

## Map of the results

Column **Verified here**: *Yes* = re-run on 28 November 2026 on real data, locally, with an identical outcome. *Colab* = the code exists and is tested, but the real data are only on Drive, so the value **has not been verified**. The local test bench used classifiers re-trained locally and synthetic evaluation files: those numbers are not thesis results.

| Thesis result | Where it comes from now | Origin | Verified here | Dependencies and limits |
|---|---|---|---|---|
| Table 3.1, pages | PDFs | RICALCOLATO | Yes | |
| 902/939 pages with < 60 native characters | PyMuPDF on the PDFs | RICALCOLATO | Yes | PyMuPDF version not pinned |
| 1.40 M characters, 234 k words, 84 and 15 pages, 1,483–1,499 average | saved OCR text | RICALCOLATO_SU_SALVATI | Yes (local copy of the OCR) | OCR not re-run |
| Figures 3.2–3.4 | `src/stage2/exploratory_analysis.py` | RICALCOLATO_SU_SALVATI | Yes, generated | visual comparison with `storico/` |
| Section boundaries and pages per section | `df_pages_corretto_verifica_pdf.pkl` | DRIVE | No | **circular**: the file is accepted only if the boundaries are those of the thesis; how it was built is not in the repository |
| Validator alerts (1 warning in 2023 and 2024, 0 errors), Qwen corrections 42→198 and missing→34 | saved outputs of cells 19 and 23 | NOTEBOOK_ORIGINALE | No | validator, ToC OCR and Qwen not re-run |
| Composition of the benchmarks (Table 4.1) and validation 18+12 | benchmark files | RICALCOLATO_SU_SALVATI | **Colab** | |
| Test on the 358-page 2021 report (§3.3.2) | no source | absent | No | **not reproducible** |
| 1,439 / 93 / 1,346 and chunk statistics | phase 03 code | RICALCOLATO | Yes | input: saved OCR |
| FAISS index | saved index vs vectors of the session | RICALCOLATO with session, otherwise DRIVE | Yes (index written by the test bench) | embedding model without a pinned revision |
| Table 4.1, dataset splits; no exact duplicate across splits | dataset CSVs, cell 237 | RICALCOLATO | Yes (local copies) | SHA256 different from the known copy = `ATTENZIONE` |
| Table 4.2 classifiers, Figures 4.1–4.2, errors quoted | inference on the original checkpoint | RICALCOLATO | **Colab** | locally: same predictions as the pipeline functions, 650/650 and 300/300 |
| Weights 0.15 / 0.50 / 0.35, threshold 0.40 | module 07 code | CODICE | Yes | |
| Grid search 120 × 24, threshold over 13 values (§3.4.3) | cells 109–116, 126, 129, 131 | RICALCOLATO | **Colab** | see [Calibration](#calibration-findings) |
| A/B and Table 3.2 | cells 118–124 | RICALCOLATO | **Colab** | needs `TESI/retrieval_validation_30_reviewed.csv` (hand-reviewed annotations) |
| Tables 4.3 and 4.4 | cells 248–251 and 258 on the saved files | RICALCOLATO_SU_SALVATI | **Colab** | **no cell of the notebook creates** `retrieval_source_judgments_900_provisional.csv` or `text_evidence_selection_results.csv` |
| Regenerated text rankings | reconstructed procedure | RICALCOLATO | **Colab** | valid only where the pages coincide; the BM25 procedure is the most uncertain |
| §4.1, no question shared with calibration and validation | cell 253 | RICALCOLATO | **Colab** | needs the qrels and the historical sets |
| Qwen configuration (§3.5) | text of modules 08 and 10 | CODICE | Yes | Mistral/Qwen comparison qualitative only, not re-run |
| 598 (199/199/200), 596, 22 charts, 9 mixed | screening and KB with the code of cells 155/164/168 | RICALCOLATO_SU_SALVATI | Yes (local copies) | screening and Qwen descriptions not re-run |
| Table map, Figure 3.5 | saved map and historical figures | DRIVE / NOTEBOOK_ORIGINALE | No | **Figure 3.5 not regenerated** |
| Table 4.5 on the saved rankings | cell 271 + the three files | RICALCOLATO_SU_SALVATI | **Colab** | the function is tested on hand-computed values |
| Table 4.5 on regenerated rankings | parameters of cell 270 | RICALCOLATO | **Colab** | |
| Table 4.2 routing, Figure 4.3 on the saved predictions | cells 242/245 (copies from the final-metrics version) | RICALCOLATO_SU_SALVATI | **Colab** | |
| Routing re-run | `evaluate_routing_decision`, original cell 242 | RICALCOLATO | **Colab** | depends on the two classifiers. Originally a first run had failed because of the label map (cell 241): it is now checked |
| Table 4.6 and Faithfulness coverage | averages of the saved scores, compared with the raw judgments | RICALCOLATO_SU_SALVATI | **Colab** | answers and judgments not regenerated; part of the judgments comes from a zip uploaded by hand (cell 287): **their generation cannot be reconstructed** |
| Audit PASS/WARNING/FAIL, Table 4.7, Figure 4.4 | thesis text | TESTO_TESI | No | **not reproducible**: no data file exists |
| Case studies §4.5.4, Figures 4.5–4.10 | saved files | DRIVE | No | not regenerated |
| Table 5.1, shares, correlations, repeatability | raw L4 records | RICALCOLATO_SU_SALVATI | **Yes, all** | measurement not repeated |
| Table 5.2, 205 readings, 104/101, 58 fiscal years | raw L4 records | RICALCOLATO_SU_SALVATI | **Yes, all** | classification of the readings according to the rules of the latency analysis |
| p < 0.001 of the correlations, about 92% of the time spent in readings, 3.5 readings per fiscal year | raw L4 records | RICALCOLATO_SU_SALVATI | **Yes** | |

## Rules applied to the outcomes

- **Consistency checks** (identical rankings, cells different from the historical output, judgments against tables) have their own outcome and are never counted as «riprodotto».
- **Regenerated text rankings:** a row of Tables 4.3/4.4 is «riprodotto» only if that system (or pool and selection) returns the same pages for all 60 questions. Otherwise the origin is `RICOSTRUITO_NON_CONFERMATO` (*reconstructed, not confirmed*).
- **`text_index.faiss` and `df_kb.pkl`:** after Part B they are the files just written by the same session. The comparison is an integrity check; the evidence is the in-memory computation.
- Every row of the overview carries session, date and SHA of the code; every folder has its own `ambiente_esecuzione.json`. A warning appears if the overview mixes different runs.
- Historical tables are compared to 4 decimals; for the grid search the order of the top 15 is also checked.
- Reports written by an older version of the code (before the origin column existed) are read with origin `NON_DICHIARATA` (*not declared*) and outcome «report storico senza origine: non verificabile» (*historical report without origin: not verifiable*); they never count as reproduced.

## Calibration: findings

1. **The calibrated score is not the operational one.** The calibration cells add FAISS, BM25 and metadata scores. `retrieve_documents_smart_v2` also adds the accounting-perimeter bonus, which was non-zero for 4.8% of the cached candidates in the local test. This is how the original notebook works; it was not changed.
2. **Local test with re-trained classifiers** (not the thesis checkpoints):
   - best grid configuration still 0.15 / 0.25 / 0.60; best threshold still 0.45, with coverage and completeness equal to 0.40;
   - different values: objective of the best configuration 0.4830 instead of 0.5366; thresholds 0.4023 / 0.4017 instead of 0.4033 / 0.4027;
   - the Top-5 lists printed by the notebook for C15 and C22 are identical (4 rankings out of 4);
   - in the grid, the Hit@5 gap of configuration B corresponds to two questions, C04 and C10;
   - **the cause is not proven.** The hypothesis is that the confidences of the re-trained Topic model change the metadata score (used by `compute_metadata_score_v2`). The proof is the re-run on Colab with the original checkpoints; `ranking_per_domanda_C01_C24.csv` shows the affected questions.
3. The A/B validation was not tested on the real data: the CSV of the 30 reviewed questions is missing locally. The thesis itself notes that those annotations were extended after looking at the results.

## End-to-end evaluation (Part C): status and GPU memory

**What stays in GPU memory after Part B** (objects with parameters on the GPU in the namespace; no embedding is on the GPU, `encode` returns numpy arrays):

| Object | Phase | Needed by the agent in Part C? | Where |
|---|---|---|---|
| `qwen_model` (Qwen3.5-9B, 4-bit NF4) + `qwen_processor` | 08 | yes: visual resolver, answer, Comparison readings | module 10 |
| `deberta_classifier` (Topic) | 05 | yes: `classify_query` in the planner | `agent_planner` |
| `intent_classifier` (= `intent_model`) | 06 | yes: `detect_query_intent_v2` | `agent_planner` |
| `embedding_model` (MiniLM-L12) | 04 | yes: queries of textual and visual retrieval | modules 07, 09 |

There is no fifth model to free. Part A loads other copies of the classifiers only inside `verify/classifiers.infer`, which deletes them and empties the CUDA cache. Unloading any of the four models would break the agent; moving them to CPU or fp16 would change the computations (risk on routing), so it was rejected.

**Why the T4 runs out of memory**
1. The thesis used an L4 (24 GB) for the experimental evaluation and the latency measurements (chapter 5). A T4 has about 15 GB usable.
2. On a T4 `torch.cuda.is_bf16_supported()` is false: phase 08 selects `compute_dtype = float16` instead of `bfloat16`. Answers produced on a T4 are therefore not in the numerical environment of the thesis.
3. The peak comes from multimodal generation, not from the weights: up to 2 source pages at zoom 2 in the annual agents (`MAX_SOURCE_IMAGES = 2`), pages at zoom 1.8 in the Comparison readings (with a possible twin page), zoom 3 for visual evidence. The processor does not reduce the resolution: each page becomes thousands of visual tokens. **This is an estimate, not a measurement**; it can be checked with the `gpu.peak_allocated_gb` field now saved in every record.
4. Cascade effect: `comparison_qwen` empties the CUDA cache after each call, while the resolver and the annual answer do not. After an OOM, reserved and fragmented memory may make the following questions fail too. This hypothesis is consistent with 24 failures out of 30 but not demonstrated.
5. To check in the phase 08 log: if `transformers` warns that the fast path of the linear layers is not available (missing `causal-conv1d` / `flash-linear-attention`), the PyTorch fallback uses more memory. Not verified.

**Valid answers and checkpoint**
- An OOM that reaches cell 3 is saved as `status='error'` and the question is generated again on resume.
- Before 29 November 2026 an OOM could still produce a «completed» answer: the visual resolver, the structured annual value, the visual alignment, and the Comparison resolver and visual step catch any exception and continue with a fallback (first retrieved page, no structured value, whole page). Cell 3 now compares the CUDA allocator counter `num_ooms` before and after each question; if it grew, the answer goes to `discarded_answer` with status `error`. This is observation only: the pipeline does not change.
- The 6 answers completed on the T4 did not have this check and were generated in float16. With the current `RUN_VERSION` they are not reused: their folder stays on Drive as it is and Part C starts in a new folder.
- Resume: the JSONL file is append-only and `read_latest` keeps the last line per question. Completed questions are skipped, failed ones regenerated, and the export has one row per question (test: 32 lines written, 30 questions, none lost or duplicated). Residual risk: a line truncated by an interruption during writing blocks the reading (JSON error) instead of being ignored. No data is lost, but manual intervention is needed.

**Proposals not applied** (they need a decision and a GPU run):

| | Proposal | Benefit | Risk | Check |
|---|---|---|---|---|
| P1 | **Run Part C on an L4**, in a new folder (`RESUME_RUN_ID = None`); the T4 folder stays as historical record | same environment as the thesis (bfloat16, 24 GB); no code change | Colab cost; the 6 T4 answers are not reused | pre-flight without «diverso dalla tesi» rows; `gpu.cuda_ooms = 0` in all records |
| P2 | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in the setup cell, before importing torch | less fragmentation after uneven peaks | requires a session restart; no effect on values | compare `peak_allocated_gb` and failures on 2–3 questions, with and without |
| P3 | In cell 3, after each question: `gc.collect()` and `torch.cuda.empty_cache()` (outside the measured time) | a failed question does not leave reserved memory to the next one | a few seconds more per question; values unchanged | same answers on 2 repeated questions; `reserved_gb` going down between questions |
| P4 | Only if staying on a T4: re-run the failed questions one at a time (`MAX_NEW = 1`) after P2 and P3 | shows whether the OOM is a cascade or structural | float16 still differs from the thesis | `cuda_ooms` and peak per question |

Rejected because they change the behaviour: resolution or number of images, `max_new_tokens`, another quantization or model, classifiers or MiniLM on CPU / fp16, removal of Qwen calls.

## Environment

`requirements.txt` does not pin versions, except `transformers>=4.57.0`, and no Hugging Face model has a pinned revision (MiniLM, the `osiria/deberta-base-italian` tokenizer, Qwen3.5-9B). The versions of the thesis run cannot be reconstructed with certainty, and no version was pinned after the fact. Every export now saves the versions used (`ambiente_esecuzione.json`). `opencv-python-headless`, `scipy` and `ipython` were added without a version because the code uses them (they are preinstalled on Colab).

Known environments:
- **Thesis experiments and latency measurements:** NVIDIA L4 (from the thesis); library versions not recorded.
- **Earlier Colab run of the extracted pipeline** (commit `558457c`, recorded in `references/notebook_colab_attuale.ipynb`): Python 3.13.16, PyTorch 2.14.1+cu130, CUDA 13.0, Tesla T4.
- **Offline test suite:** Python 3.11 on macOS, with pandas 3, NumPy 2.4, PyTorch 2.14.1, transformers 5.20.2. Part A was **not** tested with pandas 2, the series used on Colab.

## How the re-runs are made

- The original cells are copied byte for byte into `src/results/thesis_cells/originale/` (`tools/estrai_celle_originali.py`); if a copy changes, the code stops. The cell numbers are those of the original thesis notebook, which is not distributed with the repository (the copies, their manifest and the saved outputs in `results/notebook_originale/` are).
- When a cell writes to Drive (242, 270, 271), only its functions are used.
- Re-runs execute in a copy of the namespace, with `qwen_model.generate` blocked.

## Checks performed during the revision

- **End-to-end and LLM-as-a-Judge:** never completed. Static checks only: syntax, defined names, signature of `agentic_financial_assistant`; `src/results/e2e_preflight.py` checks the prerequisites on Colab without calling models, and its tests use a fake agent that fails if called.
- **Clean clone:** the repository works from a fresh copy, also without `references/` (no file needed by the code is excluded by `.gitignore`; the only test skipped is the fidelity check, which needs the original notebook; the notebook is not distributed, so this test is skipped in a public clone).
- **Offline test suites:** `tools/test_input_drive.py` 72/72, `tools/test_verifiche.py` 37/37, `tools/test_namespace_e_report.py` 18/18 (last run on 29 November 2026). Three input tests were rewritten on purpose during the revision: they used to require values taken from the log of the earlier run, now they require the opposite.
- `tools/test_fase03_valori_mancanti.py`: passed (requires the real OCR files).
- **Local test bench** (macOS): phases 03–07, 09 and 10 without Qwen (phase 08 skipped), then the Part A cells of the notebook, with and without session. `TESI` unchanged and session not modified. **No run on Colab or with a GPU** was part of these checks.

## Revision notes

**Problems found in the previous version of the verification code (fixed on 28 November 2026)**

| # | Problem | Fix |
|---|---|---|
| 1 | Classifier confusion matrices were copied from the notebook and reported as equal to the thesis; the verification was optional, did not check missing weights, and prepared the dataset differently from the pipeline | inference by default on the original checkpoint, with dataset and tokenization of the phase 05/06 code; stop if a weight is missing; SHA256 before and after |
| 2 | Table 4.5: if `visual_retrieval_metrics.csv` existed it was used as it was; the qrels confirmed on the PDF were never read | computed from the three files, latest row per question; the saved CSV is diagnostics only |
| 3 | Grid search, A/B, Table 3.2 and threshold: historical outputs only; Table 3.2 transcribed by hand | original cells re-run in the session; compared cell by cell with the saved tables at full precision |
| 4 | Counts 598 / 596 / 22 / 9 and configurations read from logs, including the log of the **earlier run** | counts from the screening files and the KB; configurations from the code; logs are attachments only |
| 5 | Routing: metrics only on the saved predictions | routing also re-run on the 120 questions (original cell 242), compared case by case |
| 6 | Chapter 5 (Tables 5.1 and 5.2) missing | new phase 12 from the raw records |
| 7 | Manual audit (transcribed numbers) with a chart marked as generated | marked `TESTO_TESI`, `ATTENZIONE`, not reproducible |
| 8 | Files of an old export stayed in the folder next to the new ones | the previous folder is moved to `_archivio/` |
| 9 | No fingerprint of inputs, code or environment | `input_usati.csv`, `ambiente_esecuzione.json`, `provenienza_metriche.csv` |
| 10 | Cell 248 created a folder inside `TESI/evaluation` | relocated into the results folder |

**Phase 03 fix (28 November 2026).** In `src/operational/03_knowledge_base.py` (line 102) the row text is now read as `text = "" if pd.isna(row["text"]) else str(row["text"]).strip()`. Before, the 15 pages without text (`NaN`) became the word "nan" and produced 15 spurious chunks, later removed by the cleaning step. Isolated test on the real OCR, writing no artifact: before, 1,454 initial chunks, 108 excluded, 1,346 final; after, 1,439 initial (478/474/487), 93 excluded (19/28/46), 1,346 final (459/446/441), as in the thesis. The 1,346 final chunks and their metadata are identical; only the progressive `id`, not used by phases 04–10, changes. Chunking, cleaning and configurations were not touched.

**Fixes after the first Colab run (29 November 2026)**

| # | Problem seen on Colab | Cause | Fix | Evidence |
|---|---|---|---|---|
| 1 | `NameError: available_years` (phase 10, `get_agent_target_years`) | in the original notebook it was defined by cell 5 (document import) and redefined with the same value by cell 106; neither is an operational module | `_bootstrap` (`src/full_pipeline.py`) puts it in the namespace next to `documents_registry`; after phase 03 `_check_available_years` stops the session if the registry years are not those of `df_kb`. Modules 07 and 10 unchanged | same temporal plan as the temporary fix tested on Colab, on 5 typical questions (default year, single year, comparison, absent year) |
| 2 | `NameError: pytesseract` (phase 09, `localize_tables_on_page`) | imported by cell 11 (OCR of phase 1) | imported in `_bootstrap` like the other globals of phases 01–02; duplicate entries removed from `requirements.txt`; the pre-flight checks that Tesseract answers and has Italian | static test on all modules 03–10: apart from these two, no global name is read without being defined (except `_…_v11/_v12`, created through `globals()[...]`) |
| 3 | The 30-question benchmark must be presented as the only, final one | the run files and reports copied all the columns of the CSV on Drive | cell 2 keeps only the protocol columns (`id`, `question`, `expected_route`, `target_years`, `task_type`, `reference_pages`); a different earlier frozen copy is moved to `<RUN>/tracciabilita/` (never deleted); the SHA256 of the source CSV is saved. `RUN_VERSION = final_pipeline_v1_benchmark_30`; the automatic folder has date and time; a folder with answers of another version is refused and left untouched. Phase 11 presents scores and benchmark with the protocol columns only; the other files go to `_tracciabilita/11_end_to_end/`. Questions, answers, scores and Drive files do not change | tests on cells 2 and 3 run with synthetic data; phase 11 test |
| 4 | `KeyError: 'origine'` in the final overview | the overview also read phase folders written by an older version of the code | rows without origin get origin `NON_DICHIARATA` and an explicit outcome; the old outcome stays in `esito_dichiarato` | test: an old «uguale: riprodotto» never counts as reproduced |

The checkpoint keys (`case_sha` on `id`, `question`, `expected_route`, `target_years`) are unchanged. Cell 7 changed only in its comments: rubric, model and parameters are identical. Cells 3–8 are therefore not byte-identical to the original any more; the differences are only those listed here.

**Editorial revision for publication (29 November 2026).** The notebook was renamed `notebooks/thesis_pipeline_and_results.ipynb` and its markdown, comments and messages were translated into English; notebook-level variables were renamed (`ESEGUI_LLM_JUDGE` → `RUN_LLM_JUDGE`, `RIPRENDI_RUN_ID` → `RESUME_RUN_ID`, `INTENT_SHA256_ATTESO` → `EXPECTED_INTENT_SHA256`, `esporta` / `mostra` → `export_phases` / `show_phase`). An automated syntax-tree comparison confirmed that the code is otherwise unchanged: the protocol strings (Gemini rubric, model, file names, checkpoint keys, error labels saved in the records) are identical. The clone cell no longer requires a GitHub token. The Italian working documents were consolidated into `README.md` and `docs/`.

Outside these interventions remain the file names on Drive (`e2e_thesis_corrected_v3/…_v3`, `visual_retrieval_benchmark_30_revisionato.csv`, `retrieval_validation_30_reviewed.csv`) and the text of the original cells copied byte for byte (`src/results/thesis_cells/originale/`), which the fidelity checks forbid modifying.

## Glossary

Labels written by the code (Italian) and their meaning.

| Label | Meaning |
|---|---|
| `RICALCOLATO` | recomputed now with the pipeline or thesis code |
| `RICALCOLATO_SU_SALVATI` | metric recomputed on saved results of a past experiment |
| `RICOSTRUITO_NON_CONFERMATO` | produced by a reconstructed procedure that does not reproduce all saved pages |
| `DRIVE` | taken from Drive as it is |
| `NOTEBOOK_ORIGINALE` | imported from the saved outputs of the original notebook |
| `TESTO_TESI` | transcribed from the thesis text; no data file exists |
| `CODICE` | configuration read from the code |
| `NON_DICHIARATA` | historical report written before origins were recorded |
| `GENERATO` / `ATTENZIONE` / `MANCANTE` / `PREDISPOSTO` | output produced / produced with a warning / missing input / prepared but not executed (no pipeline session) |
| «uguale: riprodotto» | equal to the thesis and re-obtained by running code |
| «uguale: ricalcolata su dati salvati» | equal, recomputed on saved data |
| «coincide: NON prova la riproducibilità» | matches, but the number was copied |
| «controllo di coerenza: superato / NON superato» | consistency check passed / not passed |
| `DIVERSO` | different from the thesis |
| «non disponibile» | not available |
| `storico/` | historical outputs of the original notebook, used as reference |
| `_archivio/`, `_tracciabilita/` | previous content of a results folder / files kept for traceability but not presented as results |
| `fase`, `esito`, `origine`, `grandezza`, `tesi`, `esecuzione`, `sessione`, `generato` | columns: phase, outcome, origin, quantity, thesis value, value of this run, session, generated at |
| AT / AV / CT / CV | benchmark routes: annual-textual, annual-visual, comparison-textual, comparison-visual |
| CELLA | cell (of the original notebook) |
