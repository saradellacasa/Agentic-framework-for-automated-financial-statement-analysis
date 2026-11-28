"""Values reported in the thesis (chapters 3-4), used only for comparison.

Every value below is copied from the thesis text or from the saved output of
the original notebook cell indicated. The pipeline never computes with them;
`src.drive_inputs` uses pages, section boundaries and chunk counts only to
check its inputs and to stop if they differ.
"""

# Table 3.1
PAGES_PER_YEAR = {2023: 309, 2024: 314, 2025: 316}
TOTAL_PAGES = 939

# Section 3.3.1
NATIVE_BELOW_60 = {2023: 295, 2024: 301, 2025: 306}
NATIVE_BELOW_60_TOTAL = 902
EXTRACTED_PAGES_BELOW_50 = 84
EXTRACTED_EMPTY_PAGES = 15
SECTION_PAGES = {  # pages per section (thesis text)
    "Nota integrativa": {2023: 162, 2024: 164, 2025: 164},
    "Relazione sulla gestione": {2023: 71, 2024: 71, 2025: 66},
}

# Section boundaries after Qwen validation (original notebook, cell 23 output; thesis 3.3.1-3.3.2)
SECTION_BOUNDARIES = {
    2023: {"Introduzione": 1, "Premessa": 5, "Prospetti contabili": 6, "Nota integrativa": 32,
           "Rendiconto finanziario": 194, "Elenco titoli e immobili": 200, "Relazione sulla gestione": 211,
           "Verbale assemblea": 282, "Relazione Società di Revisione": 293, "Relazione Collegio Sindacale": 301},
    2024: {"Introduzione": 1, "Premessa": 6, "Prospetti contabili": 7, "Nota integrativa": 33,
           "Rendiconto finanziario": 197, "Elenco titoli e immobili": 203, "Relazione sulla gestione": 216,
           "Relazione Collegio Sindacale": 287, "Relazione Società di Revisione": 298, "Verbale assemblea": 308},
    2025: {"Introduzione": 1, "Premessa": 7, "Prospetti contabili": 8, "Nota integrativa": 34,
           "Rendiconto finanziario": 198, "Elenco titoli e immobili": 204, "Relazione sulla gestione": 218,
           "Relazione Collegio Sindacale": 284, "Relazione Società di Revisione": 298, "Verbale assemblea": 311},
}
QWEN_CORRECTIONS_2025 = {"Rendiconto finanziario": (42, 198), "Nota integrativa": (None, 34)}

# Section 3.3.3 (also original notebook cells 35-36)
CHUNKS_INITIAL = 1439
CHUNKS_INITIAL_PER_YEAR = {2023: 478, 2024: 474, 2025: 487}
CHUNKS_REMOVED = 93
CHUNKS_FINAL = 1346
CHUNKS_FINAL_PER_YEAR = {2023: 459, 2024: 446, 2025: 441}
REMOVED_MEDIAN_CHARS = 32
REMOVED_BELOW_50 = 73
FINAL_MEAN_CHARS = 1167.6     # thesis: "approximately 1,168"
FINAL_MEDIAN_CHARS = 1155.5   # thesis: "approximately 1,156"
CHUNK_SIZE, CHUNK_OVERLAP = 2000, 400
FINANCIAL_METADATA_FEATURES = 18

# Section 3.4.1
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_DIM = 384

# Section 3.4.2-3.4.3 (final textual retrieval configuration)
TEXT_WEIGHTS = {"faiss_weight": 0.15, "bm25_weight": 0.50, "metadata_weight": 0.35}
TEXT_THRESHOLD = 0.40
CANDIDATES_PER_RETRIEVER = 300
POOL_TOP = 30
MAX_SELECTED = 6
TABLE_3_2 = [  # configuration, faiss, bm25, metadata, objective (30-query validation set)
    ("A", 0.15, 0.50, 0.35, 0.4701),
    ("E", 0.10, 0.40, 0.50, 0.4264),
    ("D", 0.20, 0.30, 0.50, 0.4139),
    ("C", 0.15, 0.30, 0.55, 0.4056),
    ("B", 0.15, 0.25, 0.60, 0.4004),
]
GRID_COMBINATIONS = 120
GRID_QUERIES = 24
THRESHOLD_VALUES = 13
THRESHOLD_BEST = (0.45, 0.4033)
THRESHOLD_FINAL = (0.40, 0.4027)

# Section 3.5
QWEN_MODEL_ID = "Qwen/Qwen3.5-9B"
GEN_REPETITION_PENALTY = 1.10
GEN_MAX_TOKENS_COMPARISON = 450
CONTEXT_MAX_CHARS = 14000
CONTEXT_MAX_CHARS_PER_DOC = 2200

# Section 3.6
SCREENING_CANDIDATES = 598
SCREENING_CANDIDATES_PER_YEAR = {2023: 199, 2024: 199, 2025: 200}
VISUAL_KB_ACTIVE = 596
VISUAL_CHART = 22
VISUAL_MIXED = 9
VISUAL_WEIGHTS = {"faiss": 0.315, "bm25": 0.585, "metadata": 0.100}

# Table 4.1 / 4.2
TOPIC = {"n": 650, "correct": 644, "accuracy": 0.9908, "macro_precision": 0.9913,
         "macro_recall": 0.9908, "macro_f1": 0.9908}
INTENT = {"n": 300, "correct": 294, "accuracy": 0.9800, "macro_precision": 0.9809,
          "macro_recall": 0.9800, "macro_f1": 0.9800}
ROUTING = {"n": 120, "correct": 111, "accuracy": 0.9250, "macro_precision": 0.9310,
           "macro_recall": 0.9250, "macro_f1": 0.9241}
ROUTING_CORRECT_PER_ROUTE = {"AT": 30, "AV": 29, "CT": 28, "CV": 24}

# Table 4.3 (Hit@5, MRR@5, nDCG@5, Complete Evidence@5)
TABLE_4_3 = {
    ("Overall", "BM25"): (0.5000, 0.271, 0.219, 0.3833),
    ("Overall", "Hybrid"): (0.5500, 0.365, 0.286, 0.5000),
    ("Annual", "BM25"): (0.6667, 0.344, 0.315, 0.6667),
    ("Annual", "Hybrid"): (0.7333, 0.470, 0.398, 0.7333),
    ("Comparison", "BM25"): (0.3333, 0.198, 0.122, 0.1000),
    ("Comparison", "Hybrid"): (0.3667, 0.259, 0.175, 0.2667),
}
# Table 4.4 (Pool Hit, Selected Hit, Complete evidence)
TABLE_4_4 = {"AT": (0.9667, 0.8000, 0.8000), "CT": (0.6667, 0.3667, 0.3000)}
# Table 4.5 (Hit@5, MRR@5, nDCG@5, Complete Evidence@5)
TABLE_4_5 = {
    "Overall": (0.8667, 0.614, 0.458, 0.6667),
    "Annual": (0.9333, 0.539, 0.492, 0.9333),
    "Comparison": (0.8000, 0.689, 0.425, 0.4000),
}

# Table 4.6 (Correctness, Faithfulness, Completeness, Citation Quality); None = N/A
TABLE_4_6 = {
    "AT": (3.88, 4.00, 4.13, 4.75),
    "AV": (4.29, 4.71, 4.14, 4.29),
    "CT": (3.75, None, 4.00, 4.50),
    "CV": (4.00, 4.00, 4.29, 4.57),
}
FAITHFULNESS_AVAILABLE = {"AT": 8, "AV": 7, "CT": 0, "CV": 2}
E2E_COMPOSITION = {"AT": 8, "AV": 7, "CT": 8, "CV": 7}
JUDGE_MODEL = "gemini-3.8-flash"
JUDGE_VERSION = "rerun_visual_aware_single_rubric_v1"

# Section 4.5.3 and Table 4.7: manual audit (exists only in the thesis text)
AUDIT_COUNTS = {  # route: (PASS, WARNING, FAIL)
    "AT": (5, 2, 1), "AV": (6, 0, 1), "CT": (5, 1, 2), "CV": (5, 2, 0),
}
AUDIT_CASES = [
    ("AT04", "WARNING", "Incorrect accounting classification (C.I instead of C.II), while the main question was addressed."),
    ("AT06", "WARNING", "Correct explanation of the requested valuation methodology; inaccurate, unrequested figures."),
    ("CT04", "WARNING", "Correct amounts and variation, one mislabeling of 2025 premiums, correctly identified elsewhere."),
    ("CV05", "WARNING", "Correct statement selection, continuation pages omitted, unrequested correct figures for 2024 and 2025, omitted for 2023."),
    ("CV07", "WARNING", "Correct visual evidence for both years, textual comment uses claims provisions instead of total technical provisions."),
    ("AT08", "FAIL", "Land and buildings incorrectly assigned the same depreciation treatment, although only buildings are depreciated."),
    ("AV05", "FAIL", "Displayed a specific investment appendix instead of the requested general statement."),
    ("CT07", "FAIL", "Incorrect subtotal selected, reversed direction of the variation."),
    ("CT08", "FAIL", "Non equivalent accounting aggregates compared, unreliable variation."),
]
CASE_STUDIES = ["E2E_AT_03", "E2E_AV_04", "E2E_AV_06", "E2E_AV_07", "E2E_CT_05", "E2E_CT_07", "E2E_CV_01", "E2E_CV_05"]

# ------------------------------------------------------------------ values used by src/results/verify
# Section 4.1 / 4.2: classifier datasets and where the errors go (thesis text)
TOPIC_SPLIT = {"total": 3900, "train": 2730, "validation": 520, "test": 650, "per_class_test": 50}
INTENT_SPLIT = {"total": 1830, "train": 1290, "validation": 240, "test": 300, "per_class_test": 50}
TOPIC_ERRORS = {("assemblea_destinazione_utile", "riserve_tecniche"): 2,
                ("sinistri_indicatori_danni", "indicatori_economici"): 4}
INTENT_ERRORS = {("summary", "list"): 5, ("list", "summary"): 1}
ROUTING_ERRORS = {("CV", ("CT",)): 4, ("CV", ("AT", "AV")): 2, ("CT", ("AT",)): 2, ("AV", ("AT",)): 1}

# Section 3.4.3: best configuration of the grid search
GRID_BEST_WEIGHTS = "0.15/0.25/0.60"

# Section 4.4, text around Table 4.5: (questions that satisfy the metric, questions)
TABLE_4_5_COUNTS = {
    ("Overall", "Hit@5"): (26, 30), ("Overall", "Complete Visual Evidence@5"): (20, 30),
    ("Annual", "Hit@5"): (14, 15), ("Comparison", "Hit@5"): (12, 15),
    ("Comparison", "Complete Visual Evidence@5"): (6, 15),
}

# Section 4.5.3: overall audit
AUDIT_TOTALS = {"PASS": 21, "WARNING": 5, "FAIL": 4}
FAITHFULNESS_TOTAL = 17

# Table 5.1: category: (queries, mean s, median s, P95 s, mean Qwen calls)
TABLE_5_1 = {"AT": (11, 131.1, 44.7, 399.3, 6.2), "AV": (9, 24.6, 24.6, 41.7, 2.1),
             "CT": (14, 425.3, 412.6, 741.2, 20.5), "CV": (11, 440.5, 362.6, 807.8, 20.7),
             "Overall": (45, 277.0, 269.0, 681.5, 13.4)}
# Section 5.3.1: share of the total execution time (%), correlations, repeated runs
LATENCY_SHARES = {("qwen_inference", None): 94.9, ("qwen_inference", "CT"): 95.7, ("qwen_inference", "CV"): 94.7,
                  ("qwen_input_prep", None): 1.2, ("text_retrieval", None): 0.36,
                  ("visual_retrieval", None): 0.1, ("classification", None): 0.14}
LATENCY_CORRELATIONS = {"tokens": 0.9985, "calls": 0.9491}
LATENCY_REPEATS = {"queries": 8, "cv_min": 0.14, "cv_max": 4.91, "measured_runs": 61}
# Table 5.2: operation: (mean seconds per comparison query, share %)
TABLE_5_2 = {"readings_structured": (335.5, 77.7), "readings_without_match": (61.2, 14.2),
             "selection_followed": (9.9, 2.3), "selection_not_followed": (3.1, 0.7),
             "final_answer": (18.4, 4.3), "visual_and_other": (3.9, 0.9), "totale": (432.0, 100.0)}
TABLE_5_2_LABELS = {"readings_structured": "Readings triggering structured transcription",
                    "readings_without_match": "Readings without matching values",
                    "selection_followed": "Page selection followed by reading",
                    "selection_not_followed": "Page selection not followed by reading",
                    "final_answer": "Final answer generation",
                    "visual_and_other": "Visual evidence and other operations"}
COMPARISON_READINGS = {"queries": 25, "readings": 205, "structured": 104, "without_match": 101, "years": 58,
                       "structured_s": 80.6, "without_match_s": 15.2, "per_year": 3.5, "reading_share": 92}
# Section 3.3.2: outcome of the structural validator per year (WARNING, ERROR) before Qwen
VALIDATOR_ALERTS = {2023: (1, 0), 2024: (1, 0)}
# Section 3.4.3: composition of the 30-question validation set (single year, comparison)
VALIDATION_SET = {"single_year": 18, "comparison": 12}
# Table 4.1: textual retrieval benchmark
TEXT_BENCHMARK = {"AT": 30, "CT": 30}
