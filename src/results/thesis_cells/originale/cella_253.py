
# ============================================================
# 4.3.6 TEXTUAL RETRIEVAL - BENCHMARK INDEPENDENCE
# ============================================================

import re
import unicodedata
import pandas as pd
from IPython.display import display

def normalize_retrieval_question(text):
    text = unicodedata.normalize("NFKC", str(text))
    text = text.casefold().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

if "df_text_benchmark" not in globals():
    raise RuntimeError("Run ground truth validation first.")

historical_datasets = {
    "Weight calibration (24)": "weight_calibration_cases",
    "Weight validation (30)": "validation_cases",
    "Reviewed validation": "reviewed",
    "Legacy calibration": "legacy_qrels"
}

benchmark_norm = {
    normalize_retrieval_question(q)
    for q in df_text_benchmark["question"]
}

overlap_rows = []
all_overlaps = set()
missing_datasets = []

for description, variable in historical_datasets.items():

    data = globals().get(variable)

    if not isinstance(data, pd.DataFrame):
        missing_datasets.append(variable)
        continue

    query_col = next(
        (c for c in ["query", "question", "text"]
         if c in data.columns),
        None
    )

    if query_col is None:
        missing_datasets.append(variable)
        continue

    historical_norm = {
        normalize_retrieval_question(q)
        for q in data[query_col].dropna()
    }

    overlap = benchmark_norm & historical_norm
    all_overlaps.update(overlap)

    overlap_rows.append({
        "Historical Dataset": description,
        "Questions": len(historical_norm),
        "Exact Normalized Overlaps": len(overlap)
    })

df_retrieval_leakage = pd.DataFrame(overlap_rows)

print("BENCHMARK INDEPENDENCE CHECK")
display(df_retrieval_leakage)

print("\nTotal unique overlaps:", len(all_overlaps))

if all_overlaps:
    print("\nOVERLAPPING QUESTIONS:")
    for q in sorted(all_overlaps):
        print("-", q)
else:
    print("No normalized exact overlaps detected.")

if missing_datasets:
    print("\nHistorical datasets not checked:")
    print(missing_datasets)

print(
    "\nNOTE: This check cannot exclude semantic paraphrases "
    "or questions previously used outside these datasets."
)
