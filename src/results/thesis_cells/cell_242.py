# Verbatim copy of the original thesis notebook (TESI_DELLACASA_METRICHE_FINALI), cell 242:
# 4.2.1 routing benchmark - data loading
# Executed unchanged by src/results/phases_05_11.py on the saved evaluation files.
# Do not edit: the logic must stay identical to the thesis evaluation.


# ============================================================
# 4.2.1 ROUTING BENCHMARK - DATA LOADING AND VALIDATION
# ============================================================

from pathlib import Path
import pandas as pd
from IPython.display import display

ROUTING_CSV_PATH = Path(
    "/content/drive/MyDrive/TESI/"
    "routing_benchmark_120_verifica_bilanci.csv"
)

ROUTE_NAMES = {
    "AT": "Annual Text",
    "AV": "Annual Visual",
    "CT": "Comparison Text",
    "CV": "Comparison Visual"
}

ROUTE_ORDER = list(ROUTE_NAMES)

if not ROUTING_CSV_PATH.exists():
    raise FileNotFoundError(
        f"Routing benchmark not found: {ROUTING_CSV_PATH}"
    )

df_routing_benchmark = pd.read_csv(
    ROUTING_CSV_PATH,
    encoding="utf-8-sig"
)

required_columns = {
    "id", "expected_route", "question"
}

missing_columns = (
    required_columns - set(df_routing_benchmark.columns)
)

if missing_columns:
    raise ValueError(
        f"Missing benchmark columns: {sorted(missing_columns)}"
    )

# Normalize mandatory fields
for col in ["id", "expected_route", "question"]:
    df_routing_benchmark[col] = (
        df_routing_benchmark[col].fillna("").astype(str).str.strip()
    )

# Validate benchmark integrity
assert len(df_routing_benchmark) == 120
assert df_routing_benchmark["id"].is_unique
assert df_routing_benchmark["question"].ne("").all()
assert df_routing_benchmark["expected_route"].isin(ROUTE_ORDER).all()

assert (
    df_routing_benchmark["expected_route"]
    .value_counts()
    .reindex(ROUTE_ORDER, fill_value=0)
    .eq(30)
    .all()
)

normalized_questions = (
    df_routing_benchmark["question"]
    .str.casefold()
    .str.replace(r"\s+", " ", regex=True)
)

assert normalized_questions.is_unique

# Manual approval remains pending
ROUTING_BENCHMARK_APPROVED = False

print("ROUTING BENCHMARK LOADED")
print("Total questions:", len(df_routing_benchmark))

print("\nQuestions by processing pathway:")
display(
    df_routing_benchmark["expected_route"]
    .value_counts()
    .reindex(ROUTE_ORDER)
    .rename_axis("Route")
    .reset_index(name="Questions")
)

if "document_check" in df_routing_benchmark.columns:
    print("\nDocument verification status:")
    display(
        df_routing_benchmark["document_check"]
        .value_counts(dropna=False)
    )

if "manual_approval" in df_routing_benchmark.columns:
    print("\nManual approval status:")
    display(
        df_routing_benchmark["manual_approval"]
        .value_counts(dropna=False)
    )

display(
    df_routing_benchmark[
        ["id", "expected_route", "question"]
    ].head(12)
)

print("\nBenchmark status: PROVISIONAL")

