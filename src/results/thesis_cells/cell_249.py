# Verbatim copy of the original thesis notebook (TESI_DELLACASA_METRICHE_FINALI), cell 249:
# 4.3.2 ground truth validation
# Executed unchanged by src/results/phases_05_11.py on the saved evaluation files.
# Do not edit: the logic must stay identical to the thesis evaluation.


# ============================================================
# 4.3.2 RETRIEVAL GROUND TRUTH VALIDATION
# ============================================================

import json
import pandas as pd
from IPython.display import display

# Usa la ground truth già caricata nella cella precedente
df_text_benchmark = qrels.copy()

def parse_target_years(value):
    if pd.isna(value) or str(value).strip() == "":
        return []
    years = json.loads(str(value))
    if not isinstance(years, list):
        raise ValueError("target_years must be a JSON list.")
    return [int(y) for y in years]


def parse_relevant_pages(value):
    if pd.isna(value) or str(value).strip() == "":
        return {}

    data = json.loads(str(value))

    if not isinstance(data, dict):
        raise ValueError("relevant_pages must be a JSON object.")

    return {
        int(year): sorted(set(int(p) for p in pages))
        for year, pages in data.items()
    }


df_text_benchmark["years_parsed"] = (
    df_text_benchmark["target_years"]
    .map(parse_target_years)
)

df_text_benchmark["qrels_parsed"] = (
    df_text_benchmark["relevant_pages"]
    .map(parse_relevant_pages)
)

# Validate annotations against available reporting years
available_years = {2023, 2024, 2025}

def annotation_is_valid(row):

    years = row["years_parsed"]
    qrels = row["qrels_parsed"]

    if not years or not qrels:
        return False

    if not set(years).issubset(available_years):
        return False

    if set(qrels) != set(years):
        return False

    if any(
        not pages or any(page < 1 for page in pages)
        for pages in qrels.values()
    ):
        return False

    return True


df_text_benchmark["annotation_valid"] = (
    df_text_benchmark.apply(annotation_is_valid, axis=1)
)

df_text_benchmark["ready"] = (
    df_text_benchmark["annotation_status"]
    .astype(str).str.upper().eq("VERIFIED")
    & df_text_benchmark["annotation_valid"]
)

print("TEXTUAL RETRIEVAL GROUND TRUTH")
print("Total questions:", len(df_text_benchmark))
print("Ready for evaluation:", int(df_text_benchmark["ready"].sum()))
print("Pending:", int((~df_text_benchmark["ready"]).sum()))

display(
    df_text_benchmark[
        [
            "id", "question", "target_years",
            "relevant_pages", "annotation_status",
            "ready"
        ]
    ]
)

# Use only verified annotations.
df_text_eval = df_text_benchmark[
    df_text_benchmark["ready"]
].copy().reset_index(drop=True)

