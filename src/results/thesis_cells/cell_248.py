# Verbatim copy of the original thesis notebook (TESI_DELLACASA_METRICHE_FINALI), cell 248:
# 4.3 textual retrieval - data loading & validation
# Executed unchanged by src/results/phases_05_11.py on the saved evaluation files.
# Do not edit: the logic must stay identical to the thesis evaluation.


# ============================================================
# 4.3 - OFFLINE RE-EVALUATION: DATA LOADING & VALIDATION
# Ground truth unificata, 60 domande VERIFIED
# ============================================================

from pathlib import Path
import json
import numpy as np
import pandas as pd
from IPython.display import display
from google.colab import drive

# 1. Mount Google Drive
drive.mount("/content/drive")

DIR = Path("/content/drive/MyDrive/TESI/evaluation")
OUT = DIR / "recalculated_4_3_pdf_confirmed"
OUT.mkdir(parents=True, exist_ok=True)

# 2. Input files
FILES = {
    "qrels": DIR / "QRELS_60_CT_CORREZIONI_PDF_CONFERMATE.csv",
    "ranking": DIR / "retrieval_source_judgments_900_provisional.csv",
    "selection": DIR / "text_evidence_selection_results.csv",
}

for name, path in FILES.items():
    if not path.is_file():
        raise FileNotFoundError(f"File mancante ({name}): {path}")

# 3. Load saved data
qrels = pd.read_csv(FILES["qrels"], encoding="utf-8-sig")
ranking = pd.read_csv(FILES["ranking"], encoding="utf-8-sig")
selection = pd.read_csv(FILES["selection"], encoding="utf-8-sig")

# 4. Basic consistency checks
assert len(qrels) == 60, "Attese 60 domande nella ground truth."
assert qrels["id"].is_unique, "ID duplicati nella ground truth."

assert len(selection) == 60, "Attesi 60 risultati di selezione."
assert selection["id"].is_unique, "ID duplicati nei risultati SELECTED."

required_columns = [
    "id",
    "question",
    "expected_route",
    "target_years",
    "original_relevant_pages",
    "relevant_pages",
    "partial_pages",
    "annotation_status",
]

missing = [c for c in required_columns if c not in qrels.columns]
assert not missing, f"Colonne mancanti: {missing}"

assert qrels["annotation_status"].eq("VERIFIED").all(), (
    "Alcune domande non hanno annotation_status = VERIFIED."
)

# 5. Validate source data alignment
ranktext = ranking[
    ranking["evaluation"].astype(str).str.upper().eq("TEXT")
].copy()

assert set(ranktext["system"]) == {"BM25", "Final Hybrid"}
assert len(ranktext.groupby(["system", "id"])) == 120

assert set(qrels["id"]) == set(selection["id"]) == set(ranktext["id"]), (
    "Gli ID delle domande non coincidono nei tre file."
)

# 6. Validate JSON fields and unified relevant pages
for _, row in qrels.iterrows():
    qid = row["id"]

    original = json.loads(row["original_relevant_pages"])
    relevant = json.loads(row["relevant_pages"])
    target_years = json.loads(row["target_years"])

    assert isinstance(original, dict), f"{qid}: original non valido"
    assert isinstance(relevant, dict), f"{qid}: relevant non valido"
    assert isinstance(target_years, list), f"{qid}: anni non validi"

    for year, original_pages in original.items():
        current_pages = relevant.get(str(year), [])

        assert set(map(int, original_pages)).issubset(
            set(map(int, current_pages))
        ), f"{qid}: alcune pagine originali mancano in relevant_pages"

# 7. Report
print("VALIDAZIONE COMPLETATA")
print(f"Domande: {len(qrels)}")
print(f"Ranking BM25 + Hybrid: {len(ranktext.groupby(['system', 'id']))}")
print(f"Risultati POOL/SELECTED: {len(selection)}")
print(f"Annotazioni VERIFIED: {qrels['annotation_status'].eq('VERIFIED').sum()}")
print()
print("La valutazione utilizzerà:")
print("  original_relevant_pages -> benchmark originale")
print("  relevant_pages          -> ground truth unificata")
print("  partial_pages           -> evidenze parziali (separate)")

display(
    qrels.groupby("expected_route")
    .size()
    .rename("Questions")
    .to_frame()
)

