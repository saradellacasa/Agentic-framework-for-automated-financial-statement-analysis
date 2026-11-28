
# ============================================================
# 4.4.2 VISUAL RETRIEVAL - SAFE RESUME AND REVISED QUERIES
# Reuse 28 saved results and rerun only changed questions
# No Qwen, no embedding reconstruction
# ============================================================

import json
import time
import hashlib
import traceback
import shutil
import pandas as pd
from pathlib import Path
from datetime import datetime

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

VISUAL_EVAL_DIR = Path(
    "/content/drive/MyDrive/TESI/evaluation"
)

VISUAL_BENCHMARK_PATH = (
    VISUAL_EVAL_DIR /
    "visual_retrieval_benchmark_30_revisionato.csv"
)

VISUAL_RESULTS_PATH = (
    VISUAL_EVAL_DIR /
    "visual_retrieval_results_30.jsonl"
)

VISUAL_TOP_K = 10

VISUAL_WEIGHTS = {
    "faiss_weight": 0.315,
    "bm25_weight": 0.585,
    "metadata_weight": 0.10
}

REVISED_QUESTION_IDS = {
    "V44_AV_15",
    "V44_CV_14"
}

# ------------------------------------------------------------
# 2. Load benchmark
# ------------------------------------------------------------

df_visual_eval = pd.read_csv(
    VISUAL_BENCHMARK_PATH,
    encoding="utf-8-sig"
).fillna("")

assert len(df_visual_eval) == 30
assert df_visual_eval["id"].is_unique

if not callable(globals().get("retrieve_visual_descriptions")):
    raise RuntimeError(
        "Visual retrieval function is not loaded."
    )

if "df_visual_kb_active" not in globals():
    raise RuntimeError(
        "Active Visual KB is not available."
    )

# ------------------------------------------------------------
# 3. Reproduce the original checkpoint hash
# ------------------------------------------------------------

def visual_case_hash(row):

    payload = {
        "id": str(row["id"]),
        "question": str(row["question"]),
        "target_years": str(row["target_years"]),
        "weights": VISUAL_WEIGHTS,
        "top_k": VISUAL_TOP_K
    }

    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            ensure_ascii=False
        ).encode("utf-8")
    ).hexdigest()


# ------------------------------------------------------------
# 4. Read previous results
# ------------------------------------------------------------

def load_visual_results(path):

    latest = {}

    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    result = json.loads(line)
                    latest[str(result["id"])] = result

    return latest


saved = load_visual_results(VISUAL_RESULTS_PATH)

# ------------------------------------------------------------
# 5. Verify unchanged questions
# ------------------------------------------------------------

for _, row in df_visual_eval.iterrows():

    case_id = str(row["id"])
    previous = saved.get(case_id)

    if previous is None:
        continue

    expected_hash = visual_case_hash(row)

    if previous.get("case_hash") != expected_hash:

        if case_id not in REVISED_QUESTION_IDS:
            raise ValueError(
                f"Unexpected benchmark change: {case_id}. "
                "Review before continuing."
            )

        print(
            f"Expected question revision detected: {case_id}"
        )

# ------------------------------------------------------------
# 6. Backup previous results
# ------------------------------------------------------------

if VISUAL_RESULTS_PATH.exists():

    backup_path = VISUAL_RESULTS_PATH.with_name(
        "visual_retrieval_results_30_BACKUP_BEFORE_PATCH.jsonl"
    )

    if not backup_path.exists():
        shutil.copy2(
            VISUAL_RESULTS_PATH,
            backup_path
        )
        print("Backup created:", backup_path)
    else:
        print("Existing backup preserved:", backup_path)

# ------------------------------------------------------------
# 7. Identify questions requiring execution
# ------------------------------------------------------------

to_run = []

for _, row in df_visual_eval.iterrows():

    case_id = str(row["id"])
    previous = saved.get(case_id)

    already_valid = (
        previous is not None
        and previous.get("status") == "completed"
        and previous.get("case_hash") == visual_case_hash(row)
    )

    if already_valid:
        continue

    to_run.append(row)

print("\nVISUAL RETRIEVAL STATUS")
print("Total benchmark questions:", len(df_visual_eval))
print("Reusable completed results:", len(df_visual_eval) - len(to_run))
print("Questions to execute:", len(to_run))

for row in to_run:
    print("-", row["id"], row["question"])

# ------------------------------------------------------------
# 8. Execute missing or revised questions
# ------------------------------------------------------------

for row in to_run:

    case_id = str(row["id"])
    question = str(row["question"])
    years = json.loads(row["target_years"])

    print("\n" + "=" * 70, flush=True)
    print(f"RUNNING {case_id}", flush=True)
    print(question, flush=True)
    print("=" * 70, flush=True)

    start = time.perf_counter()

    record = {
        "id": case_id,
        "case_hash": visual_case_hash(row),
        "question": question,
        "expected_route": row["expected_route"],
        "target_years": years,
        "status": "error",
        "retrieved_pages": [],
        "error": None
    }

    try:

        documents = retrieve_visual_descriptions(
            query=question,
            k=VISUAL_TOP_K,
            candidate_k=len(df_visual_kb_active),
            target_years=years,
            **VISUAL_WEIGHTS
        )

        ranking = []
        seen = set()

        for doc in documents:

            key = (
                int(doc["year"]),
                int(doc["page"])
            )

            if key not in seen:
                seen.add(key)
                ranking.append([key[0], key[1]])

        record["retrieved_pages"] = ranking[:VISUAL_TOP_K]
        record["status"] = "completed"

    except Exception as exc:

        record["error"] = (
            f"{type(exc).__name__}: {exc}"
        )

        record["traceback"] = (
            traceback.format_exc()[-2000:]
        )

    record["execution_time_s"] = round(
        time.perf_counter() - start,
        3
    )

    # Append the latest result for this question.
    # Previously saved results remain untouched.
    with open(
        VISUAL_RESULTS_PATH,
        "a",
        encoding="utf-8"
    ) as f:

        f.write(
            json.dumps(
                record,
                ensure_ascii=False
            ) + "\n"
        )
        f.flush()

    print(
        f"{case_id}: {record['status']} | "
        f"{record['execution_time_s']:.2f}s",
        flush=True
    )

    if record["error"]:
        print("ERROR:", record["error"], flush=True)

    # Mark the revised question as verified only after
    # its retrieval has completed successfully.
    if record["status"] == "completed":

        mask = df_visual_eval["id"].eq(case_id)

        df_visual_eval.loc[
            mask, "annotation_status"
        ] = "VERIFIED"

        df_visual_eval.to_csv(
            VISUAL_BENCHMARK_PATH,
            index=False,
            encoding="utf-8-sig"
        )

# ------------------------------------------------------------
# 9. Final consistency check
# ------------------------------------------------------------

latest = load_visual_results(VISUAL_RESULTS_PATH)

valid_ids = []

invalid_ids = []

for _, row in df_visual_eval.iterrows():

    case_id = str(row["id"])
    result = latest.get(case_id)

    is_valid = (
        result is not None
        and result.get("status") == "completed"
        and result.get("case_hash") == visual_case_hash(row)
    )

    if is_valid:
        valid_ids.append(case_id)
    else:
        invalid_ids.append(case_id)

print("\n" + "=" * 70)
print("FINAL VISUAL RETRIEVAL STATUS")
print("=" * 70)

print("Valid completed results:", len(valid_ids), "/30")
print("Missing or invalid:", len(invalid_ids))

if invalid_ids:
    print("Cases requiring attention:", invalid_ids)
else:
    print("All 30 visual retrieval results are ready.")

print("\nAnnotation status:")
print(df_visual_eval["annotation_status"].value_counts())

if invalid_ids:
    raise RuntimeError(
        "Some visual retrieval results are not valid. "
        "Review the errors above."
    )

print("\nVISUAL RETRIEVAL READY FOR METRICS")
