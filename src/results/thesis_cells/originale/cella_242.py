
# ============================================================
# 4.2.2 ROUTING EVALUATION - EXECUTION
# ============================================================

import time
import json
import hashlib
import pandas as pd
from pathlib import Path
from IPython.display import display

# ------------------------------------------------------------
# 1. Verify that the implemented routing functions exist
# ------------------------------------------------------------

required_functions = [
    "agent_planner",
    "comparison_target_years",
    "comparison_output_mode"
]

missing_functions = [
    name for name in required_functions
    if not callable(globals().get(name))
]

if missing_functions:
    raise RuntimeError(
        f"Missing routing functions: {missing_functions}"
    )

# ------------------------------------------------------------
# 2. Lightweight checkpoint configuration
# ------------------------------------------------------------

ROUTING_OUTPUT_DIR = Path(
    "/content/drive/MyDrive/TESI/evaluation"
)
ROUTING_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ROUTING_RESULTS_PATH = (
    ROUTING_OUTPUT_DIR / "routing_predictions_provisional.csv"
)

# Change this to True only when intentionally restarting
# the evaluation after modifying the routing implementation.
RESTART_ROUTING_EVALUATION = False

# Hash each question and expected label to detect changes.
def routing_case_hash(row):
    payload = json.dumps(
        {
            "id": row["id"],
            "question": row["question"],
            "expected_route": row["expected_route"]
        },
        ensure_ascii=False,
        sort_keys=True
    )
    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


# ------------------------------------------------------------
# 3. Reproduce the implemented routing decision
# ------------------------------------------------------------

def evaluate_routing_decision(query):
    """
    Evaluate the planner and the actual routing condition
    without executing retrieval or answer generation.
    """

    plan = agent_planner(query)

    comparison_years = comparison_target_years(
        query, plan
    )

    use_comparison_agent = (
        len(comparison_years) >= 2
        and plan.get("primary_intent") != "explanation"
    )

    if use_comparison_agent:
        comparison_mode = comparison_output_mode(query)

        predicted_route = (
            "CT" if comparison_mode == "text" else "CV"
        )

    else:
        comparison_mode = None

        predicted_route = (
            "AV"
            if plan.get("visual_mode") == "required"
            else "AT"
        )

    return {
        "predicted_route": predicted_route,
        "primary_intent": plan.get("primary_intent"),
        "topic": plan.get("topic"),
        "target_years": plan.get("target_years"),
        "comparison_years": comparison_years,
        "visual_mode": plan.get("visual_mode"),
        "comparison_output_mode": comparison_mode,
        "use_comparison_agent": use_comparison_agent
    }


# ------------------------------------------------------------
# 4. Resume existing results when appropriate
# ------------------------------------------------------------

current_hashes = {
    row["id"]: routing_case_hash(row)
    for _, row in df_routing_benchmark.iterrows()
}

if ROUTING_RESULTS_PATH.exists() and not RESTART_ROUTING_EVALUATION:
    previous_results = pd.read_csv(
        ROUTING_RESULTS_PATH
    )

    if not {"id", "case_hash"}.issubset(previous_results.columns):
        raise ValueError("Existing checkpoint has an invalid format.")

    for _, row in previous_results.iterrows():
        case_id = str(row["id"])

        if (
            case_id not in current_hashes
            or row["case_hash"] != current_hashes[case_id]
        ):
            raise ValueError(
                "Benchmark differs from the saved checkpoint. "
                "Set RESTART_ROUTING_EVALUATION = True to restart."
            )

    routing_results = previous_results.to_dict("records")

    print("Recovered previous results:", len(routing_results))

else:
    routing_results = []
    print("Starting a new routing evaluation.")

completed_ids = {
    str(row["id"]) for row in routing_results
}

# ------------------------------------------------------------
# 5. Evaluate all remaining questions
# ------------------------------------------------------------

for _, row in df_routing_benchmark.iterrows():

    case_id = row["id"]

    if case_id in completed_ids:
        continue

    start = time.perf_counter()

    result_row = {
        "id": case_id,
        "case_hash": current_hashes[case_id],
        "question": row["question"],
        "expected_route": row["expected_route"]
    }

    try:
        decision = evaluate_routing_decision(
            row["question"]
        )

        result_row.update({
            **decision,
            "error": ""
        })

    except Exception as exc:
        result_row.update({
            "predicted_route": "ERROR",
            "primary_intent": None,
            "topic": None,
            "target_years": None,
            "comparison_years": None,
            "visual_mode": None,
            "comparison_output_mode": None,
            "use_comparison_agent": None,
            "error": f"{type(exc).__name__}: {exc}"
        })

    result_row["execution_time_s"] = round(
        time.perf_counter() - start, 3
    )

    result_row["correct"] = (
        result_row["predicted_route"]
        == result_row["expected_route"]
    )

    # Serialize list fields for lightweight CSV storage
    for field in ["target_years", "comparison_years"]:
        value = result_row.get(field)
        if isinstance(value, (list, tuple)):
            result_row[field] = json.dumps(value)

    routing_results.append(result_row)
    completed_ids.add(case_id)

    if len(routing_results) % 10 == 0:
        pd.DataFrame(routing_results).to_csv(
            ROUTING_RESULTS_PATH,
            index=False,
            encoding="utf-8-sig"
        )
        print(
            f"Checkpoint: {len(routing_results)}/"
            f"{len(df_routing_benchmark)}"
        )

# ------------------------------------------------------------
# 6. Finalize results
# ------------------------------------------------------------

df_routing_results = pd.DataFrame(routing_results)

df_routing_results = (
    df_routing_results
    .set_index("id")
    .loc[df_routing_benchmark["id"]]
    .reset_index()
)

df_routing_results["correct"] = (
    df_routing_results["expected_route"]
    == df_routing_results["predicted_route"]
)

df_routing_results.to_csv(
    ROUTING_RESULTS_PATH,
    index=False,
    encoding="utf-8-sig"
)

print("\nROUTING EVALUATION COMPLETED")
print("Questions evaluated:", len(df_routing_results))
print(
    "Correct predictions:",
    int(df_routing_results["correct"].sum())
)
print(
    "Execution errors:",
    int(df_routing_results["predicted_route"].eq("ERROR").sum())
)
print("Results saved to:", ROUTING_RESULTS_PATH)

display(
    df_routing_results[
        [
            "id",
            "expected_route",
            "predicted_route",
            "primary_intent",
            "visual_mode",
            "correct",
            "error"
        ]
    ]
)
