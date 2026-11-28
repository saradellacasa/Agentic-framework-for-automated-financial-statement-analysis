"""Agentic routing (thesis 4.2): the 120 decisions taken again by the loaded planner.

The thesis cells compute Table 4.2 (routing row) and Figure 4.3 from
routing_predictions_provisional.csv. Here the decision function of the original
cell 242 is applied again to the 120 questions with the planner of this session.
The planner uses the two classifiers and rules only: no Qwen, no retrieval.
"""
from __future__ import annotations

import hashlib
import json

from .. import provenance as prov
from .. import thesis_reference as T
from . import common


def decision_function(session):
    ns = common.isolated_namespace(session)
    ns.update({"json": json, "hashlib": hashlib})
    common.cell_definitions(242, ["routing_case_hash", "evaluate_routing_decision"], ns)
    return ns


def check_label_maps(session) -> None:
    """The original notebook had to restart this evaluation after a wrong label mapping (cell 241)."""
    topic = {int(v) for v in session["label_map"].values()}
    intent = {int(v) for v in session["INTENT_LABEL_MAP"].values()}
    if topic != set(range(13)) or intent != set(range(6)) or len(session["id2label"]) != 13:
        raise RuntimeError("Mappe delle etichette Topic/Intent non coerenti: il routing non è valutabile")


def predict(session, benchmark):
    """One row per question, same columns as the saved predictions."""
    import pandas as pd
    check_label_maps(session)
    ns = decision_function(session)
    rows = []
    with common.qwen_blocked(session):
        for _, row in benchmark.iterrows():
            record = {"id": row["id"], "case_hash": ns["routing_case_hash"](row), "question": row["question"],
                      "expected_route": row["expected_route"]}
            try:
                decision = ns["evaluate_routing_decision"](row["question"])
                record.update(decision)
                record["error"] = ""
            except Exception as exc:  # same behaviour as the original cell: the case counts as wrong
                record.update({"predicted_route": "ERROR", "error": f"{type(exc).__name__}: {exc}"})
            for field in ("target_years", "comparison_years"):
                if isinstance(record.get(field), (list, tuple)):
                    record[field] = json.dumps(list(record[field]))
            record["correct"] = record["predicted_route"] == record["expected_route"]
            rows.append(record)
    return pd.DataFrame(rows)


def compare_predictions(saved, new):
    import pandas as pd
    merged = saved.merge(new, on="id", suffixes=("_salvato", "_rigenerato"))
    rows = []
    for _, r in merged.iterrows():
        record = {"id": r["id"], "question": r["question_rigenerato"], "atteso": r["expected_route_rigenerato"]}
        for field in ("predicted_route", "primary_intent", "topic", "visual_mode"):
            if f"{field}_salvato" in merged.columns:
                record[f"{field}_salvato"] = r[f"{field}_salvato"]
                record[f"{field}_rigenerato"] = r[f"{field}_rigenerato"]
        record["stesso_percorso"] = r["predicted_route_salvato"] == r["predicted_route_rigenerato"]
        rows.append(record)
    return pd.DataFrame(rows)


def compare_error_breakdown(w, results, source, origin, suffix=""):
    """Thesis 4.2: where the nine routing errors go."""
    wrong = results[~results["correct"].astype(bool)]

    def count(expected, predicted):
        return int(((wrong["expected_route"] == expected) & (wrong["predicted_route"].isin(predicted))).sum())

    for (expected, predicted), value in T.ROUTING_ERRORS.items():
        w.compare(f"errori {expected} -> {'/'.join(predicted)}{suffix}", value, count(expected, predicted), source,
                  origin=origin)
