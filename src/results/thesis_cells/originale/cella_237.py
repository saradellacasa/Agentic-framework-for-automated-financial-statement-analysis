
# ============================================================
# 4.1.3 CLASSIFIER EVALUATION - DATASET SPLIT INDEPENDENCE
# ============================================================

# Check exact normalized overlap across train, validation
# and test splits, together with within-split duplicates.
#
# This evaluation is independent of classifier inference.

import re
import pandas as pd

from IPython.display import display

def normalize_eval_question(text):
    """Normalize question text for exact duplicate checks."""
    text = str(text).casefold().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def check_classifier_split_independence(
    classifier_name,
    train,
    validation,
    test
):

    datasets = {
        "Train": train,
        "Validation": validation,
        "Test": test
    }

    normalized = {}

    for split_name, data in datasets.items():

        if "text" not in data.columns:
            raise ValueError(
                f"{classifier_name}: missing text column "
                f"in {split_name}"
            )

        normalized[split_name] = set(
            data["text"]
            .dropna()
            .map(normalize_eval_question)
        )

    comparisons = [
        ("Train", "Validation"),
        ("Train", "Test"),
        ("Validation", "Test")
    ]

    rows = []

    for split_a, split_b in comparisons:

        overlap = (
            normalized[split_a]
            & normalized[split_b]
        )

        rows.append({
            "Classifier": classifier_name,
            "Split A": split_a,
            "Split B": split_b,
            "Overlapping Questions": len(overlap),
            "Status": (
                "PASS" if not overlap else "WARNING"
            )
        })

        if overlap:
            print(
                f"\n{classifier_name}: "
                f"overlap between {split_a} and {split_b}"
            )

            for question in sorted(overlap)[:5]:
                print("-", question)

    return rows


# ------------------------------------------------------------
# 1. Check required datasets
# ------------------------------------------------------------

required_datasets = [
    "train_df",
    "eval_df",
    "test_df",
    "intent_train_df",
    "intent_eval_df",
    "intent_test_df"
]

missing_datasets = [
    name
    for name in required_datasets
    if name not in globals()
]

if missing_datasets:
    raise RuntimeError(
        f"Missing datasets: {missing_datasets}"
    )

# ------------------------------------------------------------
# 2. Cross-split overlap checks
# ------------------------------------------------------------

split_check_rows = []

split_check_rows.extend(
    check_classifier_split_independence(
        "Topic Classifier",
        train_df,
        eval_df,
        test_df
    )
)

split_check_rows.extend(
    check_classifier_split_independence(
        "Intent Classifier",
        intent_train_df,
        intent_eval_df,
        intent_test_df
    )
)

df_split_checks = pd.DataFrame(split_check_rows)

print("\nDATASET SPLIT INDEPENDENCE SUMMARY")
display(df_split_checks)

if (df_split_checks["Overlapping Questions"] == 0).all():
    print(
        "\nPASS: No exact normalized question "
        "overlaps detected."
    )
else:
    print("\nWARNING: Question overlaps detected.")

# ------------------------------------------------------------
# 3. Within-split duplicate checks
# ------------------------------------------------------------

duplicate_rows = []

for name, train, validation, test in [
    ("Topic", train_df, eval_df, test_df),
    (
        "Intent",
        intent_train_df,
        intent_eval_df,
        intent_test_df
    )
]:

    for split_name, data in [
        ("Train", train),
        ("Validation", validation),
        ("Test", test)
    ]:

        duplicates = (
            data["text"]
            .map(normalize_eval_question)
            .duplicated()
            .sum()
        )

        duplicate_rows.append({
            "Classifier": name,
            "Split": split_name,
            "Duplicate Questions": int(duplicates)
        })

df_split_duplicates = pd.DataFrame(
    duplicate_rows
)

print("\nDUPLICATES WITHIN INDIVIDUAL SPLITS")
display(df_split_duplicates)

print(
    "\nNote: Exact duplicate checks do not exclude "
    "semantically similar or paraphrased questions."
)

print("\nDataset independence analysis completed.")
