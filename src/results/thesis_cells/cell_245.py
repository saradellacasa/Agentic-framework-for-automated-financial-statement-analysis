# Verbatim copy of the original thesis notebook (TESI_DELLACASA_METRICHE_FINALI), cell 245:
# 4.2.3 routing - quantitative metrics (Tab. 4.2, Fig. 4.3)
# Executed unchanged by src/results/phases_05_11.py on the saved evaluation files.
# Do not edit: the logic must stay identical to the thesis evaluation.


# ============================================================
# 4.2.3 ROUTING EVALUATION - QUANTITATIVE METRICS
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from IPython.display import display

# ------------------------------------------------------------
# 1. Prepare evaluation labels
# ------------------------------------------------------------

if "df_routing_results" not in globals():
    raise RuntimeError("Run the routing evaluation first.")

if len(df_routing_results) != len(df_routing_benchmark):
    raise ValueError("Incomplete routing evaluation.")

y_true = df_routing_results["expected_route"].astype(str)
y_pred = df_routing_results["predicted_route"].astype(str)

route_order = ["AT", "AV", "CT", "CV"]

assert y_true.isin(route_order).all()
assert y_pred.isin(route_order + ["ERROR"]).all()

# ------------------------------------------------------------
# 2. Overall performance
# ------------------------------------------------------------

accuracy = accuracy_score(y_true, y_pred)

df_routing_metrics = pd.DataFrame([{
    "Questions": len(y_true),
    "Correct": int((y_true == y_pred).sum()),
    "Accuracy": accuracy,
    "Precision Macro": precision_score(
        y_true, y_pred,
        labels=route_order,
        average="macro",
        zero_division=0
    ),
    "Recall Macro": recall_score(
        y_true, y_pred,
        labels=route_order,
        average="macro",
        zero_division=0
    ),
    "F1 Macro": f1_score(
        y_true, y_pred,
        labels=route_order,
        average="macro",
        zero_division=0
    )
}])

print("OVERALL ROUTING PERFORMANCE")
display(df_routing_metrics.round(4))

# ------------------------------------------------------------
# 3. Per-route accuracy
# ------------------------------------------------------------

df_routing_per_route = (
    df_routing_results
    .assign(
        correct=y_true.eq(y_pred).to_numpy()
    )
    .groupby("expected_route")
    .agg(
        Questions=("correct", "size"),
        Correct=("correct", "sum")
    )
    .reindex(route_order)
)

df_routing_per_route["Accuracy"] = (
    df_routing_per_route["Correct"]
    / df_routing_per_route["Questions"]
)

print("\nPER-ROUTE PERFORMANCE")
display(df_routing_per_route.round(4))

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_true,
        y_pred,
        labels=route_order,
        target_names=[ROUTE_NAMES[r] for r in route_order],
        digits=4,
        zero_division=0
    )
)

# ------------------------------------------------------------
# 4. Confusion matrix
# ------------------------------------------------------------

matrix_labels = route_order.copy()

if (y_pred == "ERROR").any():
    matrix_labels.append("ERROR")

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=matrix_labels
)

fig, ax = plt.subplots(figsize=(8, 6))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=matrix_labels
)

disp.plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    colorbar=False
)

ax.set_title("Routing Evaluation - Confusion Matrix")
ax.set_xlabel("Predicted route")
ax.set_ylabel("Expected route")

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 5. Accuracy by processing pathway
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 5))

values = df_routing_per_route["Accuracy"] * 100

bars = ax.bar(
    [ROUTE_NAMES[r] for r in route_order],
    values
)

for bar, value in zip(bars, values):
    ax.annotate(
        f"{value:.1f}%",
        xy=(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height()
        ),
        xytext=(0, 5),
        textcoords="offset points",
        ha="center",
        va="bottom"
    )

ax.set_ylim(0, 110)
ax.set_ylabel("Accuracy (%)")
ax.set_title("Routing Accuracy by Processing Pathway")
ax.tick_params(axis="x", rotation=10)

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 6. Descriptive Wilson confidence interval
# ------------------------------------------------------------

n = len(y_true)
z = 1.96

denominator = 1 + z**2 / n

center = (
    accuracy + z**2 / (2 * n)
) / denominator

margin = (
    z * np.sqrt(
        accuracy * (1 - accuracy) / n
        + z**2 / (4 * n**2)
    )
) / denominator

print("\nOVERALL ACCURACY")
print(f"Accuracy: {accuracy:.2%}")
print(
    "Descriptive Wilson 95% interval:",
    f"[{max(0, center-margin):.2%}, "
    f"{min(1, center+margin):.2%}]"
)

print(
    "\nNote: The confidence interval assumes "
    "independent observations and does not account "
    "for benchmark construction or topic correlations."
)

if not ROUTING_BENCHMARK_APPROVED:
    print("\nSTATUS: PROVISIONAL EVALUATION")

