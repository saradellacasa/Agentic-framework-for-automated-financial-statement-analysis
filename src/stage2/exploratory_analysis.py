"""Original notebook cell 26; migrated without changing algorithms.
Requires stage runner context; not intended for standalone import.
"""

# ============================================================
# 3. EXPLORATORY DOCUMENT ANALYSIS
# Generali Italia Financial Statements 2023, 2024, 2025
# Run after document extraction and section segmentation
# ============================================================

import os
import re
import fitz
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from IPython.display import display

YEARS = [2023, 2024, 2025]
NATIVE_THRESHOLD = 60

# ------------------------------------------------------------
# 0. Preliminary checks and data preparation
# ------------------------------------------------------------

assert "df_pages" in globals(), "Run the OCR section first."
assert "documents_registry" in globals(), "Missing documents_registry."
assert "section" in df_pages.columns, "Run section segmentation first."
assert "structure_boundaries_final" in globals(), (
    "Run final section boundary validation first."
)

missing = set(YEARS) - set(df_pages["year"].astype(int).unique())
assert not missing, f"Missing reporting years: {sorted(missing)}"

pages = df_pages[df_pages["year"].isin(YEARS)].copy()
pages["text"] = pages["text"].fillna("").astype(str)
pages["n_chars"] = pages["text"].str.len()
pages["n_words"] = pages["text"].str.findall(r"\w+").str.len()
pages["section"] = pages["section"].fillna("Unknown")

# ------------------------------------------------------------
# 1. Native text accessibility in the original PDFs
# ------------------------------------------------------------

native_rows = []

for year in YEARS:
    pdf_path = documents_registry[year]["pdf_path"]

    print(f"Analyzing native text: {year}")

    with fitz.open(pdf_path) as doc:
        for i, page in enumerate(doc, start=1):
            native_text = page.get_text("text") or ""

            native_rows.append({
                "year": year,
                "page": i,
                "native_chars": len(native_text.strip()),
                "native_words": len(re.findall(r"\w+", native_text))
            })

native = pd.DataFrame(native_rows)

pages = pages.merge(
    native,
    on=["year", "page"],
    how="left",
    validate="one_to_one"
)

pages["needs_ocr"] = pages["native_chars"] < NATIVE_THRESHOLD
pages["is_short_after"] = pages["n_chars"] < 50

print("\n1. DOCUMENT ACCESSIBILITY AND TEXT EXTRACTION")

report = (
    pages.groupby("year")
    .agg(
        pages=("page", "count"),
        native_mean_chars=("native_chars", "mean"),
        native_median_chars=("native_chars", "median"),
        pages_below_60_native=("needs_ocr", "sum"),
        extracted_mean_chars=("n_chars", "mean"),
        extracted_median_chars=("n_chars", "median"),
        extracted_mean_words=("n_words", "mean"),
        pages_below_50_after=("is_short_after", "sum")
    )
    .round(1)
)

report["native_below_60_pct"] = (
    100 * report["pages_below_60_native"] / report["pages"]
).round(1)

report["short_after_pct"] = (
    100 * report["pages_below_50_after"] / report["pages"]
).round(1)

display(report)

# ------------------------------------------------------------
# 2. Figure: pages with insufficient native text
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 4.5))

values = report["native_below_60_pct"]
bars = ax.bar(values.index.astype(str), values)

# Display percentages above the bars
for bar, value in zip(bars, values):
    ax.annotate(
        f"{value:.1f}%",
        xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
        xytext=(0, 4),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=10
    )

ax.set_ylim(0, 110)
ax.set_xlabel("Reporting year")
ax.set_ylabel("Pages with fewer than 60 native characters (%)")
ax.set_title("Native Text Accessibility by Reporting Year")

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 3. Figure: text availability before and after extraction
# Percentage distribution of pages
# ------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

native_bins = [0, 1, 50, 500, 2000, 5000, np.inf]

range_labels = [
    "0", "1-49", "50-499",
    "500-1999", "2000-4999", "5000+"
]

for ax, col, title in [
    (axes[0], "native_chars", "Before OCR"),
    (axes[1], "n_chars", "After Document Extraction")
]:
    tmp = pages.copy()

    tmp["range"] = pd.cut(
        tmp[col],
        bins=native_bins,
        labels=range_labels,
        right=False
    )

    counts = pd.crosstab(tmp["year"], tmp["range"])

    counts = counts.reindex(
        index=YEARS,
        columns=range_labels,
        fill_value=0
    )

    # Normalise each reporting year to 100%
    percentages = counts.div(
        counts.sum(axis=1), axis=0
    ) * 100

    percentages.plot(
        kind="bar",
        stacked=True,
        ax=ax,
        width=0.65,
        legend=False
    )

    # Display percentage labels within sufficiently large segments
    for container in ax.containers:

        segment_labels = [
            f"{v:.1f}%" if v >= 5 else ""
            for v in container.datavalues
        ]

        ax.bar_label(
            container,
            labels=segment_labels,
            label_type="center",
            fontsize=8,
            color="black"
        )

    ax.set_title(title)
    ax.set_xlabel("Reporting year")
    ax.set_ylabel("Share of pages (%)")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=0)

# Shared legend placed below both charts
handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    title="Characters per page",
    loc="lower center",
    bbox_to_anchor=(0.5, -0.06),
    ncol=6,
    fontsize=8
)

fig.suptitle(
    "Text Availability Across the Three Reports",
    fontsize=13
)

fig.tight_layout(rect=[0, 0.10, 1, 0.94])

plt.show()

# ------------------------------------------------------------
# 4. Extraction methods recorded in the notebook
# ------------------------------------------------------------

print("\n2. EXTRACTION METHODS RECORDED IN THE NOTEBOOK")

if "page_extraction_method" in pages.columns:
    extraction_summary = pd.crosstab(
        pages["year"],
        pages["page_extraction_method"]
    )
    display(extraction_summary)
else:
    print("Extraction method information is not available.")

print(
    "\nNote: 'ocr_cached' indicates the use of previously "
    "stored OCR output, not necessarily the original "
    "extraction method for each page."
)

# ------------------------------------------------------------
# 5. Document section distribution
# ------------------------------------------------------------

print("\n3. DOCUMENT SECTION DISTRIBUTION")

section_counts = (
    pages.groupby(["year", "section"])
    .size()
    .rename("n_pages")
    .reset_index()
)

display(
    section_counts.sort_values(
        ["year", "n_pages"],
        ascending=[True, False]
    )
)

section_matrix = pd.crosstab(
    pages["year"],
    pages["section"]
)

# Figure: absolute number of pages per section

ax = section_matrix.T.plot(
    kind="barh",
    figsize=(11, max(6, 0.48 * len(section_matrix.columns))),
    width=0.8
)

# Display page counts at the end of each bar
for container in ax.containers:
    segment_labels = [
        str(int(v)) if v > 0 else ""
        for v in container.datavalues
    ]

    ax.bar_label(
        container,
        labels=segment_labels,
        label_type="edge",
        padding=3,
        fontsize=8
    )

ax.set_xlim(
    0,
    max(1, section_matrix.to_numpy().max()) * 1.15
)

ax.set_xlabel("Number of PDF pages")
ax.set_ylabel("Document section")
ax.set_title("Section Length by Reporting Year")
ax.legend(title="Year")

plt.tight_layout()
plt.show()

# Figure: percentage composition of each document

section_pct = section_matrix.div(
    section_matrix.sum(axis=1), axis=0
) * 100

ax = section_pct.plot(
    kind="barh",
    stacked=True,
    figsize=(11, 4.5),
    width=0.65
)

# Show percentages for segments representing at least 5%
for container in ax.containers:
    segment_labels = [
        f"{v:.1f}%" if v >= 5 else ""
        for v in container.datavalues
    ]

    ax.bar_label(
        container,
        labels=segment_labels,
        label_type="center",
        fontsize=8,
        color="black"
    )

ax.set_xlim(0, 100)
ax.set_xlabel("Share of document pages (%)")
ax.set_ylabel("Reporting year")
ax.set_title("Document Composition by Accounting Section")

ax.legend(
    title="Section",
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
    fontsize=8
)

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 6. Final section boundaries after Qwen validation
# ------------------------------------------------------------

print("\n4. FINAL SECTION BOUNDARIES")

final_boundaries = structure_boundaries_final[
    structure_boundaries_final["year"].isin(YEARS)
].copy()

display(
    final_boundaries[
        ["year", "page", "section"]
    ].sort_values(["year", "page"])
)

# ------------------------------------------------------------
# 7. Text volume by document section
# ------------------------------------------------------------

print("\n5. TEXT VOLUME BY SECTION")

section_text = (
    pages.groupby(["year", "section"])
    .agg(
        n_pages=("page", "count"),
        total_chars=("n_chars", "sum"),
        total_words=("n_words", "sum"),
        median_chars_per_page=("n_chars", "median")
    )
    .reset_index()
)

display(
    section_text.sort_values(
        ["year", "total_words"],
        ascending=[True, False]
    )
)

# ------------------------------------------------------------
# 8. Pages with limited extracted text
# ------------------------------------------------------------

print("\n6. PAGES WITH LITTLE EXTRACTED TEXT")

for year in YEARS:
    print(f"\nYEAR {year}")

    subset = pages[pages["year"] == year]

    display(
        subset.sort_values("n_chars")[
            ["page", "section", "native_chars", "n_chars", "n_words"]
        ].head(10)
    )

# ------------------------------------------------------------
# 9. Overall corpus summary
# ------------------------------------------------------------

print("\n7. CORPUS SUMMARY")

print(f"Reports: {len(YEARS)}")
print(f"Pages: {len(pages)}")
print(f"Total extracted characters: {pages['n_chars'].sum():,}")
print(f"Total extracted words: {pages['n_words'].sum():,}")
print(f"Pages below 60 native characters: {pages['needs_ocr'].sum():,}")
print(f"Sections represented: {pages['section'].nunique()}")

print("\nEXPLORATORY ANALYSIS COMPLETED")
