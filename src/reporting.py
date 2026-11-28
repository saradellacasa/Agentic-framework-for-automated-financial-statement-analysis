"""Display helpers for the phased Colab notebook.

These helpers only read files and show them. They never write into the
pipeline artifacts and never change what a stage computes.

Status labels used in the notebook:
- RIUSATO     the output already existed (Drive file or original notebook) and is shown as is
- AGGIUNTO    a display or a cheap deterministic summary added now (no model calls)
- PREDISPOSTO code is ready but not executed (costly or manual)
- MANCANTE    the expected file is not available
- ATTENZIONE  the output exists but is not consistent with the thesis
"""
from __future__ import annotations

import html
import json
from pathlib import Path

REFERENCE_DIR = Path(__file__).resolve().parent.parent / "results" / "notebook_originale"

_COLORS = {
    "RIUSATO": "#1b7f3b",
    "AGGIUNTO": "#1f5fa8",
    "PREDISPOSTO": "#8a6d00",
    "MANCANTE": "#9b1c1c",
    "ATTENZIONE": "#b45309",
}


def _display(obj):
    try:
        from IPython.display import display
        display(obj)
    except ImportError:  # plain python (local tests)
        print(obj)


def _html(text):
    try:
        from IPython.display import HTML
        return HTML(text)
    except ImportError:
        return text


def status(label: str, message: str) -> None:
    """Show a coloured status line, e.g. status("RIUSATO", "Tabella 4.3 dal file ...")."""
    label = label.upper()
    color = _COLORS.get(label, "#444")
    _display(_html(
        f'<div style="margin:6px 0;padding:6px 10px;border-left:4px solid {color};'
        f'background:rgba(0,0,0,0.03)"><b style="color:{color}">{label}</b> &nbsp;'
        f'{html.escape(message)}</div>'))
    print(f"[{label}] {message}")


def heading(text: str, level: int = 3) -> None:
    _display(_html(f"<h{level} style='margin-top:14px'>{html.escape(text)}</h{level}>"))


def show_table(df, caption: str | None = None, max_rows: int = 60, index: bool = False) -> None:
    """Show a DataFrame with an optional caption, without truncating short tables."""
    import pandas as pd
    if caption:
        heading(caption, 4)
    with pd.option_context("display.max_rows", max_rows, "display.max_columns", 50,
                           "display.width", 200, "display.max_colwidth", 120):
        _display(df if index else df.reset_index(drop=True) if isinstance(df, pd.DataFrame) else df)


def show_image(path, width: int = 900, caption: str | None = None) -> bool:
    path = Path(path)
    if not path.exists():
        status("MANCANTE", f"Immagine non trovata: {path}")
        return False
    if caption:
        heading(caption, 4)
    try:
        from IPython.display import Image
        _display(Image(filename=str(path), width=width))
    except ImportError:
        print(f"<image {path}>")
    return True


def first_existing(*paths):
    """Return the first existing path among the candidates, or None."""
    for p in paths:
        if p and Path(p).exists():
            return Path(p)
    return None


def read_jsonl(path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def compare_with_thesis(rows, title: str = "Confronto con la tesi", tol: float = 1e-9):
    """rows: iterable of (quantity, thesis_value, observed_value). Returns the DataFrame shown.

    Numbers are compared with tolerance `tol`; strings must be equal. The
    observed values come from the files or objects of the current run.
    """
    import pandas as pd
    out = []
    for name, expected, observed in rows:
        if observed is None:
            verdict = "non disponibile"
        elif isinstance(expected, (int, float)) and isinstance(observed, (int, float)):
            verdict = "uguale" if abs(float(expected) - float(observed)) <= tol else "DIVERSO"
        else:
            verdict = "uguale" if str(expected) == str(observed) else "DIVERSO"
        out.append({"grandezza": name, "tesi": expected, "esecuzione attuale": observed, "esito": verdict})
    df = pd.DataFrame(out)
    show_table(df, title)
    n_diff = int((df["esito"] == "DIVERSO").sum())
    if n_diff:
        status("ATTENZIONE", f"{n_diff} valori diversi dalla tesi: vedi tabella sopra.")
    elif (df["esito"] == "uguale").all():
        status("RIUSATO", "Tutti i valori coincidono con la tesi.")
    return df


# ----------------------------------------------------------------------
# Outputs archived from the original thesis notebook (results/notebook_originale)
# ----------------------------------------------------------------------
def reference_index() -> dict:
    index_file = REFERENCE_DIR / "index.json"
    if not index_file.exists():
        return {}
    return json.loads(index_file.read_text(encoding="utf-8"))


def show_reference(key: str, max_chars: int = 6000, images: bool = True, width: int = 900) -> bool:
    """Show the saved output of an original-notebook cell (text, tables, images).

    These outputs were produced when the thesis experiments were run; they are
    shown as historical evidence and are not recomputed.
    """
    entry = reference_index().get(key)
    if not entry:
        status("MANCANTE", f"Output storico '{key}' non presente in {REFERENCE_DIR}")
        return False
    status("RIUSATO", f"{entry['title']} — output salvato del notebook originale, cella {entry['cell']} "
                      f"(non ricalcolato).")
    folder = REFERENCE_DIR / entry["folder"]
    for item in entry["items"]:
        p = folder / item
        if p.suffix == ".txt":
            text = p.read_text(encoding="utf-8")
            if len(text) > max_chars:
                text = text[:max_chars] + f"\n... [{len(text) - max_chars} caratteri omessi, file completo: {p.name}]"
            print(text)
        elif p.suffix == ".html":
            _display(_html(p.read_text(encoding="utf-8")))
        elif p.suffix == ".png" and images:
            show_image(p, width=width)
    return True


# ----------------------------------------------------------------------
# Classification metrics from saved predictions (used only when the saved
# summary is missing; the inputs are the saved predictions, never a new run)
# ----------------------------------------------------------------------
def classification_summary(y_true, y_pred, labels=None, title: str = "", normalize=None, figsize=(8, 6)):
    """Accuracy, macro precision/recall/F1, per-class report and confusion matrix."""
    import matplotlib.pyplot as plt
    import pandas as pd
    from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                                 precision_recall_fscore_support, ConfusionMatrixDisplay)
    labels = list(labels) if labels is not None else sorted(set(y_true) | set(y_pred))
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    summary = pd.DataFrame([{
        "n": len(y_true), "correct": int(sum(a == b for a, b in zip(y_true, y_pred))),
        "accuracy": accuracy_score(y_true, y_pred), "macro_precision": p, "macro_recall": r, "macro_f1": f}])
    show_table(summary.round(4), f"{title} — sintesi")
    report = pd.DataFrame(classification_report(y_true, y_pred, labels=labels, output_dict=True,
                                                zero_division=0)).T
    show_table(report.round(4), f"{title} — classification report", index=True)
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize=normalize)
    fig, ax = plt.subplots(figsize=figsize)
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, cmap="Blues", colorbar=False,
                                                           xticks_rotation=45)
    ax.set_title(f"{title} — confusion matrix")
    plt.tight_layout()
    plt.show()
    return summary, report, cm
