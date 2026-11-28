"""Shared helpers of the verification re-runs.

Rules respected by every re-run:
- it uses the pipeline's own functions or the original notebook cells, copied
  byte for byte (their SHA256 is checked); nothing is reimplemented when the
  original code can be executed;
- it runs in a COPY of the pipeline namespace, so the session used afterwards
  (end-to-end) is not modified;
- Qwen is blocked while it runs: no verification calls the generator;
- cells that write on Drive are never executed as a whole: only their functions
  are reused.
"""
from __future__ import annotations

import ast
import contextlib
import hashlib
import io
import json
import os
import re
from pathlib import Path

CELLS_DIR = Path(__file__).resolve().parent.parent / "thesis_cells" / "originale"
OPERATIONAL = Path(__file__).resolve().parent.parent.parent / "operational"


def cell_source(number: int) -> str:
    """Source of an original notebook cell, refused if the copy has been edited."""
    manifest = json.loads((CELLS_DIR / "manifest.json").read_text(encoding="utf-8"))
    entry = manifest["cells"][str(number)]
    source = (CELLS_DIR / entry["file"]).read_text(encoding="utf-8")
    if hashlib.sha256(source.encode("utf-8")).hexdigest() != entry["sha256"]:
        raise RuntimeError(f"La copia della cella originale {number} è stata modificata: rigenerala con "
                           "tools/estrai_celle_originali.py")
    return source


def definitions_from(source: str, names, namespace: dict, filename="<cella>") -> dict:
    """Execute only the named top-level functions and constants of `source` in `namespace`."""
    wanted, found, body = set(names), set(), []
    for node in ast.parse(source).body:
        name = None
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            name = node.name
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        if name in wanted:
            body.append(node)
            found.add(name)
    if wanted - found:
        raise RuntimeError(f"Definizioni non trovate in {filename}: {sorted(wanted - found)}")
    exec(compile(ast.Module(body=body, type_ignores=[]), filename, "exec"), namespace)
    return namespace


def cell_definitions(number: int, names, namespace: dict) -> dict:
    return definitions_from(cell_source(number), names, namespace, f"cella originale {number}")


def module_segments(module: str) -> dict:
    """{original cell number: code} of an operational module, split on its cell headers."""
    text = (OPERATIONAL / f"{module}.py").read_text(encoding="utf-8")
    parts = re.split(r"(?m)^# ={20,}\n# Original notebook cell (\d+) \|[^\n]*\n(?:#[^\n]*\n)*?# ={20,}\n", text)
    return {int(parts[i]): parts[i + 1] for i in range(1, len(parts), 2)}


def run_module_cells(module: str, numbers, namespace: dict) -> dict:
    """Execute the pipeline's own code for some cells of a module (same text, same order)."""
    segments = module_segments(module)
    for n in numbers:
        exec(compile(segments[n], f"{module}.py (cella {n})", "exec"), namespace)
    return namespace


def run_cell(number: int, namespace: dict, replacements: dict | None = None) -> str:
    """Execute a whole original cell and return what it printed.

    `replacements` only relocates folder prefixes inside path strings.
    """
    source = cell_source(number)
    for old, new in (replacements or {}).items():
        source = source.replace(old, new)
    buffer = io.StringIO()
    previous = namespace.get("display")

    def text_display(*objs, **kwargs):
        for obj in objs:
            print(obj.to_string() if hasattr(obj, "to_string") else obj)

    namespace["display"] = text_display
    try:
        with contextlib.redirect_stdout(buffer):
            exec(compile(source, f"cella originale {number}", "exec"), namespace)
    finally:
        namespace["display"] = previous
    return buffer.getvalue()


@contextlib.contextmanager
def working_directory(path):
    """Cells that save with relative names write inside the results folder."""
    previous = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


class QwenBlocked(RuntimeError):
    pass


@contextlib.contextmanager
def qwen_blocked(session):
    """While a verification runs, any call to the generator raises instead of running."""
    model = session.get("qwen_model") if session is not None else None
    if model is None:
        yield
        return
    had_own = "generate" in getattr(model, "__dict__", {})
    original = getattr(model, "__dict__", {}).get("generate")

    def refuse(*args, **kwargs):
        raise QwenBlocked("Le verifiche non possono chiamare Qwen: operazione interrotta.")

    model.generate = refuse
    try:
        yield
    finally:
        if had_own:
            model.generate = original
        else:
            del model.generate


def missing_stage(session, stage: str):
    """None if the stage has run in this session, otherwise the reason."""
    if session is None:
        return ("nessuna sessione della pipeline: esegui la parte B nello stesso runtime e passa session a "
                "esporta()")
    if stage not in getattr(session, "completed", []):
        return f"la fase {stage} non è stata eseguita in questa sessione"
    return None


def isolated_namespace(session) -> dict:
    """Shallow copy of the shared namespace: new names stay here, pipeline functions are unchanged."""
    namespace = dict(session.ctx)
    namespace["display"] = lambda *a, **k: None
    return namespace


def page_list(items):
    """Unique (year, page) pairs of a ranked list of documents, in rank order."""
    out = []
    for d in items:
        key = (int(d["year"]), int(d["page"]))
        if key not in out:
            out.append(key)
    return out


def to_float(text):
    try:
        return float(str(text).strip())
    except ValueError:
        return None


def compare_tables(historical_csv, rerun, key_columns, value_columns, tolerance=5e-5):
    """Cell-by-cell comparison of a saved table with the rerun one, at the printed precision.

    Returns one row per (historical row, column) with both values and whether they agree.
    """
    import csv
    import pandas as pd
    with open(historical_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header = rows[0]
    out = []
    for raw in rows[1:]:
        record = dict(zip(header, raw))
        if all(not record.get(k, "") for k in key_columns):
            continue
        mask = pd.Series(True, index=rerun.index)
        for k in key_columns:
            number = to_float(record[k])
            if number is not None and rerun[k].dtype.kind in "fi":
                mask &= (rerun[k].astype(float) - number).abs() < 1e-9
            else:
                mask &= rerun[k].astype(str) == record[k]
        match = rerun[mask]
        if all(not record.get(c, "") for c in value_columns if c in record and c not in key_columns):
            continue                                     # header row repeated by pandas for a named index
        label = ", ".join(f"{k}={record[k]}" for k in key_columns)
        for column in value_columns:
            if column not in record or column in key_columns:
                continue
            old = to_float(record[column])
            new = None if match.empty or column not in match else float(match.iloc[0][column])
            # the saved tables were displayed with round(4): pandas only drops trailing zeros, so a saved
            # "0.5" means 0.5000. The tolerance does not depend on how many digits are printed.
            equal = old is not None and new is not None and abs(old - new) <= tolerance + 1e-9
            out.append({"riga": label, "colonna": column, "storico": old,
                        "rieseguito": None if new is None else round(new, 4), "uguale": bool(equal)})
    return pd.DataFrame(out)
