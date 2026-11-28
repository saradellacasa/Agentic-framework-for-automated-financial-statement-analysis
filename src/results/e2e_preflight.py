"""Can the end-to-end tests of part C run? Prerequisites only: NOTHING is executed.

The agent is never called, Qwen generates nothing, no Gemini client is created,
no request leaves the runtime and no file is written. The value of the Gemini
secret is never shown.
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import os
from pathlib import Path

from . import thesis_reference as T

OK, MISSING, LATER = "OK", "MANCA", "si installa da solo"
BENCHMARK_RELATIVE = Path("evaluation") / "e2e_thesis_corrected_v3" / "benchmark_30_v3.csv"
# the call made by CELLA 3 of the protocol
AGENT_CALL = {"query": "…", "max_new_tokens": 350, "show_plan": False, "show_visual": True}


def check_benchmark(path: Path):
    """(ok, detail) with the same conditions as CELLA 2, without running it."""
    import pandas as pd
    if not Path(path).is_file():
        return False, f"file non trovato: {path}"
    df = pd.read_csv(path, encoding="utf-8-sig").fillna("")
    needed = {"id", "question", "expected_route", "target_years"}
    if needed - set(df.columns):
        return False, f"colonne mancanti: {sorted(needed - set(df.columns))}"
    if len(df) != 30 or not df["id"].is_unique:
        return False, f"attese 30 domande con id unici, trovate {len(df)} righe"
    routes = df["expected_route"].value_counts().to_dict()
    if routes != T.E2E_COMPOSITION:
        return False, f"composizione {routes}, attesa {T.E2E_COMPOSITION}"
    for _, row in df.iterrows():
        try:
            years = json.loads(row["target_years"])
        except (TypeError, ValueError):
            return False, f"{row['id']}: target_years non è un elenco JSON"
        if not years or not set(years) <= {2023, 2024, 2025} or not str(row["question"]).strip():
            return False, f"{row['id']}: domanda vuota o anni non validi"
    return True, "30 domande, composizione 8 AT / 7 AV / 8 CT / 7 CV"


def has_secret(name: str) -> bool:
    if os.environ.get(name):
        return True
    try:
        from google.colab import userdata
        return bool(userdata.get(name))
    except Exception:       # not on Colab, secret absent or access not granted to the notebook
        return False


def _installed(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def preflight(session, tesi):
    """One row per prerequisite of part C."""
    import pandas as pd
    rows = []

    def add(name, ok, detail="", missing=MISSING):
        rows.append({"controllo": name, "esito": OK if ok else missing, "dettaglio": detail})

    done = session is not None and "10_agent_orchestration" in getattr(session, "completed", [])
    add("parte B eseguita fino alla fase 10 in questo runtime", done,
        "" if done else "esegui la parte B nella stessa sessione")
    agent = session.get("agentic_financial_assistant") if session is not None else None
    if callable(agent):
        try:
            inspect.signature(agent).bind(**AGENT_CALL)
            add("l'agente accetta la chiamata della CELLA 3", True, f"parametri: {', '.join(AGENT_CALL)}")
        except TypeError as exc:
            add("l'agente accetta la chiamata della CELLA 3", False, str(exc))
    else:
        add("l'agente accetta la chiamata della CELLA 3", False, "agentic_financial_assistant non definito")
    model = session.get("qwen_model") if session is not None else None
    add("generatore Qwen caricato (non viene chiamato)", model is not None)
    ok, detail = check_benchmark(Path(tesi) / BENCHMARK_RELATIVE)
    add("benchmark delle 30 domande (CELLA 2)", ok, detail)
    pdfs = (session.get("PDF_BY_YEAR") if session is not None else None) or {}
    present = sorted(int(y) for y, p in pdfs.items() if Path(str(p)).is_file())
    add("i tre PDF dei bilanci (CELLA 5)", present == [2023, 2024, 2025], f"trovati: {present}")
    for module, label in (("fitz", "PyMuPDF"), ("PIL", "Pillow")):
        add(f"libreria {label}", _installed(module))
    add("libreria google-genai (CELLA 7)", _installed("google.genai"),
        "se manca, la CELLA 7 la installa al primo avvio (versione non fissata: >=2.12.1,<4)", LATER)
    add("secret GEMINI_API_KEY (CELLA 7)", has_secret("GEMINI_API_KEY"),
        "viene controllata solo la presenza; il valore non è mostrato")
    return pd.DataFrame(rows)


def summary(table) -> str:
    missing = table[table["esito"] == MISSING]["controllo"].tolist()
    if missing:
        return "NON ancora eseguibile. Manca: " + "; ".join(missing)
    return ("Prerequisiti presenti. Restano non verificabili senza avviare i test: la risposta dell'agente, "
            f"la disponibilità del modello {T.JUDGE_MODEL} nell'API e la quota.")
