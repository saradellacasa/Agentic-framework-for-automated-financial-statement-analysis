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
DIFFERENT = "diverso dalla tesi"     # not blocking: the run is possible, but not in the environment of the thesis
INFO = "informazione"
THESIS_GPU = "NVIDIA L4"             # thesis 4.5 and 5.3: experimental evaluation and latency on L4 (24 GB, bfloat16)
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


GLOBALS_FROM_EARLIER_CELLS = ("available_years", "pytesseract")


def tesseract_italian():
    """(ok, detail): the Tesseract program answers and has the 'ita' language (no OCR is run)."""
    try:
        import pytesseract
        languages = pytesseract.get_languages(config="")
    except Exception as exc:   # package or program missing
        return False, f"{type(exc).__name__}: {exc}"
    return "ita" in languages, f"lingue: {', '.join(sorted(languages))}"


def gpu_inventory(namespace) -> list:
    """Every torch model and loose CUDA tensor of the session namespace, with its device and size.

    Read only: nothing is moved, freed or called. Aliases of the same object are listed once.
    """
    try:
        import torch
    except ImportError:
        return []
    rows, seen = [], {}
    for name, obj in (namespace or {}).items():
        if isinstance(obj, torch.nn.Module):
            if id(obj) in seen:
                seen[id(obj)]["nomi"] += f", {name}"
                continue
            sizes = {}
            for t in list(obj.parameters()) + list(obj.buffers()):
                key = str(t.device)
                sizes[key] = sizes.get(key, 0) + t.element_size() * t.nelement()
            row = {"nomi": name, "tipo": type(obj).__name__,
                   "device": ", ".join(sorted(sizes)) or "nessun parametro",
                   "MB": round(sum(sizes.values()) / 1024 ** 2, 1),
                   "MB_su_gpu": round(sum(v for k, v in sizes.items() if k.startswith("cuda")) / 1024 ** 2, 1)}
        elif isinstance(obj, torch.Tensor) and obj.is_cuda:
            if id(obj) in seen:
                seen[id(obj)]["nomi"] += f", {name}"
                continue
            mb = round(obj.element_size() * obj.nelement() / 1024 ** 2, 1)
            row = {"nomi": name, "tipo": "Tensor", "device": str(obj.device), "MB": mb, "MB_su_gpu": mb}
        else:
            continue
        seen[id(obj)] = row
        rows.append(row)
    return rows


def gpu_rows(session):
    """(name, ok, detail, label when not ok) about the GPU of this runtime. Nothing runs on it."""
    try:
        import torch
        cuda = torch.cuda.is_available()
    except ImportError:
        cuda = False
    if not cuda:
        return [("GPU del runtime", False, "nessuna GPU CUDA: la parte C non può girare", MISSING)]
    free, total = torch.cuda.mem_get_info()
    name = torch.cuda.get_device_name(0)
    rows = [("GPU del runtime", True, f"{name}, {total / 1024 ** 3:.1f} GB, liberi {free / 1024 ** 3:.1f} GB", MISSING)]
    dtype = session.get("compute_dtype") if session is not None else None
    bf16 = torch.cuda.is_bf16_supported()
    rows.append((f"GPU con bfloat16, come nella tesi ({THESIS_GPU})", bf16,
                 f"Qwen calcola in {dtype or ('bfloat16' if bf16 else 'float16')} su questa GPU"
                 + ("" if bf16 else ": aritmetica diversa da quella del run della tesi"), DIFFERENT))
    namespace = getattr(session, "ctx", None) if session is not None else None
    models = [r for r in gpu_inventory(namespace) if r["MB_su_gpu"]]
    detail = "; ".join(f"{r['nomi']} ({r['tipo']}) {r['MB_su_gpu']:.0f} MB" for r in models)
    rows.append(("oggetti della sessione in VRAM (solo elenco)", True,
                 f"{detail or 'nessuno'} | allocati {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GB, "
                 f"riservati {torch.cuda.memory_reserved() / 1024 ** 3:.2f} GB", INFO))
    return rows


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
    # globals that modules 09 and 10 read from the namespace (notebook cells 5 and 11, provided by _bootstrap)
    absent = [n for n in GLOBALS_FROM_EARLIER_CELLS if session is None or session.get(n) is None]
    add("nomi globali delle celle 5 e 11 nella sessione (available_years, pytesseract)", not absent,
        f"mancano: {', '.join(absent)}" if absent else f"available_years = {session.get('available_years')}")
    ok, detail = tesseract_italian()
    add("Tesseract con la lingua italiana (localize_tables_on_page, fase 09)", ok, detail)
    model = session.get("qwen_model") if session is not None else None
    add("generatore Qwen caricato (non viene chiamato)", model is not None)
    for name, ok, detail, label in gpu_rows(session):
        add(name, ok, detail, label)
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
    different = table[table["esito"] == DIFFERENT]["controllo"].tolist()
    if different:
        return ("Eseguibile, ma NON nell'ambiente della tesi: " + "; ".join(different)
                + f". Per riprodurre la tesi usa un runtime {THESIS_GPU}.")
    return ("Prerequisiti presenti. Restano non verificabili senza avviare i test: la risposta dell'agente, "
            f"la disponibilità del modello {T.JUDGE_MODEL} nell'API e la quota.")
