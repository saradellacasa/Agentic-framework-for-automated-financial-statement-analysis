"""Where every number comes from, and what an agreement with the thesis proves.

Every comparison and every output declares one origin. A value that matches the
thesis proves reproducibility only when it was computed again in this run from
the primary inputs; a copied value that matches proves nothing.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

# --------------------------------------------------------------------- origins
RICALCOLATO = "RICALCOLATO"                  # computed now from primary inputs, running pipeline/thesis code
SU_SALVATI = "RICALCOLATO_SU_SALVATI"        # metric computed now over saved results of a past experiment
DRIVE = "DRIVE"                              # value or file taken as it is from Google Drive
NOTEBOOK = "NOTEBOOK_ORIGINALE"              # imported from the saved outputs of the original notebook
TESI = "TESTO_TESI"                          # typed in from the thesis text: no data file behind it
CODICE = "CODICE"                            # configuration read from the source code
RICOSTRUITO = "RICOSTRUITO_NON_CONFERMATO"   # computed now with a reconstructed procedure that did NOT return
                                             # the saved results: it is another experiment
NESSUNA = "NON_DISPONIBILE"

ORIGINS = {
    RICALCOLATO: "ricalcolato in questa esecuzione, eseguendo di nuovo il codice della pipeline o della tesi",
    SU_SALVATI: "metrica ricalcolata ora su risultati salvati di un esperimento passato (esperimento non rieseguito)",
    DRIVE: "recuperato da Drive così com'è",
    NOTEBOOK: "importato dagli output salvati del notebook originale",
    TESI: "trascritto dal testo della tesi: nessun file di dati",
    CODICE: "configurazione letta dal codice sorgente",
    RICOSTRUITO: "calcolato ora con una procedura ricostruita che NON ha restituito i risultati salvati",
    NESSUNA: "non disponibile",
}
# Reports written by an earlier version of this code have no origin column: their
# origin is not declared, and is never inferred. Not in ORIGINS, so that no new
# output can declare it.
NON_DICHIARATA = "NON_DICHIARATA"
# the three families asked for in the report: recalculated, from Drive, from the original notebook
FAMILY = {RICALCOLATO: "ricalcolata", SU_SALVATI: "ricalcolata", DRIVE: "recuperata da Drive",
          NOTEBOOK: "importata dal notebook originale", TESI: "dal testo della tesi", CODICE: "dal codice",
          NESSUNA: "non disponibile", RICOSTRUITO: "ricalcolata con procedura non confermata",
          NON_DICHIARATA: "non dichiarata (report di una versione precedente)"}

# --------------------------------------------------------------------- verdicts
UGUALE_RIPRODOTTO = "uguale: riprodotto"
UGUALE_SU_SALVATI = "uguale: ricalcolata su dati salvati"
UGUALE_CODICE = "uguale: configurazione nel codice"
SOLO_COINCIDE = "coincide: NON prova la riproducibilità"
DIVERSO = "DIVERSO"
NON_DISPONIBILE = "non disponibile"
SOLO_ESECUZIONE = "solo esecuzione (la tesi non riporta il valore)"
# consistency checks: the expected value is not a number of the thesis, so they are never counted as reproduced
CONTROLLO_OK = "controllo di coerenza: superato"
CONTROLLO_KO = "controllo di coerenza: NON superato"
# a row of an old report without origin: whatever it said, it proves nothing (its verdict is kept apart)
STORICO_SENZA_ORIGINE = "report storico senza origine: non verificabile"

EQUAL_BY_ORIGIN = {RICALCOLATO: UGUALE_RIPRODOTTO, SU_SALVATI: UGUALE_SU_SALVATI, CODICE: UGUALE_CODICE,
                   DRIVE: SOLO_COINCIDE, NOTEBOOK: SOLO_COINCIDE, TESI: SOLO_COINCIDE, RICOSTRUITO: SOLO_COINCIDE}


def check_origin(origin: str) -> str:
    if origin not in ORIGINS:
        raise ValueError(f"Origine non valida: {origin!r}. Valide: {list(ORIGINS)}")
    return origin


def _is_number(v):
    import numbers
    return isinstance(v, numbers.Number)


def values_match(thesis_value, observed, tol=1e-6, decimals=None) -> bool:
    """`decimals`: precision printed in the thesis; the observed value is rounded to it."""
    if _is_number(thesis_value) and _is_number(observed):
        if decimals is not None:
            # half-unit of the last printed digit, so that 0.61405 matches 0.614 but 0.6146 does not
            return abs(float(thesis_value) - float(observed)) <= 0.5 * 10 ** (-decimals) + 1e-9
        return abs(float(thesis_value) - float(observed)) <= tol
    return str(thesis_value).strip() == str(observed).strip()


def verdict(thesis_value, observed, origin, tol=1e-6, decimals=None) -> str:
    check_origin(origin)
    if observed is None:
        return NON_DISPONIBILE
    if thesis_value is None:
        return SOLO_ESECUZIONE
    if not values_match(thesis_value, observed, tol, decimals):
        return DIVERSO
    if origin == NESSUNA:
        return NON_DISPONIBILE
    return EQUAL_BY_ORIGIN[origin]


# --------------------------------------------------------------------- fingerprints
_SHA_CACHE: dict = {}

# SHA256 of the input files as they were kept next to the thesis (dati_drive, same
# file names as those uploaded in cell 5 of the original notebook). A different
# value does not stop the run: it is reported, because it means another version.
KNOWN_INPUTS = {
    "topic_dataset": "67965f8af7445cc06cb51a507007906c72649e1dc3c548400d9b51e8f04636ad",
    "intent_dataset": "1c5e6b1a92873e4a11cabfdf9699ce4e2984eb1e9069039bae6392c872844c1c",
    "visual_kb": "995d78d128386b731f046cd648c89fbb2799812f1ba76205aaa08b5b3f886a95",
}


def sha256_file(path) -> str:
    path = Path(path)
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in _SHA_CACHE:
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
        _SHA_CACHE[key] = digest.hexdigest()
    return _SHA_CACHE[key]


def fingerprint(path, role: str, known: str | None = None) -> dict:
    path = Path(path)
    if not path.is_file():
        return {"ruolo": role, "file": str(path), "presente": False, "sha256": None, "byte": None,
                "modificato": None, "versione_nota": None}
    stat = path.stat()
    digest = sha256_file(path)
    expected = KNOWN_INPUTS.get(known) if known else None
    return {"ruolo": role, "file": str(path), "presente": True, "sha256": digest, "byte": stat.st_size,
            "modificato": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M"),
            "versione_nota": None if expected is None else ("uguale" if digest == expected else "DIVERSA")}


# --------------------------------------------------------------------- environment
PACKAGES = ("torch", "transformers", "tokenizers", "sentence-transformers", "faiss-cpu", "rank-bm25",
            "scikit-learn", "numpy", "pandas", "matplotlib", "pymupdf", "datasets", "accelerate",
            "bitsandbytes", "pytesseract", "pillow", "langchain-core", "safetensors", "sentencepiece",
            "opencv-python", "opencv-python-headless", "scipy")
HF_MODELS = ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "osiria/deberta-base-italian",
             "Qwen/Qwen3.5-9B")


def code_fingerprint(project) -> str:
    """One hash over every Python file of src/: which code produced the results."""
    digest = hashlib.sha256()
    root = Path(project) / "src"
    for p in sorted(root.rglob("*.py")):
        digest.update(str(p.relative_to(root)).encode())
        digest.update(p.read_bytes())
    return digest.hexdigest()


def git_commit(project):
    try:
        out = subprocess.run(["git", "-C", str(project), "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=20)
        if out.returncode != 0:
            return None
        dirty = subprocess.run(["git", "-C", str(project), "status", "--porcelain", "--", "src"],
                               capture_output=True, text=True, timeout=20).stdout.strip()
        return out.stdout.strip() + (" (src modificato rispetto al commit)" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return None


def hf_revisions() -> dict:
    """Revision of each Hugging Face model found in the local cache (none of them is pinned in the code)."""
    import os
    cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    out = {}
    for model in HF_MODELS:
        ref = cache / ("models--" + model.replace("/", "--")) / "refs" / "main"
        out[model] = ref.read_text().strip() if ref.is_file() else None
    return out


def environment(project) -> dict:
    from importlib import metadata
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    gpu = None
    if "torch" in sys.modules:
        torch = sys.modules["torch"]
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
    return {"data_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "python": platform.python_version(), "piattaforma": platform.platform(), "gpu": gpu,
            "commit_git": git_commit(project), "sha256_codice_src": code_fingerprint(project),
            "pacchetti": versions, "revisioni_modelli_huggingface": hf_revisions()}


def write_environment(root, project) -> Path:
    p = Path(root) / "ambiente_esecuzione.json"
    p.write_text(json.dumps(environment(project), indent=2, ensure_ascii=False), encoding="utf-8")
    return p
