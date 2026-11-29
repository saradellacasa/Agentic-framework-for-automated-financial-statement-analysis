"""The inputs read directly from Google Drive, and the checks on them.

1. Corrected segmentation of the 939 pages (stage 02), rebuilt with the
   original thesis Colab.
2. Original Intent classifier checkpoint of the thesis (stage 06).
3. Original Topic classifier checkpoint of the thesis (stage 05). The Topic model
   saved by the migrated pipeline is used only if its weights are identical.

All are only read, never written. Any mismatch raises `InputError`: nothing is
retrained and stage 2 is never re-run as a fallback. Nothing here changes the
segmentation, chunking, retrieval or classification algorithms.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path

from .results import thesis_reference as T

DRIVE_FINAL = Path("/content/drive/MyDrive/TESI FINAL")
DRIVE_TESI = Path("/content/drive/MyDrive/TESI")

CORRECTED_PAGES_RELATIVE = Path("test_segmentazione_2025") / "df_pages_corretto_verifica_pdf.pkl"
INTENT_CHECKPOINT_RELATIVE = Path("final_artifacts") / "classifiers" / "intent"
TOPIC_CHECKPOINT_RELATIVE = Path("final_artifacts") / "classifiers" / "topic"

# Folders of the runs made with the corrected inputs (inside TESI FINAL). The folders
# "artifacts" and "logs" of the previous run stay as they are.
RUN_ARTIFACTS_NAME = "artifacts_segmentazione_corretta"
RUN_LOGS_NAME = "logs_segmentazione_corretta"
RUN_RESULTS_NAME = "risultati_tesi_segmentazione_corretta"
INPUTS_RECORD = "input_verificati.json"

PAGE_COLUMNS = ("year", "page", "source", "section", "text")
# Pages whose section changed with respect to the previous checkpoint (verified on Colab).
EXPECTED_CHANGED_SECTIONS = {2023: 0, 2024: 90, 2025: 196}

INTENT_LABEL_MAP = {"lookup": 0, "explanation": 1, "comparison": 2, "summary": 3, "list": 4, "location": 5}
# Same classes and order as label_map in stage 05 (and as the thesis confusion matrix).
TOPIC_LABEL_MAP = {
    "assemblea_destinazione_utile": 0, "indicatori_economici": 1, "investimenti": 2, "premi": 3,
    "relazione_collegio_sindacale": 4, "relazione_gestione": 5, "relazione_revisione": 6,
    "rendiconto_finanziario": 7, "riserve_tecniche": 8, "risultato_esercizio": 9,
    "sinistri_indicatori_danni": 10, "sintesi_generale": 11, "situazione_patrimoniale": 12,
}
TOKENIZER_FILES = ("tokenizer.json", "spm.model", "vocab.txt", "vocab.json", "sentencepiece.bpe.model")

# Files that a pipeline run writes into its artifacts folder.
RUN_OUTPUTS = ("df_kb.pkl", "text_index.faiss", "visual_index.faiss", "execution_status.json")


class InputError(RuntimeError):
    """A required input is missing or is not the verified one: the run must stop."""


def corrected_pages_path(final: str | Path = DRIVE_FINAL) -> Path:
    return Path(final) / CORRECTED_PAGES_RELATIVE


def intent_checkpoint_dir(tesi: str | Path = DRIVE_TESI) -> Path:
    return Path(tesi) / INTENT_CHECKPOINT_RELATIVE


def topic_checkpoint_dir(tesi: str | Path = DRIVE_TESI) -> Path:
    return Path(tesi) / TOPIC_CHECKPOINT_RELATIVE


def current_topic_dir(final: str | Path = DRIVE_FINAL) -> Path:
    """Topic model saved by the migrated pipeline, the one used until now."""
    return Path(final) / "artifacts" / "models" / "topic"


_HASHES: dict = {}


def sha256_file(path: str | Path) -> str:
    path = Path(path)
    stat = path.stat()
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    if key not in _HASHES:
        digest = hashlib.sha256()
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(8 * 1024 * 1024), b""):
                digest.update(block)
        _HASHES[key] = digest.hexdigest()
    return _HASHES[key]


# ---------------------------------------------------------------------- corrected pages
def _read_dataframe(path: Path, what: str):
    import pandas as pd
    try:
        df = pd.read_pickle(path)  # trusted file produced by this project: pickle can execute code
    except Exception as exc:
        raise InputError(f"{what}: il file {path} non è leggibile ({type(exc).__name__}: {exc}).") from exc
    if not isinstance(df, pd.DataFrame):
        raise InputError(f"{what}: {path} non contiene un DataFrame, ma {type(df).__name__}.")
    return df


def _by_page(df):
    out = df[["year", "page", "section", "text"]].reset_index(drop=True)
    out["year"], out["page"] = out["year"].astype(int), out["page"].astype(int)
    out["text"] = out["text"].fillna("").astype(str)
    return out.sort_values(["year", "page"]).reset_index(drop=True)


def _check_page_structure(df, path: Path) -> None:
    import pandas as pd
    what = "Segmentazione corretta"
    missing = [c for c in PAGE_COLUMNS if c not in df.columns]
    if missing:
        raise InputError(f"{what}: in {path} mancano le colonne {missing}.")
    if len(df) != T.TOTAL_PAGES:
        raise InputError(f"{what}: attese {T.TOTAL_PAGES} pagine, trovate {len(df)} in {path}.")
    years, pages = (pd.to_numeric(df[c], errors="coerce") for c in ("year", "page"))
    if years.isna().any() or pages.isna().any():
        raise InputError(f"{what}: 'year' o 'page' contengono valori non numerici.")
    found_years = sorted(int(y) for y in years.unique())
    if found_years != sorted(T.PAGES_PER_YEAR):
        raise InputError(f"{what}: anni trovati {found_years}, attesi {sorted(T.PAGES_PER_YEAR)}.")
    for year, expected in T.PAGES_PER_YEAR.items():
        found = sorted(int(p) for p in pages[years == year])
        if found != list(range(1, expected + 1)):
            raise InputError(f"{what}: le pagine {year} non sono esattamente 1-{expected} senza doppioni.")
    empty = df["section"].isna() | df["section"].astype(str).str.strip().eq("")
    if empty.any():
        raise InputError(f"{what}: {int(empty.sum())} pagine senza sezione.")


def _check_boundaries(df) -> None:
    """The 30 section boundaries must be exactly those of the thesis."""
    ordered = _by_page(df)
    problems = []
    for year, expected in T.SECTION_BOUNDARIES.items():
        grp = ordered[ordered["year"] == year]
        section = grp["section"].astype(str)
        starts = [(s, int(p)) for s, p in zip(section[section != section.shift()],
                                               grp["page"][section != section.shift()])]
        wanted = sorted(expected.items(), key=lambda kv: kv[1])
        if starts != wanted:
            wrong = [f"{s}: atteso inizio a pag. {p}" for s, p in wanted if (s, p) not in starts]
            extra = [f"{s} a pag. {p}" for s, p in starts if (s, p) not in wanted]
            problems.append(f"{year} -> " + "; ".join(wrong + ([f"non previsti: {', '.join(extra)}"] if extra else [])))
    if problems:
        raise InputError("Segmentazione corretta: i confini delle sezioni non coincidono con i 30 della tesi. "
                         + " | ".join(problems))


def _compare_with_previous(df, previous_path: Path) -> dict:
    """Same 939 texts as the previous checkpoint; only the expected sections changed."""
    old = _read_dataframe(previous_path, "Checkpoint precedente")
    # "method" is optional, but stage 03 copies it into every chunk: it must not get lost
    if "method" in old.columns and "method" not in df.columns:
        raise InputError("Segmentazione corretta: manca la colonna 'method', presente nel checkpoint precedente "
                         "e copiata dalla fase 03 in ogni chunk.")
    if not {"year", "page", "section", "text"}.issubset(old.columns) or len(old) != len(df):
        raise InputError(f"Checkpoint precedente {previous_path}: struttura non confrontabile "
                         f"({len(old)} righe contro {len(df)}).")
    a, b = _by_page(df), _by_page(old)
    if not (a[["year", "page"]] == b[["year", "page"]]).all().all():
        raise InputError("Segmentazione corretta: le pagine non corrispondono a quelle del checkpoint precedente.")
    different = a["text"] != b["text"]
    if different.any():
        first = a.loc[different, ["year", "page"]].head(5).values.tolist()
        raise InputError(f"Segmentazione corretta: il testo di {int(different.sum())} pagine è diverso dal "
                         f"checkpoint precedente (prime: {first}).")
    changed_mask = a["section"].astype(str) != b["section"].astype(str)
    changed = {y: int(changed_mask[a["year"] == y].sum()) for y in T.PAGES_PER_YEAR}
    total = sum(changed.values())
    # total == 0 means that the previous checkpoint already carries the corrected sections
    if total and changed != EXPECTED_CHANGED_SECTIONS:
        raise InputError(f"Segmentazione corretta: rispetto al checkpoint precedente cambiano {total} sezioni "
                         f"{changed}; attese {sum(EXPECTED_CHANGED_SECTIONS.values())} {EXPECTED_CHANGED_SECTIONS}.")
    return changed, sorted(str(c) for c in old.columns if c not in df.columns)


def load_corrected_pages(path: str | Path | None = None, previous_checkpoint: str | Path | None = None):
    """Return (df_pages, report). The DataFrame is returned exactly as saved (NaN texts included)."""
    path = Path(path) if path else corrected_pages_path()
    if not path.is_file():
        raise InputError(f"Segmentazione corretta: file non trovato: {path}. Controlla che Drive sia montato. "
                         "La fase 2 non viene rieseguita.")
    df = _read_dataframe(path, "Segmentazione corretta")
    _check_page_structure(df, path)
    _check_boundaries(df)
    report = {"path": str(path), "sha256": sha256_file(path), "pages": int(len(df)),
              "previous_checkpoint": None, "text_identical": None, "changed_sections": None,
              "columns_only_in_previous": None}
    previous = Path(previous_checkpoint) if previous_checkpoint else None
    if previous is not None and previous.is_file():
        report["changed_sections"], report["columns_only_in_previous"] = _compare_with_previous(df, previous)
        report["previous_checkpoint"] = str(previous)
        report["text_identical"] = True
    return df, report


def previous_checkpoint(final: str | Path = DRIVE_FINAL) -> Path:
    """Stage-2 checkpoint of the previous run: used only to compare texts, never by the pipeline."""
    return Path(final) / "processed" / "df_pages_final.pkl"


# ---------------------------------------------------------------------- intent checkpoint
def _read_json(path: Path, who: str = "Input"):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise InputError(f"{who}: {path.name} non è un JSON leggibile ({type(exc).__name__}).") from exc


def _safetensors_header(path: Path, who: str) -> tuple[dict, int]:
    """Tensor list of a complete .safetensors file, and the offset where the data start."""
    size = path.stat().st_size
    try:
        with open(path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            if n <= 0 or n > size - 8:
                raise ValueError("lunghezza dell'intestazione non valida")
            header = json.loads(fh.read(n))
        header.pop("__metadata__", None)
        end = max(t["data_offsets"][1] for t in header.values())
    except Exception as exc:
        raise InputError(f"{who}: model.safetensors non valido o incompleto ({exc}).") from exc
    if size != 8 + n + end:
        raise InputError(f"{who}: model.safetensors incompleto o alterato ({size} byte, attesi {8 + n + end}). "
                         "Controlla che Drive abbia sincronizzato il file.")
    return header, 8 + n


def weights_sha256(path: str | Path) -> str:
    """SHA256 of the weights only: name, type, shape and bytes of every tensor.

    Two files with the same weights give the same value even if their headers differ.
    """
    path = Path(path)
    header, start = _safetensors_header(path, "Confronto dei pesi")
    total = hashlib.sha256()
    with open(path, "rb") as fh:
        for name in sorted(header):
            first, last = header[name]["data_offsets"]
            digest = hashlib.sha256()
            fh.seek(start + first)
            left = last - first
            while left:
                block = fh.read(min(left, 8 * 1024 * 1024))
                digest.update(block)
                left -= len(block)
            total.update(json.dumps([name, header[name]["dtype"], header[name]["shape"],
                                     digest.hexdigest()]).encode("utf-8"))
    return total.hexdigest()


def _check_original_checkpoint(folder: Path, who: str, label_map: dict) -> int:
    """A checkpoint saved by cell 1.2 of the thesis notebook (read only). Returns the hidden size."""
    if not folder.is_dir():
        raise InputError(f"{who}: cartella non trovata: {folder}. Nessun addestramento viene avviato.")
    for name in ("config.json", "labels.json", "model.safetensors", "tokenizer_config.json"):
        if not (folder / name).is_file():
            raise InputError(f"{who}: manca {name} in {folder}.")
    if not any((folder / name).is_file() for name in TOKENIZER_FILES):
        raise InputError(f"{who}: manca il vocabolario del tokenizer in {folder} "
                         f"(uno tra {', '.join(TOKENIZER_FILES)}).")

    classes = len(label_map)
    labels = _read_json(folder / "labels.json", who)
    if not isinstance(labels, dict) or {str(k): v for k, v in labels.items()} != label_map:
        raise InputError(f"{who}: labels.json non contiene le {classes} classi attese {label_map}: trovato {labels}.")
    config = _read_json(folder / "config.json", who)
    id2label = {str(k): v for k, v in (config.get("id2label") or {}).items()}
    wanted = {str(v): k for k, v in label_map.items()}
    if id2label != wanted or (config.get("label2id") or {}) != label_map:
        raise InputError(f"{who}: le etichette in config.json non coincidono con labels.json "
                         f"(id2label trovato: {id2label}).")
    architectures = config.get("architectures") or []
    if architectures and not any("SequenceClassification" in a for a in architectures):
        raise InputError(f"{who}: config.json non descrive un classificatore ({architectures}).")

    header, _ = _safetensors_header(folder / "model.safetensors", who)
    head = header.get("classifier.weight")
    hidden = config.get("pooler_hidden_size") or config.get("hidden_size")
    if head is None or list(head["shape"]) != [classes, hidden]:
        raise InputError(f"{who}: la testa di classificazione non è quella a {classes} classi attesa "
                         f"(classifier.weight = {head and head['shape']}, atteso [{classes}, {hidden}]).")
    return hidden


# ---------------------------------------------------------------------- intent checkpoint
def check_intent_checkpoint(folder: str | Path | None = None, retrained_dir: str | Path | None = None,
                            expected_sha256: str | None = None) -> dict:
    """Existence, structure and identity checks on the original Intent checkpoint (read only)."""
    folder = Path(folder) if folder else intent_checkpoint_dir()
    hidden = _check_original_checkpoint(folder, "Intent classifier", INTENT_LABEL_MAP)

    sha = sha256_file(folder / "model.safetensors")
    report = {"path": str(folder), "sha256": sha, "num_labels": len(INTENT_LABEL_MAP), "hidden_size": hidden,
              "differs_from_retrained": None, "expected_sha256_checked": False}
    retrained = Path(retrained_dir) / "model.safetensors" if retrained_dir else None
    if retrained is not None and retrained.is_file():
        if sha256_file(retrained) == sha:
            raise InputError(f"Intent classifier: i pesi in {folder} sono identici a quelli del modello "
                             f"riaddestrato in {retrained.parent}: non è il checkpoint originale della tesi.")
        report["differs_from_retrained"] = True
    if expected_sha256:
        if sha != expected_sha256.strip().lower():
            raise InputError(f"Intent classifier: SHA256 di model.safetensors diverso da quello atteso "
                             f"(trovato {sha}, atteso {expected_sha256.strip().lower()}).")
        report["expected_sha256_checked"] = True
    return report


# ---------------------------------------------------------------------- topic checkpoint
def select_topic_checkpoint(original_dir: str | Path | None = None,
                            current_dir: str | Path | None = None) -> dict:
    """Compare the Topic model used until now with the thesis original and say which one to load.

    Identical weights: the current model is kept (tokenizer loaded as before).
    Different, missing or unreadable: the original is loaded from Drive with its
    tokenizer, as for the Intent classifier. The original must always be there and
    pass its checks, otherwise nothing can be compared and the run stops.
    """
    original = Path(original_dir) if original_dir else topic_checkpoint_dir()
    current = Path(current_dir) if current_dir else current_topic_dir()
    _check_original_checkpoint(original, "Topic classifier", TOPIC_LABEL_MAP)
    original_weights = weights_sha256(original / "model.safetensors")
    report = {"original_path": str(original), "original_sha256": sha256_file(original / "model.safetensors"),
              "original_weights_sha256": original_weights, "current_path": str(current),
              "current_sha256": None, "current_weights_sha256": None, "identical": None, "reason": ""}

    weights = current / "model.safetensors"
    if not weights.is_file():
        report["reason"] = "modello attuale non trovato"
    else:
        report["current_sha256"] = sha256_file(weights)
        try:
            report["current_weights_sha256"] = weights_sha256(weights)
        except InputError as exc:
            report["reason"] = f"modello attuale non leggibile: {exc}"
        report["identical"] = report["current_weights_sha256"] == original_weights
        if not report["identical"] and not report["reason"]:
            report["reason"] = "pesi diversi dall'originale"
    keep = bool(report["identical"]) and (current / "config.json").is_file()
    if report["identical"] and not keep:
        report["reason"] = "pesi identici, ma al modello attuale manca config.json"
    chosen = current if keep else original
    report.update({"use": "current" if keep else "original", "path": str(chosen),
                   "tokenizer_dir": None if keep else str(original),   # None: loaded as until now
                   "weights_sha256": original_weights})
    return report


# ---------------------------------------------------------------------- both inputs together
def retrained_intent_dir(final: str | Path = DRIVE_FINAL) -> Path:
    """Intent model retrained by the previous run: never loaded, only compared by SHA256."""
    return Path(final) / "artifacts" / "models" / "intent"


def verify_inputs(pages_path: str | Path | None = None, intent_dir: str | Path | None = None,
                  intent_sha256: str | None = None, fallback_checkpoint: str | Path | None = None,
                  topic_original_dir: str | Path | None = None, topic_current_dir: str | Path | None = None):
    """Check all inputs and return (df_pages, pages_report, intent_report, topic_report)."""
    pages_path = Path(pages_path) if pages_path else corrected_pages_path()
    final = pages_path.parent.parent                      # the TESI FINAL folder
    previous = previous_checkpoint(final)
    if not previous.is_file() and fallback_checkpoint:
        previous = Path(fallback_checkpoint)
    df, pages_report = load_corrected_pages(pages_path, previous)
    intent_report = check_intent_checkpoint(intent_dir, retrained_dir=retrained_intent_dir(final),
                                            expected_sha256=intent_sha256)
    topic_report = select_topic_checkpoint(topic_original_dir, topic_current_dir or current_topic_dir(final))
    return df, pages_report, intent_report, topic_report


def describe_topic(report: dict) -> str:
    lines = [f"Topic classifier originale: {report['original_path']}",
             f"  SHA256 file {report['original_sha256']}",
             f"  SHA256 pesi {report['original_weights_sha256']}",
             f"Topic classifier usato finora: {report['current_path']}",
             f"  SHA256 file {report['current_sha256']}",
             f"  SHA256 pesi {report['current_weights_sha256']}"]
    if report["use"] == "current":
        lines.append("  ESITO: pesi IDENTICI all'originale -> si mantiene il modello attuale")
    else:
        lines.append(f"  ESITO: {report['reason']} -> si usa l'ORIGINALE della tesi da Drive")
    return "\n".join(lines)


def describe_inputs(pages_report: dict, intent_report: dict, topic_report: dict) -> str:
    lines = [f"Segmentazione corretta: {pages_report['path']}",
             f"  {pages_report['pages']} pagine, 30 confini uguali alla tesi, SHA256 {pages_report['sha256']}"]
    if pages_report["text_identical"]:
        lines.append(f"  testi identici al checkpoint precedente; sezioni cambiate per anno: "
                     f"{pages_report['changed_sections']}")
        if pages_report["columns_only_in_previous"]:
            lines.append(f"  colonne del vecchio checkpoint non presenti (la pipeline non le legge): "
                         f"{pages_report['columns_only_in_previous']}")
    else:
        lines.append("  ATTENZIONE: checkpoint precedente non trovato, identità dei testi NON verificata")
    lines += [f"Intent classifier originale: {intent_report['path']}",
              f"  6 classi, SHA256 di model.safetensors {intent_report['sha256']}"]
    if intent_report["differs_from_retrained"]:
        lines.append("  pesi diversi da quelli del modello riaddestrato dalla vecchia esecuzione")
    else:
        lines.append("  modello riaddestrato non trovato: confronto con quello non eseguito")
    lines.append("  SHA256 uguale a quello atteso" if intent_report["expected_sha256_checked"]
                 else "  nessuno SHA256 atteso indicato (EXPECTED_INTENT_SHA256)")
    lines.append(describe_topic(topic_report))
    return "\n".join(lines)


# ---------------------------------------------------------------------- consistency of a run
def check_chunk_counts(before, excluded, final) -> None:
    """After stage 03: 1.439 initial, 93 excluded, 1.346 final chunks, as in the thesis."""
    found = tuple(int(len(x)) for x in (before, excluded, final))
    expected = (T.CHUNKS_INITIAL, T.CHUNKS_REMOVED, T.CHUNKS_FINAL)
    problems = []
    if found != expected:
        problems.append(f"chunk iniziali/esclusi/finali {found}, attesi {expected}")
    for name, df, per_year in (("iniziali", before, T.CHUNKS_INITIAL_PER_YEAR),
                               ("finali", final, T.CHUNKS_FINAL_PER_YEAR)):
        got = {int(k): int(v) for k, v in df["year"].value_counts().items()}
        if got != per_year:
            problems.append(f"{name} per anno {dict(sorted(got.items()))}, attesi {per_year}")
    if problems:
        raise InputError("Fase 03: i conteggi dei chunk non coincidono con la tesi (1439 / 93 / 1346): "
                         + "; ".join(problems) + ". La pipeline si ferma e df_kb.pkl non viene scritto.")


def bind_artifacts_dir(artifacts_dir: str | Path, pages_report: dict, intent_report: dict,
                       topic_report: dict) -> Path:
    """Tie an artifacts folder to the inputs it was built from, so that old and new files never mix."""
    folder = Path(artifacts_dir)
    record = folder / INPUTS_RECORD
    current = {"df_pages_sha256": pages_report["sha256"], "intent_model_sha256": intent_report["sha256"],
               "topic_weights_sha256": topic_report["weights_sha256"]}
    if record.is_file():
        saved = _read_json(record)
        different = [k for k, v in current.items() if saved.get(k) != v]
        if different:
            raise InputError(f"La cartella {folder} contiene artefatti costruiti con input diversi ({different}). "
                             "Usa una cartella di artefatti nuova: i file esistenti non vengono sovrascritti.")
        return record
    old = [name for name in RUN_OUTPUTS if (folder / name).exists()]
    if old:
        raise InputError(f"La cartella {folder} contiene artefatti di una vecchia esecuzione ({', '.join(old)}), "
                         f"senza {INPUTS_RECORD}. Usa una cartella nuova, per esempio '{RUN_ARTIFACTS_NAME}'.")
    folder.mkdir(parents=True, exist_ok=True)
    payload = dict(current, df_pages_path=pages_report["path"], intent_model_path=intent_report["path"],
                   topic_model_path=topic_report["path"])
    temp = record.with_name(record.name + ".incomplete")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temp, record)
    return record
