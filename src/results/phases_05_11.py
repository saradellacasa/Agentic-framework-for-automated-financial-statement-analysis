"""Results of phases 05-11, built from files that already exist.

- Classifiers (05, 06): the thesis confusion matrices and reports are the saved
  outputs of the original notebook; figures and macro metrics are derived from
  them. An optional check re-runs only inference (no training) on the test split.
- Retrieval (07, 09) and routing (10): the original thesis evaluation cells are
  executed unchanged on the saved evaluation files; nothing is retrieved again.
- End-to-end (11): saved Gemini judgments are aggregated as in the thesis;
  the manual audit is taken from the thesis text, where it is the only source.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
import types
from pathlib import Path

from .. import drive_inputs as di
from . import thesis_reference as T
from .core import ResultsWriter, capture
from .paths import Paths
from .run_logs import find_int, latest_pipeline_log, split_by_stage

REPO_SRC = Path(__file__).resolve().parent.parent
REFERENCE_DIR = REPO_SRC.parent / "results" / "notebook_originale"
CELLS_DIR = Path(__file__).resolve().parent / "thesis_cells"
STAGE_FOR_PHASE = {"03": "03_knowledge_base", "04": "04_text_index", "05": "05_topic_classifier",
                   "06": "06_intent_classifier", "07": "07_hybrid_retrieval", "08": "08_text_generation",
                   "09": "09_visual_retrieval", "10": "10_agent_orchestration"}


# ---------------------------------------------------------------------- shared helpers
def attach_run_log(w: ResultsWriter, paths: Paths):
    """Copy the part of the last pipeline log that belongs to this phase."""
    stage = STAGE_FOR_PHASE.get(w.phase)
    log = latest_pipeline_log(paths.logs)
    if not stage or log is None:
        return None
    parts = split_by_stage(log)
    if stage not in parts:
        w.add("Log dell'ultima esecuzione della pipeline", "MANCANTE", note=f"{stage} assente in {log.name}")
        return None
    f = w.save_text(parts[stage], f"log_esecuzione_fase_{w.phase}.txt")
    w.add("Log dell'ultima esecuzione della pipeline (solo questa fase, senza barre di avanzamento)",
          "RIUSATO", [f.name], source=str(log))
    return parts[stage]


def values_log(w: ResultsWriter, paths: Paths, current_log):
    """Log text for values that do not depend on the sections (configuration, screening counts).

    Returns (text, suffix for the source). The log of the previous run is used only
    when there is no new one, it is declared as such and it is never copied.
    """
    if current_log:
        return current_log, ""
    log = latest_pipeline_log(paths.legacy_logs)
    text = split_by_stage(log).get(STAGE_FOR_PHASE[w.phase]) if log else None
    if not text:
        return "", ""
    w.add("Valori ripresi dal log della vecchia esecuzione", "RIUSATO", source=str(log),
          note="solo valori che non dipendono dalle sezioni; dopo la parte B rigenera per usare il log nuovo")
    return text, " (vecchia esecuzione)"


def reference_files(key):
    idx_file = REFERENCE_DIR / "index.json"
    if not idx_file.exists():
        return None
    entry = json.loads(idx_file.read_text(encoding="utf-8")).get(key)
    if not entry:
        return None
    return entry, [REFERENCE_DIR / entry["folder"] / i for i in entry["items"]]


def copy_reference(w: ResultsWriter, key, thesis_ref="", prefix="tesi_"):
    ref = reference_files(key)
    if ref is None:
        w.add(f"Output storico '{key}'", "MANCANTE", note="non presente in results/notebook_originale")
        return []
    entry, files = ref
    out = [w.copy_file(p, f"{prefix}{entry['folder']}_{p.name}") for p in files if p.exists()]
    w.add(f"{entry['title']} (output salvato del notebook originale, cella {entry['cell']})", "RIUSATO",
          [p.name for p in out], thesis_ref, source="results/notebook_originale")
    return out


def confusion_figure(cm, labels, title, xlabel="Predicted label", ylabel="True label", size=(11, 9)):
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import ConfusionMatrixDisplay
    fig, ax = plt.subplots(figsize=size)
    ConfusionMatrixDisplay(np.array(cm), display_labels=labels).plot(
        ax=ax, cmap="Blues", values_format="d", colorbar=False, xticks_rotation=45)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    return fig


def metrics_from_cm(cm, labels):
    """Accuracy and macro P/R/F1 from a confusion matrix (rows = true, cols = predicted)."""
    import numpy as np
    import pandas as pd
    cm = np.array(cm, dtype=float)
    tp = np.diag(cm)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.nan_to_num(tp / cm.sum(axis=0))
        rec = np.nan_to_num(tp / cm.sum(axis=1))
        f1 = np.nan_to_num(2 * prec * rec / (prec + rec))
    per_class = pd.DataFrame({"label": labels, "precision": prec, "recall": rec, "f1": f1,
                              "support": cm.sum(axis=1).astype(int)})
    summary = {"n": int(cm.sum()), "correct": int(tp.sum()), "accuracy": float(tp.sum() / cm.sum()),
               "macro_precision": float(prec.mean()), "macro_recall": float(rec.mean()),
               "macro_f1": float(f1.mean())}
    return summary, per_class


def _stub_colab():
    """Allow `from google.colab import drive` outside Colab (local tests)."""
    if "google.colab" in sys.modules:
        return
    try:
        import google.colab  # noqa: F401
    except ImportError:
        google = sys.modules.setdefault("google", types.ModuleType("google"))
        colab = types.ModuleType("google.colab")
        colab.drive = types.SimpleNamespace(mount=lambda *a, **k: print("(drive.mount ignorato: fuori da Colab)"))
        google.colab = colab
        sys.modules["google.colab"] = colab


COLAB_TESI = "/content/drive/MyDrive/TESI"


def run_thesis_cell(number, ns, tesi_root=None):
    """Execute a verbatim thesis evaluation cell in namespace `ns`.

    If the TESI folder is not at its Colab location, only the folder prefix in
    the path strings is relocated; the code is otherwise unchanged.
    """
    _stub_colab()
    path = CELLS_DIR / f"cell_{number}.py"
    source = path.read_text(encoding="utf-8")
    if tesi_root is not None and str(tesi_root) != COLAB_TESI:
        source = source.replace(COLAB_TESI, str(tesi_root))
    exec(compile(source, str(path), "exec"), ns)
    return ns


# ---------------------------------------------------------------------- 05 / 06 classifiers
def _classifier_phase(paths: Paths, phase: str, verify_models: bool):
    import pandas as pd
    w = ResultsWriter(paths.results, phase)
    attach_run_log(w, paths)
    key = "topic" if phase == "05" else "intent"
    if key == "topic":
        choice = di.select_topic_checkpoint(paths.topic_original_dir, paths.topic_model)
        f = w.save_json(choice, "checkpoint_topic.json")
        in_use = "attuale (pesi identici all'originale)" if choice["use"] == "current" else \
            f"originale della tesi ({choice['reason']})"
        w.add("Checkpoint Topic: confronto SHA256 con l'originale della tesi (sola lettura)", "RIUSATO",
              [f.name], "par. 3.4.2", source=str(paths.topic_original_dir), note=f"in uso il modello {in_use}")
    if key == "intent":
        report = di.check_intent_checkpoint(paths.intent_dir,
                                            retrained_dir=paths.legacy_artifacts / "models" / "intent")
        f = w.save_json(report, "checkpoint_intent_originale.json")
        w.add("Checkpoint Intent originale della tesi usato dalla pipeline (verificato, sola lettura)", "RIUSATO",
              [f.name], "par. 3.4.2", source=str(paths.intent_dir), note=f"SHA256 {report['sha256']}")
    thesis = T.TOPIC if phase == "05" else T.INTENT
    fig_name = "Fig. 4.1" if phase == "05" else "Fig. 4.2"
    copy_reference(w, f"{key}_test", "Tab. 4.2")
    ref = reference_files(f"{key}_cm")
    if ref:
        entry, files = ref
        data = json.loads(files[0].read_text(encoding="utf-8"))
        cm, labels = data["matrix"], data["labels"]
        pd.DataFrame(cm, index=labels, columns=labels).to_csv(w.path(f"confusion_matrix_{key}_tesi.csv"))
        fig = confusion_figure(cm, labels, f"{key.capitalize()} classifier - test set confusion matrix (tesi)")
        f_png = w.save_fig(fig, f"confusion_matrix_{key}_tesi.png")
        summary, per_class = metrics_from_cm(cm, labels)
        w.save_df(pd.DataFrame([summary]).round(4), f"metriche_{key}_tesi.csv", "Metriche sul test set (tesi)")
        w.save_df(per_class.round(4), f"metriche_per_classe_{key}_tesi.csv", "Metriche per classe (tesi)")
        for k in ("n", "correct", "accuracy", "macro_precision", "macro_recall", "macro_f1"):
            w.compare(k, thesis[k], round(summary[k], 4) if isinstance(summary[k], float) else summary[k],
                      f"confusion matrix salvata, cella {entry['cell']}", tol=5e-5)
        w.add(f"Confusion matrix del test set ({fig_name}) e metriche macro", "GENERATO",
              [f_png.name, f"confusion_matrix_{key}_tesi.csv", f"metriche_{key}_tesi.csv"], f"{fig_name}, Tab. 4.2",
              source=f"matrice salvata nell'output della cella {entry['cell']} del notebook originale")
    else:
        w.add(f"Confusion matrix {key}", "MANCANTE", note="matrice non presente nell'archivio")
    if verify_models:
        _verify_classifier(w, paths, key)
    else:
        w.add("Verifica dei modelli salvati sul test set (solo inferenza)", "PREDISPOSTO",
              note="rilanciare con verify_models=True")
    return w.finish()


def _predict(model_dir, texts, batch=32):
    import numpy as np
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).to(device).eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            enc = tok(texts[i:i + batch], truncation=True, padding=True, max_length=128, return_tensors="pt").to(device)
            preds.extend(model(**enc).logits.argmax(-1).cpu().numpy().tolist())
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return np.array(preds)


def weights_differ(paths: Paths) -> bool:
    return di.select_topic_checkpoint(paths.topic_original_dir, paths.topic_model)["identical"] is False


def _verify_classifier(w, paths, key):
    """Inference only, on the saved test split, for the thesis model and the model used by the pipeline."""
    import pandas as pd
    ds_name = "topic_classifier.csv" if key == "topic" else "intent_classifier.csv"
    ds = next((p for p in (paths.project / "data" / "datasets" / ds_name, paths.inputs / "datasets" / ds_name)
               if p.exists()), None)
    if ds is None:
        w.add("Verifica dei modelli sul test set", "MANCANTE", note=f"dataset {ds_name} non trovato")
        return
    df = pd.read_csv(ds)
    df["split"] = df["split"].astype(str).str.strip().str.lower()
    test = df[df["split"] == "test"].copy()
    # both thesis datasets use "question" (stage 05 renames it to "text" only after reading)
    text_col = "question" if "question" in df.columns else "text"
    if key == "topic":
        labels = ["assemblea_destinazione_utile", "indicatori_economici", "investimenti", "premi",
                  "relazione_collegio_sindacale", "relazione_gestione", "relazione_revisione",
                  "rendiconto_finanziario", "riserve_tecniche", "risultato_esercizio",
                  "sinistri_indicatori_danni", "sintesi_generale", "situazione_patrimoniale"]
    else:
        labels = ["lookup", "explanation", "comparison", "summary", "list", "location"]
    y_true = test["label"].astype(str).str.strip().map({l: i for i, l in enumerate(labels)})
    if y_true.isna().any():
        w.add("Verifica dei modelli sul test set", "MANCANTE", note="etichette del dataset non riconosciute")
        return
    from sklearn.metrics import confusion_matrix
    candidates = {"modello_tesi": paths.final_artifacts / "classifiers" / key}
    if key == "topic" and weights_differ(paths):
        # not used by the pipeline: verified only as a comparison with the original
        candidates["modello_vecchia_pipeline"] = paths.topic_model
    for name, folder in candidates.items():
        if not (folder / "config.json").exists():
            w.add(f"Verifica {name} sul test set", "MANCANTE", note=f"{folder} non trovato")
            continue
        y_pred = _predict(folder, test[text_col].astype(str).tolist())
        cm = confusion_matrix(y_true.astype(int), y_pred, labels=list(range(len(labels))))
        summary, _ = metrics_from_cm(cm, labels)
        pd.DataFrame(cm, index=labels, columns=labels).to_csv(w.path(f"verifica_{name}_confusion_matrix.csv"))
        w.save_df(pd.DataFrame([summary]).round(4), f"verifica_{name}_metriche.csv", f"Verifica {name}")
        w.compare(f"accuracy {name} (verifica)", T.TOPIC["accuracy"] if key == "topic" else T.INTENT["accuracy"],
                  round(summary["accuracy"], 4), str(folder), tol=5e-5)
        w.add(f"Verifica {name} sul test set ({len(test)} domande, solo inferenza)", "GENERATO",
              [f"verifica_{name}_metriche.csv", f"verifica_{name}_confusion_matrix.csv"],
              source=str(folder), note="non sostituisce i risultati della tesi")


def export_05_topic(paths: Paths, verify_models: bool = False):
    return _classifier_phase(paths, "05", verify_models)


def export_06_intent(paths: Paths, verify_models: bool = False):
    return _classifier_phase(paths, "06", verify_models)


# ---------------------------------------------------------------------- 07 textual retrieval
def module_text(name):
    return (REPO_SRC / "operational" / f"{name}.py").read_text(encoding="utf-8")


def export_07_retrieval(paths: Paths, historical_keys=()):
    import pandas as pd
    w = ResultsWriter(paths.results, "07")
    log, old = values_log(w, paths, attach_run_log(w, paths))
    # final configuration as printed by the module in the last run
    m = re.search(r"Operational text retrieval: (\{[^}]*\}) threshold: ([\d.]+)", log)
    if m:
        weights = json.loads(m.group(1).replace("'", '"'))
        thr = float(m.group(2))
        for k, v in T.TEXT_WEIGHTS.items():
            w.compare(k, v, weights.get(k), "log fase 07" + old)
        w.compare("soglia di selezione", T.TEXT_THRESHOLD, thr, "log fase 07" + old)
        w.save_json({"weights": weights, "threshold": thr,
                     "source": "log della vecchia esecuzione" if old else "log dell'ultima esecuzione"},
                    "configurazione_finale_retrieval.json")
        w.add("Configurazione finale del retrieval testuale", "RIUSATO", ["configurazione_finale_retrieval.json"],
              "par. 3.4.3", note="dal log della vecchia esecuzione: pesi e soglia non dipendono dalle sezioni"
              if old else "")
    else:
        w.add("Configurazione finale del retrieval testuale", "MANCANTE", note="riga di configurazione non trovata nel log")

    for key in historical_keys:  # calibration experiments of section 3.4.3 (historical, not rerun)
        copy_reference(w, key, "par. 3.4.3, Tab. 3.2")
    w.add("Tabella 3.2 (valori riportati nella tesi)", "RIUSATO",
          [w.save_df(pd.DataFrame(T.TABLE_3_2, columns=["Configuration", "FAISS", "BM25", "Metadata", "Objective"]),
                     "tabella_3_2_tesi.csv", "Tabella 3.2 (tesi)").name], "Tab. 3.2",
          note="esperimento storico: non rieseguito")

    # Table 4.3 and 4.4: thesis cells 248-251 and 258 executed unchanged on the saved files
    ev = paths.evaluation
    needed = [ev / "QRELS_60_CT_CORREZIONI_PDF_CONFERMATE.csv", ev / "retrieval_source_judgments_900_provisional.csv",
              ev / "text_evidence_selection_results.csv"]
    missing = [p.name for p in needed if not p.exists()]
    if missing:
        w.add("Tabelle 4.3 e 4.4", "MANCANTE", note="file mancanti in TESI/evaluation: " + ", ".join(missing))
        return w.finish()
    ns = {"__name__": "__thesis_eval__"}
    try:
        with capture(w, "valutazione_retrieval_testuale_output.txt", "retrieval_testuale_figura") as disp:
            ns["display"] = disp
            run_thesis_cell(248, ns, paths.tesi)
            ns["OUT"] = w.folder  # results are written here, not into TESI/evaluation
            for c in (249, 250, 251):
                run_thesis_cell(c, ns, paths.tesi)
            q = ns["qrels"]
            if not {"pool_pages", "selected_pages"}.issubset(q.columns):
                sel = ns["selection"]
                cols = [c for c in ("pool_pages", "selected_pages") if c in sel.columns]
                if len(cols) == 2:
                    ns["qrels"] = q.merge(sel[["id"] + cols], on="id", how="left")
                    w.add("pool_pages/selected_pages presi da text_evidence_selection_results.csv", "GENERATO",
                          note="la ground truth QRELS non contiene queste colonne; unione per id, logica invariata")
            run_thesis_cell(258, ns, paths.tesi)
    except Exception as exc:
        w.add("Valutazione del retrieval testuale (celle 248-251, 258)", "MANCANTE",
              note=f"errore: {type(exc).__name__}: {exc}")
        return w.finish()
    by_type = ns["df_text_retrieval_by_type"].reset_index() if "df_text_retrieval_by_type" in ns else None
    summ = ns.get("df_text_retrieval_summary")
    w.add("Tabella 4.3 - BM25 vs Final Hybrid (celle originali 248-251)", "GENERATO",
          ["text_retrieval_metrics_summary_verified.csv", "text_retrieval_metrics_by_type_verified.csv",
           "text_retrieval_metrics_by_question_verified.csv", "valutazione_retrieval_testuale_output.txt"],
          "Tab. 4.3", source="TESI/evaluation: QRELS_60..., retrieval_source_judgments_900..., text_evidence_selection_results.csv")
    _compare_table_4_3(w, summ, by_type)
    sel = ns.get("results")
    if isinstance(sel, pd.DataFrame):
        g = sel.groupby("expected_route")[["Pool Hit", "Selected Hit", "Complete Evidence"]].mean()
        for route, vals in T.TABLE_4_4.items():
            if route in g.index:
                for name, v in zip(["Pool Hit", "Selected Hit", "Complete Evidence"], vals):
                    w.compare(f"{name} {route}", v, round(float(g.loc[route, name]), 4), "cella 258", tol=5e-5)
        w.add("Tabella 4.4 - Final Evidence Selection (cella originale 258)", "GENERATO",
              ["final_evidence_selection_verified.csv"], "Tab. 4.4")
    return w.finish()


def _compare_table_4_3(w, summary, by_type):
    import pandas as pd
    if not isinstance(summary, pd.DataFrame):
        return
    names = {"Hit@5": 0, "MRR@5": 1, "nDCG@5": 2, "Complete Evidence@5": 3}
    sysmap = {"BM25": "BM25", "Final Hybrid": "Hybrid"}

    def find(df, system, metric, route=None):
        d = df.copy()
        cols = {c.lower(): c for c in d.columns}
        sys_col = next((cols[c] for c in ("system", "retriever") if c in cols), None)
        if sys_col is None and d.index.name:
            d = d.reset_index()
            cols = {c.lower(): c for c in d.columns}
            sys_col = next((cols[c] for c in ("system", "retriever") if c in cols), None)
        if sys_col is None:
            return None
        d = d[d[sys_col] == system]
        if route is not None:
            rcol = next((cols[c] for c in ("query_type", "expected_route", "route") if c in cols), None)
            if rcol is None:
                return None
            d = d[d[rcol] == route]
        mcol = next((c for c in d.columns if c.lower().replace(" ", "") == metric.lower().replace(" ", "")), None)
        if mcol is None or d.empty:
            return None
        return round(float(d[mcol].iloc[0]), 4)

    for (scope, retr), vals in T.TABLE_4_3.items():
        system = [k for k, v in sysmap.items() if v == retr][0]
        route = {"Overall": None, "Annual": "AT", "Comparison": "CT"}[scope]
        src = summary if route is None else by_type
        if src is None:
            continue
        for metric, i in names.items():
            obs = find(src, system, metric, route)
            w.compare(f"{metric} {scope} {retr}", vals[i], obs, "cella 251", tol=6e-4)


# ---------------------------------------------------------------------- 08 generation
def export_08_generation(paths: Paths):
    w = ResultsWriter(paths.results, "08")
    log, old = values_log(w, paths, attach_run_log(w, paths))
    log_used = ("log della vecchia esecuzione" if old else "log dell'ultima esecuzione") if log else "nessun log"
    src8 = module_text("08_text_generation")
    src10 = module_text("10_agent_orchestration")
    cfg = {
        "model_id": (re.search(r'QWEN_MODEL_ID = "([^"]+)"', src8) or [None, None])[1],
        "load_in_4bit": "load_in_4bit=True" in src8,
        "bnb_4bit_quant_type": (re.search(r'bnb_4bit_quant_type="(\w+)"', src8) or [None, None])[1],
        "double_quant": "bnb_4bit_use_double_quant=True" in src8,
        "context_max_chars": int((re.search(r"max_chars=(\d+)", src8) or [0, 0])[1]),
        "context_max_chars_per_doc": int((re.search(r"max_chars_per_doc=(\d+)", src8) or [0, 0])[1]),
        "repetition_penalty_values": sorted(set(re.findall(r"repetition_penalty\s*=\s*([\d.]+)", src8 + src10))),
        "do_sample_values": sorted(set(re.findall(r"do_sample\s*=\s*(\w+)", src8 + src10))),
        "max_new_tokens_values": sorted(set(int(x) for x in re.findall(r"max_new_tokens\s*=\s*(\d+)", src8 + src10))),
        "comparison_answer_tokens": int((re.search(r"COMPARISON_ANSWER_TOKENS\s*=\s*(\d+)", src10) or [0, 0])[1]),
        "compute_dtype_last_run": (re.search(r"Compute dtype: (\S+)", log) or [None, None])[1],
        "memory_footprint_gb_last_run": (re.search(r"Memory footprint GB: ([\d.]+)", log) or [None, None])[1],
        "log_usato_per_i_valori_last_run": log_used,
    }
    f = w.save_json(cfg, "configurazione_generatore.json")
    w.compare("modello generatore", T.QWEN_MODEL_ID, cfg["model_id"], "08_text_generation.py")
    w.compare("quantizzazione", "nf4", cfg["bnb_4bit_quant_type"], "08_text_generation.py")
    w.compare("limite contesto (caratteri)", T.CONTEXT_MAX_CHARS, cfg["context_max_chars"], "build_augmented_context")
    w.compare("limite per passaggio (caratteri)", T.CONTEXT_MAX_CHARS_PER_DOC, cfg["context_max_chars_per_doc"], "build_augmented_context")
    w.compare("repetition penalty 1.10 presente", True, "1.1" in cfg["repetition_penalty_values"] or
              "1.10" in cfg["repetition_penalty_values"], "codice")
    w.compare("token massimi per le risposte comparative", T.GEN_MAX_TOKENS_COMPARISON, cfg["comparison_answer_tokens"],
              "COMPARISON_ANSWER_TOKENS (modulo 10)")
    w.add("Configurazione del generatore Qwen", "GENERATO", [f.name], "par. 3.5",
          source=f"testo dei moduli 08 e 10 + {log_used}")
    return w.finish()


# ---------------------------------------------------------------------- 09 visual retrieval
def export_09_visual(paths: Paths, historical_keys=()):
    import pandas as pd
    w = ResultsWriter(paths.results, "09")
    log, old = values_log(w, paths, attach_run_log(w, paths))
    w.compare("pagine candidate dallo screening", T.SCREENING_CANDIDATES,
              find_int(log, r"Pagine visuali rilevate: (\d+)"), "log fase 09" + old)
    w.compare("pagine attive nella Visual KB", T.VISUAL_KB_ACTIVE,
              find_int(log, r"Description strutturate attive: (\d+)"), "log fase 09" + old)
    w.compare("pagine 'chart'", T.VISUAL_CHART, find_int(log, r"\nchart\s+(\d+)"), "log fase 09" + old)
    w.compare("pagine 'mixed'", T.VISUAL_MIXED, find_int(log, r"\nmixed\s+(\d+)"), "log fase 09" + old)
    m = re.search(r"Candidate per anno:\s*\nyear\s*\n2023\s+(\d+)\s*\n2024\s+(\d+)\s*\n2025\s+(\d+)", log)
    if m:
        for y, v in zip((2023, 2024, 2025), m.groups()):
            w.compare(f"candidate {y}", T.SCREENING_CANDIDATES_PER_YEAR[y], int(v), "log fase 09" + old)
    # files of the visual KB
    vis = paths.visual
    rows = []
    for y in (2023, 2024, 2025):
        p = vis / f"visual_page_screening_{y}.csv"
        if p.exists():
            df = pd.read_csv(p)
            rows.append({"year": y, "pagine_analizzate": len(df), "pagine_attese": T.PAGES_PER_YEAR[y]})
    if rows:
        w.save_df(pd.DataFrame(rows), "screening_per_anno.csv", "Screening multimodale per anno")
        w.add("Screening delle 939 pagine (file salvati, non rieseguito)", "RIUSATO", ["screening_per_anno.csv"],
              "par. 3.6.1", source=str(vis))
    kb = vis / "visual_descriptions_kb.csv"
    if kb.exists():
        dkb = pd.read_csv(kb)
        w.save_df(dkb.groupby("year").size().rename("descrizioni").reset_index(), "descrizioni_per_anno.csv",
                  "Descrizioni visuali per anno")
        sample_cols = [c for c in dkb.columns if c in ("year", "page", "description", "visual_description")]
        w.save_df(dkb[sample_cols].head(20), "esempi_descrizioni_visuali.csv", "Esempi di descrizioni strutturate")
        w.add("Visual description KB (file salvato)", "RIUSATO", ["descrizioni_per_anno.csv", "esempi_descrizioni_visuali.csv"],
              "par. 3.6.1", source=str(kb))
    tmap = vis / "table_localization_map_final.csv"
    if tmap.exists():
        dt = pd.read_csv(tmap)
        w.save_df(dt, "table_localization_map_final.csv", "Mappa delle tabelle localizzate")
        w.add("Localizzazione delle tabelle (mappa salvata)", "RIUSATO", ["table_localization_map_final.csv"],
              "par. 3.6.2", note=f"{len(dt)} righe")
    w.compare("tabelle localizzate", None, find_int(log, r"Tabelle localizzate: (\d+)"), "log fase 09" + old)
    # visual weights used by the retriever (module text) vs thesis
    src9 = module_text("09_visual_retrieval") + module_text("10_agent_orchestration")
    for k, v in T.VISUAL_WEIGHTS.items():
        found = re.findall(rf"{k}_weight\s*=\s*([\d.]+)", src9)
        w.compare(f"peso visuale {k}", v, float(found[0]) if found else None, "codice fasi 09-10 (prima occorrenza)")
    for key in historical_keys:
        copy_reference(w, key, "par. 3.6")

    # Table 4.5 from the saved visual retrieval results (metric function of thesis cell 273)
    ev = paths.evaluation
    saved_metrics = ev / "visual_retrieval_metrics.csv"
    bench = ev / "visual_retrieval_benchmark_30_revisionato.csv"
    res = ev / "visual_retrieval_results_30.jsonl"
    if saved_metrics.exists():
        dm = pd.read_csv(saved_metrics)
        w.copy_file(saved_metrics, "visual_retrieval_metrics_per_domanda.csv")
        w.add("Metriche del retrieval visuale per domanda (file della tesi)", "RIUSATO",
              ["visual_retrieval_metrics_per_domanda.csv"], "Tab. 4.5", source=str(saved_metrics))
    elif bench.exists() and res.exists():
        dm = _visual_metrics_from_saved(bench, res)
        w.save_df(dm, "visual_retrieval_metrics_per_domanda.csv", "Metriche per domanda")
        w.add("Metriche del retrieval visuale calcolate dai risultati salvati (funzione della cella 273)",
              "GENERATO", ["visual_retrieval_metrics_per_domanda.csv"], "Tab. 4.5",
              note="controllo di appartenenza alla Visual KB attiva omesso (richiede la fase 09 in memoria)")
    else:
        w.add("Tabella 4.5", "MANCANTE", note="servono visual_retrieval_benchmark_30_revisionato.csv e visual_retrieval_results_30.jsonl")
        return w.finish()
    cols = ["Hit@5", "MRR@5", "nDCG@5", "Complete Visual Evidence@5"]
    overall = dm[cols].mean()
    by = dm.groupby("query_type")[cols].mean()
    table = pd.concat([overall.to_frame("Overall").T, by.rename(index={"AV": "Annual", "CV": "Comparison"})])
    w.save_df(table.round(4).reset_index().rename(columns={"index": "Query type"}), "tabella_4_5.csv", "Tabella 4.5")
    for scope, vals in T.TABLE_4_5.items():
        if scope in table.index:
            for c, v in zip(cols, vals):
                w.compare(f"{c} {scope}", v, round(float(table.loc[scope, c]), 4), "risultati salvati", tol=6e-4)
    w.add("Tabella 4.5 - retrieval visuale", "GENERATO", ["tabella_4_5.csv"], "Tab. 4.5")
    return w.finish()


def _visual_metrics_from_saved(bench_path, results_path):
    """Same metric definitions as thesis cell 273, applied to the saved jsonl."""
    import numpy as np
    import pandas as pd
    df = pd.read_csv(bench_path, encoding="utf-8-sig").fillna("")
    latest = {}
    for line in Path(results_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            latest[str(r["id"])] = r

    def metrics(ranking, relevant_pages, target_years):
        relevant = {(int(y), int(p)) for y, pages in relevant_pages.items() for p in pages}
        retrieved = [(int(y), int(p)) for y, p in ranking]
        hit = lambda k: float(any(p in relevant for p in retrieved[:k]))
        def mrr(k):
            for rank, p in enumerate(retrieved[:k], 1):
                if p in relevant:
                    return 1.0 / rank
            return 0.0
        def ndcg(k):
            hits = [int(p in relevant) for p in retrieved[:k]]
            dcg = sum(h / np.log2(r + 1) for r, h in enumerate(hits, 1))
            idcg = sum(1.0 / np.log2(r + 1) for r in range(1, min(len(relevant), k) + 1))
            return dcg / idcg if idcg else 0.0
        top5 = set(retrieved[:5])
        cov = [any((int(y), int(p)) in top5 for p in relevant_pages.get(str(y), [])) for y in target_years]
        return {"Hit@1": hit(1), "Hit@5": hit(5), "MRR@5": mrr(5), "nDCG@5": ndcg(5),
                "Year Evidence Coverage@5": float(np.mean(cov)), "Complete Visual Evidence@5": float(all(cov))}

    rows = []
    for _, row in df.iterrows():
        if str(row["annotation_status"]).upper() != "VERIFIED":
            continue
        cid = str(row["id"])
        r = latest.get(cid)
        if not r or r.get("status") != "completed":
            raise ValueError(f"Risultato mancante per {cid}")
        rows.append({"id": cid, "query_type": row["expected_route"],
                     **metrics(r["retrieved_pages"], json.loads(row["relevant_pages"]), json.loads(row["target_years"]))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------- 10 routing
def export_10_routing(paths: Paths):
    import pandas as pd
    w = ResultsWriter(paths.results, "10")
    log, old = values_log(w, paths, attach_run_log(w, paths))
    log_used = ("log della vecchia esecuzione" if old else "log dell'ultima esecuzione") if log else "nessun log"
    checks = ["LangChain tools disponibili", "Planner agentico temporal-aware disponibile",
              "Esecutore dei tool multi-year disponibile", "PATCH A+B INSTALLATA",
              "15.11 caricata", "15.12 Comparison Agent pronto", "15.12A Lettura contabile strutturata pronta",
              "15.13 correzioni v12", "15.14 correzioni v13"]
    rows = [{"componente": c, "caricato_nell_ultima_esecuzione": c in log, "fonte_log": log_used} for c in checks]
    w.save_df(pd.DataFrame(rows), "componenti_agentici_caricati.csv", "Componenti dell'orchestrazione")
    w.add("Componenti dell'orchestrazione caricati (dal log)", "GENERATO" if log else "MANCANTE",
          ["componenti_agentici_caricati.csv"], "par. 3.7-3.8")

    bench = paths.tesi / "routing_benchmark_120_verifica_bilanci.csv"
    preds = paths.evaluation / "routing_predictions_provisional.csv"
    if not (bench.exists() and preds.exists()):
        w.add("Valutazione del routing (Tab. 4.2, Fig. 4.3)", "MANCANTE",
              note=f"servono {bench.name} e {preds.name}; per ricalcolarle serve la pipeline caricata (celle 4.2.2)")
        return w.finish()
    ns = {"__name__": "__thesis_eval__"}
    try:
        with capture(w, "valutazione_routing_output.txt", "routing_figura") as disp:
            ns["display"] = disp
            run_thesis_cell(242, ns, paths.tesi)
            # read-only version of the resume/finalize steps of cell 244 (no planner call, no file written)
            import hashlib
            def case_hash(row):
                payload = json.dumps({"id": row["id"], "question": row["question"],
                                      "expected_route": row["expected_route"]}, ensure_ascii=False, sort_keys=True)
                return hashlib.sha256(payload.encode("utf-8")).hexdigest()
            b = ns["df_routing_benchmark"]
            hashes = {r["id"]: case_hash(r) for _, r in b.iterrows()}
            prev = pd.read_csv(preds)
            prev["id"] = prev["id"].astype(str)
            bad = [r["id"] for _, r in prev.iterrows() if hashes.get(r["id"]) != r["case_hash"]]
            if bad or set(prev["id"]) != set(b["id"]):
                raise ValueError(f"predizioni salvate non allineate al benchmark ({len(bad)} hash diversi)")
            res = prev.set_index("id").loc[b["id"]].reset_index()
            res["correct"] = res["expected_route"] == res["predicted_route"]
            ns["df_routing_results"] = res
            run_thesis_cell(245, ns, paths.tesi)
    except Exception as exc:
        w.add("Valutazione del routing (celle 242, 245)", "MANCANTE", note=f"errore: {type(exc).__name__}: {exc}")
        return w.finish()
    met = ns["df_routing_metrics"].iloc[0]
    w.save_df(ns["df_routing_metrics"].round(4), "routing_metriche.csv", "Routing - metriche")
    w.save_df(ns["df_routing_per_route"].round(4).reset_index(), "routing_per_percorso.csv", "Routing - per percorso")
    w.save_df(ns["df_routing_results"], "routing_predizioni_120.csv", "Routing - predizioni")
    errors = ns["df_routing_results"][~ns["df_routing_results"]["correct"]]
    w.save_df(errors[[c for c in ("id", "question", "expected_route", "predicted_route", "primary_intent",
                                  "target_years", "comparison_years", "visual_mode") if c in errors.columns]],
              "routing_errori.csv", "Routing - errori")
    for k, col in [("n", "Questions"), ("correct", "Correct"), ("accuracy", "Accuracy"),
                   ("macro_precision", "Precision Macro"), ("macro_recall", "Recall Macro"), ("macro_f1", "F1 Macro")]:
        v = met[col]
        w.compare(k, T.ROUTING[k], round(float(v), 4) if isinstance(T.ROUTING[k], float) else int(v), "cella 245", tol=5e-5)
    for route, v in T.ROUTING_CORRECT_PER_ROUTE.items():
        w.compare(f"corrette {route}", v, int(ns["df_routing_per_route"].loc[route, "Correct"]), "cella 245")
    w.add("Routing: metriche, confusion matrix (Fig. 4.3), errori (celle originali 242 e 245)", "GENERATO",
          ["routing_metriche.csv", "routing_per_percorso.csv", "routing_errori.csv", "routing_figura_01.png",
           "valutazione_routing_output.txt"], "Tab. 4.2, Fig. 4.3", source=str(preds))
    return w.finish()


# ---------------------------------------------------------------------- 11 end-to-end
def export_11_end_to_end(paths: Paths):
    import matplotlib.pyplot as plt
    import pandas as pd
    w = ResultsWriter(paths.results, "11")
    ev = paths.evaluation
    v3 = ev / "e2e_thesis_corrected_v3"
    metrics = ["correctness", "faithfulness", "completeness", "citation_quality"]
    scores_file = v3 / "judge_scores_30_v3.csv"
    if scores_file.exists():
        df = pd.read_csv(scores_file, encoding="utf-8-sig")
        route_col = "route" if "route" in df.columns else "expected_route"
        for c in metrics:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        w.copy_file(scores_file, "punteggi_gemini_30_v3.csv")
        for extra in ("judge_summary_v3.csv", "benchmark_30_v3.csv", "provenance_30_v3.csv"):
            if (v3 / extra).exists():
                w.copy_file(v3 / extra)
        summary = df.groupby(route_col)[metrics].agg(["mean", "count"]).round(2)
        summary.to_csv(w.path("tabella_4_6_medie_per_categoria.csv"))
        w.tables.append(("Tabella 4.6 - medie per categoria", w.path("tabella_4_6_medie_per_categoria.csv")))
        for route, vals in T.TABLE_4_6.items():
            if route not in summary.index:
                continue
            for m, v in zip(metrics, vals):
                obs = summary.loc[route, (m, "mean")]
                w.compare(f"{m} {route}", "N/A" if v is None else v,
                          "N/A" if pd.isna(obs) else round(float(obs), 2), "judge_scores_30_v3.csv", tol=0.005)
            w.compare(f"faithfulness disponibili {route}", T.FAITHFULNESS_AVAILABLE[route],
                      int(summary.loc[route, ("faithfulness", "count")]), "judge_scores_30_v3.csv")
        means = df.groupby(route_col)[metrics].mean().reindex(["AT", "AV", "CT", "CV"])
        fig, ax = plt.subplots(figsize=(10, 5))
        means.plot(kind="bar", ax=ax, rot=0)
        ax.set_ylim(0, 5.5)
        ax.set_ylabel("Mean score (1-5)")
        ax.set_title("LLM-as-a-Judge (Gemini) - mean scores by query category")
        w.save_fig(fig, "punteggi_medi_per_categoria.png")
        w.add("Tabella 4.6 - punteggi medi Gemini (versione V3 della tesi)", "GENERATO",
              ["tabella_4_6_medie_per_categoria.csv", "punteggi_medi_per_categoria.png", "punteggi_gemini_30_v3.csv"],
              "Tab. 4.6", source=str(scores_file))
    else:
        w.add("Tabella 4.6 - punteggi Gemini", "MANCANTE",
              note=f"{scores_file} non trovato (prodotto dalla cella 4.5.I del notebook originale)")

    # manual audit: the only source is the thesis text (section 4.5.3, Table 4.7)
    audit = pd.DataFrame([{"route": r, "PASS": p, "WARNING": wn, "FAIL": f} for r, (p, wn, f) in T.AUDIT_COUNTS.items()])
    w.save_df(audit, "audit_manuale_conteggi_tesi.csv", "Audit manuale per categoria (tesi)")
    w.save_df(pd.DataFrame(T.AUDIT_CASES, columns=["case", "outcome", "rationale"]), "tabella_4_7_audit_tesi.csv",
              "Tabella 4.7 (tesi)")
    pct = audit.set_index("route")[["PASS", "WARNING", "FAIL"]]
    pct = pct.div(pct.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(9, 5))
    pct.plot(kind="bar", stacked=True, ax=ax, rot=0, color=["#2e7d32", "#f9a825", "#c62828"])
    ax.set_ylabel("% of responses")
    ax.set_title("Manual audit outcomes by query category")
    w.save_fig(fig, "figura_4_4_audit_manuale.png")
    w.add("Audit manuale PASS/WARNING/FAIL (Fig. 4.4, Tab. 4.7)", "GENERATO",
          ["audit_manuale_conteggi_tesi.csv", "tabella_4_7_audit_tesi.csv", "figura_4_4_audit_manuale.png"],
          "Fig. 4.4, Tab. 4.7", source="testo della tesi (par. 4.5.3): l'audit non e' salvato in alcun file")

    # case studies 4.5.4 (saved runs, nothing re-run)
    show = ev / "e2e_showcase_4_5_4" / "showcase_15_v3_runs.jsonl"
    if show.exists():
        latest = {}
        for line in show.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                latest[str(r.get("id"))] = r
        rows, imgs = [], []
        for cid in T.CASE_STUDIES:
            r = latest.get(cid)
            if not r:
                rows.append({"id": cid, "status": "assente"})
                continue
            rows.append({"id": cid, "question": r.get("question"), "answer": r.get("answer"),
                         "visual_pages": json.dumps(r.get("visual_pages")), "text_pages": json.dumps(r.get("text_pages")),
                         "verification_status": r.get("verification_status")})
            for i, ev_ in enumerate(r.get("visual_evidence") or [], 1):
                p = Path(str((ev_ or {}).get("visual_path") or ""))
                if p.is_file():
                    imgs.append(w.copy_file(p, f"caso_{cid}_{i}{p.suffix or '.png'}").name)
        w.save_df(pd.DataFrame(rows), "casi_studio_4_5_4.csv", "Casi di studio 4.5.4")
        w.add("Casi di studio 4.5.4 (risposte e immagini salvate, non rieseguite)", "RIUSATO",
              ["casi_studio_4_5_4.csv"] + imgs, "par. 4.5.4", source=str(show))
    else:
        w.add("Casi di studio 4.5.4", "MANCANTE", note=f"{show} non trovato")
    w.add("Test LLM-as-a-Judge (generazione Qwen + giudizio Gemini)", "PREDISPOSTO",
          note="celle nel notebook, sezione 'Valutazione end-to-end': non eseguite")
    return w.finish()
