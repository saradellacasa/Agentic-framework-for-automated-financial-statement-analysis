"""Results of phases 05-12.

Every number declares its origin (see provenance.py). In short:
- classifiers (05, 06): recalculated by inference on the original checkpoints;
  the saved outputs of the original notebook are shown beside them as history;
- textual retrieval (07): calibration executed again with the original cells when
  the pipeline is loaded; Tables 4.3/4.4 computed by the thesis cells on the
  saved rankings and, when possible, on regenerated ones;
- visual retrieval (09) and routing (10): metrics on the saved results and on
  results generated again by the loaded pipeline;
- end-to-end (11): saved Gemini judgments only; nothing is generated or judged;
- latency (12): recalculated from the raw records of the L4 measurement.
No function here trains, runs OCR or screening, or calls Qwen or Gemini.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
import types
from pathlib import Path

from .. import drive_inputs as di
from . import provenance as prov
from . import thesis_reference as T
from .core import ResultsWriter, capture
from .paths import Paths
from .run_logs import latest_pipeline_log, split_by_stage
from .verify import calibration, classifiers, common, latency, routing, text_retrieval, visual, visual_kb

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
          "RIUSATO", [f.name], source=str(log), origin=prov.DRIVE,
          note="allegato come traccia: nessun valore viene letto dal log")
    return parts[stage]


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
    out = [w.copy_file(p, f"storico/{prefix}{entry['folder']}_{p.name}") for p in files if p.exists()]
    w.add(f"{entry['title']} - STORICO (output salvato del notebook originale, cella {entry['cell']})", "RIUSATO",
          [str(p.relative_to(w.folder)) for p in out], thesis_ref, source="results/notebook_originale",
          origin=prov.NOTEBOOK, note="non rieseguito: non dimostra la riproducibilità")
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


def run_thesis_cell(number, ns, tesi_root=None, replacements=None):
    """Execute a verbatim thesis evaluation cell in namespace `ns`.

    If the TESI folder is not at its Colab location, only the folder prefix in
    the path strings is relocated; the code is otherwise unchanged.
    """
    _stub_colab()
    path = CELLS_DIR / f"cell_{number}.py"
    source = path.read_text(encoding="utf-8")
    for old, new in (replacements or {}).items():
        if old not in source:
            raise RuntimeError(f"cella {number}: testo da ricollocare non trovato: {old}")
        source = source.replace(old, new)
    if tesi_root is not None and str(tesi_root) != COLAB_TESI:
        source = source.replace(COLAB_TESI, str(tesi_root))
    exec(compile(source, str(path), "exec"), ns)
    return ns


CELL_248_OUTPUT = 'OUT = DIR / "recalculated_4_3_pdf_confirmed"'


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
              [f.name], "par. 3.4.2", source=str(paths.topic_original_dir), origin=prov.DRIVE,
              note=f"in uso il modello {in_use}")
    else:
        report = di.check_intent_checkpoint(paths.intent_dir,
                                            retrained_dir=paths.legacy_artifacts / "models" / "intent")
        f = w.save_json(report, "checkpoint_intent_originale.json")
        w.add("Checkpoint Intent originale della tesi usato dalla pipeline (verificato, sola lettura)", "RIUSATO",
              [f.name], "par. 3.4.2", source=str(paths.intent_dir), origin=prov.DRIVE,
              note=f"SHA256 {report['sha256']}")
    thesis = T.TOPIC if phase == "05" else T.INTENT
    fig_name = "Fig. 4.1" if phase == "05" else "Fig. 4.2"
    reference = copy_reference(w, f"{key}_test", "Tab. 4.2")
    historical_text = "\n".join(p.read_text(encoding="utf-8") for p in reference if p.suffix == ".txt")
    matrix, labels, entry = None, None, None
    ref = reference_files(f"{key}_cm")
    if ref:
        entry, files = ref
        data = json.loads(files[0].read_text(encoding="utf-8"))
        matrix, labels = data["matrix"], data["labels"]
        pd.DataFrame(matrix, index=labels, columns=labels).to_csv(w.path(f"storico/confusion_matrix_{key}.csv"))
        fig = confusion_figure(matrix, labels, f"{key.capitalize()} classifier - STORICO (notebook originale, "
                                               "non ricalcolata)")
        f_png = w.save_fig(fig, f"storico/confusion_matrix_{key}.png")
        w.add(f"STORICO: confusion matrix salvata nell'output della cella {entry['cell']} ({fig_name})", "RIUSATO",
              [f"storico/{f_png.name}", f"storico/confusion_matrix_{key}.csv"], fig_name,
              source="results/notebook_originale", origin=prov.NOTEBOOK)
    done = None
    if verify_models:
        try:
            done = classifiers.verify(w, paths, key, matrix, historical_text)
        except di.InputError:
            raise
        except Exception as exc:
            w.add(f"Verifica del classificatore {key} sul test set", "MANCANTE",
                  note=f"errore: {type(exc).__name__}: {exc}")
    else:
        w.add("Ricalcolo sul test set (sola inferenza)", "PREDISPOSTO",
              note="disattivato: rilanciare con verify_models=True")
    if done is None and matrix is not None:
        summary, _ = metrics_from_cm(matrix, labels)
        for k in ("n", "correct", "accuracy", "macro_precision", "macro_recall", "macro_f1"):
            w.compare(k, thesis[k], summary[k], f"matrice storica, cella {entry['cell']}", origin=prov.NOTEBOOK,
                      decimals=None if k in ("n", "correct") else 4)
    return w.finish()


def export_05_topic(paths: Paths, verify_models: bool = True):
    return _classifier_phase(paths, "05", verify_models)


def export_06_intent(paths: Paths, verify_models: bool = True):
    return _classifier_phase(paths, "06", verify_models)


# ---------------------------------------------------------------------- 07 textual retrieval
def module_text(name):
    return (REPO_SRC / "operational" / f"{name}.py").read_text(encoding="utf-8")


def module_constant(module, name):
    """Value of a top-level constant of an operational module, read from its code."""
    import ast
    value = None
    for node in ast.parse(module_text(module)).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            value = ast.literal_eval(node.value)
    if value is None:
        raise RuntimeError(f"{name} non trovata in {module}.py")
    return value


def export_07_retrieval(paths: Paths, historical_keys=(), session=None, rerun: bool = True):
    import pandas as pd
    w = ResultsWriter(paths.results, "07")
    attach_run_log(w, paths)
    weights = module_constant("07_hybrid_retrieval", "FINAL_HYBRID_WEIGHTS")
    threshold = module_constant("07_hybrid_retrieval", "FINAL_HYBRID_THRESHOLD")
    for k, v in T.TEXT_WEIGHTS.items():
        w.compare(k, v, weights.get(k), "FINAL_HYBRID_WEIGHTS, modulo 07", origin=prov.CODICE)
    w.compare("soglia di selezione", T.TEXT_THRESHOLD, threshold, "FINAL_HYBRID_THRESHOLD, modulo 07",
              origin=prov.CODICE)
    f = w.save_json({"weights": weights, "threshold": threshold}, "configurazione_finale_retrieval.json")
    w.add("Configurazione finale del retrieval testuale", "GENERATO", [f.name], "par. 3.4.3",
          source="src/operational/07_hybrid_retrieval.py", origin=prov.CODICE)

    live = session if rerun else None
    try:
        calibration.verify(w, paths, live, historical_keys)
    except Exception as exc:
        w.add("Riesecuzione della calibrazione", "MANCANTE", note=f"errore: {type(exc).__name__}: {exc}")

    reviewed = calibration.reviewed_path(paths)
    if reviewed.is_file():
        years = pd.read_csv(reviewed, encoding="utf-8-sig")["target_years"].map(lambda v: len(json.loads(v)))
        w.compare("validazione: domande su un solo esercizio", T.VALIDATION_SET["single_year"],
                  int((years == 1).sum()), reviewed.name, origin=prov.SU_SALVATI)
        w.compare("validazione: domande di confronto", T.VALIDATION_SET["comparison"], int((years > 1).sum()),
                  reviewed.name, origin=prov.SU_SALVATI)

    # Tables 4.3 and 4.4: thesis cells 248-251 and 258 executed unchanged on the saved files
    ev = paths.evaluation
    needed = [ev / text_retrieval.QRELS, ev / text_retrieval.RANKING, ev / text_retrieval.SELECTION]
    missing = [p.name for p in needed if not p.exists()]
    if missing:
        w.add("Tabelle 4.3 e 4.4", "MANCANTE", note="file mancanti in TESI/evaluation: " + ", ".join(missing))
        return w.finish()
    for p, role in zip(needed, ("qrels del retrieval testuale", "ranking testuali salvati",
                                "selezione delle evidenze salvata")):
        w.input(p, role)
    try:
        saved = _tables_4_3_4_4(w, paths, w.folder, "valutazione_retrieval_testuale", prov.SU_SALVATI, "")
    except Exception as exc:
        w.add("Valutazione del retrieval testuale (celle 248-251, 258)", "MANCANTE",
              note=f"errore: {type(exc).__name__}: {exc}")
        return w.finish()
    routes = saved["qrels"]["expected_route"].value_counts()
    for route, n in T.TEXT_BENCHMARK.items():
        w.compare(f"domande del benchmark testuale {route} (Tab. 4.1)", n, int(routes.get(route, 0)),
                  text_retrieval.QRELS, origin=prov.SU_SALVATI)
    try:
        text_retrieval.independence(w, paths, saved["qrels"], calibration.reviewed_path(paths))
    except Exception as exc:
        w.add("Indipendenza del benchmark testuale", "MANCANTE", note=f"errore: {type(exc).__name__}: {exc}")
    reason = common.missing_stage(live, "07_hybrid_retrieval")
    if reason:
        w.add("Ranking testuali rigenerati con la pipeline attuale", "PREDISPOSTO", thesis_ref="Tab. 4.3-4.4",
              note=reason)
        return w.finish()
    try:
        _regenerated_text_retrieval(w, paths, live, saved)
    except Exception as exc:
        w.add("Rigenerazione dei ranking testuali", "MANCANTE", note=f"errore: {type(exc).__name__}: {exc}")
    return w.finish()


def _tables_4_3_4_4(w, paths, folder, log_name, origin, suffix, ranking=None, selection=None):
    """Thesis cells 248-251 and 258. With `ranking`/`selection`, they evaluate regenerated results."""
    import pandas as pd
    ns = {"__name__": "__thesis_eval__"}
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    with capture(w, f"{log_name}_output.txt", f"{log_name}_figura") as disp:
        ns["display"] = disp
        ns["RELOCATED_OUT"] = out
        run_thesis_cell(248, ns, paths.tesi, replacements={CELL_248_OUTPUT: "OUT = RELOCATED_OUT"})
        saved = {"qrels": ns["qrels"].copy(), "ranktext": ns["ranktext"].copy(), "selection": ns["selection"].copy()}
        if ranking is not None:
            ns["ranktext"] = ranking
        for c in (249, 250, 251):
            run_thesis_cell(c, ns, paths.tesi)
        q = ns["qrels"]
        source_selection = selection if selection is not None else ns["selection"]
        columns = ["pool_pages", "selected_pages"]
        if selection is not None or not set(columns).issubset(q.columns):
            if set(columns).issubset(source_selection.columns):
                ns["qrels"] = q.drop(columns=[c for c in columns if c in q.columns]).merge(
                    source_selection[["id"] + columns], on="id", how="left")
        run_thesis_cell(258, ns, paths.tesi)
    by_type = ns["df_text_retrieval_by_type"].reset_index() if "df_text_retrieval_by_type" in ns else None
    source = ("ranking rigenerati in questa sessione" if ranking is not None
              else "TESI/evaluation: ranking e selezione salvati, qrels confermati sul PDF")
    origins = origin if isinstance(origin, dict) else dict.fromkeys(("BM25", "Hybrid", "selection"), origin)
    _compare_table_4_3(w, ns.get("df_text_retrieval_summary"), by_type, origins, suffix, source)
    sel = ns.get("results")
    if isinstance(sel, pd.DataFrame):
        g = sel.groupby("expected_route")[["Pool Hit", "Selected Hit", "Complete Evidence"]].mean()
        for route, vals in T.TABLE_4_4.items():
            if route in g.index:
                for name, v in zip(["Pool Hit", "Selected Hit", "Complete Evidence"], vals):
                    w.compare(f"{name} {route}{suffix}", v, float(g.loc[route, name]), f"cella 258, {source}",
                              origin=origins["selection"], decimals=4)
    files = [str(p.relative_to(w.folder)) for p in sorted(out.glob("*_verified.csv"))]
    unconfirmed = [k for k, v in origins.items() if v == prov.RICOSTRUITO]
    w.add(f"Tabelle 4.3 e 4.4 calcolate dalle celle della tesi (248-251, 258){suffix}",
          "ATTENZIONE" if unconfirmed else "GENERATO", files + [f"{log_name}_output.txt"], "Tab. 4.3-4.4",
          source=source, origin=prov.RICOSTRUITO if unconfirmed else origins["Hybrid"],
          note=f"procedura non confermata per: {', '.join(unconfirmed)}" if unconfirmed else "")
    return saved


def _regenerated_text_retrieval(w, paths, session, saved):
    ranking, selection = text_retrieval.regenerate(session, saved["qrels"])
    w.save_df(ranking, "rigenerati/ranking_testuali_rigenerati.csv")
    w.save_df(selection, "rigenerati/selezione_rigenerata.csv")
    table = text_retrieval.agreement(saved["ranktext"], ranking, saved["selection"], selection)
    w.save_df(table, "rigenerati/confronto_con_i_file_salvati.csv")
    source = "pipeline di questa sessione (procedura di generazione ricostruita)"
    counts = {}
    for column, label in (("hybrid_top5_identico", "Top 5 Hybrid"), ("bm25_top5_identico", "Top 5 BM25"),
                          ("pool_pages_identico", "pool"), ("selected_pages_identico", "selezione finale")):
        if column in table.columns:
            counts[label] = int(table[column].sum())
            w.check(f"domande con {label} rigenerato identico a quello salvato (su {len(table)})", len(table),
                    counts[label], source, origin=prov.RICALCOLATO)

    def confirmed(*labels):
        """A row counts as reproduced only if the regenerated pages are the saved ones for every question."""
        same = all(counts.get(label) == len(table) for label in labels)
        return prov.RICALCOLATO if same else prov.RICOSTRUITO

    origins = {"BM25": confirmed("Top 5 BM25"), "Hybrid": confirmed("Top 5 Hybrid"),
               "selection": confirmed("pool", "selezione finale")}
    _tables_4_3_4_4(w, paths, w.folder / "rigenerati", "rigenerati_retrieval_testuale", origins,
                    " [ranking rigenerati]", ranking=ranking, selection=selection)
    complete = all(v == prov.RICALCOLATO for v in origins.values())
    w.add("Ranking e selezione testuali RIGENERATI e confrontati con i file salvati",
          "GENERATO" if complete else "ATTENZIONE",
          ["rigenerati/confronto_con_i_file_salvati.csv", "rigenerati/ranking_testuali_rigenerati.csv"],
          "Tab. 4.3-4.4", source=source, origin=prov.RICALCOLATO,
          note="identici: " + "; ".join(f"{k} {v}/{len(table)}" for k, v in counts.items())
               + ". La cella che ha creato i file salvati non è nel notebook originale")


def _compare_table_4_3(w, summary, by_type, origins, suffix="", source="cella 251"):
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
        return float(d[mcol].iloc[0])

    for (scope, retr), vals in T.TABLE_4_3.items():
        system = [k for k, v in sysmap.items() if v == retr][0]
        route = {"Overall": None, "Annual": "AT", "Comparison": "CT"}[scope]
        src = summary if route is None else by_type
        if src is None:
            continue
        for metric, i in names.items():
            obs = find(src, system, metric, route)
            w.compare(f"{metric} {scope} {retr}{suffix}", vals[i], obs, f"cella 251, {source}",
                      origin=origins[retr], decimals=4 if metric in ("Hit@5", "Complete Evidence@5") else 3)


# ---------------------------------------------------------------------- 08 generation
def export_08_generation(paths: Paths):
    w = ResultsWriter(paths.results, "08")
    attach_run_log(w, paths)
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
    }
    f = w.save_json(cfg, "configurazione_generatore.json")
    w.compare("modello generatore", T.QWEN_MODEL_ID, cfg["model_id"], "08_text_generation.py", origin=prov.CODICE)
    w.compare("quantizzazione", "nf4", cfg["bnb_4bit_quant_type"], "08_text_generation.py", origin=prov.CODICE)
    w.compare("limite contesto (caratteri)", T.CONTEXT_MAX_CHARS, cfg["context_max_chars"],
              "build_augmented_context", origin=prov.CODICE)
    w.compare("limite per passaggio (caratteri)", T.CONTEXT_MAX_CHARS_PER_DOC, cfg["context_max_chars_per_doc"],
              "build_augmented_context", origin=prov.CODICE)
    w.compare("repetition penalty 1.10 presente", True, "1.1" in cfg["repetition_penalty_values"] or
              "1.10" in cfg["repetition_penalty_values"], "codice", origin=prov.CODICE)
    w.compare("token massimi per le risposte comparative", T.GEN_MAX_TOKENS_COMPARISON,
              cfg["comparison_answer_tokens"], "COMPARISON_ANSWER_TOKENS (modulo 10)", origin=prov.CODICE)
    w.add("Configurazione del generatore Qwen", "GENERATO", [f.name], "par. 3.5",
          source="testo dei moduli 08 e 10", origin=prov.CODICE)
    w.add("Confronto preliminare Mistral 7B / Qwen (par. 3.5)", "PREDISPOSTO",
          note="osservazioni qualitative della tesi: nessuna metrica da riprodurre, non rieseguito")
    return w.finish()


# ---------------------------------------------------------------------- 09 visual retrieval
def visual_default_weights() -> dict:
    """Default weights of retrieve_visual_descriptions, the ones used by the operational calls."""
    import ast
    for node in ast.parse(module_text("09_visual_retrieval")).body:
        if isinstance(node, ast.FunctionDef) and node.name == "retrieve_visual_descriptions":
            defaults = node.args.defaults
            names = [a.arg for a in node.args.args][-len(defaults):]
            return {n.replace("_weight", ""): ast.literal_eval(d) for n, d in zip(names, defaults)
                    if n.endswith("_weight")}
    raise RuntimeError("retrieve_visual_descriptions non trovata")


def export_09_visual(paths: Paths, historical_keys=(), session=None, rerun: bool = True):
    import pandas as pd
    w = ResultsWriter(paths.results, "09")
    attach_run_log(w, paths)
    try:
        visual_kb.verify(w, paths)
    except Exception as exc:
        w.add("Conteggi dello screening e della Visual KB", "MANCANTE", note=f"errore: {type(exc).__name__}: {exc}")
    tmap = paths.visual / "table_localization_map_final.csv"
    if tmap.exists():
        w.input(tmap, "mappa delle tabelle localizzate")
        dt = pd.read_csv(tmap)
        w.save_df(dt, "table_localization_map_final.csv", "Mappa delle tabelle localizzate")
        w.add("Localizzazione delle tabelle (mappa salvata, non rieseguita)", "RIUSATO",
              ["table_localization_map_final.csv"], "par. 3.6.2", source=str(tmap), origin=prov.DRIVE,
              note=f"{len(dt)} righe")
    weights = visual_default_weights()
    for k, v in T.VISUAL_WEIGHTS.items():
        w.compare(f"peso visuale {k}", v, weights.get(k), "default di retrieve_visual_descriptions",
                  origin=prov.CODICE)
    for key in historical_keys:
        copy_reference(w, key, "par. 3.6")

    # Table 4.5: saved rankings on the PDF-confirmed ground truth, then regenerated rankings
    context = None
    try:
        context = visual.evaluate_saved(w, paths.evaluation)
        if context is not None:
            table = pd.read_csv(w.path("tabella_4_5.csv")).set_index("Query type")
            visual.plot(w, table, "Visual retrieval (saved rankings, PDF-confirmed qrels)", "figura_tabella_4_5.png")
            w.add("Grafico della Tabella 4.5", "GENERATO", ["figura_tabella_4_5.png"], "Tab. 4.5",
                  origin=prov.SU_SALVATI)
    except Exception as exc:
        w.add("Tabella 4.5", "MANCANTE", note=f"errore: {type(exc).__name__}: {exc}")
    try:
        visual.rerun(w, paths, session if rerun else None, context)
    except Exception as exc:
        w.add("Rigenerazione dei ranking visuali", "MANCANTE", note=f"errore: {type(exc).__name__}: {exc}")
    return w.finish()


# ---------------------------------------------------------------------- 10 routing
ROUTING_COMPONENTS = ["agent_planner", "agentic_financial_assistant", "comparison_agent", "comparison_target_years",
                      "comparison_output_mode", "comparison_collect_evidence", "comparison_dual_read",
                      "comparison_structured_read", "comparison_visual_evidence"]


def _routing_metrics(w, paths, results, suffix, origin, source, prefix):
    """Thesis cell 245 (metrics, confusion matrix) on a table of predictions."""
    ns = {"__name__": "__thesis_eval__"}
    with capture(w, f"{prefix}_output.txt", f"{prefix}_figura") as disp:
        ns["display"] = disp
        run_thesis_cell(242, ns, paths.tesi)
        ns["df_routing_results"] = results
        run_thesis_cell(245, ns, paths.tesi)
    met = ns["df_routing_metrics"].iloc[0]
    w.save_df(ns["df_routing_metrics"].round(4), f"{prefix}_metriche.csv", f"Routing - metriche{suffix}")
    w.save_df(ns["df_routing_per_route"].round(4).reset_index(), f"{prefix}_per_percorso.csv",
              f"Routing - per percorso{suffix}")
    errors = results[~results["correct"].astype(bool)]
    w.save_df(errors[[c for c in ("id", "question", "expected_route", "predicted_route", "primary_intent",
                                  "target_years", "comparison_years", "visual_mode") if c in errors.columns]],
              f"{prefix}_errori.csv", f"Routing - errori{suffix}")
    for k, col in [("n", "Questions"), ("correct", "Correct"), ("accuracy", "Accuracy"),
                   ("macro_precision", "Precision Macro"), ("macro_recall", "Recall Macro"), ("macro_f1", "F1 Macro")]:
        integer = k in ("n", "correct")
        w.compare(k + suffix, T.ROUTING[k], int(met[col]) if integer else float(met[col]), f"cella 245, {source}",
                  origin=origin, decimals=None if integer else 4)
    for route, v in T.ROUTING_CORRECT_PER_ROUTE.items():
        w.compare(f"corrette {route}{suffix}", v, int(ns["df_routing_per_route"].loc[route, "Correct"]),
                  f"cella 245, {source}", origin=origin)
    routing.compare_error_breakdown(w, results, source, origin, suffix)
    w.add(f"Routing: metriche, confusion matrix (Fig. 4.3), errori{suffix}", "GENERATO",
          [f"{prefix}_metriche.csv", f"{prefix}_per_percorso.csv", f"{prefix}_errori.csv",
           f"{prefix}_figura_01.png", f"{prefix}_output.txt"], "Tab. 4.2, Fig. 4.3", source=source, origin=origin)


def export_10_routing(paths: Paths, session=None, rerun: bool = True):
    import hashlib
    import pandas as pd
    w = ResultsWriter(paths.results, "10")
    attach_run_log(w, paths)
    live = session if rerun else None
    reason = common.missing_stage(live, "10_agent_orchestration")
    if reason is None:
        rows = [{"componente": c, "definito_in_questa_sessione": callable(live.get(c))} for c in ROUTING_COMPONENTS]
        w.save_df(pd.DataFrame(rows), "componenti_agentici_definiti.csv", "Componenti dell'orchestrazione")
        w.compare("componenti dell'orchestrazione definiti nella sessione", None,
                  sum(r["definito_in_questa_sessione"] for r in rows), "namespace della sessione",
                  origin=prov.RICALCOLATO)
        w.add("Componenti dell'orchestrazione presenti nella sessione", "GENERATO",
              ["componenti_agentici_definiti.csv"], "par. 3.7-3.8", origin=prov.RICALCOLATO)

    bench = paths.tesi / "routing_benchmark_120_verifica_bilanci.csv"
    preds = paths.evaluation / "routing_predictions_provisional.csv"
    if not bench.exists():
        w.add("Valutazione del routing (Tab. 4.2, Fig. 4.3)", "MANCANTE", note=f"manca {bench}")
        return w.finish()
    w.input(bench, "benchmark di routing (120 domande)")
    benchmark = pd.read_csv(bench, encoding="utf-8-sig")
    for col in ["id", "expected_route", "question"]:
        benchmark[col] = benchmark[col].fillna("").astype(str).str.strip()
    w.compare("domande del benchmark di routing", T.ROUTING["n"], int(len(benchmark)), bench.name,
              origin=prov.SU_SALVATI)
    for route in ("AT", "AV", "CT", "CV"):
        w.compare(f"domande del benchmark di routing {route} (Tab. 4.1)", 30,
                  int((benchmark["expected_route"] == route).sum()), bench.name, origin=prov.SU_SALVATI)

    saved = None
    if preds.exists():
        try:
            w.input(preds, "predizioni di routing salvate")

            def case_hash(row):  # same hash as original cell 242
                payload = json.dumps({"id": row["id"], "question": row["question"],
                                      "expected_route": row["expected_route"]}, ensure_ascii=False, sort_keys=True)
                return hashlib.sha256(payload.encode("utf-8")).hexdigest()
            hashes = {r["id"]: case_hash(r) for _, r in benchmark.iterrows()}
            prev = pd.read_csv(preds)
            prev["id"] = prev["id"].astype(str)
            bad = [r["id"] for _, r in prev.iterrows() if hashes.get(r["id"]) != r["case_hash"]]
            if bad or set(prev["id"]) != set(benchmark["id"]):
                raise ValueError(f"predizioni salvate non allineate al benchmark ({len(bad)} hash diversi)")
            saved = prev.set_index("id").loc[benchmark["id"]].reset_index()
            saved["correct"] = saved["expected_route"] == saved["predicted_route"]
            _routing_metrics(w, paths, saved, "", prov.SU_SALVATI, f"predizioni salvate {preds.name}", "routing_salvato")
        except Exception as exc:
            w.add("Routing dalle predizioni salvate", "MANCANTE", note=f"errore: {type(exc).__name__}: {exc}")
    else:
        w.add("Routing dalle predizioni salvate", "MANCANTE", note=f"manca {preds}")

    if reason:
        w.add("Routing RIESEGUITO sulle 120 domande", "PREDISPOSTO", thesis_ref="Tab. 4.2, Fig. 4.3", note=reason)
        return w.finish()
    try:
        results = routing.predict(live, benchmark)
        w.save_df(results, "routing_rieseguito_predizioni_120.csv")
        _routing_metrics(w, paths, results, " [routing rieseguito]", prov.RICALCOLATO,
                         "planner di questa sessione (funzione della cella 242)", "routing_rieseguito")
        if saved is not None:
            table = routing.compare_predictions(saved, results)
            w.save_df(table, "routing_rieseguito_contro_salvato.csv")
            same = int(table["stesso_percorso"].sum())
            w.check("domande con lo stesso percorso delle predizioni salvate (su 120)", 120, same,
                    "planner di questa sessione", origin=prov.RICALCOLATO)
            w.add("Confronto tra routing rieseguito e predizioni salvate", "GENERATO" if same == 120 else "ATTENZIONE",
                  ["routing_rieseguito_contro_salvato.csv"], "Tab. 4.2", origin=prov.RICALCOLATO,
                  note=f"stesso percorso per {same} domande su 120")
    except Exception as exc:
        w.add("Routing rieseguito", "MANCANTE", note=f"errore: {type(exc).__name__}: {exc}")
    return w.finish()


# ---------------------------------------------------------------------- 11 end-to-end
# Working columns of the benchmark files on Drive that are not part of the final
# 30-question benchmark: they are left out of the presented tables. The files on
# Drive are never changed; the presented copies are views of them.
EXPERIMENTAL_COLUMNS = ("source_case",)
# words that a presented table must not contain (traces of earlier benchmark versions)
EXPERIMENTAL_MARKERS = re.compile(r"e2e_original|new_test_\d*|sostituz|riformul", re.I)
# where copies kept only for traceability go, apart from the phase folders
TRACEABILITY_DIR = "_tracciabilita"


def definitive_benchmark_view(df):
    """(table without the working columns, other columns that still contain a marker).

    A column that is not known but contains a marker is NOT dropped: it is reported, so
    that nothing is hidden by a guess.
    """
    clean = df.drop(columns=[c for c in EXPERIMENTAL_COLUMNS if c in df.columns])
    flagged = [c for c in clean.columns
               if clean[c].astype(str).str.contains(EXPERIMENTAL_MARKERS, na=False).any()]
    return clean, flagged


def _present_benchmark_table(w, source, filename, title):
    """Copy a CSV of the thesis benchmark into the phase folder without the working columns."""
    import pandas as pd
    clean, flagged = definitive_benchmark_view(pd.read_csv(source, encoding="utf-8-sig"))
    w.save_df(clean, filename, title)
    if flagged:
        w.add(f"{filename}: colonne da controllare", "ATTENZIONE", [filename], "Tab. 4.6", source=str(source),
              origin=prov.DRIVE, note=f"colonne non riconosciute con riferimenti di lavorazione: {flagged}")
    return filename


def _keep_for_traceability(paths: Paths, source: Path):
    """Copy a Drive file that is not part of the presented results into _tracciabilita/11_end_to_end."""
    folder = paths.results / TRACEABILITY_DIR / "11_end_to_end"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, folder / source.name)
    return folder / source.name


def export_11_end_to_end(paths: Paths):
    import matplotlib.pyplot as plt
    import pandas as pd
    w = ResultsWriter(paths.results, "11")
    ev = paths.evaluation
    v3 = ev / "e2e_thesis_corrected_v3"
    metrics = ["correctness", "faithfulness", "completeness", "citation_quality"]
    scores_file = v3 / "judge_scores_30_v3.csv"
    if scores_file.exists():
        w.input(scores_file, "punteggi Gemini salvati della tesi")
        df = pd.read_csv(scores_file, encoding="utf-8-sig")
        _check_judgment_chain(w, paths, v3, df, metrics)
        route_col = "route" if "route" in df.columns else "expected_route"
        for c in metrics:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        _present_benchmark_table(w, scores_file, "punteggi_gemini_30.csv", "Punteggi Gemini delle 30 domande")
        for extra, name, title in (("judge_summary_v3.csv", "riepilogo_giudice_30.csv", "Riepilogo del giudice"),
                                   ("benchmark_30_v3.csv", "benchmark_30.csv", "Benchmark delle 30 domande")):
            if (v3 / extra).exists():
                w.input(v3 / extra, title)
                _present_benchmark_table(w, v3 / extra, name, title)
        if (v3 / "provenance_30_v3.csv").exists():
            # history of how the benchmark was put together: kept apart, with its fingerprint
            w.input(v3 / "provenance_30_v3.csv", "storia del benchmark (solo tracciabilità)")
            _keep_for_traceability(paths, v3 / "provenance_30_v3.csv")
        summary = df.groupby(route_col)[metrics].agg(["mean", "count"]).round(2)
        summary.to_csv(w.path("tabella_4_6_medie_per_categoria.csv"))
        w.tables.append(("Tabella 4.6 - medie per categoria", w.path("tabella_4_6_medie_per_categoria.csv")))
        for route, vals in T.TABLE_4_6.items():
            if route not in summary.index:
                continue
            for m, v in zip(metrics, vals):
                obs = summary.loc[route, (m, "mean")]
                w.compare(f"{m} {route}", "N/A" if v is None else v,
                          "N/A" if pd.isna(obs) else float(df[df[route_col] == route][m].mean()),
                          "judge_scores_30_v3.csv (giudizi non rieseguiti)", origin=prov.SU_SALVATI, decimals=2)
            w.compare(f"faithfulness disponibili {route}", T.FAITHFULNESS_AVAILABLE[route],
                      int(summary.loc[route, ("faithfulness", "count")]), "judge_scores_30_v3.csv",
                      origin=prov.SU_SALVATI)
        w.compare("faithfulness disponibili in totale", T.FAITHFULNESS_TOTAL, int(df["faithfulness"].count()),
                  "judge_scores_30_v3.csv", origin=prov.SU_SALVATI)
        composition = df[route_col].value_counts()
        for route, n in T.E2E_COMPOSITION.items():
            w.compare(f"domande end-to-end {route}", n, int(composition.get(route, 0)), "judge_scores_30_v3.csv",
                      origin=prov.SU_SALVATI)
        means = df.groupby(route_col)[metrics].mean().reindex(["AT", "AV", "CT", "CV"])
        fig, ax = plt.subplots(figsize=(10, 5))
        means.plot(kind="bar", ax=ax, rot=0)
        ax.set_ylim(0, 5.5)
        ax.set_ylabel("Mean score (1-5)")
        ax.set_title("LLM-as-a-Judge (Gemini) - mean scores by query category")
        w.save_fig(fig, "punteggi_medi_per_categoria.png")
        w.add("Tabella 4.6 - medie ricalcolate sui punteggi Gemini salvati del benchmark della tesi", "GENERATO",
              ["tabella_4_6_medie_per_categoria.csv", "punteggi_medi_per_categoria.png", "punteggi_gemini_30.csv"],
              "Tab. 4.6", source=str(scores_file), origin=prov.SU_SALVATI,
              note="risposte di Qwen e giudizi di Gemini NON rigenerati")
    else:
        w.add("Tabella 4.6 - punteggi Gemini", "MANCANTE",
              note=f"{scores_file} non trovato (prodotto dalla cella 4.5.I del notebook originale)")

    # manual audit: the only source is the thesis text (section 4.5.3, Table 4.7)
    audit = pd.DataFrame([{"route": r, "PASS": p, "WARNING": wn, "FAIL": f} for r, (p, wn, f) in T.AUDIT_COUNTS.items()])
    w.save_df(audit, "audit_manuale_conteggi_tesi.csv", "Audit manuale per categoria (tesi)")
    w.save_df(pd.DataFrame(T.AUDIT_CASES, columns=["case", "outcome", "rationale"]), "tabella_4_7_audit_tesi.csv",
              "Tabella 4.7 (tesi)")
    cases = pd.DataFrame(T.AUDIT_CASES, columns=["case", "outcome", "rationale"])
    totals = audit[["PASS", "WARNING", "FAIL"]].sum()
    for outcome, value in T.AUDIT_TOTALS.items():
        w.compare(f"audit manuale: {outcome} totali", value, int(totals[outcome]),
                  "conteggi per categoria trascritti dal testo della tesi", origin=prov.TESI)
    listed = cases.assign(route=cases["case"].str[:2]).groupby(["route", "outcome"]).size()
    coherent = all(int(listed.get((r, o), 0)) == int(audit.set_index("route").loc[r, o])
                   for r in T.AUDIT_COUNTS for o in ("WARNING", "FAIL"))
    w.check("Tab. 4.7 e conteggi per categoria coerenti tra loro", True, bool(coherent), "testo della tesi",
            origin=prov.TESI)
    pct = audit.set_index("route")[["PASS", "WARNING", "FAIL"]]
    pct = pct.div(pct.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(9, 5))
    pct.plot(kind="bar", stacked=True, ax=ax, rot=0, color=["#2e7d32", "#f9a825", "#c62828"])
    ax.set_ylabel("% of responses")
    ax.set_title("Manual audit outcomes by query category")
    w.save_fig(fig, "figura_4_4_audit_manuale.png")
    w.add("Audit manuale PASS/WARNING/FAIL (Fig. 4.4, Tab. 4.7): grafico ridisegnato da numeri trascritti",
          "ATTENZIONE",
          ["audit_manuale_conteggi_tesi.csv", "tabella_4_7_audit_tesi.csv", "figura_4_4_audit_manuale.png"],
          "Fig. 4.4, Tab. 4.7", source="testo della tesi (par. 4.5.3)", origin=prov.TESI,
          note="NON riproducibile: l'audit non è salvato in alcun file; serve il registro dei 30 giudizi manuali")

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
        w.input(show, "casi di studio salvati (4.5.4)")
        w.add("Casi di studio 4.5.4 (risposte e immagini salvate, non rieseguite)", "RIUSATO",
              ["casi_studio_4_5_4.csv"] + imgs, "par. 4.5.4", source=str(show), origin=prov.DRIVE)
    else:
        w.add("Casi di studio 4.5.4", "MANCANTE", note=f"{show} non trovato")
    w.add("Test LLM-as-a-Judge (generazione Qwen + giudizio Gemini)", "PREDISPOSTO",
          note="celle nel notebook, sezione 'Valutazione end-to-end': non eseguite")
    return w.finish()


def _check_judgment_chain(w, paths, v3, scores, metrics):
    """Do the scores come from the saved judgments, and which judgments are they? (original cell 287)"""
    import pandas as pd
    judgments = v3 / "judgments_30_v3.jsonl"
    responses = v3 / "responses_30_v3.jsonl"
    if not judgments.exists():
        w.add("Punteggi contro i giudizi grezzi", "MANCANTE", note=f"{judgments} non trovato")
        return
    w.input(judgments, "giudizi Gemini grezzi della tesi")
    records = {str(r["id"]): r for r in (json.loads(line) for line in
                                         judgments.read_text(encoding="utf-8").splitlines() if line.strip())}
    different = 0
    for _, row in scores.iterrows():
        saved = (records.get(str(row["id"])) or {}).get("scores") or {}
        for m in metrics:
            old, new = saved.get(m), row[m]
            if (old is None) != bool(pd.isna(new)) or (old is not None and float(old) != float(new)):
                different += 1
    w.check("punteggi della tabella diversi dai giudizi grezzi (su 120)", 0,
            different if len(records) == 30 else None, "judgments_30_v3.jsonl contro judge_scores_30_v3.csv",
            origin=prov.SU_SALVATI)
    models = sorted({str(r.get("model")) for r in records.values()})
    versions = sorted({str(r.get("judge_version")) for r in records.values()})
    w.compare("modello giudice", T.JUDGE_MODEL, ", ".join(models), "judgments_30_v3.jsonl", origin=prov.DRIVE)
    w.compare("versione della rubrica", T.JUDGE_VERSION, ", ".join(versions), "judgments_30_v3.jsonl",
              origin=prov.DRIVE)
    origins = pd.Series([r.get("judgment_origin", "non indicata") for r in records.values()]).value_counts()
    if responses.exists():
        w.input(responses, "risposte di Qwen giudicate della tesi")
    # The labels of judgment_origin describe how the benchmark was put together: they are kept
    # apart, for traceability, and are not part of the presented results.
    folder = paths.results / TRACEABILITY_DIR / "11_end_to_end"
    folder.mkdir(parents=True, exist_ok=True)
    origins.rename("giudizi").reset_index().rename(columns={"index": "origine"}).to_csv(
        folder / "provenienza_dei_giudizi.csv", index=False, encoding="utf-8")
    w.add("Generazione dei giudizi salvati non ricostruibile per una parte (cella originale 287)", "ATTENZIONE",
          [], "Tab. 4.6", origin=prov.DRIVE,
          note=("25 dei 30 giudizi salvati sono stati importati da un pacchetto caricato a mano "
                "(tesi_e2e_v3_import_package.zip): la loro generazione non è ricostruibile dal notebook. "
                f"Dettaglio per la tracciabilità in {TRACEABILITY_DIR}/11_end_to_end/"))


# ---------------------------------------------------------------------- 12 latency
def export_12_latency(paths: Paths):
    w = ResultsWriter(paths.results, "12")
    try:
        latency.verify(w, paths)
    except Exception as exc:
        w.add("Tabelle 5.1 e 5.2", "MANCANTE", note=f"errore: {type(exc).__name__}: {exc}")
    return w.finish()
