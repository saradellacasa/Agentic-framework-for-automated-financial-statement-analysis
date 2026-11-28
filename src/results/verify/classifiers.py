"""Topic and Intent classifiers: metrics recomputed on the test sets, inference only.

The dataset preparation and the tokenisation are the pipeline's own code (the
blocks of modules 05 and 06 that come from the original cells). The model is the
ORIGINAL thesis checkpoint; nothing is trained and the checkpoint is not written
(its SHA256 is compared before and after).
"""
from __future__ import annotations

import contextlib
import io
import json
import re
from pathlib import Path

from ... import drive_inputs as di
from .. import provenance as prov
from .. import thesis_reference as T
from . import common

SETTINGS = {
    "topic": {"module": "05_topic_classifier", "file": "topic_classifier.csv", "known": "topic_dataset",
              "thesis": T.TOPIC, "errors": T.TOPIC_ERRORS, "split": T.TOPIC_SPLIT, "figure": "Fig. 4.1"},
    "intent": {"module": "06_intent_classifier", "file": "intent_classifier.csv", "known": "intent_dataset",
               "thesis": T.INTENT, "errors": T.INTENT_ERRORS, "split": T.INTENT_SPLIT, "figure": "Fig. 4.2"},
}
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.txt", "spm.model")


def dataset_path(paths, key):
    """The dataset the pipeline used in this runtime, otherwise the copy kept on Drive."""
    name = SETTINGS[key]["file"]
    for p in (paths.project / "data" / "datasets" / name, paths.inputs / "datasets" / name):
        if p.is_file():
            return p
    return None


def checkpoint_dir(paths, key) -> Path:
    return Path(paths.topic_original_dir if key == "topic" else paths.intent_dir)


def prepare_splits(paths, key, dataset, tokenizer_dir=None) -> dict:
    """Run the pipeline's own preparation code; return splits, tokenised test set and labels."""
    import pandas as pd
    namespace = {"pd": pd, "display": lambda *a, **k: None, "Path": Path}
    with contextlib.redirect_stdout(io.StringIO()):
        if key == "topic":
            from datasets import Dataset
            from transformers import AutoTokenizer
            namespace.update({"Dataset": Dataset, "AutoTokenizer": AutoTokenizer, "classifier_dataset_path": str(dataset),
                              "model_checkpoint": "osiria/deberta-base-italian", "TOPIC_TOKENIZER_DIR": tokenizer_dir})
            common.run_module_cells("05_topic_classifier", [57, 58], namespace)
            common.run_module_cells("05_topic_classifier", [59, 60], namespace)
            # cell 62: only its tokenizer and tokenisation function, applied to the test set
            common.definitions_from(common.module_segments("05_topic_classifier")[62],
                                    ["tokenizer", "tokenize_function"], namespace, "05_topic_classifier.py (cella 62)")
            namespace["tokenized_test"] = namespace["test_dataset"].map(
                namespace["tokenize_function"], batched=True, remove_columns=["text"], load_from_cache_file=False)
            labels = [n for n, _ in sorted(namespace["label_map"].items(), key=lambda x: x[1])]
            return {"train": namespace["train_df"], "validation": namespace["eval_df"], "test": namespace["test_df"],
                    "tokens": namespace["tokenized_test"], "labels": labels, "all": namespace["df"]}
        from datasets import Dataset
        from transformers import AutoTokenizer
        namespace.update({"Dataset": Dataset, "AutoTokenizer": AutoTokenizer, "intent_classifier_dataset_path": str(dataset),
                          "INTENT_MODEL_DIR": Path(tokenizer_dir)})
        common.run_module_cells("06_intent_classifier", [82, 83], namespace)
        labels = [n for n, _ in sorted(namespace["INTENT_LABEL_MAP"].items(), key=lambda x: x[1])]
        return {"train": namespace["intent_train_df"], "validation": namespace["intent_eval_df"],
                "test": namespace["intent_test_df"], "tokens": namespace["intent_test_tokenized"], "labels": labels,
                "all": namespace["intent_df"]}


def infer(model_dir, tokens, n_labels, batch=32):
    """Pure inference. Stops if any weight of the model is not in the checkpoint."""
    import numpy as np
    import torch
    from transformers import AutoModelForSequenceClassification
    model, info = AutoModelForSequenceClassification.from_pretrained(str(model_dir), local_files_only=True,
                                                                     output_loading_info=True)
    problems = {k: sorted(map(str, info.get(k) or [])) for k in
                ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")}
    if any(problems.values()):
        raise RuntimeError(f"Pesi non corrispondenti nel checkpoint {model_dir}: "
                           f"{ {k: v[:5] for k, v in problems.items() if v} }")
    if model.config.num_labels != n_labels:
        raise RuntimeError(f"{model.config.num_labels} classi nel checkpoint, attese {n_labels}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    columns = [c for c in ("input_ids", "attention_mask", "token_type_ids") if c in tokens.column_names]
    logits = []
    with torch.inference_mode():
        for start in range(0, len(tokens), batch):
            chunk = tokens[start:start + batch]
            enc = {c: torch.tensor(chunk[c], device=device) for c in columns}
            logits.append(model(**enc).logits.float().cpu().numpy())
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(logits)


def scores(y_true, y_pred, labels) -> dict:
    """The same sklearn definitions as the original cells 69/70, 87 and 235."""
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    ids = list(range(len(labels)))
    kw = {"labels": ids, "average": "macro", "zero_division": 0}
    return {"n": int(len(y_true)), "correct": int((y_true == y_pred).sum()),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_precision": float(precision_score(y_true, y_pred, **kw)),
            "macro_recall": float(recall_score(y_true, y_pred, **kw)),
            "macro_f1": float(f1_score(y_true, y_pred, **kw)),
            "weighted_f1": float(f1_score(y_true, y_pred, labels=ids, average="weighted", zero_division=0))}


def historical_report(text: str, labels) -> dict:
    """{label: (precision, recall, f1, support, printed decimals)} from a saved classification report."""
    out = {}
    for line in text.splitlines():
        m = re.match(r"\s*([A-Za-z_]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s*$", line)
        if m and m.group(1) in labels:
            out[m.group(1)] = (float(m.group(2)), float(m.group(3)), float(m.group(4)), int(m.group(5)),
                               len(m.group(2).split(".")[1]))
    return out


def check_datasets(w, paths, key, splits):
    """Table 4.1 composition and independence of the three splits (original cell 237)."""
    import pandas as pd
    spec = SETTINGS[key]
    ns = {"pd": pd, "re": re}
    common.cell_definitions(237, ["normalize_eval_question", "check_classifier_split_independence"], ns)
    frames = {name: splits[name] for name in ("train", "validation", "test")}
    with contextlib.redirect_stdout(io.StringIO()):
        overlaps = pd.DataFrame(ns["check_classifier_split_independence"](
            key, frames["train"], frames["validation"], frames["test"]))
    duplicates = pd.DataFrame([{"split": name, "domande_duplicate": int(
        df["text"].map(ns["normalize_eval_question"]).duplicated().sum())} for name, df in frames.items()])
    f1 = w.save_df(overlaps, "indipendenza_split.csv", "Domande in comune tra gli split")
    f2 = w.save_df(duplicates, "duplicati_nello_split.csv", "Duplicati dentro ogni split")
    total = sum(len(df) for df in frames.values())
    w.compare("domande nel dataset", spec["split"]["total"], total, "dataset", origin=prov.RICALCOLATO)
    for name in ("train", "validation", "test"):
        w.compare(f"domande {name}", spec["split"][name], len(frames[name]), "dataset", origin=prov.RICALCOLATO)
    counts = frames["test"]["label"].value_counts()
    w.compare("domande di test per categoria (minimo e massimo)", f"{spec['split']['per_class_test']}-"
              f"{spec['split']['per_class_test']}", f"{counts.min()}-{counts.max()}", "dataset",
              origin=prov.RICALCOLATO)
    w.compare("domande identiche tra train, validation e test", 0, int(overlaps["Overlapping Questions"].sum()),
              "funzione della cella originale 237", origin=prov.RICALCOLATO)
    w.add("Composizione e indipendenza degli split del dataset (Tab. 4.1, par. 4.2)", "GENERATO",
          [f1.name, f2.name], "Tab. 4.1", origin=prov.RICALCOLATO,
          note="controllo di sola corrispondenza esatta: non esclude parafrasi")


def verify(w, paths, key, historical_matrix=None, historical_text="") -> dict | None:
    """Recompute accuracy, F1, report and confusion matrix. Returns the metrics, or None with the reason."""
    import numpy as np
    import pandas as pd
    from sklearn.metrics import classification_report, confusion_matrix
    spec = SETTINGS[key]
    dataset = dataset_path(paths, key)
    if dataset is None:
        w.add(f"Verifica del classificatore {key} sul test set", "MANCANTE",
              note=f"dataset {spec['file']} non trovato in data/datasets né in TESI FINAL/inputs/datasets")
        return None
    w.input(dataset, f"dataset {key}", spec["known"])
    model_dir = checkpoint_dir(paths, key)
    weights = model_dir / "model.safetensors"
    has_tokenizer = any((model_dir / f).is_file() for f in TOKENIZER_FILES)
    tokenizer_dir = model_dir if has_tokenizer else None
    splits = None
    if key == "topic" or has_tokenizer:
        splits = prepare_splits(paths, key, dataset, tokenizer_dir)
        check_datasets(w, paths, key, splits)
    if not weights.is_file() or not (model_dir / "config.json").is_file() or splits is None:
        w.add(f"Verifica del classificatore {key} sul test set", "MANCANTE",
              note=f"checkpoint originale incompleto o assente: {model_dir}")
        return None
    if key == "intent":
        di.check_intent_checkpoint(model_dir)
    before = w.input(weights, f"checkpoint originale {key}")["sha256"]
    for name in ("config.json", "labels.json", "tokenizer.json", "tokenizer_config.json"):
        if (model_dir / name).is_file():
            w.input(model_dir / name, f"checkpoint originale {key}: {name}")
    labels, test = splits["labels"], splits["test"].reset_index(drop=True)
    logits = infer(model_dir, splits["tokens"], len(labels))
    after = prov.sha256_file(weights)
    if after != before:
        raise RuntimeError(f"Il checkpoint {weights} è cambiato durante la verifica")
    y_true = test["label"].to_numpy().astype(int)
    y_pred = logits.argmax(-1)
    shifted = logits - logits.max(axis=1, keepdims=True)
    probabilities = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)

    predictions = pd.DataFrame({"question": test["text"], "vero": [labels[i] for i in y_true],
                                "predetto": [labels[i] for i in y_pred],
                                "confidenza": probabilities.max(axis=1).round(6)})
    predictions["corretto"] = predictions["vero"] == predictions["predetto"]
    w.save_df(predictions, "predizioni_test_set.csv")
    summary = scores(y_true, y_pred, labels)
    w.save_df(pd.DataFrame([summary]).round(4), "metriche_ricalcolate.csv", "Metriche ricalcolate sul test set")
    report_text = classification_report(y_true, y_pred, labels=list(range(len(labels))), target_names=labels,
                                        digits=4, zero_division=0)
    w.save_text(report_text, "classification_report_ricalcolato.txt")
    report = classification_report(y_true, y_pred, labels=list(range(len(labels))), target_names=labels,
                                   output_dict=True, zero_division=0)
    w.save_df(pd.DataFrame(report).T.round(4).reset_index().rename(columns={"index": "classe"}),
              "classification_report_ricalcolato.csv", "Classification report ricalcolato")
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(w.path("confusion_matrix_ricalcolata.csv"))
    from ..phases_05_11 import confusion_figure
    w.save_fig(confusion_figure(cm, labels, f"{key.capitalize()} classifier - test set (ricalcolata, "
                                f"checkpoint {before[:12]})"), "confusion_matrix_ricalcolata.png")

    source = f"inferenza sul test set, checkpoint originale SHA256 {before[:16]}"
    for k in ("n", "correct", "accuracy", "macro_precision", "macro_recall", "macro_f1"):
        w.compare(k, spec["thesis"][k], summary[k], source, origin=prov.RICALCOLATO,
                  decimals=None if k in ("n", "correct") else 4)
    errors = {}
    for i, j in zip(*np.nonzero(cm)):
        if i != j:
            errors[(labels[i], labels[j])] = int(cm[i, j])
    for pair in sorted(set(errors) | set(spec["errors"])):
        w.compare(f"errori {pair[0]} -> {pair[1]}", spec["errors"].get(pair, 0), errors.get(pair, 0), source,
                  origin=prov.RICALCOLATO)

    if historical_matrix is not None:
        old = np.array(historical_matrix)
        different = int((old != cm).sum()) if old.shape == cm.shape else None
        pd.DataFrame(cm - old, index=labels, columns=labels).to_csv(
            w.path("differenza_con_matrice_storica.csv"))
        w.check("celle diverse dalla confusion matrix salvata nel notebook originale", 0, different, source,
                origin=prov.RICALCOLATO)
    saved = historical_report(historical_text, labels)
    if saved:
        rows = []
        for label, (p, r, f, support, printed) in saved.items():
            new = report[label]
            for metric, old_value, new_value in (("precision", p, new["precision"]), ("recall", r, new["recall"]),
                                                 ("f1", f, new["f1-score"]), ("support", support, new["support"])):
                rows.append({"classe": label, "metrica": metric, "storico": old_value,
                             "ricalcolato": round(float(new_value), 4),
                             "uguale": prov.values_match(old_value, float(new_value),
                                                         decimals=0 if metric == "support" else printed)})
        table = pd.DataFrame(rows)
        w.save_df(table, "confronto_report_con_notebook_originale.csv")
        w.check("valori del classification report diversi da quelli del notebook originale", 0,
                int((~table["uguale"]).sum()), source, origin=prov.RICALCOLATO)
    w.add(f"Classificatore {key}: accuracy, F1, classification report e confusion matrix ricalcolati "
          f"({summary['n']} domande, sola inferenza, {spec['figure']})", "GENERATO",
          ["metriche_ricalcolate.csv", "classification_report_ricalcolato.txt",
           "confusion_matrix_ricalcolata.png", "confusion_matrix_ricalcolata.csv", "predizioni_test_set.csv"],
          "Tab. 4.2", source=str(model_dir), origin=prov.RICALCOLATO,
          note=f"checkpoint SHA256 {before}; file invariato dopo l'inferenza")
    return summary
