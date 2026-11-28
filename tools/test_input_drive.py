"""Test of the checks on the two Drive inputs (corrected segmentation, original Intent model).

Everything is synthetic and written to a temporary folder: no pipeline run, no
Qwen, no training, no download. The Intent checkpoint used here is a tiny
random model, created only to exercise the loading code of stage 06.

    python tools/test_input_drive.py
"""
import contextlib
import io
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

# On macOS torch and faiss ship two OpenMP runtimes: one thread avoids a segfault in the same process.
if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src import drive_inputs as D  # noqa: E402
from src.results import thesis_reference as T  # noqa: E402

LABELS = {"lookup": 0, "explanation": 1, "comparison": 2, "summary": 3, "list": 4, "location": 5}


# ---------------------------------------------------------------- fixtures: pages
def corrected_pages() -> pd.DataFrame:
    rows = []
    for year, n in T.PAGES_PER_YEAR.items():
        bounds = sorted(T.SECTION_BOUNDARIES[year].items(), key=lambda kv: kv[1])
        for page in range(1, n + 1):
            section = [s for s, first in bounds if first <= page][-1]
            rows.append({"year": year, "page": page, "source": f"AnnualReport{year}.pdf",
                         "section": section, "text": f"testo {year} {page}"})
    df = pd.DataFrame(rows)
    df.loc[[3, 400, 700], "text"] = float("nan")   # pages without text stay NaN
    return df


def previous_pages(changed=None) -> pd.DataFrame:
    """Old checkpoint: same texts, wrong sections on `changed[year]` pages."""
    changed = {2024: 90, 2025: 196} if changed is None else changed
    df = corrected_pages()
    for year, n in changed.items():
        df.loc[df.index[df["year"] == year][:n], "section"] = "Sezione sbagliata"
    return df


# ---------------------------------------------------------------- fixtures: intent
def write_safetensors(path: Path, shapes: dict, truncate: int = 0, fill: int = 0, metadata: dict = None):
    header, offset = {}, 0
    for name, shape in shapes.items():
        size = 4
        for s in shape:
            size *= s
        header[name] = {"dtype": "F32", "shape": list(shape), "data_offsets": [offset, offset + size]}
        offset += size
    if metadata:
        header["__metadata__"] = metadata
    blob = json.dumps(header).encode()
    data = bytes([fill]) * (offset - truncate)
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + data)


def fake_intent(folder: Path, labels=None, config_labels=None, classes=6, truncate=0, hidden=8,
                fill=0, metadata=None):
    labels = LABELS if labels is None else labels
    config_labels = labels if config_labels is None else config_labels
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps({
        "architectures": ["DebertaV2ForSequenceClassification"], "hidden_size": hidden,
        "label2id": config_labels, "id2label": {str(v): k for k, v in config_labels.items()}}))
    (folder / "labels.json").write_text(json.dumps(labels))
    (folder / "tokenizer_config.json").write_text("{}")
    (folder / "tokenizer.json").write_text("{}")
    write_safetensors(folder / "model.safetensors",
                      {"classifier.weight": (classes, hidden), "classifier.bias": (classes,)}, truncate,
                      fill, metadata)
    return folder


TOPICS = ["assemblea_destinazione_utile", "indicatori_economici", "investimenti", "premi",
          "relazione_collegio_sindacale", "relazione_gestione", "relazione_revisione", "rendiconto_finanziario",
          "riserve_tecniche", "risultato_esercizio", "sinistri_indicatori_danni", "sintesi_generale",
          "situazione_patrimoniale"]
TOPIC_LABELS = {name: i for i, name in enumerate(TOPICS)}
GENERIC = {f"LABEL_{i}": i for i in range(13)}   # config written by the migrated pipeline


def fake_topic(folder: Path, **kw):
    kw.setdefault("labels", TOPIC_LABELS)
    kw.setdefault("classes", 13)
    return fake_intent(folder, **kw)


def fake_current_topic(folder: Path, **kw):
    """Folder saved by the migrated pipeline: weights and config, no labels.json."""
    kw.setdefault("config_labels", GENERIC)
    fake_topic(folder, **kw)
    for name in ("labels.json", "tokenizer.json", "tokenizer_config.json"):
        (folder / name).unlink()
    return folder


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def pickle(self, df, name="pages.pkl"):
        path = self.tmp / name
        pd.to_pickle(df, path)
        return path

    def assertInputError(self, fragment, fn, *args, **kwargs):
        with self.assertRaises(D.InputError) as cm:
            fn(*args, **kwargs)
        self.assertIn(fragment.lower(), str(cm.exception).lower())


class DrivePaths(Base):
    def test_default_paths_are_the_ones_given_by_the_user(self):
        self.assertEqual(str(D.corrected_pages_path()),
                         "/content/drive/MyDrive/TESI FINAL/test_segmentazione_2025/df_pages_corretto_verifica_pdf.pkl")
        self.assertEqual(str(D.intent_checkpoint_dir()),
                         "/content/drive/MyDrive/TESI/final_artifacts/classifiers/intent")


class CorrectedPages(Base):
    def test_valid_file_is_returned_unchanged(self):
        df, report = D.load_corrected_pages(self.pickle(corrected_pages()), self.pickle(previous_pages(), "old.pkl"))
        pd.testing.assert_frame_equal(df, corrected_pages())
        self.assertEqual(report["pages"], 939)
        self.assertTrue(report["text_identical"])
        self.assertEqual(report["changed_sections"], {2023: 0, 2024: 90, 2025: 196})
        self.assertEqual(len(report["sha256"]), 64)

    def test_missing_file(self):
        self.assertInputError("non trovato", D.load_corrected_pages, self.tmp / "no.pkl")

    def test_not_a_dataframe(self):
        self.assertInputError("dataframe", D.load_corrected_pages, self.pickle({"a": 1}))

    def test_missing_column(self):
        self.assertInputError("section", D.load_corrected_pages, self.pickle(corrected_pages().drop(columns="section")))

    def test_wrong_number_of_pages(self):
        self.assertInputError("939", D.load_corrected_pages, self.pickle(corrected_pages().iloc[:-1]))

    def test_duplicated_page(self):
        df = corrected_pages()
        df.loc[5, "page"] = df.loc[4, "page"]
        self.assertInputError("pagine 2023", D.load_corrected_pages, self.pickle(df))

    def test_empty_section(self):
        df = corrected_pages()
        df.loc[10, "section"] = None
        self.assertInputError("senza sezione", D.load_corrected_pages, self.pickle(df))

    def test_one_wrong_boundary(self):
        df = corrected_pages()
        df.loc[(df.year == 2025) & (df.page == 198), "section"] = "Nota integrativa"
        self.assertInputError("rendiconto finanziario", D.load_corrected_pages, self.pickle(df))

    def test_old_segmentation_is_refused(self):
        self.assertInputError("confini", D.load_corrected_pages, self.pickle(previous_pages()))

    def test_text_different_from_previous_checkpoint(self):
        old = previous_pages()
        old.loc[20, "text"] = "altro"
        self.assertInputError("testo", D.load_corrected_pages, self.pickle(corrected_pages()),
                              self.pickle(old, "old.pkl"))

    def test_unexpected_number_of_corrected_pages(self):
        self.assertInputError("286", D.load_corrected_pages, self.pickle(corrected_pages()),
                              self.pickle(previous_pages({2024: 5, 2025: 196}), "old.pkl"))

    def test_a_column_the_pipeline_never_reads_may_be_absent(self):
        old = previous_pages().assign(page_extraction_method="ocr_cached")
        _, report = D.load_corrected_pages(self.pickle(corrected_pages()), self.pickle(old, "old.pkl"))
        self.assertTrue(report["text_identical"])
        self.assertEqual(report["columns_only_in_previous"], ["page_extraction_method"])

    def test_method_column_read_by_stage_03_must_not_disappear(self):
        old = previous_pages().assign(method="ocr")
        self.assertInputError("method", D.load_corrected_pages, self.pickle(corrected_pages()),
                              self.pickle(old, "old.pkl"))

    def test_index_named_like_a_column_is_accepted(self):
        df = corrected_pages().set_index(["year", "page"], drop=False)
        D.load_corrected_pages(self.pickle(df), self.pickle(previous_pages(), "old.pkl"))

    def test_without_previous_checkpoint_the_comparison_is_declared_not_done(self):
        _, report = D.load_corrected_pages(self.pickle(corrected_pages()), self.tmp / "no.pkl")
        self.assertIsNone(report["text_identical"])
        self.assertIsNone(report["changed_sections"])


class IntentCheckpoint(Base):
    def test_valid_checkpoint(self):
        folder = fake_intent(self.tmp / "intent")
        before = sorted(p.name for p in folder.iterdir())
        report = D.check_intent_checkpoint(folder)
        self.assertEqual(report["num_labels"], 6)
        self.assertEqual(len(report["sha256"]), 64)
        self.assertEqual(sorted(p.name for p in folder.iterdir()), before)   # read only

    def test_missing_folder(self):
        self.assertInputError("non trovat", D.check_intent_checkpoint, self.tmp / "no")

    def test_missing_files(self):
        for name in ("config.json", "labels.json", "model.safetensors", "tokenizer_config.json", "tokenizer.json"):
            with self.subTest(name=name):
                folder = fake_intent(self.tmp / name.replace(".", "_"))
                (folder / name).unlink()
                self.assertInputError("token" if name.startswith("token") else name,
                                      D.check_intent_checkpoint, folder)

    def test_wrong_labels_file(self):
        wrong = dict(LABELS, lookup=1, explanation=0)
        self.assertInputError("labels.json", D.check_intent_checkpoint,
                              fake_intent(self.tmp / "a", labels=wrong, config_labels=LABELS))

    def test_wrong_labels_in_config(self):
        wrong = {f"LABEL_{i}": i for i in range(6)}
        self.assertInputError("config.json", D.check_intent_checkpoint,
                              fake_intent(self.tmp / "a", config_labels=wrong))

    def test_wrong_classification_head(self):
        self.assertInputError("6 classi", D.check_intent_checkpoint, fake_intent(self.tmp / "a", classes=13))

    def test_truncated_weights(self):
        self.assertInputError("incompleto", D.check_intent_checkpoint, fake_intent(self.tmp / "a", truncate=10))

    def test_retrained_model_is_refused(self):
        folder = fake_intent(self.tmp / "orig")
        retrained = fake_intent(self.tmp / "retrained")
        self.assertInputError("riaddestrato", D.check_intent_checkpoint, folder, retrained_dir=retrained)

    def test_different_retrained_model_is_accepted(self):
        folder = fake_intent(self.tmp / "orig")
        retrained = fake_intent(self.tmp / "retrained", hidden=4)
        self.assertTrue(D.check_intent_checkpoint(folder, retrained_dir=retrained)["differs_from_retrained"])

    def test_expected_sha256(self):
        folder = fake_intent(self.tmp / "orig")
        sha = D.check_intent_checkpoint(folder)["sha256"]
        D.check_intent_checkpoint(folder, expected_sha256=sha.upper())
        self.assertInputError("sha256", D.check_intent_checkpoint, folder, expected_sha256="0" * 64)


class TopicSelection(Base):
    def setUp(self):
        super().setUp()
        self.original = fake_topic(self.tmp / "original", fill=1)
        self.current = self.tmp / "current"

    def select(self):
        return D.select_topic_checkpoint(self.original, self.current)

    def test_default_original_path(self):
        self.assertEqual(str(D.topic_checkpoint_dir()),
                         "/content/drive/MyDrive/TESI/final_artifacts/classifiers/topic")

    def test_identical_files_keep_the_current_model(self):
        fake_current_topic(self.current, fill=1)
        r = self.select()
        self.assertEqual((r["identical"], r["use"], Path(r["path"])), (True, "current", self.current))
        self.assertIsNone(r["tokenizer_dir"])                       # tokenizer loaded as before
        self.assertEqual(r["original_sha256"], r["current_sha256"])

    def test_same_weights_in_a_different_file_are_still_identical(self):
        fake_current_topic(self.current, fill=1, metadata={"format": "pt"})
        r = self.select()
        self.assertNotEqual(r["original_sha256"], r["current_sha256"])
        self.assertEqual(r["original_weights_sha256"], r["current_weights_sha256"])
        self.assertEqual((r["identical"], r["use"]), (True, "current"))

    def test_different_weights_use_the_original(self):
        fake_current_topic(self.current, fill=2)                    # same architecture, other values
        r = self.select()
        self.assertEqual((r["identical"], r["use"], Path(r["path"])), (False, "original", self.original))
        self.assertEqual(Path(r["tokenizer_dir"]), self.original)
        self.assertNotEqual(r["original_weights_sha256"], r["current_weights_sha256"])
        self.assertEqual(r["weights_sha256"], r["original_weights_sha256"])

    def test_without_a_current_model_the_original_is_used(self):
        r = self.select()
        self.assertEqual((r["identical"], r["use"]), (None, "original"))

    def test_unreadable_current_model_is_not_treated_as_identical(self):
        fake_current_topic(self.current, fill=1, truncate=10)
        self.assertEqual(self.select()["use"], "original")

    def test_missing_original_stops_even_if_a_current_model_exists(self):
        fake_current_topic(self.current, fill=1)
        self.assertInputError("topic classifier: cartella non trovata", D.select_topic_checkpoint,
                              self.tmp / "no", self.current)

    def test_original_is_checked_before_use(self):
        for label, kw, fragment in (
                ("labels", {"labels": dict(TOPIC_LABELS, premi=2, investimenti=3), "config_labels": TOPIC_LABELS},
                 "labels.json"),
                ("head", {"classes": 6}, "13 classi"),
                ("config", {"config_labels": GENERIC}, "config.json"),
                ("truncated", {"truncate": 10}, "incompleto")):
            with self.subTest(case=label):
                self.assertInputError(fragment, D.select_topic_checkpoint,
                                      fake_topic(self.tmp / label, **kw), self.current)

    def test_labels_are_those_of_stage_05_and_of_the_thesis(self):
        self.assertEqual(D.TOPIC_LABEL_MAP, TOPIC_LABELS)
        thesis = json.loads((REPO / "results" / "notebook_originale" / "c071_topic_cm" /
                             "confusion_matrix.json").read_text())["labels"]
        self.assertEqual(sorted(D.TOPIC_LABEL_MAP, key=D.TOPIC_LABEL_MAP.get), thesis)


class ChunkCounts(Base):
    @staticmethod
    def frame(per_year):
        return pd.DataFrame({"year": [y for y, n in per_year.items() for _ in range(n)]})

    def test_thesis_counts_pass(self):
        D.check_chunk_counts(self.frame({2023: 478, 2024: 474, 2025: 487}),
                             self.frame({2023: 19, 2024: 28, 2025: 46}),
                             self.frame({2023: 459, 2024: 446, 2025: 441}))

    def test_counts_with_nan_chunks_fail(self):
        self.assertInputError("1439", D.check_chunk_counts,
                              self.frame({2023: 483, 2024: 479, 2025: 492}),
                              self.frame({2023: 24, 2024: 33, 2025: 51}),
                              self.frame({2023: 459, 2024: 446, 2025: 441}))


class ArtifactsFolder(Base):
    PAGES = {"sha256": "a" * 64, "path": "p"}
    INTENT = {"sha256": "b" * 64, "path": "i"}
    TOPIC = {"weights_sha256": "d" * 64, "path": "t"}

    def test_new_folder_records_the_inputs_and_can_be_reused(self):
        folder = self.tmp / "run"
        record = D.bind_artifacts_dir(folder, self.PAGES, self.INTENT, self.TOPIC)
        first = record.read_text()
        D.bind_artifacts_dir(folder, self.PAGES, self.INTENT, self.TOPIC)
        self.assertEqual(record.read_text(), first)

    def test_old_artifacts_folder_is_refused_and_left_untouched(self):
        for name in ("df_kb.pkl", "text_index.faiss", "visual_index.faiss", "execution_status.json"):
            with self.subTest(name=name):
                folder = self.tmp / name.split(".")[0]
                folder.mkdir()
                (folder / name).write_bytes(b"vecchio")
                self.assertInputError("vecchia esecuzione", D.bind_artifacts_dir, folder, self.PAGES, self.INTENT, self.TOPIC)
                self.assertEqual((folder / name).read_bytes(), b"vecchio")
                self.assertEqual([p.name for p in folder.iterdir()], [name])

    def test_folder_built_with_other_inputs_is_refused(self):
        folder = self.tmp / "run"
        D.bind_artifacts_dir(folder, self.PAGES, self.INTENT, self.TOPIC)
        self.assertInputError("input diversi", D.bind_artifacts_dir, folder, self.PAGES,
                              {"sha256": "c" * 64, "path": "i"}, self.TOPIC)
        self.assertInputError("input diversi", D.bind_artifacts_dir, folder, self.PAGES, self.INTENT,
                              {"weights_sha256": "e" * 64, "path": "t"})


# ---------------------------------------------------------------- stage 06 with real transformers
def tiny_checkpoint(folder: Path, with_head=True):
    """Tiny random model + tokenizer, only to exercise the loading code."""
    from transformers import BertTokenizerFast, DebertaV2Config, DebertaV2ForSequenceClassification, DebertaV2Model
    folder.mkdir(parents=True, exist_ok=True)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "qual", "e", "il", "totale"]
    vocab_file = folder.parent / f"{folder.name}_vocab.txt"
    vocab_file.write_text("\n".join(vocab))
    BertTokenizerFast(str(vocab_file)).save_pretrained(str(folder))
    config = DebertaV2Config(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                             intermediate_size=32, pooler_hidden_size=16, label2id=LABELS,
                             id2label={v: k for k, v in LABELS.items()})
    model = DebertaV2ForSequenceClassification(config) if with_head else DebertaV2Model(config)
    model.save_pretrained(str(folder), safe_serialization=True)
    (folder / "labels.json").write_text(json.dumps(LABELS))
    return folder


def run_stage_06(intent_dir):
    import numpy as np
    import torch
    from datasets import Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    dataset = Path(intent_dir).parent / "intent_classifier.csv"
    dataset.write_text("split,label,question\n" + "".join(
        f"{split},{label},qual e il totale\n" for split in ("train", "validation", "test") for label in LABELS))
    topic = torch.nn.Linear(2, 2)
    ctx = {"__name__": "__stage06__", "pd": pd, "np": np, "torch": torch, "Path": Path, "Dataset": Dataset,
           "device": torch.device("cpu"), "deberta_classifier": topic,
           "AutoTokenizer": AutoTokenizer, "AutoModelForSequenceClassification": AutoModelForSequenceClassification,
           "intent_classifier_dataset_path": str(dataset), "INTENT_MODEL_DIR": Path(intent_dir)}
    # No Trainer / TrainingArguments in the namespace: any training attempt raises NameError.
    path = REPO / "src" / "operational" / "06_intent_classifier.py"
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), ctx)
    return ctx


def tiny_topic_checkpoint(folder: Path, with_head=True):
    from transformers import BertTokenizerFast, DebertaV2Config, DebertaV2ForSequenceClassification, DebertaV2Model
    folder.mkdir(parents=True, exist_ok=True)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "qual", "e", "il", "totale"]
    vocab_file = folder.parent / f"{folder.name}_vocab.txt"
    vocab_file.write_text("\n".join(vocab))
    BertTokenizerFast(str(vocab_file)).save_pretrained(str(folder))
    config = DebertaV2Config(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                             intermediate_size=32, pooler_hidden_size=16, label2id=TOPIC_LABELS,
                             id2label={v: k for k, v in TOPIC_LABELS.items()})
    model = DebertaV2ForSequenceClassification(config) if with_head else DebertaV2Model(config)
    model.save_pretrained(str(folder), safe_serialization=True)
    return folder


def run_stage_05(model_dir, tokenizer_dir):
    import numpy as np
    import torch
    dataset = Path(model_dir).parent / "topic_classifier.csv"
    dataset.write_text("split,label,question\n" + "".join(
        f"{split},{label},qual e il totale\n" for split in ("train", "validation", "test") for label in TOPICS))
    from typing import Dict, List, Tuple   # names provided by full_pipeline._bootstrap
    ctx = {"__name__": "__stage05__", "pd": pd, "np": np, "torch": torch, "Path": Path,
           "Dict": Dict, "List": List, "Tuple": Tuple,
           "classifier_dataset_path": str(dataset), "display": lambda *a, **k: None,
           "TOPIC_MODEL_DIR": Path(model_dir), "TOPIC_TOKENIZER_DIR": tokenizer_dir,
           "ARTIFACTS_DIR": Path(model_dir).parent / "must_not_be_created"}
    path = REPO / "src" / "operational" / "05_topic_classifier.py"
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), ctx)
    return ctx


class Stage05(Base):
    def assert_same_weights(self, folder, model):
        import torch
        from safetensors.torch import load_file
        saved, loaded = load_file(str(folder / "model.safetensors")), model.state_dict()
        self.assertEqual(set(saved), set(loaded))
        for key in saved:
            self.assertTrue(torch.equal(saved[key], loaded[key].cpu()), key)

    def test_loads_the_chosen_checkpoint_without_training_or_writing(self):
        folder = tiny_topic_checkpoint(self.tmp / "topic")
        before = {p.name: p.stat().st_mtime_ns for p in folder.iterdir()}
        ctx = run_stage_05(folder, folder)
        self.assert_same_weights(folder, ctx["deberta_classifier"])
        self.assertFalse(ctx["deberta_classifier"].training)
        top = ctx["predict_query_type_deberta_topk"]("qual e il totale", top_k=3)
        self.assertEqual(len(top), 3)
        self.assertTrue({x["query_type"] for x in top} <= set(TOPICS))
        self.assertEqual({p.name: p.stat().st_mtime_ns for p in folder.iterdir()}, before)
        self.assertNotIn("trainer", ctx)
        self.assertFalse((self.tmp / "must_not_be_created").exists())

    def test_current_model_keeps_the_tokenizer_used_until_now(self):
        import transformers
        folder = tiny_topic_checkpoint(self.tmp / "topic")
        tokenizer = transformers.AutoTokenizer.from_pretrained(str(folder))
        with mock.patch.object(transformers.AutoTokenizer, "from_pretrained", return_value=tokenizer) as load:
            run_stage_05(folder, None)
        self.assertEqual(load.call_args.args[0], "osiria/deberta-base-italian")

    def test_checkpoint_without_classification_head_stops_the_stage(self):
        folder = tiny_topic_checkpoint(self.tmp / "topic", with_head=False)
        with self.assertRaises(RuntimeError) as cm:
            run_stage_05(folder, folder)
        self.assertIn("pesi", str(cm.exception).lower())

    def test_no_operational_module_can_train_a_classifier(self):
        for path in sorted((REPO / "src" / "operational").glob("*.py")):
            source = path.read_text(encoding="utf-8")
            for word in ("Trainer(", "TrainingArguments", ".train()", "save_model", "FORCE_TRAIN"):
                with self.subTest(module=path.name, word=word):
                    self.assertNotIn(word, source)


class Stage06(Base):
    def test_loads_the_given_checkpoint_without_training_or_writing(self):
        import torch
        from safetensors.torch import load_file
        folder = tiny_checkpoint(self.tmp / "intent")
        before = {p.name: p.stat().st_mtime_ns for p in folder.iterdir()}
        ctx = run_stage_06(folder)
        saved = load_file(str(folder / "model.safetensors"))
        loaded = ctx["intent_classifier"].state_dict()
        self.assertEqual(set(saved), set(loaded))
        for key in saved:
            self.assertTrue(torch.equal(saved[key], loaded[key]), key)
        self.assertEqual(ctx["INTENT_ID2LABEL"][2], "comparison")
        self.assertIn(ctx["detect_query_intent_v2"]("qual e il totale")["primary_intent"], LABELS)
        self.assertFalse(ctx["intent_classifier"].training)
        self.assertEqual({p.name: p.stat().st_mtime_ns for p in folder.iterdir()}, before)
        self.assertNotIn("intent_trainer", ctx)

    def test_checkpoint_without_classification_head_stops_the_stage(self):
        folder = tiny_checkpoint(self.tmp / "intent", with_head=False)
        with self.assertRaises(RuntimeError) as cm:
            run_stage_06(folder)
        self.assertIn("pesi", str(cm.exception).lower())

    def test_module_never_refers_to_training_or_to_the_base_model(self):
        source = (REPO / "src" / "operational" / "06_intent_classifier.py").read_text(encoding="utf-8")
        for word in ("Trainer(", "TrainingArguments(", ".train()", "save_model", "save_pretrained",
                     "osiria/deberta-base-italian", "FORCE_TRAIN"):
            self.assertNotIn(word, source)


# ---------------------------------------------------------------- runners (fake stage modules, no pipeline run)
from unittest import mock  # noqa: E402

FAKE_STAGE_03 = """
_n = {2023: %d, 2024: 474, 2025: 487}
df_kb_before_cleaning = pd.DataFrame({"year": [y for y, n in _n.items() for _ in range(n)]})
df_kb_excluded = pd.DataFrame({"year": [2023] * 19 + [2024] * 28 + [2025] * 46})
df_kb = pd.DataFrame({"year": [2023] * 459 + [2024] * 446 + [2025] * 441})
"""


class Runners(Base):
    def setUp(self):
        super().setUp()
        self.project = self.tmp / "repo"
        processed = self.project / "data" / "processed"
        processed.mkdir(parents=True)
        pdf = self.project / "report.pdf"
        pdf.write_bytes(b"%PDF")
        (processed / "documents_registry.json").write_text(
            json.dumps({str(y): {"pdf_path": str(pdf)} for y in T.PAGES_PER_YEAR}))
        pd.to_pickle(previous_pages(), processed / "df_pages_final.pkl")   # old local checkpoint
        self.final = self.tmp / "TESI FINAL"
        for folder in ("test_segmentazione_2025", "processed"):
            (self.final / folder).mkdir(parents=True)
        self.pages = self.final / D.CORRECTED_PAGES_RELATIVE
        pd.to_pickle(corrected_pages(), self.pages)
        pd.to_pickle(previous_pages(), self.final / "processed" / "df_pages_final.pkl")
        self.intent = fake_intent(self.tmp / "TESI" / D.INTENT_CHECKPOINT_RELATIVE)
        self.retrained = fake_intent(self.final / "artifacts" / "models" / "intent", hidden=4)
        self.topic = fake_current_topic(self.final / "artifacts" / "models" / "topic", fill=2)   # retrained
        self.original_topic = fake_topic(self.tmp / "TESI" / D.TOPIC_CHECKPOINT_RELATIVE, fill=1)
        self.new = self.final / D.RUN_ARTIFACTS_NAME

    def session(self, **kw):
        from src.phases import PipelineSession
        args = dict(project=self.project, artifacts_dir=self.new, visual_dir=self.tmp / "TESI",
                    topic_model_dir=self.topic, topic_original_dir=self.original_topic,
                    pages_path=self.pages, intent_dir=self.intent)
        args.update(kw)
        with contextlib.redirect_stdout(io.StringIO()):
            return PipelineSession(**args)

    def fake_modules(self, **sources):
        folder = self.tmp / "fake_src" / "operational"
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("03_knowledge_base", "04_text_index", "05_topic_classifier"):
            (folder / f"{name}.py").write_text(sources.get("m" + name[:2], ""))
        from src import full_pipeline as fp
        return mock.patch.object(fp, "__file__", str(folder.parent / "full_pipeline.py"))

    def test_verify_inputs_compares_with_previous_run_files(self):
        _, pages, intent, topic = D.verify_inputs(self.pages, self.intent, topic_original_dir=self.original_topic)
        self.assertEqual((topic["use"], Path(topic["current_path"])), ("original", self.topic))
        self.assertEqual(pages["changed_sections"], {2023: 0, 2024: 90, 2025: 196})
        self.assertTrue(intent["differs_from_retrained"])

    def test_session_uses_the_drive_inputs_not_the_old_local_checkpoint(self):
        s = self.session()
        pd.testing.assert_frame_equal(s["df_pages"], corrected_pages())
        self.assertEqual(Path(s["INTENT_MODEL_DIR"]), self.intent)
        self.assertEqual(Path(s["TOPIC_MODEL_DIR"]), self.original_topic)
        self.assertEqual(Path(s["TOPIC_TOKENIZER_DIR"]), self.original_topic)
        self.assertTrue((self.new / D.INPUTS_RECORD).is_file())
        s.check_guards("05_topic_classifier")
        s.check_guards("06_intent_classifier")

    def test_session_stops_when_the_corrected_file_is_missing(self):
        self.pages.unlink()
        self.assertInputError("non trovato", self.session)
        self.assertFalse(self.new.exists())

    def test_session_stops_when_the_intent_folder_is_missing(self):
        self.assertInputError("cartella non trovata", self.session, intent_dir=self.tmp / "no")

    def test_session_refuses_the_old_artifacts_folder(self):
        old = self.final / "artifacts"
        (old / "df_kb.pkl").write_bytes(b"vecchio")
        self.assertInputError("vecchia esecuzione", self.session, artifacts_dir=old)
        self.assertEqual((old / "df_kb.pkl").read_bytes(), b"vecchio")

    def test_wrong_chunk_counts_stop_before_writing_df_kb(self):
        s = self.session()
        with self.fake_modules(m03=FAKE_STAGE_03 % 493), contextlib.redirect_stdout(io.StringIO()):
            self.assertInputError("1439", s.run, "03_knowledge_base")
        self.assertFalse((self.new / "df_kb.pkl").exists())
        self.assertEqual(s.completed, [])

    def test_right_chunk_counts_continue(self):
        s = self.session()
        with self.fake_modules(m03=FAKE_STAGE_03 % 478), contextlib.redirect_stdout(io.StringIO()):
            s.run("03_knowledge_base")
        self.assertTrue((self.new / "df_kb.pkl").is_file())

    def cli(self, **kw):
        from src import full_pipeline as fp
        args = dict(project=str(self.project), artifacts_dir=str(self.new), visual_dir=str(self.tmp / "TESI"),
                    topic_model_dir=str(self.topic), topic_original_dir=str(self.original_topic),
                    pages_path=str(self.pages), intent_dir=str(self.intent))
        args.update(kw)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return fp.run_until(**args)

    def test_command_line_runner_uses_the_same_inputs_and_checks(self):
        with self.fake_modules(m03=FAKE_STAGE_03 % 478):
            ctx = self.cli(until="03_knowledge_base")
        pd.testing.assert_frame_equal(ctx["df_pages"], corrected_pages())
        self.assertEqual(Path(ctx["INTENT_MODEL_DIR"]), self.intent)
        with self.fake_modules(m03=FAKE_STAGE_03 % 493):
            self.assertInputError("1439", self.cli, until="03_knowledge_base")

    def test_session_keeps_the_current_topic_model_when_identical(self):
        fake_current_topic(self.topic, fill=1)
        s = self.session()
        self.assertEqual(Path(s["TOPIC_MODEL_DIR"]), self.topic)
        self.assertIsNone(s["TOPIC_TOKENIZER_DIR"])
        s.check_guards("05_topic_classifier")

    def test_guard_05_stops_if_the_models_change_during_the_session(self):
        s = self.session()
        fake_topic(self.original_topic, fill=3)
        os.utime(self.original_topic / "model.safetensors", ns=(1, 1))
        self.assertInputError("cambiat", s.check_guards, "05_topic_classifier")

    def test_runners_stop_when_the_original_topic_is_missing(self):
        self.assertInputError("topic classifier", self.session, topic_original_dir=self.tmp / "no")
        self.assertInputError("topic classifier", self.cli, topic_original_dir=str(self.tmp / "no"))
        self.assertFalse(self.new.exists())

    def test_there_is_no_option_left_to_train(self):
        import inspect
        from src import full_pipeline as fp
        self.assertNotIn("force_train", inspect.signature(fp.run_until).parameters)
        self.assertNotIn("force-train", (REPO / "src" / "full_pipeline.py").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- results export (part A) on a fake Drive
class Results(Base):
    def setUp(self):
        super().setUp()
        from src.results.paths import Paths
        self.paths = Paths(self.tmp / "repo", self.tmp / "TESI FINAL", self.tmp / "TESI")
        for folder in (self.paths.processed, self.paths.corrected_pages.parent, self.paths.legacy_artifacts):
            folder.mkdir(parents=True, exist_ok=True)
        pd.to_pickle(corrected_pages(), self.paths.corrected_pages)
        pd.to_pickle(previous_pages(), self.paths.processed / "df_pages_final.pkl")
        fake_intent(self.paths.intent_dir)
        fake_topic(self.paths.topic_original_dir, fill=1)

    def export(self, *phases, **kw):
        from src.results import export
        with contextlib.redirect_stdout(io.StringIO()):
            return export.run(self.paths, phases, run_eda=False, **kw)

    def table(self, phase, name="stato_output.csv"):
        from src.results.core import PHASES
        return pd.read_csv(self.paths.results / PHASES[phase] / name).fillna("")

    def old_log(self, text):
        self.paths.legacy_logs.mkdir(parents=True, exist_ok=True)
        (self.paths.legacy_logs / "pipeline_20261101_000000.log").write_text(text)

    def test_paths_separate_the_new_run_from_the_previous_one(self):
        final = self.paths.final
        self.assertEqual(self.paths.artifacts, final / D.RUN_ARTIFACTS_NAME)
        self.assertEqual(self.paths.logs, final / D.RUN_LOGS_NAME)
        self.assertEqual(self.paths.legacy_artifacts, final / "artifacts")
        self.assertEqual(self.paths.topic_model, final / "artifacts" / "models" / "topic")
        self.assertEqual(self.paths.intent_dir, self.paths.tesi / D.INTENT_CHECKPOINT_RELATIVE)
        self.assertEqual(self.paths.corrected_pages, final / D.CORRECTED_PAGES_RELATIVE)

    def test_phase_02_uses_the_corrected_pages_and_flags_old_stage_2_tables(self):
        pd.to_pickle(pd.DataFrame({"year": [2025], "page": [42]}),
                     self.paths.processed / "df_pages_final__df_llm_corrections.pkl")
        pd.to_pickle(pd.DataFrame({"year": [2025], "page": [1], "section": ["VECCHIA"]}),
                     self.paths.processed / "df_pages_final__structure_boundaries_final.pkl")
        self.export("02")
        cmp_ = self.table("02", "confronto_confini_sezioni_tesi.csv")
        self.assertEqual((len(cmp_), bool(cmp_["uguale"].all())), (30, True))
        status = self.table("02")
        old = status[status["name"] == "Correzioni Qwen applicate (vecchia esecuzione)"]
        self.assertEqual(list(old["status"]), ["ATTENZIONE"])
        self.assertIn("vecchia", old["note"].iloc[0])
        original = status[status["name"].str.startswith("Correzioni Qwen applicate e struttura finale")]
        self.assertEqual(list(original["status"]), ["RIUSATO"])   # saved output of the thesis notebook

    def test_a_wrong_corrected_file_interrupts_the_export(self):
        pd.to_pickle(previous_pages(), self.paths.corrected_pages)
        for phase in ("02", "03"):
            with self.subTest(phase=phase):
                self.assertInputError("confini", self.export, phase)

    def test_a_wrong_intent_checkpoint_interrupts_phase_06(self):
        (self.paths.intent_dir / "labels.json").unlink()
        self.assertInputError("labels.json", self.export, "06")

    def test_phase_06_records_the_checkpoint_used(self):
        self.export("06")
        status = self.table("06")
        row = status[status["name"].str.contains("Checkpoint Intent originale")]
        self.assertEqual(list(row["status"]), ["RIUSATO"])

    def test_old_logs_are_never_attached_to_the_new_results(self):
        self.old_log("Running stage 03_knowledge_base\nvecchio\nRunning stage 09_visual_retrieval\n"
                     "Pagine visuali rilevate: 598\n")
        self.export("09")
        folder = self.paths.results / "09_retrieval_visuale"
        self.assertEqual(list(folder.glob("log_esecuzione*")), [])
        # no value is taken from a log: without the screening files there is no number to compare
        self.assertFalse((folder / "confronto_tesi.csv").exists() and "pagine candidate dallo screening"
                         in (folder / "confronto_tesi.csv").read_text())

    def test_phase_07_configuration_comes_from_the_code_never_from_the_old_log(self):
        self.old_log("Running stage 07_hybrid_retrieval\nOperational text retrieval: {'faiss_weight': 0.99, "
                     "'bm25_weight': 0.0, 'metadata_weight': 0.01} threshold: 0.9\n")
        self.export("07")
        cmp_ = self.table("07", "confronto_tesi.csv")
        row = cmp_[cmp_["grandezza"] == "faiss_weight"].iloc[0]
        self.assertEqual((float(row["esecuzione"]), row["origine"]), (0.15, "CODICE"))
        status = self.table("07")
        row = status[status["name"] == "Configurazione finale del retrieval testuale"].iloc[0]
        self.assertEqual((row["status"], row["origin"]), ("GENERATO", "CODICE"))

    def test_new_results_never_share_the_folder_of_the_previous_version(self):
        self.assertEqual(self.paths.results, self.paths.final / "risultati_tesi_segmentazione_corretta")
        old = self.paths.final / "risultati_tesi" / "06_intent_classifier" / "log_esecuzione_fase_06.txt"
        old.parent.mkdir(parents=True)
        old.write_text("vecchio")
        self.export("06")
        self.assertEqual(old.read_text(), "vecchio")
        self.assertEqual([p.name for p in old.parent.iterdir()], [old.name])

    def test_nothing_from_the_old_log_reaches_the_new_results(self):
        self.old_log("Running stage 07_hybrid_retrieval\nMARCATORE_VECCHIO\n"
                     "Running stage 08_text_generation\nCompute dtype: float16 MARCATORE_VECCHIO\n"
                     "Running stage 10_agent_orchestration\n15.11 caricata MARCATORE_VECCHIO\n")
        self.export("07", "08", "10")
        for path in self.paths.results.rglob("*"):
            if path.is_file() and path.suffix in (".json", ".csv", ".txt", ".md"):
                text = path.read_text(encoding="utf-8")
                self.assertNotIn("MARCATORE_VECCHIO", text, path.name)
                self.assertNotIn("float16", text, path.name)

    def test_phase_05_records_which_topic_model_is_used(self):
        for fill, expected in ((2, "originale"), (1, "attuale")):
            with self.subTest(expected=expected):
                fake_current_topic(self.paths.topic_model, fill=fill)
                self.export("05")
                status = self.table("05")
                row = status[status["name"].str.startswith("Checkpoint Topic: confronto SHA256")].iloc[0]
                self.assertEqual(row["status"], "RIUSATO")
                self.assertIn("in uso il modello " + expected, row["note"])

    def test_missing_original_topic_interrupts_phase_05(self):
        (self.paths.topic_original_dir / "model.safetensors").unlink()
        self.assertInputError("model.safetensors", self.export, "05")

    def test_optional_topic_verification_reads_the_real_dataset_columns(self):
        import shutil
        shutil.rmtree(self.paths.topic_original_dir)
        original = tiny_topic_checkpoint(self.paths.topic_original_dir)
        (original / "labels.json").write_text(json.dumps(TOPIC_LABELS))
        datasets = self.paths.inputs / "datasets"
        datasets.mkdir(parents=True)
        (datasets / "topic_classifier.csv").write_text(          # same header as the thesis dataset
            "split,label,question\n" + "".join(f"test,{label},qual e il totale\n" for label in TOPICS))
        self.export("05", verify_models=True)
        status = self.table("05")
        self.assertEqual(list(status[status["status"] == "MANCANTE"]["note"].str.contains("errore")).count(True), 0)
        metrics = self.table("05", "metriche_ricalcolate.csv")
        self.assertEqual(int(metrics["n"].iloc[0]), 13)

    def test_kb_comparison_detects_different_sections(self):
        from src.results.phases_01_04 import same_knowledge_base
        kb = pd.DataFrame({"document_id": ["a", "b"], "section": ["Premessa", "Premessa"], "text": ["x", "y"],
                           "chunk_type": ["premessa", "premessa"]})
        self.assertTrue(same_knowledge_base(kb, kb.copy()))
        old = kb.copy()
        old.loc[1, "section"] = "Nota integrativa"
        self.assertFalse(same_knowledge_base(kb, old))


if __name__ == "__main__":
    unittest.main(verbosity=1)
