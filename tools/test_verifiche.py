"""Tests of the reproducibility layer (src/results). No models, no Drive, no pipeline run.

    python tools/test_verifiche.py
"""
import ast
import contextlib
import hashlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import pandas as pd  # noqa: E402

from src.results import provenance as prov  # noqa: E402
from src.results import thesis_reference as T  # noqa: E402
from src.results.core import ResultsWriter, collect_provenance  # noqa: E402
from src.results.verify import common, latency, visual  # noqa: E402

RESULTS_SRC = REPO / "src" / "results"
NOTEBOOK = REPO / "notebooks" / "TESI_pipeline_fasi_01_10_e_risultati.ipynb"
ORIGINAL = REPO / "references" / "notebook_originale_tesi.ipynb"


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


class Provenance(unittest.TestCase):
    def test_only_a_recalculated_value_counts_as_reproduced(self):
        self.assertEqual(prov.verdict(644, 644, prov.RICALCOLATO), prov.UGUALE_RIPRODOTTO)
        self.assertEqual(prov.verdict(644, 644, prov.SU_SALVATI), prov.UGUALE_SU_SALVATI)
        for origin in (prov.NOTEBOOK, prov.DRIVE, prov.TESI):
            self.assertEqual(prov.verdict(644, 644, origin), prov.SOLO_COINCIDE)
        self.assertEqual(prov.verdict(644, 643, prov.RICALCOLATO), prov.DIVERSO)
        self.assertEqual(prov.verdict(644, 643, prov.NOTEBOOK), prov.DIVERSO)
        self.assertEqual(prov.verdict(644, None, prov.RICALCOLATO), prov.NON_DISPONIBILE)

    def test_rounding_to_the_printed_decimals(self):
        self.assertTrue(prov.values_match(0.614, 0.614049, decimals=3))
        self.assertFalse(prov.values_match(0.614, 0.6146, decimals=3))
        self.assertTrue(prov.values_match(0.9908, 644 / 650, decimals=4))
        self.assertFalse(prov.values_match(0.9908, 643 / 650, decimals=4))

    def test_every_comparison_must_declare_its_origin(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = ResultsWriter(tmp, "05")
            with self.assertRaises(TypeError):
                w.compare("n", 650, 650)
            with self.assertRaises(ValueError):
                w.compare("n", 650, 650, origin="INVENTATA")
            with quiet(), self.assertRaises(ValueError):
                w.add("x", "GENERATO")

    def test_no_call_in_the_exporter_omits_the_origin(self):
        missing = []
        for path in RESULTS_SRC.rglob("*.py"):
            if "thesis_cells" in path.parts:
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and isinstance(node.func.value, ast.Name) and node.func.value.id == "w"
                        and node.func.attr in ("add", "compare", "check")):
                    if "origin" in {k.arg for k in node.keywords}:
                        continue
                    status = node.args[1] if len(node.args) > 1 else None
                    if node.func.attr == "add" and isinstance(status, ast.Constant) and \
                            status.value in ("MANCANTE", "PREDISPOSTO"):
                        continue
                    missing.append(f"{path.name}:{node.lineno}")
        self.assertEqual(missing, [])

    def test_previous_outputs_are_archived_and_collected_with_their_origin(self):
        with tempfile.TemporaryDirectory() as tmp, quiet():
            first = ResultsWriter(tmp, "05")
            first.save_text("vecchio", "vecchio.txt")
            first.compare("n", 650, 650, origin=prov.NOTEBOOK)
            first.finish()
            second = ResultsWriter(tmp, "05")
            second.compare("n", 650, 650, origin=prov.RICALCOLATO)
            second.finish()
            self.assertFalse((second.folder / "vecchio.txt").exists())
            self.assertEqual(len(list(Path(tmp, "_archivio").iterdir())), 1)
            table = collect_provenance(tmp)
            self.assertEqual(list(table["origine"]), [prov.RICALCOLATO])
            self.assertEqual(list(table["famiglia"]), ["ricalcolata"])

    def test_a_consistency_check_is_never_counted_as_reproduced(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = ResultsWriter(tmp, "09")
            self.assertEqual(w.check("identici", 30, 30, origin=prov.RICALCOLATO), prov.CONTROLLO_OK)
            self.assertEqual(w.check("identici", 30, 29, origin=prov.RICALCOLATO), prov.CONTROLLO_KO)
        self.assertEqual(prov.verdict(0.55, 0.55, prov.RICOSTRUITO), prov.SOLO_COINCIDE)

    def test_a_table_mixing_runs_is_reported(self):
        from src.results.export import mixed_runs
        table = pd.DataFrame({"sha_codice": ["a", "b"], "sessione": ["senza sessione", "sessione x"]})
        self.assertEqual(len(mixed_runs(table)), 2)
        self.assertEqual(mixed_runs(table.iloc[:1]), [])

    def test_saved_tables_are_compared_at_four_decimals_even_when_zeros_are_trimmed(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp, "t.csv")
            old.write_text("threshold,comparison_complete\n0.4,0.0\n")
            for value, equal in ((0.00004, True), (0.049, False)):
                rerun = pd.DataFrame({"threshold": [0.4], "comparison_complete": [value]})
                table = common.compare_tables(old, rerun, ["threshold"], ["comparison_complete"])
                self.assertEqual(bool(table["uguale"].iloc[0]), equal, value)

    def test_repeatability_without_hashes_is_not_a_pass(self):
        self.assertIsNone(latency._same([{"a": None}, {"a": None}], "a"))
        self.assertTrue(latency._same([{"a": "x"}, {"a": "x"}], "a"))

    def test_input_with_a_different_version_is_flagged(self):
        with tempfile.TemporaryDirectory() as tmp, quiet():
            f = Path(tmp, "topic_classifier.csv")
            f.write_text("split,label,question\n")
            w = ResultsWriter(tmp, "05")
            info = w.input(f, "dataset topic", "topic_dataset")
            self.assertEqual(info["sha256"], hashlib.sha256(f.read_bytes()).hexdigest())
            self.assertEqual(info["versione_nota"], "DIVERSA")
            self.assertTrue(any(o.status == "ATTENZIONE" for o in w.outputs))


class OriginalCells(unittest.TestCase):
    @unittest.skipUnless(ORIGINAL.is_file(), "references/notebook_originale_tesi.ipynb non presente")
    def test_copies_are_identical_to_the_original_notebook(self):
        cells = json.loads(ORIGINAL.read_text(encoding="utf-8"))["cells"]
        manifest = json.loads((common.CELLS_DIR / "manifest.json").read_text(encoding="utf-8"))
        for number in manifest["cells"]:
            self.assertEqual(common.cell_source(int(number)), "".join(cells[int(number)]["source"]), number)
        # cell_2xx.py come from a later export where the same cells are numbered two higher
        for path in (RESULTS_SRC / "thesis_cells").glob("cell_*.py"):
            number = int(path.stem.split("_")[1]) - 2
            self.assertIn("".join(cells[number]["source"]).strip(), path.read_text(encoding="utf-8"), path.name)

    def test_an_edited_copy_is_refused(self):
        original = common.CELLS_DIR
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("manifest.json", "cella_271.py"):
                Path(tmp, name).write_bytes((original / name).read_bytes())
            Path(tmp, "cella_271.py").write_text("x = 1\n")
            common.CELLS_DIR = Path(tmp)
            try:
                with self.assertRaises(RuntimeError):
                    common.cell_source(271)
            finally:
                common.CELLS_DIR = original

    def test_missing_definition_is_an_error(self):
        with self.assertRaises(RuntimeError):
            common.cell_definitions(271, ["funzione_che_non_esiste"], {})

    def test_historical_tables_have_the_saved_values(self):
        base = REPO / "results" / "notebook_originale"
        grid = pd.read_csv(base / "c115_grid_search" / "tabella_top15.csv")
        self.assertEqual((grid.iloc[0]["objective"], len(grid)), (0.5366, 15))
        thresholds = pd.read_csv(base / "c126_soglia" / "tabella_soglie.csv")
        self.assertEqual(len(thresholds), T.THRESHOLD_VALUES)


class NothingExpensive(unittest.TestCase):
    # cells executed as a whole (the others are only used for some of their functions)
    EXECUTED = (109, 110, 111, 112, 113, 115, 116, 118, 119, 121, 123, 124, 126, 129, 131)
    FORBIDDEN = ("qwen_model", "generate_content", "genai", ".train(", "pytesseract", "Trainer(")

    def test_executed_cells_never_call_generators_training_or_ocr(self):
        for number in self.EXECUTED:
            source = common.cell_source(number)
            self.assertEqual([w for w in self.FORBIDDEN if w in source], [], f"cella {number}")

    def test_executed_cells_do_not_write_into_drive(self):
        for number in self.EXECUTED:
            source = common.cell_source(number)
            writes = any(k in source for k in ("to_csv", "write_text", "to_pickle", "mkdir"))
            if writes:   # allowed only with relative names, saved inside the results folder
                self.assertNotIn("/content/drive", source, f"cella {number}")

    def test_the_exporter_never_trains_or_calls_gemini(self):
        for path in RESULTS_SRC.rglob("*.py"):
            if "originale" in path.parts:
                continue
            text = path.read_text(encoding="utf-8")
            for word in ("trainer.train(", "intent_trainer", "generate_content(", "genai.Client"):
                self.assertNotIn(word, text, path.name)

    def test_qwen_is_blocked_during_a_verification_and_restored(self):
        class Model:
            def generate(self):
                return "chiamato"

        class Session:
            model = Model()

            def get(self, name, default=None):
                return self.model

        session = Session()
        with common.qwen_blocked(session):
            with self.assertRaises(common.QwenBlocked):
                session.model.generate()
        self.assertEqual(session.model.generate(), "chiamato")
        self.assertNotIn("generate", session.model.__dict__)

    def test_a_rerun_does_not_change_the_session_namespace(self):
        class Session:
            ctx = {"a": 1}

        namespace = common.isolated_namespace(Session())
        namespace["a"], namespace["b"] = 2, 3
        self.assertEqual(Session.ctx, {"a": 1})

    def test_the_real_colab_files_module_is_not_replaced(self):
        """On Colab `google.colab.files` is a submodule that may not be an attribute yet."""
        import tempfile as _tmp
        from src.results.verify import calibration
        saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "google" or k.startswith("google.colab")}
        path_before = list(sys.path)
        try:
            with _tmp.TemporaryDirectory() as tmp:
                package = Path(tmp, "google", "colab")
                package.mkdir(parents=True)
                (package / "__init__.py").write_text("")
                (package / "files.py").write_text("REAL = True\n")
                sys.path.insert(0, tmp)
                calibration._stub_colab_files()
                from google.colab import files
                self.assertTrue(getattr(files, "REAL", False))
        finally:
            sys.path[:] = path_before
            for k in [k for k in sys.modules if k == "google" or k.startswith("google.colab")]:
                del sys.modules[k]
            sys.modules.update(saved)

    def test_reruns_are_refused_without_the_stage(self):
        self.assertIsNotNone(common.missing_stage(None, "07_hybrid_retrieval"))

        class Session:
            completed = ["03_knowledge_base"]

        self.assertIsNotNone(common.missing_stage(Session(), "07_hybrid_retrieval"))
        self.assertIsNone(common.missing_stage(Session(), "03_knowledge_base"))


def visual_fixture(folder: Path):
    """15 AV + 15 CV with rankings whose metrics are known by hand."""
    fns = visual.original_functions()
    bench, qrels, runs = [], [], []
    for i in range(30):
        route = "AV" if i < 15 else "CV"
        years = [2023] if route == "AV" else [2023, 2025]
        case = f"V44_{route}_{i % 15 + 1:02d}"
        row = {"id": case, "question": f"domanda {i}", "expected_route": route,
               "target_years": json.dumps(years)}
        if route == "AV":   # one relevant page, ranked second
            ranking, relevant = [[2023, 1], [2023, 2], [2023, 3]], {"2023": [2]}
        else:               # one relevant page per year, only 2023 retrieved, ranked first
            ranking, relevant = [[2023, 7], [2025, 1], [2023, 3]], {"2023": [7], "2025": [9]}
        # the benchmark file carries a different (older) ground truth: it must not be used
        bench.append({**row, "relevant_pages": json.dumps({str(y): [500] for y in years}),
                      "annotation_status": "VERIFIED"})
        qrels.append({**row, "relevant_pages": json.dumps(relevant), "annotation_status": "VERIFIED"})
        run = {"id": case, "case_hash": fns["visual_case_hash"](row), "question": row["question"],
               "status": "completed", "retrieved_pages": ranking, "execution_time_s": 0.1}
        if i == 0:          # an earlier run of the same question: the last line must win
            runs.append({**run, "retrieved_pages": [[2023, 99]]})
        runs.append(run)
    pd.DataFrame(bench).to_csv(folder / visual.BENCHMARK, index=False)
    pd.DataFrame(qrels).to_csv(folder / visual.QRELS, index=False)
    (folder / visual.RESULTS).write_text("\n".join(json.dumps(r) for r in runs), encoding="utf-8")
    return runs


class VisualEvaluation(unittest.TestCase):
    def evaluate(self, tmp):
        w = ResultsWriter(Path(tmp, "out"), "09")
        with quiet():
            context = visual.evaluate_saved(w, Path(tmp))
        return w, context

    def test_metrics_use_the_qrels_and_the_last_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            visual_fixture(Path(tmp))
            # a stale saved metrics file with absurd values must be ignored by the table
            pd.DataFrame([{"id": "V44_AV_01", "Hit@5": 0, "MRR@5": 0, "nDCG@5": 0,
                           "Complete Visual Evidence@5": 0}]).to_csv(Path(tmp, visual.SAVED_METRICS), index=False)
            w, context = self.evaluate(tmp)
            self.assertIsNotNone(context)
            table = pd.read_csv(w.path("tabella_4_5.csv")).set_index("Query type")
            second = 1 / math.log2(3)                       # DCG of a hit at rank 2
            cv_ndcg = 1 / (1 + second)                      # one hit at rank 1 of two relevant pages
            expected = {"Annual": (1.0, 0.5, second, 1.0), "Comparison": (1.0, 1.0, cv_ndcg, 0.0),
                        "Overall": (1.0, 0.75, (second + cv_ndcg) / 2, 0.5)}
            for scope, values in expected.items():
                for metric, value in zip(visual.HEADLINE, values):
                    self.assertAlmostEqual(table.loc[scope, metric], value, places=4, msg=f"{scope} {metric}")
            audit = pd.read_csv(w.path("controlli_coerenza_file_visuali.csv")).set_index("id")
            self.assertEqual(audit.loc["V44_AV_01", "esecuzioni_nel_file"], 2)
            # made-up data cannot be reported as equal to Table 4.5
            overall = [c for c in w.comparisons if c["grandezza"] == "MRR@5 Overall"][0]
            self.assertEqual((overall["esito"], overall["origine"]), (prov.DIVERSO, prov.SU_SALVATI))

    def test_a_failed_last_run_stops_the_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = visual_fixture(Path(tmp))
            failed = {**runs[-1], "status": "error"}
            with open(Path(tmp, visual.RESULTS), "a", encoding="utf-8") as f:
                f.write("\n" + json.dumps(failed))
            w, context = self.evaluate(tmp)
            self.assertIsNone(context)
            self.assertEqual(w.comparisons, [])
            self.assertEqual(w.outputs[-1].status, "MANCANTE")

    def test_a_ranking_of_another_question_version_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            visual_fixture(Path(tmp))
            bench = pd.read_csv(Path(tmp, visual.BENCHMARK))
            bench.loc[3, "question"] = "domanda modificata dopo il ranking"
            bench.to_csv(Path(tmp, visual.BENCHMARK), index=False)
            w, _ = self.evaluate(tmp)
            audit = pd.read_csv(w.path("controlli_coerenza_file_visuali.csv")).fillna("")
            self.assertIn("case_hash diverso", audit.iloc[3]["problemi"])

    def test_missing_files_give_no_numbers(self):
        with tempfile.TemporaryDirectory() as tmp:
            visual_fixture(Path(tmp))
            Path(tmp, visual.QRELS).unlink()
            w, context = self.evaluate(tmp)
            self.assertIsNone(context)
            self.assertEqual(w.comparisons, [])
            self.assertIn(visual.QRELS, w.outputs[-1].note)


class Latency(unittest.TestCase):
    def test_decomposition_of_a_comparison(self):
        def fn(name, start, dur):
            return {"kind": "fn", "name": name, "start": start, "dur": dur, "depth": 1}

        def qwen(name, start, dur):
            return {"kind": "qwen", "name": name, "start": start, "dur": dur, "depth": 2}

        record = {"total_s": 100.0, "timeline": [
            fn("comparison_retrieve_report", 0, 1), fn("comparison_candidate_pages", 1, 2),
            fn("comparison_dual_read", 3, 50), qwen("read_single_row", 4, 10),
            qwen("read_structured_transcription", 15, 30),
            fn("comparison_dual_read", 55, 10), qwen("read_single_row", 56, 9),
            fn("comparison_retrieve_report", 66, 1), fn("comparison_candidate_pages", 67, 3),
            qwen("final_answer_comparison", 80, 15)]}
        parts = latency.decompose(record)
        self.assertEqual((parts["readings_structured"], parts["readings_without_match"]), (50, 10))
        self.assertEqual((parts["selection_followed"], parts["selection_not_followed"]), (3, 4))
        self.assertEqual((parts["final_answer"], parts["visual_and_other"]), (15, 18))
        self.assertEqual((parts["n_structured"], parts["n_without_match"]), (1, 1))

    def test_target_years(self):
        self.assertEqual(latency.target_years("andamento dal 2023 al 2025"), [2023, 2024, 2025])
        self.assertEqual(latency.target_years("negli ultimi due esercizi"), [2024, 2025])


class ReconstructedTextRetrieval(unittest.TestCase):
    def test_a_row_is_reproduced_only_if_the_regenerated_pages_are_the_saved_ones(self):
        from unittest import mock
        from src.results import phases_05_11 as B
        base = {"id": ["T1", "T2"], "bm25_top5_identico": [True, False], "hybrid_top5_identico": [True, True]}
        cases = (({**base, "pool_pages_identico": [True, True], "selected_pages_identico": [True, True]},
                  (prov.RICOSTRUITO, prov.RICALCOLATO, prov.RICALCOLATO)),
                 (base, (prov.RICOSTRUITO, prov.RICALCOLATO, prov.RICOSTRUITO)))   # selection never compared
        for agreement, expected in cases:
            with tempfile.TemporaryDirectory() as tmp, quiet(), \
                    mock.patch.object(B.text_retrieval, "regenerate", return_value=(pd.DataFrame(), pd.DataFrame())), \
                    mock.patch.object(B.text_retrieval, "agreement", return_value=pd.DataFrame(agreement)), \
                    mock.patch.object(B, "_tables_4_3_4_4") as tables:
                B._regenerated_text_retrieval(ResultsWriter(tmp, "07"), None, None,
                                              {"qrels": None, "ranktext": None, "selection": None})
                origins = tables.call_args.args[4]
                self.assertEqual((origins["BM25"], origins["Hybrid"], origins["selection"]), expected)


class ExportWithoutData(unittest.TestCase):
    def test_missing_inputs_never_become_new_results(self):
        """With an empty Drive nothing is reported as recalculated from evaluation files."""
        from src.results.export import run
        from src.results.paths import Paths
        with tempfile.TemporaryDirectory() as tmp, quiet():
            paths = Paths(REPO, Path(tmp, "final"), Path(tmp, "tesi"))
            run(paths, ["07", "09", "10", "11", "12"])
            table = collect_provenance(paths.results)
            reproduced = table[table["esito"].isin([prov.UGUALE_RIPRODOTTO, prov.UGUALE_SU_SALVATI])]
            self.assertEqual(list(reproduced["grandezza"]), [])
            self.assertTrue((paths.results / "ambiente_esecuzione.json").is_file())


class EndToEndPreflight(unittest.TestCase):
    """The prerequisites of part C are checked without running anything."""

    @staticmethod
    def benchmark(folder: Path, routes=None):
        from src.results import e2e_preflight as P
        routes = routes or ["AT"] * 8 + ["AV"] * 7 + ["CT"] * 8 + ["CV"] * 7
        path = folder / P.BENCHMARK_RELATIVE
        path.parent.mkdir(parents=True)
        pd.DataFrame([{"id": f"E{i}", "question": f"domanda {i}", "expected_route": r, "target_years": "[2025]"}
                      for i, r in enumerate(routes)]).to_csv(path, index=False)
        return path

    def session(self, folder: Path, agent):
        pdfs = {}
        for year in (2023, 2024, 2025):
            pdfs[year] = folder / f"{year}.pdf"
            pdfs[year].write_text("x")

        class Model:
            def generate(self, *a, **k):
                raise AssertionError("Qwen non deve essere chiamato")

        class Session:
            completed = ["10_agent_orchestration"]
            data = {"agentic_financial_assistant": agent, "qwen_model": Model(), "PDF_BY_YEAR": pdfs}

            def get(self, name, default=None):
                return self.data.get(name, default)

        return Session()

    def test_the_agent_is_never_called(self):
        from src.results import e2e_preflight as P

        def agent(query, candidate_k_text=300, k_descriptions=10, max_new_tokens=300, zoom=3, show_plan=True,
                  show_visual=True):
            raise AssertionError("l'agente non deve essere chiamato")

        with tempfile.TemporaryDirectory() as tmp:
            self.benchmark(Path(tmp))
            before = sorted(str(p) for p in Path(tmp).rglob("*"))
            session = self.session(Path(tmp), agent)
            before = sorted(str(p) for p in Path(tmp).rglob("*"))
            table = P.preflight(session, Path(tmp)).set_index("controllo")
            self.assertEqual(sorted(str(p) for p in Path(tmp).rglob("*")), before)
        for name in ("parte B eseguita fino alla fase 10 in questo runtime",
                     "l'agente accetta la chiamata della CELLA 3", "benchmark delle 30 domande (CELLA 2)",
                     "i tre PDF dei bilanci (CELLA 5)"):
            self.assertEqual(table.loc[name, "esito"], P.OK, name)

    def test_a_changed_agent_signature_or_benchmark_is_reported(self):
        from src.results import e2e_preflight as P
        with tempfile.TemporaryDirectory() as tmp:
            self.benchmark(Path(tmp), routes=["AT"] * 30)
            table = P.preflight(self.session(Path(tmp), lambda query: None), Path(tmp))
        bad = set(table[table["esito"] == P.MISSING]["controllo"])
        self.assertIn("l'agente accetta la chiamata della CELLA 3", bad)
        self.assertIn("benchmark delle 30 domande (CELLA 2)", bad)
        self.assertTrue(P.summary(table).startswith("NON ancora eseguibile"))

    def test_without_a_session_nothing_is_reported_as_ready(self):
        from src.results import e2e_preflight as P
        with tempfile.TemporaryDirectory() as tmp:
            table = P.preflight(None, Path(tmp))
        self.assertTrue(P.summary(table).startswith("NON ancora eseguibile"))

    def test_the_call_matches_the_agent_of_module_10(self):
        """Static check on the real agent: the arguments used by CELLA 3 exist in its definition."""
        from src.results import e2e_preflight as P
        module = ast.parse((REPO / "src" / "operational" / "10_agent_orchestration.py").read_text(encoding="utf-8"))
        agent = next(n for n in module.body
                     if isinstance(n, ast.FunctionDef) and n.name == "agentic_financial_assistant")
        self.assertTrue(set(P.AGENT_CALL) <= {a.arg for a in agent.args.args})

    def test_every_name_used_in_part_c_is_defined_earlier(self):
        """The cells of part C are not executed: their names are resolved statically over the whole notebook."""
        import builtins
        import re
        cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
        text = ["".join(c["source"]) for c in cells]
        start = next(i for i, s in enumerate(text) if s.startswith("# Parte C"))
        known = set(dir(builtins)) | {"get_ipython", "display", "__name__"}     # provided by every notebook
        for i, cell in enumerate(cells):
            if cell["cell_type"] != "code":
                continue
            tree = ast.parse("\n".join("pass" if re.match(r"\s*[%!]", s) else s for s in text[i].split("\n")))
            defined = set()
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    defined.add(node.name)
                if isinstance(node, (ast.FunctionDef, ast.Lambda)):
                    a = node.args
                    defined |= {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs}
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                    defined.add(node.id)
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    defined |= {(a.asname or a.name).split(".")[0] for a in node.names}
                if isinstance(node, ast.ExceptHandler) and node.name:
                    defined.add(node.name)
            if i >= start:
                used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
                self.assertEqual(sorted(used - known - defined), [], f"cella {i}")
            known |= defined


class Notebook(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
        cls.text = ["".join(c["source"]) for c in cls.cells]

    def position(self, start):
        found = [i for i, s in enumerate(self.text) if s.startswith(start)]
        self.assertEqual(len(found), 1, start)
        return found[0]

    def test_order_is_b_then_a_then_c(self):
        b, a, c = (self.position(f"# Parte {x}") for x in "BAC")
        self.assertTrue(b < a < c)
        runs = [i for i, s in enumerate(self.text) if "session.run(" in s]
        exports = [i for i, s in enumerate(self.text) if s.startswith("esporta(")]
        self.assertEqual(len(runs), 8)
        self.assertTrue(max(runs) < a < min(exports) and max(exports) < c)
        for code in [f'"{i:02d}"' for i in range(13)]:
            self.assertTrue(any(f"esporta(paths, [{code}])" in self.text[i] for i in exports), code)

    def test_end_to_end_is_off_and_every_cell_is_guarded(self):
        start = self.position("# Parte C")
        code = [self.text[i] for i in range(start, len(self.cells)) if self.cells[i]["cell_type"] == "code"]
        self.assertIn("ESEGUI_LLM_JUDGE = False", code[0])
        # the second code cell only checks the prerequisites; every other one is guarded
        self.assertIn("preflight(", code[1])
        for word in ("agentic_financial_assistant(", "generate", "genai"):
            self.assertNotIn(word, code[1])
        for source in code[2:]:
            self.assertTrue(source.startswith("if not ESEGUI_LLM_JUDGE:\n    raise SystemExit"), source[:60])
        self.assertEqual(len(code), 10)      # flag, prerequisites check, CELLA 1-8
        self.assertFalse(any("ESEGUI_LLM_JUDGE = True" in s and c["cell_type"] == "code"
                             for s, c in zip(self.text, self.cells)))

    def test_cells_have_no_outputs_and_parse(self):
        import re
        for cell, source in zip(self.cells, self.text):
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])
                ast.parse("\n".join("pass" if re.match(r"\s*[%!]", line) else line for line in source.split("\n")))


if __name__ == "__main__":
    unittest.main(verbosity=1)
