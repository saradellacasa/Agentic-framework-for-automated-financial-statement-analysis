"""Tests of the corrections of 29/11. No models, no Drive, no pipeline run.

    python tools/test_namespace_e_report.py

1. every global name read by the operational modules 03-10 is defined by a module or
   by the namespace of `_bootstrap` (it catches the missing `available_years` and
   `pytesseract` of notebook cells 5 and 11);
2. the temporal routing of module 10 gives the same target years as the Colab fix
   (`available_years = get_available_years()`);
3. reports written by an earlier version of the code (no `origine` / `origin`
   column) are read without errors and never counted as reproduced;
4. part C and phase 11 present only the columns of the evaluation protocol: any other
   column of the files on Drive (here the fake `colonna_extra`) never reaches the outputs.
"""
import ast
import builtins
import contextlib
import io
import json
import re
import symtable
import sys
import tempfile
import types
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import pandas as pd  # noqa: E402

OPERATIONAL = sorted((REPO / "src" / "operational").glob("[0-9][0-9]_*.py"))
NOTEBOOK = REPO / "notebooks" / "thesis_pipeline_and_results.ipynb"


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


def bootstrap(years=(2025, 2023, 2024)):
    from src import full_pipeline as fp
    tmp = Path(tempfile.mkdtemp())
    (tmp / "documents_registry.json").write_text(json.dumps({str(y): {"year": y} for y in years}))
    return fp._bootstrap(REPO, tmp, tmp, None)


def function_from(module: Path, name: str, namespace: dict):
    """Execute only the definition of `name` from an operational module, in `namespace`."""
    tree = ast.parse(module.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(module), "exec"), namespace)
    return namespace[name]


def _scopes(table):
    yield table
    for child in table.get_children():
        yield from _scopes(child)


class SharedNamespace(unittest.TestCase):
    def test_every_global_name_of_the_modules_is_defined(self):
        ctx = bootstrap()
        ctx.update({"ARTIFACTS_DIR": None, "VISUAL_ROOT": None, "Path": Path, "__file__": "",
                    "INTENT_MODEL_DIR": None, "TOPIC_MODEL_DIR": None, "TOPIC_TOKENIZER_DIR": None})
        bound, used = set(ctx) | set(dir(builtins)), {}
        dynamic = set()
        for path in OPERATIONAL:
            source = path.read_text(encoding="utf-8")
            # module 10 keeps the previous versions of some functions as globals()[f"_{name}_v11"] / _v12
            for suffix in re.findall(r'globals\(\)\[f"_\{_name\}_(v1\d)"\]\s*=', source):
                dynamic.add(suffix)
            top = symtable.symtable(source, str(path), "exec")
            bound |= {s.get_name() for s in top.get_symbols() if s.is_assigned() or s.is_imported()}
            for scope in _scopes(top):
                for s in scope.get_symbols():
                    if scope.get_type() != "module" and s.is_declared_global() and s.is_assigned():
                        bound.add(s.get_name())
                    if s.is_referenced() and (scope.get_type() == "module" or s.is_global()):
                        used.setdefault(s.get_name(), set()).add(path.name)
        missing = {n: sorted(m) for n, m in used.items() if n not in bound
                   and not any(re.fullmatch(rf"_\w+_{v}", n) for v in dynamic)}
        self.assertEqual(missing, {})

    def test_the_namespace_provides_the_names_of_cells_5_and_11(self):
        ctx = bootstrap()
        self.assertEqual(ctx["available_years"], [2023, 2024, 2025])
        self.assertEqual(ctx["pytesseract"].__name__, "pytesseract")

    def test_localize_tables_on_page_reads_pytesseract_from_the_namespace(self):
        ctx = bootstrap()
        fn = function_from(REPO / "src" / "operational" / "09_visual_retrieval.py", "localize_tables_on_page", ctx)
        self.assertIs(fn.__globals__["pytesseract"], ctx["pytesseract"])

    def test_temporal_routing_is_the_one_of_the_colab_fix(self):
        """`available_years` from the registry gives the same plan as `get_available_years()` on df_kb."""
        from src import full_pipeline as fp
        ctx = bootstrap()
        kb = pd.DataFrame({"year": [2023] * 3 + [2024] * 2 + [2025, "2025", None]})
        ctx["df_kb"] = kb
        colab = dict(ctx)
        get_years = function_from(REPO / "src" / "operational" / "07_hybrid_retrieval.py", "get_available_years",
                                  colab)
        colab["available_years"] = get_years()            # the temporary fix used on Colab
        module = REPO / "src" / "operational" / "10_agent_orchestration.py"
        ours, theirs = function_from(module, "get_agent_target_years", ctx), \
            function_from(module, "get_agent_target_years", colab)
        queries = ["Qual è il risultato della gestione Vita?", "Premi lordi nel 2024",
                   "Confronta il 2023 con il 2025", "Utile del 2021", "Dal 2024 al 2021 e 2025"]
        for q in queries:
            self.assertEqual(ours(q), theirs(q), q)
        self.assertEqual(ours(queries[0])["target_years"], [2025])
        self.assertEqual(ours(queries[3])["unavailable_years"], [2021])
        fp._check_available_years(ctx)                    # same years: no error

    def test_registry_and_knowledge_base_with_different_years_stop_the_run(self):
        from src import full_pipeline as fp
        from src.drive_inputs import InputError
        ctx = bootstrap()
        ctx["df_kb"] = pd.DataFrame({"year": [2023, 2024]})
        with self.assertRaises(InputError):
            fp._check_available_years(ctx)

    def test_both_runners_check_the_years_after_stage_03(self):
        for path in (REPO / "src" / "full_pipeline.py", REPO / "src" / "phases.py"):
            self.assertIn("_check_available_years(ctx)", path.read_text(encoding="utf-8"), path.name)

    def test_the_operational_modules_are_not_changed(self):
        """The fix is in the namespace: modules 09 and 10 still have no definition of these names."""
        for name, module in (("pytesseract", "09_visual_retrieval.py"), ("available_years", "10_agent_orchestration.py")):
            source = (REPO / "src" / "operational" / module).read_text(encoding="utf-8")
            self.assertIsNone(re.search(rf"^\s*(import {name}\b|{name}\s*=)", source, re.M), module)


class OldReports(unittest.TestCase):
    def write_old_phase(self, root: Path, folder="05_topic_classifier"):
        d = root / folder
        d.mkdir(parents=True)
        pd.DataFrame({"grandezza": ["accuracy"], "tesi": [0.9], "esecuzione": [0.9],
                      "esito": ["uguale: riprodotto"]}).to_csv(d / "confronto_tesi.csv", index=False)
        pd.DataFrame({"phase": ["05"], "name": ["vecchio"], "status": ["GENERATO"]}).to_csv(
            d / "stato_output.csv", index=False)

    def test_an_old_report_is_read_and_never_counted_as_reproduced(self):
        from src.results import provenance as prov
        from src.results.core import collect_provenance, write_global_index
        from src.results.export import mixed_runs
        with tempfile.TemporaryDirectory() as tmp, quiet():
            self.write_old_phase(Path(tmp))
            table = collect_provenance(tmp)
            self.assertEqual(list(table["origine"]), [prov.NON_DICHIARATA])
            self.assertEqual(list(table["esito"]), [prov.STORICO_SENZA_ORIGINE])
            self.assertEqual(list(table["esito_dichiarato"]), ["uguale: riprodotto"])   # kept, not rewritten
            self.assertNotIn(prov.UGUALE_RIPRODOTTO, set(table["esito"]))
            index = write_global_index(tmp)
            self.assertEqual(list(index["origin"]), [prov.NON_DICHIARATA])
            self.assertTrue(any("versione precedente" in w for w in mixed_runs(table)))
        self.assertNotIn(prov.NON_DICHIARATA, prov.ORIGINS)      # no new output can declare it

    def test_a_new_report_beside_an_old_one_keeps_its_origin(self):
        from src.results import provenance as prov
        from src.results.core import ResultsWriter, collect_provenance
        with tempfile.TemporaryDirectory() as tmp, quiet():
            self.write_old_phase(Path(tmp))
            w = ResultsWriter(tmp, "06")
            w.compare("n", 300, 300, origin=prov.RICALCOLATO)
            w.finish()
            table = collect_provenance(tmp).set_index("fase")
            self.assertEqual(table.loc["06_intent_classifier", "esito"], prov.UGUALE_RIPRODOTTO)
            self.assertEqual(table.loc["05_topic_classifier", "origine"], prov.NON_DICHIARATA)

    def test_show_phase_reads_an_old_report(self):
        import types
        from unittest import mock
        from src.results.export import show_phase
        shown = []
        with tempfile.TemporaryDirectory() as tmp, quiet(), \
                mock.patch("IPython.display.display", lambda df: shown.append(df)):
            self.write_old_phase(Path(tmp))
            show_phase(types.SimpleNamespace(results=Path(tmp)), "05")
        self.assertEqual(list(shown[-1]["esito"]), ["report storico senza origine: non verificabile"])


class FinalBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
        text = ["".join(c["source"]) for c in cells]
        start = next(i for i, s in enumerate(text) if s.startswith("# Part C"))
        cls.code = [s for s, c in zip(text[start:], cells[start:]) if c["cell_type"] == "code"]

    def test_checkpoint_keys_and_run_version(self):
        cell3 = next(s for s in self.code if "# CELL 3" in s)
        self.assertIn("for k in ['id','question','expected_route','target_years']", cell3)
        self.assertIn("RUN_VERSION = 'final_pipeline_v1_benchmark_30'", cell3)
        self.assertIn("completed={k for k,v in prior.items() if v.get('status')=='completed'}", cell3)

    def test_the_presented_tables_keep_only_the_protocol_columns(self):
        from src.results import phases_05_11 as B
        df = pd.DataFrame({"id": ["AT01"], "question": ["q"], "colonna_extra": ["a"], "correctness": [4]})
        clean, left = B.presented_view(df, "scores")
        self.assertEqual(list(clean.columns), ["id", "question", "correctness"])
        self.assertEqual(left, ["colonna_extra"])

    def test_phase_11_presents_no_trace_and_keeps_the_history_apart(self):
        import types
        from src.results import phases_05_11 as B
        from src.results import thesis_reference as T
        with tempfile.TemporaryDirectory() as tmp, quiet():
            v3 = Path(tmp) / "evaluation" / "e2e_thesis_corrected_v3"
            v3.mkdir(parents=True)
            routes = ["AT"] * 8 + ["AV"] * 7 + ["CT"] * 8 + ["CV"] * 7
            ids = [f"{r}{i:02d}" for i, r in enumerate(routes)]
            origin = ["a"] * 25 + ["b"] * 5
            scores = pd.DataFrame({"id": ids, "route": routes, "colonna_extra": origin, "correctness": 4,
                                   "faithfulness": 3, "completeness": 4, "citation_quality": 5})
            scores.to_csv(v3 / "judge_scores_30_v3.csv", index=False)
            pd.DataFrame({"id": ids, "question": [f"domanda {i}" for i in ids], "expected_route": routes,
                          "target_years": "[2025]", "colonna_extra": origin}).to_csv(v3 / "benchmark_30_v3.csv",
                                                                                   index=False)
            pd.DataFrame({"id": ids, "colonna_extra": origin}).to_csv(v3 / "provenance_30_v3.csv", index=False)
            pd.DataFrame({"route": ["AT"], "colonna_extra": ["a"]}).to_csv(v3 / "judge_summary_v3.csv", index=False)
            with (v3 / "judgments_30_v3.jsonl").open("w") as f:
                for i, o in zip(ids, origin):
                    f.write(json.dumps({"id": i, "model": T.JUDGE_MODEL, "judge_version": T.JUDGE_VERSION,
                                        "judgment_origin": o, "scores": {"correctness": 4, "faithfulness": 3,
                                        "completeness": 4, "citation_quality": 5}}) + "\n")
            paths = types.SimpleNamespace(evaluation=Path(tmp) / "evaluation", results=Path(tmp) / "risultati")
            B.export_11_end_to_end(paths)
            folder = next(paths.results.glob("11_*"))
            text = "".join(f.read_text(encoding="utf-8", errors="ignore") for f in folder.rglob("*")
                           if f.is_file() and f.suffix in (".csv", ".md", ".txt", ".json"))
            self.assertNotIn("colonna_extra", text)
            self.assertIn("una parte dei 30 giudizi", text)
            kept = paths.results / "_tracciabilita" / "11_end_to_end"
            self.assertEqual(sorted(f.name for f in kept.iterdir()),
                             ["colonne_non_presentate.txt", "judge_summary_v3.csv", "provenance_30_v3.csv",
                              "provenienza_dei_giudizi.csv"])
            self.assertEqual(pd.read_csv(folder / "punteggi_gemini_30.csv")["correctness"].tolist(), [4] * 30)
            self.assertEqual(pd.read_csv(v3 / "judge_scores_30_v3.csv")["colonna_extra"].tolist(), origin)  # Drive untouched


class PartCCells(unittest.TestCase):
    """CELL 2 and CELL 3 of the notebook executed with a fake agent: no model, no Drive, no GPU."""

    @classmethod
    def setUpClass(cls):
        cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
        text = ["".join(c["source"]) for c in cells]
        guard = re.compile(r"^if not RUN_LLM_JUDGE:\n    raise SystemExit\(.*\)\n")
        cls.cell = {n: guard.sub("", next(s for s in text if f"# CELL {n} |" in s)) for n in (2, 3)}

    def namespace(self, tmp: Path, agent):
        import datetime as dt
        import hashlib
        import os
        import shutil
        import time
        import traceback
        base = tmp / "evaluation"
        bench = base / "e2e_thesis_corrected_v3" / "benchmark_30_v3.csv"
        bench.parent.mkdir(parents=True)
        routes = ["AT"] * 8 + ["AV"] * 7 + ["CT"] * 8 + ["CV"] * 7
        pd.DataFrame({"id": [f"{r}{i:02d}" for i, r in enumerate(routes)],
                      "question": [f"domanda {i}" for i in range(30)], "expected_route": routes,
                      "target_years": "[2025]", "task_type": "lookup", "reference_pages": "{}",
                      "colonna_extra": ["a"] * 25 + ["b"] * 5}).to_csv(bench, index=False)
        run = base / "run"
        run.mkdir()
        session = types.SimpleNamespace(get=lambda name, default=None: {"compute_dtype": "torch.float16"}.get(name))
        return {"BASE": base, "RUN": run, "session": session, "agentic_financial_assistant": agent,
                "pd": pd, "json": json, "re": re, "os": os, "time": time, "hashlib": hashlib, "shutil": shutil,
                "traceback": traceback, "Path": Path, "datetime": dt.datetime, "timezone": dt.timezone,
                "_dt": dt.datetime, "display": lambda *a, **k: None}

    def run_cells(self, ns, *numbers):
        with quiet():
            for n in numbers:
                exec(compile(self.cell[n], f"CELL {n}", "exec"), ns)

    def test_an_intercepted_oom_is_never_a_valid_answer_and_the_resume_has_no_duplicates(self):
        from unittest import mock
        counter = {"ooms": 0}
        failing = {"AT00": "swallowed", "AV08": "raised"}

        def agent(query, max_new_tokens, show_plan, show_visual):
            cid = state["ids"][query]
            kind = failing.get(cid)
            if kind:
                counter["ooms"] += 1             # as the CUDA allocator does when it raises OutOfMemoryError
                if kind == "raised":
                    raise RuntimeError("CUDA out of memory")
            return {"answer": f"risposta a {query}", "route": "annual", "plan": {"visual_mode": "none"}}

        cuda = mock.patch.multiple("torch.cuda", is_available=lambda: True, get_device_name=lambda *a: "Tesla T4",
                                   memory_stats=lambda: {"num_ooms": counter["ooms"]},
                                   reset_peak_memory_stats=lambda *a: None, max_memory_allocated=lambda *a: 2 ** 30,
                                   memory_reserved=lambda *a: 2 ** 31)
        with tempfile.TemporaryDirectory() as tmp, cuda:
            ns = self.namespace(Path(tmp), agent)
            state = {"ids": {}}
            self.run_cells(ns, 2)
            state["ids"] = {q: i for i, q in zip(ns["df_cases"]["id"], ns["df_cases"]["question"])}
            self.run_cells(ns, 3)
            latest = ns["read_latest"](ns["QWEN_PATH"])
            self.assertEqual(latest["AT00"]["status"], "error")                  # OOM swallowed by the pipeline
            self.assertEqual(latest["AT00"]["generated_answer"], "")
            self.assertEqual(latest["AT00"]["discarded_answer"], "risposta a domanda 0")
            self.assertEqual(latest["AV08"]["status"], "error")                  # OOM raised to the cell
            self.assertEqual(sum(v["status"] == "completed" for v in latest.values()), 28)
            self.assertTrue(all("colonna_extra" not in v for v in latest.values()))
            # resume: only the two failed questions are generated again
            failing.clear()
            calls = []
            ns["agentic_financial_assistant"] = lambda **kw: calls.append(kw["query"]) or agent(**kw)
            self.run_cells(ns, 2, 3)
            self.assertEqual(sorted(calls), ["domanda 0", "domanda 8"])
            lines = [json.loads(x) for x in ns["QWEN_PATH"].read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(lines), 32)                                      # append only: nothing lost
            latest = ns["read_latest"](ns["QWEN_PATH"])
            self.assertEqual(len(latest), 30)
            self.assertTrue(all(v["status"] == "completed" for v in latest.values()))

    def test_a_folder_of_another_protocol_version_is_refused_and_left_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns = self.namespace(Path(tmp), lambda **kw: self.fail("l'agente non deve essere chiamato"))
            self.run_cells(ns, 2)
            row = ns["df_cases"].iloc[0]
            old = {"id": row.id, "run_version": "altra_versione", "status": "completed",
                   "case_hash": None}
            path = ns["RUN"] / "qwen_responses_30.jsonl"
            exec(compile(self.cell[3].split("prior=read_latest")[0], "CELL 3 (definitions)", "exec"), ns)
            old["case_hash"] = ns["case_sha"](row)
            path.write_text(json.dumps(old) + "\n", encoding="utf-8")
            before = path.read_bytes()
            with self.assertRaises(AssertionError) as err:
                self.run_cells(ns, 3)
            self.assertIn("use a new folder", str(err.exception))
            self.assertEqual(path.read_bytes(), before)

    def test_cella_2_keeps_the_previous_manifest_and_leaves_drive_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns = self.namespace(Path(tmp), None)
            bench = ns["BASE"] / "e2e_thesis_corrected_v3" / "benchmark_30_v3.csv"
            before = bench.read_bytes()
            ns["shutil"].copy2(bench, ns["RUN"] / "frozen_manifest_30.csv")    # as written by the old CELL 2
            self.run_cells(ns, 2)
            self.assertEqual(bench.read_bytes(), before)
            frozen = pd.read_csv(ns["RUN"] / "frozen_manifest_30.csv", encoding="utf-8-sig")
            self.assertNotIn("colonna_extra", frozen.columns)
            kept = list((ns["RUN"] / "tracciabilita").iterdir())
            self.assertEqual(len(kept), 1)
            self.assertEqual(kept[0].read_bytes(), before)
            self.assertEqual(list(frozen["question"]), list(pd.read_csv(bench)["question"]))


class GpuPreflight(unittest.TestCase):
    def test_the_inventory_lists_each_model_once_and_moves_nothing(self):
        import torch
        from src.results import e2e_preflight as P
        model = torch.nn.Linear(256, 256)
        before = [t.data_ptr() for t in model.parameters()]
        rows = P.gpu_inventory({"deberta_classifier": model, "model": model, "x": 1, "t": torch.zeros(3)})
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["nomi"], "deberta_classifier, model")
        self.assertEqual(rows[0]["MB_su_gpu"], 0)
        self.assertAlmostEqual(rows[0]["MB"], (256 * 256 + 256) * 4 / 1024 ** 2, places=1)
        self.assertEqual([t.data_ptr() for t in model.parameters()], before)

    def test_a_gpu_without_bfloat16_is_reported_as_different_from_the_thesis(self):
        from src.results import e2e_preflight as P
        table = pd.DataFrame([{"controllo": "a", "esito": P.OK}, {"controllo": "GPU bf16", "esito": P.DIFFERENT}])
        self.assertTrue(P.summary(table).startswith("Eseguibile, ma NON nell'ambiente della tesi"))
        table.loc[2] = {"controllo": "PDF", "esito": P.MISSING}
        self.assertTrue(P.summary(table).startswith("NON ancora eseguibile"))


if __name__ == "__main__":
    unittest.main(verbosity=1)
