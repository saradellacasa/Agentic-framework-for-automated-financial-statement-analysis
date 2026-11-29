"""Run the operational stages 03-10 one at a time inside a notebook.

`src.full_pipeline.run_until` executes the eight operational modules in a single
shared namespace and in a fixed order. This module does exactly the same, but
lets the Colab notebook call one stage per cell, so that the output of each
phase appears under its own heading.

Nothing in the algorithms changes:
- the modules in `src/operational/` are read and executed as they are, with the
  same `exec(compile(...), ctx)` call used by `full_pipeline.run_until`;
- the namespace is built by the same helpers (`_storage`, `_sync_processed`,
  `_check_pdfs`, `_bootstrap`) imported from `src.full_pipeline`;
- after each stage the same files are written (`df_kb.pkl`,
  `text_index.faiss`, `visual_index.faiss`, `execution_status.json`,
  `last_completed_stage.txt`).

The Drive inputs of `src.drive_inputs` (corrected segmentation, original Intent
and Topic classifiers) are checked when the session is created; after stage 03 the
chunk counts must be those of the thesis, before df_kb.pkl is written.

Guards, because the user asked that nothing already done be redone:
- before stage 05 the Topic comparison is repeated and must give the same choice;
- stage 06 is refused if the original Intent checkpoint does not pass its checks
  (neither module can train);
- stage 09 is refused if the saved screening or the visual description KB is
  incomplete (otherwise the module would call Qwen on hundreds of pages).
The guards only stop the run; they never change what a stage does.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from . import drive_inputs as di
from . import full_pipeline as fp

STAGES = list(fp.STAGES)

# Expected screening size per year (pages of each PDF, thesis Table 3.1).
EXPECTED_SCREENING = {2023: 309, 2024: 314, 2025: 316}
# Visual description KB size reported in thesis section 3.6.1 (598 candidates).
MIN_VISUAL_DESCRIPTIONS = 598


class _tee:
    """Copy stdout to a log file (append) while a stage runs; no-op without a path."""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        import sys
        if self.path is None:
            return self
        self._fh = open(self.path, "a", encoding="utf-8")
        self._old = sys.stdout
        old, fh = self._old, self._fh

        class _T:
            def write(self, s):
                old.write(s)
                fh.write(s)
                return len(s)

            def flush(self):
                old.flush()
                fh.flush()

            def __getattr__(self, item):
                return getattr(old, item)

        sys.stdout = _T()
        return self

    def __exit__(self, *exc):
        import sys
        if self.path is not None:
            sys.stdout = self._old
            self._fh.close()
        return False


class PipelineSession:
    """Shared execution context for stages 03-10, filled one stage at a time."""

    def __init__(self, project: str | Path = ".", artifacts_dir: str | Path = "data/artifacts",
                 visual_dir: str | Path | None = None, processed: str = "data/processed",
                 datasets: str = "data/datasets", drive_root: str | None = None,
                 guards: bool = True, log_dir: str | Path | None = None,
                 topic_model_dir: str | Path | None = None, pages_path: str | Path | None = None,
                 intent_dir: str | Path | None = None, intent_sha256: str | None = None,
                 topic_original_dir: str | Path | None = None):
        project = Path(project).resolve()
        self.project = project
        self.processed = (project / processed).resolve()
        self.datasets = (project / datasets).resolve()
        df_pages, pages_report, intent_report, topic_report = fp._verify_inputs(
            self.processed, pages_path, intent_dir, intent_sha256, topic_original_dir, topic_model_dir)
        self.inputs_report = {"pages": pages_report, "intent": intent_report, "topic": topic_report}
        self.pages_path = Path(pages_report["path"])
        self.intent_dir = Path(intent_report["path"])
        self.intent_sha256 = intent_sha256
        output, visual_root, durable_root = fp._storage(
            project, str(artifacts_dir), str(visual_dir) if visual_dir else None, drive_root)
        di.bind_artifacts_dir(output, pages_report, intent_report, topic_report)
        if durable_root is not None:
            fp._sync_processed(self.processed, durable_root / "processed")
        fp._check_pdfs(project, self.processed)
        self.ctx = fp._bootstrap(project, self.processed, self.datasets, df_pages)
        self.ctx.update({"ARTIFACTS_DIR": output, "VISUAL_ROOT": visual_root, "Path": Path,
                         **fp._classifier_context(intent_report, topic_report)})
        self.artifacts_dir = output
        self.visual_root = visual_root
        self.guards = guards
        self.completed: list[str] = []
        # One log file per session, same name pattern as the Colab run (pipeline_*.log),
        # so that src.results can split it by stage.
        self.log_path = None
        if log_dir is not None:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            self.log_path = Path(log_dir) / f"pipeline_{datetime.now():%Y%m%d_%H%M%S}.log"
        print(f"Persistent artifacts directory: {output}", flush=True)
        print(f"Visual files directory: {visual_root}", flush=True)

    # ------------------------------------------------------------------
    @property
    def next_stage(self) -> str | None:
        return STAGES[len(self.completed)] if len(self.completed) < len(STAGES) else None

    def __getitem__(self, name):
        return self.ctx[name]

    def get(self, name, default=None):
        return self.ctx.get(name, default)

    # ------------------------------------------------------------------
    def check_guards(self, name: str) -> None:
        """Stop before a stage that would redo training or visual screening."""
        if name == "05_topic_classifier":
            before = self.inputs_report["topic"]
            now = di.select_topic_checkpoint(before["original_path"], before["current_path"])
            keys = ("use", "path", "original_weights_sha256", "current_weights_sha256")
            if any(now[k] != before[k] for k in keys):
                raise di.InputError("Topic classifier: i modelli su Drive sono cambiati dall'avvio della sessione. "
                                    "Riavvia la sessione e riesegui la verifica degli input.")
        if name == "06_intent_classifier":
            di.check_intent_checkpoint(self.intent_dir,
                                       retrained_dir=di.retrained_intent_dir(self.pages_path.parent.parent),
                                       expected_sha256=self.intent_sha256)
        if name == "09_visual_retrieval":
            import pandas as pd
            for year, expected in EXPECTED_SCREENING.items():
                path = Path(self.visual_root) / f"visual_page_screening_{year}.csv"
                if not path.exists():
                    raise RuntimeError(f"Screening {year} mancante ({path}): la fase 09 lo rifarebbe con Qwen.")
                df = pd.read_csv(path)
                valid = df["screening_output"].notna() & df["screening_output"].astype(str).str.strip().ne("")
                if len(df) != expected or df["page"].nunique() != expected or not valid.all():
                    raise RuntimeError(f"Screening {year} incompleto ({len(df)}/{expected}): fase 09 interrotta.")
            kb = Path(self.visual_root) / "visual_descriptions_kb.csv"
            if not kb.exists():
                raise RuntimeError(f"Visual description KB mancante ({kb}): fase 09 interrotta.")
            n = len(pd.read_csv(kb))
            if n < MIN_VISUAL_DESCRIPTIONS:
                raise RuntimeError(f"Visual description KB incompleta ({n} righe < {MIN_VISUAL_DESCRIPTIONS}): "
                                   "la fase 09 descriverebbe le pagine mancanti con Qwen. Interrotta.")

    # ------------------------------------------------------------------
    def run(self, name: str):
        """Execute one operational module, in the order of `full_pipeline.STAGES`."""
        if name not in STAGES:
            raise ValueError(f"Stage sconosciuto: {name}. Stage validi: {STAGES}")
        if name in self.completed:
            raise RuntimeError(
                f"{name} è già stato eseguito in questa sessione. Rieseguirlo modificherebbe lo stato "
                "condiviso tra le fasi: per ripartire usa Runtime > Riavvia sessione e riesegui dall'inizio.")
        if name != self.next_stage:
            raise RuntimeError(f"Ordine delle fasi: prima di {name} va eseguito {self.next_stage}.")
        if self.guards:
            self.check_guards(name)

        import faiss
        import pandas as pd

        path = Path(fp.__file__).parent / "operational" / f"{name}.py"
        self.ctx["__file__"] = str(path)
        previous_cwd = os.getcwd()
        os.chdir(self.project)  # same working directory as `python -m src.full_pipeline`
        with _tee(self.log_path):
            print(f"\n{'=' * 72}\nRunning stage {name}\n{'=' * 72}", flush=True)
            try:
                exec(compile(path.read_text(encoding="utf8"), str(path), "exec"), self.ctx)
            finally:
                os.chdir(previous_cwd)

        output = Path(self.artifacts_dir)
        ctx = self.ctx
        if name == "03_knowledge_base":
            di.check_chunk_counts(ctx["df_kb_before_cleaning"], ctx["df_kb_excluded"], ctx["df_kb"])
            fp._check_available_years(ctx)
        if name == "03_knowledge_base" and isinstance(ctx.get("df_kb"), pd.DataFrame):
            ctx["df_kb"].to_pickle(output / "df_kb.pkl")
        if name == "04_text_index" and "index" in ctx:
            faiss.write_index(ctx["index"], str(output / "text_index.faiss"))
        if name == "09_visual_retrieval" and "visual_index" in ctx:
            faiss.write_index(ctx["visual_index"], str(output / "visual_index.faiss"))
        manifest_path = output / "execution_status.json"
        status = json.loads(manifest_path.read_text(encoding="utf8")) if manifest_path.exists() else {}
        status[name] = {"state": "completed", "timestamp_utc": datetime.now(timezone.utc).isoformat()}
        manifest_path.write_text(json.dumps(status, indent=2), encoding="utf8")
        (output / "last_completed_stage.txt").write_text(name, encoding="utf8")
        self.completed.append(name)
        print(f"\n[OK] {name} completato.", flush=True)
        return self
