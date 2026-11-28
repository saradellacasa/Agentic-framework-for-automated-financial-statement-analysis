"""Where the existing artifacts live (same layout used by the working Colab run)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .. import drive_inputs as di


@dataclass
class Paths:
    project: Path                                   # /content/Agentic-framework-...
    final: Path = Path("/content/drive/MyDrive/TESI FINAL")
    tesi: Path = Path("/content/drive/MyDrive/TESI")

    def __post_init__(self):
        self.project, self.final, self.tesi = Path(self.project), Path(self.final), Path(self.tesi)

    @property
    def processed(self):        # stage-2 checkpoints (backed up by the Colab run)
        return self.final / "processed"

    @property
    def local_processed(self):  # same files restored inside the repo clone
        return self.project / "data" / "processed"

    @property
    def corrected_pages(self):  # corrected segmentation: the stage-2 input of the pipeline
        return di.corrected_pages_path(self.final)

    @property
    def intent_dir(self):       # original Intent classifier of the thesis (read only)
        return di.intent_checkpoint_dir(self.tesi)

    @property
    def artifacts(self):        # df_kb.pkl and FAISS indexes built with the corrected inputs
        return self.final / di.RUN_ARTIFACTS_NAME

    @property
    def legacy_artifacts(self):  # previous run: kept untouched, its KB and indexes are not reused
        return self.final / "artifacts"

    @property
    def topic_model(self):      # Topic model used until now: kept only if identical to the original
        return di.current_topic_dir(self.final)

    @property
    def topic_original_dir(self):  # original Topic classifier of the thesis (read only)
        return di.topic_checkpoint_dir(self.tesi)

    @property
    def inputs(self):
        return self.final / "inputs"

    @property
    def logs(self):             # logs of the runs made with the corrected inputs
        return self.final / di.RUN_LOGS_NAME

    @property
    def legacy_logs(self):      # previous run: only for values that do not depend on the sections
        return self.final / "logs"

    @property
    def visual(self):           # screening, visual KB, table maps (--visual-dir of the run)
        return self.tesi

    @property
    def evaluation(self):       # thesis evaluation files (chapter 4)
        return self.tesi / "evaluation"

    @property
    def final_artifacts(self):  # classifiers/configs saved by the original notebook (cells 233-235)
        return self.tesi / "final_artifacts"

    @property
    def results(self):          # output of this exporter
        return self.final / di.RUN_RESULTS_NAME

    def processed_file(self, name):
        """Prefer the Drive backup, fall back to the copy restored in the repo clone."""
        for folder in (self.processed, self.local_processed):
            p = folder / name
            if p.exists():
                return p
        return None
