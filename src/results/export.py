"""Build TESI FINAL/risultati_tesi_segmentazione_corretta/ from the files that already exist.

    python -m src.results.export --fasi 00-11                 # all phases
    python -m src.results.export --fasi 05,06 --verifica-modelli

Nothing in processed/, artifacts/, TESI/ or TESI/evaluation/ is modified.
Each phase is independent: an error in one phase is recorded and the others go on,
except when a Drive input does not pass its checks: that interrupts the export.
"""
from __future__ import annotations

import argparse
import traceback
from pathlib import Path

from ..drive_inputs import InputError
from .core import PHASES, ResultsWriter, write_global_index
from .paths import Paths
from . import phases_01_04 as A
from . import phases_05_11 as B

HISTORICAL_07 = ("grid_search", "validazione_ab", "tabella_3_2", "soglia", "soglia_sintesi")
HISTORICAL_09 = ("figura_3_5",)


def _parse(spec: str):
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += [f"{i:02d}" for i in range(int(a), int(b) + 1)]
        elif part:
            out.append(f"{int(part):02d}")
    return [p for p in out if p in PHASES]


def run(paths: Paths, phases=("00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11"),
        verify_models: bool = False, run_eda: bool = True):
    import matplotlib
    jobs = {
        "00": lambda: A.export_00_inventory(paths, extra_expected=[
            ("07", "evaluation", "QRELS_60_CT_CORREZIONI_PDF_CONFERMATE.csv", "ground truth retrieval testuale"),
            ("07", "evaluation", "retrieval_source_judgments_900_provisional.csv", "ranking BM25/Hybrid salvati"),
            ("07", "evaluation", "text_evidence_selection_results.csv", "pool e selezione finale"),
            ("09", "evaluation", "visual_retrieval_benchmark_30_revisionato.csv", "benchmark retrieval visuale"),
            ("09", "evaluation", "visual_retrieval_results_30.jsonl", "risultati retrieval visuale"),
            ("10", "tesi", "routing_benchmark_120_verifica_bilanci.csv", "benchmark routing 120"),
            ("10", "evaluation", "routing_predictions_provisional.csv", "predizioni routing salvate"),
            ("11", "evaluation", "e2e_thesis_corrected_v3/judge_scores_30_v3.csv", "punteggi Gemini V3 (Tab. 4.6)"),
            ("11", "evaluation", "e2e_thesis_corrected_v3/benchmark_30_v3.csv", "30 domande end-to-end della tesi"),
            ("11", "evaluation", "e2e_showcase_4_5_4/showcase_15_v3_runs.jsonl", "casi di studio 4.5.4"),
            ("05", "final_artifacts", "classifiers/topic/config.json", "topic classifier della tesi"),
            ("06", "final_artifacts", "classifiers/intent/config.json", "intent classifier della tesi"),
        ]),
        "01": lambda: A.export_01_import(paths),
        "02": lambda: A.export_02_extraction(paths, run_eda=run_eda),
        "03": lambda: A.export_03_knowledge_base(paths),
        "04": lambda: A.export_04_text_index(paths),
        "05": lambda: B.export_05_topic(paths, verify_models=verify_models),
        "06": lambda: B.export_06_intent(paths, verify_models=verify_models),
        "07": lambda: B.export_07_retrieval(paths, historical_keys=HISTORICAL_07),
        "08": lambda: B.export_08_generation(paths),
        "09": lambda: B.export_09_visual(paths, historical_keys=HISTORICAL_09),
        "10": lambda: B.export_10_routing(paths),
        "11": lambda: B.export_11_end_to_end(paths),
    }
    paths.results.mkdir(parents=True, exist_ok=True)
    report = {}
    for ph in phases:
        print(f"\n=== {PHASES[ph]} ===", flush=True)
        try:
            jobs[ph]()
            report[ph] = "ok"
        except InputError:
            raise
        except Exception as exc:  # keep going: one missing input must not block the other phases
            import matplotlib.pyplot as plt
            plt.close("all")
            w = ResultsWriter(paths.results, ph)
            w.add("Esportazione della fase", "MANCANTE", note=f"errore: {type(exc).__name__}: {exc}")
            w.save_text(traceback.format_exc(), "errore_esportazione.txt")
            w.finish()
            report[ph] = f"errore: {exc}"
            print(f"[ERRORE] fase {ph}: {type(exc).__name__}: {exc}", flush=True)
    write_global_index(paths.results)
    return report


def show_phase(paths: Paths, code: str):
    """Short summary in the notebook: status of each output and comparison with the thesis."""
    import pandas as pd
    from IPython.display import display
    folder = paths.results / PHASES[code]
    print(f"Cartella su Drive: {folder}")
    print(f"Da aprire: report_fase_{code}.pdf (riepilogo), LEGGIMI.md, file PNG/CSV\n")
    st = folder / "stato_output.csv"
    if st.exists():
        df = pd.read_csv(st).fillna("")
        display(df[["status", "name", "files", "note"]])
    cmp_ = folder / "confronto_tesi.csv"
    if cmp_.exists():
        c = pd.read_csv(cmp_)
        n_diff = int((c["esito"] == "DIVERSO").sum())
        print(f"\nConfronto con la tesi: {int((c['esito'] == 'uguale').sum())} uguali, {n_diff} diversi")
        display(c[c["esito"] != "uguale"] if n_diff else c.head(0))


def main():
    ap = argparse.ArgumentParser(description="Esporta i risultati della tesi in TESI FINAL/risultati_tesi_segmentazione_corretta")
    ap.add_argument("--project", default=".")
    ap.add_argument("--final", default="/content/drive/MyDrive/TESI FINAL")
    ap.add_argument("--tesi", default="/content/drive/MyDrive/TESI")
    ap.add_argument("--fasi", default="00-11")
    ap.add_argument("--verifica-modelli", action="store_true",
                    help="inferenza dei classificatori salvati sul test set (nessun addestramento)")
    ap.add_argument("--senza-eda", action="store_true")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    paths = Paths(Path(a.project).resolve(), Path(a.final), Path(a.tesi))
    print(run(paths, _parse(a.fasi), verify_models=a.verifica_modelli, run_eda=not a.senza_eda))


if __name__ == "__main__":
    main()
