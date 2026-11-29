"""Build TESI FINAL/risultati_tesi_segmentazione_corretta/: results, comparisons and provenance.

    python -m src.results.export --fasi 00-12                 # all phases
    python -m src.results.export --fasi 05,06                 # classifiers: inference only
    python -m src.results.export --fasi 05,06 --senza-verifica-modelli

From the notebook, after part B, pass the pipeline session: the calibration, the
textual and visual rankings and the routing are then executed again (no Qwen).
Nothing in processed/, artifacts/, TESI/ or TESI/evaluation/ is modified.
Each phase is independent: an error in one phase is recorded and the others go on,
except when a Drive input does not pass its checks: that interrupts the export.
"""
from __future__ import annotations

import argparse
import traceback
from pathlib import Path

from ..drive_inputs import InputError
from .core import PHASES, ResultsWriter, collect_provenance, read_comparisons, read_status, write_global_index
from .paths import Paths
from . import provenance as prov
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


ALL_PHASES = tuple(sorted(PHASES))


def run(paths: Paths, phases=ALL_PHASES, verify_models: bool = True, run_eda: bool = True, session=None,
        rerun: bool = True):
    """`session`: the PipelineSession of part B. `rerun=False` skips every re-run that needs it."""
    import matplotlib
    jobs = {
        "00": lambda: A.export_00_inventory(paths, extra_expected=[
            ("07", "evaluation", "QRELS_60_CT_CORREZIONI_PDF_CONFERMATE.csv", "ground truth retrieval testuale"),
            ("07", "evaluation", "retrieval_source_judgments_900_provisional.csv", "ranking BM25/Hybrid salvati"),
            ("07", "evaluation", "text_evidence_selection_results.csv", "pool e selezione finale"),
            ("09", "evaluation", "visual_retrieval_benchmark_30_revisionato.csv", "benchmark retrieval visuale"),
            ("09", "evaluation", "visual_retrieval_qrels_pdf_confirmed_targeted.csv", "qrels visuali confermati"),
            ("09", "evaluation", "visual_retrieval_results_30.jsonl", "risultati retrieval visuale"),
            ("07", "tesi", "retrieval_validation_30_reviewed.csv", "30 domande di validazione riviste (Tab. 3.2)"),
            ("12", "evaluation", "latenza_L4/latency_records_L4.jsonl", "record grezzi della latenza su L4"),
            ("11", "evaluation", "e2e_thesis_corrected_v3/judgments_30_v3.jsonl", "giudizi Gemini grezzi della tesi"),
            ("10", "tesi", "routing_benchmark_120_verifica_bilanci.csv", "benchmark routing 120"),
            ("10", "evaluation", "routing_predictions_provisional.csv", "predizioni routing salvate"),
            ("11", "evaluation", "e2e_thesis_corrected_v3/judge_scores_30_v3.csv", "punteggi Gemini della tesi (Tab. 4.6)"),
            ("11", "evaluation", "e2e_thesis_corrected_v3/benchmark_30_v3.csv", "30 domande end-to-end della tesi"),
            ("11", "evaluation", "e2e_showcase_4_5_4/showcase_15_v3_runs.jsonl", "casi di studio 4.5.4"),
            ("05", "final_artifacts", "classifiers/topic/config.json", "topic classifier della tesi"),
            ("06", "final_artifacts", "classifiers/intent/config.json", "intent classifier della tesi"),
        ]),
        "01": lambda: A.export_01_import(paths),
        "02": lambda: A.export_02_extraction(paths, run_eda=run_eda),
        "03": lambda: A.export_03_knowledge_base(paths),
        "04": lambda: A.export_04_text_index(paths, session=session),
        "05": lambda: B.export_05_topic(paths, verify_models=verify_models),
        "06": lambda: B.export_06_intent(paths, verify_models=verify_models),
        "07": lambda: B.export_07_retrieval(paths, historical_keys=HISTORICAL_07, session=session, rerun=rerun),
        "08": lambda: B.export_08_generation(paths),
        "09": lambda: B.export_09_visual(paths, historical_keys=HISTORICAL_09, session=session, rerun=rerun),
        "10": lambda: B.export_10_routing(paths, session=session, rerun=rerun),
        "11": lambda: B.export_11_end_to_end(paths),
        "12": lambda: B.export_12_latency(paths),
    }
    paths.results.mkdir(parents=True, exist_ok=True)
    prov.write_environment(paths.results, paths.project)     # last export; each phase folder keeps its own
    if session is None:
        label = "senza sessione"
    else:
        log = getattr(session, "log_path", None)
        label = f"sessione {Path(log).stem}" if log else f"sessione {id(session):x}"
    ResultsWriter.run_context = {"sessione": label if rerun else label + ", riesecuzioni disattivate"}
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


def summary_by_origin(paths: Paths):
    """Every compared number: how many are reproduced, how many only coincide, how many differ."""
    table = collect_provenance(paths.results)
    if table is None:
        return None
    for warning in mixed_runs(table):
        print("ATTENZIONE:", warning)
    return table.pivot_table(index="esito", columns="origine", values="grandezza", aggfunc="count", fill_value=0)


def mixed_runs(table) -> list:
    """Why the rows of the overall table may not describe one single execution."""
    warnings = []
    codes = sorted(set(table["sha_codice"].astype(str)))
    if len(codes) > 1:
        warnings.append(f"il quadro unisce fasi prodotte da versioni diverse del codice: {codes}")
    if "origine" in table and (table["origine"] == prov.NON_DICHIARATA).any():
        old = sorted(set(table.loc[table["origine"] == prov.NON_DICHIARATA, "fase"].astype(str))) \
            if "fase" in table else []
        warnings.append(f"il quadro contiene report di una versione precedente del codice, senza origine: {old}. "
                        "Le loro righe non contano come riprodotte; per un quadro unico riesegui quelle fasi")
    sessions = sorted(set(table["sessione"].astype(str)))
    if len(sessions) > 1:
        warnings.append(f"il quadro unisce fasi di esecuzioni diverse: {sessions}. Vedi le colonne 'fase', "
                        "'sessione' e 'generato'; per un quadro unico riesegui tutta la parte A")
    return warnings


def show_phase(paths: Paths, code: str):
    """Short summary in the notebook: status of each output and comparison with the thesis."""
    import pandas as pd
    from IPython.display import display
    folder = paths.results / PHASES[code]
    print(f"Cartella su Drive: {folder}")
    print(f"Da aprire: report_fase_{code}.pdf (riepilogo), LEGGIMI.md, file PNG/CSV\n")
    st = folder / "stato_output.csv"
    if st.exists():
        df = read_status(st)
        display(df[["status", "origin", "name", "files", "note"]])
    cmp_ = folder / "confronto_tesi.csv"
    if cmp_.exists():
        c = read_comparisons(cmp_)
        print("\nConfronti con la tesi (solo «uguale: riprodotto» dimostra la riproducibilità):")
        print(c["esito"].value_counts().to_string())
        to_check = c[c["esito"].isin([prov.DIVERSO, prov.NON_DISPONIBILE, prov.SOLO_COINCIDE, prov.CONTROLLO_KO,
                                     prov.STORICO_SENZA_ORIGINE])]
        if len(to_check):
            display(to_check[["grandezza", "tesi", "esecuzione", "esito", "origine"]])


def main():
    ap = argparse.ArgumentParser(description="Esporta i risultati della tesi in TESI FINAL/risultati_tesi_segmentazione_corretta")
    ap.add_argument("--project", default=".")
    ap.add_argument("--final", default="/content/drive/MyDrive/TESI FINAL")
    ap.add_argument("--tesi", default="/content/drive/MyDrive/TESI")
    ap.add_argument("--fasi", default="00-12")
    ap.add_argument("--senza-verifica-modelli", action="store_true",
                    help="non ricalcolare i classificatori sul test set (l'inferenza è il default)")
    ap.add_argument("--senza-eda", action="store_true")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    paths = Paths(Path(a.project).resolve(), Path(a.final), Path(a.tesi))
    print(run(paths, _parse(a.fasi), verify_models=not a.senza_verifica_modelli, run_eda=not a.senza_eda))


if __name__ == "__main__":
    main()
