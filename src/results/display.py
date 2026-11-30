"""Notebook view of the analysis: the tables and figures of each phase, nothing else.

The exporters in this package write their full output to the results folder on Drive.
This module only reads those files and shows, for each phase, the tables and figures
that correspond to the thesis, with plain titles. It does not compute anything new.
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

from .export import PHASES, run
from .phases_05_11 import REFERENCE_DIR

# Bookkeeping columns written next to the results: never shown.
HIDDEN_COLUMNS = {"origine", "origin", "esito", "esito_dichiarato", "fonte", "source", "tipo", "uguale",
                  "storico", "sessione", "generato", "sha_codice", "note", "status"}

# phase -> items. Each item: (title, kind, candidates). The first candidate that exists is shown.
# kinds: table, figures (all matching PNG files), text, json, confusion (matrix CSV), bar (table drawn as bars)
VIEW = {
    "01": [
        ("Table 3.1 – Composition of the financial statement corpus", "table", ["tabella_3_1_corpus.csv"]),
    ],
    "02": [
        ("Extraction statistics by year", "table", ["statistiche_estrazione_per_anno.csv"]),
        ("Pages by section and year", "table", ["pagine_per_sezione.csv"]),
        ("Figures 3.2–3.4 – Native text accessibility, distribution of textual content, pages by accounting section", "figures", ["eda_figura_*.png", "storico/tesi_c026_eda_figura_*.png"]),
        ("Extraction quality: short and empty pages", "text", ["storico/tesi_c014_qualita_estrazione_output.txt"]),
        ("Pages with fewer than 50 characters after extraction", "text", ["storico/tesi_c033_pagine_corte_output.txt"]),
        ("Structural validation alerts", "text", ["@c019_validatore/output.txt"]),
        ("Qwen corrections and final section structure", "text", ["storico/tesi_c023_correzioni_qwen_output.txt"]),
    ],
    "03": [
        ("Chunk cleaning summary", "table", ["riepilogo_pulizia_chunk.csv"]),
        ("Final knowledge base by year and section", "table", ["kb_finale_per_anno_e_sezione.csv"]),
        ("Quality check of the excluded chunks", "table", ["controllo_qualita_chunk_esclusi.csv"]),
        ("Chunk cleaning and length distribution", "figures",
         ["chunk_figura_*.png", "storico/tesi_c036_analisi_pulizia_figura_*.png"]),
    ],
    "04": [
        ("Embedding and index configuration", "json", ["configurazione_indici.json"]),
    ],
    "05": [
        ("Dataset splits: questions shared between splits", "table", ["indipendenza_split.csv"]),
        ("Dataset splits: duplicated questions", "table", ["duplicati_nello_split.csv"]),
        ("Topic classifier – test-set metrics", "table", ["metriche_ricalcolate.csv"]),
        ("Topic classifier – classification report", "table",
         ["classification_report_ricalcolato.csv", "storico/tesi_c069_c070_topic_test_output.txt"]),
        ("Figure 4.1 – Topic classifier test-set confusion matrix", "confusion",
         ["confusion_matrix_ricalcolata.csv", "storico/confusion_matrix_topic.csv"]),
    ],
    "06": [
        ("Dataset splits: questions shared between splits", "table", ["indipendenza_split.csv"]),
        ("Dataset splits: duplicated questions", "table", ["duplicati_nello_split.csv"]),
        ("Intent classifier – test-set metrics", "table", ["metriche_ricalcolate.csv"]),
        ("Intent classifier – classification report", "table",
         ["classification_report_ricalcolato.csv", "storico/tesi_c087_intent_test_output.txt"]),
        ("Figure 4.2 – Intent classifier test-set confusion matrix", "confusion",
         ["confusion_matrix_ricalcolata.csv", "storico/confusion_matrix_intent.csv"]),
    ],
    "07": [
        ("Final textual retrieval configuration", "json", ["configurazione_finale_retrieval.json"]),
        ("Grid search: top 15 weight combinations (FAISS / BM25 / metadata)", "top15",
         ["calibrazione_rieseguita/grid_search_120_combinazioni.csv", "storico/tesi_c115_grid_search_tabella_top15.csv"]),
        ("Independent A/B validation", "ab",
         ["calibrazione_rieseguita/confronto_validazione_ab.csv", "storico/tesi_c121_validazione_ab_tabella_metriche.csv"]),
        ("Table 3.2 – Comparison of hybrid retrieval weighting configurations on the 30-query validation set", "table",
         ["calibrazione_rieseguita/tabella_3_2_rieseguita.csv", "storico/tesi_c124_tabella_3_2_tabella_configurazioni.csv"]),
        ("Evidence threshold calibration (13 values)", "table",
         ["calibrazione_rieseguita/soglie_13_valori.csv", "storico/tesi_c126_soglia_tabella_soglie.csv"]),
        ("Table 4.3 – Textual retrieval performance: BM25 versus final hybrid", "table",
         ["text_retrieval_metrics_summary_verified.csv"]),
        ("Textual retrieval performance by query type", "table", ["text_retrieval_metrics_by_type_verified.csv"]),
        ("Table 4.4 – Final evidence selection performance by query type", "table",
         ["final_evidence_selection_verified.csv"]),
        ("Textual retrieval evaluation", "figures", ["valutazione_retrieval_testuale_figura_*.png"]),
    ],
    "08": [
        ("Generator configuration", "json", ["configurazione_generatore.json"]),
    ],
    "09": [
        ("Visual screening and Visual KB by year", "table", ["conteggi_screening_e_visual_kb.csv"]),
        ("Visual types in the Visual KB", "table", ["tipi_visuali_kb_attiva.csv"]),
        ("Examples of visual page descriptions", "table", ["esempi_descrizioni_visuali.csv"]),
        ("Table localisation map (first 20 rows)", "top20", ["table_localization_map_final.csv"]),
        ("Figure 3.5 – Examples of visual table localisation from original financial statement pages", "figures", ["storico/tesi_c194_figura_3_5_figura_*.png"]),
        ("Table 4.5 – Visual retrieval performance by query type", "bar", ["tabella_4_5.csv"]),
    ],
    "10": [
        ("Table 4.2 – Performance of the agentic routing", "table", ["routing_salvato_metriche.csv", "routing_rieseguito_metriche.csv"]),
        ("Routing by route", "table", ["routing_salvato_per_percorso.csv", "routing_rieseguito_per_percorso.csv"]),
        ("Figure 4.3 – Routing evaluation confusion matrix", "figures",
         ["routing_salvato_figura_*.png", "routing_rieseguito_figura_*.png"]),
        ("Routing errors", "table", ["routing_salvato_errori.csv", "routing_rieseguito_errori.csv"]),
    ],
    "11": [
        ("Table 4.6 – Mean LLM-as-a-Judge scores by query category (1–5 scale)", "table46",
         ["tabella_4_6_medie_per_categoria.csv"]),
        ("Mean LLM-as-a-Judge scores by query category", "figures", ["punteggi_medi_per_categoria.png"]),
        ("Manual audit outcomes by query category", "table", ["audit_manuale_conteggi_tesi.csv"]),
        ("Figure 4.4 – Percentage distribution of manual audit outcomes by query category", "figures",
         ["figura_4_4_audit_manuale.png"]),
        ("Table 4.7 – Rationale for WARNING and FAIL classifications", "table", ["tabella_4_7_audit_tesi.csv"]),
        ("End-to-end case studies (§4.5.4)", "table", ["casi_studio_4_5_4.csv"]),
        ("End-to-end case studies: visual evidence", "figures", ["caso_*.png"]),
    ],
    "12": [
        ("Table 5.1 – End-to-end response latency and average Qwen calls across query categories on the NVIDIA L4 GPU", "table", ["tabella_5_1.csv"]),
        ("Questions executed three times: repeatability", "table", ["ripetibilita.csv"]),
        ("Table 5.2 – Decomposition of average comparison query latency by processing operation on the NVIDIA L4 GPU", "table", ["tabella_5_2.csv"]),
    ],
}


def export_phases(paths, phases, session=None, **options):
    """Run the exporters of the given phases; only failures are printed."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        report = run(paths, phases, session=session, **options)
    for phase, outcome in (report or {}).items():
        if str(outcome).startswith("errore"):
            print(f"Phase {phase} could not be completed: {str(outcome)[len('errore: '):]}")
    return report


def _resolve(folder: Path, pattern: str) -> list[Path]:
    if pattern.startswith("@"):                       # file of the repository, not of the results folder
        p = REFERENCE_DIR / pattern[1:]
        return [p] if p.is_file() else []
    if any(ch in pattern for ch in "*?["):
        return sorted(folder.glob(pattern))
    p = folder / pattern
    return [p] if p.is_file() else []


def _first(folder: Path, candidates) -> list[Path]:
    for pattern in candidates:
        found = _resolve(folder, pattern)
        if found:
            return found
    return []


def _clean(df):
    return df.drop(columns=[c for c in df.columns
                            if str(c).strip().lower() in HIDDEN_COLUMNS or str(c).startswith("Unnamed:")])


def _heading(title):
    from IPython.display import Markdown, display
    display(Markdown(f"#### {title}"))


def _show_table(path: Path, top=None):
    import pandas as pd
    from IPython.display import display
    if path.suffix == ".txt":
        print(path.read_text(encoding="utf-8", errors="replace"))
        return
    df = _clean(pd.read_csv(path))
    if top:
        df = df.head(top)
    display(df)


def _show_figures(paths_):
    from IPython.display import Image, display
    for p in paths_:
        display(Image(filename=str(p)))


def _show_confusion(path: Path, title: str):
    import matplotlib.pyplot as plt
    import pandas as pd
    from .phases_05_11 import confusion_figure
    cm = pd.read_csv(path, index_col=0)
    fig = confusion_figure(cm.to_numpy(), list(cm.index), title.split("–", 1)[-1].strip())
    plt.show()
    plt.close(fig)


def _show_ab(path: Path):
    """A/B validation: from the comparison file keep only the values of this run, as a table."""
    import pandas as pd
    from IPython.display import display
    df = pd.read_csv(path)
    if {"riga", "colonna", "rieseguito"}.issubset(df.columns):
        table = df.pivot(index="riga", columns="colonna", values="rieseguito")
        table.index = [str(i).split("=", 1)[-1] for i in table.index]
        table.index.name = "metric"
        table.columns.name = None
        display(table.reset_index())
    else:
        _show_table(path)


def _show_bar(path: Path, title: str):
    import matplotlib.pyplot as plt
    import pandas as pd
    from IPython.display import display
    df = _clean(pd.read_csv(path))
    display(df)
    key = df.columns[0]
    numeric = [c for c in df.columns[1:] if pd.api.types.is_numeric_dtype(df[c])]
    if numeric:
        ax = df.set_index(key)[numeric].plot(kind="bar", rot=0, figsize=(10, 5))
        ax.set_title(title.split("–", 1)[-1].strip())
        ax.set_ylabel("score")
        plt.show()


def _show_table46(path: Path):
    import pandas as pd
    from IPython.display import display
    try:
        df = pd.read_csv(path, header=[0, 1], index_col=0)
    except Exception:
        df = pd.read_csv(path)
    display(df)


def _show_json(path: Path):
    from IPython.display import JSON, display
    try:
        display(JSON(json.loads(path.read_text(encoding="utf-8"))))
    except Exception:
        print(path.read_text(encoding="utf-8"))


def show_phase(paths, code: str):
    """Show the tables and figures of one phase."""
    folder = paths.results / PHASES[code]
    shown = 0
    for title, kind, candidates in VIEW.get(code, []):
        files = _first(folder, candidates)
        if not files:
            continue
        _heading(title)
        shown += 1
        if kind == "figures":
            _show_figures(files)
        elif kind == "confusion":
            _show_confusion(files[0], title)
        elif kind in ("top15", "top20"):
            _show_table(files[0], top=int(kind[3:]))
        elif kind == "ab":
            _show_ab(files[0])
        elif kind == "bar":
            _show_bar(files[0], title)
        elif kind == "table46":
            _show_table46(files[0])
        elif kind == "json":
            _show_json(files[0])
        else:
            _show_table(files[0])
    if not shown:
        print(f"Phase {code}: no results to show yet.")
