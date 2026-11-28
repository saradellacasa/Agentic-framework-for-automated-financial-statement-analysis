"""Counts of section 3.6.1 recomputed from the saved screening and description files.

The screening itself (Qwen on 939 pages) and the descriptions are not generated
again: they are recovered from Drive. The counts are recomputed from them with
the pipeline's own parsing and filtering code (cells 155, 164, 168 of module 09).
"""
from __future__ import annotations

import contextlib
import io
import os
import re
from pathlib import Path

from .. import provenance as prov
from .. import thesis_reference as T
from . import common

YEARS = (2023, 2024, 2025)


def recount(visual_dir: Path) -> dict:
    import pandas as pd
    screening = pd.concat([pd.read_csv(Path(visual_dir) / f"visual_page_screening_{y}.csv") for y in YEARS],
                          ignore_index=True)
    ns = {"pd": pd, "re": re, "os": os, "Path": Path, "VISUAL_ROOT": str(visual_dir),
          "display": lambda *a, **k: None, "df_visual_screening": screening.copy()}
    with contextlib.redirect_stdout(io.StringIO()):
        common.run_module_cells("09_visual_retrieval", [155, 164, 168], ns)
    return {"screening": screening, "candidates": ns["visual_candidate_pages"], "kb": ns["df_visual_kb_check"],
            "active": ns["df_visual_kb_active"]}


def verify(w, paths) -> None:
    import pandas as pd
    visual = Path(paths.visual)
    files = [visual / f"visual_page_screening_{y}.csv" for y in YEARS] + [visual / "visual_descriptions_kb.csv"]
    missing = [p.name for p in files if not p.is_file()]
    if missing:
        w.add("Conteggi dello screening e della Visual KB", "MANCANTE", note="file mancanti: " + ", ".join(missing))
        return
    for p in files:
        w.input(p, f"screening/Visual KB: {p.name}", "visual_kb" if p.name == "visual_descriptions_kb.csv" else None)
    data = recount(visual)
    source = "file di screening e Visual KB su Drive, codice delle celle 155/164/168 del modulo 09"
    screening = data["screening"]
    per_year = screening.groupby("year")["page"].nunique()
    w.compare("pagine sottoposte allo screening", T.TOTAL_PAGES, int(per_year.sum()), source,
              origin=prov.SU_SALVATI)
    candidates, active, kb = data["candidates"], data["active"], data["kb"]
    w.compare("pagine candidate dallo screening", T.SCREENING_CANDIDATES, int(len(candidates)), source,
              origin=prov.SU_SALVATI)
    by_year = candidates.groupby("year").size()
    for year, value in T.SCREENING_CANDIDATES_PER_YEAR.items():
        w.compare(f"candidate {year}", value, int(by_year.get(year, 0)), source, origin=prov.SU_SALVATI)
    w.compare("pagine attive nella Visual KB", T.VISUAL_KB_ACTIVE, int(len(active)), source, origin=prov.SU_SALVATI)
    w.compare("pagine candidate escluse dalla KB attiva", T.SCREENING_CANDIDATES - T.VISUAL_KB_ACTIVE,
              int(len(candidates) - len(active)), source, origin=prov.SU_SALVATI)
    types = active["visual_type"].value_counts()
    w.compare("pagine 'chart'", T.VISUAL_CHART, int(types.get("chart", 0)), source, origin=prov.SU_SALVATI)
    w.compare("pagine 'mixed'", T.VISUAL_MIXED, int(types.get("mixed", 0)), source, origin=prov.SU_SALVATI)
    summary = pd.DataFrame({"analizzate": per_year, "candidate": by_year,
                            "descrizioni_usabili": kb.groupby("year").size(),
                            "attive": active.groupby("year").size()}).reset_index()
    f1 = w.save_df(summary, "conteggi_screening_e_visual_kb.csv", "Screening e Visual KB per anno")
    f2 = w.save_df(types.rename("pagine").reset_index(), "tipi_visuali_kb_attiva.csv", "Tipi visuali")
    sample = active[["year", "page", "visual_description"]].head(20)
    w.save_df(sample, "esempi_descrizioni_visuali.csv")
    w.add("Conteggi di screening e Visual KB ricalcolati dai file salvati (screening Qwen NON rieseguito)",
          "GENERATO", [f1.name, f2.name, "esempi_descrizioni_visuali.csv"], "par. 3.6.1", source=str(visual),
          origin=prov.SU_SALVATI, note="le descrizioni generate da Qwen sono recuperate da Drive")
