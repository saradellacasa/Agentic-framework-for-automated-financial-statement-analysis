"""Results of phases 00-04, built from files that already exist.

No OCR, no Qwen, no training. Stage 03 (chunking + cleaning) is re-executed in
a private namespace only to rebuild the cleaning statistics, because the
intermediate tables were never saved; it is deterministic, takes seconds and
writes nothing into processed/ or artifacts/.
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path

from .. import drive_inputs as di
from . import provenance as prov
from . import thesis_reference as T
from .core import ResultsWriter, capture
from .paths import Paths

REPO_SRC = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------- helpers
def _load_pickle(path):
    import pandas as pd
    return pd.read_pickle(path)  # trusted files produced by this project only


def _registry(paths: Paths):
    p = paths.processed_file("documents_registry.json")
    if p is None:
        return None
    reg = {int(k): v for k, v in json.loads(p.read_text(encoding="utf-8")).items()}
    # Use the PDFs available in this runtime (repo clone first, then Drive inputs).
    for year, info in reg.items():
        name = info.get("document_name") or Path(info.get("pdf_path", "")).name
        for cand in (Path(info.get("pdf_path", "")), paths.project / "data" / "raw" / name,
                     paths.inputs / "raw" / name, paths.tesi / name):
            if cand and cand.is_file():
                info["pdf_path"] = str(cand)
                break
    return reg


def _df_pages(paths: Paths):
    """The corrected segmentation, checked; the previous checkpoint is only compared with it."""
    old = paths.processed_file("df_pages_final.pkl")
    df, report = di.load_corrected_pages(paths.corrected_pages, old)
    return df, Path(report["path"]), report


def same_knowledge_base(rebuilt, saved) -> bool:
    """Same chunks in the same order, with the same metadata coming from the segmentation."""
    cols = ["document_id", "section", "text", "chunk_type"]
    if len(rebuilt) != len(saved) or not set(cols).issubset(saved.columns):
        return False
    return all(list(rebuilt[c].astype(str)) == list(saved[c].astype(str)) for c in cols)


def boundaries_from_pages(df_pages):
    """First page of every section, per year, as recorded in df_pages['section']."""
    import pandas as pd
    rows = []
    for year, grp in df_pages.sort_values(["year", "page"]).groupby("year"):
        prev = None
        for _, r in grp.iterrows():
            sec = r.get("section")
            if sec != prev:
                rows.append({"year": int(year), "section": sec, "page": int(r["page"])})
                prev = sec
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------- phase 00
EXPECTED_FILES = [
    # (phase, folder attr, relative path, description)
    ("01", "processed", "documents_registry.json", "registro dei PDF"),
    ("02", "final", str(di.CORRECTED_PAGES_RELATIVE), "segmentazione corretta (939 pagine, input della pipeline)"),
    ("02", "processed", "df_pages_final.pkl", "checkpoint della vecchia esecuzione (usato solo per confrontare i testi)"),
    ("03", "artifacts", "df_kb.pkl", "knowledge base finale (1.346 chunk)"),
    ("04", "artifacts", "text_index.faiss", "indice FAISS testuale"),
    ("05", "topic_original_dir", "model.safetensors", "topic classifier originale della tesi (pesi)"),
    ("05", "topic_model", "model.safetensors", "topic usato finora (resta solo se identico all'originale)"),
    ("06", "intent_dir", "model.safetensors", "intent classifier originale della tesi (pesi)"),
    ("09", "artifacts", "visual_index.faiss", "indice FAISS visuale"),
    ("09", "visual", "visual_page_screening_2023.csv", "screening 2023"),
    ("09", "visual", "visual_page_screening_2024.csv", "screening 2024"),
    ("09", "visual", "visual_page_screening_2025.csv", "screening 2025"),
    ("09", "visual", "visual_descriptions_kb.csv", "visual description KB"),
    ("09", "visual", "table_localization_map_final.csv", "mappa delle tabelle localizzate"),
    ("09", "visual", "localized_table_crops", "ritagli delle tabelle"),
]


def export_00_inventory(paths: Paths, extra_expected=()):
    """List what exists in processed/, artifacts/, logs/, TESI/ and TESI/evaluation/."""
    import pandas as pd
    w = ResultsWriter(paths.results, "00")
    rows = []
    roots = {"TESI FINAL/processed": paths.processed,
             f"TESI FINAL/{di.RUN_ARTIFACTS_NAME}": paths.artifacts,
             f"TESI FINAL/{di.RUN_LOGS_NAME}": paths.logs,
             "TESI FINAL/test_segmentazione_2025": paths.corrected_pages.parent,
             "TESI FINAL/artifacts (vecchia esecuzione)": paths.legacy_artifacts,
             "TESI FINAL/logs (vecchia esecuzione)": paths.legacy_logs,
             "TESI FINAL/inputs": paths.inputs,
             "TESI/evaluation": paths.evaluation, "TESI/final_artifacts": paths.final_artifacts}
    for label, root in roots.items():
        if not root.exists():
            rows.append({"cartella": label, "file": "(cartella assente)", "kb": None, "modificato": None})
            continue
        for p in sorted(root.rglob("*")):
            if p.is_dir():
                continue
            rel = p.relative_to(root)
            # skip trainer checkpoints: many large files, not results
            if "training" in rel.parts and "checkpoint" in str(rel):
                continue
            st = p.stat()
            rows.append({"cartella": label, "file": str(rel), "kb": round(st.st_size / 1024, 1),
                         "modificato": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M")})
    if paths.tesi.exists():  # top level of TESI only (visual files of stage 09)
        for p in sorted(paths.tesi.iterdir()):
            st = p.stat()
            rows.append({"cartella": "TESI (primo livello)", "file": p.name + ("/" if p.is_dir() else ""),
                         "kb": round(st.st_size / 1024, 1) if p.is_file() else None,
                         "modificato": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M")})
    inv = pd.DataFrame(rows)
    f1 = w.save_df(inv, "inventario_file_drive.csv", "Inventario dei file")
    w.add("Inventario completo dei file su Drive", "GENERATO", [f1.name],
          note=f"{len(inv)} righe", origin=prov.DRIVE)

    exp_rows = []
    for phase, attr, rel, desc in list(EXPECTED_FILES) + list(extra_expected):
        base = getattr(paths, attr)
        p = base / rel
        exp_rows.append({"fase": phase, "file": str(p), "descrizione": desc, "presente": p.exists()})
    exp = pd.DataFrame(exp_rows)
    f2 = w.save_df(exp, "file_attesi_per_fase.csv", "File attesi per fase")
    missing = exp[~exp["presente"]]
    w.add("Controllo dei file attesi dalle fasi 01-12", "ATTENZIONE" if len(missing) else "GENERATO", [f2.name],
          note=f"mancano {len(missing)} file su {len(exp)}" if len(missing) else "tutti presenti", origin=prov.DRIVE)
    w.finish()
    return inv, exp


# ---------------------------------------------------------------------- phase 01
def export_01_import(paths: Paths):
    import pandas as pd
    w = ResultsWriter(paths.results, "01")
    reg = _registry(paths)
    if reg is None:
        w.add("Registro dei documenti", "MANCANTE", note="documents_registry.json non trovato in processed/")
        return w.finish()
    import pymupdf as fitz
    rows = []
    for year in sorted(reg):
        info = reg[year]
        n_pages = None
        if Path(info["pdf_path"]).is_file():
            w.input(info["pdf_path"], f"PDF del bilancio {year}")
            with fitz.open(info["pdf_path"]) as doc:
                n_pages = len(doc)
        rows.append({"financial_year": year, "document": info.get("document_name"), "pages": n_pages,
                     "ocr_file": Path(info["ocr_path"]).name if info.get("ocr_path") else None})
    df = pd.DataFrame(rows)
    total = int(df["pages"].sum()) if df["pages"].notna().all() else None
    df_out = pd.concat([df, pd.DataFrame([{"financial_year": "Total", "document": f"{len(df)} documents",
                                           "pages": total}])], ignore_index=True)
    f = w.save_df(df_out, "tabella_3_1_corpus.csv", "Tabella 3.1 - composizione del corpus")
    w.save_json(reg, "documents_registry_usato.json")
    for _, r in df.iterrows():
        w.compare(f"pagine {r['financial_year']}", T.PAGES_PER_YEAR.get(int(r["financial_year"])),
                  None if pd.isna(r["pages"]) else int(r["pages"]), "PDF", origin=prov.RICALCOLATO)
    w.compare("pagine totali", T.TOTAL_PAGES, total, "PDF", origin=prov.RICALCOLATO)
    w.add("Tabella 3.1 - composizione del corpus", "GENERATO", [f.name], "Tab. 3.1",
          source="PDF in data/raw o TESI FINAL/inputs/raw", origin=prov.RICALCOLATO)
    return w.finish()


# ---------------------------------------------------------------------- phase 02
def export_02_extraction(paths: Paths, run_eda: bool = True):
    import numpy as np
    import pandas as pd
    w = ResultsWriter(paths.results, "02")
    df_pages, src, pages_report = _df_pages(paths)
    reg = _registry(paths)
    f0 = w.save_json(pages_report, "verifica_segmentazione_corretta.json")
    w.input(src, "segmentazione corretta con testo OCR (input della fase 03)")
    w.add("Segmentazione corretta letta da Drive e verificata (nessun OCR, nessuna chiamata a Qwen)",
          "RIUSATO", [f0.name], source=str(src), origin=prov.DRIVE,
          note=(f"testi identici al checkpoint precedente; sezioni cambiate per anno {pages_report['changed_sections']}"
                if pages_report["text_identical"] else "checkpoint precedente assente: identita' dei testi non verificata"))
    w.add("Come è stata ottenuta la segmentazione corretta: NON riproducibile da questa repository", "ATTENZIONE",
          thesis_ref="par. 3.3.2", origin=prov.DRIVE,
          note=("il file è stato ricostruito fuori da questa pipeline con il Colab originale (OCR, validatore e Qwen "
                "non rieseguiti). È accettato solo se i confini coincidono con quelli della tesi: il confronto dei "
                "confini qui sotto è quindi circolare e non prova la riproducibilità"))
    from .phases_05_11 import copy_reference
    for key, ref in [("eda", "Fig. 3.2-3.4"), ("estrazione_qualita", "par. 3.3.1"),
                     ("pagine_corte", "par. 3.3.1"), ("segmentazione_qwen", "par. 3.3.2")]:
        copy_reference(w, key, ref)

    _validator_history(w)

    # --- extraction statistics (same formulas as exploratory_analysis.py)
    pages = df_pages.copy()
    pages["text"] = pages["text"].fillna("").astype(str)
    pages["n_chars"] = pages["text"].str.len()
    pages["n_words"] = pages["text"].str.findall(r"\w+").str.len()
    native = []
    if reg:
        import pymupdf as fitz
        for year in sorted(reg):
            if not Path(reg[year]["pdf_path"]).is_file():
                continue
            with fitz.open(reg[year]["pdf_path"]) as doc:
                for i, page in enumerate(doc, start=1):
                    native.append({"year": year, "page": i, "native_chars": len((page.get_text("text") or "").strip())})
    stats = pages.groupby("year").agg(pages=("page", "count"), extracted_chars=("n_chars", "sum"),
                                      extracted_words=("n_words", "sum"),
                                      mean_chars_per_page=("n_chars", "mean"),
                                      pages_below_50_chars=("n_chars", lambda s: int((s < 50).sum())),
                                      empty_pages=("n_chars", lambda s: int((s == 0).sum())))
    if native:
        nat = pd.DataFrame(native)
        nat_year = nat.groupby("year")["native_chars"].apply(lambda s: int((s < 60).sum())).rename("native_below_60")
        stats = stats.join(nat_year)
        stats["native_below_60_pct"] = (100 * stats["native_below_60"] / stats["pages"]).round(1)
        for y, v in nat_year.items():
            w.compare(f"pagine con <60 caratteri nativi {y}", T.NATIVE_BELOW_60.get(int(y)), int(v), "PyMuPDF",
                      origin=prov.RICALCOLATO)
        w.compare("pagine con <60 caratteri nativi (totale)", T.NATIVE_BELOW_60_TOTAL, int(nat_year.sum()), "PyMuPDF",
                  origin=prov.RICALCOLATO)
    stats = stats.round(1).reset_index()
    f = w.save_df(stats, "statistiche_estrazione_per_anno.csv", "Statistiche di estrazione per anno")
    ocr = "testo OCR salvato (OCR non rieseguito)"
    w.compare("pagine con <50 caratteri dopo l'estrazione", T.EXTRACTED_PAGES_BELOW_50,
              int((pages["n_chars"] < 50).sum()), ocr, origin=prov.SU_SALVATI)
    w.compare("pagine senza testo estratto", T.EXTRACTED_EMPTY_PAGES, int((pages["n_chars"] == 0).sum()), ocr,
              origin=prov.SU_SALVATI)
    w.compare("caratteri estratti (milioni, 2 decimali)", 1.40, float(pages["n_chars"].sum() / 1e6), ocr,
              origin=prov.SU_SALVATI, decimals=2)
    w.compare("parole estratte (migliaia)", 234, float(pages["n_words"].sum() / 1000), ocr, origin=prov.SU_SALVATI,
              decimals=0)
    per_year_mean = pages.groupby("year")["n_chars"].mean()
    w.compare("caratteri medi per pagina, minimo e massimo tra gli anni", "1483-1499",
              f"{round(per_year_mean.min())}-{round(per_year_mean.max())}", ocr, origin=prov.SU_SALVATI)
    w.add("Statistiche di estrazione e accessibilita' del testo nativo", "GENERATO", [f.name], "par. 3.3.1",
          origin=prov.SU_SALVATI, note="testo nativo letto ora dai PDF; testo estratto dal file salvato")

    # --- section boundaries and pages per section vs thesis
    bnd = boundaries_from_pages(df_pages)
    f = w.save_df(bnd, "confini_sezioni_checkpoint.csv", "Confini delle sezioni nel checkpoint usato")
    ref = pd.DataFrame([{"year": y, "section": s, "page_tesi": p}
                        for y, d in T.SECTION_BOUNDARIES.items() for s, p in d.items()])
    cmp_b = ref.merge(bnd.rename(columns={"page": "page_checkpoint"}), on=["year", "section"], how="outer")
    cmp_b["uguale"] = cmp_b["page_tesi"] == cmp_b["page_checkpoint"]
    cmp_b = cmp_b.sort_values(["year", "page_tesi"])
    f2 = w.save_df(cmp_b, "confronto_confini_sezioni_tesi.csv", "Confini delle sezioni: tesi vs checkpoint")
    n_diff = int((~cmp_b["uguale"]).sum())
    for _, r in cmp_b.iterrows():
        w.compare(f"inizio '{r['section']}' {r['year']}", None if pd.isna(r["page_tesi"]) else int(r["page_tesi"]),
                  None if pd.isna(r["page_checkpoint"]) else int(r["page_checkpoint"]),
                  "segmentazione recuperata da Drive (confronto circolare)", origin=prov.DRIVE)
    w.add("Confini delle sezioni del checkpoint confrontati con la tesi",
          "ATTENZIONE" if n_diff else "GENERATO", [f.name, f2.name], "par. 3.3.2",
          note=(f"{n_diff} confini diversi dalla tesi: le sezioni del checkpoint non coincidono con quelle "
                "della tesi; incidono su metadati e retrieval" if n_diff else "coincidono con la tesi"),
          origin=prov.DRIVE)
    sec_pages = pages.groupby(["year", "section"]).size().unstack(0).fillna(0).astype(int)
    f3 = w.save_df(sec_pages.reset_index(), "pagine_per_sezione.csv", "Pagine per sezione e anno")
    for sec, per_year in T.SECTION_PAGES.items():
        for y, v in per_year.items():
            obs = int(sec_pages.loc[sec, y]) if sec in sec_pages.index and y in sec_pages.columns else None
            w.compare(f"pagine '{sec}' {y}", v, obs, "segmentazione recuperata da Drive", origin=prov.DRIVE)
    w.add("Pagine per sezione", "GENERATO", [f3.name], "Fig. 3.4", origin=prov.SU_SALVATI)

    # --- structural validation and Qwen decisions (saved by the stage-2 run)
    for name, title in [("df_pages_structurally_checked__df_alerts.pkl", "Alert del validatore strutturale"),
                        ("df_pages_final__df_llm_validation.pkl", "Decisioni di Qwen sugli alert ERROR"),
                        ("df_pages_final__df_llm_corrections.pkl", "Correzioni Qwen applicate"),
                        ("df_pages_segmented__df_boundaries_summary.pkl", "Metodo di individuazione dei confini (toc+heading, toc_only, heading_fallback)")]:
        p = paths.processed_file(name)
        if p is None:
            w.add(title, "MANCANTE", note=f"{name} non trovato in processed/")
            continue
        df = _load_pickle(p)
        df = df.drop(columns=[c for c in df.columns if df[c].astype(str).str.len().max() > 400], errors="ignore")
        out = w.save_df(df, "vecchia_esecuzione_" + name.replace(".pkl", ".csv"), title + " (vecchia esecuzione)")
        w.add(title + " (vecchia esecuzione)", "ATTENZIONE", [out.name], "par. 3.3.2", source=str(p),
              origin=prov.DRIVE,
              note="prodotto dalla vecchia esecuzione con la segmentazione precedente: non descrive quella corretta. "
                   "Per la tesi valgono gli output salvati del notebook originale")

    # --- EDA figures (stage2/exploratory_analysis.py, unchanged)
    if run_eda and reg:
        sbf = bnd   # boundaries of the corrected segmentation, never those saved by the previous run
        import matplotlib.pyplot as plt
        ctx = {"__name__": "__eda__", "df_pages": df_pages.copy(), "documents_registry": reg,
               "structure_boundaries_final": sbf}
        try:
            with capture(w, "eda_output.txt", "eda_figura") as disp:
                ctx["display"] = disp
                path = REPO_SRC / "stage2" / "exploratory_analysis.py"
                exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), ctx)
            w.add("Analisi esplorativa (Figure 3.2, 3.3, 3.4) rigenerata dal checkpoint", "GENERATO",
                  ["eda_output.txt"] + [p.name for p in w.figures if p.name.startswith("eda_figura")],
                  "Fig. 3.2-3.4", source="src/stage2/exploratory_analysis.py", origin=prov.SU_SALVATI,
                  note="figure ridisegnate ora da PDF, testo OCR salvato e segmentazione corretta")
        except Exception as exc:
            plt.close("all")
            w.add("Analisi esplorativa", "MANCANTE", note=f"errore: {type(exc).__name__}: {exc}")
    w.add("Test esplorativo su un bilancio 2021 di 358 pagine (par. 3.3.2)", "MANCANTE", thesis_ref="par. 3.3.2",
          note=("NON riproducibile: né il documento né il codice né gli output di questo test sono nel notebook "
                "originale o nella repository"))
    return w.finish()


def _validator_history(w):
    """Section 3.3.2: validator alerts and Qwen corrections. Only the saved outputs exist."""
    from .phases_05_11 import REFERENCE_DIR
    alerts = REFERENCE_DIR / "c019_validatore" / "output.txt"
    corrections = REFERENCE_DIR / "c023_correzioni_qwen" / "output.txt"
    year, found = None, {}
    for line in (alerts.read_text(encoding="utf-8").splitlines() if alerts.is_file() else []):
        m = re.match(r"BILANCIO (\d{4})", line)
        if m:
            year = int(m.group(1))
            found[year] = {"WARNING": 0, "ERROR": 0}
        m = re.match(r"\s*\[(WARNING|ERROR)\] ", line)
        if m and year:
            found[year][m.group(1)] += 1
    for y, (warnings, errors) in T.VALIDATOR_ALERTS.items():
        for label, value in (("WARNING", warnings), ("ERROR", errors)):
            w.compare(f"validatore strutturale {y}: {label}", value, found[y][label] if y in found else None,
                      "output salvato della cella 19", origin=prov.NOTEBOOK)
    text = corrections.read_text(encoding="utf-8") if corrections.is_file() else ""
    for section, (old_page, new_page) in T.QWEN_CORRECTIONS_2025.items():
        m = re.search(rf"2025 \| {section}: (\d+|None) -> (\d+)", text)
        w.compare(f"correzione di Qwen 2025, {section}", f"{old_page} -> {new_page}",
                  f"{m.group(1)} -> {m.group(2)}" if m else None, "output salvato della cella 23",
                  origin=prov.NOTEBOOK)
    w.add("Esiti del validatore strutturale e correzioni di Qwen (par. 3.3.2): NON ricalcolati", "ATTENZIONE",
          thesis_ref="par. 3.3.2", origin=prov.NOTEBOOK,
          note="si confrontano solo con gli output salvati: validatore, OCR dei sommari e Qwen non sono rieseguiti")


# ---------------------------------------------------------------------- phase 03
def export_03_knowledge_base(paths: Paths):
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    w = ResultsWriter(paths.results, "03")
    from .phases_05_11 import attach_run_log, copy_reference
    attach_run_log(w, paths)
    for key in ("pulizia_chunk", "analisi_pulizia_chunk"):
        copy_reference(w, key, "par. 3.3.3")
    df_pages, src, _ = _df_pages(paths)
    w.input(src, "segmentazione corretta con testo OCR (input della fase 03)")
    reg = _registry(paths)
    if reg is None:
        w.add("Knowledge base", "MANCANTE", note="documents_registry.json mancante")
        return w.finish()
    ctx = {"__name__": "__stage03_results__", "pd": pd, "np": np, "plt": plt, "re": re, "os": os,
           "df_pages": df_pages.copy(), "documents_registry": reg, "Path": Path}
    path = REPO_SRC / "operational" / "03_knowledge_base.py"
    with capture(w, "output_fase_03.txt", "chunk_figura") as disp:
        ctx["display"] = disp
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), ctx)
    w.add("Output completo della fase 03 (chunking, pulizia, controllo qualita', metadati)", "GENERATO",
          ["output_fase_03.txt"], "par. 3.3.3", source="src/operational/03_knowledge_base.py (eseguito in uno spazio "
          "separato, nessun file della pipeline scritto)", origin=prov.RICALCOLATO)
    before, excluded, kb = ctx["df_kb_before_cleaning"], ctx["df_kb_excluded"], ctx["df_kb"]
    for name, df in [("riepilogo_pulizia_chunk.csv", ctx.get("summary"))]:
        if isinstance(df, pd.DataFrame):
            w.save_df(df.reset_index(), name, "Chunk iniziali, rimossi e finali per anno")
    lens = excluded["text"].fillna("").astype(str).str.len()
    f_ex = w.save_df(excluded[["year", "page", "section", "chunk", "text"]].assign(n_chars=lens),
                     "chunk_esclusi.csv", "Chunk esclusi")
    if isinstance(ctx.get("df_quality_check"), pd.DataFrame):
        w.save_df(ctx["df_quality_check"], "controllo_qualita_chunk_esclusi.csv", "Controllo qualita' dei chunk esclusi")
    per_year = pd.DataFrame({"initial": before.groupby("year").size(), "removed": excluded.groupby("year").size(),
                             "final": kb.groupby("year").size()}).fillna(0).astype(int)
    for y in per_year.index:
        w.compare(f"chunk iniziali {y}", T.CHUNKS_INITIAL_PER_YEAR.get(int(y)), int(per_year.loc[y, "initial"]), "fase 03", origin=prov.RICALCOLATO)
        w.compare(f"chunk finali {y}", T.CHUNKS_FINAL_PER_YEAR.get(int(y)), int(per_year.loc[y, "final"]), "fase 03", origin=prov.RICALCOLATO)
    w.compare("chunk iniziali", T.CHUNKS_INITIAL, len(before), "fase 03", origin=prov.RICALCOLATO)
    w.compare("chunk rimossi", T.CHUNKS_REMOVED, len(excluded), "fase 03", origin=prov.RICALCOLATO)
    w.compare("chunk finali", T.CHUNKS_FINAL, len(kb), "fase 03", origin=prov.RICALCOLATO)
    w.compare("mediana caratteri chunk rimossi", T.REMOVED_MEDIAN_CHARS, float(lens.median()), "fase 03", origin=prov.RICALCOLATO)
    w.compare("chunk rimossi con <50 caratteri", T.REMOVED_BELOW_50, int((lens < 50).sum()), "fase 03", origin=prov.RICALCOLATO)
    kb_len = kb["text"].fillna("").astype(str).str.len()
    w.compare("media caratteri chunk finali", T.FINAL_MEAN_CHARS, round(float(kb_len.mean()), 1), "fase 03", origin=prov.RICALCOLATO)
    w.compare("mediana caratteri chunk finali", T.FINAL_MEDIAN_CHARS, float(kb_len.median()), "fase 03", origin=prov.RICALCOLATO)
    nan_text = int(before["text"].astype(str).str.strip().str.lower().isin(["nan", "none"]).sum())
    note = ""
    if nan_text:
        note = (f"{nan_text} chunk iniziali contengono solo 'nan' (pagine senza testo salvate come NaN nel "
                "checkpoint): vengono poi esclusi dalla pulizia, quindi non cambiano la KB finale")
    between = int(((lens >= 50) & (lens <= 61)).sum())
    w.compare("chunk rimossi tra 50 e 61 caratteri", T.CHUNKS_REMOVED - T.REMOVED_BELOW_50, between, "fase 03",
              origin=prov.RICALCOLATO)
    w.compare("quota di chunk rimossi (%)", 6.46, 100 * len(excluded) / len(before), "fase 03",
              origin=prov.RICALCOLATO, decimals=2)
    w.add("Pulizia dei chunk: conteggi e lunghezze", "GENERATO", [f_ex.name, "riepilogo_pulizia_chunk.csv"],
          "par. 3.3.3", note=note, origin=prov.RICALCOLATO)

    # final KB composition and consistency with artifacts/df_kb.pkl used by the pipeline
    comp = kb.groupby(["year", "section"]).size().rename("n_chunks").reset_index()
    w.save_df(comp, "kb_finale_per_anno_e_sezione.csv", "KB finale per anno e sezione")
    meta_cols = ctx.get("enriched_metadata_cols") or []
    w.compare("metadati finanziari", T.FINANCIAL_METADATA_FEATURES, len(meta_cols), "fase 03", origin=prov.RICALCOLATO)
    saved = paths.artifacts / "df_kb.pkl"
    if saved.exists():
        kb_saved = _load_pickle(saved)
        same = same_knowledge_base(kb, kb_saved)
        w.add("df_kb.pkl su Drive confrontato con la KB ricostruita (controllo di integrità)",
              "RIUSATO" if same else "ATTENZIONE", source=str(saved), origin=prov.DRIVE,
              note=("stessi chunk, sezioni, testi e chunk_type, nello stesso ordine. Dopo la parte B il file è quello "
                    "appena scritto dallo stesso codice sugli stessi input: non è una prova indipendente") if same
              else "contenuto o metadati diversi: ricreare df_kb.pkl con la parte B")
    else:
        w.add("df_kb.pkl della pipeline", "MANCANTE",
              note=f"{saved}: viene creato dalla parte B; poi rigenera questa cartella")
    if "section" in kb.columns:
        thesis_sections = None  # composition per section depends on phase-2 boundaries (see phase 02)
    return w.finish()


# ---------------------------------------------------------------------- phase 04
def export_04_text_index(paths: Paths, session=None):
    import pandas as pd
    w = ResultsWriter(paths.results, "04")
    from .phases_05_11 import attach_run_log
    from .verify import common
    attach_run_log(w, paths)
    module = (REPO_SRC / "operational" / "04_text_index.py").read_text(encoding="utf-8")
    model = re.search(r'SentenceTransformer\(\s*"([^"]+)"', module)
    cfg = {"embedding_model": model.group(1) if model else None,
           "faiss_index_type": "IndexFlatL2 su vettori normalizzati L2" if "IndexFlatL2" in module else None,
           "bm25": "BM25Okapi" if "BM25Okapi" in module else None}
    live = session["index"] if common.missing_stage(session, "04_text_index") is None else None
    if live is not None:     # computed in this runtime: this is the recalculated evidence
        cfg.update({"vettori_indicizzati": int(live.ntotal), "dimensione": int(live.d),
                    "classe_indice": type(live).__name__})
        w.compare("vettori nell'indice FAISS", T.CHUNKS_FINAL, int(live.ntotal), "indice calcolato in questa sessione",
                  origin=prov.RICALCOLATO)
        w.compare("dimensione embedding", T.EMBEDDING_DIM, int(live.d), "indice calcolato in questa sessione",
                  origin=prov.RICALCOLATO)
    idx_path = paths.artifacts / "text_index.faiss"
    if idx_path.exists():
        import faiss
        import numpy as np
        w.input(idx_path, "indice FAISS testuale salvato dalla parte B")
        idx = faiss.read_index(str(idx_path))
        if live is None:
            cfg.update({"vettori_indicizzati": int(idx.ntotal), "dimensione": int(idx.d),
                        "classe_indice": type(idx).__name__})
            w.compare("vettori nell'indice FAISS", T.CHUNKS_FINAL, int(idx.ntotal), "text_index.faiss su Drive",
                      origin=prov.DRIVE)
            w.compare("dimensione embedding", T.EMBEDDING_DIM, int(idx.d), "text_index.faiss su Drive",
                      origin=prov.DRIVE)
            w.add("Indice FAISS testuale salvato", "RIUSATO", source=str(idx_path), origin=prov.DRIVE,
                  note="letto da Drive: senza una sessione non è confrontabile con un calcolo nuovo")
        else:
            same = (live.ntotal == idx.ntotal and live.d == idx.d and bool(np.allclose(
                live.reconstruct_n(0, live.ntotal), idx.reconstruct_n(0, idx.ntotal), atol=1e-4)))
            w.add("Integrità del file text_index.faiss", "RIUSATO" if same else "ATTENZIONE", source=str(idx_path),
                  origin=prov.DRIVE,
                  note=("coincide con l'indice in memoria. La parte B scrive proprio questo file: è un controllo di "
                        "integrità, non una prova indipendente") if same else
                  "DIVERSO dall'indice calcolato in questa sessione: il file su Drive è di un'altra esecuzione")
    elif live is None:
        w.add("Indice FAISS testuale", "MANCANTE", note=str(idx_path))
    w.compare("modello di embedding", T.EMBEDDING_MODEL, cfg["embedding_model"], "04_text_index.py",
              origin=prov.CODICE)
    f = w.save_json(cfg, "configurazione_indici.json")
    w.add("Configurazione di embedding e indici", "GENERATO", [f.name], "par. 3.4.1", origin=prov.CODICE)
    return w.finish()
