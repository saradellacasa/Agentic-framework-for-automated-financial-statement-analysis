"""Persistent results folder for the thesis outputs (TESI FINAL/risultati_tesi_segmentazione_corretta).

Every phase gets its own folder with:
- the files themselves (PNG figures, CSV tables, TXT logs, JSON metrics);
- `LEGGIMI.md`: what each file is, its thesis reference and its status;
- `report_fase_NN.pdf`: status table, comparison with the thesis and all
  figures, readable directly in the Google Drive preview.
The root gets `indice_risultati.csv` and `INDICE_risultati_tesi.pdf`.

Status of each output:
- RIUSATO      existing file or existing saved output, copied/shown as is
- GENERATO     figure/table produced now from existing data (no training,
               no OCR, no screening, no Qwen/Gemini calls)
- PREDISPOSTO  code ready but not executed (costly or manual)
- MANCANTE     the input data are not available
- ATTENZIONE   available but not consistent with the thesis
"""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path

PHASES = {
    "00": "00_inventario",
    "01": "01_import_documenti",
    "02": "02_estrazione_ocr_segmentazione",
    "03": "03_knowledge_base_chunk",
    "04": "04_indici_testuali",
    "05": "05_topic_classifier",
    "06": "06_intent_classifier",
    "07": "07_retrieval_ibrido",
    "08": "08_generazione_testuale",
    "09": "09_retrieval_visuale",
    "10": "10_orchestrazione_routing",
    "11": "11_end_to_end_llm_judge",
}

PHASE_TITLES = {
    "00": "Inventario dei file disponibili su Drive",
    "01": "Fase 01 - Import dei documenti (tesi 3.1)",
    "02": "Fase 02 - Estrazione, OCR, segmentazione e validazione (tesi 3.3.1-3.3.2)",
    "03": "Fase 03 - Knowledge base e controllo qualita' dei chunk (tesi 3.3.3, 3.4.1)",
    "04": "Fase 04 - Embedding e indici FAISS/BM25 (tesi 3.4.1)",
    "05": "Fase 05 - Topic classifier DeBERTa (tesi 3.4.2, 4.2)",
    "06": "Fase 06 - Intent classifier DeBERTa (tesi 3.4.2, 4.2)",
    "07": "Fase 07 - Retrieval testuale ibrido (tesi 3.4.2-3.4.3, 4.3)",
    "08": "Fase 08 - Generazione testuale con Qwen (tesi 3.5)",
    "09": "Fase 09 - Retrieval visuale e localizzazione tabelle (tesi 3.6, 4.4)",
    "10": "Fase 10 - Orchestrazione agentica e routing (tesi 3.7-3.8, 4.2)",
    "11": "Valutazione end-to-end LLM-as-a-Judge (tesi 4.5)",
}

STATUSES = ("RIUSATO", "GENERATO", "PREDISPOSTO", "MANCANTE", "ATTENZIONE")


@dataclass
class Output:
    phase: str
    name: str
    status: str
    files: list = field(default_factory=list)
    thesis_ref: str = ""
    source: str = ""
    note: str = ""


class ResultsWriter:
    """Collects the outputs of one phase and writes them under the results folder, NN_name/."""

    def __init__(self, root: str | Path, phase: str):
        if phase not in PHASES:
            raise ValueError(f"Fase sconosciuta: {phase}")
        self.root = Path(root)
        self.phase = phase
        self.folder = self.root / PHASES[phase]
        self.folder.mkdir(parents=True, exist_ok=True)
        self.outputs: list[Output] = []
        self.comparisons = []  # rows: grandezza, tesi, esecuzione, esito, fonte
        self.figures: list[Path] = []
        self.tables: list[tuple[str, Path]] = []

    # -------------------------------------------------------------- recording
    def add(self, name, status, files=(), thesis_ref="", source="", note=""):
        status = status.upper()
        if status not in STATUSES:
            raise ValueError(f"Stato non valido: {status}")
        rel = [str(Path(f).relative_to(self.folder)) if Path(f).is_absolute() and
               str(f).startswith(str(self.folder)) else str(f) for f in files]
        out = Output(self.phase, name, status, rel, thesis_ref, str(source), note)
        self.outputs.append(out)
        print(f"  [{status}] {name}" + (f" -> {', '.join(rel)}" if rel else "") + (f"  ({note})" if note else ""))
        return out

    def compare(self, quantity, thesis_value, observed, source="", tol=1e-6):
        if observed is None:
            verdict = "non disponibile"
        elif thesis_value is None:
            verdict = "solo esecuzione (la tesi non riporta il valore)"
        elif isinstance(thesis_value, (int, float)) and isinstance(observed, (int, float)):
            verdict = "uguale" if abs(float(thesis_value) - float(observed)) <= tol else "DIVERSO"
        else:
            verdict = "uguale" if str(thesis_value).strip() == str(observed).strip() else "DIVERSO"
        self.comparisons.append({"grandezza": quantity, "tesi": thesis_value, "esecuzione": observed,
                                 "esito": verdict, "fonte": source})
        return verdict

    # -------------------------------------------------------------- saving
    def path(self, filename) -> Path:
        p = self.folder / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def save_df(self, df, filename, title=None, index=False) -> Path:
        p = self.path(filename)
        df.to_csv(p, index=index, encoding="utf-8")
        self.tables.append((title or filename, p))
        return p

    def save_json(self, obj, filename) -> Path:
        p = self.path(filename)
        p.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        return p

    def save_text(self, text, filename) -> Path:
        p = self.path(filename)
        p.write_text(text, encoding="utf-8")
        return p

    def save_fig(self, fig, filename, dpi=150) -> Path:
        import matplotlib.pyplot as plt
        p = self.path(filename)
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        self.figures.append(p)
        return p

    def copy_file(self, src, filename=None) -> Path:
        src = Path(src)
        p = self.path(filename or src.name)
        if src.resolve() != p.resolve():
            shutil.copy2(src, p)
        if p.suffix.lower() == ".png":
            self.figures.append(p)
        return p

    # -------------------------------------------------------------- finishing
    def finish(self):
        """Write LEGGIMI.md, confronto_tesi.csv, stato_output.csv and the PDF report."""
        import pandas as pd
        status_df = pd.DataFrame([asdict(o) for o in self.outputs])
        if status_df.empty:
            status_df = pd.DataFrame(columns=["phase", "name", "status", "files", "thesis_ref", "source", "note"])
        status_df["files"] = status_df["files"].apply(lambda x: "; ".join(x) if isinstance(x, list) else x)
        status_df.to_csv(self.folder / "stato_output.csv", index=False, encoding="utf-8")
        comp_df = pd.DataFrame(self.comparisons, columns=["grandezza", "tesi", "esecuzione", "esito", "fonte"])
        if not comp_df.empty:
            comp_df.to_csv(self.folder / "confronto_tesi.csv", index=False, encoding="utf-8")
        self._write_readme(status_df, comp_df)
        self._write_pdf(status_df, comp_df)
        return status_df

    def _write_readme(self, status_df, comp_df):
        lines = [f"# {PHASE_TITLES[self.phase]}", "",
                 f"Generato il {datetime.now():%d/%m/%Y %H:%M}. Apri `report_fase_{self.phase}.pdf` "
                 "per la versione da sfogliare (tabelle e grafici in un solo file).", "",
                 "Stati: RIUSATO = output gia' esistente; GENERATO = grafico/tabella prodotto ora dai dati "
                 "esistenti, senza addestramenti, OCR, screening o chiamate a Qwen/Gemini; PREDISPOSTO = codice "
                 "pronto, non eseguito; MANCANTE = dati non disponibili; ATTENZIONE = non coerente con la tesi.", "",
                 "## Output", ""]
        for _, r in status_df.iterrows():
            lines.append(f"- **{r['status']}** - {r['name']}" + (f" (tesi: {r['thesis_ref']})" if r['thesis_ref'] else ""))
            if r["files"]:
                lines.append(f"  - file: {r['files']}")
            if r["source"]:
                lines.append(f"  - fonte: {r['source']}")
            if r["note"]:
                lines.append(f"  - nota: {r['note']}")
        if not comp_df.empty:
            lines += ["", "## Confronto con i valori della tesi", "",
                      "| grandezza | tesi | esecuzione | esito |", "|---|---|---|---|"]
            for _, r in comp_df.iterrows():
                lines.append(f"| {r['grandezza']} | {r['tesi']} | {r['esecuzione']} | {r['esito']} |")
        (self.folder / "LEGGIMI.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _write_pdf(self, status_df, comp_df):
        import matplotlib
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
        pdf_path = self.folder / f"report_fase_{self.phase}.pdf"
        with PdfPages(pdf_path) as pdf:
            _text_pages(pdf, PHASE_TITLES[self.phase], _status_lines(status_df))
            if not comp_df.empty:
                _table_pages(pdf, "Confronto con i valori della tesi", comp_df[["grandezza", "tesi", "esecuzione", "esito"]])
            for title, p in self.tables:
                try:
                    import pandas as pd
                    df = pd.read_csv(p)
                except Exception:
                    continue
                if len(df.columns) <= 9 and len(df) <= 120:
                    _table_pages(pdf, f"{title}  [{p.name}]", df)
            for p in self.figures:
                if not p.exists():
                    continue
                img = plt.imread(str(p))
                fig = plt.figure(figsize=(11.69, 8.27))
                ax = fig.add_axes([0.03, 0.03, 0.94, 0.88])
                ax.imshow(img)
                ax.axis("off")
                fig.suptitle(p.name, fontsize=10)
                pdf.savefig(fig)
                plt.close(fig)
        return pdf_path


# ---------------------------------------------------------------------- PDF helpers
def _status_lines(status_df):
    lines = []
    for _, r in status_df.iterrows():
        lines.append(f"[{r['status']}] {r['name']}" + (f"  (tesi {r['thesis_ref']})" if r["thesis_ref"] else ""))
        if r["files"]:
            lines.append(f"      file: {r['files']}")
        if r["note"]:
            lines.append(f"      nota: {r['note']}")
    return lines or ["(nessun output registrato)"]


def _wrap(line, width=120):
    import textwrap
    return textwrap.wrap(str(line), width=width, subsequent_indent="        ") or [""]


def _text_pages(pdf, title, lines, per_page=52):
    import matplotlib.pyplot as plt
    wrapped = [w for line in lines for w in _wrap(line)]
    for start in range(0, max(len(wrapped), 1), per_page):
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.text(0.04, 0.95, title, fontsize=13, weight="bold")
        fig.text(0.04, 0.91, "\n".join(wrapped[start:start + per_page]), fontsize=8,
                 family="monospace", va="top")
        pdf.savefig(fig)
        plt.close(fig)


def _table_pages(pdf, title, df, rows_per_page=28):
    import matplotlib.pyplot as plt
    df = df.copy()
    for c in df.columns:
        df[c] = df[c].map(lambda v: (f"{v:.4f}" if isinstance(v, float) else str(v))[:60])
    for start in range(0, max(len(df), 1), rows_per_page):
        chunk = df.iloc[start:start + rows_per_page]
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.text(0.04, 0.95, title, fontsize=11, weight="bold")
        ax = fig.add_axes([0.03, 0.03, 0.94, 0.88])
        ax.axis("off")
        if len(chunk):
            table = ax.table(cellText=chunk.values, colLabels=[str(c) for c in chunk.columns],
                             loc="upper center", cellLoc="left")
            table.auto_set_font_size(False)
            table.set_fontsize(7)
            table.scale(1, 1.25)
        pdf.savefig(fig)
        plt.close(fig)


# ---------------------------------------------------------------------- index of all phases
def write_global_index(root: str | Path):
    """Collect stato_output.csv of every phase into indice_risultati.csv and a PDF."""
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    root = Path(root)
    frames = []
    for code, folder in PHASES.items():
        f = root / folder / "stato_output.csv"
        if f.exists():
            df = pd.read_csv(f).fillna("")
            df.insert(0, "cartella", folder)
            frames.append(df)
    if not frames:
        print("Nessuna fase esportata.")
        return None
    index = pd.concat(frames, ignore_index=True)
    index.to_csv(root / "indice_risultati.csv", index=False, encoding="utf-8")
    counts = index.pivot_table(index="cartella", columns="status", values="name", aggfunc="count", fill_value=0)
    with PdfPages(root / "INDICE_risultati_tesi.pdf") as pdf:
        lines = [f"Generato il {datetime.now():%d/%m/%Y %H:%M}", "",
                 "Ogni cartella contiene report_fase_NN.pdf (da sfogliare), LEGGIMI.md, stato_output.csv,",
                 "confronto_tesi.csv (quando la tesi riporta valori numerici) e i file PNG/CSV/TXT.", "",
                 "Conteggio degli output per stato:", ""]
        lines += counts.to_string().splitlines()
        lines += ["", "Output da controllare (ATTENZIONE / MANCANTE):", ""]
        for _, r in index[index["status"].isin(["ATTENZIONE", "MANCANTE"])].iterrows():
            lines.append(f"[{r['status']}] {r['cartella']} - {r['name']}" + (f" ({r['note']})" if r["note"] else ""))
        _text_pages(pdf, "Risultati della tesi - indice", lines)
        _table_pages(pdf, "Tutti gli output", index[["cartella", "status", "name", "thesis_ref"]])
    print(f"Indice scritto: {root / 'INDICE_risultati_tesi.pdf'}")
    return index


@contextlib.contextmanager
def capture(writer: ResultsWriter, log_name: str, fig_prefix: str):
    """Tee stdout to a TXT file and save every plt.show() figure as PNG in the phase folder."""
    import matplotlib.pyplot as plt
    buffer = io.StringIO()
    old_show = plt.show
    counter = [0]

    class Tee(io.TextIOBase):
        def __init__(self, *streams):
            self.streams = streams

        def write(self, s):
            for st in self.streams:
                st.write(s)
            return len(s)

        def flush(self):
            for st in self.streams:
                st.flush()

    def save_show(*args, **kwargs):
        for num in plt.get_fignums():
            counter[0] += 1
            fig = plt.figure(num)
            writer.save_fig(fig, f"{fig_prefix}_{counter[0]:02d}.png")
        plt.close("all")

    plt.show = save_show
    old_stdout = sys.stdout
    sys.stdout = Tee(old_stdout, buffer)
    # Tables shown with display() are written to the TXT log as plain text.
    try:
        import IPython.display as ipd
        old_display = ipd.display
    except ImportError:
        ipd, old_display = None, None

    def text_display(*objs, **kwargs):
        for obj in objs:
            if hasattr(obj, "to_string"):
                try:
                    print(obj.to_string(max_rows=200, max_cols=30))
                    continue
                except TypeError:
                    print(obj.to_string())
                    continue
            print(obj)

    if ipd is not None:
        ipd.display = text_display
    try:
        yield text_display
    finally:
        sys.stdout = old_stdout
        plt.show = old_show
        if ipd is not None:
            ipd.display = old_display
        writer.save_text(buffer.getvalue(), log_name)
