"""Copy, byte for byte, the original notebook cells that the verification re-runs.

Source: references/notebook_originale_tesi.ipynb (the thesis notebook). The cell
numbers are those of that file. src/results/thesis_cells/cell_2xx.py come from a
later export of the same notebook, where the same cells are numbered two higher.

Also archives, with full printed precision, the tables of the saved outputs of
the calibration cells, so that a new run can be compared row by row.

Usage (from the repository root):  python tools/estrai_celle_originali.py
"""
import csv
import hashlib
import json
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "references" / "notebook_originale_tesi.ipynb"
CELLS_OUT = ROOT / "src" / "results" / "thesis_cells" / "originale"
TABLES_OUT = ROOT / "results" / "notebook_originale"

CELLS = {
    # grid search and weight / threshold calibration (thesis 3.4.3)
    109: "casi di calibrazione C01-C24", 110: "cache di retrieval a K pieno", 111: "annotazioni verificate aggiunte",
    112: "testo corretto di C20, C22, C24", 113: "cache aggiornata per C20, C22, C24", 115: "grid search 120 combinazioni",
    116: "pesi operativi contro migliore della griglia (diagnostica)", 129: "Top 5 dei casi senza pagina annotata (diagnostica)",
    118: "lettura delle 30 domande di validazione riviste", 119: "cache di retrieval della validazione",
    121: "validazione A/B (v2)", 123: "validazione A/B con annotazioni riviste", 124: "cinque configurazioni (Tabella 3.2)",
    126: "calibrazione della soglia", 131: "sintesi della scelta della soglia",
    # checks whose functions are reused (the cells are NOT executed as a whole: they write on Drive)
    237: "indipendenza dei dataset dei classificatori", 242: "esecuzione del routing (funzioni riusate)",
    253: "indipendenza del benchmark di retrieval testuale (funzione riusata)",
    270: "retrieval visuale: parametri e hash dei casi (funzioni riusate)", 271: "metriche del retrieval visuale (funzione riusata)",
}

TABLES = {  # cell: (folder, names of the tables in output order)
    115: ("c115_grid_search", ["top15", "plateau"]),
    121: ("c121_validazione_ab", ["metriche", "differenza_B_meno_A"]),
    124: ("c124_tabella_3_2", ["configurazioni"]),
    126: ("c126_soglia", ["soglie", "plateau"]),
}


class _Tables(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables, self._row, self._cell = [], None, None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.tables.append([])
        elif tag == "tr" and self.tables:
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None:
            self._row.append("".join(self._cell).strip())
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if self._row and self.tables:
                self.tables[-1].append(self._row)
            self._row = None


def first_table(html):
    parser = _Tables()
    parser.feed(html)
    return parser.tables[0] if parser.tables else None


def cell_source(nb, number):
    return "".join(nb["cells"][number]["source"])


def main():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    CELLS_OUT.mkdir(parents=True, exist_ok=True)
    (CELLS_OUT / "__init__.py").write_text("", encoding="utf-8")
    manifest = {"notebook": NOTEBOOK.name, "cells": {}}
    for number, title in CELLS.items():
        source = cell_source(nb, number)
        name = f"cella_{number:03d}.py"
        (CELLS_OUT / name).write_text(source, encoding="utf-8")
        manifest["cells"][str(number)] = {"file": name, "title": title,
                                          "sha256": hashlib.sha256(source.encode("utf-8")).hexdigest()}
    (CELLS_OUT / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    index = json.loads((TABLES_OUT / "index.json").read_text(encoding="utf-8"))
    for number, (folder, names) in TABLES.items():
        found = []
        for output in nb["cells"][number].get("outputs", []):
            html = output.get("data", {}).get("text/html")
            if html:
                table = first_table("".join(html) if isinstance(html, list) else html)
                if table:
                    found.append(table)
        if len(found) != len(names):
            raise SystemExit(f"cella {number}: {len(found)} tabelle, attese {len(names)}")
        for name, table in zip(names, found):
            with open(TABLES_OUT / folder / f"tabella_{name}.csv", "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows(table)
            print(folder, name, len(table) - 1, "righe")
    printed = "".join("".join(o.get("text", "")) for o in nb["cells"][129].get("outputs", []))
    (TABLES_OUT / "c129_top5_casi").mkdir(exist_ok=True)
    (TABLES_OUT / "c129_top5_casi" / "output.txt").write_text(printed, encoding="utf-8")
    index["top5_casi"] = {"cell": 129, "folder": "c129_top5_casi", "items": ["output.txt"],
                          "title": "Top 5 dei casi di calibrazione senza pagina annotata (diagnostica)"}
    alerts = "".join("".join(o.get("text", "")) for o in nb["cells"][19].get("outputs", []))
    (TABLES_OUT / "c019_validatore").mkdir(exist_ok=True)
    (TABLES_OUT / "c019_validatore" / "output.txt").write_text(alerts, encoding="utf-8")
    index["validatore"] = {"cell": 19, "folder": "c019_validatore", "items": ["output.txt"],
                           "title": "Validazione strutturale della segmentazione: alert prima di Qwen (par. 3.3.2)"}
    for entry in index.values():
        extra = sorted(p.name for p in (TABLES_OUT / entry["folder"]).glob("tabella_*.csv"))
        entry["items"] = [i for i in entry["items"] if not i.startswith("tabella_")] + extra
    (TABLES_OUT / "index.json").write_text(json.dumps(index, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(CELLS)} celle copiate in {CELLS_OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
