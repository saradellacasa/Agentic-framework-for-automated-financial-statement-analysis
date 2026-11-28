"""Archive the saved outputs of the original thesis notebook into results/notebook_originale/.

The outputs are copied as they are (text, tables as plain text, PNG images);
nothing is recomputed. Only cells that support figures, tables or numbers in
chapters 3-4 of the thesis are archived; the "DA BUTTARE" section is excluded.

Usage: python tools/estrai_output_notebook_originale.py <TESI_DELLACASA_METRICHE_FINALI.ipynb>
"""
import base64
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "notebook_originale"

CELLS = {
    # key: (cell, folder, title)
    "estrazione_qualita": (14, "c014_qualita_estrazione", "Controllo qualita' dell'estrazione (pagine corte e vuote, par. 3.3.1)"),
    "segmentazione_qwen": (23, "c023_correzioni_qwen", "Correzioni Qwen applicate e struttura finale delle sezioni (par. 3.3.2)"),
    "eda": (26, "c026_eda", "Analisi esplorativa: Figure 3.2, 3.3, 3.4 e numeri del par. 3.3.1"),
    "pagine_corte": (33, "c033_pagine_corte", "Pagine con meno di 50 caratteri dopo l'estrazione (par. 3.3.1)"),
    "pulizia_chunk": (35, "c035_pulizia_chunk", "Pulizia dei chunk: 1.439 -> 93 esclusi -> 1.346 (par. 3.3.3)"),
    "analisi_pulizia_chunk": (36, "c036_analisi_pulizia", "Analisi della pulizia dei chunk, lunghezze e istogramma (par. 3.3.3)"),
    "grid_search": (115, "c115_grid_search", "Grid search su 120 combinazioni di pesi, 24 domande C01-C24 (par. 3.4.3)"),
    "validazione_ab": (121, "c121_validazione_ab", "Validazione indipendente A vs B (par. 3.4.3)"),
    "tabella_3_2": (124, "c124_tabella_3_2", "Validazione su 30 domande delle configurazioni A-E (Tabella 3.2)"),
    "soglia": (126, "c126_soglia", "Calibrazione della soglia di selezione, 13 valori (par. 3.4.3)"),
    "soglia_sintesi": (131, "c131_soglia_sintesi", "Sintesi della scelta della soglia 0.40 (par. 3.4.3)"),
    "figura_3_5": (194, "c194_figura_3_5", "Esempi di localizzazione delle tabelle (Figura 3.5)"),
    "topic_test": (69, "c069_c070_topic_test", "Topic classifier: metriche e classification report sul test set (Tab. 4.2)"),
    "intent_test": (87, "c087_intent_test", "Intent classifier: classification report e confusion matrix (Tab. 4.2, Fig. 4.2)"),
}


def output_text(o):
    if o.get("output_type") == "stream":
        return "".join(o.get("text", ""))
    d = o.get("data", {})
    if "text/plain" in d and "image/png" not in d:
        t = "".join(d["text/plain"])
        if not t.startswith("<IPython") and not t.startswith("<Figure"):
            return t + "\n"
    return ""


def main(nb_path):
    nb = json.load(open(nb_path, encoding="utf-8"))
    cells = nb["cells"]
    heading = [i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "DA BUTTARE" in "".join(c["source"])]
    limit = heading[0] if heading else len(cells)
    index = {}
    for key, (i, folder, title) in CELLS.items():
        assert i < limit, f"cella {i} oltre 'DA BUTTARE'"
        target = OUT / folder
        target.mkdir(parents=True, exist_ok=True)
        idx_cells = [i, 70] if key == "topic_test" else [i]
        text, items, n_img = [], [], 0
        for ci in idx_cells:
            for o in cells[ci].get("outputs", []):
                text.append(output_text(o))
                png = o.get("data", {}).get("image/png")
                if png:
                    n_img += 1
                    name = f"figura_{n_img:02d}.png"
                    (target / name).write_bytes(base64.b64decode("".join(png) if isinstance(png, list) else png))
                    items.append(name)
        (target / "output.txt").write_text("".join(text), encoding="utf-8")
        items.insert(0, "output.txt")
        index[key] = {"cell": i if len(idx_cells) == 1 else f"{idx_cells[0]}-{idx_cells[1]}",
                      "folder": folder, "title": title, "items": items}

    # confusion matrices as data
    html = "".join(cells[71]["outputs"][0]["data"]["text/html"])
    z = json.loads(re.search(r'"z":(\[\[.*?\]\])', html).group(1))
    labels = json.loads(re.search(r'"x":(\[[^\]]*\])', html).group(1))
    (OUT / "c071_topic_cm").mkdir(exist_ok=True)
    (OUT / "c071_topic_cm" / "confusion_matrix.json").write_text(json.dumps({"labels": labels, "matrix": z}, indent=1))
    index["topic_cm"] = {"cell": 71, "folder": "c071_topic_cm", "items": ["confusion_matrix.json"],
                         "title": "Topic classifier: confusion matrix del test set (Fig. 4.1)"}
    txt = "".join(cells[87]["outputs"][1]["text"])
    rows = re.findall(r"\[\s*\[?([\d\s]+)\]", txt.split("Confusion matrix:")[1])
    matrix = [[int(x) for x in r.split()] for r in rows]
    ilabels = ["lookup", "explanation", "comparison", "summary", "list", "location"]
    assert len(matrix) == 6 and all(len(r) == 6 for r in matrix)
    (OUT / "c087_intent_cm").mkdir(exist_ok=True)
    (OUT / "c087_intent_cm" / "confusion_matrix.json").write_text(json.dumps({"labels": ilabels, "matrix": matrix}, indent=1))
    index["intent_cm"] = {"cell": 87, "folder": "c087_intent_cm", "items": ["confusion_matrix.json"],
                          "title": "Intent classifier: confusion matrix del test set (Fig. 4.2)"}
    (OUT / "index.json").write_text(json.dumps(index, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Archiviati {len(index)} output in {OUT}")


if __name__ == "__main__":
    main(sys.argv[1])
