
# ==================================================================
# Original notebook cell 151 | 09_visual_retrieval
# ==================================================================
import io
from IPython.display import display


def render_pdf_page(pdf_path, page_number, zoom=2):
    """Renderizza una pagina del PDF come immagine."""

    doc = fitz.open(pdf_path)
    page_index = page_number - 1

    if page_index < 0 or page_index >= len(doc):
        n_pages = len(doc)
        doc.close()
        raise ValueError(f"Pagina {page_number} non valida. Il PDF contiene {n_pages} pagine.")

    page = doc[page_index]
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
    image = Image.open(io.BytesIO(pix.tobytes("png")))

    doc.close()
    return image


def show_pdf_page(pdf_path, page_number, zoom=2, figsize=(12, 16)):
    """Mostra una pagina del PDF."""

    image = render_pdf_page(pdf_path, page_number, zoom)

    plt.figure(figsize=figsize)
    plt.imshow(image)
    plt.axis("off")
    plt.title(f"Pagina PDF {page_number}")
    plt.show()

# ==================================================================
# Original notebook cell 152 | 09_visual_retrieval
# ==================================================================
PDF_BY_YEAR = {
    2023: documents_registry[2023]["pdf_path"],
    2024: documents_registry[2024]["pdf_path"],
    2025: documents_registry[2025]["pdf_path"]
}

print("PDF mapping:")
for year, path in PDF_BY_YEAR.items():
    print(year, "->", path)

# ==================================================================
# Original notebook cell 153 | 09_visual_retrieval
# ==================================================================
# ============================================================
# 14.2 MULTIMODAL VISUAL PAGE SCREENING
# ============================================================

import os
import re
import tempfile
import pandas as pd
import torch
import fitz


def get_visual_screening_path(year):
    return os.path.join(
        "/content/drive/MyDrive/TESI",
        f"visual_page_screening_{int(year)}.csv"
    )


VISUAL_SCREENING_PROMPT = """
Analizza la pagina PDF fornita come immagine.

Devi stabilire se contiene almeno un elemento visuale strutturato
utile per il retrieval documentale.

Considera elementi visuali strutturati:
- tabelle
- prospetti contabili
- grafici
- diagrammi
- schemi informativi

NON considerare elementi visuali strutturati:
- puro testo
- loghi
- firme
- intestazioni decorative
- linee o bordi ornamentali
- semplici elementi grafici di impaginazione

Restituisci ESATTAMENTE:

HAS_TABLE: true oppure false
HAS_CHART: true oppure false
HAS_DIAGRAM: true oppure false
VISUAL_TYPE: table, chart, diagram, mixed oppure text_only
"""


def classify_pdf_page_visual(
    pdf_path,
    page_number,
    zoom=1.5,
    max_new_tokens=60
):
    image = render_pdf_page(
        pdf_path,
        page_number,
        zoom=zoom
    )

    with tempfile.NamedTemporaryFile(
        suffix=".png",
        delete=False
    ) as tmp_file:
        image_path = tmp_file.name

    image.save(image_path)

    messages = [{
        "role": "user",
        "content": [
            {
                "type": "image",
                "path": image_path
            },
            {
                "type": "text",
                "text": VISUAL_SCREENING_PROMPT
            }
        ]
    }]

    try:
        inputs = qwen_processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False
        ).to(qwen_model.device)

        with torch.no_grad():
            outputs = qwen_model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=qwen_processor.tokenizer.eos_token_id,
                eos_token_id=qwen_processor.tokenizer.eos_token_id
            )

        generated_tokens = outputs[
            0,
            inputs["input_ids"].shape[-1]:
        ]

        response = qwen_processor.decode(
            generated_tokens,
            skip_special_tokens=True
        ).strip()

    finally:
        if os.path.exists(image_path):
            os.remove(image_path)

    return response

# ==================================================================
# Original notebook cell 154 | 09_visual_retrieval
# ==================================================================
# ============================================================
# 14.2A SCREEN ALL PDF PAGES - MULTI-YEAR
# ============================================================

all_visual_screening = []

for year, pdf_path in PDF_BY_YEAR.items():
    year = int(year)
    screening_path = get_visual_screening_path(year)

    pdf_doc = fitz.open(pdf_path)
    n_pdf_pages = len(pdf_doc)
    pdf_doc.close()

    if os.path.exists(screening_path):
        df_year_screening = pd.read_csv(screening_path)
        completed_pages = set(
            df_year_screening["page"]
            .astype(int)
        )
    else:
        df_year_screening = pd.DataFrame(
            columns=[
                "year",
                "page",
                "screening_output"
            ]
        )
        completed_pages = set()

    pages_to_screen = [
        page
        for page in range(1, n_pdf_pages + 1)
        if page not in completed_pages
    ]

    print("\n" + "=" * 100)
    print(f"ANNO {year}")
    print("=" * 100)
    print("Pagine PDF:", n_pdf_pages)
    print("Già analizzate:", len(completed_pages))
    print("Da analizzare:", len(pages_to_screen))

    for i, page_number in enumerate(
        pages_to_screen,
        start=1
    ):
        print(
            f"[{i}/{len(pages_to_screen)}] "
            f"Anno {year} | Pagina {page_number}"
        )

        result = classify_pdf_page_visual(
            pdf_path=pdf_path,
            page_number=page_number
        )

        new_row = pd.DataFrame([{
            "year": year,
            "page": page_number,
            "screening_output": result
        }])

        df_year_screening = pd.concat(
            [
                df_year_screening,
                new_row
            ],
            ignore_index=True
        )

        df_year_screening["year"] = (
            df_year_screening["year"]
            .fillna(year)
            .astype(int)
        )

        df_year_screening["page"] = (
            df_year_screening["page"]
            .astype(int)
        )

        df_year_screening = (
            df_year_screening
            .drop_duplicates(
                subset=["year", "page"],
                keep="last"
            )
            .sort_values(
                ["year", "page"]
            )
            .reset_index(drop=True)
        )

        df_year_screening.to_csv(
            screening_path,
            index=False
        )

    all_visual_screening.append(
        df_year_screening
    )

df_visual_screening = pd.concat(
    all_visual_screening,
    ignore_index=True
)

df_visual_screening = (
    df_visual_screening
    .drop_duplicates(
        subset=["year", "page"],
        keep="last"
    )
    .sort_values(
        ["year", "page"]
    )
    .reset_index(drop=True)
)

print("\n" + "=" * 100)
print("SCREENING MULTI-YEAR COMPLETATO")
print("=" * 100)

print(
    df_visual_screening
    .groupby("year")
    .size()
)

# ==================================================================
# Original notebook cell 155 | 09_visual_retrieval
# ==================================================================
# ============================================================
# 14.2B PARSE SCREENING RESULTS - MULTI-YEAR
# ============================================================

def parse_visual_screening(text):
    text = str(text)

    def get_bool(field):
        match = re.search(
            rf"{field}:\s*(true|false)",
            text,
            flags=re.IGNORECASE
        )

        return (
            match.group(1).lower() == "true"
            if match
            else False
        )

    type_match = re.search(
        r"VISUAL_TYPE:\s*([a-zA-Z_]+)",
        text,
        flags=re.IGNORECASE
    )

    visual_type = (
        type_match.group(1).lower()
        if type_match
        else "unknown"
    )

    return pd.Series({
        "has_table": get_bool("HAS_TABLE"),
        "has_chart": get_bool("HAS_CHART"),
        "has_diagram": get_bool("HAS_DIAGRAM"),
        "visual_type": visual_type
    })


parsed = (
    df_visual_screening["screening_output"]
    .apply(parse_visual_screening)
)

df_visual_screening = pd.concat(
    [
        df_visual_screening[
            ["year", "page", "screening_output"]
        ].reset_index(drop=True),
        parsed.reset_index(drop=True)
    ],
    axis=1
)


STRUCTURED_TYPES = {
    "table",
    "chart",
    "diagram",
    "mixed"
}


df_visual_screening["visual_candidate"] = (
    df_visual_screening["has_table"]
    | df_visual_screening["has_chart"]
    | df_visual_screening["has_diagram"]
    | df_visual_screening["visual_type"].isin(
        STRUCTURED_TYPES
    )
)


visual_candidate_pages = (
    df_visual_screening.loc[
        df_visual_screening["visual_candidate"],
        ["year", "page"]
    ]
    .astype({
        "year": int,
        "page": int
    })
    .drop_duplicates()
    .sort_values(
        ["year", "page"]
    )
    .reset_index(drop=True)
)


print(
    "Pagine visuali rilevate:",
    len(visual_candidate_pages)
)

print(
    "\nCandidate per anno:"
)

print(
    visual_candidate_pages
    .groupby("year")
    .size()
)


display(
    visual_candidate_pages.head(20)
)

# ==================================================================
# Original notebook cell 160 | 09_visual_retrieval
# ==================================================================
# ============================================================
# 14.3 VISUAL DESCRIPTION FOR RETRIEVAL - MULTI-YEAR
# ============================================================

import tempfile

VISUAL_RETRIEVAL_PROMPT = """Analizza la pagina del Bilancio d'Esercizio di Generali Italia fornita come immagine.

L'obiettivo è creare una descrizione testuale della pagina da utilizzare successivamente nel retrieval.

Descrivi sia il contenuto testuale sia gli elementi visuali presenti nella pagina.

Regole:
- Usa esclusivamente informazioni visibili nella pagina.
- Non inventare informazioni.
- Indica chiaramente se sono presenti tabelle, grafici o altri elementi visuali strutturati.
- Se è presente una tabella, descrivi che cosa rappresenta, le principali righe, colonne, categorie e indicatori.
- Se è presente un grafico, descrivi che cosa rappresenta, le variabili e le relazioni principali.
- Riporta titolo, argomento, periodi e unità di misura rilevanti.
- Non trascrivere integralmente tutte le righe e tutti i valori numerici.
- Includi i termini e i concetti necessari per permettere a una query semanticamente pertinente di recuperare questa pagina.
- Mantieni la descrizione sintetica ma informativa.

Restituisci esattamente questa struttura:

HAS_TABLE:
true oppure false

HAS_CHART:
true oppure false

VISUAL_TYPE:
table, chart, mixed, text_only oppure other

TITLE:
Titolo o argomento principale della pagina.

UNIT:
Valuta e scala numerica, se rilevanti.

PERIODS:
Anni o periodi rappresentati.

DESCRIPTION:
Descrizione sintetica del contenuto testuale e visuale della pagina, indicando di cosa tratta e quali informazioni principali rappresenta.

KEY_TERMS:
Elenco sintetico dei principali concetti, indicatori, categorie e voci presenti nella pagina.
"""


def describe_pdf_page_for_retrieval(
    pdf_path,
    year,
    page_number,
    zoom=2,
    max_new_tokens=400
):
    image = render_pdf_page(
        pdf_path,
        page_number,
        zoom
    )

    with tempfile.NamedTemporaryFile(
        suffix=".png",
        delete=False
    ) as tmp_file:
        image_path = tmp_file.name

    image.save(image_path)

    messages = [{
        "role": "user",
        "content": [
            {
                "type": "image",
                "path": image_path
            },
            {
                "type": "text",
                "text": (
                    f"Pagina PDF: {page_number}\n\n"
                    f"{VISUAL_RETRIEVAL_PROMPT}"
                )
            }
        ]
    }]

    try:
        inputs = qwen_processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False
        ).to(qwen_model.device)

        with torch.no_grad():
            outputs = qwen_model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.05,
                pad_token_id=qwen_processor.tokenizer.eos_token_id,
                eos_token_id=qwen_processor.tokenizer.eos_token_id
            )

        generated_tokens = outputs[
            0,
            inputs["input_ids"].shape[-1]:
        ]

        description = qwen_processor.decode(
            generated_tokens,
            skip_special_tokens=True
        ).strip()

    finally:
        if os.path.exists(image_path):
            os.remove(image_path)

    return {
        "year": int(year),
        "page": int(page_number),
        "visual_description": description
    }

# ==================================================================
# Original notebook cell 162 | 09_visual_retrieval
# ==================================================================
# ============================================================
# 14.4 BUILD VISUAL DESCRIPTION KB - MULTI-YEAR
# ============================================================

VISUAL_KB_PATH = "/content/drive/MyDrive/TESI/visual_descriptions_kb.csv"
VISUAL_BATCH_SIZE = 124

if os.path.exists(VISUAL_KB_PATH):
    df_visual_descriptions = pd.read_csv(VISUAL_KB_PATH)

    if "year" not in df_visual_descriptions.columns:
        df_visual_descriptions["year"] = 2025
        print("Vecchia Visual KB rilevata: descrizioni esistenti assegnate al 2025.")

    df_visual_descriptions["year"] = df_visual_descriptions["year"].astype(int)
    df_visual_descriptions["page"] = df_visual_descriptions["page"].astype(int)

    completed_pages = set(zip(
        df_visual_descriptions["year"],
        df_visual_descriptions["page"]
    ))

    print("Descrizioni già presenti:", len(df_visual_descriptions))

else:
    df_visual_descriptions = pd.DataFrame(
        columns=["year", "page", "source_type", "visual_description"]
    )
    completed_pages = set()
    print("Nuova Visual Description KB.")

visual_candidates = [
    (int(row["year"]), int(row["page"]))
    for _, row in visual_candidate_pages.iterrows()
]

pages_to_process = [
    (year, page)
    for year, page in visual_candidates
    if (year, page) not in completed_pages
]

current_batch = pages_to_process[:VISUAL_BATCH_SIZE]

print("Pagine candidate totali:", len(visual_candidates))
print("Pagine già descritte:", len(completed_pages))
print("Pagine ancora da descrivere:", len(pages_to_process))
print("Pagine elaborate in questo batch:", len(current_batch))

new_rows = []

for i, (year, page_number) in enumerate(current_batch, start=1):
    print("\n" + "=" * 100)
    print(f"[{i}/{len(current_batch)}] QWEN VISUAL DESCRIPTION | {year} | PAGE {page_number}")
    print("=" * 100)

    result = describe_pdf_page_for_retrieval(
        pdf_path=PDF_BY_YEAR[year],
        year=year,
        page_number=page_number,
        zoom=2,
        max_new_tokens=400
    )

    new_rows.append({
        "year": year,
        "page": page_number,
        "source_type": "visual_description",
        "visual_description": result["visual_description"]
    })

    print(result["visual_description"])

    df_temp = pd.concat(
        [df_visual_descriptions, pd.DataFrame(new_rows)],
        ignore_index=True
    )

    df_temp["year"] = df_temp["year"].astype(int)
    df_temp["page"] = df_temp["page"].astype(int)

    df_temp = (
        df_temp
        .drop_duplicates(subset=["year", "page"], keep="last")
        .sort_values(["year", "page"])
        .reset_index(drop=True)
    )

    df_temp.to_csv(VISUAL_KB_PATH, index=False)

df_visual_descriptions = pd.read_csv(VISUAL_KB_PATH)
df_visual_descriptions["year"] = df_visual_descriptions["year"].astype(int)
df_visual_descriptions["page"] = df_visual_descriptions["page"].astype(int)

completed_after_batch = set(zip(
    df_visual_descriptions["year"],
    df_visual_descriptions["page"]
))

remaining_pages = [
    candidate
    for candidate in visual_candidates
    if candidate not in completed_after_batch
]

print("\n" + "=" * 100)
print("BATCH COMPLETATO")
print("=" * 100)
print("Descrizioni visuali salvate:", len(df_visual_descriptions))
print("Pagine ancora mancanti:", len(remaining_pages))
print("\nDescrizioni per anno:")
print(df_visual_descriptions.groupby("year").size())

display(df_visual_descriptions.tail(10))

# ==================================================================
# Original notebook cell 163 | 09_visual_retrieval
# ==================================================================
# ============================================================
# 14.4B COMPLETA AUTOMATICAMENTE TUTTA LA VISUAL DESCRIPTION KB
# ============================================================

while True:
    df_visual_descriptions = pd.read_csv(VISUAL_KB_PATH)
    df_visual_descriptions["year"] = df_visual_descriptions["year"].astype(int)
    df_visual_descriptions["page"] = df_visual_descriptions["page"].astype(int)

    completed_pages = set(zip(df_visual_descriptions["year"], df_visual_descriptions["page"]))

    pages_to_process = [
        (int(row["year"]), int(row["page"]))
        for _, row in visual_candidate_pages.iterrows()
        if (int(row["year"]), int(row["page"])) not in completed_pages
    ]

    if not pages_to_process:
        print("\nVisual Description KB completata.")
        break

    current_batch = pages_to_process[:VISUAL_BATCH_SIZE]

    print("\nPagine ancora da descrivere:", len(pages_to_process))
    print("Pagine elaborate nel batch:", len(current_batch))

    for i, (year, page_number) in enumerate(current_batch, start=1):
        print(f"[{i}/{len(current_batch)}] {year} | PAGE {page_number}")

        result = describe_pdf_page_for_retrieval(
            pdf_path=PDF_BY_YEAR[year],
            year=year,
            page_number=page_number,
            zoom=2,
            max_new_tokens=400
        )

        new_row = pd.DataFrame([{
            "year": year,
            "page": page_number,
            "source_type": "visual_description",
            "visual_description": result["visual_description"]
        }])

        df_visual_descriptions = pd.concat(
            [df_visual_descriptions, new_row],
            ignore_index=True
        )

        df_visual_descriptions = (
            df_visual_descriptions
            .drop_duplicates(subset=["year", "page"], keep="last")
            .sort_values(["year", "page"])
            .reset_index(drop=True)
        )

        df_visual_descriptions.to_csv(VISUAL_KB_PATH, index=False)

print("Descrizioni totali:", len(df_visual_descriptions))
print("\nDescrizioni per anno:")
print(df_visual_descriptions.groupby("year").size())

# ==================================================================
# Original notebook cell 164 | 09_visual_retrieval
# ==================================================================
# ============================================================
# 14.5 PREPARE VISUAL RETRIEVAL KB - MULTI-YEAR
# ============================================================

VISUAL_KB_PATH = "/content/drive/MyDrive/TESI/visual_descriptions_kb.csv"

if not os.path.exists(VISUAL_KB_PATH):
    raise FileNotFoundError("Visual Description KB non trovata.")

df_visual_kb = pd.read_csv(VISUAL_KB_PATH)

required_cols = {"year", "page", "visual_description"}
missing_cols = required_cols - set(df_visual_kb.columns)

if missing_cols:
    raise ValueError(
        "Visual KB non ancora multi-year. "
        f"Colonne mancanti: {sorted(missing_cols)}"
    )

df_visual_kb["year"] = df_visual_kb["year"].astype(int)
df_visual_kb["page"] = df_visual_kb["page"].astype(int)

df_visual_kb["visual_description"] = (
    df_visual_kb["visual_description"]
    .fillna("")
    .astype(str)
    .str.strip()
)

# ------------------------------------------------------------
# Mantiene solo le pagine candidate dello screening corrente
# ------------------------------------------------------------

CURRENT_VISUAL_CANDIDATES = set(
    (int(row["year"]), int(row["page"]))
    for _, row in visual_candidate_pages.iterrows()
)

current_candidate_index = pd.MultiIndex.from_tuples(
    CURRENT_VISUAL_CANDIDATES,
    names=["year", "page"]
)

df_visual_kb = (
    df_visual_kb[
        pd.MultiIndex.from_frame(
            df_visual_kb[["year", "page"]]
        ).isin(current_candidate_index)
    ]
    .loc[
        lambda x: x["visual_description"] != ""
    ]
    .drop_duplicates(
        subset=["year", "page"],
        keep="last"
    )
    .sort_values(["year", "page"])
    .reset_index(drop=True)
)

# ------------------------------------------------------------
# Testo utilizzato dal retrieval
# ------------------------------------------------------------

df_visual_kb["visual_retrieval_text"] = (
    "TIPO SORGENTE: descrizione visuale della pagina\n"
    + "ANNO: "
    + df_visual_kb["year"].astype(str)
    + "\nPAGINA: "
    + df_visual_kb["page"].astype(str)
    + "\n"
    + df_visual_kb["visual_description"]
)

print("=" * 100)
print("VISUAL RETRIEVAL KB - MULTI-YEAR")
print("=" * 100)

print("Candidate screening:", len(CURRENT_VISUAL_CANDIDATES))
print("Descrizioni utilizzabili:", len(df_visual_kb))
print(
    "Pagine uniche year-page:",
    len(df_visual_kb[["year", "page"]].drop_duplicates())
)
print(
    "Descrizioni vuote:",
    (df_visual_kb["visual_description"] == "").sum()
)
print("\nDescrizioni per anno:")
print(df_visual_kb.groupby("year").size())

# ==================================================================
# Original notebook cell 168 | 09_visual_retrieval
# ==================================================================
def extract_visual_type(description):
    text = str(description)

    table_match = re.search(r"HAS_TABLE:\s*(true|false)", text, flags=re.IGNORECASE)
    chart_match = re.search(r"HAS_CHART:\s*(true|false)", text, flags=re.IGNORECASE)
    type_match = re.search(r"VISUAL_TYPE:\s*([a-zA-Z_]+)", text, flags=re.IGNORECASE)

    return pd.Series({
        "has_table": table_match.group(1).lower() == "true" if table_match else False,
        "has_chart": chart_match.group(1).lower() == "true" if chart_match else False,
        "visual_type": type_match.group(1).lower() if type_match else "unknown"
    })


visual_type_check = df_visual_kb["visual_description"].apply(extract_visual_type)

df_visual_kb_check = pd.concat(
    [df_visual_kb.reset_index(drop=True), visual_type_check.reset_index(drop=True)],
    axis=1
)

print("Descrizioni totali:", len(df_visual_kb_check))
print("\nVISUAL_TYPE:")
print(df_visual_kb_check["visual_type"].value_counts(dropna=False))
print("\nHAS_TABLE:")
print(df_visual_kb_check["has_table"].value_counts(dropna=False))
print("\nHAS_CHART:")
print(df_visual_kb_check["has_chart"].value_counts(dropna=False))

STRUCTURED_VISUAL_TYPES = {"table", "chart", "mixed"}

structured_mask = (
    df_visual_kb_check["has_table"]
    | df_visual_kb_check["has_chart"]
    | df_visual_kb_check["visual_type"].isin(STRUCTURED_VISUAL_TYPES)
)

df_visual_kb_active = df_visual_kb_check[structured_mask].copy().reset_index(drop=True)

if len(df_visual_kb_active) == 0:
    raise ValueError("Nessuna descrizione strutturata disponibile.")

print("\n" + "=" * 100)
print("ACTIVE STRUCTURED DESCRIPTION KB")
print("=" * 100)
print("Description originali:", len(df_visual_kb))
print("Description strutturate attive:", len(df_visual_kb_active))
print("Description escluse:", len(df_visual_kb) - len(df_visual_kb_active))
print(
    "Pagine attive year-page:",
    len(df_visual_kb_active[["year", "page"]].drop_duplicates())
)
print("\nPagine attive per anno:")
print(df_visual_kb_active.groupby("year").size())

# ==================================================================
# Original notebook cell 169 | 09_visual_retrieval
# ==================================================================
print("Visual KB caricata:", len(df_visual_kb))
print("Visual KB attiva:", len(df_visual_kb_active))
print(
    "Pagine attive year-page:",
    len(df_visual_kb_active[["year", "page"]].drop_duplicates())
)


# ==================================================================
# Original notebook cell 170 | 09_visual_retrieval
# ==================================================================
print("=" * 100)
print("FINAL VISUAL KB CHECK")
print("=" * 100)

print("Candidate dallo screening:", len(visual_candidate_pages))
print("Descrizioni totali salvate:", len(df_visual_kb))
print("Descrizioni strutturate attive:", len(df_visual_kb_active))
print(
    "Pagine attive year-page:",
    len(df_visual_kb_active[["year", "page"]].drop_duplicates())
)

candidate_set = set(
    (int(row["year"]), int(row["page"]))
    for _, row in visual_candidate_pages.iterrows()
)

active_set = set(
    zip(
        df_visual_kb_active["year"].astype(int),
        df_visual_kb_active["page"].astype(int)
    )
)

# ==================================================================
# Original notebook cell 171 | 09_visual_retrieval
# ==================================================================
# ============================================================
# CHECK COERENZA SCREENING -> DESCRIPTION KB -> ACTIVE KB
# ============================================================

candidate_set = set(
    (int(row["year"]), int(row["page"]))
    for _, row in visual_candidate_pages.iterrows()
)

description_set = set(
    zip(
        df_visual_kb["year"].astype(int),
        df_visual_kb["page"].astype(int)
    )
)

active_set = set(
    zip(
        df_visual_kb_active["year"].astype(int),
        df_visual_kb_active["page"].astype(int)
    )
)

print("=" * 100)
print("VISUAL PIPELINE CONSISTENCY CHECK")
print("=" * 100)

print("Candidate screening:", len(candidate_set))
print("Pagine con description:", len(description_set))
print("Pagine attive finali:", len(active_set))

print("\nCANDIDATE SENZA DESCRIPTION:")
print(sorted(candidate_set - description_set))

print("\nDESCRIPTION NON PIÙ CANDIDATE:")
print(sorted(description_set - candidate_set))

print("\nCANDIDATE ESCLUSE DALLA KB ATTIVA:")
print(sorted(candidate_set - active_set))

print("\nPAGINE ATTIVE NON PRESENTI NELLO SCREENING:")
print(sorted(active_set - candidate_set))

print("\nDESCRIPTION CLASSIFICATE TEXT_ONLY:")
display(
    df_visual_kb_check.loc[
        ~structured_mask,
        [
            "year",
            "page",
            "visual_type",
            "has_table",
            "has_chart"
        ]
    ]
)

# ==================================================================
# Original notebook cell 173 | 09_visual_retrieval
# ==================================================================
# ============================================================
# 14.7B VISUAL PAGE METADATA ENRICHMENT - MULTI-YEAR
# ============================================================

df_kb_metadata = df_kb.copy()

df_kb_metadata["year"] = pd.to_numeric(df_kb_metadata["year"], errors="coerce")
df_kb_metadata["page"] = pd.to_numeric(df_kb_metadata["page"], errors="coerce")

df_kb_metadata = (
    df_kb_metadata
    .dropna(subset=["year", "page"])
    .copy()
)

df_kb_metadata["year"] = df_kb_metadata["year"].astype(int)
df_kb_metadata["page"] = df_kb_metadata["page"].astype(int)

# ------------------------------------------------------------
# Metadata booleani
# True se almeno un chunk della pagina è True
# ------------------------------------------------------------

VISUAL_BOOL_METADATA = [
    "mentions_danni",
    "mentions_vita",
    "topic_utile_risultato",
    "topic_premi",
    "topic_sinistri",
    "topic_riserve",
    "topic_investimenti",
    "topic_stato_patrimoniale",
    "topic_solvency_capitale",
    "topic_indicatori_danni",
    "topic_governance_assemblea",
    "topic_revisione_controllo",
    "contains_euro_amount",
    "contains_percentage",
    "contains_year_comparison",
    "is_table_like",
    "is_table_or_numeric_block"
]

VISUAL_BOOL_METADATA = [
    col
    for col in VISUAL_BOOL_METADATA
    if col in df_kb_metadata.columns
]

page_bool_metadata = (
    df_kb_metadata
    .groupby(["year", "page"])[VISUAL_BOOL_METADATA]
    .max()
    .reset_index()
)

# ------------------------------------------------------------
# Metadata categoriali
# Una pagina può contenere più chunk
# ------------------------------------------------------------

def unique_nonempty_values(series):
    return list(
        dict.fromkeys(
            str(value).strip()
            for value in series.dropna()
            if str(value).strip()
        )
    )

page_structural_metadata = (
    df_kb_metadata
    .groupby(["year", "page"])
    .agg(
        sections=("section", unique_nonempty_values),
        chunk_types=("chunk_type", unique_nonempty_values),
        document_families=("document_family", unique_nonempty_values)
    )
    .reset_index()
)

# ------------------------------------------------------------
# Metadata finali per pagina
# ------------------------------------------------------------

page_metadata = (
    page_bool_metadata
    .merge(
        page_structural_metadata,
        on=["year", "page"],
        how="outer",
        validate="one_to_one"
    )
)

# ------------------------------------------------------------
# Merge con Visual KB
# ------------------------------------------------------------

df_visual_kb_active = (
    df_visual_kb_active
    .merge(
        page_metadata,
        on=["year", "page"],
        how="left",
        sort=False,
        validate="one_to_one"
    )
)

for col in VISUAL_BOOL_METADATA:
    df_visual_kb_active[col] = (
        df_visual_kb_active[col]
        .fillna(False)
        .astype(bool)
    )

for col in ["sections", "chunk_types", "document_families"]:
    df_visual_kb_active[col] = (
        df_visual_kb_active[col]
        .apply(lambda x: x if isinstance(x, list) else [])
    )

print("Pagine Visual KB:", len(df_visual_kb_active))
print("Metadata booleani aggiunti:", len(VISUAL_BOOL_METADATA))
print("Metadata strutturali aggiunti:", 3)
print("\nPagine per anno:")
print(df_visual_kb_active.groupby("year").size())

# ==================================================================
# Original notebook cell 174 | 09_visual_retrieval
# ==================================================================
# ============================================================
# 14.7C VISUAL METADATA SCORE
# ============================================================

def compute_visual_metadata_score(
    doc,
    query_info,
    query_features,
    intent_info=None
):
    score = 0.0

    sections = doc.get(
        "sections",
        []
    ) or []

    chunk_types = doc.get(
        "chunk_types",
        []
    ) or []

    document_families = doc.get(
        "document_families",
        []
    ) or []


    # --------------------------------------------------------
    # 1. DeBERTa Topic
    # --------------------------------------------------------

    for pred in query_info[
        "top_predictions"
    ]:

        label = pred["query_type"]
        confidence = pred["confidence"]

        config = label_config.get(
            label,
            {}
        )

        preferred_chunk_types = (
            config.get(
                "preferred_chunk_types",
                []
            )
        )

        preferred_sections = (
            config.get(
                "preferred_sections",
                []
            )
        )

        if any(
            chunk_type
            in preferred_chunk_types
            for chunk_type in chunk_types
        ):
            score += (
                0.22 * confidence
            )

        if any(
            section
            in preferred_sections
            for section in sections
        ):
            score += (
                0.18 * confidence
            )


    # --------------------------------------------------------
    # 2. Famiglia documentale
    # --------------------------------------------------------

    if (
        query_features.get(
            "asks_governance_assemblea"
        )
        and "verbale_assemblea"
        in document_families
    ):
        score += 0.12

    if (
        query_features.get(
            "asks_revisione_controllo"
        )
        and any(
            family in {
                "relazione_revisione",
                "relazione_collegio_sindacale"
            }
            for family
            in document_families
        )
    ):
        score += 0.12


    # --------------------------------------------------------
    # 3. Danni / Vita
    # --------------------------------------------------------

    if (
        query_features.get(
            "asks_danni"
        )
        and doc.get(
            "mentions_danni",
            False
        )
    ):
        score += 0.12

    if (
        query_features.get(
            "asks_vita"
        )
        and doc.get(
            "mentions_vita",
            False
        )
    ):
        score += 0.12


    # --------------------------------------------------------
    # 4. Topic finanziari
    # --------------------------------------------------------

    topic_mapping = {
        "asks_utile":
            "topic_utile_risultato",

        "asks_premi":
            "topic_premi",

        "asks_sinistri":
            "topic_sinistri",

        "asks_riserve":
            "topic_riserve",

        "asks_investimenti":
            "topic_investimenti",

        "asks_stato_patrimoniale":
            "topic_stato_patrimoniale",

        "asks_solvency":
            "topic_solvency_capitale",

        "asks_indicatori_danni":
            "topic_indicatori_danni",

        "asks_governance_assemblea":
            "topic_governance_assemblea",

        "asks_revisione_controllo":
            "topic_revisione_controllo"
    }

    for (
        query_key,
        metadata_key
    ) in topic_mapping.items():

        if (
            query_features.get(
                query_key
            )
            and doc.get(
                metadata_key,
                False
            )
        ):
            score += 0.12


    # --------------------------------------------------------
    # 5. Informazioni quantitative
    # --------------------------------------------------------

    if (
        query_features.get(
            "asks_number"
        )
        and doc.get(
            "contains_euro_amount",
            False
        )
    ):
        score += 0.05

    if (
        query_features.get(
            "asks_percentage"
        )
        and doc.get(
            "contains_percentage",
            False
        )
    ):
        score += 0.05

    if doc.get(
        "contains_year_comparison",
        False
    ):
        score += 0.02


    # --------------------------------------------------------
    # 6. Intent DeBERTa
    # --------------------------------------------------------

    if intent_info is not None:

        intent = intent_info.get(
            "primary_intent",
            "lookup"
        )

        structured_page = (
            doc.get(
                "has_table",
                False
            )
            or doc.get(
                "has_chart",
                False
            )
            or doc.get(
                "is_table_like",
                False
            )
            or doc.get(
                "is_table_or_numeric_block",
                False
            )
        )

        contains_numeric = (
            doc.get(
                "contains_euro_amount",
                False
            )
            or doc.get(
                "contains_percentage",
                False
            )
        )

        has_structured_chunk = any(
            chunk_type
            in STRUCTURED_FINANCIAL_CHUNK_TYPES
            for chunk_type
            in chunk_types
        )

        has_narrative_chunk = any(
            chunk_type
            in NARRATIVE_CHUNK_TYPES
            for chunk_type
            in chunk_types
        )

        if intent == "lookup":

            if contains_numeric:
                score += 0.07

            if structured_page:
                score += 0.03

            if has_structured_chunk:
                score += 0.04

        elif intent == "explanation":

            if (
                "relazione_gestione"
                in chunk_types
            ):
                score += 0.12

            elif has_narrative_chunk:
                score += 0.07

            if (
                contains_numeric
                or structured_page
            ):
                score += 0.01

        elif intent == "comparison":

            if doc.get(
                "contains_year_comparison",
                False
            ):
                score += 0.10

            if structured_page:
                score += 0.05

            if has_structured_chunk:
                score += 0.03

        elif intent == "summary":

            if (
                "relazione_gestione"
                in chunk_types
            ):
                score += 0.08

            elif has_narrative_chunk:
                score += 0.05

        elif intent == "list":

            if structured_page:
                score += 0.07

            if has_structured_chunk:
                score += 0.04


    return float(score)


print(
    "Visual metadata scoring disponibile."
)

# ==================================================================
# Original notebook cell 176 | 09_visual_retrieval
# ==================================================================
print("Generating embeddings for structured descriptions...")

visual_embeddings = embedding_model.encode(
    df_visual_kb_active["visual_retrieval_text"].tolist(),
    show_progress_bar=True
)

visual_embeddings = np.array(visual_embeddings).astype("float32")
faiss.normalize_L2(visual_embeddings)

visual_index = faiss.IndexFlatL2(visual_embeddings.shape[1])
visual_index.add(visual_embeddings)

visual_bm25_corpus = (
    df_visual_kb_active["visual_retrieval_text"]
    .astype(str)
    .apply(tokenize_for_bm25)
    .tolist()
)

visual_bm25_index = BM25Okapi(visual_bm25_corpus)

print("\n" + "=" * 100)
print("STRUCTURED DESCRIPTION INDEX READY")
print("=" * 100)
print("FAISS documents:", visual_index.ntotal)
print("BM25 documents:", len(visual_bm25_corpus))
print("Embedding dimension:", visual_embeddings.shape[1])

# ==================================================================
# Original notebook cell 177 | 09_visual_retrieval
# ==================================================================
def retrieve_visual_descriptions(
    query,
    k=6,
    candidate_k=None,
    faiss_weight=0.315,
    bm25_weight=0.585,
    metadata_weight=0.10,
    intent_info=None,
    target_years=None
):
    if candidate_k is None:
        candidate_k = len(df_visual_kb_active)

    candidate_k = min(candidate_k, len(df_visual_kb_active))

    # --------------------------------------------------------
    # QUERY ANALYSIS
    # --------------------------------------------------------

    query_info = classify_query(query, top_k=3)
    query_features = extract_query_features(query)

    if intent_info is None:
        intent_info = detect_query_intent_v2(query)

    if target_years is not None:
        target_years = {int(year) for year in target_years}

    # --------------------------------------------------------
    # FAISS
    # --------------------------------------------------------

    query_embedding = embedding_model.encode([query])
    query_embedding = np.asarray(query_embedding, dtype="float32")
    faiss.normalize_L2(query_embedding)

    distances, indices = visual_index.search(query_embedding, candidate_k)
    faiss_similarities = 1 - distances[0] / 2
    faiss_scores_norm = minmax_normalize(faiss_similarities)

    merged = {}

    for idx, raw_score, norm_score in zip(indices[0], faiss_similarities, faiss_scores_norm):
        idx = int(idx)
        doc = df_visual_kb_active.iloc[idx].to_dict()

        if target_years is not None and int(doc["year"]) not in target_years:
            continue

        merged[idx] = doc
        merged[idx]["visual_faiss_score_raw"] = float(raw_score)
        merged[idx]["visual_faiss_score"] = float(norm_score)

    # --------------------------------------------------------
    # BM25
    # --------------------------------------------------------

    bm25_scores = visual_bm25_index.get_scores(tokenize_for_bm25(query))
    top_bm25_indices = np.argsort(bm25_scores)[::-1][:candidate_k]
    top_bm25_scores = bm25_scores[top_bm25_indices]
    top_bm25_scores_norm = minmax_normalize(top_bm25_scores)

    for idx, raw_score, norm_score in zip(top_bm25_indices, top_bm25_scores, top_bm25_scores_norm):
        idx = int(idx)
        doc = df_visual_kb_active.iloc[idx].to_dict()

        if target_years is not None and int(doc["year"]) not in target_years:
            continue

        if idx not in merged:
            merged[idx] = doc

        merged[idx]["visual_bm25_score_raw"] = float(raw_score)
        merged[idx]["visual_bm25_score"] = float(norm_score)

    # --------------------------------------------------------
    # HYBRID FUSION
    # --------------------------------------------------------

    results = []

    for doc in merged.values():
        faiss_score = float(doc.get("visual_faiss_score", 0))
        bm25_score = float(doc.get("visual_bm25_score", 0))

        metadata_score = compute_visual_metadata_score(
            doc=doc,
            query_info=query_info,
            query_features=query_features,
            intent_info=intent_info
        )

        doc["visual_metadata_score"] = float(metadata_score)
        doc["visual_score"] = float(
            faiss_weight * faiss_score
            + bm25_weight * bm25_score
            + metadata_weight * metadata_score
        )

        doc["retrieval_source"] = "visual_description"
        doc["query_type"] = query_info["query_type"]
        doc["query_intent"] = intent_info["primary_intent"]

        results.append(doc)

    results = sorted(results, key=lambda x: x["visual_score"], reverse=True)


    # --------------------------------------------------------
    # COMPARISON: MULTIPLE VISUAL CANDIDATES
    # --------------------------------------------------------

    if (
        intent_info["primary_intent"] == "comparison"
        and target_years is not None
        and len(target_years) > 1
    ):

        comparison_results = []
        seen = set()

        # Garantisce piu' candidati per ogni bilancio.
        for year in sorted(target_years, reverse=True):

            year_results = [
                doc for doc in results
                if int(doc["year"]) == year
            ]

            for doc in year_results[:3]:

                key = (
                    int(doc["year"]),
                    int(doc["page"])
                )

                if key not in seen:
                    comparison_results.append(doc)
                    seen.add(key)

        # Mantiene anche altri candidati rilevanti.
        target_count = max(
            int(k),
            3 * len(target_years)
        )

        for doc in results:

            if len(comparison_results) >= target_count:
                break

            key = (
                int(doc["year"]),
                int(doc["page"])
            )

            if key not in seen:
                comparison_results.append(doc)
                seen.add(key)

        return comparison_results

    return results[:k]


print("Structured Description Retrieval multi-year disponibile.")

# ==================================================================
# Original notebook cell 182 | 09_visual_retrieval
# ==================================================================
def retrieve_text_and_visual(
    query,
    text_k=6,
    visual_k=6,
    intent_info=None,
    target_years=None
):
    if intent_info is None:
        intent_info = detect_query_intent_v2(query)

    _, text_results, _ = select_hybrid_evidence(
        query=query,
        candidate_k=300,
        max_docs=text_k,
        intent_info=intent_info
    )

    visual_results = retrieve_visual_descriptions(
        query=query,
        k=visual_k,
        intent_info=intent_info,
        target_years=target_years
    )

    return {
        "query": query,
        "intent_info": intent_info,
        "target_years": target_years,
        "text_results": text_results,
        "visual_results": visual_results
    }

# ==================================================================
# Original notebook cell 184 | 09_visual_retrieval
# ==================================================================
import cv2

def detect_horizontal_table_groups(image, min_line_width_ratio=0.45, merge_y_ratio=0.004, group_gap_ratio=0.045, min_group_lines=2):
    gray = np.array(image.convert("L"))
    page_height, page_width = gray.shape

    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 31, 15
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, page_width // 8), 1))
    horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(horizontal, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_line_width = page_width * min_line_width_ratio
    lines = []

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w >= min_line_width:
            lines.append({"x1": int(x), "y": int(y + h / 2), "x2": int(x + w)})

    if not lines:
        return []

    lines = sorted(lines, key=lambda x: x["y"])
    merge_y_threshold = max(1, int(page_height * merge_y_ratio))
    merged_lines = []

    for line in lines:
        if not merged_lines:
            merged_lines.append(line.copy())
            continue

        previous = merged_lines[-1]

        if abs(line["y"] - previous["y"]) <= merge_y_threshold:
            previous["x1"] = min(previous["x1"], line["x1"])
            previous["x2"] = max(previous["x2"], line["x2"])
            previous["y"] = int((previous["y"] + line["y"]) / 2)
        else:
            merged_lines.append(line.copy())

    group_gap_threshold = max(1, int(page_height * group_gap_ratio))
    groups = []
    current_group = [merged_lines[0]]

    for line in merged_lines[1:]:
        if line["y"] - current_group[-1]["y"] <= group_gap_threshold:
            current_group.append(line)
        else:
            if len(current_group) >= min_group_lines:
                groups.append(current_group)
            current_group = [line]

    if len(current_group) >= min_group_lines:
        groups.append(current_group)

    return groups


def table_groups_to_boxes(groups, image, title_margin_ratio=0.05, bottom_margin_ratio=0.01, side_margin_ratio=0.015):
    page_width, page_height = image.size
    title_margin = int(page_height * title_margin_ratio)
    bottom_margin = int(page_height * bottom_margin_ratio)
    side_margin = int(page_width * side_margin_ratio)
    boxes = []

    for group in groups:
        if not group:
            continue

        x1 = max(0, min(line["x1"] for line in group) - side_margin)
        x2 = min(page_width, max(line["x2"] for line in group) + side_margin)
        y1 = max(0, min(line["y"] for line in group) - title_margin)
        y2 = min(page_height, max(line["y"] for line in group) + bottom_margin)

        boxes.append((int(x1), int(y1), int(x2), int(y2)))

    return sorted(boxes, key=lambda box: box[1])


def image_box_to_pdf_rect(box, image, pdf_page):
    x1, y1, x2, y2 = box
    image_width, image_height = image.size
    scale_x = pdf_page.rect.width / image_width
    scale_y = pdf_page.rect.height / image_height
    return fitz.Rect(x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y)


def clean_extracted_table_text(text):
    if text is None:
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()

print("Table localization helpers caricati.")

# ==================================================================
# Original notebook cell 185 | 09_visual_retrieval
# ==================================================================
def localize_tables_on_page(pdf_path, year, page_number, zoom=3, output_dir=None):
    image = render_pdf_page(pdf_path, int(page_number), zoom)
    groups = detect_horizontal_table_groups(image)
    boxes = table_groups_to_boxes(groups, image)

    doc = fitz.open(pdf_path)

    try:
        pdf_page = doc[int(page_number) - 1]

        if output_dir is not None:
            os.makedirs(output_dir, exist_ok=True)

        records = []

        for table_number, box in enumerate(boxes, start=1):
            table_id = f"{int(year)}_p{int(page_number):03d}_t{table_number:02d}"
            crop = image.crop(box)

            pdf_rect = image_box_to_pdf_rect(box, image, pdf_page)
            pdf_text = clean_extracted_table_text(
                pdf_page.get_text("text", clip=pdf_rect, sort=True)
            )

            if len(pdf_text) >= 20:
                table_text, text_source = pdf_text, "pdf_text"
            else:
                ocr_text = pytesseract.image_to_string(
                    crop,
                    lang="ita",
                    config="--oem 1 --psm 6 -c preserve_interword_spaces=1"
                )
                table_text = clean_extracted_table_text(ocr_text)
                text_source = "ocr"

            crop_path = None

            if output_dir is not None:
                crop_path = os.path.join(output_dir, f"{table_id}.png")
                crop.save(crop_path)

            records.append({
                "table_id": table_id,
                "year": int(year),
                "page": int(page_number),
                "table_number_on_page": table_number,
                "bbox_px": box,
                "table_text": table_text,
                "table_context_text": table_text,
                "text_source": text_source,
                "crop_path": crop_path
            })

        return records

    finally:
        doc.close()

# ==================================================================
# Original notebook cell 187 | 09_visual_retrieval
# ==================================================================
NUMBER_WORDS = {
    "una": 1, "un": 1, "due": 2, "tre": 3, "quattro": 4,
    "cinque": 5, "sei": 6, "sette": 7, "otto": 8, "nove": 9, "dieci": 10
}

ORDINAL_TABLES = {
    "prima": 1, "seconda": 2, "terza": 3, "quarta": 4, "quinta": 5,
    "sesta": 6, "settima": 7, "ottava": 8, "nona": 9, "decima": 10
}

def extract_description_section(text):
    text = str(text)
    match = re.search(
        r"DESCRIPTION:\s*(.*?)(?:\s*KEY_TERMS:|$)",
        text,
        flags=re.IGNORECASE | re.DOTALL
    )
    return re.sub(r"\s+", " ", match.group(1) if match else text).strip()


def infer_table_count_from_description(visual_description):
    description = extract_description_section(visual_description)
    text = description.lower()

    explicit_matches = re.findall(
        r"\b(una|un|due|tre|quattro|cinque|sei|sette|otto|nove|dieci)\s+"
        r"(?:distinte\s+|separate\s+|principali\s+|strutturate\s+)?tabelle?\b",
        text
    )

    ordinal_matches = re.findall(
        r"\b(prima|seconda|terza|quarta|quinta|sesta|settima|ottava|nona|decima)\s+tabella\b",
        text
    )

    numeric_matches = re.findall(r"\btabella\s+(?:n[.°]?\s*)?(\d+)\b", text)

    evidence = (
        [NUMBER_WORDS[x] for x in explicit_matches if x in NUMBER_WORDS]
        + [ORDINAL_TABLES[x] for x in ordinal_matches if x in ORDINAL_TABLES]
        + [int(x) for x in numeric_matches]
    )

    if evidence:
        return {
            "table_count": max(evidence),
            "status": "resolved",
            "method": "description_explicit",
            "description": description
        }

    singular_patterns = [
        r"\bla pagina presenta una tabella\b",
        r"\bla pagina contiene una tabella\b",
        r"\bè presente una tabella\b",
        r"\buna singola tabella\b"
    ]

    if any(re.search(pattern, text) for pattern in singular_patterns):
        return {
            "table_count": 1,
            "status": "resolved",
            "method": "description_singular",
            "description": description
        }

    return {
        "table_count": None,
        "status": "ambiguous",
        "method": "unresolved",
        "description": description
    }


table_count_records = []

for _, row in df_visual_kb_active.iterrows():
    result = infer_table_count_from_description(row["visual_description"])

    table_count_records.append({
        "year": int(row["year"]),
        "page": int(row["page"]),
        "table_count": result["table_count"],
        "status": result["status"],
        "method": result["method"],
        "description": result["description"]
    })

df_description_table_counts = pd.DataFrame(table_count_records)

print("Pagine analizzate:", len(df_description_table_counts))
print("Resolved:", int((df_description_table_counts["status"] == "resolved").sum()))
print("Ambiguous:", int((df_description_table_counts["status"] == "ambiguous").sum()))

display(
    df_description_table_counts[
        ["year", "page", "table_count", "status", "method"]
    ].head(20)
)

# ==================================================================
# Original notebook cell 188 | 09_visual_retrieval
# ==================================================================
TABLE_ORDINALS = ORDINAL_TABLES

def extract_individual_table_descriptions(visual_description):
    description = extract_description_section(visual_description)

    pattern = re.compile(
        r"\b(?:la\s+)?"
        r"(prima|seconda|terza|quarta|quinta|sesta|settima|ottava|nona|decima)"
        r"\s+tabella\b",
        flags=re.IGNORECASE
    )

    matches = list(pattern.finditer(description))

    if not matches:
        return []

    results = []

    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(description)
        segment = re.sub(r"\s+", " ", description[start:end]).strip()

        results.append({
            "table_number": TABLE_ORDINALS[match.group(1).lower()],
            "description": segment
        })

    return results


TABLE_SELECTION_STOPWORDS = {
    "a", "ad", "al", "alla", "alle", "allo", "ai", "agli",
    "da", "dal", "dalla", "dalle", "dei", "del", "della", "delle",
    "di", "e", "ed", "i", "il", "in", "la", "le", "lo", "nei",
    "nel", "nella", "nelle", "o", "per", "qual", "quale", "quali",
    "sono", "un", "una", "uno"
}

def informative_table_tokens(text):
    return [
        token for token in tokenize_for_bm25(str(text))
        if len(token) > 2 and token not in TABLE_SELECTION_STOPWORDS
    ]


def rank_table_descriptions(query, table_descriptions, semantic_weight=0.75, lexical_weight=0.25):
    if not table_descriptions:
        return []

    texts = [item["description"] for item in table_descriptions]
    embeddings = embedding_model.encode([query] + texts, normalize_embeddings=True)

    semantic_scores = np.dot(embeddings[1:], embeddings[0])
    query_tokens = set(informative_table_tokens(query))
    ranked = []

    for i, item in enumerate(table_descriptions):
        table_tokens = set(informative_table_tokens(item["description"]))
        lexical_coverage = len(query_tokens & table_tokens) / max(len(query_tokens), 1)
        semantic_score = float(semantic_scores[i])

        result = item.copy()
        result["semantic_score"] = semantic_score
        result["lexical_coverage"] = lexical_coverage
        result["table_score"] = float(
            semantic_weight * semantic_score
            + lexical_weight * lexical_coverage
        )
        ranked.append(result)

    return sorted(ranked, key=lambda x: x["table_score"], reverse=True)

# ==================================================================
# Original notebook cell 189 | 09_visual_retrieval
# ==================================================================
CONSERVATIVE_VISUAL_DIR = "/content/drive/MyDrive/TESI/conservative_visual_evidence"
os.makedirs(CONSERVATIVE_VISUAL_DIR, exist_ok=True)

def save_full_page_evidence(pdf_path, year, page_number, output_dir, zoom=3, rotation=0):
    image = render_pdf_page(pdf_path, int(page_number), zoom)

    if rotation != 0:
        image = image.rotate(rotation, expand=True)

    path = os.path.join(
        output_dir,
        f"{int(year)}_p{int(page_number):03d}_full_r{rotation}.png"
    )
    image.save(path)
    return path


def localize_tables_on_rotated_page(pdf_path, year, page_number, rotation, zoom=3, output_dir=None):
    image = render_pdf_page(pdf_path, int(page_number), zoom)
    rotated_image = image.rotate(rotation, expand=True)

    groups = detect_horizontal_table_groups(rotated_image)
    boxes = table_groups_to_boxes(groups, rotated_image)

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)

    records = []

    for table_number, box in enumerate(boxes, start=1):
        crop = rotated_image.crop(box)

        ocr_text = pytesseract.image_to_string(
            crop,
            lang="ita",
            config="--oem 1 --psm 6 -c preserve_interword_spaces=1"
        )

        table_text = clean_extracted_table_text(ocr_text)
        table_id = f"{int(year)}_p{int(page_number):03d}_r{rotation}_t{table_number:02d}"
        crop_path = None

        if output_dir is not None:
            crop_path = os.path.join(output_dir, f"{table_id}.png")
            crop.save(crop_path)

        records.append({
            "table_id": table_id,
            "year": int(year),
            "page": int(page_number),
            "table_number_on_page": table_number,
            "bbox_px": box,
            "table_text": table_text,
            "table_context_text": table_text,
            "text_source": "ocr_rotated",
            "crop_path": crop_path,
            "rotation": int(rotation)
        })

    return records


def resolve_visual_page(pdf_path, year, page_number, expected_table_count, zoom=3, output_dir=CONSERVATIVE_VISUAL_DIR):
    year = int(year)
    page_number = int(page_number)
    expected_table_count = None if pd.isna(expected_table_count) else int(expected_table_count)

    original_tables = localize_tables_on_page(
        pdf_path, year, page_number, zoom=zoom, output_dir=output_dir
    )
    detected_original = len(original_tables)

    if expected_table_count is None:
        path = save_full_page_evidence(pdf_path, year, page_number, output_dir, zoom)
        return {
            "year": year, "page": page_number, "expected_tables": None,
            "detected_tables": detected_original,
            "mode": "full_page_ambiguous", "rotation": 0,
            "tables": [], "display_path": path
        }

    if expected_table_count == 1:
        if detected_original == 1:
            return {
                "year": year, "page": page_number, "expected_tables": 1,
                "detected_tables": 1, "mode": "single_crop",
                "rotation": 0, "tables": original_tables,
                "display_path": original_tables[0]["crop_path"]
            }

        path = save_full_page_evidence(pdf_path, year, page_number, output_dir, zoom)

        return {
            "year": year, "page": page_number, "expected_tables": 1,
            "detected_tables": detected_original,
            "mode": "full_page_single_fallback", "rotation": 0,
            "tables": [], "display_path": path
        }

    if detected_original == expected_table_count:
        return {
            "year": year, "page": page_number,
            "expected_tables": expected_table_count,
            "detected_tables": detected_original,
            "mode": "multi_crop_exact", "rotation": 0,
            "tables": original_tables, "display_path": None
        }

    if detected_original == 0:
        rotated_candidates = []

        for rotation in [90, 270]:
            tables = localize_tables_on_rotated_page(
                pdf_path, year, page_number, rotation,
                zoom=zoom, output_dir=output_dir
            )

            rotated_candidates.append({
                "rotation": rotation,
                "tables": tables,
                "n_tables": len(tables),
                "ocr_chars": sum(
                    len(table.get("table_context_text", ""))
                    for table in tables
                )
            })

        exact_rotated = [
            candidate for candidate in rotated_candidates
            if candidate["n_tables"] == expected_table_count
        ]

        if exact_rotated:
            best = max(exact_rotated, key=lambda x: x["ocr_chars"])

            return {
                "year": year, "page": page_number,
                "expected_tables": expected_table_count,
                "detected_tables": best["n_tables"],
                "mode": "multi_crop_rotated_exact",
                "rotation": best["rotation"],
                "tables": best["tables"],
                "display_path": None
            }

    path = save_full_page_evidence(pdf_path, year, page_number, output_dir, zoom)

    return {
        "year": year, "page": page_number,
        "expected_tables": expected_table_count,
        "detected_tables": detected_original,
        "mode": "full_page_multi_fallback",
        "rotation": 0,
        "tables": [],
        "display_path": path
    }

# ==================================================================
# Original notebook cell 190 | 09_visual_retrieval
# ==================================================================

# ============================================================
# PERCORSI TABLE LOCALIZATION
# ============================================================

import os
import pandas as pd

TABLE_CROP_DIR = "/content/drive/MyDrive/TESI/localized_table_crops"

TABLE_MAP_PROGRESS_PATH = (
    "/content/drive/MyDrive/TESI/table_localization_map_progress.csv"
)

TABLE_STATUS_PATH = (
    "/content/drive/MyDrive/TESI/table_localization_status.csv"
)

TABLE_MAP_FINAL_PATH = (
    "/content/drive/MyDrive/TESI/table_localization_map_final.csv"
)


# ==================================================================
# Original notebook cell 191 | 09_visual_retrieval
# ==================================================================
# ============================================================
# MIGRA TABLE LOCALIZATION FILES LEGACY -> MULTI-YEAR
# ============================================================

for path in [TABLE_STATUS_PATH, TABLE_MAP_PROGRESS_PATH, TABLE_MAP_FINAL_PATH]:
    if os.path.exists(path):
        df_tmp = pd.read_csv(path)

        if "year" not in df_tmp.columns:
            df_tmp["year"] = 2025
            df_tmp.to_csv(path, index=False)
            print("Migrato al multi-year:", path)
        else:
            print("Già multi-year:", path)

# ==================================================================
# Original notebook cell 192 | 09_visual_retrieval
# ==================================================================
TABLE_CROP_DIR = "/content/drive/MyDrive/TESI/localized_table_crops"
TABLE_MAP_PROGRESS_PATH = "/content/drive/MyDrive/TESI/table_localization_map_progress.csv"
TABLE_STATUS_PATH = "/content/drive/MyDrive/TESI/table_localization_status.csv"
TABLE_MAP_FINAL_PATH = "/content/drive/MyDrive/TESI/table_localization_map_final.csv"

def build_table_localization_map(pages_by_year, output_dir, progress_path, status_path, final_path, zoom=3):
    os.makedirs(output_dir, exist_ok=True)

    records = (
        pd.read_csv(progress_path).to_dict("records")
        if os.path.exists(progress_path) else []
    )

    if os.path.exists(status_path):
        df_status = pd.read_csv(status_path)
        status_records = df_status.to_dict("records")
        completed_pages = set(
            zip(
                df_status["year"].astype(int),
                df_status["page"].astype(int)
            )
        )
    else:
        status_records, completed_pages = [], set()

    pages = [
        (int(row["year"]), int(row["page"]))
        for _, row in pages_by_year.iterrows()
    ]

    for i, (year, page) in enumerate(pages, start=1):
        if (year, page) in completed_pages:
            continue

        tables = localize_tables_on_page(
            PDF_BY_YEAR[year],
            year,
            page,
            zoom=zoom,
            output_dir=output_dir
        )

        records.extend(tables)
        status_records.append({
            "year": year,
            "page": page,
            "n_tables": len(tables)
        })

        pd.DataFrame(records).to_csv(progress_path, index=False)
        pd.DataFrame(status_records).to_csv(status_path, index=False)

        print(f"[{i}/{len(pages)}] {year} | pagina {page} → {len(tables)} tabelle")

    df_table_map = pd.DataFrame(records)

    if len(df_table_map) > 0:
        df_table_map["year"] = df_table_map["year"].astype(int)
        df_table_map["page"] = df_table_map["page"].astype(int)
        df_table_map["table_number_on_page"] = df_table_map["table_number_on_page"].astype(int)

        df_table_map = (
            df_table_map
            .drop_duplicates(subset=["table_id"], keep="last")
            .sort_values(["year", "page", "table_number_on_page"])
            .reset_index(drop=True)
        )

    df_table_map.to_csv(final_path, index=False)
    return df_table_map


active_table_pages = (
    df_visual_kb_active[
        ["year", "page"]
    ]
    .drop_duplicates()
    .astype(int)
    .sort_values(["year", "page"])
    .reset_index(drop=True)
)

df_table_map = build_table_localization_map(
    pages_by_year=active_table_pages,
    output_dir=TABLE_CROP_DIR,
    progress_path=TABLE_MAP_PROGRESS_PATH,
    status_path=TABLE_STATUS_PATH,
    final_path=TABLE_MAP_FINAL_PATH,
    zoom=3
)

print("Table map aggiornata:", len(df_table_map), "tabelle")

# ==================================================================
# Original notebook cell 193 | 09_visual_retrieval
# ==================================================================
table_counts = (
    df_table_map
    .groupby(["year", "page"])
    .size()
)

pages_with_tables = set(
    zip(
        df_table_map["year"].astype(int),
        df_table_map["page"].astype(int)
    )
)

active_page_set = set(
    (int(row["year"]), int(row["page"]))
    for _, row in active_table_pages.iterrows()
)

pages_without_tables = sorted(
    active_page_set - pages_with_tables
)

print("Pagine attive:", len(active_table_pages))
print("Tabelle localizzate:", len(df_table_map))
print("Pagine con almeno una tabella:", len(pages_with_tables))
print("Pagine senza crop rilevato:", len(pages_without_tables))
print("Pagine con più di una tabella:", int((table_counts > 1).sum()))

print("\nDistribuzione crop per pagina:")
display(
    table_counts
    .value_counts()
    .sort_index()
    .rename_axis("n_crop")
    .reset_index(name="n_pagine")
)

print("\nPagine senza crop:")
print(pages_without_tables)
