
# ==================================================================
# Original notebook cell 28 | 03_knowledge_base
# ==================================================================
# ============================================================
# CONTROLLO PRESENZA PDF MULTI-ANNO
# ============================================================

for year, info in documents_registry.items():

    pdf_path_year = info[
        "pdf_path"
    ]

    assert os.path.exists(
        pdf_path_year
    ), (
        f"PDF non trovato per l'anno {year}: "
        f"{pdf_path_year}"
    )


print(
    "Tutti i PDF risultano disponibili."
)

# ==================================================================
# Original notebook cell 29 | 03_knowledge_base
# ==================================================================
# ============================================================
# 4. CHUNKING E COSTRUZIONE KNOWLEDGE BASE MULTI-ANNO
# ============================================================

def chunk_text(
    text,
    chunk_size=2000,
    overlap=400
):
    """
    Divide il testo di una pagina in chunk sovrapposti.

    Parameters
    ----------
    text : str
        Testo da dividere.

    chunk_size : int
        Lunghezza massima del chunk in caratteri.

    overlap : int
        Numero di caratteri condivisi tra chunk consecutivi.

    Returns
    -------
    list
        Lista dei chunk testuali.
    """

    text = str(text).strip()

    if not text:
        return []

    if overlap >= chunk_size:
        raise ValueError(
            "overlap deve essere minore di chunk_size"
        )

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# ============================================================
# COSTRUZIONE KNOWLEDGE BASE
# ============================================================

knowledge_base = []

doc_id = 1


for _, row in df_pages.iterrows():

    # --------------------------------------------------------
    # Informazioni della pagina
    # --------------------------------------------------------

    text = "" if pd.isna(row["text"]) else str(row["text"]).strip()

    # Salta eventuali pagine senza testo
    if not text:
        continue

    year = int(row["year"])
    page = int(row["page"])

    source = str(
        row.get(
            "source",
            f"bilancio_{year}"
        )
    )

    section = str(
        row.get(
            "section",
            "Unknown"
        )
    )

    method = str(
        row.get(
            "method",
            "unknown"
        )
    )

    # --------------------------------------------------------
    # Chunking della pagina
    # --------------------------------------------------------

    chunks = chunk_text(
        text=text,
        chunk_size=2000,
        overlap=400
    )

    # --------------------------------------------------------
    # Creazione record della Knowledge Base
    # --------------------------------------------------------

    for chunk_id, chunk in enumerate(
        chunks,
        start=1
    ):

        document_id = (
            f"{year}_"
            f"p{page}_"
            f"c{chunk_id}"
        )

        knowledge_base.append(
            {
                "id": doc_id,

                "document_id": document_id,

                "year": year,

                "source": source,

                "section": section,

                "title": (
                    f"{source} | "
                    f"{year} | "
                    f"{section} | "
                    f"pagina {page} | "
                    f"chunk {chunk_id}"
                ),

                "text": chunk,

                "page": page,

                "chunk": chunk_id,

                "method": method
            }
        )

        doc_id += 1


# ============================================================
# DATAFRAME FINALE DELLA KNOWLEDGE BASE
# ============================================================

df_kb = pd.DataFrame(
    knowledge_base
)


# ============================================================
# CONTROLLI
# ============================================================

print(
    f"Knowledge Base creata: "
    f"{len(df_kb)} chunk"
)


print("\nChunk per anno:")

display(
    df_kb
    .groupby("year")
    .size()
    .reset_index(
        name="n_chunks"
    )
)


print("\nChunk per anno e sezione:")

display(
    df_kb
    .groupby(
        [
            "year",
            "section"
        ]
    )
    .size()
    .reset_index(
        name="n_chunks"
    )
)


print("\nPrime righe della Knowledge Base:")

display(
    df_kb[
        [
            "id",
            "document_id",
            "year",
            "section",
            "source",
            "page",
            "chunk",
            "method",
            "text"
        ]
    ].head(20)
)

# ==================================================================
# Original notebook cell 30 | 03_knowledge_base
# ==================================================================
# ============================================================
# CONTROLLO COERENZA ANNO / PDF / OCR
# ============================================================

for year in sorted(df_pages["year"].unique()):

    print("\n" + "=" * 100)
    print(f"CONTROLLO ANNO {year}")
    print("=" * 100)

    df_year = (
        df_pages[
            df_pages["year"] == year
        ]
        .sort_values("page")
    )

    print(
        "Source:",
        df_year["source"].iloc[0]
    )

    print(
        "Numero pagine:",
        df_year["page"].nunique()
    )

    print("\nPrime 5 pagine OCR:\n")

    for _, row in df_year.head(5).iterrows():

        print(
            f"\n--- PAGINA {int(row['page'])} ---"
        )

        print(
            str(row["text"])[:700]
        )

# ==================================================================
# Original notebook cell 31 | 03_knowledge_base
# ==================================================================
print("Chunk subito dopo la Sezione 3:", len(df_kb))

# ==================================================================
# Original notebook cell 34 | 03_knowledge_base
# ==================================================================
def is_bad_chunk_v2(text):
    text_clean = str(text).strip().lower()
    words = re.findall(r"\w+", text_clean)

    # Vuoto o quasi vuoto
    if len(words) < 5:
        return True

    # Solo numero pagina
    if re.fullmatch(r"pag\.?\s*\d+\s*di\s*\d+", text_clean):
        return True

    # Chunk molto corti che contengono quasi solo footer / numero pagina
    if len(words) < 15 and re.search(r"pag\.?\s*\d+\s*di\s*\d+", text_clean):
        return True

    # Chunk molto corti con intestazione sporca + pagina
    if len(words) < 15 and "generali" in text_clean and "pag" in text_clean:
        return True

    # Chunk molto corti di firma notarile ripetuta
    if len(words) < 15 and ("f.to" in text_clean or "notaio" in text_clean):
        return True

    useful_keywords = [
        "utile", "premi", "riserve", "riserva", "attivo", "passivo", "patrimonio",
        "conto economico", "stato patrimoniale", "nota integrativa",
        "rendiconto", "investimenti", "sinistri", "gestione",
        "danni", "vita", "imposte", "debiti", "crediti",
        "obbligazioni", "azioni", "immobili", "titoli"
    ]

    has_useful_keyword = any(keyword in text_clean for keyword in useful_keywords)
    has_number = bool(re.search(r"\d", text_clean))

    # Chunk cortissimi senza numeri e senza keyword utili
    if len(words) < 12 and not has_useful_keyword and not has_number:
        return True

    return False

# ==================================================================
# Original notebook cell 35 | 03_knowledge_base
# ==================================================================
df_kb_before_cleaning = df_kb.copy()
initial_chunks = len(df_kb_before_cleaning)

bad_mask = df_kb_before_cleaning["text"].apply(is_bad_chunk_v2)

df_kb_excluded = df_kb_before_cleaning[bad_mask].copy().reset_index(drop=True)
df_kb = df_kb_before_cleaning[~bad_mask].copy().reset_index(drop=True)

removed_chunks = len(df_kb_excluded)
final_chunks = len(df_kb)

print("PULIZIA FINALE")
print(f"Chunk iniziali: {initial_chunks}")
print(f"Chunk rimossi totali: {removed_chunks}")
print(f"Chunk finali: {final_chunks}")

print("\n" + "=" * 100)
print("CONTROLLO QUALITATIVO CHUNK ESCLUSI")
print("=" * 100)

print(f"\nChunk esclusi totali: {len(df_kb_excluded)}")

print("\nChunk esclusi per anno:")
display(df_kb_excluded.groupby("year").size().reset_index(name="n_excluded"))

print("\nChunk esclusi per anno e sezione:")
display(
    df_kb_excluded.groupby(["year", "section"]).size()
    .reset_index(name="n_excluded")
    .sort_values(["year", "n_excluded"], ascending=[True, False])
)

print("\nPrimi 15 chunk esclusi:")
display(df_kb_excluded[["year", "page", "section", "chunk", "text"]].head(15))

print("\nCampione casuale di chunk esclusi:")
display(
    df_kb_excluded[["year", "page", "section", "chunk", "text"]]
    .sample(n=min(10, len(df_kb_excluded)), random_state=42)
)

# ==================================================================
# Original notebook cell 36 | 03_knowledge_base
# ==================================================================

# ============================================================
# 4.1A - EXPLORATORY ANALYSIS OF CHUNK CLEANING
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display

# Copie dei DataFrame, senza modificare la knowledge base
before = df_kb_before_cleaning.copy()
removed = df_kb_excluded.copy()
retained = df_kb.copy()

# Lunghezza dei chunk in caratteri e parole
for data in [before, removed, retained]:
    data["n_chars"] = data["text"].fillna("").astype(str).str.len()
    data["n_words"] = (
        data["text"].fillna("").astype(str)
        .str.findall(r"\w+").str.len()
    )

# ------------------------------------------------------------
# 1. CHUNK INIZIALI, ELIMINATI E FINALI PER ANNO
# ------------------------------------------------------------

summary = pd.DataFrame({
    "Initial": before.groupby("year").size(),
    "Removed": removed.groupby("year").size(),
    "Final": retained.groupby("year").size()
}).fillna(0).astype(int)

summary["Removed %"] = (
    summary["Removed"] / summary["Initial"] * 100
).round(2)

summary.loc["TOTAL"] = [
    len(before),
    len(removed),
    len(retained),
    round(len(removed) / len(before) * 100, 2)
]

print("\n1. CHUNK CLEANING SUMMARY")
display(summary)

# ------------------------------------------------------------
# 2. STATISTICHE SULLA LUNGHEZZA DEI CHUNK
# ------------------------------------------------------------

length_stats = []

for name, data in [
    ("Initial", before),
    ("Removed", removed),
    ("Final", retained)
]:
    length_stats.append({
        "Group": name,
        "Chunks": len(data),
        "Mean chars": round(data["n_chars"].mean(), 1),
        "Median chars": round(data["n_chars"].median(), 1),
        "Min chars": data["n_chars"].min(),
        "Max chars": data["n_chars"].max(),
        "Mean words": round(data["n_words"].mean(), 1),
        "Median words": round(data["n_words"].median(), 1)
    })

print("\n2. CHUNK LENGTH STATISTICS")
display(pd.DataFrame(length_stats))

# ------------------------------------------------------------
# 3. LUNGHEZZA DEI CHUNK ELIMINATI PER ANNO
# ------------------------------------------------------------

print("\n3. REMOVED CHUNK LENGTH BY YEAR")

display(
    removed.groupby("year")["n_chars"]
    .agg(["count", "mean", "median", "min", "max"])
    .round(1)
)

# ------------------------------------------------------------
# 4. DISTRIBUZIONE PER FASCE DI LUNGHEZZA
# ------------------------------------------------------------

bins = [0, 50, 100, 200, 500, 1000, 2000, np.inf]
labels = [
    "0-49", "50-99", "100-199",
    "200-499", "500-999", "1000-1999", "2000+"
]

removed["length_range"] = pd.cut(
    removed["n_chars"],
    bins=bins,
    labels=labels,
    right=False
)

print("\n4. REMOVED CHUNKS BY LENGTH RANGE")

display(
    pd.crosstab(
        removed["length_range"],
        removed["year"],
        margins=True
    )
)

# ------------------------------------------------------------
# 5. GRAFICO: LUNGHEZZA DEI CHUNK MANTENUTI ED ELIMINATI
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 4.5))

ax.hist(
    retained["n_chars"],
    bins=35,
    alpha=0.65,
    label="Retained chunks"
)

ax.hist(
    removed["n_chars"],
    bins=35,
    alpha=0.65,
    label="Removed chunks"
)

ax.set_xlabel("Chunk length (characters)")
ax.set_ylabel("Number of chunks")
ax.set_title("Chunk Length Distribution After Cleaning")
ax.legend()

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 6. CONTENUTO COMPLETO DEI CHUNK ELIMINATI
# ------------------------------------------------------------

print("\n5. ALL REMOVED CHUNKS")

sort_cols = [
    col for col in ["year", "page", "chunk"]
    if col in removed.columns
]

for _, row in removed.sort_values(sort_cols).iterrows():

    print("=" * 75)

    print(
        f"Year: {row.get('year')} | "
        f"Page: {row.get('page')} | "
        f"Section: {row.get('section')} | "
        f"Chunk: {row.get('chunk', row.get('chunk_index', 'N/A'))}"
    )

    print(
        f"Characters: {row['n_chars']} | "
        f"Words: {row['n_words']}"
    )

    print("-" * 75)
    print(row["text"])
    print()

# ------------------------------------------------------------
# 7. RIEPILOGO FINALE
# ------------------------------------------------------------

print("\nFINAL SUMMARY")
print(f"Initial chunks: {len(before)}")
print(f"Removed chunks: {len(removed)}")
print(f"Retained chunks: {len(retained)}")

print("\nCHUNK CLEANING EDA COMPLETED")


# ==================================================================
# Original notebook cell 37 | 03_knowledge_base
# ==================================================================

# ============================================================
# 4.1B - QUALITY CONTROL OF REMOVED CHUNKS
# ============================================================

import re
import pandas as pd
from IPython.display import display

# 1. Individuazione dei frammenti potenzialmente informativi

section_terms = [
    "nota integrativa",
    "rendiconto",
    "prospetti contabili",
    "relazione",
    "risk report",
    "evoluzione della gestione",
    "allegati",
    "totale"
]

def has_section_term(text):
    text = str(text).lower()
    return any(term in text for term in section_terms)

def has_numeric_content(text):
    text = str(text)
    return bool(re.search(r"\d[\d.,]*\d|\b\d{3,}\b", text))

suspect = removed.copy()

suspect["contains_heading"] = suspect["text"].apply(
    has_section_term
)

suspect["contains_numbers"] = suspect["text"].apply(
    has_numeric_content
)

suspect = suspect[
    suspect["contains_heading"] |
    suspect["contains_numbers"]
].copy()

print("POTENTIALLY INFORMATIVE REMOVED CHUNKS")
print(f"Total candidates: {len(suspect)}")

display(
    suspect[
        ["year", "page", "section", "n_chars",
         "contains_heading", "contains_numbers", "text"]
    ].sort_values(["year", "page"])
)

# ------------------------------------------------------------
# 2. Verifica di contenuti conservati nella stessa pagina
# ------------------------------------------------------------

checks = []

for _, row in suspect.iterrows():

    year = row["year"]
    page = row["page"]
    text_removed = str(row["text"]).strip()

    same_page = retained[
        (retained["year"] == year) &
        (retained["page"] == page)
    ]

    retained_text = " ".join(
        same_page["text"].fillna("").astype(str)
    )

    # Controllo di eventuale duplicazione esatta
    exact_match = (
        bool(text_removed) and
        text_removed.lower() in retained_text.lower()
    )

    # Titoli riconoscibili nei metadati finali
    section_in_metadata = (
        row["section"] in retained[
            retained["year"] == year
        ]["section"].values
    )

    checks.append({
        "year": year,
        "page": page,
        "section": row["section"],
        "removed_chars": row["n_chars"],
        "retained_chunks_same_page": len(same_page),
        "exact_text_preserved": exact_match,
        "section_in_metadata": section_in_metadata,
        "removed_text": text_removed,
        "retained_text_preview": retained_text[:350]
    })

df_quality_check = pd.DataFrame(checks)

print("\nQUALITY CHECK RESULTS")
display(df_quality_check)

# ------------------------------------------------------------
# 3. Casi da esaminare manualmente
# ------------------------------------------------------------

to_review = df_quality_check[
    ~df_quality_check["exact_text_preserved"]
].copy()

print("\nCASES FOR MANUAL REVIEW")
print(f"Total: {len(to_review)}")

for _, row in to_review.iterrows():

    print("\n" + "=" * 75)
    print(
        f"YEAR {row['year']} | "
        f"PAGE {row['page']} | "
        f"SECTION {row['section']}"
    )

    print(f"Removed text: {row['removed_text']!r}")
    print(
        f"Retained chunks on page: "
        f"{row['retained_chunks_same_page']}"
    )
    print(
        f"Section represented in metadata: "
        f"{row['section_in_metadata']}"
    )

    print("Retained text preview:")
    print(row["retained_text_preview"] or "[NONE]")

print("\nQUALITY CONTROL COMPLETED")


# ==================================================================
# Original notebook cell 39 | 03_knowledge_base
# ==================================================================
def looks_like_table(text):
    text = str(text)

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    if len(lines) == 0:
        return False

    numeric_lines = sum(
        bool(re.search(r"\d", line))
        for line in lines
    )

    many_numbers = len(
        re.findall(r"\d+", text)
    ) >= 6

    repeated_spaces = bool(
        re.search(r"\s{2,}", text)
    )

    return (
        numeric_lines / len(lines) >= 0.4
        or many_numbers
        or repeated_spaces
    )

# ==================================================================
# Original notebook cell 40 | 03_knowledge_base
# ==================================================================
def classify_chunk(row):
    text = str(row["text"]).lower()
    section = str(row["section"]).lower()

    # ========================================================
    # 1. SEZIONI DOCUMENTALI FORTI
    # ========================================================

    if "info registro imprese" in section:
        return "info_registro_imprese"

    if "premessa" in section:
        return "premessa"

    if "rendiconto finanziario" in section:
        return "rendiconto_finanziario"

    if "elenco titoli" in section:
        return "elenco_titoli_immobili"

    if "relazione sulla gestione" in section:
        return "relazione_gestione"

    if "collegio sindacale" in section:
        return "relazione_collegio_sindacale"

    if (
        "società di revisione" in section
        or "societa di revisione" in section
    ):
        return "relazione_revisione"

    if "verbale assemblea" in section:
        return "verbale_assemblea"

    # ========================================================
    # 2. CLASSIFICAZIONE SEMANTICA DEL CONTENUTO
    # ========================================================

    if (
        "utile netto" in text
        or "risultato di esercizio" in text
        or "risultato dell'esercizio" in text
    ):
        return "risultato_esercizio"

    if (
        "conto economico" in text
        or "premi lordi contabilizzati" in text
    ):
        return "conto_economico"

    if (
        "stato patrimoniale" in text
        or (
            "attivo" in text
            and "passivo" in text
        )
    ):
        return "stato_patrimoniale"

    if (
        "riserve tecniche" in text
        or "riserva premi" in text
        or "riserva sinistri" in text
    ):
        return "riserve_tecniche"

    if (
        "premi contabilizzati" in text
        or "premi lordi" in text
    ):
        return "premi"

    if "sinistri" in text:
        return "sinistri"

    if (
        "investimenti" in text
        or "obbligazioni" in text
        or "azioni" in text
        or "titoli" in text
    ):
        return "investimenti_titoli"

    # ========================================================
    # 3. FALLBACK DI SEZIONE
    # ========================================================

    if "nota integrativa" in section:
        return "nota_integrativa"

    if "prospetti contabili" in section:
        return "prospetti_contabili"

    return "altro"


df_kb["has_numbers"] = (
    df_kb["text"]
    .astype(str)
    .apply(
        lambda x: bool(
            re.search(r"\d", x)
        )
    )
)

df_kb["is_table_like"] = (
    df_kb["text"]
    .astype(str)
    .apply(looks_like_table)
)

df_kb["chunk_type"] = (
    df_kb
    .apply(
        classify_chunk,
        axis=1
    )
)

print("Metadata ricreati.")
print("Chunk:", len(df_kb))
print("Colonne:", df_kb.columns.tolist())

print("\nChunk tabellari:")
print(
    df_kb["is_table_like"]
    .value_counts()
)

print("\nDistribuzione chunk_type:")
print(
    df_kb["chunk_type"]
    .value_counts()
)

# ==================================================================
# Original notebook cell 41 | 03_knowledge_base
# ==================================================================
def normalize_text_for_metadata(text):
    text = str(text).lower()
    text = text.replace("’", "'")
    text = text.replace("–", "-")
    text = text.replace("—", "-")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def contains_any(text, keywords):
    text = str(text).lower()

    for keyword in keywords:
        keyword = str(keyword).lower()

        pattern = r"(?<!\w)" + re.escape(keyword)

        if keyword[-1].isalnum():
            pattern += r"(?!\w)"

        if re.search(pattern, text):
            return True

    return False


def starts_like_fragment(text):
    text = str(text).strip().lower()

    if len(text) == 0:
        return True

    bad_starts = [
        ")", ",", ".", ";", ":", "-", "|",
        "virgola", "zero zero", "ro),", "era-",
        "zione", "mento", "latrecento", "ecento"
    ]

    return any(
        text.startswith(x)
        for x in bad_starts
    )


def estimate_ocr_noise(text):
    text = str(text)

    if len(text) == 0:
        return 1.0

    strange_chars = len(
        re.findall(
            r"[_|{}\[\]~<>®�•]",
            text
        )
    )

    total_chars = max(
        len(text),
        1
    )

    return strange_chars / total_chars


def compute_chunk_quality_score(text):
    noise = estimate_ocr_noise(text)
    fragment = starts_like_fragment(text)

    score = 1.0

    score -= min(
        noise * 10,
        0.4
    )

    if fragment:
        score -= 0.3

    return max(
        0.0,
        min(1.0, score)
    )


def infer_document_family(section):
    section = normalize_text_for_metadata(section)

    if (
        "registro imprese" in section
        or "dati identificativi" in section
    ):
        return "info_registro"

    elif "premessa" in section:
        return "premessa"

    elif "prospetti contabili" in section:
        return "prospetti_contabili"

    elif "nota integrativa" in section:
        return "nota_integrativa"

    elif "allegati" in section:
        return "allegati"

    elif "rendiconto finanziario" in section:
        return "rendiconto_finanziario"

    elif (
        "elenco titoli" in section
        or "elenco dei titoli" in section
        or "immobili" in section
    ):
        return "elenco_titoli_immobili"

    elif "relazione sulla gestione" in section:
        return "relazione_gestione"

    elif "collegio sindacale" in section:
        return "relazione_collegio_sindacale"

    elif "revisione" in section:
        return "relazione_revisione"

    elif "verbale assemblea" in section:
        return "verbale_assemblea"

    else:
        return "altro"

# ==================================================================
# Original notebook cell 42 | 03_knowledge_base
# ==================================================================
enriched_metadata_cols = [
    "document_family",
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
    "is_table_or_numeric_block",
    "chunk_quality_score"
]

assert len(enriched_metadata_cols) == 18

print("Metadata finanziari creati:", len(enriched_metadata_cols))
print("\n".join(f"- {col}" for col in enriched_metadata_cols))

# ==================================================================
# Original notebook cell 43 | 03_knowledge_base
# ==================================================================
def enrich_financial_metadata(row):
    text = normalize_text_for_metadata(row.get("text", ""))
    section = normalize_text_for_metadata(row.get("section", ""))
    metadata = {}

    # 1. Famiglia documentale
    metadata["document_family"] = infer_document_family(section)

    # 2. Ramo assicurativo
    metadata["mentions_danni"] = contains_any(
        text, ["gestione danni", "rami danni", "ramo danni", "settore danni"]
    )

    metadata["mentions_vita"] = contains_any(
        text, ["gestione vita", "rami vita", "ramo vita", "settore vita"]
    )

    # 3. Topic contabili e assicurativi
    metadata["topic_utile_risultato"] = contains_any(
        text,
        [
            "utile netto",
            "utile d'esercizio",
            "utile di esercizio",
            "risultato d'esercizio",
            "risultato dell'esercizio",
            "perdita d'esercizio"
        ]
    )

    metadata["topic_premi"] = contains_any(
        text, ["premi", "premi lordi", "premi contabilizzati", "raccolta premi"]
    )

    metadata["topic_sinistri"] = contains_any(
        text, ["sinistri", "oneri relativi ai sinistri", "rapporto sinistri", "loss ratio"]
    )

    metadata["topic_riserve"] = contains_any(
        text, ["riserve tecniche", "riserva premi", "riserva sinistri", "riserve matematiche", "riserva"]
    )

    metadata["topic_investimenti"] = contains_any(
        text,
        [
            "investimenti",
            "obbligazioni",
            "azioni",
            "partecipazioni",
            "beni immobili",
            "fondi d'investimento",
            "proventi da investimenti"
        ]
    )

    metadata["topic_stato_patrimoniale"] = contains_any(
        text,
        [
            "stato patrimoniale",
            "attivo",
            "passivo",
            "patrimonio netto",
            "capitale sociale",
            "crediti",
            "debiti",
            "ratei",
            "risconti"
        ]
    )

    metadata["topic_solvency_capitale"] = contains_any(
        text,
        [
            "solvency",
            "solvibilità",
            "scr",
            "mcr",
            "eligible own funds",
            "requisito patrimoniale"
        ]
    )

    metadata["topic_indicatori_danni"] = contains_any(
        text,
        [
            "combined ratio",
            "loss ratio",
            "expense ratio",
            "sinistri a premi",
            "rapporto spese"
        ]
    )

    metadata["topic_governance_assemblea"] = contains_any(
        text,
        [
            "assemblea",
            "azionista unico",
            "delibera",
            "deliberazione",
            "consiglio di amministrazione",
            "verbale"
        ]
    )

    metadata["topic_revisione_controllo"] = contains_any(
        text,
        [
            "società di revisione",
            "kpmg",
            "giudizio sul bilancio",
            "collegio sindacale",
            "revisione legale",
            "relazione di revisione"
        ]
    )

    # 4. Indicatori numerici
    metadata["contains_euro_amount"] = bool(
        re.search(r"euro\s+\d", text)
        or re.search(r"\d{1,3}[\.\,]\d{3}", text)
    )

    metadata["contains_percentage"] = bool(
        re.search(r"\d+[\.,]\d+\s*%", text)
        or re.search(r"\d+\s*%", text)
    )

    # 5. Riferimenti/comparazioni temporali
    years_in_text = re.findall(r"\b(?:19|20)\d{2}\b", text)
    unique_years = set(years_in_text)

    has_comparison_expression = contains_any(
        text,
        [
            "rispetto al",
            "rispetto all'",
            "anno precedente",
            "esercizio precedente",
            "esercizio scorso",
            "variazione rispetto",
            "in aumento rispetto",
            "in diminuzione rispetto",
            "incremento rispetto",
            "decremento rispetto",
            "valore dell'esercizio precedente",
            "valori dell'esercizio precedente"
        ]
    )

    section_is_comparison_eligible = not contains_any(
        section, ["introduzione", "premessa"]
    )

    has_multi_year_table = (
        len(unique_years) >= 2
        and bool(row.get("is_table_like", False))
        and section_is_comparison_eligible
    )

    metadata["contains_year_comparison"] = (
        has_comparison_expression or has_multi_year_table
    )

    # 6. Blocco numerico / tabellare
    metadata["is_table_or_numeric_block"] = (
        bool(row.get("is_table_like", False))
        or bool(re.search(r"\b\d{1,3}[_\s\-]{1,3}\d", text))
    )

    # 7. Qualità OCR
    metadata["chunk_quality_score"] = compute_chunk_quality_score(
        row.get("text", "")
    )

    return metadata

# ==================================================================
# Original notebook cell 44 | 03_knowledge_base
# ==================================================================
# ============================================================
# FINANCIAL METADATA ENRICHMENT
# ============================================================

# Remove existing enrichment columns to allow safe re-execution
df_kb = df_kb.drop(columns=enriched_metadata_cols, errors="ignore")

# Generate financial metadata for each document chunk
metadata_df = pd.DataFrame(
    df_kb.apply(enrich_financial_metadata, axis=1).tolist()
)

# Merge metadata with the textual knowledge base
df_kb = pd.concat(
    [df_kb.reset_index(drop=True), metadata_df.reset_index(drop=True)],
    axis=1
)

print(f"Enriched chunks: {len(df_kb)}")
print(f"Financial metadata features: {len(metadata_df.columns)}")

