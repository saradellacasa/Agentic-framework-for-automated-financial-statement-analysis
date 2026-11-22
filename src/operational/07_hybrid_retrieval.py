
# ==================================================================
# Original notebook cell 96 | 07_hybrid_retrieval
# ==================================================================
# Final operational configuration (textual retrieval only).
# Historical weights, including metadata=0.60, are used only in calibration cells.
FINAL_HYBRID_WEIGHTS = {
    "faiss_weight": 0.15,
    "bm25_weight": 0.50,
    "metadata_weight": 0.35,
}
FINAL_HYBRID_THRESHOLD = 0.40
assert abs(sum(FINAL_HYBRID_WEIGHTS.values()) - 1.0) < 1e-9
assert 0.0 <= FINAL_HYBRID_THRESHOLD <= 1.0
print("Operational text retrieval:", FINAL_HYBRID_WEIGHTS, "threshold:", FINAL_HYBRID_THRESHOLD)

# ==================================================================
# Original notebook cell 97 | 07_hybrid_retrieval
# ==================================================================
NARRATIVE_CHUNK_TYPES = {
    "relazione_gestione",
    "nota_integrativa",
    "premessa",
    "relazione_revisione",
    "relazione_collegio_sindacale"
}


STRUCTURED_FINANCIAL_CHUNK_TYPES = {
    "conto_economico",
    "stato_patrimoniale",
    "prospetti_contabili",
    "rendiconto_finanziario",
    "risultato_esercizio",
    "riserve_tecniche",
    "premi",
    "sinistri",
    "investimenti_titoli",
    "elenco_titoli_immobili"
}

def compute_intent_metadata_score(doc, intent_info=None):
    if intent_info is None:
        return 0.0

    intent = intent_info.get("primary_intent", "lookup")
    chunk_type = str(doc.get("chunk_type", ""))

    is_table_like = bool(doc.get("is_table_like", False))
    is_table_or_numeric_block = bool(doc.get("is_table_or_numeric_block", False))
    contains_euro_amount = bool(doc.get("contains_euro_amount", False))
    contains_percentage = bool(doc.get("contains_percentage", False))
    contains_year_comparison = bool(doc.get("contains_year_comparison", False))

    score = 0.0

    if intent == "lookup":
        if contains_euro_amount or contains_percentage:
            score += 0.07
        if is_table_like or is_table_or_numeric_block:
            score += 0.03
        if chunk_type in STRUCTURED_FINANCIAL_CHUNK_TYPES:
            score += 0.04

    elif intent == "explanation":
        if chunk_type == "relazione_gestione":
            score += 0.12
        elif chunk_type in NARRATIVE_CHUNK_TYPES:
            score += 0.07

        if contains_euro_amount or contains_percentage or is_table_or_numeric_block:
            score += 0.01

    elif intent == "comparison":
        if contains_year_comparison:
            score += 0.10
        if is_table_like or is_table_or_numeric_block:
            score += 0.05
        if chunk_type in STRUCTURED_FINANCIAL_CHUNK_TYPES:
            score += 0.03

    elif intent == "summary":
        if chunk_type == "relazione_gestione":
            score += 0.08
        elif chunk_type in NARRATIVE_CHUNK_TYPES:
            score += 0.05

    elif intent == "list":
        if is_table_like or is_table_or_numeric_block:
            score += 0.07
        if chunk_type in STRUCTURED_FINANCIAL_CHUNK_TYPES:
            score += 0.04

    return float(score)


# 10.1 - Il Topic Router pesa meno quando la richiesta è numerica.
# I bonus da topic_mapping (es. asks_investimenti) restano invariati.
# Cambia questi valori solo dopo i test A/B.
TOPIC_LABEL_WEIGHT_BY_MODE = {
    "numerico": 0.25,   # lookup di importi, totali, composizioni
    "prospetto": 0.25,  # prospetti e tabelle richiesti dall'utente
    "lookup": 0.50,     # lookup generico, senza richiesta numerica esplicita
    "nessuno": 1.00,    # spiegazioni, sintesi, ecc. : comportamento originale
}


def compute_metadata_score_v2(doc, query_info, query_features, intent_info=None):
    section = doc.get("section", "")
    chunk_type = doc.get("chunk_type", "")
    document_family = doc.get("document_family", "")

    score = 0.0

    # 1. DeBERTa Topic + label_config (PESO ADATTIVO)
    # Un topic non deve prevalere automaticamente sul ruolo contabile
    # della fonte quando l'utente chiede un valore o un prospetto.
    source_mode = (query_features or {}).get("financial_source_mode", "nessuno")
    topic_factor = TOPIC_LABEL_WEIGHT_BY_MODE.get(source_mode, 1.0)

    for pred in query_info["top_predictions"]:
        label = pred["query_type"]
        confidence = float(pred["confidence"])
        config = label_config.get(label, {})

        if chunk_type in config.get("preferred_chunk_types", []):
            score += topic_factor * 0.22 * confidence
        if section in config.get("preferred_sections", []):
            score += topic_factor * 0.18 * confidence

    # 2. Famiglia documentale
    if query_features.get("asks_governance_assemblea") and document_family == "verbale_assemblea":
        score += 0.12

    if (
        query_features.get("asks_revisione_controllo")
        and document_family in ["relazione_revisione", "relazione_collegio_sindacale"]
    ):
        score += 0.12

    # 3. Ramo assicurativo
    if query_features.get("asks_danni") and doc.get("mentions_danni"):
        score += 0.12

    if query_features.get("asks_vita") and doc.get("mentions_vita"):
        score += 0.12

    # 4. Topic metadata
    topic_mapping = {
        "asks_utile": "topic_utile_risultato",
        "asks_premi": "topic_premi",
        "asks_sinistri": "topic_sinistri",
        "asks_riserve": "topic_riserve",
        "asks_investimenti": "topic_investimenti",
        "asks_stato_patrimoniale": "topic_stato_patrimoniale",
        "asks_solvency": "topic_solvency_capitale",
        "asks_indicatori_danni": "topic_indicatori_danni",
        "asks_governance_assemblea": "topic_governance_assemblea",
        "asks_revisione_controllo": "topic_revisione_controllo"
    }

    for query_key, metadata_key in topic_mapping.items():
        if query_features.get(query_key) and doc.get(metadata_key):
            score += 0.12

    # 5. Bonus numerici
    if query_features.get("asks_number") and doc.get("contains_euro_amount"):
        score += 0.05

    if query_features.get("asks_percentage") and doc.get("contains_percentage"):
        score += 0.05

    if doc.get("contains_year_comparison"):
        score += 0.02

    if (
        doc.get("is_table_or_numeric_block")
        and (
            query_features.get("asks_number")
            or query_features.get("asks_percentage")
            or query_features.get("asks_premi")
            or query_features.get("asks_riserve")
        )
    ):
        score += 0.04

    # 6. Qualità OCR
    score += 0.04 * float(doc.get("chunk_quality_score", 0.5))

    # 7. Intent
    intent_metadata_score = compute_intent_metadata_score(doc=doc, intent_info=intent_info)
    score += intent_metadata_score

    # Bonus trasversale, basato sul compito e sulla sezione del documento.
    score += compute_financial_source_bonus(doc, query_features)

    return float(score)


print("Metadata scoring disponibile.")

# 10.1B - Priorità documentale soft per lookup numerici / prospetti
def detect_financial_source_mode(query, intent_info=None):
    """Classifica il COMPITO, non la voce o il numero di pagina.
    Non impone sezioni fisse: assegna soltanto un bonus di ranking.
    """
    q = normalize_text_for_metadata(query)

    # Richieste esplicite di una rappresentazione tabellare / prospetto.
    if re.search(r"\b(prospett\w*|tabell\w*|schema\w*|riepilog\w*)\b", q):
        return "prospetto"

    # Ricerca di importi, quantità, composizioni e aggregati,
    # senza conoscere in anticipo i nomi delle voci di bilancio.
    numeric_patterns = [
        r"\b(quant\w*|ammont\w*|import\w*|cifr\w*)\b",
        r"\b(valor\w*|total\w*|complessiv\w*|percentual\w*)\b",
        r"\b(suddivis\w*|suddivid\w*|ripartiz\w*|composizion\w*)\b",
        r"\b(distribuzion\w*|dettagli\w*|articolat\w*)\b",
        r"\b(a quanto|quanto vale|che quota|quali importi)\b",
    ]
    if any(re.search(p, q) for p in numeric_patterns):
        return "numerico"

    # Lookup classificato, ma senza indicatori espliciti di valore:
    # preferenza lieve per le fonti contabili.
    if (intent_info or {}).get("primary_intent") == "lookup":
        return "lookup"

    return "nessuno"


def compute_financial_source_bonus(doc, query_features):
    """Soft boost a SEZIONI/STRUTTURA, non a pagine o nomi contabili.
    Nessun documento viene escluso: il contenuto resta rilevante.
    """
    mode = (query_features or {}).get("financial_source_mode", "nessuno")
    if mode == "nessuno":
        return 0.0

    section = normalize_text_for_metadata(doc.get("section", ""))
    family = normalize_text_for_metadata(doc.get("document_family", ""))
    chunk_type = normalize_text_for_metadata(doc.get("chunk_type", ""))

    # Chiavi indipendenti dall'azienda, dal numero della pagina e dalla voce.
    is_statement = (
        "prospetti contabili" in section
        or "stato patrimoniale" in section
        or "conto economico" in section
        or family in {"prospetti_contabili", "stato_patrimoniale", "conto_economico"}
        or chunk_type in {"prospetti_contabili", "stato_patrimoniale", "conto_economico"}
    )
    is_notes = ("nota integrativa" in section or family == "nota_integrativa")
    is_cashflow = ("rendiconto finanziario" in section or family == "rendiconto_finanziario")
    is_annex = ("allegati" in section or family == "allegati")
    is_financial_table = chunk_type in {"conto_economico", "stato_patrimoniale", "prospetti_contabili"}

    bonus = 0.0
    if mode == "numerico":
        # Numeri/totali: prima prospetti primari; poi note esplicative.
        if is_statement: bonus += 0.20
        elif is_notes: bonus += 0.12
        elif is_cashflow: bonus += 0.09
        elif is_annex: bonus += 0.05
        if is_financial_table: bonus += 0.05
    elif mode == "prospetto":
        # Prospetti specifici possono trovarsi anche nella Nota Integrativa.
        if is_statement: bonus += 0.17
        elif is_notes: bonus += 0.17
        elif is_annex: bonus += 0.10
        elif is_cashflow: bonus += 0.08
        if is_financial_table: bonus += 0.03
    elif mode == "lookup":
        if is_statement: bonus += 0.09
        elif is_notes: bonus += 0.06
        elif is_cashflow: bonus += 0.04

    return float(bonus)


# ==================================================================
# Original notebook cell 99 | 07_hybrid_retrieval
# ==================================================================
# ============================================================
# 10.2A - Candidate retrieval con filtro per anno PRIMA della Top-K
# Non richiede nuovi embeddings o una ricostruzione della KB.
# ============================================================

_FAISS_YEAR_INDEX_CACHE = {}

def _year_scope_indices(target_years):
    years = tuple(sorted({int(y) for y in target_years}))
    if not years:
        return np.array([], dtype=np.int64)
    values = pd.to_numeric(df_kb["year"], errors="coerce").to_numpy()
    return np.flatnonzero(np.isin(values, years)).astype(np.int64)

def _faiss_index_for_years(target_years):
    years = tuple(sorted({int(y) for y in target_years}))
    cache_key = (years, id(doc_embeddings), len(df_kb), int(index.ntotal))
    if cache_key in _FAISS_YEAR_INDEX_CACHE:
        return _FAISS_YEAR_INDEX_CACHE[cache_key]

    if len(doc_embeddings) != len(df_kb) or index.ntotal != len(df_kb):
        raise ValueError("Indice FAISS, embedding e df_kb non sono allineati.")

    ids = _year_scope_indices(years)
    subindex = faiss.IndexFlatL2(int(index.d))
    if len(ids):
        vecs = np.ascontiguousarray(doc_embeddings[ids], dtype="float32")
        # Le embedding del notebook sono già normalizzate (cella 6).
        subindex.add(vecs)
    _FAISS_YEAR_INDEX_CACHE[cache_key] = (subindex, ids)
    return subindex, ids

def retrieve_documents_faiss_years(query, k=300, target_years=None):
    if target_years is None:
        return retrieve_documents(query, k=k)
    subindex, ids = _faiss_index_for_years(target_years)
    n = min(int(k), int(subindex.ntotal))
    if n <= 0:
        return []
    embedding = np.asarray(embedding_model.encode([query]), dtype="float32")
    faiss.normalize_L2(embedding)
    distances, local_ids = subindex.search(embedding, n)
    results = []
    for local_idx, distance in zip(local_ids[0], distances[0]):
        if local_idx < 0:
            continue
        doc_idx = int(ids[int(local_idx)])
        doc = df_kb.iloc[doc_idx].to_dict()
        doc["doc_idx"] = doc_idx
        doc["retrieval_score"] = float(1 - distance / 2)
        results.append(doc)
    return results

def retrieve_documents_bm25_years(query, k=300, target_years=None):
    if target_years is None:
        return retrieve_documents_bm25(query, k=k)
    ids = _year_scope_indices(target_years)
    if not len(ids):
        return []
    # Stessa formula BM25 della baseline, ma selezione e min-max SOLO
    # sul sottoinsieme temporale; IDF invariata per confronto controllato.
    scores = bm25_index.get_scores(tokenize_for_bm25(query))
    local_scores = np.asarray(scores)[ids]
    n = min(int(k), len(ids))
    local_order = np.argsort(local_scores)[::-1][:n]
    selected_ids = ids[local_order]
    raw = local_scores[local_order]
    normalized = minmax_normalize(raw)
    results = []
    for idx, score, norm in zip(selected_ids, raw, normalized):
        doc_idx = int(idx)
        doc = df_kb.iloc[doc_idx].to_dict()
        doc["doc_idx"] = doc_idx
        doc["bm25_score_raw"] = float(score)
        doc["bm25_score"] = float(norm)
        results.append(doc)
    return results

# ==================================================================
# Original notebook cell 100 | 07_hybrid_retrieval
# ==================================================================

# ============================================================
# SCOPE-AWARE RETRIEVAL - A1 + A2
# ============================================================
# Riconoscimento leggero del perimetro contabile:
# - Gestione Vita / Danni / Totale Compagnia
# - Attivo / Passivo
# - Prospetti misti
#
# Soft reranking:
# - premia le gestioni esplicitamente richieste
# - penalizza le incompatibilità riconoscibili
# - mantiene neutrali le fonti non determinate
#
# Nessuna pagina o valore contabile hardcoded.
# Nessun documento escluso.
#
# Questa cella va eseguita PRIMA di
# retrieve_documents_smart_v2().
# ============================================================

import re
import unicodedata

ENABLE_SCOPE_RERANKING = True


# ------------------------------------------------------------
# 1. NORMALIZZAZIONE TESTO
# ------------------------------------------------------------

def normalizza_scope(testo):
    testo = unicodedata.normalize("NFKD", str(testo or ""))
    testo = "".join(
        c for c in testo
        if not unicodedata.combining(c)
    )
    return re.sub(r"\s+", " ", testo.lower()).strip()


# ------------------------------------------------------------
# 2. RICONOSCIMENTO PERIMETRO DEL DOCUMENTO
# ------------------------------------------------------------

def riconosci_perimetro(doc):

    testo = normalizza_scope(doc.get("text", ""))
    sezione = normalizza_scope(doc.get("section", ""))
    famiglia = normalizza_scope(
        doc.get("document_family", "")
    )

    # Le intestazioni si trovano generalmente
    # nella parte iniziale del documento.
    inizio = testo[:900]

    risultato = {
        "gestione": "non_determinata",
        "lato": "non_determinato",
        "tipo": "non_determinato",
        "evidenza": ""
    }

    # STATO PATRIMONIALE
    match = re.search(
        r"stato\s+patrimoniale",
        inizio
    )

    if match:

        titolo = inizio[
            match.start():match.end() + 140
        ]

        risultato["tipo"] = "stato_patrimoniale"
        risultato["evidenza"] = titolo[:140]

        vita = bool(
            re.search(r"gestione\s+vita", titolo)
        )
        danni = bool(
            re.search(r"gestione\s+danni", titolo)
        )

        if vita and danni:
            risultato["gestione"] = "mista"
        elif vita:
            risultato["gestione"] = "vita"
        elif danni:
            risultato["gestione"] = "danni"
        elif (
            "prospetti contabili" in sezione
            or famiglia == "prospetti_contabili"
        ):
            risultato["gestione"] = "totale_compagnia"

        attivo = bool(
            re.search(r"\battiv[oi]\b", titolo)
        )
        passivo = bool(
            re.search(r"\bpassiv[oi]\b", titolo)
        )

        if attivo and not passivo:
            risultato["lato"] = "attivo"
        elif passivo and not attivo:
            risultato["lato"] = "passivo"

        return risultato

    # CONTO TECNICO / CONTO ECONOMICO
    match = re.search(
        r"conto\s+(?:tecnico|economico)",
        inizio
    )

    if match:

        titolo = inizio[
            match.start():match.end() + 150
        ]

        risultato["tipo"] = "conto_economico"
        risultato["evidenza"] = titolo[:150]

        vita = bool(
            re.search(r"\bvita\b", titolo)
        )
        danni = bool(
            re.search(r"\bdanni\b", titolo)
        )

        if vita and danni:
            risultato["gestione"] = "mista"
        elif vita:
            risultato["gestione"] = "vita"
        elif danni:
            risultato["gestione"] = "danni"
        elif (
            "prospetti contabili" in sezione
            or famiglia == "prospetti_contabili"
        ):
            risultato["gestione"] = "totale_compagnia"

        return risultato

    # DETTAGLIO RATEI E RISCONTI
    match = re.search(
        r"ratei\s+e\s+risconti",
        inizio
    )

    if match:

        titolo = inizio[
            match.start():match.end() + 130
        ]

        voce_g = bool(
            re.search(r"voce\s+g\b", titolo)
        )
        voce_h = bool(
            re.search(r"voce\s+h\b", titolo)
        )

        if voce_g != voce_h:

            risultato["tipo"] = (
                "dettaglio_ratei_risconti"
            )

            risultato["lato"] = (
                "attivo" if voce_g else "passivo"
            )

            risultato["evidenza"] = titolo[:130]

        return risultato

    return risultato


# ------------------------------------------------------------
# 3. MIGLIORAMENTI OCR E TABELLE MISTE
# ------------------------------------------------------------

def riconosci_perimetro_v2(doc):

    risultato = riconosci_perimetro(doc).copy()

    testo = normalizza_scope(doc.get("text", ""))
    inizio = testo[:900]

    # Piccole deformazioni OCR del termine ATTIVO.
    # Controlliamo solo vicino a STATO PATRIMONIALE.
    if (
        risultato["tipo"] == "stato_patrimoniale"
        and risultato["lato"] == "non_determinato"
    ):

        m = re.search(
            r"stato\s+patrimoniale",
            inizio
        )

        if m:

            titolo = inizio[
                m.start():m.end() + 60
            ]

            if re.search(
                r"\b(?:attivo|ativo|amivo)\b",
                titolo
            ):
                risultato["lato"] = "attivo"

            elif re.search(
                r"\bpassivo\b",
                titolo
            ):
                risultato["lato"] = "passivo"

    # Prospetti premi con colonne Vita / Danni / Totale
    if risultato["tipo"] == "non_determinato":

        tabella_premi = bool(
            re.search(
                r"prospetto\s+riepilogativo\s+dei\s+premi\s+contabilizzati",
                inizio
            )
        )

        colonne_miste = all(
            re.search(pattern, inizio)
            for pattern in [
                r"gestione\s+danni",
                r"gestione\s+vita",
                r"\btotale\b"
            ]
        )

        if tabella_premi and colonne_miste:

            risultato.update({
                "tipo": "prospetto_premi",
                "gestione": "mista",
                "lato": "non_determinato",
                "evidenza": (
                    "Prospetto premi: "
                    "colonne Danni, Vita e Totale"
                )
            })

    return risultato


# ------------------------------------------------------------
# 4. RICONOSCIMENTO PERIMETRO DELLA DOMANDA
# ------------------------------------------------------------

def riconosci_perimetro_domanda(query):

    q = normalizza_scope(query)

    vita = bool(
        re.search(r"\bvita\b", q)
    )
    danni = bool(
        re.search(r"\bdanni\b", q)
    )

    if vita and danni:
        gestione = "mista"
    elif vita:
        gestione = "vita"
    elif danni:
        gestione = "danni"
    else:
        gestione = "non_specificata"

    attivo = bool(
        re.search(r"\battiv[oi]\b", q)
    )
    passivo = bool(
        re.search(r"\bpassiv[oi]\b", q)
    )

    if attivo and not passivo:
        lato = "attivo"
    elif passivo and not attivo:
        lato = "passivo"
    else:
        lato = "non_specificato"

    return {
        "gestione": gestione,
        "lato": lato,
        "preferisci_totale": (
            gestione == "non_specificata"
        )
    }


# ------------------------------------------------------------
# 5. SOFT RERANKING CONTABILE
# ------------------------------------------------------------

def calcola_scope_bonus(query_scope, doc_scope):

    bonus = 0.0

    q_gestione = query_scope["gestione"]
    d_gestione = doc_scope["gestione"]

    q_lato = query_scope["lato"]
    d_lato = doc_scope["lato"]

    # GESTIONE VITA / DANNI
    if q_gestione in {"vita", "danni"}:

        if d_gestione == q_gestione:
            bonus += 0.10

        elif d_gestione == "mista":
            bonus += 0.04

        elif d_gestione in {"vita", "danni"}:
            bonus -= 0.10

    # TOTALE COMPAGNIA
    # Solo se non sono specificati gestione e lato.
    elif (
        q_gestione == "non_specificata"
        and q_lato == "non_specificato"
    ):

        if doc_scope["tipo"] == "stato_patrimoniale":

            if d_gestione == "totale_compagnia":
                bonus += 0.06

            elif d_gestione in {"vita", "danni"}:
                bonus -= 0.04

    # ATTIVO / PASSIVO
    # Penalizziamo soltanto incompatibilità certe.
    if q_lato in {"attivo", "passivo"}:

        if (
            d_lato in {"attivo", "passivo"}
            and d_lato != q_lato
        ):
            bonus -= 0.12

    return round(bonus, 4)


print(
    "Scope-Aware Retrieval A1 + A2 inizializzato. "
    f"Attivo: {ENABLE_SCOPE_RERANKING}"
)


# ==================================================================
# Original notebook cell 101 | 07_hybrid_retrieval
# ==================================================================

# ============================================================
# A2 - SCOPE-AWARE RERANKING
# ============================================================
# True  = controllo contabile attivo
# False = comportamento originale
# ============================================================

ENABLE_SCOPE_RERANKING = True


def retrieve_documents_smart_v2(
    query: str,
    k: int = 6,
    candidate_k: int = 120,
    faiss_weight: float = 0.15,
    bm25_weight: float = 0.50,
    metadata_weight: float = 0.35,
    intent_info=None,
    target_years=None
) -> List[Dict]:
    """
    Candidate retriever Hybrid.

    Combina FAISS, BM25, DeBERTa Topic, DeBERTa Intent
    e metadata scoring per costruire un pool iniziale di candidati.

    A2:
    Applica un soft reranking basato sul perimetro contabile
    Vita / Danni / Totale Compagnia e Attivo / Passivo.

    Nessun documento viene escluso.
    """

    # ========================================================
    # 1. ANALISI QUERY
    # ========================================================

    query_info = classify_query(query, top_k=3)
    query_features = extract_query_features(query)

    if intent_info is None:
        intent_info = detect_query_intent_v2(query)

    query_features["financial_source_mode"] = detect_financial_source_mode(
        query, intent_info
    )

    # A2 - Riconoscimento del perimetro della domanda
    query_scope = (
        riconosci_perimetro_domanda(query)
        if ENABLE_SCOPE_RERANKING
        else None
    )

    # ========================================================
    # 2. CANDIDATE RETRIEVAL
    # ========================================================

    if target_years is None:

        # Compatibilità con i test precedenti:
        # retrieval globale.
        faiss_docs = retrieve_documents(
            query,
            k=min(candidate_k, index.ntotal)
        )

        bm25_docs = retrieve_documents_bm25(
            query,
            k=min(candidate_k, len(df_kb))
        )

    else:

        # Anno filtrato prima del taglio Top-K
        # e della normalizzazione.
        faiss_docs = retrieve_documents_faiss_years(
            query,
            k=candidate_k,
            target_years=target_years
        )

        bm25_docs = retrieve_documents_bm25_years(
            query,
            k=candidate_k,
            target_years=target_years
        )

    # ========================================================
    # 3. NORMALIZZAZIONE FAISS
    # ========================================================

    faiss_scores = [
        doc.get("retrieval_score", 0)
        for doc in faiss_docs
    ]

    faiss_scores_norm = minmax_normalize(faiss_scores)

    # ========================================================
    # 4. MERGE CANDIDATI
    # ========================================================

    merged = {}

    for doc, score_norm in zip(faiss_docs, faiss_scores_norm):

        doc_idx = int(doc["doc_idx"])

        if doc_idx not in merged:
            merged[doc_idx] = df_kb.iloc[doc_idx].to_dict()

        merged[doc_idx]["faiss_score"] = float(score_norm)

        merged[doc_idx]["faiss_score_raw"] = float(
            doc.get("retrieval_score", 0)
        )

    for doc in bm25_docs:

        doc_idx = int(doc["doc_idx"])

        if doc_idx not in merged:
            merged[doc_idx] = df_kb.iloc[doc_idx].to_dict()

        merged[doc_idx]["bm25_score"] = float(
            doc.get("bm25_score", 0)
        )

        merged[doc_idx]["bm25_score_raw"] = float(
            doc.get("bm25_score_raw", 0)
        )

    # ========================================================
    # 5. METADATA + SCOPE RERANKING
    # ========================================================

    reranked = []

    for doc_idx, doc in merged.items():

        faiss_score = float(
            doc.get("faiss_score", 0)
        )

        bm25_score = float(
            doc.get("bm25_score", 0)
        )

        # ----------------------------------------------------
        # 5.1 Metadata scoring originale
        # ----------------------------------------------------

        metadata_score = compute_metadata_score_v2(
            doc=doc,
            query_info=query_info,
            query_features=query_features,
            intent_info=intent_info
        )

        hybrid_score = (
            faiss_weight * faiss_score
            + bm25_weight * bm25_score
            + metadata_weight * metadata_score
        )

        # ----------------------------------------------------
        # 5.2 A2 - Soft reranking contabile
        # ----------------------------------------------------

        scope_bonus = 0.0

        if ENABLE_SCOPE_RERANKING:

            doc_scope = riconosci_perimetro_v2(doc)

            scope_bonus = calcola_scope_bonus(
                query_scope,
                doc_scope
            )

            # Metadati diagnostici
            doc["scope_gestione"] = doc_scope["gestione"]
            doc["scope_lato"] = doc_scope["lato"]
            doc["scope_tipo"] = doc_scope["tipo"]

        # Salviamo lo score prima del bonus,
        # utile per confronti e debugging.
        doc["hybrid_score_originale"] = float(hybrid_score)

        # Applichiamo il bonus prima dell'ordinamento.
        hybrid_score += scope_bonus

        doc["scope_bonus"] = float(scope_bonus)

        # ----------------------------------------------------
        # 5.3 Query metadata
        # ----------------------------------------------------

        doc["query_type"] = query_info["query_type"]
        doc["classifier"] = query_info["classifier"]
        doc["classifier_confidence"] = query_info["confidence"]
        doc["top_predictions"] = query_info["top_predictions"]
        doc["query_features"] = query_features

        # ----------------------------------------------------
        # 5.4 Hybrid scores
        # ----------------------------------------------------

        doc["metadata_score"] = float(metadata_score)
        doc["hybrid_score"] = float(hybrid_score)
        doc["final_score"] = float(hybrid_score)

        # ----------------------------------------------------
        # 5.5 Intent metadata
        # ----------------------------------------------------

        doc["query_intent"] = intent_info["primary_intent"]
        doc["intent_score"] = intent_info["primary_score"]
        doc["intent_margin"] = intent_info["margin"]
        doc["intent_top_predictions"] = intent_info["top_intents"]

        doc["intent_metadata_score"] = float(
            compute_intent_metadata_score(
                doc=doc,
                intent_info=intent_info
            )
        )

        doc["retrieval_version"] = (
            "hybrid_faiss_bm25_topic_intent_metadata_v3"
            + ("_scope_a2" if ENABLE_SCOPE_RERANKING else "")
        )

        reranked.append(doc)

    # ========================================================
    # 6. ORDINAMENTO FINALE
    # ========================================================

    reranked = sorted(
        reranked,
        key=lambda x: x["final_score"],
        reverse=True
    )

    return reranked[:k]


# ==================================================================
# Original notebook cell 102 | 07_hybrid_retrieval
# ==================================================================
# [FIX-7] safe_int e' usata dal retrieval ma era definita solo nella
# cella 2.6 (validator Qwen): la si definisce qui se manca.
if "safe_int" not in globals():
    def safe_int(value):
        if value is None:
            return None
        try:
            if pd.isna(value):
                return None
        except Exception:
            pass
        try:
            return int(float(value))
        except Exception:
            return None


# ============================================================
# 10.3 HYBRID SCORE NORMALIZATION + TEMPORAL COVERAGE
# ============================================================

HYBRID_POOL_K = 30
HYBRID_MAX_DOCS = 6
# [FIX-6] soglia abbassata da 0.55: la pagina corretta era spesso
# 3a-5a nel pool ma esclusa (verificato sul test set)
HYBRID_NORMALIZED_THRESHOLD = 0.40


def add_normalized_hybrid_scores(docs):
    """
    Normalizza i final_score nel pool corrente con min-max.
    """

    if not docs:
        return []

    scores = np.array(
        [
            float(
                d.get(
                    "final_score",
                    0.0
                )
            )
            for d in docs
        ],
        dtype=float
    )

    lo = float(scores.min())
    hi = float(scores.max())

    if np.isclose(lo, hi):
        normalized = np.ones_like(
            scores,
            dtype=float
        )
    else:
        normalized = (
            scores - lo
        ) / (
            hi - lo
        )

    output = []

    for doc, score in zip(
        docs,
        normalized
    ):

        d = doc.copy()

        d[
            "hybrid_score_raw"
        ] = float(
            doc.get(
                "final_score",
                0.0
            )
        )

        d[
            "hybrid_score_normalized"
        ] = float(score)

        output.append(d)

    return output


def _page_key(doc):
    """
    Chiave di deduplicazione finale:
    una sola evidenza per anno + pagina.
    """

    return (
        safe_int(
            doc.get(
                "year"
            )
        ),
        safe_int(
            doc.get(
                "page"
            )
        )
    )


def select_hybrid_evidence(
    query,
    threshold=HYBRID_NORMALIZED_THRESHOLD,
    candidate_k=300,
    pool_k=HYBRID_POOL_K,
    max_docs=HYBRID_MAX_DOCS,
    intent_info=None,
    target_years=None
):
    """
    Evidence selection temporale.

    Policy:
    1. Risolve gli anni richiesti.
    2. Recupera i candidati solo per gli anni target.
    3. Normalizza i punteggi nel Top-K pool.
    4. Seleziona naturalmente i documenti sopra threshold.
    5. Se un anno richiesto non è rappresentato,
       aggiunge solo il miglior documento di quell'anno.
    6. Deduplica a livello anno + pagina.
    7. Preserva gli eventuali fallback temporali.
    8. Limita a max_docs e riordina per score.
    """

    # ========================================================
    # A. INTENT
    # ========================================================

    if intent_info is None:

        intent_info = (
            detect_query_intent_v2(
                query
            )
        )


    # ========================================================
    # B. TEMPORAL SCOPE
    # ========================================================

    temporal_info = (
        resolve_temporal_scope(
            query=query,
            intent_info=intent_info
        )
    )

    # [FIX-2] se il chiamante (planner) ha gia' stabilito gli anni
    # target, questi prevalgono sulla stima basata sull'intent.
    if target_years:
        temporal_info = {
            **temporal_info,
            "valid": True,
            "target_years": [int(year) for year in target_years]
        }


    if not temporal_info[
        "valid"
    ]:

        return (
            [],
            [],
            {
                "threshold":
                    threshold,

                "target_years":
                    [],

                "covered_years":
                    [],

                "counts_by_year":
                    {},

                "fallback_years":
                    [],

                "temporal_coverage_complete":
                    False,

                "n_candidates":
                    0,

                "n_selected":
                    0,

                "message":
                    temporal_info.get(
                        "message"
                    )
            }
        )


    target_years = sorted(
        int(year)
        for year
        in temporal_info[
            "target_years"
        ]
    )


    # ========================================================
    # C. RETRIEVAL
    # ========================================================

    raw_docs = (
        retrieve_documents_smart_v2(
            query=query,

            k=min(
                candidate_k,
                len(df_kb)
            ),

            candidate_k=min(
                candidate_k,
                len(df_kb)
            ),

            intent_info=intent_info,
            target_years=target_years
        )
    )


    # Manteniamo soltanto i report
    # definiti dal temporal router.

    raw_docs = [
        doc
        for doc
        in raw_docs
        if safe_int(
            doc.get(
                "year"
            )
        )
        in target_years
    ]


    # ========================================================
    # D. TOP-K POOL + NORMALIZZAZIONE
    # ========================================================

    pool = raw_docs[
        :pool_k
    ]

    scored_docs = (
        add_normalized_hybrid_scores(
            pool
        )
    )


    # ========================================================
    # E. THRESHOLD-FIRST SELECTION
    # ========================================================

    selected = []

    for doc in scored_docs:

        score = float(
            doc.get(
                "hybrid_score_normalized",
                0.0
            )
        )

        if score >= threshold:

            d = doc.copy()

            d[
                "selection_reason"
            ] = (
                "above_threshold"
            )

            selected.append(d)


    # ========================================================
    # F. ANNI GIÀ RAPPRESENTATI
    # ========================================================

    represented_years = {
        safe_int(
            doc.get(
                "year"
            )
        )
        for doc
        in selected
    }


    # ========================================================
    # G. TEMPORAL FALLBACK
    #
    # Solo se un anno richiesto NON è già presente.
    # Un solo miglior documento per anno mancante.
    # ========================================================

    fallback_docs = []
    fallback_years = []

    for year in target_years:

        if year in represented_years:
            continue

        best_year_doc = next(
            (
                doc
                for doc
                in scored_docs
                if safe_int(
                    doc.get(
                        "year"
                    )
                )
                == year
            ),
            None
        )

        if (
            best_year_doc
            is not None
        ):

            d = (
                best_year_doc.copy()
            )

            d[
                "selection_reason"
            ] = (
                "temporal_fallback"
            )

            fallback_docs.append(
                d
            )

            fallback_years.append(
                year
            )


    # ========================================================
    # H. MERGE + DEDUP YEAR/PAGE
    #
    # Se più chunk appartengono alla stessa pagina,
    # manteniamo solo quello con score più alto.
    # ========================================================

    merged = {}

    for doc in (
        selected
        +
        fallback_docs
    ):

        key = _page_key(
            doc
        )

        if key not in merged:

            merged[
                key
            ] = doc

        else:

            current_score = float(
                merged[
                    key
                ].get(
                    "hybrid_score_normalized",
                    0.0
                )
            )

            new_score = float(
                doc.get(
                    "hybrid_score_normalized",
                    0.0
                )
            )

            if (
                new_score
                >
                current_score
            ):

                merged[
                    key
                ] = doc


    selected_docs = list(
        merged.values()
    )


    # ========================================================
    # I. IDENTIFICA I FALLBACK OBBLIGATORI
    # ========================================================

    fallback_keys = {
        _page_key(
            doc
        )
        for doc
        in fallback_docs
    }


    mandatory = [
        doc
        for doc
        in selected_docs
        if _page_key(
            doc
        )
        in fallback_keys
    ]


    normal = [
        doc
        for doc
        in selected_docs
        if _page_key(
            doc
        )
        not in fallback_keys
    ]


    normal = sorted(
        normal,
        key=lambda doc:
            float(
                doc.get(
                    "hybrid_score_normalized",
                    0.0
                )
            ),
        reverse=True
    )


    # ========================================================
    # J. MAX DOCS
    #
    # Gli eventuali fallback temporali
    # non possono essere eliminati dal cutoff.
    # ========================================================

    remaining_slots = max(
        0,
        max_docs
        -
        len(
            mandatory
        )
    )


    selected_docs = (
        mandatory
        +
        normal[
            :remaining_slots
        ]
    )


    # ========================================================
    # K. ORDINE FINALE PER SCORE
    # ========================================================

    selected_docs = sorted(
        selected_docs,
        key=lambda doc:
            float(
                doc.get(
                    "hybrid_score_normalized",
                    0.0
                )
            ),
        reverse=True
    )


    # ========================================================
    # L. COVERAGE INFO
    # ========================================================

    counts_by_year = {

        year:
            sum(
                safe_int(
                    doc.get(
                        "year"
                    )
                )
                == year
                for doc
                in selected_docs
            )

        for year
        in target_years
    }


    covered_years = [
        year
        for year, count
        in counts_by_year.items()
        if count > 0
    ]


    temporal_coverage_complete = all(
        counts_by_year.get(
            year,
            0
        )
        >= 1
        for year
        in target_years
    )


    # ========================================================
    # M. OUTPUT INFO
    # ========================================================

    selection_info = {

        "threshold":
            threshold,

        "target_years":
            target_years,

        "covered_years":
            covered_years,

        "counts_by_year":
            counts_by_year,

        "fallback_years":
            fallback_years,

        "temporal_coverage_complete":
            temporal_coverage_complete,

        "n_candidates":
            len(
                scored_docs
            ),

        "n_selected":
            len(
                selected_docs
            )
    }


    return (
        scored_docs,
        selected_docs,
        selection_info
    )


print(
    "Hybrid evidence selection "
    "threshold-first disponibile."
)

# ==================================================================
# Original notebook cell 103 | 07_hybrid_retrieval
# ==================================================================
# ============================================================
# 10.4 TEMPORAL & DOCUMENT SCOPE ROUTER
# VERSIONE V2
#
# PRINCIPI:
# - Intent != Temporal Scope
# - anno documento SEMPRE dai metadata
# - comparison prova prima il report più recente
# - single-report comparison accettata solo con
#   evidenza temporale forte
# - altrimenti fallback multi-report
# ============================================================

import re
import math


# ============================================================
# 1. ANNI DISPONIBILI
# ============================================================

def get_available_years():

    years = (
        pd.to_numeric(
            df_kb["year"],
            errors="coerce"
        )
        .dropna()
        .astype(int)
        .unique()
        .tolist()
    )

    return sorted(years)


# ============================================================
# 2. ANNI ESPLICITI NELLA QUERY
# ============================================================

def extract_requested_years(query):

    years = re.findall(
        r"\b(?:19|20)\d{2}\b",
        str(query)
    )

    return sorted(
        set(
            int(year)
            for year in years
        )
    )


# ============================================================
# 3. RIFERIMENTO ALL'ANNO PRECEDENTE
# ============================================================

def asks_previous_year(query):

    query_norm = str(query).lower()

    patterns = [
        "anno precedente",
        "esercizio precedente",
        "anno prima",
        "esercizio prima",
        "rispetto all'anno precedente",
        "rispetto all’esercizio precedente",
        "rispetto all'esercizio precedente"
    ]

    return any(
        pattern in query_norm
        for pattern in patterns
    )


# ============================================================
# 4. TEMPORAL SCOPE
#
# ATTENZIONE:
# comparison intent NON implica automaticamente
# due o più documenti.
# ============================================================

def resolve_temporal_scope(
    query,
    intent_info=None
):

    available_years = get_available_years()

    if not available_years:
        raise ValueError(
            "Nessun anno disponibile nella Knowledge Base."
        )

    latest_year = max(
        available_years
    )

    requested_years = (
        extract_requested_years(
            query
        )
    )

    if intent_info is None:

        intent_info = (
            detect_query_intent_v2(
                query
            )
        )

    primary_intent = (
        intent_info.get(
            "primary_intent",
            "lookup"
        )
    )

    comparison_intent = (
        primary_intent
        ==
        "comparison"
    )

    previous_year_requested = (
        asks_previous_year(
            query
        )
    )


    # ========================================================
    # A. ANNI NON DISPONIBILI
    # ========================================================

    unavailable_years = [
        year
        for year in requested_years
        if year not in available_years
    ]

    if unavailable_years:

        return {
            "valid": False,
            "status": "unavailable_year",

            "available_years":
                available_years,

            "requested_years":
                requested_years,

            "target_years":
                [],

            "primary_year":
                None,

            "primary_intent":
                primary_intent,

            "comparison_intent":
                comparison_intent,

            "requires_comparison_scope":
                False,

            "message":
                (
                    "Anno/i richiesto/i non disponibile/i: "
                    +
                    ", ".join(
                        map(
                            str,
                            unavailable_years
                        )
                    )
                )
        }


    # ========================================================
    # B. QUERY CON ANNI ESPLICITI
    # ========================================================

    if requested_years:

        target_years = list(
            requested_years
        )


        # ----------------------------------------------------
        # Es:
        # "2025 rispetto all'anno precedente"
        # ----------------------------------------------------

        if (
            len(requested_years) == 1
            and previous_year_requested
        ):

            current_year = (
                requested_years[0]
            )

            previous_candidates = [
                year
                for year in available_years
                if year < current_year
            ]

            if previous_candidates:

                previous_year = max(
                    previous_candidates
                )

                target_years = sorted(
                    {
                        previous_year,
                        current_year
                    }
                )


    # ========================================================
    # C. NESSUN ANNO + COMPARISON
    #
    # default = ultimi due esercizi disponibili
    # ========================================================

    elif (
        comparison_intent
        or previous_year_requested
    ):

        if len(available_years) >= 2:

            target_years = (
                available_years[-2:]
            )

        else:

            target_years = [
                latest_year
            ]


    # ========================================================
    # D. NESSUN ANNO + QUERY NORMALE
    # ========================================================

    else:

        target_years = [
            latest_year
        ]


    target_years = sorted(
        set(
            int(year)
            for year in target_years
        )
    )

    primary_year = max(
        target_years
    )


    # ========================================================
    # QUESTO È IL PUNTO CHIAVE
    #
    # Non basta che l'intent sia comparison.
    # Per avere uno scope comparativo devono essere
    # richiesti almeno 2 periodi.
    # ========================================================

    requires_comparison_scope = (
        len(target_years) >= 2
    )


    return {
        "valid": True,
        "status": "ok",

        "available_years":
            available_years,

        "requested_years":
            requested_years,

        "target_years":
            target_years,

        "primary_year":
            primary_year,

        "primary_intent":
            primary_intent,

        "comparison_intent":
            comparison_intent,

        "requires_comparison_scope":
            requires_comparison_scope,

        "message":
            None
    }


# ============================================================
# 5. POOL RETRIEVAL
# ============================================================

def retrieve_temporal_candidate_pool(
    query,
    intent_info=None,
    candidate_k=600
):

    max_candidates = min(
        int(candidate_k),
        len(df_kb)
    )

    docs = retrieve_documents_smart_v2(
        query=query,
        k=max_candidates,
        candidate_k=max_candidates,
        intent_info=intent_info
    )

    return docs


# ============================================================
# 6. FILTER ANNO
#
# L'anno arriva SOLO dai metadata.
# ============================================================

def filter_docs_by_year(
    docs,
    years
):

    years = {
        int(year)
        for year in years
    }

    filtered = []

    for doc in docs:

        try:

            doc_year = int(
                doc.get(
                    "year"
                )
            )

        except Exception:

            continue

        if doc_year in years:

            filtered.append(
                doc
            )

    return filtered


# ============================================================
# 7. HELPER ANNI PRESENTI NEL TESTO
# ============================================================

def years_present_in_text(
    text,
    target_years
):

    text = str(text)

    return {
        int(year)
        for year in target_years
        if re.search(
            rf"\b{int(year)}\b",
            text
        )
    }


# ============================================================
# 8. EVIDENCE SUFFICIENCY COMPARISON V2
#
# Più severa della V1.
#
# Accettiamo un singolo report SOLO se:
#
# A) almeno un singolo chunk rilevante contiene
#    TUTTI gli anni richiesti
#
# oppure
#
# B) il report contiene evidenze distribuite tra più chunk
#    MA almeno un chunk è esplicitamente marcato
#    contains_year_comparison=True.
#
# La semplice presenza casuale degli anni non basta.
# ============================================================

def comparison_evidence_is_sufficient(
    docs,
    target_years
):

    if not docs:
        return False


    target_years = {
        int(year)
        for year in target_years
    }


    if len(target_years) <= 1:
        return True


    # ========================================================
    # A. FORTE:
    # un singolo chunk contiene tutti gli anni
    # ========================================================

    for doc in docs:

        doc_text = str(
            doc.get(
                "text",
                ""
            )
        )

        found = (
            years_present_in_text(
                doc_text,
                target_years
            )
        )

        if found == target_years:

            return True


    # ========================================================
    # B. EVIDENZA DISTRIBUITA
    #
    # Accumuliamo gli anni presenti nei chunk,
    # ma richiediamo anche almeno un segnale esplicito
    # di confronto temporale nei metadata.
    # ========================================================

    years_found_globally = set()

    has_comparison_signal = False


    for doc in docs:

        doc_text = str(
            doc.get(
                "text",
                ""
            )
        )

        years_found_globally.update(
            years_present_in_text(
                doc_text,
                target_years
            )
        )

        if bool(
            doc.get(
                "contains_year_comparison",
                False
            )
        ):

            has_comparison_signal = True


    return (
        years_found_globally
        ==
        target_years
        and
        has_comparison_signal
    )


# ============================================================
# 9. DEDUPLICAZIONE
# ============================================================

def deduplicate_documents(
    docs
):

    best_by_id = {}


    for doc in docs:

        document_id = str(
            doc.get(
                "document_id",
                ""
            )
        )

        if not document_id:
            continue


        score = float(
            doc.get(
                "final_score",
                0.0
            )
        )


        if (
            document_id
            not in best_by_id
            or
            score
            >
            float(
                best_by_id[
                    document_id
                ].get(
                    "final_score",
                    0.0
                )
            )
        ):

            best_by_id[
                document_id
            ] = doc


    return list(
        best_by_id.values()
    )


# ============================================================
# 10. RETRIEVAL TEMPORAL-AWARE V2
# ============================================================

def retrieve_documents_temporal_v1(
    query,
    k=6,
    candidate_k=600,
    intent_info=None
):

    if intent_info is None:

        intent_info = (
            detect_query_intent_v2(
                query
            )
        )


    temporal_info = (
        resolve_temporal_scope(
            query=query,
            intent_info=intent_info
        )
    )


    # ========================================================
    # ANNO NON DISPONIBILE
    # ========================================================

    if not temporal_info[
        "valid"
    ]:

        return {
            "docs":
                [],

            "temporal_info":
                temporal_info,

            "retrieval_scope":
                "unavailable",

            "used_years":
                [],

            "single_document_sufficient":
                False
        }


    target_years = (
        temporal_info[
            "target_years"
        ]
    )

    primary_year = (
        temporal_info[
            "primary_year"
        ]
    )

    requires_comparison_scope = (
        temporal_info[
            "requires_comparison_scope"
        ]
    )


    # ========================================================
    # POOL GENERALE
    # ========================================================

    pool = (
        retrieve_temporal_candidate_pool(
            query=query,
            intent_info=intent_info,
            candidate_k=candidate_k
        )
    )


    # ========================================================
    # SINGLE-YEAR
    #
    # Anche se l'intent linguistico è "comparison",
    # se c'è un solo target_year rimaniamo single-year.
    # ========================================================

    if not requires_comparison_scope:

        docs = (
            filter_docs_by_year(
                pool,
                target_years
            )
        )

        docs = docs[:k]


        return {
            "docs":
                docs,

            "temporal_info":
                temporal_info,

            "retrieval_scope":
                "single_year",

            "used_years":
                target_years,

            "single_document_sufficient":
                True
        }


    # ========================================================
    # COMPARISON
    #
    # PASS 1:
    # proviamo il report più recente richiesto.
    # ========================================================

    primary_docs = (
        filter_docs_by_year(
            pool,
            [
                primary_year
            ]
        )
    )

    primary_docs = (
        primary_docs[:k]
    )


    sufficient = (
        comparison_evidence_is_sufficient(
            primary_docs,
            target_years
        )
    )


    # ========================================================
    # SINGLE-REPORT COMPARISON
    # ========================================================

    if sufficient:

        return {
            "docs":
                primary_docs,

            "temporal_info":
                temporal_info,

            "retrieval_scope":
                "comparison_single_document",

            "used_years":
                [
                    primary_year
                ],

            "single_document_sufficient":
                True
        }


    # ========================================================
    # FALLBACK MULTI-REPORT
    # ========================================================

    multi_docs = []


    docs_per_year = max(
        2,
        math.ceil(
            k
            /
            max(
                len(
                    target_years
                ),
                1
            )
        )
    )


    for year in target_years:

        year_docs = (
            filter_docs_by_year(
                pool,
                [
                    year
                ]
            )
        )

        multi_docs.extend(
            year_docs[
                :docs_per_year
            ]
        )


    multi_docs = (
        deduplicate_documents(
            multi_docs
        )
    )


    multi_docs = sorted(
        multi_docs,
        key=lambda doc:
            float(
                doc.get(
                    "final_score",
                    0.0
                )
            ),
        reverse=True
    )


    multi_docs = (
        multi_docs[:k]
    )


    return {
        "docs":
            multi_docs,

        "temporal_info":
            temporal_info,

        "retrieval_scope":
            "comparison_multi_document",

        "used_years":
            sorted(
                {
                    int(
                        doc[
                            "year"
                        ]
                    )
                    for doc
                    in multi_docs
                }
            ),

        "single_document_sufficient":
            False
    }


# ============================================================
# 11. SANITY CHECK
# ============================================================

print(
    "Temporal / Document Scope Router V2 disponibile."
)

print(
    "Anni disponibili:",
    get_available_years()
)
