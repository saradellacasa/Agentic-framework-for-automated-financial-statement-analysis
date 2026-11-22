
# ==================================================================
# Original notebook cell 197 | 10_agent_orchestration
# ==================================================================
from langchain_core.tools import tool
print("LangChain tools disponibili")

# ==================================================================
# Original notebook cell 198 | 10_agent_orchestration
# ==================================================================
# ============================================================
# 15.2 LANGCHAIN TOOL DEFINITIONS
# ============================================================

@tool("text_rag")
def text_rag_tool_lc(
    query: str,
    candidate_k_text: int = 300,
    target_years: list[int] | None = None
) -> dict:
    """Recupera evidenze testuali dalla pipeline RAG principale."""

    # [FIX-2] anni target passati dal planner
    scored_docs, selected_docs, selection_info = select_hybrid_evidence(
        query=query,
        candidate_k=candidate_k_text,
        target_years=target_years
    )

    return {
        "tool_name": "text_rag",
        "query": query,
        "retrieved_docs": selected_docs,
        "scored_docs": scored_docs,
        "selection_info": selection_info,
        "n_selected": len(selected_docs)
    }


@tool("description_rag")
def description_rag_tool_lc(
    query: str,
    k_descriptions: int = 6,
    target_years: list[int] | None = None
) -> dict:
    """Recupera le descrizioni visuali offline delle pagine strutturate."""

    description_docs = retrieve_visual_descriptions(
        query=query,
        k=k_descriptions,
        target_years=target_years
    )

    return {
        "tool_name": "description_rag",
        "query": query,
        "target_years": target_years,
        "retrieved_docs": description_docs,
        "n_selected": len(description_docs)
    }


LANGCHAIN_TOOL_REGISTRY = {
    "text_rag": text_rag_tool_lc,
    "description_rag": description_rag_tool_lc
}

print(
    "Tool disponibili:",
    list(LANGCHAIN_TOOL_REGISTRY)
)

# ==================================================================
# Original notebook cell 199 | 10_agent_orchestration
# ==================================================================
def detect_explicit_visual_request(query):
    """Rileva una richiesta esplicita di evidenza visuale."""
    q = normalize_text_for_metadata(query)
    patterns = [
        r"\bmostrami\b", r"\bfammi vedere\b", r"\bvisualizza\b", r"\bmostra\b",
        r"\btabella\b", r"\bprospetto\b", r"\bgrafico\b", r"\bfigura\b", r"\bimmagine\b",
        # "mi fai vedere", "mi faresti vedere", "puoi farmi vedere", "potresti farmi vedere"
        r"\b(?:mi\s+)?(?:fai|faresti|potresti\s+far(?:mi)?|puoi\s+far(?:mi)?|farmi)\s+vedere\b",
        # "vorrei vedere", "voglio vedere" ("come posso vedere ..." non e' una richiesta di immagini)
        r"\b(?:vorrei|voglio|vorremmo)\s+vedere\b",
        # "mi mostri", "puoi mostrarmi", "potresti mostrarmi", "mostrarmi", "visualizzare"
        r"\bmi\s+mostri\b", r"\bmostrarmi\b", r"\bmostreresti\b", r"\b(?:puoi|potresti)\s+mostrar\w*\b",
        r"\bvisualizzar\w*\b",
    ]
    return any(re.search(pattern, q) for pattern in patterns)


def detect_visual_only_request(query):
    """Rileva quando la richiesta consiste principalmente nel mostrare una fonte visuale."""
    q = normalize_text_for_metadata(query)

    visual_start_patterns = [
        r"^\s*mostrami\b",
        r"^\s*mostra\b",
        r"^\s*fammi vedere\b",
        r"^\s*visualizza\b"
    ]

    if not any(re.search(pattern, q) for pattern in visual_start_patterns):
        return False

    secondary_action_patterns = [
        r"\bconfront\w*\b",
        r"\bspieg\w*\b",
        r"\banalizz\w*\b",
        r"\bcomment\w*\b",
        r"\briassum\w*\b",
        r"\bcalcol\w*\b",
        r"\bdimmi\b"
    ]

    return not any(re.search(pattern, q) for pattern in secondary_action_patterns)


def detect_structured_accounting_request(query):
    """Riconosce richieste che possono richiedere prospetti o allegati.

    Non altera l'intent DeBERTa: segnala soltanto l'utilita' del
    Description RAG anche quando la domanda e' formulata come testo.
    """
    q = normalize_text_for_metadata(query)
    patterns = [
        r"\ballegat[oi]\s*(?:n(?:umero)?\.?\s*)?\d+\b",
        r"\bprospett\w*\b",
        r"\bfondi? pensione\b",
        r"\bgestione dei fondi pensione\b",
        r"\bfondi per rischi e oneri\b",
        r"\btrattamento di fine rapporto\b",
        r"\btfr\b",
        r"\bconto economico\b",
        r"\bstato patrimoniale\b",
        r"\bvariazion\w*.*\b(?:riserve|patrimonio|fondi)\b",
    ]
    return any(re.search(p, q) for p in patterns)


# ============================================================
# 15.2B FINALIZZAZIONE DELL'INTENT
# ============================================================

def finalize_query_intent(query, intent_info):
    """Finalizza l'intent prodotto da DeBERTa con regole esplicite ad alta precisione."""
    q = normalize_text_for_metadata(query)
    deberta_intent = intent_info["primary_intent"]

    explanation_patterns = [
        r"\bperché\b", r"\bperche\b", r"\bper quale motivo\b", r"\bda cosa dipend",
        r"\bcome mai\b", r"\bcosa ha causat", r"\bcosa ha determinat",
        r"\bquali cause\b", r"\bquali ragioni\b", r"\bquali fattori.*incis"
    ]

    if any(re.search(pattern, q) for pattern in explanation_patterns):
        return "explanation"

    comparison_patterns = [
        r"\bconfront\w*\b",
        r"\bdifferenz\w*\b",
        r"\brispetto all",
        r"\bscostamento\b",
        r"\bvariazion\w*\s+tra\b"
    ]

    if any(re.search(pattern, q) for pattern in comparison_patterns):
        return "comparison"

    location_patterns = [
        r"\bdove\b", r"\bin quale pagina\b", r"\bin quali pagine\b",
        r"\ba che pagina\b", r"\bin quale sezione\b", r"\bin quali sezioni\b"
    ]

    if any(re.search(pattern, q) for pattern in location_patterns):
        return "location"

    lookup_patterns = [
        r"\bquando\b", r"\bin che data\b", r"\bquanto ammont",
        r"\ba quanto ammont", r"\bche importo\b", r"\bqual è il valore\b",
        r"\bquale valore\b", r"\bquanto vale\b", r"\bche cifra\b",
        r"\bmi serve il valore\b"
    ]

    if any(re.search(pattern, q) for pattern in lookup_patterns):
        return "lookup"

    return deberta_intent


# ============================================================
# 15.2C ROUTING TEMPORALE + PLANNER AGENTICO
# ============================================================

def get_agent_target_years(query):
    """Determina gli anni target della query usando i bilanci disponibili."""
    years_available = sorted(int(year) for year in available_years)

    explicit_years = list(dict.fromkeys(
        int(year) for year in re.findall(r"\b(?:19|20)\d{2}\b", str(query))
    ))

    if not explicit_years:
        return {
            "target_years": [max(years_available)],
            "explicit_years": [],
            "unavailable_years": [],
            "temporal_valid": True,
            "temporal_mode": "default_latest"
        }

    unavailable_years = [year for year in explicit_years if year not in years_available]
    target_years = [year for year in explicit_years if year in years_available]

    return {
        "target_years": target_years,
        "explicit_years": explicit_years,
        "unavailable_years": unavailable_years,
        "temporal_valid": len(unavailable_years) == 0,
        "temporal_mode": "comparison" if len(explicit_years) > 1 else "single_year"
    }


def agent_planner(query):
    """Costruisce il piano combinando topic, intent, temporalità e modalità visuale."""
    classifier_info = classify_query(query=query, top_k=3)
    topic = classifier_info["query_type"]
    topic_confidence = classifier_info["confidence"]

    intent_info = detect_query_intent_v2(query)
    query_features = extract_query_features(query)
    primary_intent = finalize_query_intent(query, intent_info)

    temporal_info = get_agent_target_years(query)
    target_years = temporal_info["target_years"]

    explicit_visual = detect_explicit_visual_request(query)
    visual_only = detect_visual_only_request(query)
    structured_accounting = detect_structured_accounting_request(query)

    if explicit_visual:
        visual_mode = "required"
    elif structured_accounting or primary_intent in {"lookup", "comparison", "summary", "list"}:
        visual_mode = "optional"
    else:
        visual_mode = "none"

    actions = ["text_rag"]

    if visual_mode == "required":
        actions.append("description_rag")

    return {
        "query": query,
        "topic": topic,
        "topic_confidence": topic_confidence,
        "deberta_intent": intent_info["primary_intent"],
        "primary_intent": primary_intent,
        "intent_info": intent_info,
        "query_features": query_features,
        "target_years": target_years,
        "explicit_years": temporal_info["explicit_years"],
        "unavailable_years": temporal_info["unavailable_years"],
        "temporal_valid": temporal_info["temporal_valid"],
        "temporal_mode": temporal_info["temporal_mode"],
        "explicit_visual": explicit_visual,
        "structured_accounting": structured_accounting,
        "visual_only": visual_only,
        "visual_mode": visual_mode,
        "needs_visual_output": visual_mode == "required",
        "actions": actions
    }


print("Planner agentico temporal-aware disponibile.")

# ==================================================================
# Original notebook cell 200 | 10_agent_orchestration
# ==================================================================
# ============================================================
# 15.3 AGENT TOOL EXECUTOR - MULTI-YEAR
# ============================================================

STRONG_VISUAL_CHUNK_TYPES = {
    "conto_economico",
    "stato_patrimoniale",
    "prospetti_contabili",
    "rendiconto_finanziario",
    "risultato_esercizio",
    "riserve_tecniche",
    "premi",
    "sinistri",
    "investimenti_titoli",
    "elenco_titoli_immobili",
    "nota_stato_patrimoniale_conto_economico"
}


def get_text_pages_for_executor(text_result):
    """Estrae le coppie year-page recuperate dal RAG testuale mantenendo l'ordine."""
    if text_result is None:
        return []

    pages = []

    for doc in text_result.get("retrieved_docs", []):
        if not isinstance(doc, dict) or doc.get("year") is None or doc.get("page") is None:
            continue

        try:
            pages.append((int(doc["year"]), int(doc["page"])))
        except Exception:
            pass

    return list(dict.fromkeys(pages))


def page_has_detected_crop(year, page):
    """Verifica se esiste almeno un crop tabellare per la coppia year-page."""
    if "df_table_map" not in globals() or df_table_map is None or len(df_table_map) == 0:
        return False

    try:
        return (
            (df_table_map["year"].astype(int) == int(year))
            & (df_table_map["page"].astype(int) == int(page))
        ).any()
    except Exception:
        return False


def is_strong_visual_evidence(doc):
    """Verifica se un'evidenza testuale suggerisce l'utilità del ramo visuale."""
    if not isinstance(doc, dict):
        return False

    year = doc.get("year")
    page = doc.get("page")

    if year is not None and page is not None and page_has_detected_crop(year, page):
        return True

    chunk_type = str(doc.get("chunk_type", ""))
    is_table_like = bool(doc.get("is_table_like", False))

    return is_table_like and chunk_type in STRONG_VISUAL_CHUNK_TYPES


def should_use_description_rag(plan, text_result, top_n=4):
    """
    Decide se interrogare la Description KB.
    Il ramo visuale è sempre usato se richiesto esplicitamente;
    negli altri casi dipende dalle evidenze recuperate.
    """
    visual_mode = plan.get("visual_mode", "none")

    if visual_mode == "required":
        return True

    # Per le domande contabili strutturate attiviamo un secondo canale
    # anche quando l'OCR testuale appare sufficiente: il Text RAG
    # potrebbe aver selezionato una sottovoce e non il prospetto completo.
    if plan.get("structured_accounting", False):
        return True

    if visual_mode == "none":
        return False

    if text_result is None:
        return True

    docs = text_result.get("retrieved_docs", [])

    if not docs:
        return True

    if not any(is_strong_visual_evidence(doc) for doc in docs[:top_n]):
        return False

    primary_intent = plan.get("primary_intent", "lookup")
    query_features = plan.get("query_features", {})

    if primary_intent in {"list", "summary", "comparison"}:
        return True

    if primary_intent == "lookup":
        return bool(
            query_features.get("asks_number", False)
            or query_features.get("asks_percentage", False)
        )

    return False


def agent_tool_executor(plan, candidate_k_text=300, k_descriptions=10):
    """
    Esegue il retrieval testuale e attiva il retrieval visuale
    solo quando richiesto dal planner o supportato dalle evidenze.
    """
    query = plan["query"]
    target_years = plan.get("target_years")
    execution_results = {}

    # [FIX-2] stesso ambito temporale del planner anche per il testo
    text_result = LANGCHAIN_TOOL_REGISTRY["text_rag"].invoke({
        "query": query,
        "candidate_k_text": candidate_k_text,
        "target_years": target_years
    })

    execution_results["text_rag"] = text_result

    use_description = should_use_description_rag(
        plan=plan,
        text_result=text_result
    )

    plan["use_description_rag"] = use_description
    plan["needs_visual_output"] = use_description

    if use_description:
        description_result = LANGCHAIN_TOOL_REGISTRY["description_rag"].invoke({
            "query": query,
            "k_descriptions": k_descriptions,
            "target_years": target_years
        })

        execution_results["description_rag"] = description_result

        if "description_rag" not in plan["actions"]:
            plan["actions"].append("description_rag")

    execution_results["text_pages"] = get_text_pages_for_executor(text_result)
    execution_results["used_description_rag"] = use_description
    execution_results["target_years"] = target_years

    return execution_results


print("Esecutore dei tool multi-year disponibile.")

# ==================================================================
# Original notebook cell 202 | 10_agent_orchestration
# ==================================================================
# ============================================================
# 15.4 LLM SEMANTIC VISUAL PAGE RESOLVER - MULTI-YEAR
# ============================================================

def select_visual_description_page(
    query,
    text_result,
    description_result,
    visual_mode="optional",
    max_candidates=10,
    max_description_chars=1100,
    max_text_docs=4,
    max_text_chars=700,
    max_new_tokens=70
):
    """
    Seleziona semanticamente la coppia year-page visuale più pertinente
    tra quelle già recuperate dalla Description KB.
    """

    if description_result is None:
        return None

    description_docs = description_result.get("retrieved_docs", []) or []

    description_docs = [
        doc for doc in description_docs
        if isinstance(doc, dict)
        and doc.get("year") is not None
        and doc.get("page") is not None
    ][:max_candidates]

    if not description_docs:
        return None

    # --------------------------------------------------------
    # PAGINE TESTUALI
    # --------------------------------------------------------

    text_docs = (
        text_result.get("retrieved_docs", [])
        if text_result is not None
        else []
    )

    text_pages = set()

    for doc in text_docs:
        if (
            not isinstance(doc, dict)
            or doc.get("year") is None
            or doc.get("page") is None
        ):
            continue

        try:
            text_pages.add((int(doc["year"]), int(doc["page"])))
        except Exception:
            pass

    # --------------------------------------------------------
    # CASO SEMPLICE: UN SOLO CANDIDATO
    # --------------------------------------------------------

    if len(description_docs) == 1:
        selected = description_docs[0].copy()
        year = int(selected["year"])
        page = int(selected["page"])
        key = (year, page)

        selected.update({
            "year": year,
            "page": page,
            "visual_mode": visual_mode,
            "page_selection_reason": "single_visual_candidate",
            "cross_modal_support": key in text_pages,
            "resolver_candidate_pages": [key],
            "resolver_visual_rank": 1,
            "resolver_raw_answer": None,
            "resolver_error": None
        })

        return selected

    # --------------------------------------------------------
    # COSTRUZIONE CANDIDATI VISUALI
    # --------------------------------------------------------

    candidate_blocks = []
    candidate_keys = []
    key_to_doc = {}
    key_to_rank = {}

    for rank, doc in enumerate(description_docs, start=1):
        try:
            year = int(doc["year"])
            page = int(doc["page"])
        except Exception:
            continue

        key = (year, page)

        if key in key_to_doc:
            continue

        description = str(doc.get("visual_description", "")).strip()
        description = description[:max_description_chars]

        candidate_keys.append(key)
        key_to_doc[key] = doc
        key_to_rank[key] = rank

        candidate_blocks.append(
            f"CANDIDATO {rank}\n"
            f"ANNO: {year}\n"
            f"PAGINA: {page}\n"
            f"DESCRIZIONE VISUALE:\n{description}"
        )

    if not candidate_keys:
        return None

    # --------------------------------------------------------
    # CONTESTO TESTUALE SECONDARIO
    # --------------------------------------------------------

    text_blocks = []
    is_structured = detect_structured_accounting_request(query)

    # Le pagine testuali OCR possono contenere sottovoci fuorvianti.
    # Per la selezione di un allegato/prospetto preferiamo le
    # descrizioni visuali; per le altre query resta il supporto text.
    if is_structured:
        max_text_docs = 0

    for doc in text_docs[:max_text_docs]:
        if not isinstance(doc, dict):
            continue

        try:
            year = int(doc["year"])
            page = int(doc["page"])
        except Exception:
            continue

        text = str(doc.get("text", "")).strip()[:max_text_chars]

        if not text:
            continue

        text_blocks.append(
            f"ANNO TESTUALE: {year}\n"
            f"PAGINA TESTUALE: {page}\n"
            f"{text}"
        )

    visual_context = "\n\n".join(candidate_blocks)

    if text_blocks:
        text_context = "\n\n".join(text_blocks)
    else:
        text_context = "Nessuna evidenza testuale aggiuntiva disponibile."

    # --------------------------------------------------------
    # PROMPT DEL SEMANTIC RESOLVER
    # --------------------------------------------------------

    prompt = f"""
Sei il semantic evidence resolver di un sistema RAG
per documenti finanziari e assicurativi.

Il retrieval visuale ha già selezionato un insieme ristretto
di pagine candidate provenienti da uno o più bilanci annuali.

Il tuo compito NON è cercare nuove pagine.
Devi scegliere esclusivamente quale coppia ANNO-PAGINA
contiene l'evidenza visuale più pertinente e specifica
rispetto alla query dell'utente.

QUERY:
{query}

MODALITÀ VISUALE:
{visual_mode}

PAGINE VISUALI CANDIDATE:
{visual_context}

EVIDENZE TESTUALI DI SUPPORTO:
{text_context}

CRITERI DI SELEZIONE:

1. Rispetta tutti i vincoli semantici essenziali della query:
   oggetto, area, gestione, tipologia di informazione,
   livello di dettaglio e periodo richiesto.

2. L'anno è un vincolo obbligatorio quando specificato nella query.

3. Mantieni distinte grandezze e concetti contabilmente
   o semanticamente differenti.

4. Preferisci la fonte più specifica e direttamente pertinente.

5. Le evidenze testuali sono solo supporto secondario.

6. Il ranking del retrieval visuale è solo criterio di spareggio.

7. Non puoi scegliere coppie anno-pagina non presenti
   tra i candidati forniti.

Restituisci esclusivamente:

<year>ANNO</year><page>NUMERO_PAGINA</page>
""".strip()

    if is_structured:
        # RIPRODUZIONE ESATTA del prompt e dei blocchi dei candidati
        # del test isolato TESI_TEST_RESOLVER_PORTATA_CONTABILE.py.
        # Il formato di presentazione condiziona le decisioni del LLM.
        blocchi_testati = []
        for n, key in enumerate(candidate_keys, 1):
            d = key_to_doc[key]
            descr = str(d.get("visual_description", "")).strip()[:1100]
            blocchi_testati.append(
                f"CANDIDATO {n} | ANNO {key[0]} | PAGINA {key[1]}\n{descr}"
            )

        prompt = f"""Sei il resolver di evidenze per bilanci assicurativi.
Devi scegliere ESCLUSIVAMENTE una pagina candidata.

QUERY: {query}

CANDIDATI:
{chr(10).join(blocchi_testati)}

REGOLE, IN ORDINE DI IMPORTANZA:
1. Rispetta l'anno, l'oggetto contabile e gli eventuali numeri di allegato o di voce.
2. Determina la PORTATA richiesta: prospetto completo, totale, gestione specifica,
   fondo specifico oppure singola sottovoce.
3. Se la query richiede il prospetto o l'allegato generale e NON specifica un fondo,
   una gestione o una sottovoce, preferisci la fonte che copre l'intero ambito;
   non scegliere il dettaglio di un singolo fondo o ramo solo perché è più specifico.
4. Se la query specifica invece un fondo o una gestione, preferisci quel dettaglio,
   non il totale generale.
5. Tra fonti allo stesso livello, preferisci la corrispondenza esatta del titolo e
   dell'allegato; usa l'ordine del retrieval solo come spareggio.
6. Non inventare pagine e non estrarre importi: il compito è scegliere una fonte.

Restituisci solo: <year>ANNO</year><page>PAGINA</page>
"""

    # --------------------------------------------------------
    # QWEN
    # --------------------------------------------------------

    messages = [{
        "role": "user",
        "content": [{
            "type": "text",
            "text": prompt
        }]
    }]

    inputs = (
        qwen_processor
        .apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False
        )
        .to(qwen_model.device)
    )

    resolver_error = None

    try:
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

        raw_answer = qwen_processor.decode(
            generated_tokens,
            skip_special_tokens=True
        ).strip()

    except Exception as e:
        raw_answer = ""
        resolver_error = f"{type(e).__name__}: {e}"

    # --------------------------------------------------------
    # PARSING VINCOLATO YEAR-PAGE
    # --------------------------------------------------------

    selected_key = None

    match = re.search(
        r"<year>\s*(?:ANNO\s*)?(\d{4})\s*</year>\s*"
        r"<page>\s*(?:PAGINA\s*)?(\d+)\s*</page>",
        raw_answer,
        flags=re.IGNORECASE
    )

    if match:
        candidate = (int(match.group(1)), int(match.group(2)))

        if candidate in candidate_keys:
            selected_key = candidate

        # [FIX-10] risposta nel formato "PAGINA n"/"CANDIDATO n": n e'
        # l'indice del candidato, non il numero di pagina
        elif (
            re.search(r"<page>\s*(?:PAGINA|CANDIDATO)\s*\d+", raw_answer, flags=re.IGNORECASE)
            and 1 <= candidate[1] <= len(candidate_keys)
        ):
            rank_to_key = {rank: key for key, rank in key_to_rank.items()}
            selected_key = rank_to_key.get(candidate[1], candidate_keys[candidate[1] - 1])

        # [FIX-10] pagina non candidata ma adiacente a un candidato dello
        # stesso anno (es. titolo di sezione e tabella alla pagina dopo)
        else:
            nearby = [
                key for key in candidate_keys
                if key[0] == candidate[0] and abs(key[1] - candidate[1]) <= 3
            ]
            if nearby:
                selected_key = min(nearby, key=lambda key: (abs(key[1] - candidate[1]), key_to_rank[key]))

    # Fail-safe: top-1 Visual RAG
    if selected_key is None:
        selected_key = candidate_keys[0]
        selection_reason = "visual_top1_fallback"
    else:
        selection_reason = "llm_semantic_reranking"

    # --------------------------------------------------------
    # OUTPUT
    # --------------------------------------------------------

    selected = key_to_doc[selected_key].copy()
    year, page = selected_key

    selected.update({
        "year": year,
        "page": page,
        "visual_mode": visual_mode,
        "page_selection_reason": selection_reason,
        "cross_modal_support": selected_key in text_pages,
        "resolver_candidate_pages": candidate_keys,
        "resolver_visual_rank": int(key_to_rank[selected_key]),
        "resolver_raw_answer": raw_answer,
        "resolver_error": resolver_error
    })

    return selected


print("LLM Semantic Visual Page Resolver multi-year disponibile.")

# ==================================================================
# Original notebook cell 203 | 10_agent_orchestration
# ==================================================================

# ============================================================
# TESI | A-VISUAL + B-RESOLVER
# PATCH COMPLETA, REVERSIBILE E RIESEGUIBILE
#
# Eseguire DOPO la definizione originale di:
# select_visual_description_page()
#
# Non modifica FAISS, KB, OCR o Text RAG.
# ============================================================

import re
import unicodedata

ENABLE_VISUAL_SCOPE_RERANKING = True
ENABLE_VISUAL_RESOLVER_VALIDATION = True


# ============================================================
# 1. NORMALIZZAZIONE E LETTURA DESCRIZIONI
# ============================================================

def _vr_normalize(value):
    value = unicodedata.normalize(
        "NFKD", str(value or "")
    )
    value = "".join(
        ch for ch in value
        if not unicodedata.combining(ch)
    )
    return re.sub(r"\s+", " ", value.lower()).strip()


def _vr_title(doc):
    raw = str(doc.get("visual_description", "") or "")

    match = re.search(
        r"\bTITLE\s*:\s*(.*?)"
        r"(?=\b(?:UNIT|PERIODS|DESCRIPTION|HAS_TABLE|"
        r"HAS_CHART|VISUAL_TYPE)\s*:|\Z)",
        raw,
        flags=re.IGNORECASE | re.DOTALL
    )

    return _vr_normalize(
        match.group(1) if match else raw[:250]
    )


def _vr_gestione(s):
    vita = bool(re.search(r"\bvita\b", s))
    danni = bool(re.search(r"\bdanni\b", s))

    if vita and danni:
        return "mista"

    if vita:
        return "vita"

    if danni:
        return "danni"

    return "non_specificata"


def _vr_lato(s):
    # Voce G/H ha questo significato solo per
    # RATEI E RISCONTI, non per tutte le voci di bilancio.

    if re.search(r"\bratei\s+e\s+risconti\b", s):

        if re.search(r"\bvoce\s+g\b", s):
            return "attivo"

        if re.search(r"\bvoce\s+h\b", s):
            return "passivo"

    attivo = bool(re.search(r"\battiv[oi]\b", s))
    passivo = bool(re.search(r"\bpassiv[oi]\b", s))

    if attivo and not passivo:
        return "attivo"

    if passivo and not attivo:
        return "passivo"

    return "non_specificato"


# ============================================================
# 2. INTERPRETAZIONE DELLA DOMANDA
# ============================================================

def _vr_query_info(query):

    q = _vr_normalize(query)

    if "ratei" in q and "riscont" in q:
        tema = "ratei"

    elif re.search(
        r"\briserv\w*\s+tecnic\w*\b", q
    ):
        tema = "riserve"

    elif (
        re.search(r"\bcont[oi]\s+tecnic\w*\b", q)
        or (
            "conto economico" in q
            and _vr_gestione(q) in ("vita", "danni")
        )
    ):
        tema = "conto_tecnico"

    elif "patrimonio netto" in q:
        tema = "patrimonio_netto"

    else:
        tema = "altro"

    # Patrimonio netto non significa totale passivo.
    # Non interpretiamo quella domanda come una richiesta
    # generica sul lato passivo.

    if tema == "patrimonio_netto":
        lato = "non_specificato"
    else:
        lato = _vr_lato(q)

    gestione = _vr_gestione(q)

    sintesi_richiesta = bool(
        re.search(
            r"\b(sintesi|riepilogo|raccordo|"
            r"riclassificat\w*)\b",
            q
        )
    )

    anni = set(
        int(x)
        for x in re.findall(
            r"\b(?:19|20)\d{2}\b", q
        )
    )

    return {
        "tema": tema,
        "lato": lato,
        "gestione": gestione,
        "sintesi_richiesta": sintesi_richiesta,
        "anni": anni
    }


# ============================================================
# 3. A VISUALE: VALUTAZIONE DELLE CANDIDATE
# ============================================================

def _vr_score(query_info, doc, text_pages):

    title = _vr_title(doc)

    full = _vr_normalize(
        doc.get("visual_description", "")
    )

    reasons = []
    score = 0.0
    conflict = False

    # --------------------------------------------------------
    # VINCOLO ANNO
    # --------------------------------------------------------

    years = query_info["anni"]

    if len(years) == 1:
        if int(doc["year"]) not in years:
            return (
                -100.0,
                True,
                ["anno_incompatibile"]
            )

    # --------------------------------------------------------
    # GESTIONE VITA / DANNI
    # --------------------------------------------------------

    gestione = _vr_gestione(title)

    if gestione == "non_specificata":
        gestione = _vr_gestione(full)

    qgest = query_info["gestione"]

    if qgest in ("vita", "danni"):

        if (
            gestione in ("vita", "danni")
            and gestione != qgest
        ):
            conflict = True
            reasons.append("gestione_opposta")

        elif gestione == qgest:
            score += 0.8
            reasons.append("gestione_coerente")

        elif gestione == "mista":
            score += 0.15

    # --------------------------------------------------------
    # ATTIVO / PASSIVO
    # --------------------------------------------------------

    lato = _vr_lato(title)
    qlato = query_info["lato"]

    if qlato in ("attivo", "passivo"):

        if (
            lato in ("attivo", "passivo")
            and lato != qlato
        ):
            conflict = True
            reasons.append("lato_opposto")

        elif lato == qlato:
            score += 0.65
            reasons.append("lato_coerente")

    # --------------------------------------------------------
    # PERTINENZA DEL TIPO DI PROSPETTO
    # --------------------------------------------------------

    tema = query_info["tema"]

    if tema == "ratei":

        if "ratei" in title and "riscont" in title:
            score += 2.4
            reasons.append("titolo_ratei")

        elif "ratei" in full and "riscont" in full:
            score += 0.2

        if "stato patrimoniale" in title:
            score -= 0.5

    elif tema == "conto_tecnico":

        titolo_conto = (
            re.search(
                r"\bconto\s+(?:tecnico|economico)\b",
                title
            )
            or re.search(
                r"\bconti\s+tecnici\b",
                title
            )
        )

        if titolo_conto:
            score += 2.1
            reasons.append("titolo_conto")

        elif re.search(
            r"\bconto\s+(?:tecnico|economico)\b",
            full
        ):
            score += 0.2

        # Se si richiede il prospetto originale,
        # non privilegiare sintesi, raccordi o riclassificati.

        if not query_info["sintesi_richiesta"]:

            if re.search(
                r"\b(sintesi|riepilogo|raccordo|"
                r"riclassificat\w*)\b",
                title
            ):
                score -= 2.2
                reasons.append("prospetto_derivato")

    elif tema == "riserve":

        if re.search(r"\briserv\w*\b", title):
            score += 2.4
            reasons.append("titolo_riserve")

        elif re.search(r"\briserv\w*\b", full):
            score += 0.35

        if re.search(
            r"\bcont[oi]\s+tecnic\w*\b",
            title
        ):
            score -= 1.4
            reasons.append("conto_tecnico_non_riserve")

        if (
            not query_info["sintesi_richiesta"]
            and "sintesi" in title
        ):
            score -= 0.6

    elif tema == "patrimonio_netto":

        if "patrimonio netto" in title:
            score += 1.1

        elif "patrimonio netto" in full:
            score += 0.2

        # "Passivo e patrimonio netto" e'
        # un'intestazione corretta: non penalizzarla.

    # --------------------------------------------------------
    # SUPPORTO TESTUALE DEBOLE
    # --------------------------------------------------------

    key = (
        int(doc["year"]),
        int(doc["page"])
    )

    if key in text_pages:
        score += 0.15

    return score, conflict, reasons


# ============================================================
# 4. SALVATAGGIO DEL RESOLVER ORIGINALE
# ============================================================

# Salva la funzione originale una sola volta.
# La cella puo' essere rieseguita senza creare wrapper annidati.

if "_select_visual_description_page_original_AB" not in globals():

    _select_visual_description_page_original_AB = (
        select_visual_description_page
    )


# ============================================================
# 5. B RESOLVER: SELEZIONE + VALIDAZIONE
# ============================================================

def select_visual_description_page(
    query,
    text_result,
    description_result,
    visual_mode="optional",
    max_candidates=10,
    max_description_chars=1100,
    max_text_docs=4,
    max_text_chars=700,
    max_new_tokens=70
):
    """
    A Visuale:
        riordina le candidate secondo la coerenza contabile.

    B Resolver:
        valida ed eventualmente corregge la scelta di Qwen.
    """

    if not description_result:
        return None

    # --------------------------------------------------------
    # CANDIDATE DEL DESCRIPTION RAG
    # --------------------------------------------------------

    original_docs = [
        d
        for d in (
            description_result.get("retrieved_docs") or []
        )
        if (
            isinstance(d, dict)
            and d.get("year") is not None
            and d.get("page") is not None
        )
    ][:max_candidates]

    if not original_docs:
        return None

    # --------------------------------------------------------
    # PAGINE RECUPERATE DAL TEXT RAG
    # --------------------------------------------------------

    text_docs = (
        (text_result or {}).get("retrieved_docs") or []
    )

    text_pages = set()

    for d in text_docs:

        try:
            text_pages.add((
                int(d["year"]),
                int(d["page"])
            ))

        except (ValueError, TypeError, KeyError):
            pass

    # --------------------------------------------------------
    # ANALISI DELLA DOMANDA
    # --------------------------------------------------------

    qi = _vr_query_info(query)

    has_explicit_scope = (
        qi["tema"] != "altro"
        or qi["gestione"] != "non_specificata"
        or qi["lato"] != "non_specificato"
    )

    # --------------------------------------------------------
    # VALUTAZIONE DELLE CANDIDATE
    # --------------------------------------------------------

    evaluated = []

    for old_rank, doc in enumerate(
        original_docs, 1
    ):

        try:
            key = (
                int(doc["year"]),
                int(doc["page"])
            )

            s, conflict, why = _vr_score(
                qi,
                doc,
                text_pages
            )

        except (ValueError, TypeError, KeyError):
            continue

        evaluated.append({
            "key": key,
            "doc": doc,
            "score": s,
            "conflict": conflict,
            "why": why,
            "old_rank": old_rank
        })

    if not evaluated:
        return None

    # --------------------------------------------------------
    # COMPATIBILITA'
    # --------------------------------------------------------

    compatible = [
        x for x in evaluated
        if not x["conflict"]
    ]

    if not compatible:

        if (
            ENABLE_VISUAL_RESOLVER_VALIDATION
            and has_explicit_scope
        ):
            return None

        compatible = evaluated

    # --------------------------------------------------------
    # A: RIORDINO VISUALE
    # --------------------------------------------------------

    if (
        ENABLE_VISUAL_SCOPE_RERANKING
        and has_explicit_scope
    ):

        ordered = sorted(
            compatible,
            key=lambda x: (
                -x["score"],
                x["old_rank"]
            )
        )

    else:
        ordered = evaluated

    desc_for_llm = dict(description_result)

    desc_for_llm["retrieved_docs"] = [
        x["doc"] for x in ordered
    ]

    # --------------------------------------------------------
    # RESOLVER ORIGINALE QWEN
    # --------------------------------------------------------

    selected = (
        _select_visual_description_page_original_AB(
            query=query,
            text_result=text_result,
            description_result=desc_for_llm,
            visual_mode=visual_mode,
            max_candidates=max_candidates,
            max_description_chars=max_description_chars,
            max_text_docs=max_text_docs,
            max_text_chars=max_text_chars,
            max_new_tokens=max_new_tokens
        )
    )

    if selected is None:
        return None

    # --------------------------------------------------------
    # RISULTATO DEL RESOLVER
    # --------------------------------------------------------

    chosen_key = (
        int(selected["year"]),
        int(selected["page"])
    )

    by_key = {
        x["key"]: x
        for x in evaluated
    }

    chosen = by_key.get(chosen_key)

    if chosen is None:
        return None

    original_selection = chosen_key
    original_resolver_result = selected.copy()

    correction_reason = None

    # --------------------------------------------------------
    # B: CONTROLLO FINALE
    # --------------------------------------------------------

    if ENABLE_VISUAL_RESOLVER_VALIDATION:

        valid_pool = compatible

        best = sorted(
            valid_pool,
            key=lambda x: (
                -x["score"],
                x["old_rank"]
            )
        )[0]

        # Controlla che l'output di Qwen indichi
        # davvero una coppia anno-pagina candidata.

        raw = str(
            selected.get("resolver_raw_answer") or ""
        )

        match = re.search(
            r"<year>\s*(?:ANNO\s*)?(\d{4})\s*</year>"
            r"\s*<page>\s*(?:PAGINA\s*)?(\d+)\s*</page>",
            raw,
            flags=re.IGNORECASE
        )

        pagina_llm_valida = (
            match is not None
            and (
                int(match.group(1)),
                int(match.group(2))
            ) in by_key
        )

        # Non accettiamo automaticamente una pagina
        # solo perche' vicina (+/- 3) alla scelta del LLM.

        if (
            has_explicit_scope
            and len(original_docs) > 1
            and raw
            and not pagina_llm_valida
        ):

            if best["score"] < 1.5:
                return None

            chosen = best
            correction_reason = "invalid_llm_page"

        # Correzione di incompatibilita' contabili certe.

        elif chosen["conflict"] and compatible:

            chosen = best
            correction_reason = "incompatible_scope"

        # Correzione solo se un titolo/prospetto alternativo
        # e' nettamente piu' pertinente.

        elif (
            best["key"] != chosen["key"]
            and best["score"] >= 2.0
            and (
                best["score"] - chosen["score"]
            ) >= 1.5
        ):

            chosen = best
            correction_reason = (
                "more_specific_document_title"
            )

    # --------------------------------------------------------
    # EVENTUALE SOSTITUZIONE DELLA PAGINA
    # --------------------------------------------------------

    if chosen["key"] != chosen_key:

        selected = chosen["doc"].copy()

        selected.update({
            "year": chosen["key"][0],
            "page": chosen["key"][1],

            "visual_mode": visual_mode,

            "resolver_raw_answer": (
                original_resolver_result.get(
                    "resolver_raw_answer"
                )
            ),

            "resolver_error": (
                original_resolver_result.get(
                    "resolver_error"
                )
            ),

            "resolver_candidate_pages": [
                x["key"] for x in ordered
            ],

            "resolver_visual_rank": next(
                (
                    i
                    for i, x in enumerate(ordered, 1)
                    if x["key"] == chosen["key"]
                ),
                None
            ),

            "cross_modal_support": (
                chosen["key"] in text_pages
            ),

            "page_selection_reason": (
                "visual_AB_" + str(correction_reason)
            )
        })

    # --------------------------------------------------------
    # METADATI DIAGNOSTICI
    # --------------------------------------------------------

    selected["visual_AB_original_choice"] = (
        original_selection
    )

    selected["visual_AB_changed"] = (
        chosen["key"] != original_selection
    )

    selected["visual_AB_score"] = round(
        chosen["score"], 3
    )

    selected["visual_AB_reasons"] = chosen["why"]

    selected["visual_AB_original_rank"] = (
        chosen["old_rank"]
    )

    return selected


# ============================================================
# 6. CONTROLLO INSTALLAZIONE
# ============================================================

print("=" * 60)
print("PATCH A+B INSTALLATA")
print("=" * 60)

print(
    "A visuale:",
    ENABLE_VISUAL_SCOPE_RERANKING
)

print(
    "B resolver:",
    ENABLE_VISUAL_RESOLVER_VALIDATION
)

print(
    "Originale salvato:",
    "_select_visual_description_page_original_AB"
    in globals()
)

print(
    "Nuovo resolver attivo:",
    "_vr_score"
    in select_visual_description_page.__code__.co_names
)

print("=" * 60)


# ==================================================================
# Original notebook cell 204 | 10_agent_orchestration
# ==================================================================

# ============================================================
# TESI | A+B - DISTINZIONE FONTI CONTABILI / REVISIONE
# Correzione generale del Test 45
#
# Eseguire DOPO la patch A+B già installata.
# Non modifica KB, FAISS, OCR o resolver originale.
# Rieeseguibile senza accumulare penalizzazioni.
# ============================================================

import re

# Salviamo le funzioni A+B prima di estenderle.
if "_vr_query_info_pre_source_type" not in globals():
    _vr_query_info_pre_source_type = _vr_query_info

if "_vr_score_pre_source_type" not in globals():
    _vr_score_pre_source_type = _vr_score


def _vr_query_info(query):
    info = _vr_query_info_pre_source_type(query)
    q = _vr_normalize(query)

    # Richiesta esplicita sulle attività di revisione.
    info["audit_richiesto"] = bool(
        re.search(
            r"\b(revisione|revisore|revisori|"
            r"kpmg|audit|giudizio di revisione|"
            r"procedure di revisione)\b",
            q
        )
    )

    # Richiesta di dati o prospetti contabili.
    info["dettaglio_contabile_richiesto"] = bool(
        re.search(
            r"\b(dettagli\w*|mostr\w*|prospett\w*|"
            r"tabell\w*|composizion\w*|variazion\w*|"
            r"moviment\w*|ammont\w*|import\w*|"
            r"total\w*|quant\w*)\b",
            q
        )
    )

    return info


def _vr_score(query_info, doc, text_pages):

    score, conflict, reasons = (
        _vr_score_pre_source_type(
            query_info, doc, text_pages
        )
    )

    title = _vr_title(doc)

    # Una relazione del revisore non è un prospetto
    # contabile, anche quando contiene tabelle.
    fonte_revisione = bool(
        re.search(
            r"(relazione (?:della |di )?"
            r"(?:societa di revisione|revisore)|"
            r"relazione di revisione|"
            r"independent auditor|"
            r"independent audit report)",
            title
        )
    )

    if fonte_revisione:

        if query_info.get("audit_richiesto", False):
            # Se la domanda riguarda il revisore,
            # la fonte è direttamente pertinente.
            score += 1.0
            reasons.append("revisione_richiesta")

        elif (
            query_info.get(
                "dettaglio_contabile_richiesto", False
            )
            and query_info["tema"] != "altro"
        ):
            # Se viene richiesto un dato o un prospetto,
            # preferiamo le fonti contabili primarie.
            score -= 2.0
            reasons.append(
                "relazione_revisione_non_prospetto"
            )

    return score, conflict, reasons


print("Distinzione fonti contabili/revisione attiva.")


# ==================================================================
# Original notebook cell 206 | 10_agent_orchestration
# ==================================================================
def get_expected_table_count(year, page):
    """Recupera il numero di tabelle inferito dalla descrizione visuale."""
    rows = df_description_table_counts[
        (df_description_table_counts["year"].astype(int) == int(year))
        & (df_description_table_counts["page"].astype(int) == int(page))
    ]

    if len(rows) == 0:
        return None

    row = rows.iloc[0]

    if row["status"] != "resolved" or pd.isna(row["table_count"]):
        return None

    return int(row["table_count"])


def select_table_from_resolver(query, visual_description, resolver_result):
    """Seleziona semanticamente una tabella quando sono disponibili più crop."""
    tables = resolver_result.get("tables", [])

    if len(tables) <= 1:
        return tables[0] if len(tables) == 1 else None

    table_descriptions = extract_individual_table_descriptions(visual_description)

    if not table_descriptions:
        return None

    ranking = rank_table_descriptions(
        query=query,
        table_descriptions=table_descriptions
    )

    if not ranking:
        return None

    selected_number = int(ranking[0]["table_number"])
    table_by_number = {
        int(table["table_number_on_page"]): table
        for table in tables
    }

    selected_table = table_by_number.get(selected_number)

    if selected_table is None:
        return None

    selected_table = selected_table.copy()
    selected_table["table_selection_score"] = float(ranking[0]["table_score"])
    selected_table["table_description"] = ranking[0]["description"]

    return selected_table


def build_visual_evidence(query, text_result, description_result, visual_mode="optional", zoom=3):
    selected_description = select_visual_description_page(
        query=query,
        text_result=text_result,
        description_result=description_result,
        visual_mode=visual_mode
    )

    if selected_description is None:
        return None

    year = int(selected_description["year"])
    page = int(selected_description["page"])
    pdf_path = PDF_BY_YEAR[year]

    visual_description = str(selected_description.get("visual_description", ""))
    expected_table_count = get_expected_table_count(year, page)

    resolver_result = resolve_visual_page(
        pdf_path=pdf_path,
        year=year,
        page_number=page,
        expected_table_count=expected_table_count,
        zoom=zoom
    )

    mode = resolver_result["mode"]

    if mode.startswith("full_page"):
        return {
            "year": year,
            "page": page,
            "visual_mode": visual_mode,
            "visual_type": "page",
            "visual_path": resolver_result["display_path"],
            "resolver_mode": mode,
            "expected_tables": expected_table_count,
            "selected_description": selected_description,
            "page_selection_reason": selected_description.get("page_selection_reason"),
            "cross_modal_support": selected_description.get("cross_modal_support", False),
            "selected_table": None
        }

    if mode == "single_crop":
        return {
            "year": year,
            "page": page,
            "visual_mode": visual_mode,
            "visual_type": "crop",
            "visual_path": resolver_result["display_path"],
            "resolver_mode": mode,
            "expected_tables": expected_table_count,
            "selected_description": selected_description,
            "page_selection_reason": selected_description.get("page_selection_reason"),
            "cross_modal_support": selected_description.get("cross_modal_support", False),
            "selected_table": resolver_result["tables"][0] if resolver_result["tables"] else None
        }

    selected_table = select_table_from_resolver(
        query=query,
        visual_description=visual_description,
        resolver_result=resolver_result
    )

    if selected_table is not None and selected_table.get("crop_path") is not None:
        return {
            "year": year,
            "page": page,
            "visual_mode": visual_mode,
            "visual_type": "crop",
            "visual_path": selected_table["crop_path"],
            "resolver_mode": mode,
            "expected_tables": expected_table_count,
            "selected_description": selected_description,
            "page_selection_reason": selected_description.get("page_selection_reason"),
            "cross_modal_support": selected_description.get("cross_modal_support", False),
            "selected_table": selected_table
        }

    full_page_path = save_full_page_evidence(
        pdf_path=pdf_path,
        year=year,
        page_number=page,
        output_dir=CONSERVATIVE_VISUAL_DIR,
        zoom=zoom
    )

    return {
        "year": year,
        "page": page,
        "visual_mode": visual_mode,
        "visual_type": "page",
        "visual_path": full_page_path,
        "resolver_mode": "full_page_table_selection_fallback",
        "expected_tables": expected_table_count,
        "selected_description": selected_description,
        "page_selection_reason": selected_description.get("page_selection_reason"),
        "cross_modal_support": selected_description.get("cross_modal_support", False),
        "selected_table": None
    }


print("Costruzione dell'evidenza visuale multi-year disponibile.")

# ==================================================================
# Original notebook cell 208 | 10_agent_orchestration
# ==================================================================
def get_visual_evidence_from_execution(query, execution_results, zoom=3):
    """Traduce l'output dell'executor nella fonte visuale finale."""
    if not isinstance(execution_results, dict):
        raise TypeError("execution_results deve essere un dizionario.")

    description_result = execution_results.get("description_rag")
    used_description_rag = execution_results.get("used_description_rag")

    if used_description_rag is None:
        used_description_rag = description_result is not None

    if not used_description_rag or description_result is None:
        return None

    visual_mode = execution_results.get("visual_mode")

    if visual_mode not in {"required", "optional"}:
        visual_mode = (
            "required"
            if detect_explicit_visual_request(query)
            else "optional"
        )

    target_years = execution_results.get("target_years") or []
    target_years = [int(year) for year in target_years]

    # --------------------------------------------------------
    # SINGOLO ANNO / CASO STANDARD
    # --------------------------------------------------------

    if len(target_years) <= 1:
        evidence = build_visual_evidence(
            query=query,
            text_result=execution_results.get("text_rag"),
            description_result=description_result,
            visual_mode=visual_mode,
            zoom=zoom
        )

        # [FIX-8] per le domande testuali (visuale facoltativo) l'immagine
        # si mostra solo se corrisponde a una fonte testuale utilizzata.
        if (
            visual_mode == "optional"
            and isinstance(evidence, dict)
            and not evidence.get("cross_modal_support", False)
        ):
            return None

        return evidence

    # --------------------------------------------------------
    # COMPARISON: prova prima una singola pagina
    # che contenga tutti gli anni richiesti
    # --------------------------------------------------------

    comparison_docs = []

    for doc in description_result.get("retrieved_docs", []):
        description = str(doc.get("visual_description", ""))
        contains_all_years = all(str(year) in description for year in target_years)

        if contains_all_years:
            comparison_docs.append(doc)

    if comparison_docs:
        single_page_result = {
            **description_result,
            "retrieved_docs": comparison_docs
        }

        evidence = build_visual_evidence(
            query=query,
            text_result=execution_results.get("text_rag"),
            description_result=single_page_result,
            visual_mode=visual_mode,
            zoom=zoom
        )

        if evidence is not None:
            evidence["comparison_visual_strategy"] = "single_page_all_years"
            return evidence

    # --------------------------------------------------------
    # FALLBACK: una evidenza visuale per ciascun anno
    # --------------------------------------------------------

    visual_evidence = []
    text_result = execution_results.get("text_rag")

    for year in target_years:
        year_description_docs = [
            doc for doc in description_result.get("retrieved_docs", [])
            if int(doc.get("year", -1)) == year
        ]

        if not year_description_docs:
            continue

        year_description_result = {
            **description_result,
            "retrieved_docs": year_description_docs
        }

        year_text_result = None

        if text_result is not None:
            year_text_result = {
                **text_result,
                "retrieved_docs": [
                    doc for doc in text_result.get("retrieved_docs", [])
                    if int(doc.get("year", -1)) == year
                ]
            }

        evidence = build_visual_evidence(
            query=query,
            text_result=year_text_result,
            description_result=year_description_result,
            visual_mode=visual_mode,
            zoom=zoom
        )

        if evidence is not None:
            evidence["comparison_visual_strategy"] = "one_page_per_year"
            visual_evidence.append(evidence)

    return visual_evidence if visual_evidence else None

# ==================================================================
# Original notebook cell 210 | 10_agent_orchestration
# ==================================================================
def build_description_context(
    description_result,
    visual_evidence=None,
    max_docs=3,
    max_chars_per_doc=1800
):
    """Costruisce il contesto proveniente dalla Description KB."""
    if description_result is None:
        return ""

    docs = description_result.get("retrieved_docs", [])

    if not docs:
        return ""

    ordered_docs = []

    if isinstance(visual_evidence, dict):
        selected_description = visual_evidence.get("selected_description")

        if isinstance(selected_description, dict):
            ordered_docs.append(selected_description)

    elif isinstance(visual_evidence, list):
        for evidence in visual_evidence:
            if not isinstance(evidence, dict):
                continue

            selected_description = evidence.get("selected_description")

            if isinstance(selected_description, dict):
                ordered_docs.append(selected_description)

    ordered_docs.extend(docs)

    unique_docs = []
    seen_pages = set()

    for doc in ordered_docs:
        if not isinstance(doc, dict):
            continue

        try:
            year = int(doc["year"])
            page = int(doc["page"])
        except Exception:
            continue

        key = (year, page)

        if key in seen_pages:
            continue

        seen_pages.add(key)
        unique_docs.append(doc)

        if len(unique_docs) >= max_docs:
            break

    context_parts = []

    for doc in unique_docs:
        year = int(doc["year"])
        page = int(doc["page"])
        description = str(doc.get("visual_description", "")).strip()

        if len(description) > max_chars_per_doc:
            description = description[:max_chars_per_doc] + " [...]"

        context_parts.append(
            f"[Descrizione visuale {year} - pagina {page}]\n{description}"
        )

    return "\n\n".join(context_parts)

# ==================================================================
# Original notebook cell 212 | 10_agent_orchestration
# ==================================================================
def build_intent_instruction(plan):
    """Traduce l'intent finale in un'istruzione di generazione."""
    if plan is None:
        return ""

    intent = plan.get("primary_intent", "lookup")

    instructions = {
        "lookup": (
            "La domanda richiede un'informazione puntuale. "
            "Fornisci direttamente il dato o il fatto richiesto, "
            "senza introdurre spiegazioni non necessarie."
        ),
        "explanation": (
            "La domanda richiede una spiegazione. "
            "Descrivi cause, ragioni o fattori soltanto se "
            "sono esplicitamente supportati dalle evidenze."
        ),
        "comparison": (
            "La domanda richiede un confronto. "
            "Metti chiaramente a confronto gli elementi richiesti utilizzando grandezze, definizioni e unità omogenee. "
            "Usa congiuntamente le evidenze testuali e visuali disponibili, associando sempre ogni valore al relativo anno. "
            "Estrai i valori numerici utili dalle fonti testuali e, quando chiaramente leggibili e coerenti, anche dalle fonti visuali. "
            "Non limitarti a mostrare o citare le immagini: se la query richiede un confronto, devi spiegare sinteticamente cosa cambia tra i periodi richiesti, "
            "indicando differenze assolute o percentuali quando ricavabili in modo affidabile. "
            "Le evidenze possono provenire separatamente dai diversi anni richiesti: non è necessario che una singola fonte contenga già il confronto. "
            "Evita però di trascrivere integralmente le tabelle o ripetere dati non necessari."
        ),
        "summary": (
            "La domanda richiede una sintesi. "
            "Riassumi soltanto i punti principali supportati "
            "dalle evidenze recuperate."
        ),
        "list": (
            "La domanda richiede più elementi. "
            "Riporta gli elementi pertinenti in modo ordinato e conciso."
        ),
        "location": (
            "La domanda richiede di localizzare un'informazione. "
            "Indica la pagina o la sezione supportata dalle evidenze, "
            "senza trasformare la risposta in una sintesi del contenuto."
        )
    }

    return instructions.get(intent, "")

# ==================================================================
# Original notebook cell 214 | 10_agent_orchestration
# ==================================================================
def build_agent_generation_prompt(
    query,
    text_result,
    description_result=None,
    visual_evidence=None,
    plan=None
):
    """Costruisce il prompt finale dell'agente."""

    text_docs = text_result.get("retrieved_docs", []) if text_result is not None else []

    paragraph_context = build_augmented_context(
        selected_docs=text_docs,
        max_chars=14000,
        max_chars_per_doc=2200
    )

    description_context = build_description_context(
        description_result=description_result,
        visual_evidence=visual_evidence
    )

    description_block = (
        f"\n\nDESCRIZIONI STRUTTURALI DELLE PAGINE:\n{description_context}"
        if description_context else ""
    )

    intent = plan.get("primary_intent", "lookup") if plan is not None else "lookup"
    visual_only = bool(plan.get("visual_only", False)) if plan is not None else False
    visual_note = ""

    if visual_evidence is not None:
        evidences = visual_evidence if isinstance(visual_evidence, list) else [visual_evidence]
        visual_sources = []

        for evidence in evidences:
            if not isinstance(evidence, dict):
                continue

            year = evidence.get("year")
            page = evidence.get("page")
            visual_type = evidence.get("visual_type")

            if year is not None and page is not None:
                visual_sources.append(f"- Anno {year}, pagina {page}, tipo {visual_type}")

        visual_note = (
            "\n\nFONTI VISUALI SELEZIONATE DAL SISTEMA:\n"
            + "\n".join(visual_sources)
            + "\nLe fonti visuali vengono mostrate separatamente all'utente."
        )

        # [FIX-9] per le richieste solo visuali prevale la modalita' visuale
        if intent == "comparison" and not visual_only:
            visual_response_instruction = """
MODALITÀ DI RISPOSTA COMPARATIVA CON FONTI VISUALI:
- Le fonti visuali sono parte integrante delle evidenze, ma non sostituiscono il confronto testuale richiesto.
- Confronta esplicitamente gli anni o periodi richiesti.
- Usa insieme fonti testuali e visuali purché rappresentino grandezze omogenee e coerenti.
- Estrai i valori necessari dalle fonti testuali e, quando chiaramente leggibili e coerenti, anche dalle evidenze visuali.
- Spiega sinteticamente cosa cambia tra i periodi e, quando ricavabile in modo affidabile, indica la differenza assoluta o percentuale.
- Non limitarti a introdurre o mostrare le immagini.
- Non trascrivere integralmente le tabelle e non ripetere dati che non servono al confronto.
"""
        elif visual_only:
            visual_response_instruction = """
MODALITÀ DI RISPOSTA VISUALE:
- La richiesta consiste principalmente nel vedere la fonte visuale.
- Le fonti visuali verranno mostrate separatamente e sono parte integrante della risposta.
- Mantieni la risposta testuale minima.
- Introduci le fonti con una frase breve e naturale.
- Non trascrivere o ricostruire le tabelle nel testo.
- Non elencare valori già chiaramente visibili.
- Non aggiungere interpretazioni o sintesi non richieste.
"""
        else:
            visual_response_instruction = """
MODALITÀ DI RISPOSTA CON FONTE VISUALE:
- Una o più fonti visuali verranno mostrate insieme alla risposta.
- Rispondi normalmente utilizzando le evidenze disponibili.
- Non duplicare inutilmente le informazioni già rappresentate nelle fonti visuali.
- Non ricostruire in Markdown una tabella già mostrata come immagine.
- Riporta soltanto le informazioni necessarie per rispondere direttamente.
"""
    else:
        visual_response_instruction = """
MODALITÀ DI RISPOSTA SOLO TESTUALE:
- Non verrà mostrata una fonte visuale separata.
- La risposta testuale deve contenere le informazioni necessarie per rispondere alla domanda.
"""

    # [FIX-9] promemoria vicino al punto di risposta (richieste solo visuali)
    final_visual_reminder = ""
    if visual_evidence is not None and visual_only:
        final_visual_reminder = (
            "\n\nPROMEMORIA: la fonte visuale viene mostrata all'utente. "
            "Rispondi con una o due frasi che la introducono e citano anno e pagina, "
            "senza elencare voci o valori della tabella."
        )

    topic = plan.get("topic") if plan is not None else None
    target_years = plan.get("target_years") if plan is not None else None
    intent_instruction = build_intent_instruction(plan)

    agent_context = f"Intent della richiesta: {intent}.\n"

    if topic is not None:
        agent_context += f"Topic identificato: {topic}.\n"

    if target_years:
        agent_context += f"Anni target: {', '.join(map(str, target_years))}.\n"

    if intent_instruction:
        agent_context += f"Istruzione specifica: {intent_instruction}"

    return f"""
Sei un assistente specializzato nell'analisi dei Bilanci d'Esercizio di Generali Italia.

Rispondi alla domanda utilizzando esclusivamente le evidenze recuperate dal sistema.

CONTESTO DELL'AGENTE:
{agent_context}

{visual_response_instruction}

Le FONTI TESTUALI contengono il testo estratto direttamente dai documenti.

Le DESCRIZIONI STRUTTURALI sono descrizioni generate offline delle tabelle e degli elementi visuali presenti nelle pagine. Servono come rappresentazione aggiuntiva della struttura dei documenti, ma non sostituiscono il testo originale.

Regole:
- Non inventare informazioni non presenti nelle evidenze.
- Non usare conoscenze esterne.
- Se le evidenze non sono sufficienti, dichiaralo esplicitamente.
- Segui l'intent indicato nel CONTESTO DELL'AGENTE.
- Mantieni sempre distinta l'associazione tra anno, pagina e informazione.
- Nelle comparison, non attribuire a un anno un valore proveniente da un altro periodo.
- Nelle comparison, puoi integrare fonti separate relative ai diversi anni richiesti.
- Non è necessario che una singola fonte contenga già l'intero confronto.
- Per valori numerici, anni, percentuali e unità di misura, dai priorità al testo estratto direttamente dal documento.
- Non ricostruire un valore numerico basandoti soltanto su una descrizione visuale se non è supportato dalle fonti testuali.
- Se testo e descrizione visuale sono in conflitto, considera autorevole il testo estratto direttamente dal documento.
- Riporta i valori numerici esattamente come presenti nelle fonti.
- Mantieni formato, segni, percentuali e unità di misura.
- Non convertire o arrotondare autonomamente i valori.
- Non cambiare separatori delle migliaia o dei decimali.
- Non trascrivere in lettere valori già riportati in cifre.
- Integra più fonti soltanto se coerenti.
- Rispondi direttamente alla domanda.
- Evita informazioni secondarie e ripetizioni.
- Cita le fonti effettivamente utilizzate nel formato [ANNO, pag. X].
- Non citare una pagina soltanto perché è stata recuperata.

DOMANDA:
{query}

FONTI TESTUALI:
{paragraph_context}
{description_block}
{visual_note}{final_visual_reminder}

RISPOSTA:
"""

# ==================================================================
# Original notebook cell 215 | 10_agent_orchestration
# ==================================================================

SOURCE_IMAGE_DIR = os.path.join(CONSERVATIVE_VISUAL_DIR, "source_pages")
os.makedirs(SOURCE_IMAGE_DIR, exist_ok=True)
SOURCE_IMAGE_INTENTS = {"lookup", "list"}
MAX_SOURCE_IMAGES = 2


def collect_source_page_images(plan, text_result, visual_evidence, zoom=2):
    """Restituisce [(percorso, anno, pagina)] delle pagine da allegare."""
    if plan is None or plan.get("visual_only"):
        # richieste puramente visuali: l'immagine e' gia' mostrata
        # all'utente e il testo deve restare minimo
        return []
    features = plan.get("query_features", {}) or {}
    numeric_request = (
        plan.get("primary_intent") in SOURCE_IMAGE_INTENTS
        or features.get("asks_number")
        or features.get("asks_percentage")
    )
    if not numeric_request:
        return []
    images = []
    seen = set()
    evidences = visual_evidence if isinstance(visual_evidence, list) else [visual_evidence]
    for evidence in evidences:
        if isinstance(evidence, dict) and evidence.get("visual_path") and os.path.exists(evidence["visual_path"]):
            key = (int(evidence["year"]), int(evidence["page"]))
            images.append((evidence["visual_path"], key[0], key[1]))
            seen.add(key)
    docs = (text_result or {}).get("retrieved_docs", []) or []
    for doc in docs:
        if len(images) >= MAX_SOURCE_IMAGES:
            break
        try:
            key = (int(doc["year"]), int(doc["page"]))
        except Exception:
            continue
        if key in seen or key[0] not in PDF_BY_YEAR:
            continue
        path = os.path.join(SOURCE_IMAGE_DIR, f"{key[0]}_p{key[1]:03d}_z{zoom}.png")
        if not os.path.exists(path):
            render_pdf_page(PDF_BY_YEAR[key[0]], key[1], zoom).save(path)
        images.append((path, key[0], key[1]))
        seen.add(key)
        break  # solo la fonte testuale principale
    return images[:MAX_SOURCE_IMAGES]

_ARITH_REQUEST = (
    r"\b(?:differenz\w*|differisc\w*|scarto|di\s+quanto|quanto\s+(?:in\s+)?(?:piu|meno)|"
    r"somm\w*|in\s+totale|complessivamente|rapporto|incidenz\w*|percentual\w*|variazion\w*|"
    r"supera\w*|maggior\w*\s+di|minor\w*\s+di)\b"
)


ARITH_EXTRACT_PROMPT = """Leggi la DOMANDA e la RISPOSTA. Se la domanda chiede un calcolo tra importi
(differenza, somma, rapporto o variazione percentuale), estrai dalla RISPOSTA gli operandi usati e il
risultato dichiarato, copiando i numeri esattamente come scritti. Non ricalcolare nulla.

DOMANDA: {query}

RISPOSTA: {answer}

Rispondi SOLO con JSON:
{{"operazione": "differenza|somma|rapporto|variazione_percentuale|nessuna",
 "operandi": ["primo importo come scritto", "secondo importo come scritto"],
 "risultato": "risultato dichiarato come scritto, oppure vuoto"}}"""


ANNUAL_STRUCTURED_VALUE = True


def _arith_number(text):
    try:
        return comparison_parse_amount(text)
    except Exception:
        return None


def annual_verify_arithmetic(query, answer):
    """-> (risposta eventualmente corretta, esito del controllo)."""
    from decimal import Decimal
    q = normalize_text_for_metadata(query)
    if not re.search(_ARITH_REQUEST, q) or "comparison_parse_amount" not in globals():
        return answer, None
    raw = comparison_qwen(ARITH_EXTRACT_PROMPT.format(query=query, answer=answer), max_new_tokens=160)
    data = comparison_parse_json(raw) or {}
    op = str(data.get("operazione", "nessuna")).casefold()
    ops = [_arith_number(x) for x in data.get("operandi") or []]
    stated_raw = str(data.get("risultato") or "").strip()
    stated = _arith_number(stated_raw) if stated_raw else None
    check = {"operazione": op, "operandi": data.get("operandi"), "dichiarato": stated_raw}
    if op not in {"differenza", "somma", "rapporto", "variazione_percentuale"} or len(ops) != 2 \
            or any(o is None for o in ops) or stated is None:
        check["esito"] = "non verificabile"
        return answer, check
    a, b = ops
    if op == "differenza":
        correct = abs(a - b)
        ok = abs(abs(stated) - correct) <= max(Decimal(1), correct * Decimal("0.0005"))
    elif op == "somma":
        correct = a + b
        ok = abs(stated - correct) <= max(Decimal(1), abs(correct) * Decimal("0.0005"))
    elif op == "rapporto":
        correct = (a / b * 100) if b else None
        ok = correct is None or abs(stated - correct) <= Decimal("0.11") or \
            (b and abs(stated - a / b) <= Decimal("0.0011"))
    else:
        correct = ((b - a) / abs(a) * 100) if a else None
        ok = correct is None or abs(abs(stated) - abs(correct)) <= Decimal("0.11")
    check["corretto"] = None if correct is None else str(correct)
    check["esito"] = "coerente" if ok else "corretto in Python"
    if ok or correct is None or stated_raw not in answer:
        return answer, check
    if op in {"differenza", "somma"}:
        decimals = len(stated_raw.split(",")[1]) if "," in stated_raw else 0
        q_ = Decimal(1).scaleb(-decimals)
        txt = f"{correct.quantize(q_):,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    else:
        txt = f"{correct:.2f}".replace(".", ",")
    answer = answer.replace(stated_raw, txt) + (
        f"\n\n(Risultato ricalcolato in Python a partire dagli importi citati: {txt}.)")
    return answer, check


def annual_structured_value(query, plan):
    """-> record verificato della Comparison per l'unico esercizio della domanda, oppure None."""
    if not ANNUAL_STRUCTURED_VALUE or plan is None or plan.get("visual_only"):
        return None
    years = [int(y) for y in plan.get("target_years") or []]
    features = plan.get("query_features", {}) or {}
    if len(years) != 1 or plan.get("primary_intent") not in SOURCE_IMAGE_INTENTS or not features.get("asks_number"):
        return None
    if "comparison_collect_evidence" not in globals():
        return None
    year = years[0]
    focus = comparison_focus(query)
    spec = {"query": query, "target_years": [year], "years_without_report": [], "focus_query": focus,
            "focus_by_year": {year: focus}, "same_metric": True, "output_mode": "text",
            "frame": comparison_question_frame(query, focus), "scope": riconosci_perimetro_domanda(focus),
            "upstream_plan": plan}
    global COMPARISON_DUAL_READER
    previous = COMPARISON_DUAL_READER
    COMPARISON_DUAL_READER = True
    try:
        state = comparison_collect_evidence(spec, show_plan=False)
        chosen = comparison_select_values(spec, state["records"])
    except Exception as exc:
        print(f"Valore strutturato: {type(exc).__name__}: {str(exc)[:120]}")
        return None
    finally:
        COMPARISON_DUAL_READER = previous
    rec = chosen.get(year)
    if rec is None or rec.get("status", "verified") != "verified":
        return None
    return rec


def annual_structured_block(rec):
    pages = ", ".join(f"[{rec['report_year']}, pag. {p}]" for p in rec["pages"])
    return (
        "\nVALORE VERIFICATO SULLA PAGINA ORIGINALE (lettura strutturata della tabella):\n"
        f"- {rec['value_raw']} ({rec['unit'].replace('_', ' ')}) | voce: {rec['row_label']} | "
        f"prospetto: {rec['table_title']} | fonte {pages}\n"
        "Quando riporti il valore di questa voce usa questo importo, con le stesse cifre e la stessa "
        "unita' di misura, e cita questa fonte. Se la domanda chiede anche componenti, dettagli o "
        "spiegazioni, riportali dalle altre fonti; altrimenti rispondi con questo valore e la fonte, "
        "senza aggiungere altri importi.\n"
    )


def annual_check_structured_value(answer, rec):
    """
    Il valore verificato deve comparire nella risposta con le stesse cifre e lo stesso
    segno: un segno meno aggiunto dalla generazione si toglie (e viceversa); se il
    valore manca si aggiunge in fondo con la fonte. Nessuna chiamata a Qwen.
    """
    if rec is None:
        return answer, None
    raw = str(rec["value_raw"]).strip()
    digits = re.sub(r"\D", "", raw)
    negative = rec["amount"] < 0
    body = raw.lstrip("-−(").rstrip(")")
    pattern = re.compile(r"([-−]\s?)?" + re.escape(body).replace("\\.", "[.,]?"))
    found = list(pattern.finditer(str(answer)))
    if not digits or not found:
        pages = ", ".join(f"[{rec['report_year']}, pag. {p}]" for p in rec["pages"])
        return (str(answer).rstrip() + f"\n\nValore verificato sulla pagina originale: {raw} "
                f"({rec['unit'].replace('_', ' ')}) {pages}."), "aggiunto"
    fixed = str(answer)
    for m in reversed(found):
        has_minus = bool(m.group(1))
        if has_minus != negative:
            fixed = fixed[:m.start()] + ("-" if negative else "") + body + fixed[m.end():]
    return fixed, ("segno corretto" if fixed != answer else "coerente")


def generate_agent_answer_qwen(
    query,
    execution_results,
    visual_evidence=None,
    plan=None,
    max_new_tokens=300
):
    """Genera la risposta finale con Qwen usando le evidenze recuperate."""

    text_result = execution_results.get("text_rag")
    description_result = execution_results.get("description_rag")

    prompt = build_agent_generation_prompt(
        query=query,
        text_result=text_result,
        description_result=description_result,
        visual_evidence=visual_evidence,
        plan=plan
    )

    # [A] valore letto con la lettura strutturata (interruttore ANNUAL_STRUCTURED_VALUE)
    structured_value = annual_structured_value(query, plan)
    if structured_value is not None:
        prompt = prompt.replace("\nRISPOSTA:\n", annual_structured_block(structured_value) + "\nRISPOSTA:\n")

    # [FIX-5] per le richieste di valori si allega l'immagine della
    # pagina sorgente: Qwen legge i numeri dal documento originale
    # quando il testo OCR e' rumoroso.
    source_images = collect_source_page_images(plan, text_result, visual_evidence)
    if source_images:
        image_refs = ", ".join(f"[{year}, pag. {page}]" for _, year, page in source_images)
        prompt = prompt.replace(
            "\nRISPOSTA:\n",
            "\nIMMAGINI ALLEGATE: pagine originali " + image_refs + ".\n"
            "Per leggere e verificare importi, percentuali e unita' di misura usa le immagini: "
            "se il testo OCR della stessa pagina e' illeggibile o in conflitto con l'immagine, "
            "considera autorevole l'immagine. Non usare l'immagine per aggiungere informazioni non richieste.\n"
            "\nRISPOSTA:\n"
        )
    content = [{"type": "image", "path": path} for path, _, _ in source_images]
    content.append({"type": "text", "text": prompt})
    messages = [{
        "role": "user",
        "content": content
    }]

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
            repetition_penalty=1.10,
            pad_token_id=qwen_processor.tokenizer.eos_token_id,
            eos_token_id=qwen_processor.tokenizer.eos_token_id
        )

    generated_tokens = outputs[0, inputs["input_ids"].shape[-1]:]
    answer = qwen_processor.decode(
        generated_tokens,
        skip_special_tokens=True
    ).strip()

    # [T1] operazioni aritmetiche richieste dalla domanda: Qwen individua gli
    # operandi, il risultato lo calcola Python (come nella Comparison)
    answer, arithmetic_check = annual_verify_arithmetic(query, answer)
    # [A] il valore verificato compare con le stesse cifre e lo stesso segno
    answer, structured_check = annual_check_structured_value(answer, structured_value)

    return {
        "query": query,
        "answer": answer,
        "prompt": prompt,
        "visual_evidence": visual_evidence,
        "intent": plan.get("primary_intent") if plan is not None else None,
        "topic": plan.get("topic") if plan is not None else None,
        "target_years": plan.get("target_years") if plan is not None else None,
        "arithmetic_check": arithmetic_check,
        "structured_check": structured_check,
        "structured_value": None if structured_value is None else {
            k: str(v) for k, v in structured_value.items() if k in ("year", "value_raw", "unit", "row_label", "pages")}
    }


print("Generazione finale con Qwen disponibile.")

# ==================================================================
# Original notebook cell 216 | 10_agent_orchestration
# ==================================================================
def display_visual_evidence(visual_evidence):
    """Mostra la fonte visuale finale, se disponibile."""
    if visual_evidence is None:
        return

    visual_path = visual_evidence.get("visual_path")

    if visual_path is not None and os.path.exists(visual_path):
        display(Image.open(visual_path))

# ==================================================================
# Original notebook cell 218 | 10_agent_orchestration
# ==================================================================

# ============================================================
# 15.11 - AGENTIC FINANCIAL ASSISTANT
# MAIN PIPELINE + ROUTING VERSO IL COMPARISON AGENT
# ============================================================

import re


_CITED_PAGE = r"\[\s*((?:19|20)\d{2})\s*,\s*pag\.?\s*(\d{1,3})\s*\]"


def annual_align_visual_evidence(query, answer, visual_evidence, execution_results, zoom=3):
    evidences = visual_evidence if isinstance(visual_evidence, list) else [visual_evidence]
    evidences = [e for e in evidences if isinstance(e, dict)]
    if len(evidences) != 1:
        return visual_evidence
    shown = (int(evidences[0]["year"]), int(evidences[0]["page"]))
    cited = []
    for y, p in re.findall(_CITED_PAGE, str(answer)):
        key = (int(y), int(p))
        # relazioni di controllo (revisione, collegio) e verbale d'assemblea non sono un
        # prospetto da mostrare (i confini delle sezioni nella KB sono approssimati)
        if key not in cited and comparison_page_section(*key) not in (
                set(COMPARISON_CONTROL_SECTIONS) | {"Verbale assemblea"}):
            cited.append(key)
    text_pages = {(int(d["year"]), int(d["page"])) for d in
                  ((execution_results.get("text_rag") or {}).get("retrieved_docs") or [])
                  if d.get("year") is not None and d.get("page") is not None}
    if not cited:
        return visual_evidence
    if shown in cited:
        # la pagina mostrata e' citata, ma se arriva solo dal resolver visuale e la
        # risposta cita anche una fonte testuale con una tabella, vale quest'ultima
        if shown in text_pages:
            return visual_evidence
        cited = [c for c in cited if c != shown and c in text_pages]
        if not cited:
            return visual_evidence
    for year, page in cited:
        if year != shown[0]:
            continue
        kb = df_visual_kb[(df_visual_kb["year"].astype(int) == year) & (df_visual_kb["page"].astype(int) == page)]
        if not len(kb):
            continue
        docs = [{**row, "year": year, "page": page} for row in kb.to_dict("records")]
        try:
            evidence = build_visual_evidence(
                query=query,
                text_result=execution_results.get("text_rag"),
                description_result={"retrieved_docs": docs[:1]},
                visual_mode="required",
                zoom=zoom
            )
        except Exception as exc:
            print(f"Allineamento visuale {year} p.{page}: {type(exc).__name__}: {str(exc)[:100]}")
            evidence = None
        if evidence is not None:
            evidence["page_selection_reason"] = (
                f"pagina citata nella risposta (prima: {shown[0]} p.{shown[1]})")
            evidence["aligned_with_answer"] = True
            return evidence
    return visual_evidence


def agentic_financial_assistant(
    query,
    candidate_k_text=300,
    k_descriptions=10,
    max_new_tokens=300,
    zoom=3,
    show_plan=True,
    show_visual=True
):
    """
    Esegue l'intera pipeline agentica dalla query
    alla risposta finale.

    PIU' ESERCIZI: Comparison Agent (15.12), che orchestra
    gli strumenti degli agenti annuali.

    UN SOLO ESERCIZIO: pipeline agentica annuale invariata.
    """

    # ========================================================
    # 1. AGENT PLANNER
    # ========================================================

    plan = agent_planner(query)

    # ========================================================
    # 2. ROUTING VERSO IL COMPARISON AGENT (15.12)
    # ========================================================
    # [FIX-1] La Comparison si attiva solo quando la richiesta
    # coinvolge piu' esercizi; le domande su un solo bilancio,
    # compresi i confronti interni (es. Vita vs Danni dello
    # stesso anno), restano agli agenti annuali.
    # Gli esercizi sono riconosciuti anche da intervalli
    # ("dal 2023 al 2025") e dagli anni coperti solo dalla colonna
    # "esercizio precedente" (es. 2022 nel bilancio 2023).
    # Le spiegazioni di cause su piu' esercizi restano alla
    # pipeline principale, che non e' un confronto di valori.

    comparison_years = comparison_target_years(query, plan)

    if (
        len(comparison_years) >= 2
        and plan.get("primary_intent") != "explanation"
    ):

        if show_plan:

            print("\n" + "=" * 100)
            print("ROUTING: COMPARISON AGENT")
            print("=" * 100)
            print("QUERY:", query)
            print("PLANNER INTENT:", plan.get("primary_intent"))
            print("ESERCIZI:", comparison_years)

        return comparison_agent(
            query=query,
            plan=plan,
            candidate_k_text=candidate_k_text,
            k_descriptions=k_descriptions,
            max_new_tokens=max_new_tokens,
            zoom=zoom,
            show_plan=show_plan,
            show_visual=show_visual
        )

    # ========================================================
    # 3. EXISTING PIPELINE - NON COMPARISON QUERIES
    # ========================================================

    execution_results = agent_tool_executor(
        plan=plan,
        candidate_k_text=candidate_k_text,
        k_descriptions=k_descriptions
    )

    execution_results["visual_mode"] = plan.get(
        "visual_mode",
        "none"
    )

    # ========================================================
    # 4. VISUAL EVIDENCE RESOLUTION
    # ========================================================

    visual_evidence = get_visual_evidence_from_execution(
        query=query,
        execution_results=execution_results,
        zoom=zoom
    )

    # ========================================================
    # 5. GROUNDED ANSWER GENERATION
    # ========================================================

    generation_result = generate_agent_answer_qwen(
        query=query,
        execution_results=execution_results,
        visual_evidence=visual_evidence,
        plan=plan,
        max_new_tokens=max_new_tokens
    )

    final_answer = generation_result["answer"]

    # [V2] l'immagine mostrata deve essere coerente con la pagina citata
    # nella risposta (documento -> anno -> pagina -> prospetto -> immagine)
    visual_evidence = annual_align_visual_evidence(
        query=query,
        answer=final_answer,
        visual_evidence=visual_evidence,
        execution_results=execution_results,
        zoom=zoom
    )

    # ========================================================
    # 6. EXTRACT RETRIEVAL INFORMATION
    # ========================================================

    text_pages = execution_results.get(
        "text_pages", []
    )

    text_docs = (
        execution_results.get("text_rag") or {}
    ).get("retrieved_docs", [])

    description_docs = (
        execution_results.get("description_rag") or {}
    ).get("retrieved_docs", [])

    description_pages = [
        (int(doc["year"]), int(doc["page"]))
        for doc in description_docs
        if (
            isinstance(doc, dict)
            and doc.get("year") is not None
            and doc.get("page") is not None
        )
    ]

    # ========================================================
    # 7. NORMALIZE VISUAL EVIDENCES
    # ========================================================

    visual_evidences = (
        []
        if visual_evidence is None
        else visual_evidence
        if isinstance(visual_evidence, list)
        else [visual_evidence]
    )

    visual_pages = [
        (int(ev["year"]), int(ev["page"]))
        for ev in visual_evidences
        if (
            isinstance(ev, dict)
            and ev.get("year") is not None
            and ev.get("page") is not None
        )
    ]

    visual_types = [
        ev.get("visual_type")
        for ev in visual_evidences
        if isinstance(ev, dict)
    ]

    first_visual = (
        visual_evidences[0]
        if visual_evidences
        else None
    )

    visual_page = (
        first_visual.get("page")
        if first_visual
        else None
    )

    visual_year = (
        first_visual.get("year")
        if first_visual
        else None
    )

    visual_type = (
        first_visual.get("visual_type")
        if first_visual
        else None
    )

    resolver_mode = (
        first_visual.get("resolver_mode")
        if first_visual
        else None
    )

    selected_table = (
        first_visual.get("selected_table")
        if first_visual
        else None
    )

    page_selection_reason = (
        first_visual.get("page_selection_reason")
        if first_visual
        else None
    )

    cross_modal_support = (
        first_visual.get("cross_modal_support")
        if first_visual
        else None
    )

    # ========================================================
    # 8. AGENT DIAGNOSTICS
    # ========================================================

    if show_plan:

        print("\n" + "=" * 100)
        print("DIAGNOSTICA AGENTE")
        print("=" * 100)

        print("QUERY:", query)
        print("TOPIC:", plan["topic"])

        print(
            "TOPIC CONFIDENCE:",
            round(
                float(
                    plan["topic_confidence"]
                ),
                4
            )
        )

        print(
            "DEBERTA INTENT:",
            plan.get("deberta_intent")
        )

        print(
            "INTENT CONFIDENCE:",
            round(
                float(
                    plan["intent_info"]["primary_score"]
                ),
                4
            )
        )

        print(
            "INTENT MARGIN:",
            round(
                float(
                    plan["intent_info"]["margin"]
                ),
                4
            )
        )

        print(
            "FINAL INTENT:",
            plan["primary_intent"]
        )

        print(
            "TARGET YEARS:",
            plan.get("target_years")
        )

        print(
            "VISUAL MODE:",
            plan["visual_mode"]
        )

        print(
            "USE DESCRIPTION:",
            execution_results["used_description_rag"]
        )

        print(
            "ACTIONS:",
            plan["actions"]
        )

        print(
            "TEXT PAGES:",
            text_pages
        )

        if description_pages:

            print(
                "DESCRIPTION PAGES:",
                description_pages
            )

        if visual_evidences:

            print(
                "VISUAL PAGES:",
                visual_pages
            )

            for i, evidence in enumerate(
                visual_evidences,
                start=1
            ):

                print(
                    f"\nVISUAL EVIDENCE {i}"
                )

                print(
                    "YEAR:",
                    evidence.get("year")
                )

                print(
                    "PAGE:",
                    evidence.get("page")
                )

                print(
                    "TYPE:",
                    evidence.get("visual_type")
                )

                print(
                    "STRATEGY:",
                    evidence.get(
                        "comparison_visual_strategy"
                    )
                )

                print(
                    "PAGE SELECTION REASON:",
                    evidence.get(
                        "page_selection_reason"
                    )
                )

                print(
                    "CROSS-MODAL SUPPORT:",
                    evidence.get(
                        "cross_modal_support"
                    )
                )

                print(
                    "RESOLVER:",
                    evidence.get("resolver_mode")
                )

                table = evidence.get(
                    "selected_table"
                )

                if isinstance(table, dict):

                    print(
                        "SELECTED TABLE:",
                        table.get(
                            "table_number_on_page"
                        )
                    )

                    if table.get(
                        "table_selection_score"
                    ) is not None:

                        print(
                            "TABLE SELECTION SCORE:",
                            round(
                                float(
                                    table[
                                        "table_selection_score"
                                    ]
                                ),
                                4
                            )
                        )

    # ========================================================
    # 9. RETRIEVAL DIAGNOSTICS
    # ========================================================

    def print_retrieval(docs, title):

        print("\n" + "=" * 100)

        print(
            title,
            "| TOTALE:",
            len(docs)
        )

        print("=" * 100)

        if not docs:

            print(
                "Nessun documento recuperato."
            )

            return

        for i, doc in enumerate(
            docs,
            start=1
        ):

            if not isinstance(doc, dict):

                print(
                    f"[{i}] {str(doc)[:500]}"
                )

                continue

            score = next(
                (
                    doc[k]
                    for k in (
                        "rerank_score",
                        "score",
                        "similarity_score",
                        "final_score",
                        "combined_score"
                    )
                    if doc.get(k) is not None
                ),
                "N/D"
            )

            content = next(
                (
                    doc[k]
                    for k in (
                        "text",
                        "content",
                        "page_content",
                        "description",
                        "chunk_text"
                    )
                    if doc.get(k)
                ),
                ""
            )

            if not content:

                content = str({
                    k: v
                    for k, v in doc.items()
                    if k not in (
                        "embedding",
                        "vector"
                    )
                })

            content = " ".join(
                str(content).split()
            )

            print(
                f"[{i}] "
                f"ANNO: {doc.get('year', 'N/D')} | "
                f"PAGINA: {doc.get('page', 'N/D')} | "
                f"SCORE: {score} | "
                f"TYPE: {doc.get('chunk_type', doc.get('visual_type', 'N/D'))}"
            )

            print(
                "CONTENUTO:",
                content[:500] + (
                    "..."
                    if len(content) > 500
                    else ""
                )
            )

    # ========================================================
    # 10. TEXT RETRIEVAL OUTPUT
    # ========================================================

    print_retrieval(
        text_docs,
        "RETRIEVAL TESTUALE"
    )

    # ========================================================
    # 11. VISUAL RETRIEVAL OUTPUT
    # ========================================================

    if execution_results.get(
        "used_description_rag"
    ):

        print_retrieval(
            description_docs,
            "RETRIEVAL VISUALE - DESCRIPTION RAG"
        )

    else:

        print("\n" + "=" * 100)

        print(
            "RETRIEVAL VISUALE - "
            "NON ATTIVATO DAL TOOL EXECUTOR"
        )

        print("=" * 100)

    # ========================================================
    # 12. VISUAL RESOLVER OUTPUT
    # ========================================================

    print("\n" + "=" * 100)

    print(
        "RISULTATO VISUAL RESOLVER"
    )

    print("=" * 100)

    if visual_evidences:

        for i, evidence in enumerate(
            visual_evidences,
            start=1
        ):

            print(
                f"[{i}] "
                f"ANNO: {evidence.get('year')} | "
                f"PAGINA: {evidence.get('page')} | "
                f"TIPO: {evidence.get('visual_type')}"
            )

            print(
                "RESOLVER:",
                evidence.get(
                    "resolver_mode"
                )
            )

            print(
                "MOTIVO SELEZIONE:",
                evidence.get(
                    "page_selection_reason"
                )
            )

            print(
                "CROSS-MODAL SUPPORT:",
                evidence.get(
                    "cross_modal_support"
                )
            )

            table = evidence.get(
                "selected_table"
            )

            if isinstance(table, dict):

                print(
                    "TABELLA:",
                    table.get(
                        "table_number_on_page"
                    ),
                    "| SCORE:",
                    table.get(
                        "table_selection_score"
                    )
                )

    else:

        print(
            "Nessuna evidenza visuale selezionata."
        )

    # ========================================================
    # 13. FINAL ANSWER
    # ========================================================

    print("\n" + "=" * 100)
    print("RISPOSTA")
    print("=" * 100)

    print(final_answer)

    # ========================================================
    # 14. DISPLAY VISUAL EVIDENCES
    # ========================================================

    if show_visual and visual_evidences:

        print("\n" + "=" * 100)

        print(
            "FONTE VISUALE"
            if len(visual_evidences) == 1
            else "FONTI VISUALI"
        )

        print("=" * 100)

        for evidence in visual_evidences:

            print(
                f"Anno: {evidence.get('year')} | "
                f"Pagina: {evidence.get('page')} | "
                f"Tipo: {evidence.get('visual_type')}"
            )

            display_visual_evidence(
                evidence
            )

    # ========================================================
    # 15. RETURN STRUCTURED RESULTS
    # ========================================================

    return {
        "query": query,
        "answer": final_answer,
        "plan": plan,
        "execution_results": execution_results,
        "visual_evidence": visual_evidence,
        "generation_result": generation_result,
        "text_result": execution_results.get(
            "text_rag"
        ),
        "description_result": execution_results.get(
            "description_rag"
        ),
        "text_pages": text_pages,
        "description_pages": description_pages,
        "visual_pages": visual_pages,
        "visual_types": visual_types,
        "visual_year": visual_year,
        "visual_page": visual_page,
        "visual_type": visual_type,
        "resolver_mode": resolver_mode,
        "page_selection_reason": page_selection_reason,
        "cross_modal_support": cross_modal_support,
        "selected_table": selected_table,
        "target_years": plan.get(
            "target_years"
        )
    }


print(
    "15.11 caricata: pipeline end-to-end "
    "con routing verso il Comparison Agent per le richieste multi-esercizio."
)

# ==================================================================
# Original notebook cell 220 | 10_agent_orchestration
# ==================================================================
# ============================================================
# 15.12 - COMPARISON AGENT (TERZO ORCHESTRATORE)
# ============================================================
# Orchestratore dei confronti tra bilanci. NON e' un nuovo RAG:
# riusa senza modificarli i componenti degli agenti annuali.
#
#   Planner Comparison
#     -> per ogni esercizio da coprire: Text RAG annuale (A2)
#        + Description RAG + resolver visuale A+B
#     -> lettura multimodale della pagina scelta (Qwen + immagine)
#        che restituisce TUTTI gli anni presenti nel prospetto
#     -> copertura: una fonte puo' coprire piu' esercizi
#     -> comparabilita' (perimetro, lordo/netto, unita', valori
#        dell'anno comune a due fonti)
#     -> calcoli in Python
#     -> scelta dei prospetti da mostrare (distinta dalle immagini
#        usate per leggere i valori)
#     -> risposta finale con il prompt dell'agente annuale
#
# Nessuna pagina, valore o anno specifico e' codificato.
# ============================================================

import gc
import json
import os
import re
from decimal import Decimal, InvalidOperation

import torch

COMPARISON_IMAGE_ZOOM = 1.8
COMPARISON_MAX_CANDIDATES_PER_REPORT = 3   # pagina del resolver + 2 fonti testuali
COMPARISON_K_DESCRIPTIONS = 10
COMPARISON_READ_TOKENS = 350
COMPARISON_ANSWER_TOKENS = 450
# lettura strutturata della 15.12A (trascrizione del blocco + scelta tra celle);
# False = lettore a riga singola della v10
COMPARISON_STRUCTURED_READER = False   # solo per confronto
# pagina "gemella" dello stesso prospetto negli altri bilanci (stesse etichette)
COMPARISON_SIBLING_PAGES = True
# doppia lettura (riga singola + strutturata) con arbitro sui disaccordi (15.12A)
COMPARISON_DUAL_READER = True
# letture nuove per un esercizio dopo il primo valore trovato (anche da confermare)
COMPARISON_CONFIRM_BUDGET = 3


# ============================================================
# 1. PLANNER COMPARISON
# ============================================================

def comparison_available_reports():
    return sorted(int(y) for y in PDF_BY_YEAR)


def comparison_target_years(query, upstream_plan=None):
    """
    Esercizi richiesti dalla domanda.

    - anni espliciti ("2023, 2024 e 2025");
    - intervalli ("dal 2023 al 2025", "2023-2025");
    - espressioni relative ("ultimi tre esercizi").

    Sono ammessi anche esercizi senza un bilancio dedicato purche'
    coperti dalla colonna "esercizio precedente" del bilancio
    successivo (es. 2022 nel bilancio 2023).
    """
    q = str(query)
    reports = comparison_available_reports()
    coverable = set(reports) | {min(reports) - 1}

    years = {int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b", q)}

    intervals = re.findall(
        r"\bdal(?:l['’])?\s*((?:19|20)\d{2})\s+(?:al|fino\s+al)\s+((?:19|20)\d{2})\b", q, flags=re.I
    ) + re.findall(r"\b((?:19|20)\d{2})\s*[-–]\s*((?:19|20)\d{2})\b", q)
    for a, b in intervals:
        if 0 < int(b) - int(a) <= 8:
            years.update(range(int(a), int(b) + 1))

    numbers = {"due": 2, "tre": 3, "2": 2, "3": 3}
    rel = re.search(
        r"\bultim[ie]\s+(due|tre|2|3)\s+(?:esercizi|anni|bilanci)\b", q, re.I
    )
    if rel:
        years.update(reports[-numbers[rel.group(1).lower()]:])

    if not years and upstream_plan:
        years = {int(y) for y in upstream_plan.get("target_years") or []}

    return sorted(y for y in years if y in coverable)


# ------------------------------------------------------------
# Interpretazione: la GRANDEZZA contabile e' separata dall'OPERAZIONE
# richiesta ("e' aumentato?", "come si e' evoluto", "quantifica la
# differenza") e dal FORMATO ("mostrami i prospetti", "senza trascrivere").
# Si usa un vocabolario chiuso di operazioni, connettivi e oggetti
# documentali: nessuna voce di bilancio e' elencata.
# ------------------------------------------------------------

_COMPARISON_DETERMINER = r"(?:il|lo|la|i|gli|le|l['’]|un|uno|una|un['’])"

# parole che possono precedere la grandezza (domanda, richiesta, operazione)
_COMPARISON_LEAD_WORDS = (
    r"(?:confronta\w*|confrontare|metti|mettere|a|confronto|paragona\w*|mostr\w*|fammi|fai|farmi|"
    r"vedere|visualizz\w*|voglio|vorrei|vorremmo|puoi|potresti|posso|mi|ci|si|soltanto|solo|anche|"
    r"come|com['’]|quanto|quanta|quanti|quante|di|da|per|qual|quale|quali|cosa|che|cos['’]|è|e'|sono|"
    r"stat[oaie]|ha|hanno|senso|era|erano|valeva|valevano|ammonta\w*|cambiat\w*|variat\w*|"
    r"evolut\w*|evolv\w*|andat\w*|cresciut\w*|aumentat\w*|diminuit\w*|calat\w*|migliorat\w*|"
    r"peggiorat\w*|analizza\w*|indica\w*|dimmi|dammi|riporta\w*|descrivi|elenca|calcola\w*|"
    r"quantifica\w*|rispetto|al|nel|tra|fra)"
)

# operazione o oggetto documentale + connettivo davanti alla grandezza:
# "la differenza tra", "l'andamento del", "i prospetti dei",
# "le tabelle con", "un confronto dei", "i prospetti che riportano"
_COMPARISON_FRAME_NOUNS = (
    r"(?:differenz\w*|variazion\w*|andament\w*|evoluzion\w*|confront\w*|crescit\w*|aument[oi]|"
    r"diminuzion\w*|cal[oi]|dinamic\w*|trend|prospett[oi]|tabell[ae]|evidenz\w*|pagin[ae]|dettagli?o)"
)
_COMPARISON_FRAME_LINK = (
    r"(?:per\s+ricostruire|che\s+(?:riporta(?:no)?|contien\w*|mostra(?:no)?|indica(?:no)?)|"
    r"relativ[oiae]\s+a(?:l|i|gli|lla|lle|llo|ll['’])?|con\s+il\s+dettaglio|con|tra|fra|"
    r"sul|sullo|sulla|sui|sugli|sulle|sull['’]|su|"
    r"dell['’]|dello|della|delle|degli|dei|del|di)"
)

_COMPARISON_PREP_TO_ARTICLE = {
    "di": "", "del": "il ", "dello": "lo ", "della": "la ", "dei": "i ",
    "degli": "gli ", "delle": "le ", "dell'": "l'", "dell’": "l'",
    "sul": "il ", "sullo": "lo ", "sulla": "la ", "sui": "i ", "sugli": "gli ",
    "sulle": "le ", "sull'": "l'", "sull’": "l'",
    "al": "il ", "ai": "i ", "agli": "gli ", "alla": "la ", "alle": "le ", "allo": "lo ",
    "all'": "l'", "all’": "l'"
}

# clausole che seguono la grandezza: altra frase, operazione o formato
_COMPARISON_TAIL = (
    r"[?!;:]|\.(?!\d)"
    r"|,?\s+(?:e|poi|quindi)\s+(?:mi\s+)?(?:mostra\w*|fammi\s+vedere|visualizz\w*|confronta\w*|calcol\w*|"
    r"comment\w*|indica\w*|quantific\w*|spieg\w*|riporta\w*|evidenzi\w*|sapere|dimmi|dammi|scegli\w*|"
    r"cita\w*|specifica\w*|valuta\w*)\b"
    r"|,\s*(?:poi|quindi|possibilmente|preferibilmente|senza|usando|utilizzando|indicando|citando|"
    r"specificando|evidenziando|commentando|mostrando|spiegando|riportando|"
    r"con\s+(?:le\s+)?(?:fonti|variazioni|pagine))\b"
    r"|\s+(?:mostrando|evidenziando|commentando|indicando|citando|specificando|"
    r"senza\s+trascriv\w*|usando|utilizzando)\b"
    # formato: "con le tabelle", "con i prospetti", "con le pagine originali"
    r"|\s+con\s+(?:le\s+|i\s+|gli\s+)?(?:relativ\w+\s+)?(?:tabell\w*|prospett\w*|immagin\w*|pagin\w*|"
    r"evidenz\w*|fonti|grafic\w*)\b"
)

# verbo o copula dopo la grandezza: "Il patrimonio netto e' cresciuto ..."
_COMPARISON_TRAILING_VERB = (
    r"\s+(?:è|e'|sono|si\s+\w+|ha|hanno|era|erano|risulta|risultano|cresce|crescono|aumenta|"
    r"aumentano|diminuisce|diminuiscono|cala|calano|varia|variano|cambia|cambiano|migliora|"
    r"migliorano|peggiora|peggiorano)\b.*$"
)


_COMPARISON_STATEMENT_SINGULAR = (
    (r"(?i)\b(?:gli\s+)?stati\s+patrimoniali\b", "lo stato patrimoniale"),
    (r"(?i)\b(?:i\s+)?conti\s+economici\b", "il conto economico"),
    (r"(?i)\b(?:i\s+)?rendiconti\s+finanziari\b", "il rendiconto finanziario"),
    (r"(?i)\b(?:i\s+)?conti\s+tecnici\b", "il conto tecnico"),
)


def _comparison_strip_years(q):
    """Anni, intervalli, espressioni relative e riferimenti ai bilanci."""
    q = re.sub(r"(?i)\b(?:negli|nei|degli|nel\s+corso\s+degli)?\s*ultim[ie]\s+(?:due|tre|2|3)\s+(?:esercizi|anni|bilanci)\b", " ", q)
    q = re.sub(
        r"(?i)\b(?:nei|negli|dei|degli|nel|del|tra\s+i|fra\s+i)\s+(?:(?:due|tre|2|3)\s+)?"
        r"(?:bilanci|esercizi|anni)(?=\s+(?:19|20)\d{2}\b)", " ", q
    )
    q = re.sub(r"(?i)\b(?:nei|negli|dei|degli)\s+(?:(?:due|tre|2|3)\s+)?bilanci\b", " ", q)
    q = re.sub(
        r"(?i)\b(?:a\s+fine|alla\s+fine\s+del|al\s+31\s+dicembre|tra\s+fine|fra\s+fine|e\s+fine|fine|"
        r"rispetto\s+al|rispetto\s+all['’]|nel|nell['’]|negli|del|dell['’]|dal|al|tra\s+il|fra\s+il|e\s+il|e\s+nel|e\s+del|esercizi[oi]?)?\s*"
        r"(?:(?:19|20)\d{2})(?:\s*[-–]\s*(?:19|20)\d{2})?\b",
        " ", q
    )
    q = re.sub(r"(?i)(?:\s*,\s*|\s+e\s+)+(?=[?.!:;]|$)", " ", q)
    return q


def _comparison_main_clause(query):
    """Prima clausola che contiene la grandezza (le altre sono operazioni o formato)."""
    q = re.sub(r"\s+", " ", str(query)).strip()
    for clause in re.split(r"(?i)" + _COMPARISON_TAIL, q):
        clause = _comparison_strip_years(clause or "")
        clause = re.sub(r"\s+", " ", clause).strip(" ,.;:?!-")
        if re.search(r"[A-Za-zÀ-ÿ]{3,}", clause):
            return clause
    return q


def comparison_focus(query):
    """
    Grandezza contabile richiesta, senza operazione, anni e formato.
    "L'utile netto e' aumentato dal 2024 al 2025?"          -> "L'utile netto"
    "Quanto sono variati gli investimenti tra il 2023 e il 2025?" -> "gli investimenti"
    "Mostrami i prospetti per ricostruire l'andamento del patrimonio netto"
                                                            -> "il patrimonio netto"
    """
    q = _comparison_main_clause(query)

    # parole di richiesta/operazione prima della grandezza (fino al determinante)
    tokens = re.findall(r"\w+['’]|\S+", q)
    i = 0
    while i < len(tokens) and re.fullmatch(rf"(?i){_COMPARISON_LEAD_WORDS},?", tokens[i]):
        i += 1
    if 0 < i < len(tokens):
        q = re.sub(r"(['’])\s+", r"\1", " ".join(tokens[i:]))

    # "la differenza tra", "l'andamento del", "i prospetti dei", "un confronto dei" ...
    for _ in range(3):
        m = re.match(
            rf"(?i)^{_COMPARISON_DETERMINER}\s*{_COMPARISON_FRAME_NOUNS}"
            rf"(?:\s+(?:original\w*|contabil\w*|complessiv\w*))?\s+({_COMPARISON_FRAME_LINK})(?:\s+|(?<=['’]))",
            q
        )
        if not m:
            break
        link = re.sub(r"\s+", " ", m.group(1).lower())
        last = link.split()[-1]
        q = _COMPARISON_PREP_TO_ARTICLE.get(last, "") + q[m.end():]

    # verbo dopo la grandezza e pronomi di ripresa ("con quello del 2025")
    q = re.sub(r"(?i)" + _COMPARISON_TRAILING_VERB, "", q)
    q = re.sub(r"(?i)\s+(?:e|con|rispetto\s+a)\s+quell[aieo]\w*\s*$", "", q)
    q = re.sub(r"(?i)\b(?:negli|nei|nel|tra|fra|dal|al|di)\s*$", " ", q)
    q = re.sub(r"\s+", " ", q).strip(" ,.;:?!-")
    q = re.sub(r"(?i)\s+(?:e|,|o)\s*$", "", q)
    # un prospetto per bilancio: "i rendiconti finanziari" -> "il rendiconto finanziario"
    for plural, singular in _COMPARISON_STATEMENT_SINGULAR:
        q = re.sub(plural, singular, q)
    return q or str(query)


def comparison_split_focus(query, years):
    """
    "X del 2024 con Y del 2025": grandezze diverse per anno.
    Restituisce {anno: focus} oppure None se la grandezza e' unica.
    """
    if len(years) != 2:
        return None
    parts = re.split(
        r"(?i)\s+(?:con|rispetto\s+a(?:i|gli|lle|l|lla)?|versus|vs\.?)\s+",
        str(query), maxsplit=1
    )
    if len(parts) != 2:
        return None
    found = []
    for part in parts:
        part_years = {int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b", part)}
        if len(part_years) != 1:
            return None
        found.append((part_years.pop(), comparison_focus(part)))
    (y1, f1), (y2, f2) = found
    if y1 == y2 or len(f1) < 8 or len(f2) < 8:
        return None
    # "quella dei premi netti Danni" -> "i premi netti Danni";
    # "quelli" da solo eredita la grandezza della prima parte
    m = re.match(r"(?i)^(?:quell[aieo]|quegli)\s+(dell['’]|dello|della|delle|degli|dei|del|di)(?:\s+|(?<=['’]))", f2)
    if m:
        f2 = _COMPARISON_PREP_TO_ARTICLE[m.group(1).lower()] + f2[m.end():]
    elif re.match(r"(?i)^(?:quell[aieo]|quegli)\b", f2):
        f2 = f1
    if re.sub(r"\W", "", f1.lower()) == re.sub(r"\W", "", f2.lower()):
        return None
    return {y1: f1, y2: f2}


# richiesta di vedere le fonti, anche al plurale o con verbi diversi
# da quelli riconosciuti dall'agente annuale
_COMPARISON_VISUAL_REQUEST = (
    r"\b(?:mostr\w*|fammi\s+vedere|fai\s+vedere|farmi\s+vedere|(?:voglio|vorrei|posso)\s+vedere|"
    r"visualizz\w*|prospett[oi]|tabell[ae]|immagin[ei]|evidenz\w*\s+original\w*|pagin[ae]\s+original\w*)\b"
)

# documenti interi (non una singola voce): si mostrano, i valori sono accessori
_COMPARISON_STATEMENT = (
    r"\b(?:stat[oi]\s+patrimonial\w*|cont[oi]\s+economic\w*|rendicont\w*(?:\s+finanziar\w*)?|"
    r"cont[oi]\s+tecnic\w*)\b"
)


def comparison_output_mode(query):
    """text | visual (prospetti + confronto) | visual_only (solo prospetti)."""
    q = normalize_text_for_metadata(query)
    if not (detect_explicit_visual_request(query) or re.search(_COMPARISON_VISUAL_REQUEST, q)):
        return "text"
    analytical = re.search(
        r"\b(?:confront\w*|compar\w*|variazion\w*|differenz\w*|calcol\w*|"
        r"commenta\w*|analizz\w*|cambiat\w*|andament\w*|evoluzion\w*|totali?|"
        r"aument\w*|diminu\w*|cresc\w*|quant\w*)\b", q
    )
    return "visual" if analytical else "visual_only"


def comparison_question_frame(query, focus=None):
    """Grandezza, perimetro, lordo/netto, operazione e formato della domanda."""
    focus = focus or comparison_focus(query)
    scope = riconosci_perimetro_domanda(focus)
    q = normalize_text_for_metadata(query)
    if re.search(r"\b(?:aument\w*|cresc\w*|diminu\w*|calat\w*|migliorat\w*|peggiorat\w*)\b", q) and "?" in str(query):
        operation = "direzione della variazione"
    elif re.search(r"\b(?:differenz\w*|variazion\w*|variat\w*|quant\w*|di\s+quanto)\b", q):
        operation = "entita' della variazione"
    elif re.search(r"\b(?:andament\w*|evol\w*|cambiat\w*)\b", q):
        operation = "andamento"
    else:
        operation = "confronto"
    statement = bool(re.search(_COMPARISON_STATEMENT, _vr_normalize(focus))) and not re.search(
        r"\b(?:risultat\w*|utile|total\w*|saldo)\b", _vr_normalize(focus))
    return {
        "metric": focus,
        "gestione": scope.get("gestione"),
        "lato": scope.get("lato"),
        "lordo_netto": comparison_asked_gross_net(focus),
        "operation": operation,
        "statement": statement,
        "output_mode": comparison_output_mode(query)
    }


def comparison_plan(query, upstream_plan=None):
    years = comparison_target_years(query, upstream_plan)
    if len(years) < 2:
        raise ValueError("Comparison: servono almeno due esercizi")

    focus = comparison_focus(query)
    focus_by_year = comparison_split_focus(query, years) or {y: focus for y in years}
    reports = comparison_available_reports()
    frame = comparison_question_frame(query, focus)

    return {
        "query": query,
        "target_years": years,
        "years_without_report": [y for y in years if y not in reports],
        "focus_query": focus,
        "focus_by_year": focus_by_year,
        "same_metric": len(set(focus_by_year.values())) == 1,
        "output_mode": frame["output_mode"],
        "frame": frame,
        "scope": riconosci_perimetro_domanda(focus),
        "upstream_plan": upstream_plan or {}
    }


# ============================================================
# 2. RECUPERO COORDINATO: STRUMENTI DEGLI AGENTI ANNUALI
# ============================================================

def _comparison_with_article(prep, phrase):
    """di + il -> del, di + i -> dei, ..."""
    contractions = {
        "il": "del", "lo": "dello", "la": "della", "i": "dei",
        "gli": "degli", "le": "delle", "l'": "dell'", "l’": "dell'"
    }
    m = re.match(r"(?i)^(il|lo|la|i|gli|le|l['’])\s*", phrase)
    if m:
        return contractions[m.group(1).lower()] + ("" if m.group(1).endswith(("'", "’")) else " ") + phrase[m.end():]
    return f"{prep} {phrase}"


def comparison_annual_query(focus, report_year, output_mode="text"):
    """
    Domanda annuale equivalente, nella forma delle domande gia'
    validate sugli agenti annuali ("A quanto ammontano ... nel 2025?",
    "Qual è il valore complessivo ... nel 2025?", "Mostrami il prospetto ...").
    """
    focus = focus.strip()
    if output_mode != "text":
        return f"Mostrami il prospetto {_comparison_with_article('di', focus)} del {report_year}."
    if re.match(r"(?i)^(?:i|gli|le)\s", focus):
        return f"A quanto ammontano {focus} nel {report_year}?"
    if re.match(r"(?i)^(?:il|lo|la|l['’])\s*", focus):
        return f"Qual è {focus} nel {report_year}?"
    return f"Qual è il valore {_comparison_with_article('di', focus)} nel {report_year}?"


def comparison_retrieve_report(spec, report_year, focus, alternative=False):
    """
    Text RAG + Description RAG annuali sul solo bilancio report_year.
    Il Text RAG riceve la domanda di valore; nelle richieste visuali
    Description RAG e resolver ricevono la domanda di prospetto.
    alternative=True: seconda formulazione, usata solo se la prima
    ricerca non ha prodotto un valore leggibile.
    """
    if alternative:
        text_query = f"{focus} nel bilancio {report_year}"
        visual_query = text_query
    else:
        text_query = comparison_annual_query(focus, report_year, "text")
        visual_query = (
            text_query if spec["output_mode"] == "text"
            else comparison_annual_query(focus, report_year, "visual")
        )
    text_result = LANGCHAIN_TOOL_REGISTRY["text_rag"].invoke({
        "query": text_query,
        "candidate_k_text": 300,
        "target_years": [int(report_year)]
    })
    description_result = LANGCHAIN_TOOL_REGISTRY["description_rag"].invoke({
        "query": visual_query,
        "k_descriptions": COMPARISON_K_DESCRIPTIONS,
        "target_years": [int(report_year)]
    })
    return {
        "report_year": int(report_year),
        "focus": focus,
        "query": visual_query,
        "text_query": text_query,
        "text_result": text_result,
        "description_result": description_result
    }


COMPARISON_PRIMARY_SECTIONS = {"Prospetti contabili"}
# relazioni di controllo: citano importi ma non sono prospetti contabili
COMPARISON_CONTROL_SECTIONS = {"Relazione Società di Revisione", "Relazione Collegio Sindacale"}


def comparison_page_section(year, page):
    rows = df_kb[(df_kb["year"].astype(int) == int(year)) & (df_kb["page"].astype(int) == int(page))]
    return str(rows["section"].iloc[0]) if len(rows) else None


def comparison_candidate_pages(spec, retrieval):
    """
    Pagine candidate per leggere il valore, in ordine di affidabilita':
    1) fonti del Text RAG nei prospetti contabili obbligatori (SP, CE),
       che per le voci di bilancio riportano il totale senza ambiguita';
    2) la pagina scelta dal resolver visuale annuale (A+B);
    3) le altre fonti del Text RAG coerenti con il perimetro (A2);
    in coda le fonti di una sola gestione se la domanda riguarda la compagnia.
    """
    year = retrieval["report_year"]
    visual_mode = "optional" if spec["output_mode"] == "text" else "required"
    scope = riconosci_perimetro_domanda(retrieval["focus"])

    primary, others, other_scope, reports_of_controls = [], [], [], []
    for doc in (retrieval["text_result"] or {}).get("retrieved_docs", []) or []:
        try:
            key = (int(doc["year"]), int(doc["page"]))
        except (KeyError, TypeError, ValueError):
            continue
        if key[0] != year:
            continue
        gestione = doc.get("scope_gestione")
        if (
            scope.get("gestione") in {"vita", "danni"}
            and gestione in {"vita", "danni"}
            and gestione != scope["gestione"]
        ):
            continue
        cand = {"year": year, "page": key[1], "origin": "text_rag_A2"}
        if doc.get("section") in COMPARISON_CONTROL_SECTIONS:
            reports_of_controls.append(cand)
        elif scope.get("gestione") == "non_specificata" and gestione in {"vita", "danni"}:
            other_scope.append(cand)
        elif doc.get("section") in COMPARISON_PRIMARY_SECTIONS:
            cand["origin"] = "text_rag_prospetto_contabile"
            primary.append(cand)
        else:
            others.append(cand)

    resolver = []
    try:
        selected = select_visual_description_page(
            query=retrieval["query"],
            text_result=retrieval["text_result"],
            description_result=retrieval["description_result"],
            visual_mode=visual_mode
        )
    except Exception as exc:
        selected = None
        print(f"Resolver {year}: {type(exc).__name__}: {str(exc)[:120]}")
    if selected and int(selected["year"]) == year:
        resolver.append({
            "year": year,
            "page": int(selected["page"]),
            "origin": "visual_resolver_AB",
            "cross_modal_support": bool(selected.get("cross_modal_support")),
            "description": selected
        })

    unique, seen = [], set()
    if resolver:
        section = comparison_page_section(year, resolver[0]["page"])
        if section in COMPARISON_CONTROL_SECTIONS:
            reports_of_controls.insert(0, resolver.pop())
    for c in primary + resolver + others + other_scope + reports_of_controls:
        if c["page"] not in seen:
            seen.add(c["page"])
            unique.append(c)
    return unique


COMPARISON_PRIMARY_RECOVERY = 3   # pagine dei prospetti contabili provate in recupero


def comparison_primary_statement_candidates(report_year, focus, exclude=()):
    """
    Recupero: stesso retrieval ibrido del Text RAG (retrieve_documents_smart_v2),
    ristretto alla sezione dei prospetti contabili del bilancio. Serve quando la
    voce e' nello Stato patrimoniale o nel Conto economico ma la pagina non
    emerge nel ranking sull'intero bilancio (OCR dei prospetti degradato).
    Se la grandezza e' il nome di una sezione del bilancio (es. "il rendiconto
    finanziario"), il recupero e' ristretto a quella sezione.
    """
    sections = {str(x) for x in df_kb[df_kb["year"].astype(int) == int(report_year)]["section"].unique()}
    named = {x for x in sections if comparison_key_tokens(x) and comparison_key_tokens(x) <= comparison_key_tokens(focus)}
    target_sections = named or COMPARISON_PRIMARY_SECTIONS
    query = comparison_annual_query(focus, report_year, "text")
    docs = retrieve_documents_smart_v2(
        query, k=300, candidate_k=300,
        intent_info=detect_query_intent_v2(query),
        target_years=[int(report_year)]
    )
    pages = []
    for doc in docs:
        page = int(doc["page"])
        if doc.get("section") not in target_sections or page in pages or page in exclude:
            continue
        # pagine di sola intestazione (copertina dei prospetti): nessun importo da leggere
        if len(re.findall(r"\d{1,3}(?:[.,]\d{3})+", comparison_page_text(report_year, page))) < 8:
            continue
        pages.append(page)
    pages = pages[:COMPARISON_PRIMARY_RECOVERY]
    # l'OCR dei prospetti e' degradato e il ranking puo' non proporre la pagina
    # giusta: si aggiunge in testa la pagina della sezione che contiene il maggior
    # numero di parole chiave della grandezza, solo se e' nettamente la prima
    lexical = comparison_lexical_page(report_year, focus, target_sections, exclude)
    if lexical is not None and lexical not in pages:
        pages = [lexical] + pages[:COMPARISON_PRIMARY_RECOVERY - 1]
    return [{"year": int(report_year), "page": p, "origin": "prospetti_contabili_recupero"} for p in pages]


def comparison_lexical_page(report_year, focus, sections, exclude=()):
    """Pagina delle sezioni indicate con piu' parole chiave della grandezza (unica prima)."""
    asked = comparison_key_tokens(focus)
    if len(asked) < 2:
        return None
    kb_year = df_kb[df_kb["year"].astype(int) == int(report_year)]
    pages = sorted({int(p) for p in kb_year[kb_year["section"].isin(sections)]["page"]})
    scores = sorted(((len(asked & comparison_key_tokens(comparison_page_text(report_year, p))), p)
                     for p in pages if p not in exclude), reverse=True)
    if not scores or scores[0][0] < len(asked) or (len(scores) > 1 and scores[1][0] == scores[0][0]):
        return None
    return scores[0][1]


# ============================================================
# 3. GROUNDING MULTIMODALE: LETTURA DEI VALORI
# ============================================================

def comparison_page_image(year, page, zoom=COMPARISON_IMAGE_ZOOM):
    os.makedirs(SOURCE_IMAGE_DIR, exist_ok=True)
    path = os.path.join(SOURCE_IMAGE_DIR, f"comparison_{year}_p{int(page):03d}_z{zoom:g}.png")
    if not os.path.isfile(path):
        image = render_pdf_page(PDF_BY_YEAR[int(year)], int(page), zoom=zoom)
        try:
            image.save(path)
        finally:
            image.close()
    return path


def comparison_page_text(year, page):
    rows = df_pages[(df_pages["year"].astype(int) == int(year)) & (df_pages["page"].astype(int) == int(page))]
    return str(rows["text"].iloc[0]) if len(rows) else ""


def comparison_companion_page(year, page):
    """
    Pagina successiva con i soli "Valori dell'esercizio precedente"
    (layout dei prospetti obbligatori: righe senza etichette).
    """
    nxt = comparison_page_text(year, int(page) + 1).casefold()
    cur = comparison_page_text(year, page).casefold()
    if "esercizio precedente" in nxt and "esercizio precedente" not in cur:
        letters = len(re.findall(r"[a-zà-ù]{4,}", nxt))
        if letters < 40:
            return int(page) + 1
    return None


def comparison_qwen(prompt, images=(), max_new_tokens=300):
    """Chiamata deterministica a Qwen (stesso schema della 15.10)."""
    content = [{"type": "image", "path": p} for p in images]
    content.append({"type": "text", "text": prompt})
    inputs = qwen_processor.apply_chat_template(
        [{"role": "user", "content": content}],
        add_generation_prompt=True, tokenize=True, return_dict=True,
        return_tensors="pt", enable_thinking=False
    ).to(qwen_model.device)
    try:
        with torch.inference_mode():
            output = qwen_model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                repetition_penalty=1.05,
                pad_token_id=qwen_processor.tokenizer.eos_token_id,
                eos_token_id=qwen_processor.tokenizer.eos_token_id
            )
        return qwen_processor.decode(
            output[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True
        ).strip()
    finally:
        del inputs
        if "output" in locals():
            del output
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def comparison_parse_json(raw):
    decoder = json.JSONDecoder()
    for i, ch in enumerate(str(raw)):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(raw[i:])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    return None


COMPARISON_READER_SKILL = """
Sei il lettore contabile del Comparison Agent.
Leggi i valori dalle IMMAGINI delle pagine originali del bilancio di
Generali Italia S.p.A.; il testo OCR e' solo un supporto e puo' contenere errori.

DOCUMENTO: Bilancio d'Esercizio {report_year} di Generali Italia.
- "Valori dell'esercizio" oppure "Esercizio {report_year}" = anno {report_year}
- "Valori dell'esercizio precedente" oppure "Esercizio {prev_year}" = anno {prev_year}
- se le colonne o il testo indicano anni espliciti, usa quegli anni.
{companion_note}
GRANDEZZA RICHIESTA: {focus}
PERIMETRO RICHIESTO: {perimeter}
ANNI DI INTERESSE: {years}

Regole:
1. Cerca la grandezza nelle tabelle e anche nel testo della pagina. Puo' comparire
   con la denominazione contabile del prospetto (es. "Utile (perdita) dell'esercizio"
   per l'utile netto, la lettera e il nome della voce nello Stato patrimoniale).
2. Se e' richiesto il totale di una voce, usa l'importo complessivo della voce
   (riga di totale o importo della voce nella colonna dei totali), non una sottovoce.
3. Rispetta il perimetro: rami Vita / rami Danni / totale della compagnia;
   lordo / netto; attivo / passivo.
4. Considera solo dati di Generali Italia, non della controllante o di altre societa'.
5. Copia il valore esattamente come stampato e indica l'unita' di misura indicata
   nell'intestazione della tabella o nel testo.
6. Riporta un valore per ogni anno che ha un importo stampato per quella grandezza
   (colonne dell'esercizio e dell'esercizio precedente, anni indicati in tabella o nel testo),
   indicando l'intestazione della colonna da cui lo leggi. Se la domanda riguarda solo
   i rami Vita o solo i rami Danni e per un anno la tabella riporta soltanto la somma
   Vita + Danni, NON riportare quell'anno.
7. NON calcolare e NON dedurre valori (ad esempio da una variazione o da una
   differenza): riporta solo numeri effettivamente stampati.
8. "found": false solo se la grandezza non compare nella pagina.

Rispondi SOLO con JSON valido:
{{"found": true,
 "table_title": "titolo del prospetto o del paragrafo",
 "row_label": "etichetta della riga o frase che contiene il valore",
 "entity": "generali_italia|altra_societa|non_chiaro",
 "gestione": "vita|danni|totale|non_applicabile",
 "lordo_netto": "lordo|netto|non_applicabile",
 "unit": "euro|migliaia_euro|milioni_euro|percentuale|numero",
 "values": [{{"year": {report_year}, "value": "...", "column": "intestazione della colonna"}}],
 "note": "massimo una frase"}}
"""


def comparison_perimeter_text(focus):
    scope = riconosci_perimetro_domanda(focus)
    parts = {
        "vita": "solo rami Vita", "danni": "solo rami Danni", "mista": "rami Vita e Danni",
        "non_specificata": "totale della compagnia (non la sola gestione Vita o Danni)"
    }
    text = parts.get(scope.get("gestione"), "totale della compagnia")
    if scope.get("lato") in {"attivo", "passivo"}:
        text += f"; voce del {scope['lato']} dello Stato patrimoniale"
    return text


# parole che non identificano la grandezza (perimetro, anni, connettivi,
# misure generiche e oggetti documentali)
_COMPARISON_GENERIC_TOKENS = {
    "totale", "totali", "complessivo", "complessiva", "complessivi", "complessive", "valore", "valori",
    "importo", "importi", "ammontare", "generali", "italia", "rami", "ramo", "vita", "danni",
    "gestione", "esercizio", "esercizi", "bilancio", "bilanci", "compagnia", "societa", "attivo",
    "attivi", "attiva", "attive", "passivo", "passivi", "passiva", "passive", "lordo", "lordi", "lorda",
    "lorde", "netto", "netti", "netta", "nette", "voce", "voci", "dato", "dati", "anno", "anni", "fine",
    "prospetto", "prospetti", "tabella", "tabelle", "relativo", "relativi", "relativa", "relative",
    "delle", "degli", "della", "dello", "dei", "del", "dal", "nel", "nei", "nella", "per", "con",
    "alla", "alle", "agli", "sul", "sui", "che", "una", "uno", "gli", "verso", "quello", "quella",
    "quelli", "quelle", "tre", "due"
}


def _comparison_stem(word):
    """Radice di una parola: "premi"/"premio" -> "prem", "tecniche" -> "tecnic";
    "patrimonio" e "patrimoniale" restano distinte."""
    w = re.sub(r"[aeiou]+$", "", _vr_normalize(word))
    return re.sub(r"(?<=[cg])h$", "", w)


_COMPARISON_GENERIC_STEMS = {_comparison_stem(w) for w in _COMPARISON_GENERIC_TOKENS}
# parole senza contenuto (articoli, preposizioni, nome della societa')
_COMPARISON_STOP_STEMS = {_comparison_stem(w) for w in (
    "delle degli della dello dei del dal nel nei nella per con alla alle agli sul sui che una uno gli "
    "generali italia compagnia societa".split())}


def comparison_asked_gross_net(focus):
    """lordo / netto richiesto esplicitamente (esclude "utile netto", "patrimonio netto")."""
    q = re.sub(r"(?i)\b(?:utile|patrimonio|risultato|attivo|reddito)\s+nett\w*", " ", str(focus))
    if re.search(r"(?i)\bal\s+netto\b|\bnett[oiea]\b", q):
        return "netto"
    if re.search(r"(?i)\bal\s+lordo\b|\blord[oiea]\b", q):
        return "lordo"
    return None


def comparison_key_tokens(text):
    """Radici delle parole che identificano la grandezza (parole intere, non prefissi)."""
    return {
        s for s in (_comparison_stem(t) for t in re.findall(r"[a-z]{3,}", _vr_normalize(text)))
        if len(s) >= 3 and s not in _COMPARISON_GENERIC_STEMS
    }


_COMPANION_NOTE = (
    "La SECONDA immagine e' la pagina successiva dello stesso prospetto con i\n"
    "\"Valori dell'esercizio precedente\" (anno {prev_year}): le righe hanno la stessa\n"
    "posizione verticale della prima pagina, che contiene le etichette.\n"
)

_UNIT_FACTORS = {
    "euro": Decimal(1), "migliaia_euro": Decimal(1000), "milioni_euro": Decimal(1000000),
    "percentuale": Decimal(1), "numero": Decimal(1)
}


def comparison_parse_amount(raw):
    """Numero in formato italiano (o con punto decimale) -> Decimal."""
    # lo zero numerico del JSON (0) e' un importo, non un valore vuoto
    s = ("" if raw is None else str(raw)).strip().replace("−", "-").replace("%", "")
    negative = s.startswith("-") or (s.startswith("(") and s.endswith(")"))
    s = re.sub(r"[^0-9,.]", "", s)
    if not s:
        raise ValueError("valore vuoto")
    if "," in s and "." in s:
        s = s.replace(".", "").replace(",", ".")
    elif "," in s:
        s = s.replace(",", ".") if len(s.split(",")[-1]) != 3 else s.replace(",", "")
    elif "." in s:
        parts = s.split(".")
        if len(parts) > 2 or len(parts[-1]) == 3:
            s = s.replace(".", "")
    value = Decimal(s)
    return -value if negative else value


def comparison_year_printed(year, text):
    """L'anno e' stampato come parola a se' (non come cifre dentro un importo)."""
    return re.search(rf"(?<![\d.,]){int(year)}(?![\d.,]\d)", str(text or "")) is not None


def comparison_digits(text):
    return re.sub(r"\D", "", str(text or ""))


def comparison_ocr_supports(value, page_text):
    """
    Il numero letto sull'immagine compare nel testo OCR della pagina?
    L'OCR in cache puo' sbagliare qualche cifra: per i numeri lunghi si
    ammettono 1-2 cifre diverse a parita' di lunghezza.
    """
    digits = comparison_digits(value)
    if len(digits) < 2:
        return False
    tokens = {
        comparison_digits(m.group(0))
        for m in re.finditer(r"\d{1,3}(?:[.,\s]\d{3})+(?:,\d+)?|\d+(?:,\d+)?", str(page_text))
    }
    if digits in tokens:
        return True
    if len(digits) >= 6 and digits in comparison_digits(page_text):
        return True
    max_diff = 2 if len(digits) >= 8 else (1 if len(digits) >= 5 else 0)
    if max_diff and any(
        len(t) == len(digits) and sum(a != b for a, b in zip(t, digits)) <= max_diff
        for t in tokens
    ):
        return True
    # l'OCR spezza o fonde i numeri (separatori persi o letti come cifre,
    # codice di riga attaccato all'importo): confronto sulla sequenza di cifre
    # di ogni zona numerica, con una finestra della stessa lunghezza
    if len(digits) < 7:
        return False
    for chunk in re.findall(r"\d[\d.,'’:;_\s]*\d", str(page_text)):
        seq = comparison_digits(chunk)
        for i in range(0, len(seq) - len(digits) + 1):
            if sum(a != b for a, b in zip(seq[i:i + len(digits)], digits)) <= max_diff:
                return True
    return False


# righe di riporto dei prospetti su due pagine: subtotale di pagina, non una voce
# solo l'etichetta di riporto (non "Riporto premi", componente delle riserve matematiche)
_COMPARISON_CARRY_ROW = r"^\W*(?:totale\s+)?(?:da\s+riportare|a\s+riportare|riporto)\W*$"


def comparison_carry_amounts(year, page):
    """
    Importi delle righe di riporto di una pagina dei prospetti contabili,
    ricavati dall'OCR: il "riporto" in testa (importo prima della prima voce,
    es. "E. FONDI PER RISCHI E ONERI") e il "da riportare" della pagina e di
    quella precedente (che coincide con il riporto). Servono a scartare il
    subtotale di pagina letto al posto della voce.
    """
    if comparison_page_section(year, page) not in COMPARISON_PRIMARY_SECTIONS:
        return []
    found = []
    text = comparison_page_text(year, page)
    first_item = re.search(r"\b[A-I]\.\s+[A-Z][A-Z' ]{3,}", text)
    if first_item and first_item.start() < 400:
        found += re.findall(r"\d{1,3}(?:[.,]\d{3}){2,}", text[:first_item.start()])
    for p in (int(page) - 1, int(page)):
        t = comparison_page_text(year, p)
        for m in re.finditer(r"(?i)\briportare\b", t):
            found += re.findall(r"\d{1,3}(?:[.,]\d{3}){2,}", t[m.end():m.end() + 60])[:1]
    return [Decimal(comparison_digits(a)) for a in found if comparison_digits(a)]


def _comparison_scope_words(text):
    t = _vr_normalize(text)
    return {g for g in ("vita", "danni") if re.search(rf"\b{g}\b", t)}


def comparison_reading_identity(focus, data, page_text=""):
    """
    La lettura riguarda la grandezza richiesta?  -> (esito, motivo)
    row / title : la grandezza compare nella riga o nel titolo del prospetto;
    title_only_specific_row : solo nel titolo, la riga ha un nome diverso
                  (annotato: le etichette di riga del lettore sono spesso
                  imprecise anche quando il valore e' giusto, vedi v8);
    page_context: la riga ne contiene una parte e il resto e' nelle
                  intestazioni della pagina (voci gerarchiche, es. "a) per
                  premi dell'esercizio" sotto "Crediti ... Assicurati") -> ambiguo;
    note_only   : solo nella nota del lettore, cioe' nella sua stessa
                  giustificazione -> valore ambiguo;
    none        : riga e prospetto riguardano un'altra voce -> scartata.
    """
    if not isinstance(data, dict):
        return "none", "risposta del lettore non valida"
    tokens = comparison_key_tokens
    core = tokens(focus)
    need = (len(core) + 1) // 2           # almeno meta' dei termini
    if not core:
        # grandezza di sole parole generiche ("il totale dell'attivo"):
        # devono comparire tutte nella riga o nel titolo
        def tokens(text):
            return {s for s in (_comparison_stem(t) for t in re.findall(r"[a-z]{3,}", _vr_normalize(text)))
                    if len(s) >= 3 and s not in _COMPARISON_STOP_STEMS}
        core = tokens(focus)
        need = len(core)
        if not core:
            return "row", "grandezza senza termini specifici"
    row_t = tokens(data.get("row_label", ""))
    title_t = tokens(data.get("table_title", ""))
    hit_row, hit_title = core & row_t, core & title_t
    if len(hit_row | hit_title) >= need:
        if not hit_row and row_t:
            return ("title_only_specific_row",
                    f"grandezza solo nel titolo; riga '{data.get('row_label')}' con un nome diverso (possibile sottovoce)")
        return ("row" if len(hit_row) >= need else "title"), "grandezza riconosciuta nella riga o nel titolo"
    # la riga non deve nominare altro (es. "Assicurati e terzi per somme da recuperare")
    if (hit_row | hit_title) and page_text and not (row_t - core) \
            and (core - hit_row - hit_title) <= comparison_key_tokens(page_text):
        return "page_context", (f"riga '{data.get('row_label')}' riconosciuta solo con le intestazioni "
                                f"della pagina (voce gerarchica)")
    if not (hit_row | hit_title) and len(core & tokens(data.get("note", ""))) >= need:
        return "note_only", "grandezza riconosciuta solo nella nota del lettore"
    return "none", (f"riga/prospetto di un'altra voce (attesi {sorted(core)}, "
                    f"letti {sorted(row_t | title_t)})")


def comparison_assess_reading(data, report_year, pages, focus, companion=False):
    """
    Valuta una lettura considerando insieme grandezza (riga e titolo),
    perimetro (titolo, riga, colonna ed etichetta del lettore), lordo/netto,
    lato dello Stato patrimoniale, societa', anno, colonna e unita'.
    Nessun valore o pagina codificati.

    Esito (decision["status"]):
    - accepted  -> record "verified";
    - ambiguous -> record "ambiguous" (usati solo in mancanza di un valore
                   verificato e mai per calcolare variazioni);
    - rejected  -> nessun record: incompatibilita' contabile esplicita;
    - empty     -> grandezza non trovata nella pagina.
    I motivi di ogni decisione sono registrati.  -> (records, decision)
    """
    decision = {"status": "empty", "identity": None, "reasons": [], "items": []}

    def reject(reason):
        decision["status"] = "rejected"
        decision["reasons"].append(reason)
        return [], decision

    if not isinstance(data, dict):
        decision["reasons"].append("risposta del lettore non in JSON")
        return [], decision
    page_texts = " ".join(comparison_page_text(report_year, p) for p in pages)
    # grandezza non trovata: conta solo il titolo del prospetto (la riga e la nota
    # possono contenere la spiegazione del lettore, es. "non presente: ...")
    found_data = data.get("found") is not False and bool(data.get("values"))
    probe = data if found_data else {"table_title": data.get("table_title", "")}
    decision["identity"] = comparison_reading_identity(focus, probe, page_texts)[0]
    if data.get("found") is False or not data.get("values"):
        decision["reasons"].append("grandezza non trovata nella pagina")
        return [], decision

    row_label, title = str(data.get("row_label", "")), str(data.get("table_title", ""))
    row = _vr_normalize(row_label)
    label = _vr_normalize(f"{row_label} {title}")
    asked_text = _vr_normalize(focus)
    ambiguity = []

    # 1. GRANDEZZA: riga e titolo del prospetto (radici di parola)
    identity, why = comparison_reading_identity(focus, data, page_texts)
    if identity == "none":
        return reject(why)
    # grandezza solo nel titolo e riga con un altro nome: puo' essere una
    # sottovoce o un'altra riga del prospetto; da sola non basta per "verified"
    if identity in {"note_only", "page_context", "title_only_specific_row"}:
        ambiguity.append(why)
    if re.search(_COMPARISON_CARRY_ROW, row):
        return reject("riga di riporto (subtotale di pagina, non la voce)")
    # "Altri ratei e risconti", "Altre riserve tecniche": per nome e' la
    # componente residuale della voce. L'etichetta del lettore puo' pero'
    # essere sbagliata anche quando l'importo e' il totale (v8): valore ambiguo.
    if re.search(r"\baltr[ieao]\b", row) and not re.search(r"\baltr[ieao]\b", asked_text):
        ambiguity.append(f"riga '{row_label}': possibile sottovoce residuale della voce richiesta")

    # 2. PERIMETRO Vita / Danni / compagnia: titolo e riga del prospetto
    #    prevalgono sull'etichetta del lettore
    scope = riconosci_perimetro_domanda(focus)
    asked = scope.get("gestione")
    gestione = str(data.get("gestione", "")).casefold()
    table_scope = _comparison_scope_words(f"{title} {row_label}")
    exclusive = asked in {"vita", "danni"} and table_scope == {asked}
    if asked == "non_specificata":
        if len(table_scope) == 1:
            return reject(f"prospetto della sola gestione {next(iter(table_scope))}; richiesta la compagnia")
        if gestione in {"vita", "danni"}:
            return reject(f"il lettore indica la sola gestione {gestione}; richiesta la compagnia")
    elif asked in {"vita", "danni"}:
        other = ({"vita", "danni"} - {asked}).pop()
        if table_scope == {other}:
            return reject(f"prospetto della gestione {other}; richiesta {asked}")
        if gestione in {other, "totale"} and not exclusive:
            return reject(f"il lettore indica gestione '{gestione}'; richiesta {asked}")
        if gestione == other:
            ambiguity.append(f"il lettore indica gestione {other} in un prospetto dei soli rami {asked}")
        elif gestione == "totale":
            decision["reasons"].append(f"'totale' di un prospetto dei soli rami {asked}")

    # 3. LORDO / NETTO
    gross_net = comparison_asked_gross_net(focus)
    read_gn = str(data.get("lordo_netto", "")).casefold()
    if gross_net and read_gn in {"lordo", "netto"} and read_gn != gross_net:
        return reject(f"lettura {read_gn}, richiesto {gross_net}")
    # grandezze "nette" (come nel filtro della 15.12) solo se richieste
    if gross_net != "netto" and re.search(r"\b(?:riserv\w*\s+tecnic\w*|premi|sinistri)\s+nett", label):
        return reject("grandezza al netto della riassicurazione, non richiesta")

    # 4. LATO dello Stato patrimoniale (es. ratei e risconti attivi / passivi);
    #    se la domanda non lo indica, lo indica la natura della voce:
    #    i crediti sono nell'attivo, i debiti nel passivo
    table_lato = _vr_lato(_vr_normalize(title))
    asked_lato = scope.get("lato")
    if asked_lato not in {"attivo", "passivo"}:
        credit, debit = re.search(r"\bcredit", asked_text), re.search(r"\bdebit", asked_text)
        asked_lato = "attivo" if credit and not debit else ("passivo" if debit and not credit else None)
    if asked_lato in {"attivo", "passivo"} and table_lato in {"attivo", "passivo"} and table_lato != asked_lato:
        return reject(f"prospetto del {table_lato}; richiesta una voce del {asked_lato}")

    # 5. SOCIETA', VOCI DISTINTE CON LO STESSO NOME, DATI RETTIFICATI, AGGREGATI
    # dati di un'altra societa': prospetto riepilogativo della controllante
    # (art. 2497-bis c.c., "direzione e coordinamento")
    page_lower = " ".join(_vr_normalize(comparison_page_text(report_year, p))[:1500] for p in pages)
    if re.search(r"direzione\s+e\s+coordinamento", label + " " + page_lower):
        return reject("prospetto della controllante (direzione e coordinamento)")
    # fondi pensione gestiti: perimetro distinto da quello della compagnia
    if re.search(r"\bfond[oi]\s+pension\w*", label) and not re.search(r"\bfond[oi]\s+pension", asked_text):
        return reject("perimetro dei fondi pensione gestiti")
    # voci distinte con lo stesso nome: quote cedute ai riassicuratori e
    # riserve di classe D (rischio sopportato dagli assicurati)
    # "al netto delle cessioni" descrive un importo netto, non la quota ceduta
    # (anche "al netto dei recuperi e delle cessioni in riassicurazione")
    row_no_net = re.sub(r"\bal\s+netto\b[^,;:]{0,40}?\bcession\w*", " ", row)
    for qualifier, reason in ((r"\b(?:a\s+carico\s+dei\s+riassicuratori|cedut\w*|cession\w*)", "quota ceduta ai riassicuratori"),
                              (r"\brischio\s+dell['’ ]?\s*investimento\s+(?:e|è)\s+sopportato", "riserve di classe D")):
        if re.search(qualifier, row_no_net) and not re.search(qualifier, asked_text):
            return reject(f"{reason}, non richiesta")
    # importo al netto della riassicurazione: escluso se si chiede il lordo,
    # da confermare se la domanda non specifica lordo/netto
    if row_no_net != row and gross_net != "netto":
        if gross_net == "lordo":
            return reject("importo al netto delle cessioni; richiesto il lordo")
        ambiguity.append("importo al netto delle cessioni in riassicurazione; la domanda non specifica lordo/netto")
    # prospetti della classe D (contratti con prestazioni connesse a fondi di
    # investimento e indici di mercato): perimetro distinto da quello della compagnia
    class_d = r"\bprestazioni\s+(?:sono\s+)?connesse\s+con\s+fondi|\brischio\s+dell['’ ]?\s*investimento\s+(?:e|è)\s+sopportato|\bclasse\s+d\b"
    if re.search(class_d, label) and not re.search(class_d, asked_text):
        return reject("perimetro della classe D (rischio sopportato dagli assicurati)")
    # prospetto delle quote cedute (es. "D bis. Riserve tecniche a carico dei riassicuratori")
    if re.search(r"\ba\s+carico\s+dei\s+riassicuratori\b", _vr_normalize(title)) \
            and not re.search(r"riassicurator", asked_text):
        return reject("prospetto delle quote a carico dei riassicuratori, non richiesto")
    # come nell'A+B: le riserve tecniche si leggono nello Stato patrimoniale,
    # non nel conto tecnico (dove compaiono come variazioni)
    # (qualsiasi riserva: tecniche, matematiche, premi, sinistri)
    asks_reserve = _vr_query_info(focus).get("tema") == "riserve" or re.search(r"\briserv", asked_text)
    if asks_reserve and not re.search(r"\bvariazion", asked_text) \
            and re.search(r"\bcont[oi]\s+(?:tecnic|economic)\w*\b", label):
        return reject("riserve lette nel conto economico (variazioni, non consistenze)")
    # riserve tecniche in un prospetto dell'attivo = quote a carico dei riassicuratori
    if (_vr_query_info(focus).get("tema") == "riserve"
            and _vr_lato(_vr_normalize(title)) == "attivo"
            and not re.search(r"\b(?:attiv\w*|riassicurator\w*|cedut\w*)", asked_text)):
        return reject("riserve nell'attivo (quote dei riassicuratori)")
    # dati rettificati o pro-forma non sono il valore di bilancio
    adjusted = r"\b(?:aggiornat\w*|pro[\s-]?forma|rideterminat\w*|riesposto|sulla\s+base\s+della\s+proposta)\b"
    generic_row = not comparison_key_tokens(row) or re.fullmatch(r"\W*totale\W*", row or "")
    adjusted_text = row + (" " + _vr_normalize(title) if generic_row else "")
    if re.search(adjusted, adjusted_text) and not re.search(adjusted, asked_text):
        return reject("dato rettificato o pro-forma")
    # la variazione di una voce (flusso di conto economico) non e' la voce
    if re.search(r"\bvariazion", row) and not re.search(r"\bvariazion", asked_text):
        return reject("riga di variazione, non la consistenza della voce")
    # aggregato che include la voce richiesta (es. "totale passivo e patrimonio netto")
    if re.search(r"\btotale\s+(?:dell['’ ]\s*)?(?:attivo|passivo)\b", label) and not re.search(r"\b(?:attiv|passiv)", asked_text):
        return reject("aggregato (totale attivo/passivo) che include la voce")

    # 6. UNITA'
    unit = str(data.get("unit", "")).casefold().strip()
    unit = {"eur": "euro", "thousand_eur": "migliaia_euro", "%": "percentuale"}.get(unit, unit)
    if unit not in _UNIT_FACTORS:
        unit = "non_chiaro"

    entity = str(data.get("entity", "non_chiaro")).casefold()
    page_texts = " ".join(comparison_page_text(report_year, p) for p in pages)
    # lettura con la pagina "esercizio precedente": vale solo quell'esercizio,
    # e le sue cifre devono comparire nella pagina successiva
    support_text = comparison_page_text(report_year, pages[-1]) if companion else page_texts

    # unita' dichiarata da Qwen ma assente dalla pagina: i prospetti
    # obbligatori sono in euro e non riportano "migliaia" o "milioni"
    # (solo per importi di 10+ cifre, implausibili in migliaia: l'OCR puo'
    # storpiare la parola "migliaia" nelle intestazioni)
    lowered = page_texts.casefold()
    long_values = all(len(comparison_digits(i.get("value"))) >= 10
                      for i in data.get("values") or [] if isinstance(i, dict))
    if long_values and unit == "migliaia_euro" and "migl" not in lowered:
        unit = "euro"
    if long_values and unit == "milioni_euro" and "milioni" not in lowered and "mln" not in lowered:
        unit = "euro"
    # caso inverso: importo letto "in euro" su una tabella di nota che dichiara
    # "in migliaia (di euro)"; i prospetti contabili sono in euro e restano esclusi
    short_values = all(len(comparison_digits(i.get("value"))) <= 9
                       for i in data.get("values") or [] if isinstance(i, dict))
    if unit == "euro" and short_values and re.search(r"\bin\s+migliaia\b", lowered) \
            and comparison_page_section(report_year, pages[0]) not in COMPARISON_PRIMARY_SECTIONS:
        unit = "migliaia_euro"

    def column_scope(item):
        column = str(item.get("column") or "").casefold()
        return _comparison_scope_words(column), bool(re.search(r"\btotal", column))

    # 7. COLONNE: piu' valori per lo stesso anno (una colonna per componente):
    #    vale la colonna della gestione richiesta o, altrimenti, quella del totale
    items = [i for i in (data.get("values") or []) if isinstance(i, dict)]
    by_year = {}
    for item in items:
        by_year.setdefault(str(item.get("year")), []).append(item)
    items = []
    for year_key, group in by_year.items():
        if len(group) == 1:
            items += group
            continue
        own = [i for i in group if column_scope(i)[0] == {asked}] if asked in {"vita", "danni"} else []
        totals = [i for i in group if column_scope(i)[1]]
        if len(own) == 1:
            items += own
        elif len(totals) == 1:
            items += totals
        else:
            decision["items"].append({"year": year_key, "values": [str(i.get("value")) for i in group],
                                      "esito": "scartato: piu' valori per l'esercizio senza una colonna di totale"})

    # 8. ANNO, SOCIETA', COLONNA E SUPPORTO OCR DI OGNI VALORE
    records = []
    for item in items:
        outcome = {"year": item.get("year"), "value": str(item.get("value")), "column": str(item.get("column") or "")}
        decision["items"].append(outcome)
        try:
            year = int(item.get("year"))
            amount = comparison_parse_amount(item.get("value"))
        except (TypeError, ValueError, InvalidOperation, AttributeError):
            outcome["esito"] = "scartato: valore non numerico"
            continue

        # un bilancio non contiene esercizi successivi; un esercizio
        # diverso da {R, R-1} e' accettato solo se la pagina lo riporta.
        if year > report_year:
            outcome["esito"] = "scartato: esercizio successivo al bilancio"
            continue
        if companion and year != report_year - 1:
            outcome["esito"] = "scartato: la pagina 'esercizio precedente' vale solo per l'anno precedente"
            continue
        # esercizio precedente in una sola pagina: la pagina deve riportarlo
        if not companion and year == report_year - 1 and not comparison_year_printed(year, page_texts) \
                and "precedente" not in page_texts.casefold():
            outcome["esito"] = "scartato: esercizio precedente non stampato nella pagina"
            continue
        if year < report_year - 1 and not comparison_year_printed(year, page_texts):
            outcome["esito"] = "scartato: esercizio non stampato nella pagina"
            continue
        if entity == "altra_societa":
            outcome["esito"] = "scartato: dato di un'altra societa'"
            continue

        # colonna di un perimetro diverso da quello richiesto; la colonna
        # "Totale" vale per una sola gestione solo se il prospetto e' di
        # quella gestione (es. sintesi dei soli rami Vita)
        col_scope, col_total = column_scope(item)
        if asked in {"vita", "danni"}:
            if col_scope and asked not in col_scope:
                outcome["esito"] = f"scartato: colonna di un'altra gestione ({item.get('column')})"
                continue
            if col_total and not col_scope and not exclusive:
                outcome["esito"] = "scartato: colonna 'Totale' (Vita + Danni) per una sola gestione"
                continue
        if asked == "non_specificata" and len(col_scope) == 1 and not col_total:
            outcome["esito"] = f"scartato: colonna della sola gestione {next(iter(col_scope))}"
            continue

        # importo del riporto / da riportare (subtotale di pagina) letto come voce
        carry = comparison_carry_amounts(report_year, pages[0])
        if any(abs(abs(amount) - c) <= c * Decimal("0.001") for c in carry if c):
            outcome["esito"] = "scartato: importo della riga di riporto (subtotale di pagina)"
            continue

        ocr_support = comparison_ocr_supports(item.get("value"), support_text)
        # un esercizio diverso da quello del bilancio (colonna di confronto)
        # e' accettato solo se le sue cifre sono stampate nella pagina:
        # evita valori dedotti da variazioni o differenze. Sulla pagina dei
        # soli "valori dell'esercizio precedente" (nessun testo da cui dedurre)
        # un valore non confermato dall'OCR resta ambiguo.
        item_ambiguity = []
        if year != report_year and not ocr_support:
            if not companion:
                outcome["esito"] = "scartato: cifre dell'esercizio di confronto non presenti nell'OCR"
                continue
            item_ambiguity.append("cifre dell'esercizio precedente non confermate dall'OCR della pagina")
        status = "ambiguous" if (ambiguity or item_ambiguity) else "verified"
        outcome["esito"] = "ambiguo" if status == "ambiguous" else "verificato"
        records.append({
            "year": year,
            "value_raw": str(item.get("value")),
            "amount": amount,
            "unit": unit,
            "base_amount": amount * _UNIT_FACTORS.get(unit, Decimal(1)),
            "row_label": row_label,
            "table_title": title,
            "entity": entity,
            "gestione": str(data.get("gestione", "non_applicabile")).casefold(),
            "lordo_netto": str(data.get("lordo_netto", "non_applicabile")).casefold(),
            "report_year": int(report_year),
            "pages": [int(p) for p in pages],
            "ocr_support": ocr_support,
            "column": str(item.get("column") or ""),
            "focus": focus,
            "status": status,
            "reasons": list(ambiguity) + item_ambiguity
        })

    decision["reasons"] += ambiguity
    if records:
        decision["status"] = "accepted" if all(r["status"] == "verified" for r in records) else "ambiguous"
    else:
        decision["status"] = "rejected"
        if not decision["reasons"]:
            decision["reasons"].append("nessun valore utilizzabile (vedi esiti dei singoli valori)")
    return records, decision


def comparison_validate_reading(data, report_year, pages, focus, companion=False):
    """Record utilizzabili di una lettura (vedi comparison_assess_reading)."""
    return comparison_assess_reading(data, report_year, pages, focus, companion=companion)[0]


def comparison_read_page(spec, report_year, page, focus, with_companion=False):
    pages = [int(page)]
    companion = comparison_companion_page(report_year, page) if with_companion else None
    if with_companion and companion is None:
        return {"pages": pages, "records": [], "raw": None, "skipped": "no_companion"}
    if companion:
        pages.append(companion)

    images = [comparison_page_image(report_year, p) for p in pages]
    ocr = "\n\n".join(
        f"[OCR pagina {p}]\n{comparison_page_text(report_year, p)[:2500]}" for p in pages
    )
    prompt = COMPARISON_READER_SKILL.format(
        report_year=report_year,
        prev_year=report_year - 1,
        companion_note=_COMPANION_NOTE.format(prev_year=report_year - 1) if companion else "",
        focus=focus,
        perimeter=comparison_perimeter_text(focus),
        years=", ".join(map(str, spec["target_years"]))
    ) + "\n" + ocr + "\n\nJSON:"

    raw = comparison_qwen(prompt, images=images, max_new_tokens=COMPARISON_READ_TOKENS)
    data = comparison_parse_json(raw)
    records, decision = comparison_assess_reading(data, report_year, pages, focus, companion=bool(companion))
    return {
        "pages": pages,
        "images": images,
        "raw": raw,
        "data": data,
        "records": records,
        "decision": decision
    }


_COMPARISON_PAGE_WORDS = {}


def _comparison_page_words(year, page):
    key = (int(year), int(page))
    if key not in _COMPARISON_PAGE_WORDS:
        _COMPARISON_PAGE_WORDS[key] = set(re.findall(r"[a-zà-ù]{4,}", comparison_page_text(year, page).casefold()))
    return _COMPARISON_PAGE_WORDS[key]


def comparison_sibling_page(src_year, src_page, target_year):
    """
    Pagina dello stesso prospetto o della stessa tabella nel bilancio target_year:
    la pagina della stessa sezione con le parole piu' simili (etichette di riga
    e intestazioni si ripetono da un bilancio all'altro). Accettata solo se
    nettamente piu' simile delle altre. Nessuna pagina codificata.
    """
    src_words = _comparison_page_words(src_year, src_page)
    if len(src_words) < 15:
        return None
    section = comparison_page_section(src_year, src_page)
    pages = sorted({int(p) for p in df_pages[df_pages["year"].astype(int) == int(target_year)]["page"]})
    scores = []
    for p in pages:
        if section and comparison_page_section(target_year, p) not in {section, None}:
            continue
        w = _comparison_page_words(target_year, p)
        if w:
            scores.append((len(src_words & w) / len(src_words | w), p))
    scores.sort(reverse=True)
    if not scores or scores[0][0] < 0.2:
        return None
    if len(scores) > 1 and scores[0][0] < 1.5 * scores[1][0]:
        return None
    return scores[0][1]


def comparison_read_any(spec, report_year, page, focus, with_companion=False):
    """Lettore della pagina: strutturato (15.12A) o a riga singola (v10)."""
    if COMPARISON_DUAL_READER and "comparison_dual_read" in globals():
        return comparison_dual_read(spec, report_year, page, focus, with_companion=with_companion)
    if COMPARISON_STRUCTURED_READER and "comparison_structured_read" in globals():
        return comparison_structured_read(spec, report_year, page, focus, with_companion=with_companion)
    return comparison_read_page(spec, report_year, page, focus, with_companion=with_companion)


# ============================================================
# 4. COPERTURA DEGLI ESERCIZI
# ============================================================

def comparison_reports_for_year(year):
    """
    Bilanci che possono contenere l'esercizio: il bilancio dello
    stesso anno e, come alternativa, quello successivo (colonna
    "esercizio precedente").
    """
    reports = comparison_available_reports()
    return [r for r in (year, year + 1) if r in reports]


def comparison_report_for_year(year):
    found = comparison_reports_for_year(year)
    return found[0] if found else None


def comparison_collect_evidence(spec, show_plan=True, state=None, years=None, recheck=False):
    """
    Copre gli esercizi richiesti con il minor numero di fonti:
    ogni lettura registra tutti gli anni presenti nel prospetto,
    quindi un prospetto comparativo copre piu' esercizi.

    Per un esercizio non ancora coperto, in ordine:
    1. bilancio dello stesso anno: candidate di comparison_candidate_pages;
    2. stesso bilancio, seconda formulazione della domanda;
    3. bilancio successivo: colonna "esercizio precedente" delle fonti gia'
       lette (anche su pagina separata), poi le sue candidate.

    state conserva retrieval e letture gia' fatte: un secondo giro (anni con
    valori anomali, vedi comparison_agent) non ripete letture gia' eseguite.
    recheck=True: gli anni indicati vengono cercati anche se gia' coperti, e
    la ricerca si ferma solo su una fonte NUOVA che li verifica.
    """
    state = state if state is not None else {"retrievals": {}, "readings": [], "records": [], "banned": set()}
    retrievals, readings, records, banned = state["retrievals"], state["readings"], state["records"], state["banned"]
    second_round = years is not None
    years = years or spec["target_years"]

    def usable(rec):
        return (rec["report_year"], tuple(rec["pages"]), rec["year"]) not in banned

    # un esercizio e' coperto solo da un valore verificato: un valore ambiguo
    # non interrompe la ricerca e resta disponibile se non si trova di meglio
    covered = {r["year"] for r in records if usable(r) and r.get("status", "verified") == "verified"}
    previous_readings = {id(r) for r in readings} if recheck else set()

    def get_retrieval(report, focus, alternative):
        key = (report, focus, alternative)
        if key not in retrievals:
            retrieval = comparison_retrieve_report(spec, report, focus, alternative=alternative)
            retrieval["candidates"] = comparison_candidate_pages(spec, retrieval)
            retrievals[key] = retrieval
        return retrievals[key]

    budget = {}   # esercizio -> letture nuove ancora ammesse dopo il primo valore trovato

    def read(report, page, focus, origin, with_companion=False):
        n_pages = 2 if with_companion else 1
        done = next((r for r in readings if r["report_year"] == report and r["pages"][0] == page
                     and len(r["pages"]) == n_pages and r["focus"] == focus), None)
        if done:
            return done, False
        if current_year[0] in budget:
            if budget[current_year[0]] <= 0:
                return None, False
            budget[current_year[0]] -= 1
        reading = comparison_read_any(spec, report, page, focus, with_companion=with_companion)
        if reading.get("raw") is None:
            return None, False
        reading.update({"report_year": report, "focus": focus,
                        "origin": origin + ("+companion" if with_companion else "")})
        readings.append(reading)
        # primo valore per l'esercizio (anche da confermare): da qui un budget di letture
        if current_year[0] is not None and current_year[0] not in budget and any(
                r["year"] == current_year[0] for r in reading["records"]):
            budget[current_year[0]] = COMPARISON_CONFIRM_BUDGET
        return reading, True

    def has_year(reading, year):
        if id(reading) in previous_readings:
            return False
        if any(r["year"] == year and usable(r) and r.get("status", "verified") == "verified"
               for r in reading["records"]):
            return True
        # solo prospetti: basta la pagina pertinente del bilancio dell'esercizio,
        # anche se nessun importo e' stato verificato (la si mostra)
        return (spec["output_mode"] == "visual_only" and reading["report_year"] == year
                and len(reading["pages"]) == 1 and comparison_pertinent_page(spec, reading))

    def sibling_candidates(year, focus):
        """Pagine gemelle (bilancio dell'esercizio, altrimenti il successivo) delle fonti verificate."""
        out, seen = [], set()
        sources = [r for r in records if usable(r) and r.get("status", "verified") == "verified"
                   and r["year"] != year and r.get("focus") == focus and len(r["pages"]) >= 1]
        sources.sort(key=lambda r: (not comparison_is_primary(r), len(r["pages"])))
        for r in sources:
            for report in comparison_reports_for_year(year):
                page = comparison_sibling_page(r["report_year"], r["pages"][0], report)
                if page is None or (report, page) in seen:
                    continue
                if any(rd["report_year"] == report and rd["pages"][0] == page and rd["focus"] == focus
                       for rd in readings):
                    continue
                seen.add((report, page))
                out.append((report, page, "pagina_gemella"))
                break
            if out:
                break
        return out[:1]

    current_year = [None]
    for year in sorted(years, reverse=True):
        if year in covered and not recheck:
            continue
        current_year[0] = year
        if any(r["year"] == year and usable(r) for r in records):
            budget.setdefault(year, COMPARISON_CONFIRM_BUDGET)
        focus = spec["focus_by_year"][year]
        attempts, log = [], []

        plan_steps = []
        for report in comparison_reports_for_year(year):
            # secondo giro (valori anomali): prima i prospetti contabili,
            # perche' le candidate del Text RAG hanno gia' dato un valore errato
            if second_round:
                plan_steps += [(report, "prospetti"), (report, False)]
            else:
                plan_steps += [(report, False), (report, "prospetti")]
            if report == year:
                plan_steps.append((report, True))

        # pagina gemella delle fonti gia' verificate per altri esercizi
        # (stesso prospetto: omogeneita' tra gli anni e recupero quando la
        # ricerca del bilancio non la propone)
        if COMPARISON_SIBLING_PAGES:
            for report, page, origin in sibling_candidates(year, focus):
                reading, _ = read(report, page, focus, origin, with_companion=(report == year + 1))
                if reading is not None:
                    attempts.append(reading)
                    log.append(f"bil.{report}: pagina gemella {page}")
                    if has_year(reading, year):
                        break

        for report, alternative in plan_steps:
            if any(has_year(a, year) for a in attempts):
                break
            # fonti gia' lette del bilancio successivo: colonna esercizio precedente
            if report == year + 1 and alternative is False:
                for prev in [r for r in list(readings) if r["report_year"] == report and len(r["pages"]) == 1
                             and r["focus"] == focus and r["records"]]:
                    attempts.append(prev)
                    if has_year(prev, year):
                        break
                    companion, _ = read(report, prev["pages"][0], focus, prev.get("origin", ""), with_companion=True)
                    if companion is not None:
                        attempts.append(companion)
                        if has_year(companion, year):
                            break
                if any(has_year(a, year) for a in attempts):
                    log.append(f"bil.{report}: colonna esercizio precedente")
                    break

            already_read = {r["pages"][0] for r in readings if r["report_year"] == report and r["focus"] == focus}
            if alternative == "prospetti":
                fresh = comparison_primary_statement_candidates(report, focus, exclude=already_read)
                retrieval = {"candidates": fresh}
            else:
                retrieval = get_retrieval(report, focus, alternative)
                limit = 1 if alternative else COMPARISON_MAX_CANDIDATES_PER_REPORT
                fresh = [c for c in retrieval["candidates"] if c["page"] not in already_read][:limit]
            for cand in fresh:
                reading, _ = read(report, cand["page"], focus, cand["origin"])
                if reading is None:
                    continue
                attempts.append(reading)
                if has_year(reading, year):
                    break
                # esercizio precedente su pagina separata (prospetti obbligatori)
                if year == report - 1 and reading["records"]:
                    companion, _ = read(report, cand["page"], focus, cand["origin"], with_companion=True)
                    if companion is not None:
                        attempts.append(companion)
                        if has_year(companion, year):
                            break
            tag = {False: "", True: " alt", "prospetti": " prospetti"}[alternative]
            log.append(f"bil.{report}{tag}: {[c['page'] for c in retrieval['candidates'][:4]]}")
            if any(has_year(a, year) for a in attempts):
                break

        # anche le letture precedenti possono coprire l'anno (prospetti comparativi)
        for reading in readings:
            for rec in reading["records"]:
                if (rec["year"] in spec["target_years"] and rec["focus"] == spec["focus_by_year"][rec["year"]]
                        and usable(rec)):
                    if rec not in records:
                        records.append(rec)
                    if rec.get("status", "verified") == "verified":
                        covered.add(rec["year"])

        if show_plan:
            print(f"  {year}: {' | '.join(log)} -> lette {[(a['report_year'], a['pages']) for a in attempts]}"
                  f" | coperti {sorted(covered)}")

    # anni rimasti scoperti: pagine gemelle delle fonti verificate trovate dopo
    if COMPARISON_SIBLING_PAGES:
        for year in sorted(years, reverse=True):
            if year in covered:
                continue
            current_year[0] = year
            focus = spec["focus_by_year"][year]
            for report, page, origin in sibling_candidates(year, focus):
                reading, new_read = read(report, page, focus, origin, with_companion=(report == year + 1))
                if reading is None:
                    continue
                for rec in reading["records"]:
                    if rec["year"] in spec["target_years"] and usable(rec) and rec not in records \
                            and rec["focus"] == spec["focus_by_year"][rec["year"]]:
                        records.append(rec)
                        if rec.get("status", "verified") == "verified":
                            covered.add(rec["year"])
                if show_plan:
                    print(f"  {year}: pagina gemella bil.{report} p.{page} -> coperti {sorted(covered)}")

    state["records"] = [r for r in records if usable(r)]
    return state


def comparison_outlier_years(spec, chosen):
    """
    Esercizi con importi incompatibili con gli altri (oltre 50 volte):
    il riferimento e' il valore letto in un prospetto contabile, se c'e',
    altrimenti la mediana. Indicano quasi sempre una riga o un perimetro
    sbagliati (es. disponibilita' liquide di un fondo pensione).
    """
    # anche lo zero partecipa al controllo (uno zero accanto a importi grandi
    # e' sospetto quanto un importo 50 volte piu' grande)
    monetary = {y: r for y, r in chosen.items() if comparison_unit_kind(r["unit"]) == "monetary"}
    if len(monetary) < 2:
        return []

    def ratio(a, b):
        a, b = abs(a), abs(b)
        return max(a, b) / max(min(a, b), Decimal(1))

    # il riferimento non e' un singolo valore (che potrebbe essere proprio quello
    # sbagliato): un esercizio e' anomalo se e' incompatibile con la maggioranza
    # degli altri; con due soli esercizi lo sono entrambi (non si sa quale sbagli)
    flagged = []
    for y, r in monetary.items():
        others = [o for yy, o in monetary.items() if yy != y]
        bad = sum(ratio(r["base_amount"], o["base_amount"]) > 50 for o in others)
        if bad and bad * 2 >= len(others):
            flagged.append(y)
    return flagged


def comparison_magnitude_consistent(spec, chosen, year, options):
    """
    Tra valori verificati discordanti per lo stesso esercizio, quello con
    ordine di grandezza compatibile con gli altri esercizi (rapporto <= 50).
    """
    others = [r["base_amount"] for y, r in chosen.items()
              if y != year and comparison_unit_kind(r["unit"]) == "monetary"]
    if not others:
        return None

    def worst(r):
        a = abs(r["base_amount"])
        return max(max(a, abs(o)) / max(min(a, abs(o)), Decimal(1)) for o in others)

    fitting = [r for r in options if comparison_unit_kind(r["unit"]) == "monetary" and worst(r) <= 50]
    return fitting[0] if fitting else None


def comparison_select_values(spec, records):
    """
    Un valore per esercizio. Preferenza: valore verificato (un valore
    ambiguo solo se manca), fonte con supporto OCR, bilancio dello stesso
    esercizio, fonte che copre piu' anni richiesti (coerenza dello stesso
    prospetto). Infine, a parita' di affidabilita', la stessa unita' di
    misura degli altri esercizi (euro con euro, non euro con migliaia).
    """
    coverage = {}
    for r in records:
        coverage.setdefault((r["report_year"], tuple(r["pages"])), set()).add(r["year"])

    def rank(r, year):
        return (
            r.get("status", "verified") != "verified",
            not comparison_is_primary(r),
            not r["ocr_support"],
            r["report_year"] != year,
            -len(coverage[(r["report_year"], tuple(r["pages"]))]),
            len(r["pages"])
        )

    # due fonti diverse (pagine o bilanci) con lo stesso importo confermano un
    # valore "da confermare" (conferma indipendente)
    # (solo per i motivi deboli: un solo lettore, cifre non confermate dall'OCR;
    # non per dubbi di perimetro o di sottovoce)
    weak = ("trovato da un solo lettore", "non confermate dall'OCR", "stesso importo dai due lettori")

    def only_weak(rec):
        return all(any(w in str(x) for w in weak) for x in rec.get("reasons") or [])

    for r in records:
        if r.get("status", "verified") == "verified" or comparison_unit_kind(r["unit"]) != "monetary" \
                or not only_weak(r):
            continue
        tol = max(Decimal(1000), abs(r["base_amount"]) * Decimal("0.0005"))
        twins = [o for o in records if o is not r and o["year"] == r["year"]
                 and (o["report_year"], tuple(o["pages"])) != (r["report_year"], tuple(r["pages"]))
                 and comparison_unit_kind(o["unit"]) == "monetary" and abs(o["base_amount"] - r["base_amount"]) <= tol
                 and (o.get("status", "verified") == "verified" or only_weak(o))]
        if twins:
            r["status"] = "verified"
            r["reasons"] = list(r.get("reasons") or []) + [
                f"confermato da una seconda fonte [{twins[0]['report_year']}, pag. {twins[0]['pages'][0]}]"]

    chosen, options_by_year = {}, {}
    for year in spec["target_years"]:
        options = sorted((r for r in records if r["year"] == year), key=lambda r: rank(r, year))
        if options:
            options_by_year[year] = options
            chosen[year] = options[0]

    units = [r["unit"] for r in chosen.values() if comparison_unit_kind(r["unit"]) == "monetary"]
    if len(set(units)) > 1:
        common = max(set(units), key=lambda u: (units.count(u), u == "euro"))
        for year, options in options_by_year.items():
            if chosen[year]["unit"] == common:
                continue
            same_unit = [r for r in options if r["unit"] == common
                         and rank(r, year)[:2] == rank(chosen[year], year)[:2]]
            if same_unit:
                chosen[year] = same_unit[0]

    # due fonti verificate in disaccordo sullo stesso esercizio: nessuna delle
    # due e' affidabile (puo' sbagliare anche il prospetto contabile) -> ambiguo
    for year, rec in list(chosen.items()):
        if rec.get("status", "verified") != "verified" or comparison_unit_kind(rec["unit"]) != "monetary":
            continue
        tol = max(Decimal(1000), abs(rec["base_amount"]) * Decimal("0.0005"))
        others = [r for r in options_by_year[year]
                  if r is not rec and r.get("status", "verified") == "verified"
                  and comparison_unit_kind(r["unit"]) == "monetary" and abs(r["base_amount"] - rec["base_amount"]) > tol]
        if others:
            # a parita' di verifica vale l'ordine di grandezza coerente con gli altri esercizi
            pick = comparison_magnitude_consistent(spec, chosen, year, [rec] + others) or rec
            o = rec if pick is not rec else others[0]
            rec = pick
            chosen[year] = {**rec, "status": "ambiguous", "reasons": list(rec.get("reasons") or []) + [
                f"fonti discordanti: {rec['value_raw']} [{rec['report_year']}, pag. {rec['pages'][0]}] e "
                f"{o['value_raw']} [{o['report_year']}, pag. {o['pages'][0]}]"]}
    return chosen


def comparison_is_primary(rec):
    return comparison_page_section(rec["report_year"], rec["pages"][0]) in COMPARISON_PRIMARY_SECTIONS


def comparison_homogenize_sources(spec, state, chosen, show_plan=True):
    """
    Omogeneita' delle fonti. Se alcuni esercizi sono letti nei prospetti
    contabili (SP / CE) e un esercizio Y in un'altra tabella (es. Nota
    integrativa, che puo' riportare una sola componente della voce), si
    usa la stessa riga del prospetto contabile del bilancio Y+1, colonna
    "esercizio precedente": prima tra le letture gia' fatte, poi leggendo
    la pagina dei valori dell'esercizio precedente (al massimo una lettura
    per esercizio). Se il prospetto contabile da' un valore verificato,
    sostituisce l'altro; le letture della tabella non omogenea per Y
    vengono escluse (perimetro diverso dalla voce degli altri esercizi).
    """
    if not any(comparison_is_primary(r) for r in chosen.values()):
        return chosen
    changed = False
    for year, rec in sorted(chosen.items()):
        if comparison_is_primary(rec) or (year + 1) not in comparison_available_reports():
            continue
        focus = spec["focus_by_year"][year]

        def primary_for_year(readings):
            found = [r for rd in readings for r in rd["records"]
                     if r["year"] == year and r["report_year"] == year + 1 and comparison_is_primary(r)
                     and (r["report_year"], tuple(r["pages"]), year) not in state["banned"]]
            return sorted(found, key=lambda r: r.get("status", "verified") != "verified")

        found = primary_for_year(state["readings"])
        if not found:
            bases = [rd for rd in state["readings"]
                     if rd["report_year"] == year + 1 and len(rd["pages"]) == 1 and rd["focus"] == focus
                     and comparison_page_section(year + 1, rd["pages"][0]) in COMPARISON_PRIMARY_SECTIONS
                     and any(r.get("status", "verified") == "verified" for r in rd["records"])]
            for base in bases[:1]:
                already = any(rd["report_year"] == year + 1 and rd["pages"][0] == base["pages"][0]
                              and len(rd["pages"]) == 2 for rd in state["readings"])
                if already:
                    continue
                reading = comparison_read_any(spec, year + 1, base["pages"][0], focus, with_companion=True)
                if reading.get("raw") is None:
                    continue
                reading.update({"report_year": year + 1, "focus": focus,
                                "origin": "omogeneita_prospetto_contabile+companion"})
                state["readings"].append(reading)
                found = primary_for_year([reading])
        if not found:
            continue
        new = found[0]
        # stesso importo nelle due fonti: il valore scelto e' confermato
        if comparison_unit_kind(new["unit"]) == comparison_unit_kind(rec["unit"]) and \
                abs(new["base_amount"] - rec["base_amount"]) <= max(Decimal(1000), abs(rec["base_amount"]) * Decimal("0.005")):
            continue
        if new.get("status", "verified") != "verified":
            new["reasons"] = list(new.get("reasons") or []) + [
                f"diverso dal valore della tabella non omogenea ({rec['value_raw']}, {rec['table_title'][:60]})"]
        if show_plan:
            print(f"  omogeneita' {year}: {rec['value_raw']} [{rec['report_year']} p.{rec['pages']}] -> "
                  f"{new['value_raw']} [{new['report_year']} p.{new['pages']}] (prospetto contabile)")
        for r in state["records"]:
            if r["year"] == year and not comparison_is_primary(r):
                state["banned"].add((r["report_year"], tuple(r["pages"]), year))
        if new not in state["records"]:
            state["records"].append(new)
        changed = True
    if changed:
        state["records"] = [r for r in state["records"]
                            if (r["report_year"], tuple(r["pages"]), r["year"]) not in state["banned"]]
        chosen = comparison_select_values(spec, state["records"])
    return chosen


# ============================================================
# 5. COMPARABILITA' E CALCOLI
# ============================================================

def comparison_unit_kind(unit):
    return {"euro": "monetary", "migliaia_euro": "monetary", "milioni_euro": "monetary",
            "percentuale": "percent", "numero": "count"}.get(unit, "unknown")


def comparison_year_status(spec, chosen, readings):
    """
    Stato di ogni esercizio, per distinguere nella risposta:
    verified    -> valore verificato;
    ambiguous   -> valore letto ma non confermato (motivo);
    rejected    -> la grandezza e' stata trovata solo in forma non
                   confrontabile (es. totale Vita + Danni, aggregato, netto);
    not_found   -> nessuna delle pagine lette la riporta.
    """
    status = {}
    for year in spec["target_years"]:
        r = chosen.get(year)
        if r is not None:
            status[year] = {"status": r.get("status", "verified"), "detail": "; ".join(r.get("reasons") or [])}
            continue
        rejected, read_pages = [], []
        for rd in readings:
            read_pages.append(f"[{rd['report_year']}, pag. {'-'.join(map(str, rd['pages']))}]")
            dec = rd.get("decision") or {}
            data = rd.get("data") if isinstance(rd.get("data"), dict) else {}
            has_year = any(isinstance(v, dict) and str(v.get("year")) == str(year) for v in data.get("values") or [])
            if dec.get("status") == "rejected" and has_year and dec.get("identity") in {"row", "title"}:
                item_reasons = [i["esito"] for i in dec.get("items", [])
                                if str(i.get("year")) == str(year) and str(i.get("esito", "")).startswith("scartato")]
                reason = "; ".join(dec.get("reasons", [])[:1] + item_reasons[:1])
                rejected.append(f"'{data.get('row_label')}' [{rd['report_year']}, pag. {rd['pages'][0]}]: {reason}")
        if rejected:
            status[year] = {"status": "rejected", "detail": " | ".join(dict.fromkeys(rejected[:2]))}
        else:
            status[year] = {"status": "not_found",
                            "detail": "pagine lette: " + ", ".join(dict.fromkeys(read_pages))[:300]}
    return status


def comparison_check(spec, chosen, records):
    """
    issues   -> dati non confrontabili: nessuna variazione;
    warnings -> comparabilita' non confermata: nessuna variazione;
    notes    -> segnalazioni che non impediscono il calcolo.
    """
    issues, uncertain, notes = [], [], []
    years = spec["target_years"]
    missing = [y for y in years if y not in chosen]
    if missing:
        uncertain.append("esercizi non coperti: " + ", ".join(map(str, missing)))
    # valori letti ma non confermati: riportati, senza variazioni
    for y in years:
        if y in chosen and chosen[y].get("status", "verified") != "verified":
            uncertain.append(f"valore {y} da confermare ({'; '.join(chosen[y].get('reasons') or [])})")

    values = [chosen[y] for y in years if y in chosen]
    if len(values) < 2:
        return {"status": "insufficient", "issues": issues, "warnings": uncertain, "notes": notes}

    kinds = {comparison_unit_kind(v["unit"]) for v in values}
    if len(kinds) > 1 or "unknown" in kinds:
        issues.append("unita' di misura non omogenee o non riconosciute")

    for field, label in (("gestione", "perimetro Vita/Danni/totale"), ("lordo_netto", "lordo/netto")):
        known = {v[field] for v in values if v[field] in {"vita", "danni", "totale", "lordo", "netto"}}
        if len(known) > 1:
            issues.append(f"{label} diverso tra gli esercizi ({', '.join(sorted(known))})")

    if not spec["same_metric"]:
        issues.append("la domanda confronta grandezze diverse")

    # denominazioni: ogni lettura e' gia' coerente con la grandezza richiesta;
    # qui si segnala solo il caso di righe/prospetti senza alcun termine in comune.
    labels = [comparison_key_tokens(f"{v['row_label']} {v['table_title']}") for v in values]
    if all(labels) and any(not (labels[0] & other) for other in labels[1:]) and spec["same_metric"]:
        notes.append("denominazioni delle righe diverse tra le fonti")

    # stesso prospetto ma righe diverse tra gli esercizi (es. "Totale" in un anno
    # e una sua componente nell'altro): grandezze non omogenee
    for i, a in enumerate(values):
        for b in values[i + 1:]:
            ta, tb = comparison_key_tokens(a["table_title"]), comparison_key_tokens(b["table_title"])
            ra, rb = _vr_normalize(a["row_label"]), _vr_normalize(b["row_label"])
            generic = [x for x in (ra, rb) if re.fullmatch(r"\W*totale\W*", x or "")]
            if ta and tb and len(ta & tb) / len(ta | tb) >= 0.6 and ra and rb and len(generic) == 1:
                uncertain.append(f"righe diverse dello stesso prospetto ({a['row_label']} / {b['row_label']})")
                break

    if any(v["entity"] == "non_chiaro" for v in values):
        notes.append("societa' di riferimento non esplicitata in almeno una fonte")

    # stesso esercizio letto in due fonti verificate: i valori devono coincidere
    for year in years:
        same_year = [r for r in records if r["year"] == year and comparison_unit_kind(r["unit"]) == "monetary"
                     and r.get("status", "verified") == "verified"]
        for r in same_year[1:]:
            a, b = same_year[0]["base_amount"], r["base_amount"]
            tol = max(Decimal(1000), abs(a) * Decimal("0.0005"))
            if abs(a - b) > tol:
                uncertain.append(f"valori {year} discordanti tra le fonti")
                break

    if kinds == {"monetary"}:
        amounts = [abs(v["base_amount"]) for v in values if v["base_amount"]]
        if amounts and max(amounts) / max(min(amounts), Decimal(1)) > 50:
            uncertain.append("ordini di grandezza incompatibili (possibile errore di unita')")

    status = "incompatible" if issues else ("uncertain" if uncertain else "compatible")
    return {"status": status, "issues": issues, "warnings": uncertain, "notes": notes}


def comparison_calculate(spec, chosen):
    years = [y for y in spec["target_years"] if y in chosen]
    kind = comparison_unit_kind(chosen[years[0]]["unit"])
    vals = [(y, chosen[y]["base_amount"]) for y in years]
    changes = []
    pairs = list(zip(vals, vals[1:]))
    if len(vals) > 2:
        pairs.append((vals[0], vals[-1]))
    for (y0, v0), (y1, v1) in pairs:
        delta = v1 - v0
        changes.append({
            "from": y0, "to": y1, "delta": delta, "kind": kind,
            "percent": (delta / abs(v0) * 100) if (v0 and kind != "percent") else None
        })
    return {"kind": kind, "values": dict(vals), "changes": changes}


def comparison_format_number(value, kind, unit_hint=None):
    value = Decimal(value)
    if kind == "percent":
        s = f"{value:,.1f}"
    elif kind == "monetary":
        s = f"{value:,.0f}"
    else:
        s = f"{value:,.0f}"
    s = s.replace(",", "_").replace(".", ",").replace("_", ".")
    if kind == "percent":
        return s + "%"
    if kind == "monetary":
        return s + " euro"
    return s


def comparison_format_change(change):
    d = change["delta"]
    sign = "+" if d > 0 else ""
    if change["kind"] == "percent":
        s = f"{sign}{d:,.1f}".replace(",", "_").replace(".", ",").replace("_", ".") + " p.p."
    else:
        s = sign + comparison_format_number(d, change["kind"])
    if change["percent"] is not None:
        p = change["percent"]
        s += f" ({'+' if p > 0 else ''}{p:.2f}%".replace(".", ",") + ")"
    return s


# ============================================================
# 6. PRESENTAZIONE VISUALE (distinta dal grounding)
# ============================================================

def comparison_pertinent_page(spec, reading):
    """
    Pagina da mostrare anche senza un valore verificato: per un prospetto
    intero (Stato patrimoniale, Conto economico, Rendiconto...) basta il
    titolo coerente; per una singola voce il lettore deve averla trovata
    nella pagina (riga o titolo coerenti), non solo un titolo che la cita.
    """
    dec = reading.get("decision") or {}
    if dec.get("identity") not in {"row", "title"}:
        return False
    if dec.get("status") == "rejected":
        # pagina giusta, valore non utilizzabile (riporto, colonna, OCR) -> si';
        # perimetro, societa', aggregato o voce diversi -> no
        return dec.get("reasons") == ["nessun valore utilizzabile (vedi esiti dei singoli valori)"]
    return spec.get("frame", {}).get("statement") or dec.get("status") in {"accepted", "ambiguous"}


def comparison_select_display(spec, chosen, readings, banned=(), retrievals=None):
    """
    Prospetti da mostrare: il minor numero di prospetti che copre tutti
    gli esercizi; a parita', meno pagine e bilanci piu' recenti.
    Un prospetto che contiene gia' tutti gli anni viene mostrato da solo.

    La presentazione non dipende dalla verifica numerica: per un esercizio
    senza valori letti si mostra la pagina pertinente del suo bilancio
    (lettura con riga o titolo coerenti con la grandezza, altrimenti la
    pagina scelta dal resolver visuale A+B), segnalata come non verificata.
    """
    years = set(spec["target_years"])
    chosen_sources = {(r["report_year"], tuple(r["pages"])) for r in chosen.values()}
    units = []
    for reading in readings:
        cov = {r["year"] for r in reading["records"]
               if (r["report_year"], tuple(r["pages"]), r["year"]) not in banned} & years
        if cov:
            units.append({"report_year": reading["report_year"], "pages": reading["pages"], "years": cov,
                          "cited": (reading["report_year"], tuple(reading["pages"])) in chosen_sources,
                          "verified": True})

    uncovered = years - set().union(*(u["years"] for u in units)) if units else set(years)
    for year in sorted(uncovered):
        pertinent = [rd for rd in readings
                     if rd["report_year"] == year and len(rd["pages"]) == 1 and comparison_pertinent_page(spec, rd)]
        page, origin = (pertinent[0]["pages"][0], "lettura_pertinente") if pertinent else (None, None)
        if page is None:
            for (report, _focus, alternative), retrieval in (retrievals or {}).items():
                resolver = [c for c in retrieval.get("candidates", []) if c.get("origin") == "visual_resolver_AB"]
                if report == year and not alternative and resolver:
                    page, origin = resolver[0]["page"], "visual_resolver_AB"
                    break
        if page is not None:
            units.append({"report_year": year, "pages": [page], "years": {year}, "cited": False,
                          "verified": False, "origin": origin})

    selected, covered = [], set()
    while covered != years:
        best = None
        for u in units:
            gain = u["years"] - covered
            if not gain:
                continue
            key = (len(gain), u["cited"], -len(u["pages"]), u["report_year"])
            if best is None or key > best[0]:
                best = (key, u)
        if best is None:
            break
        selected.append(best[1])
        covered |= best[1]["years"]
    return selected


def comparison_visual_evidence(spec, display_units, retrievals):
    """Riusa build_visual_evidence (ritaglio della tabella) per ogni pagina mostrata."""
    evidences, shown = [], set()
    for unit in display_units:
        report = unit["report_year"]
        retrieval = next((r for (y, _f, _a), r in retrievals.items() if y == report), None)
        for page in unit["pages"]:
            # una pagina gia' mostrata (es. prospetto e sua pagina "esercizio precedente")
            if (report, page) in shown:
                continue
            shown.add((report, page))
            ev = None
            docs = [
                d for d in ((retrieval or {}).get("description_result") or {}).get("retrieved_docs", []) or []
                if int(d.get("year", -1)) == report and int(d.get("page", -1)) == page
            ]
            if not docs:
                kb = df_visual_kb[(df_visual_kb["year"].astype(int) == report) & (df_visual_kb["page"].astype(int) == page)]
                docs = [{**row, "year": report, "page": page} for row in kb.to_dict("records")]
            if docs:
                try:
                    ev = build_visual_evidence(
                        query=comparison_annual_query(spec["focus_by_year"][max(unit["years"])], report, "visual"),
                        text_result=(retrieval or {}).get("text_result"),
                        description_result={"retrieved_docs": docs[:1]},
                        visual_mode="required",
                        zoom=3
                    )
                except Exception as exc:
                    print(f"Visual {report} p.{page}: {type(exc).__name__}: {str(exc)[:100]}")
            if not ev:
                ev = {
                    "year": report, "page": page, "visual_type": "page",
                    "visual_path": comparison_page_image(report, page),
                    "resolver_mode": "full_page_comparison"
                }
            ev["comparison_years_covered"] = sorted(unit["years"])
            ev["comparison_value_verified"] = unit.get("verified", True)
            ev["comparison_visual_strategy"] = (
                "single_source_all_years" if len(display_units) == 1 and len(spec["target_years"]) > 1
                else "complementary_sources"
            )
            evidences.append(ev)
    return evidences


# ============================================================
# 7. RISPOSTA FINALE (prompt dell'agente annuale + valori verificati)
# ============================================================

def comparison_evidence_docs(chosen):
    docs, seen = [], set()
    for year in sorted(chosen):
        r = chosen[year]
        key = (r["report_year"], tuple(r["pages"]))
        if key in seen:
            continue
        seen.add(key)
        same = [x for x in chosen.values() if (x["report_year"], tuple(x["pages"])) == key]
        lines = [f"Prospetto: {r['table_title']}", f"Riga: {r['row_label']}"]
        lines += [f"Esercizio {x['year']}: {x['value_raw']} ({x['unit'].replace('_', ' ')})" for x in sorted(same, key=lambda x: x["year"])]
        docs.append({
            "year": r["report_year"], "page": r["pages"][0], "chunk": "lettura",
            "section": "valori letti sull'immagine originale", "chunk_type": "comparison_reading",
            "text": "\n".join(lines)
        })
    return docs


def comparison_answer_prompt(spec, chosen, check, calc, display, year_status=None):
    docs = comparison_evidence_docs(chosen)
    gen_plan = {
        "primary_intent": "comparison",
        "target_years": spec["target_years"],
        "visual_only": spec["output_mode"] == "visual_only",
        "query_features": {},
        "topic": (spec.get("upstream_plan") or {}).get("topic")
    }
    prompt = build_agent_generation_prompt(
        query=spec["query"],
        text_result={"retrieved_docs": docs},
        description_result=None,
        visual_evidence=display or None,
        plan=gen_plan
    )

    year_status = year_status or {}
    lines = ["VALORI VERIFICATI DAL COMPARISON AGENT (letti sulle pagine originali):"]
    for year in spec["target_years"]:
        r = chosen.get(year)
        info = year_status.get(year) or {}
        if r is None:
            if info.get("status") == "rejected":
                # la voce e' stata trovata, ma in una forma non confrontabile
                lines.append(f"- {year}: valore non verificato; nelle pagine lette la voce compare solo in "
                             f"forma non utilizzabile: {info['detail']}")
            else:
                lines.append(f"- {year}: valore non individuato nelle fonti disponibili")
            continue
        pages = ", ".join(f"[{r['report_year']}, pag. {p}]" for p in r["pages"])
        line = f"- {year}: {r['value_raw']} ({r['unit'].replace('_', ' ')}) | voce: {r['row_label']} | fonte {pages}"
        if r.get("status", "verified") != "verified":
            line += f" | DA CONFERMARE: {'; '.join(r.get('reasons') or [])}"
        lines.append(line)
    unverified = [e for e in display or [] if e.get("comparison_value_verified") is False]
    if unverified:
        lines.append(
            "PROSPETTI MOSTRATI SENZA UN VALORE VERIFICATO (pertinenti alla domanda, da presentare come tali): "
            + ", ".join(f"[{e['year']}, pag. {e['page']}]" for e in unverified)
        )
    if calc:
        lines.append("VARIAZIONI CALCOLATE IN PYTHON (non ricalcolarle):")
        for ch in calc["changes"]:
            lines.append(f"- {ch['from']} -> {ch['to']}: {comparison_format_change(ch)}")
    if check["status"] != "compatible":
        lines.append(
            "COMPARABILITA' NON CONFERMATA: " + "; ".join(check["issues"] + check["warnings"])
            + ". Non presentare variazioni: riporta i valori e spiega il limite."
        )

    if spec["output_mode"] == "text":
        style = (
            "Rispondi in 3-6 frasi: valori di ciascun esercizio con la fonte, variazioni indicate sopra, "
            "una frase di commento sull'andamento."
        )
    elif spec["output_mode"] == "visual":
        style = (
            "I prospetti originali vengono mostrati all'utente: rispondi in 2-4 frasi con i valori "
            "principali, le variazioni indicate sopra e le fonti; non trascrivere le tabelle."
        )
    else:
        style = (
            "I prospetti originali vengono mostrati all'utente: introducili in 1-2 frasi indicando "
            "anno e pagina, senza elencare valori."
        )

    block = (
        "\n" + "\n".join(lines) + "\n\n"
        "ISTRUZIONI PER IL CONFRONTO:\n"
        "- Usa esclusivamente i valori e le variazioni indicati sopra, con le stesse cifre.\n"
        "- Cita le fonti nel formato [ANNO, pag. X] indicato per ciascun valore.\n"
        "- Non attribuire a Generali Italia dati di altre societa'.\n"
        f"- {style}\n"
    )
    return prompt.replace("\nRISPOSTA:\n", block + "\nRISPOSTA:\n")


def comparison_number_in_text(value, text, kind):
    """Il valore compare nel testo (anche in migliaia o milioni)?"""
    target = float(value)
    found = []
    for m in re.finditer(r"[-+]?\d{1,3}(?:\.\d{3})+(?:,\d+)?|[-+]?\d+(?:,\d+)?", str(text)):
        try:
            found.append(float(comparison_parse_amount(m.group(0))))
        except Exception:
            pass
    for v in found:
        if abs(abs(v) - abs(target)) <= max(0.051, abs(target) * 0.0005):
            return True
        if kind == "monetary":
            for scale in (1e3, 1e6, 1e9):
                if abs(abs(v) * scale - abs(target)) <= max(abs(target) * 0.0006, scale * 0.6):
                    return True
    return False


def comparison_deterministic_summary(spec, chosen, check, calc, year_status=None):
    year_status = year_status or {}
    lines = ["Valori verificati:"]
    for year in spec["target_years"]:
        r = chosen.get(year)
        info = year_status.get(year) or {}
        if r is None and info.get("status") == "rejected":
            lines.append(f"- {year}: non verificato (voce trovata solo in forma non confrontabile: {info['detail']}).")
        elif r is None:
            lines.append(f"- {year}: non individuato nelle fonti disponibili.")
        else:
            kind = comparison_unit_kind(r["unit"])
            pages = ", ".join(f"[{r['report_year']}, pag. {p}]" for p in r["pages"])
            flag = "" if r.get("status", "verified") == "verified" else " (da confermare)"
            lines.append(f"- {year}: {comparison_format_number(r['base_amount'], kind)} {pages}{flag}.")
    if calc:
        lines.append("Variazioni:")
        lines += [f"- {c['from']} → {c['to']}: {comparison_format_change(c)}." for c in calc["changes"]]
    elif len(chosen) >= 2:
        lines.append(
            "Variazione non calcolata: " + "; ".join(check["issues"] + check["warnings"]) + "."
        )
    return "\n".join(lines)


# ============================================================
# 8. TERZO AGENTE
# ============================================================

def comparison_agent(
    query,
    plan=None,
    candidate_k_text=300,
    k_descriptions=10,
    max_new_tokens=COMPARISON_ANSWER_TOKENS,
    zoom=3,
    show_plan=True,
    show_visual=True
):
    spec = comparison_plan(query, plan)
    if show_plan:
        print("COMPARISON AGENT | anni:", spec["target_years"], "| modo:", spec["output_mode"],
              "| grandezza:", spec["focus_by_year"])

    evidence = comparison_collect_evidence(spec, show_plan=show_plan)
    chosen = comparison_select_values(spec, evidence["records"])

    # secondo giro: esercizi con importi anomali vengono riaperti e cercati
    # in fonti non ancora lette. Nessun valore viene escluso: se la nuova
    # fonte verificata discorda, il valore diventa "da confermare".
    outliers = comparison_outlier_years(spec, chosen)
    if outliers:
        if show_plan:
            print("  valori anomali, nuova ricerca per:", outliers)
        evidence = comparison_collect_evidence(spec, show_plan=show_plan, state=evidence, years=outliers,
                                               recheck=True)
        chosen = comparison_select_values(spec, evidence["records"])

    # stessa riga del prospetto contabile per tutti gli esercizi, se possibile
    chosen = comparison_homogenize_sources(spec, evidence, chosen, show_plan=show_plan)

    check = comparison_check(spec, chosen, evidence["records"])
    calc = comparison_calculate(spec, chosen) if check["status"] == "compatible" else None
    year_status = comparison_year_status(spec, chosen, evidence["readings"])

    display_units, display = [], []
    if spec["output_mode"] != "text":
        display_units = comparison_select_display(spec, chosen, evidence["readings"], evidence["banned"],
                                                  retrievals=evidence["retrievals"])
        display = comparison_visual_evidence(spec, display_units, evidence["retrievals"])

    prompt = comparison_answer_prompt(spec, chosen, check, calc, display, year_status)
    answer = comparison_qwen(prompt, max_new_tokens=max(max_new_tokens, 300))

    # controllo: i valori verificati devono comparire nella risposta
    missing = [
        y for y, r in chosen.items()
        if spec["output_mode"] != "visual_only"
        and not comparison_number_in_text(r["base_amount"], answer, comparison_unit_kind(r["unit"]))
        and not comparison_number_in_text(r["amount"], answer, comparison_unit_kind(r["unit"]))
    ]
    answer_check = {"missing_values": missing}
    if missing:
        answer = answer.rstrip() + "\n\n" + comparison_deterministic_summary(spec, chosen, check, calc, year_status)
        answer_check["appended_summary"] = True

    if show_plan:
        print("valori:", {y: r["value_raw"] + " " + r["unit"] + f" [{r['report_year']} p.{r['pages']}]"
                          + ("" if r.get("status", "verified") == "verified" else " (da confermare)")
                          for y, r in chosen.items()})
        for rd in evidence["readings"]:
            dec = rd.get("decision") or {}
            if dec.get("status") in {"rejected", "ambiguous"}:
                print(f"  lettura {rd['report_year']} p.{rd['pages']} -> {dec['status']}: {'; '.join(dec.get('reasons', [])[:2])}")
        print("comparabilita':", check)
        print("\nRISPOSTA:\n" + answer)

    if show_visual:
        for ev in display:
            print(f"\nProspetto: {ev['year']}, pagina {ev['page']} (anni {ev.get('comparison_years_covered')})")
            display_visual_evidence(ev)

    sources = sorted({(r["report_year"], p) for r in chosen.values() for p in r["pages"]})
    grounding = sorted({(rd["report_year"], p) for rd in evidence["readings"] for p in rd["pages"]})

    return {
        "query": query,
        "route": "comparison",
        "answer": answer,
        "plan": spec,
        "target_years": spec["target_years"],
        "answer_mode": spec["output_mode"],
        "values": {
            y: {k: (str(v) if isinstance(v, Decimal) else v) for k, v in r.items()}
            for y, r in chosen.items()
        },
        "variations": [
            {**c, "delta": str(c["delta"]), "percent": None if c["percent"] is None else str(c["percent"]),
             "text": comparison_format_change(c)}
            for c in (calc or {}).get("changes", [])
        ],
        "comparability": check,
        "verification_status": {
            "compatible": "verified", "uncertain": "warning",
            "incompatible": "not_comparable", "insufficient": "unverified"
        }[check["status"]],
        "source_pages": sources,
        "grounding_pages": grounding,
        "visual_evidence": display,
        "visual_pages": [(int(e["year"]), int(e["page"])) for e in display],
        "display_strategy": (
            "single_source" if len(display_units) == 1 else
            f"{len(display_units)}_sources" if display_units else None
        ),
        "readings": [
            {"report_year": r["report_year"], "pages": r["pages"], "origin": r.get("origin"),
             "raw": r.get("raw"), "n_records": len(r["records"]), "focus": r.get("focus"),
             "decision": r.get("decision"), "data": r.get("data"), "structure": r.get("structure")}
            for r in evidence["readings"]
        ],
        # perche' ogni lettura e' stata accettata, considerata ambigua o scartata
        "evidence_log": [
            {"report_year": r["report_year"], "pages": r["pages"], "origin": r.get("origin"),
             "row_label": (r.get("data") or {}).get("row_label") if isinstance(r.get("data"), dict) else None,
             "status": (r.get("decision") or {}).get("status"),
             "reasons": (r.get("decision") or {}).get("reasons"),
             "items": (r.get("decision") or {}).get("items")}
            for r in evidence["readings"]
        ],
        "year_status": year_status,
        "candidates": {
            f"{y}|{'alt' if a else 'main'}|{f}": [(c["page"], c["origin"]) for c in r["candidates"]]
            for (y, f, a), r in evidence["retrievals"].items()
        },
        "answer_check": answer_check,
        "generation_result": {"answer": answer, "prompt": prompt}
    }


print("15.12 Comparison Agent pronto: orchestratore multi-esercizio collegato agli agenti annuali.")

# ==================================================================
# Original notebook cell 221 | 10_agent_orchestration
# ==================================================================
# ============================================================
# 15.12A - LETTURA CONTABILE STRUTTURATA
# ============================================================
# Il lettore della 15.12 (v10) restituisce UNA riga per pagina: quando
# sceglie la riga sbagliata (sottovoce invece del totale, aggregato,
# riporto, colonna) il numero giusto, stampato sulla stessa pagina,
# non arriva mai alla selezione.
#
# Qui la lettura e' divisa in tre passi:
#   1. TRASCRIZIONE (Qwen + immagine): tutte le righe del blocco di tabella
#      pertinente, con etichetta, colonna, importo e codice di riga;
#   2. STRUTTURA (Python, deterministico): colonne degli anni dalle
#      intestazioni; totali e componenti dalla riconciliazione aritmetica
#      (un importo che e' la somma degli importi che lo precedono e' il
#      totale del blocco); intestazione del blocco; righe di riporto;
#      pagina dei soli "valori dell'esercizio precedente" allineata con i
#      codici di riga (scarto stimato dai dati, non fissato);
#   3. SCELTA (Qwen, solo testo): candidati numerati descritti dalla
#      struttura; Qwen indica quello che corrisponde alla grandezza
#      richiesta oppure nessuno.
# Il risultato ha lo stesso formato della lettura della 15.12, quindi la
# validazione e tutto cio' che segue restano invariati.
# Nessuna voce di bilancio, pagina, valore o anno e' codificato.
# ============================================================

import re
from decimal import Decimal, InvalidOperation

STRUCT_TRANSCRIBE_TOKENS = 1100
STRUCT_SELECT_TOKENS = 120
STRUCT_MAX_CANDIDATES = 40

STRUCT_TRANSCRIBE_PROMPT = """Sei un lettore contabile. Trascrivi dall'IMMAGINE la parte della tabella che riguarda: {focus}.
Documento: Bilancio d'Esercizio {report_year} di Generali Italia.

Includi, dall'alto in basso e nell'ordine in cui sono stampate:
- la riga di intestazione della sezione che contiene la grandezza (anche senza importi);
- tutte le righe di quella sezione (voci e sottovoci) e la riga o l'importo che ne riporta il totale;
- le righe di totale subito sopra o sotto, se ci sono.
Al massimo 30 righe. Copia etichette e importi esattamente come stampati (anche gli zeri e il segno "(-)").

Numera le colonne di importi della tabella da sinistra a destra (1 = prima colonna di importi).
Se accanto a un importo e' stampato un piccolo numero di riga (codice), riportalo: e' essenziale.
Formato, una riga di testo per riga della tabella, senza altro testo:
TITOLO: titolo del prospetto o della tabella e intestazione della parte di pagina (es. gestione Vita o Danni)
COLONNE: 1=intestazione della colonna 1 | 2=intestazione della colonna 2
UNITA: euro oppure migliaia_euro oppure milioni_euro oppure percentuale oppure numero
R: etichetta della riga || colonna:importo:codice ; colonna:importo:codice
Per una riga senza importi scrivi solo "R: etichetta ||". Se non c'e' un codice scrivi "-".
Esempio:
TITOLO: Dettaglio delle azioni (in migliaia di euro)
COLONNE: 1=2025 | 2=2024
UNITA: migliaia_euro
R: Azioni quotate || 1:1.234:- ; 2:1.100:-
R: Totale || 1:5.678:- ; 2:5.001:-"""

STRUCT_CODES_PROMPT = """Questa pagina del Bilancio d'Esercizio {report_year} e' una pagina di un prospetto contabile:
accanto a ogni importo e' stampato un piccolo numero di riga (codice).
Elenca TUTTI i codici con il rispettivo importo, dall'alto in basso e da sinistra a destra,
copiando le cifre esattamente come stampate (anche gli zeri). Una coppia per riga, senza altro testo:
codice:importo"""

STRUCT_SELECT_PROMPT = """Sei un analista contabile. Quale cella della tabella contiene la grandezza richiesta?

GRANDEZZA RICHIESTA: {focus}
PERIMETRO RICHIESTO: {perimeter}
TABELLA: {title} (Bilancio {report_year}, pagina {page})

Celle (sezione > riga | ruolo | valori):
{candidates}

Come scegliere:
1. La cella deve riguardare la stessa voce della domanda, anche se il prospetto la chiama con la
   denominazione contabile (es. "debiti verso assicurati" = riga degli assicurati nella sezione dei debiti).
2. Se quella voce e' una riga specifica, scegli quella riga anche se fa parte di un totale piu' ampio.
3. Se quella voce ha un TOTALE con il suo nome (o e' la voce di cui il totale somma le componenti),
   scegli il TOTALE e non una sua componente, salvo che la domanda nomini proprio la componente.
4. Non scegliere righe di riporto, aggregati piu' ampi o voci diverse.
5. Rispetta il perimetro richiesto (rami Vita / rami Danni / totale; lordo / netto). Se la domanda non
   dice lordo o netto e la tabella li riporta entrambi, scegli l'importo lordo.
6. Un importo 0 e' un valore valido: la voce e' stampata con zero.
Se nessuna cella riguarda la voce richiesta, rispondi 0.
Rispondi SOLO con JSON: {{"scelta": numero, "motivo": "massimo una frase"}}"""


# ------------------------------------------------------------
# 1. TRASCRIZIONE
# ------------------------------------------------------------

def _struct_amount(raw):
    """Importo stampato -> Decimal (accetta 0, negativi e parentesi)."""
    s = str(raw).strip().replace("−", "-").replace("–", "-")
    if not re.search(r"\d", s):
        return None
    try:
        return comparison_parse_amount(s)
    except (ValueError, InvalidOperation):
        return None


_STRUCT_AMOUNT_TOKEN = r"[-(]?\s*\d{1,3}(?:[.,]\d{3})+(?:,\d+)?\s*\)?|[-(]?\s*\d+(?:,\d+)?\s*\)?"


def struct_parse_cell(part, n_columns):
    """
    "colonna:importo:codice" con le varianti del lettore ("codice:importo",
    "importo", "-"): l'importo si riconosce dalla forma (separatori delle
    migliaia, oppure il numero piu' lungo); gli interi brevi prima dell'importo
    sono la colonna (se plausibile) o il codice, quelli dopo il codice.
    """
    bits = [b.strip() for b in part.split(":") if b.strip()]
    if not bits or (len(bits) >= 2 and bits[1] in {"-", "–"}) or bits[0] in {"-", "–"}:
        return None   # "colonna:-" = cella vuota
    amount_i = None
    for i, b in enumerate(bits):
        if re.fullmatch(r"[-(]?\s*\d{1,3}(?:[.,]\d{3})+(?:,\d+)?\s*\)?", b):
            amount_i = i
            break
    if amount_i is None:
        numeric = [i for i, b in enumerate(bits) if re.fullmatch(_STRUCT_AMOUNT_TOKEN, b)]
        if not numeric:
            return None
        # "1:0:142" -> importo 0 tra colonna e codice; "0" da solo -> importo
        amount_i = numeric[1] if len(numeric) >= 2 else numeric[0]
    value = _struct_amount(bits[amount_i])
    if value is None:
        return None
    col, code = None, None
    before = [b for b in bits[:amount_i] if re.fullmatch(r"\d{1,4}", b)]
    after = [b for b in bits[amount_i + 1:] if re.fullmatch(r"\d{1,4}", b)]
    for b in before:
        n = int(b)
        if col is None and 1 <= n <= max(n_columns, 1) + 1 and n <= 9:
            col = n
        else:
            code = n
    if after:
        code = int(after[0])
    return {"col": col or 1, "raw": bits[amount_i], "value": value, "code": code}


def struct_parse_transcription(raw):
    """Testo del lettore -> {"title", "columns": {n: intestazione}, "unit", "rows": [...]}."""
    columns, unit, rows, title = {}, None, [], ""
    text = re.sub(r"```\w*", "", str(raw or ""))
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r"(?i)^TITOLO\s*:\s*(.*)$", line)
        if m:
            title = m.group(1).strip()
            continue
        m = re.match(r"(?i)^COLONNE\s*:\s*(.*)$", line)
        if m:
            for part in m.group(1).split("|"):
                mm = re.match(r"\s*(\d+)\s*=\s*(.*)$", part)
                if mm:
                    columns[int(mm.group(1))] = mm.group(2).strip()
            continue
        m = re.match(r"(?i)^UNIT[AÀ]\s*:\s*(\S+)", line)
        if m:
            unit = m.group(1).strip().casefold()
            continue
        m = re.match(r"(?i)^R\s*:\s*(.*)$", line)
        if not m:
            continue
        body = m.group(1)
        if "||" in body:
            label, _, cells_txt = body.partition("||")
        else:
            # separatore scritto con una sola barra: "etichetta | 1:importo:codice"
            sep = re.search(r"\s*\|\s*(?=[-(]?\d)", body)
            label, cells_txt = (body[:sep.start()], body[sep.end():]) if sep else (body, "")
        cells = []
        for part in re.split(r"\s*[;|]\s*", cells_txt.strip()):
            cell = struct_parse_cell(part, len(columns))
            if cell is not None:
                cells.append(cell)
        rows.append({"label": label.strip(" .:-"), "cells": cells})
    return {"title": title, "columns": columns, "unit": unit, "rows": rows}


def struct_parse_codes(raw):
    """Pagina "esercizio precedente": coppie codice:importo."""
    pairs = []
    for line in str(raw or "").splitlines():
        m = re.match(r"^\s*(\d{1,4})\s*[:=]\s*(-?\(?[\d.,]+\)?)\s*$", line.strip())
        if m:
            value = _struct_amount(m.group(2))
            if value is not None:
                pairs.append({"code": int(m.group(1)), "raw": m.group(2), "value": value})
    return pairs


# ------------------------------------------------------------
# 2. STRUTTURA
# ------------------------------------------------------------

_STRUCT_LEVELS = (
    (0, r"^[A-Z](?:\s*bis)?\s*[.)]\s"),          # A. CREDITI, D bis.
    (1, r"^[IVX]{1,5}\s*[-–.]\s*"),               # II - Investimenti
    (2, r"^\d{1,2}\s*[.)]\s"),                    # 1. Azioni e quote
    (3, r"^[a-z]{1,2}\)\s"),                      # a) controllanti, aa) importo lordo
)


def struct_label_level(label):
    for level, pat in _STRUCT_LEVELS:
        if re.match(pat, str(label or "").strip()):
            return level
    return None


def _struct_close(a, b):
    return abs(a - b) <= max(Decimal(2), abs(b) * Decimal("0.00002"))


def struct_column_years(columns, report_year, page_text=None):
    """
    Anno di ogni colonna dalla sua intestazione (anni espliciti o esercizio /
    precedente). Un anno diverso da quello del bilancio vale solo se la pagina
    lo stampa (testo OCR), per non attribuire valori a un esercizio sbagliato
    quando il lettore etichetta male una colonna.
    """
    years = {}
    for n, head in columns.items():
        h = _vr_normalize(head)
        found = re.findall(r"(?<!\d)((?:19|20)\d{2})(?!\d)", h)
        if len(found) == 1:
            years[n] = int(found[0])
        elif "precedente" in h:
            years[n] = int(report_year) - 1
        elif re.search(r"\besercizio\b", h) and "variaz" not in h:
            years[n] = int(report_year)
    if page_text is not None:
        low = str(page_text).casefold()
        for n, y in list(years.items()):
            if y == int(report_year):
                continue
            printed = comparison_year_printed(y, page_text) or (y == int(report_year) - 1 and "precedente" in low)
            if not printed:
                del years[n]
    return years


def struct_reconcile(cells_in_order):
    """
    Riconciliazione aritmetica su una sequenza di celle (ordine di lettura).
    Una cella e' il TOTALE degli ultimi k importi ancora "aperti" (k >= 2) se ne
    e' la somma (le righe "(-)" si sottraggono); con k = 1 solo se l'importo e'
    ripetuto identico (totale di una voce con un solo addendo). I k importi
    diventano sue componenti e lei resta aperta (puo' essere a sua volta
    componente di un totale superiore). Nessuna parola chiave: solo aritmetica.
    """
    def signed(c):
        return -c["value"] if c.get("minus") and c["value"] > 0 else c["value"]

    open_cells = []
    for cell in cells_in_order:
        cell.setdefault("children", [])
        cell.setdefault("parent", None)
        matched = None
        for k in range(2, len(open_cells) + 1):
            total = sum((signed(c) for c in open_cells[-k:]), Decimal(0))
            if _struct_close(total, cell["value"]):
                if cell["value"] == 0 and all(c["value"] == 0 for c in open_cells[-k:]):
                    break  # zeri: nessuna informazione strutturale
                matched = k
                break
        if not matched and open_cells and cell["value"] != 0 and open_cells[-1]["value"] == cell["value"] \
                and open_cells[-1]["row"] != cell["row"] or (
                    not matched and open_cells and cell["value"] != 0 and open_cells[-1]["value"] == cell["value"]
                    and open_cells[-1]["row"] == cell["row"] and open_cells[-1]["col"] < cell["col"]):
            matched = 1
        if matched:
            kids = open_cells[-matched:]
            del open_cells[-matched:]
            cell["children"] = kids
            for c in kids:
                c["parent"] = cell
        open_cells.append(cell)


def struct_code_offset(codes_a, codes_b):
    """
    Scarto costante tra i codici di riga di due pagine dello stesso prospetto
    (valori dell'esercizio / dell'esercizio precedente): quello che fa
    coincidere il maggior numero di codici, se netto rispetto al secondo.
    """
    codes_a, codes_b = {c for c in codes_a if c is not None}, {c for c in codes_b if c is not None}
    if len(codes_a) < 3 or len(codes_b) < 3:
        return None
    scores = sorted(((sum(1 for c in codes_a if c + d in codes_b), d) for d in range(1, 1000)), reverse=True)
    (n1, d1), (n2, _) = scores[0], scores[1]
    if n1 >= 3 and n1 >= 0.5 * min(len(codes_a), len(codes_b)) and n1 > n2:
        return d1
    return None


def struct_build(trans, report_year, codes_prev=None, codes_cur=None):
    """
    Celle strutturate della trascrizione:
    - almeno due anni diversi nelle intestazioni di colonna: tabella comparativa,
      una sequenza per colonna (ogni colonna e' un esercizio);
    - altrimenti (prospetti con colonne di livello, tabelle di un solo anno)
      un'unica sequenza in ordine di lettura, tutta dello stesso esercizio.
    """
    rows = trans["rows"]
    col_years = struct_column_years(trans["columns"], report_year, trans.get("page_text"))
    year_columns = len(set(col_years.values())) >= 2
    single_year = next(iter(set(col_years.values()))) if len(set(col_years.values())) == 1 else int(report_year)
    # righe ripetute identiche dal lettore (stessa etichetta e stessi importi)
    unique, signatures = [], set()
    for row in rows:
        sig = (row["label"].casefold(), tuple((c["col"], c["value"]) for c in row["cells"]))
        if row["cells"] and sig in signatures:
            continue
        signatures.add(sig)
        unique.append(row)
    rows = trans["rows"] = unique
    cells, seen = [], set()
    for ri, row in enumerate(rows):
        row["i"] = ri
        for cell in sorted(row["cells"], key=lambda c: c["col"]):
            # stesso importo con lo stesso codice ripetuto dal lettore su due righe
            key = (cell.get("code"), cell["value"]) if cell.get("code") is not None else None
            if key is not None and key in seen:
                continue
            if key is not None:
                seen.add(key)
            cell.update({"row": ri, "label": row["label"],
                         "minus": bool(re.search(r"\(\s*-\s*\)", row["label"]))})
            if year_columns:
                cell["year"] = col_years.get(cell["col"])
                cell["column"] = trans["columns"].get(cell["col"], "")
            else:
                cell["year"] = single_year
                cell["column"] = trans["columns"].get(cell["col"], "") or "Valori dell'esercizio"
            cells.append(cell)

    if year_columns:
        for col in sorted({c["col"] for c in cells}):
            struct_reconcile([c for c in cells if c["col"] == col])
    else:
        struct_reconcile(cells)

    # gerarchia delle righe dai prefissi stampati (A. / I - / 1. / a)); righe senza
    # prefisso: livello piu' profondo del contesto
    stack = {}
    for row in rows:
        level = struct_label_level(row["label"])
        if level is None:
            level = (max(stack) + 1) if stack else 0
        row["level"] = level
        row["path"] = [stack[k] for k in sorted(stack) if k < level]
        if not row["cells"] or struct_label_level(row["label"]) is not None:
            stack = {k: v for k, v in stack.items() if k < level}
            stack[level] = row["label"]

    def header_above(r):
        return next((j for j in range(r - 1, -1, -1) if not rows[j]["cells"] and rows[j]["label"]), None)

    def block_header(cell):
        """Intestazione del blocco di un totale: la riga senza importi sopra l'inizio della prima componente."""
        return header_above(start_row(cell["children"][0]))

    def start_row(cell):
        """Prima riga del blocco di una cella (la sua intestazione, se e' un totale che ne ha una)."""
        if not cell["children"]:
            return cell["row"]
        h = block_header(cell)
        return h if h is not None else start_row(cell["children"][0])

    # riporto in testa di pagina: primo importo della pagina, in una colonna intestata
    # "riporto", senza legami aritmetici con le righe sotto
    carry_columns = {n for n, h in trans["columns"].items() if re.search(r"riport", _vr_normalize(h))}
    first_cell = cells[0] if cells else None
    for c in cells:
        label = _vr_normalize(c["label"])
        # riporto: etichetta di riporto; oppure primo importo della pagina, senza legami
        # aritmetici, nella colonna "riporto" o sulla riga d'intestazione di una sezione
        # (A. / I -) prima delle sue voci: un totale di sezione segue sempre le voci
        lev = struct_label_level(c["label"])
        nxt = struct_label_level(rows[c["row"] + 1]["label"]) if c["row"] + 1 < len(rows) else None
        header_row = lev in {0, 1} and nxt is not None and nxt > lev
        c["carry"] = bool(re.search(_COMPARISON_CARRY_ROW, label.strip())) or (
            c is first_cell and not c["children"] and c["parent"] is None
            and (c["col"] in carry_columns or header_row))
        c["role"] = "riporto" if c["carry"] else ("totale" if c["children"] else
                                                   ("componente" if c["parent"] is not None else "voce"))
        c["name"] = c["label"]
        c["block"] = None
        c["path"] = rows[c["row"]]["path"]
        if c["children"]:
            desc_rows, todo = set(), list(c["children"])
            while todo:
                k = todo.pop()
                desc_rows.add(k["row"])
                todo += k["children"]
            h = block_header(c)
            # totale stampato sulla riga di una componente (prospetti a colonne di
            # livello): il nome e' quello dell'intestazione del blocco; su una riga
            # propria ("Totale", "Valore di bilancio") vale l'etichetta della riga
            same_row = c["row"] in desc_rows or not c["label"].strip()
            if h is not None:
                c["block"] = rows[h]["label"]
                c["path"] = rows[h]["path"]
            c["name"] = (c["block"] or c["label"]) if same_row else c["label"]

    # pagina dei soli valori dell'esercizio precedente: la riga con codice c ha,
    # nella pagina successiva, il codice c + scarto (costante dello schema,
    # stimato confrontando gli elenchi completi dei codici delle due pagine).
    # Se la trascrizione non riporta il codice di una cella, lo si ricava dal
    # suo importo nell'elenco della pagina con le etichette.
    if codes_prev:
        prev_codes = {p["code"]: p for p in codes_prev}
        by_value = {}
        for p in codes_cur or []:
            by_value.setdefault(p["value"], set()).add(p["code"])
        for c in cells:
            if c.get("code") is None and len(by_value.get(c["value"], ())) == 1:
                c["code"] = next(iter(by_value[c["value"]]))
        cur_set = {p["code"] for p in codes_cur or []} or {c["code"] for c in cells if c.get("code") is not None}
        offset = struct_code_offset(cur_set, set(prev_codes))
        if offset is not None:
            for c in cells:
                p = prev_codes.get(c["code"] + offset) if c.get("code") is not None else None
                if p is not None:
                    c["prev"] = {"year": int(report_year) - 1, "raw": p["raw"], "value": p["value"],
                                 "code": p["code"], "offset": offset}

    return {"cells": cells, "rows": rows, "year_columns": year_columns, "column_years": col_years,
            "unit": trans.get("unit")}


def struct_cell_description(c):
    path = " > ".join(x for x in c.get("path") or [] if x and x != c["name"])
    if c["role"] == "totale":
        kids = [k.get("name") or k["label"] for k in c["children"]][:6]
        role = f"TOTALE di {len(c['children'])} importi ({'; '.join(x[:40] for x in kids)})"
        label = c["name"]
        if c.get("block") and c.get("block") != label:
            label = f"{c['block']} > {label}"
    else:
        role = {"componente": "componente di un totale", "riporto": "RIPORTO (subtotale di pagina)",
                "voce": "voce"}[c["role"]]
        label = c["label"]
    return path, label, role


# ------------------------------------------------------------
# 3. SCELTA
# ------------------------------------------------------------

def struct_candidates(struct):
    """Una candidata per riga logica: per le tabelle comparative la riga (tutti gli anni)."""
    cands = []
    if struct["year_columns"]:
        by_row = {}
        for c in struct["cells"]:
            if c.get("year") is None:
                continue
            by_row.setdefault(c["row"], []).append(c)
        for ri, group in sorted(by_row.items()):
            lead = next((c for c in group if c["role"] == "totale"), group[0])
            cands.append({"lead": lead, "cells": sorted(group, key=lambda c: -c["year"])})
    else:
        for c in struct["cells"]:
            cands.append({"lead": c, "cells": [c]})
    return cands[:STRUCT_MAX_CANDIDATES]


def struct_candidates_text(cands, with_prev=False):
    """Candidati per il selettore. I valori della pagina "esercizio precedente" non si
    mostrano: la scelta della cella dipende solo dalla pagina con le etichette, quindi
    e' la stessa nella lettura normale e in quella con la pagina successiva."""
    lines = []
    for i, cand in enumerate(cands, 1):
        path, label, role = struct_cell_description(cand["lead"])
        vals = "; ".join(f"{c['year']}: {c['raw']}" for c in cand["cells"])
        prev = cand["lead"].get("prev")
        if prev and with_prev:
            vals += f"; {prev['year']}: {prev['raw']}"
        lines.append(f"[{i}] {path + ' > ' if path else ''}{label} | {role} | {vals}")
    return "\n".join(lines)


def struct_select(focus, report_year, page, title, cands):
    prompt = STRUCT_SELECT_PROMPT.format(
        focus=focus, perimeter=comparison_perimeter_text(focus), title=title or "tabella",
        report_year=report_year, page=page, candidates=struct_candidates_text(cands))
    raw = comparison_qwen(prompt, images=(), max_new_tokens=STRUCT_SELECT_TOKENS)
    data = comparison_parse_json(raw) or {}
    try:
        choice = int(data.get("scelta"))
    except (TypeError, ValueError):
        m = re.search(r"\d+", str(raw))
        choice = int(m.group(0)) if m else 0
    return choice, data.get("motivo"), raw


def struct_head_position(label, tokens):
    """Posizione (in parole, senza enumerazione) della prima parola dell'etichetta tra i token dati."""
    words = re.findall(r"[a-z]{3,}", _vr_normalize(re.sub(r"^\W*(?:[A-Z]|[IVX]+|\d+|[a-z]{1,2})\s*[.)\-–]\s*", "", str(label))))
    for i, w in enumerate(words):
        if _comparison_stem(w) in tokens:
            return i
    return len(words)


def struct_specificity_check(focus, title, cands, choice):
    """
    Il selettore a volte sceglie una componente piu' specifica della domanda
    (es. "riserva ... per premi puri" invece del totale della tabella delle
    riserve). Se la componente ha parole proprie che la domanda non contiene,
    mentre il suo totale non ne ha e copre la domanda (con titolo e sezione),
    vale il totale. Non scatta se la domanda nomina la componente.
    """
    if not (1 <= choice <= len(cands)):
        return choice
    lead = cands[choice - 1]["lead"]
    parent = lead.get("parent")
    if lead["role"] == "totale":
        # verso il basso: una sola componente (a qualunque livello) nomina la voce con
        # parole proprie, assenti dalle sorelle e dal nome del totale
        asked = comparison_key_tokens(focus)
        # nome del totale con il suo contesto (titolo della tabella e sezione)
        total_name = comparison_key_tokens(f"{lead.get('name') or lead['label']} {lead.get('block') or ''} "
                                           f"{title} {' '.join(lead.get('path') or [])}")
        found, todo = [], list(lead["children"])
        while todo:
            k = todo.pop()
            todo += k["children"]
            sibs = k["parent"]["children"] if k.get("parent") is not None else [k]
            shared = set.intersection(*[comparison_key_tokens(x.get("name") or x["label"]) for x in sibs]) \
                if len(sibs) > 1 else set()
            k_name = k.get("name") or k["label"]
            own = (comparison_key_tokens(k_name) & asked) - shared
            if own and not own <= total_name:
                found.append(((len(own), -struct_head_position(k_name, own)), k))
        if found:
            # a parita' di parole proprie vince la riga in cui la voce e' il termine
            # principale (all'inizio dell'etichetta), non un complemento
            found.sort(key=lambda x: x[0], reverse=True)
            if len(found) == 1 or found[0][0] > found[1][0]:
                target = found[0][1]
                for i, cand in enumerate(cands, 1):
                    if cand["lead"] is target or target in cand["cells"]:
                        return i
        return choice
    if parent is None:
        return choice
    asked = comparison_key_tokens(focus)
    context = comparison_key_tokens(f"{title} {' '.join(parent.get('path') or [])} {parent.get('block') or ''}")
    extra_lead = comparison_key_tokens(lead["label"]) - asked - context
    parent_name = parent.get("name") or parent["label"]
    extra_parent = comparison_key_tokens(parent_name) - asked - context
    covered = asked <= (comparison_key_tokens(parent_name) | context)
    if extra_lead and not extra_parent and covered:
        for i, cand in enumerate(cands, 1):
            if cand["lead"] is parent or parent in cand["cells"]:
                return i
    return choice


# ------------------------------------------------------------
# 4. LETTURA COMPLETA (stesso formato della 15.12)
# ------------------------------------------------------------

def comparison_structured_read(spec, report_year, page, focus, with_companion=False):
    """
    Lettura strutturata di una pagina. Restituisce lo stesso dizionario di
    comparison_read_page (pages, images, raw, data, records, decision) con in
    piu' "structure" (trascrizione, celle, scelta) per la diagnostica.
    Se la trascrizione non contiene una tabella (pagina di testo) si usa il
    lettore della 15.12 per la stessa pagina.
    """
    pages = [int(page)]
    companion = comparison_companion_page(report_year, page) if with_companion else None
    if with_companion and companion is None:
        return {"pages": pages, "records": [], "raw": None, "skipped": "no_companion"}

    image = comparison_page_image(report_year, page)
    t_prompt = STRUCT_TRANSCRIBE_PROMPT.format(focus=focus, report_year=report_year)
    raw_t = comparison_qwen(t_prompt, images=[image], max_new_tokens=STRUCT_TRANSCRIBE_TOKENS)
    trans = struct_parse_transcription(raw_t)
    trans["page_text"] = comparison_page_text(report_year, page)
    n_amounts = sum(len(r["cells"]) for r in trans["rows"])
    if n_amounts < 2:
        reading = comparison_read_page(spec, report_year, page, focus, with_companion=with_companion)
        reading["structure"] = {"fallback": "trascrizione senza tabella", "raw_transcription": raw_t}
        return reading

    codes_prev, codes_cur, raw_c = None, None, None
    if companion:
        pages.append(companion)
        raw_c = comparison_qwen(STRUCT_CODES_PROMPT.format(report_year=report_year),
                                images=[comparison_page_image(report_year, companion)],
                                max_new_tokens=STRUCT_TRANSCRIBE_TOKENS)
        codes_prev = struct_parse_codes(raw_c)
        raw_cur = comparison_qwen(STRUCT_CODES_PROMPT.format(report_year=report_year),
                                  images=[image], max_new_tokens=STRUCT_TRANSCRIBE_TOKENS)
        codes_cur = struct_parse_codes(raw_cur)

    struct = struct_build(trans, report_year, codes_prev, codes_cur)
    cands = struct_candidates(struct)
    title = trans.get("title") or next((r["label"] for r in trans["rows"] if not r["cells"] and r["label"]), "") or ""
    choice, why, raw_s = struct_select(focus, report_year, page, title, cands)
    choice = struct_specificity_check(focus, title, cands, choice)

    index = {id(c): i for i, c in enumerate(struct["cells"])}
    cells_light = [{
        "i": i, "value": str(c["value"]), "raw": c["raw"], "role": c["role"], "label": c["label"],
        "name": c.get("name"), "block": c.get("block"), "path": c.get("path") or [], "year": c.get("year"),
        "code": c.get("code"), "carry": c.get("carry"), "minus": c.get("minus"),
        "parent": index.get(id(c["parent"])) if c.get("parent") is not None else None,
        "children": [index[id(k)] for k in c["children"] if id(k) in index],
        "prev": str(c["prev"]["value"]) if c.get("prev") else None,
        "selected": bool(1 <= choice <= len(cands) and cands[choice - 1]["lead"] is c),
    } for i, c in enumerate(struct["cells"])]
    info = {"cells": cells_light, "title": title,
            "raw_transcription": raw_t, "raw_codes": raw_c, "raw_selection": raw_s, "choice": choice,
            "why": why, "n_cells": len(struct["cells"]), "candidates": struct_candidates_text(cands, with_prev=True),
            "year_columns": struct["year_columns"]}
    # unita' dichiarata dal lettore (anche numero e percentuale); una percentuale si
    # riconosce dal simbolo; senza indicazione: "in migliaia" nella pagina, altrimenti euro
    unit = {"euro": "euro", "migliaia_euro": "migliaia_euro", "milioni_euro": "milioni_euro",
            "percentuale": "percentuale", "%": "percentuale", "numero": "numero"}.get(
        str(struct.get("unit") or "").strip(" .").casefold(), None)
    if any("%" in str(c["raw"]) for c in struct["cells"]):
        unit = "percentuale"
    if unit is None:
        unit = "migliaia_euro" if re.search(r"\bin\s+migliaia\b", trans.get("page_text", "").casefold()) else "euro"

    if not (1 <= choice <= len(cands)):
        data = {"found": False, "table_title": title, "row_label": "", "values": [], "unit": unit,
                "note": f"nessuna cella corrispondente ({why})"}
    else:
        cand = cands[choice - 1]
        lead = cand["lead"]
        _, label, role = struct_cell_description(lead)
        values = []
        if companion:
            prev = lead.get("prev")
            if prev:
                values.append({"year": prev["year"], "value": prev["raw"],
                               "column": "Valori dell'esercizio precedente"})
        else:
            values = [{"year": c["year"], "value": c["raw"], "column": c["column"]} for c in cand["cells"]]
        info["role"] = lead["role"]
        path, _, _ = struct_cell_description(lead)
        data = {
            "found": bool(values), "table_title": path or title or label,
            "row_label": label if lead["role"] != "riporto" else f"{label} (riporto)",
            "entity": "generali_italia", "gestione": "non_applicabile", "lordo_netto": "non_applicabile",
            "unit": unit, "values": values,
            "note": f"cella strutturata: {role}" + (f"; codice {lead.get('code')}" if lead.get("code") else "")
        }
        if lead["role"] == "riporto":
            data["found"] = False
            data["values"] = []

    records, decision = comparison_assess_reading(data, report_year, pages, focus, companion=bool(companion))
    decision["structure_role"] = info.get("role")
    return {"pages": pages, "images": [comparison_page_image(report_year, p) for p in pages],
            "raw": raw_t, "data": data, "records": records, "decision": decision, "structure": info}



# ------------------------------------------------------------
# 5. DOPPIA LETTURA: lettore a riga singola + lettura strutturata
# ------------------------------------------------------------
# I due lettori sbagliano in punti diversi; quando concordano il valore e'
# quasi sempre giusto. Per ogni esercizio:
#   - stesso importo dai due lettori        -> verificato;
#   - importi diversi                        -> decide la struttura della tabella
#                                               (riporto, lordo/netto, totale o
#                                               componente della stessa somma);
#                                               senza un criterio strutturale il
#                                               valore resta da confermare;
#   - un solo lettore trova un importo       -> da confermare (la ricerca continua;
#                                               una seconda fonte concorde lo conferma).

def _dual_same(a, b):
    """Stesso importo: stessa grandezza nella stessa unita', oppure stesse cifre stampate
    (il lettore strutturato puo' non indicare l'unita')."""
    if comparison_unit_kind(a["unit"]) == comparison_unit_kind(b["unit"]) != "unknown":
        tol = max(Decimal(1000), abs(b["base_amount"]) * Decimal("0.0005"))
        if comparison_unit_kind(a["unit"]) != "monetary":
            tol = Decimal("0.051")
        return abs(a["base_amount"] - b["base_amount"]) <= tol
    return comparison_digits(a["value_raw"]) == comparison_digits(b["value_raw"]) != ""


def _dual_cell_of(rec, cells, use_prev=False):
    """Cella della trascrizione con lo stesso importo della lettura (stesso anno)."""
    target = rec["amount"]
    found = []
    for c in cells:
        v = Decimal(c["prev"]) if use_prev and c.get("prev") else (None if use_prev else Decimal(c["value"]))
        if v is not None and abs(abs(v) - abs(target)) <= max(Decimal(1), abs(target) * Decimal("0.00002")):
            found.append(c)
    return found[0] if len(found) == 1 else None


def _dual_ancestors(c, cells):
    out, cur = [], c
    while cur.get("parent") is not None:
        cur = cells[cur["parent"]]
        out.append(cur)
    return out


def _dual_coverage(focus, c, title):  # usata solo per celle non collegate
    """Parole della domanda coperte da nome, sezione e titolo della cella; parole proprie in piu'."""
    asked = comparison_key_tokens(focus)
    name = comparison_key_tokens(c.get("name") or c["label"])
    context = comparison_key_tokens(f"{title} {' '.join(c.get('path') or [])} {c.get('block') or ''}")
    return len(asked & (name | context)), name - asked - context


def _dual_net(rec, cell, cells=()):
    """(netto, lordo): dalle etichette, oppure dalla struttura: un totale che sottrae una
    componente ceduta in riassicurazione e' al netto della riassicurazione."""
    text = _vr_normalize(f"{rec.get('row_label', '')} {(cell or {}).get('label', '')} {(cell or {}).get('name', '')}")
    net = bool(re.search(r"\bal\s+netto\b|\bnett[oiae]\b", text))
    for i in (cell or {}).get("children") or []:
        k = cells[i]
        if k.get("minus") and re.search(r"cedut|cession|riassicur", _vr_normalize(k["label"])):
            net = True
    return net, bool(re.search(r"\blord[oiae]\b", text))


def comparison_dual_resolve(a, b, info, focus, companion=False):
    """
    Importi diversi dal lettore a riga singola (a) e dalla lettura strutturata (b).
    Decide con la struttura della tabella trascritta; -> (record scelto o None, motivo, deciso_strutturalmente)
    """
    cells = (info or {}).get("cells") or []
    title = (info or {}).get("title") or ""
    cb = next((c for c in cells if c.get("selected")), None)
    ca = _dual_cell_of(a, cells, use_prev=companion)
    # 1. riporto di pagina
    if ca and ca.get("carry"):
        return b, "la riga singola e' un riporto di pagina", True
    if cb and cb.get("carry"):
        return a, "la cella strutturata e' un riporto di pagina", True
    # 2. lordo / netto: il netto solo se richiesto
    asked_gn = comparison_asked_gross_net(focus)
    net_a, gross_a = _dual_net(a, ca, cells)
    net_b, gross_b = _dual_net(b, cb, cells)
    if net_a != net_b and asked_gn != "netto":
        return (b, "lordo preferito al netto", True) if net_a else (a, "lordo preferito al netto", True)
    if net_a != net_b and asked_gn == "netto":
        return (a, "richiesto il netto", True) if net_a else (b, "richiesto il netto", True)
    # 3. stessa linea di somma: totale o componente. La componente vince solo se
    #    nomina la voce con una parola propria: assente dalle sue sorelle (una parola
    #    comune a tutte le componenti descrive il gruppo, cioe' il totale) e assente
    #    dal nome del totale.
    if ca and cb and (cb in _dual_ancestors(ca, cells) or ca in _dual_ancestors(cb, cells)):
        total, part = (cb, ca) if cb in _dual_ancestors(ca, cells) else (ca, cb)
        rec_total, rec_part = (b, a) if total is cb else (a, b)
        asked = comparison_key_tokens(focus)
        siblings = [cells[i] for i in cells[part["parent"]]["children"]] if part.get("parent") is not None else []
        shared = set.intersection(*[comparison_key_tokens(x.get("name") or x["label"]) for x in siblings]) \
            if len(siblings) > 1 else set()
        own = (comparison_key_tokens(part.get("name") or part["label"]) & asked) - shared
        total_name = comparison_key_tokens(f"{total.get('name') or total['label']} {total.get('block') or ''} "
                                           f"{title} {' '.join(total.get('path') or [])}")
        if own and not own <= total_name:
            return rec_part, "la componente nomina la voce richiesta, il totale no", True
        return rec_total, "totale della voce rispetto a una sua componente", True
    # 4. celle non collegate: copertura della domanda (resta da confermare)
    if ca and cb:
        cov_a, extra_a = _dual_coverage(focus, ca, title)
        cov_b, extra_b = _dual_coverage(focus, cb, title)
        score_a, score_b = cov_a - 0.5 * len(extra_a), cov_b - 0.5 * len(extra_b)
        if score_a != score_b:
            return (a, "copertura della domanda", False) if score_a > score_b else (b, "copertura della domanda", False)
    # nessun criterio strutturale (es. importo della riga singola assente dalla
    # trascrizione, che e' incompleta): vale la riga singola, da confermare
    return a, "nessun criterio strutturale: riga singola, da confermare", False


def comparison_dual_read(spec, report_year, page, focus, with_companion=False):
    single = comparison_read_page(spec, report_year, page, focus, with_companion=with_companion)
    if single.get("raw") is None:
        return single
    # il lettore a riga singola non trova la grandezza nella pagina: la trascrizione
    # non aggiunge nulla (nel banco di prova mai) e costa la lettura piu' lunga
    if (single.get("decision") or {}).get("status") == "empty":
        single.setdefault("decision", {})["dual"] = {"structured": "saltata: grandezza assente per la riga singola"}
        return single
    struct = comparison_structured_read(spec, report_year, page, focus, with_companion=with_companion)
    info = struct.get("structure") or {}
    if info.get("fallback"):
        # pagina senza tabella: resta la sola lettura a riga singola
        return single
    by_a = {r["year"]: r for r in single.get("records") or []}
    by_b = {r["year"]: r for r in struct.get("records") or []}
    records, arbitrations = [], []
    for year in sorted(set(by_a) | set(by_b)):
        a, b = by_a.get(year), by_b.get(year)
        if a and b and _dual_same(a, b):
            rec = dict(b)
            if a["unit"] != b["unit"]:
                # stesse cifre, unita' diverse: vale l'unita' della lettura a riga singola
                rec.update({k: a[k] for k in ("unit", "amount", "base_amount", "value_raw")})
            rec["status"] = "verified" if "verified" in {a.get("status"), b.get("status")} else "ambiguous"
            rec["reasons"] = list(b.get("reasons") or []) + ["stesso importo dai due lettori"]
            rec["dual"] = "concordi"
        elif a and b:
            win, why, structural = comparison_dual_resolve(a, b, info, focus, companion=bool(with_companion))
            arbitrations.append({"year": year, "a": a["value_raw"], "b": b["value_raw"],
                                 "scelta": "A" if win is a else "B", "motivo": why, "strutturale": structural})
            rec = dict(win)
            if not structural:
                rec["status"] = "ambiguous"
            rec["reasons"] = list(win.get("reasons") or []) + [
                f"lettori discordi ({a['value_raw']} / {b['value_raw']}): {why}"]
            rec["dual"] = ("struttura_" if structural else "copertura_") + ("A" if win is a else "B")
        else:
            one = a or b
            rec = dict(one)
            rec["status"] = "ambiguous"
            rec["reasons"] = list(one.get("reasons") or []) + ["trovato da un solo lettore"]
            rec["dual"] = "solo_" + ("riga_singola" if a else "strutturata")
        records.append(rec)

    decision = dict(struct.get("decision") or single.get("decision") or {})
    decision["status"] = ("accepted" if records and all(r["status"] == "verified" for r in records)
                          else "ambiguous" if records else (single.get("decision") or {}).get("status", "empty"))
    decision["dual"] = {"single": (single.get("decision") or {}).get("status"),
                        "structured": (struct.get("decision") or {}).get("status"),
                        "arbitrations": arbitrations}
    out = dict(struct)
    out.update({"records": records, "decision": decision, "data": struct.get("data") or single.get("data"),
                "single_reading": {"raw": single.get("raw"), "data": single.get("data"),
                                   "decision": single.get("decision")}})
    return out


print("15.12A Lettura contabile strutturata pronta.")

# ==================================================================
# Original notebook cell 223 | 10_agent_orchestration
# ==================================================================
# ============================================================
# 15.13 - CORREZIONI v12 (V, F, D, A)
# Eseguire DOPO la 15.12 e la 15.12A.
#
# Ogni correzione ha un interruttore: con False la funzione v11
# corrispondente torna attiva senza rieseguire le altre celle.
# Le funzioni v11 sono salvate una sola volta: la cella si puo'
# rieseguire senza creare wrapper annidati.
# Nessuna voce, pagina, anno o importo del benchmark nel codice.
# ============================================================

import re
from decimal import Decimal

FIX_V_VALORE_SOLO_INTERNO = True     # V: niente secondo importo tecnico nella risposta annuale
FIX_F_PRIMA_PAGINA_PROSPETTO = True  # F: prospetto intero richiesto -> prima pagina del prospetto
FIX_D_INCERTEZZA_LIEVE = True        # D: un solo lettore non blocca le variazioni
FIX_A_ANOMALIA_SERIE = True          # A: esercizio isolato rispetto a una serie coerente (sperimentale)

FIX_A_RATIO_SERIE = 5                # A: distanza minima da tutti gli altri esercizi (volte)
FIX_A_RATIO_COERENZA = 2             # A: gli altri esercizi devono essere coerenti tra loro

_V12_WRAPPED = ("annual_check_structured_value", "build_visual_evidence", "annual_align_visual_evidence",
                "comparison_visual_evidence", "comparison_check", "comparison_answer_prompt",
                "comparison_agent", "comparison_outlier_years", "comparison_magnitude_consistent",
                "comparison_homogenize_sources")
# si salva la funzione corrente solo se non e' gia' un wrapper v12: rieseguendo
# una cella precedente (es. la 15.12) e poi questa, i wrapper avvolgono la versione nuova
for _name in _V12_WRAPPED:
    if not getattr(globals()[_name], "_v12", False):
        globals()[f"_{_name}_v11"] = globals()[_name]


# ============================================================
# FIX V - il valore della lettura strutturata resta un controllo interno
# ============================================================
# v11: se l'importo verificato non compariva nella risposta veniva aggiunto in
# fondo ("Valore verificato sulla pagina originale: ..."). Quando la risposta
# riporta gia' un importo questo produce due valori in contrasto (o lo stesso
# valore in un'altra unita'). Ora l'importo si aggiunge solo se la risposta
# non ne contiene nessuno; l'esito resta in generation_result["structured_check"].

# importi monetari: con separatore delle migliaia, almeno 5 cifre, oppure "N milioni/miliardi"
# (non numeri di pagina, anni, percentuali brevi o date come 31.12.2024)
_AMOUNT_IN_TEXT = (r"(?<![\d.,])(\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d{5,}(?:,\d+)?|\d+(?:,\d+)?(?=\s*(?:milion|miliard)))"
                   r"(?![\d]|[.,]\d)(\s*(?:migliai\w*|milion\w*|miliard\w*))?")
_AMOUNT_SCALE = {"migliai": Decimal(10) ** 3, "milion": Decimal(10) ** 6, "miliard": Decimal(10) ** 9}


def fixv_amounts(text):
    """[(numero, scala dichiarata o None)] degli importi monetari nel testo."""
    out = []
    for m in re.finditer(_AMOUNT_IN_TEXT, str(text)):
        try:
            value = Decimal(m.group(1).replace(".", "").replace(",", "."))
        except Exception:
            continue
        word = (m.group(2) or "").strip().lower()
        out.append((value, next((v for k, v in _AMOUNT_SCALE.items() if word.startswith(k)), None)))
    return out


def fixv_same_amount(rec, text):
    """L'importo verificato compare nel testo, anche in migliaia/milioni (tolleranza dell'arrotondamento)."""
    base = abs(Decimal(rec["base_amount"]))
    for value, scale in fixv_amounts(text):
        for s in ([scale] if scale else [Decimal(1), Decimal(10) ** 3, Decimal(10) ** 6]):
            if abs(abs(value) * s - base) <= max(s / 2, base * Decimal("0.0005")):
                return True
    return False


def annual_check_structured_value(answer, rec):
    fixed, outcome = _annual_check_structured_value_v11(answer, rec)
    if not FIX_V_VALORE_SOLO_INTERNO or outcome != "aggiunto":
        return fixed, outcome
    if fixv_same_amount(rec, answer):
        return answer, "coerente (stesso importo in un'altra unita')"
    if fixv_amounts(answer):
        return answer, f"non aggiunto: la risposta riporta un altro importo (lettura strutturata {rec['value_raw']})"
    return fixed, outcome


# ============================================================
# FIX F - prima pagina del prospetto per le richieste generiche
# ============================================================
# Richiesta generica = la domanda chiede di vedere un prospetto intero
# (Stato patrimoniale, Conto economico, conto tecnico, Rendiconto finanziario)
# e non contiene altre parole oltre al nome del prospetto, ai qualificatori
# (attivo/passivo, Vita/Danni), all'anno e alle parole di richiesta.
# Solo in quel caso la pagina scelta dal resolver viene sostituita dalla prima
# pagina dello stesso prospetto, risalendo nella stessa sezione del bilancio
# (prospetti contabili, rendiconto) le pagine il cui titolo nella Visual KB e'
# lo stesso prospetto. La scelta del resolver (quale prospetto) non cambia.

FIX_F_SECTIONS = {"Prospetti contabili", "Rendiconto finanziario"}

_FIXF_KINDS = (
    ("rendiconto", r"\brendicont\w*\s+finanziar\w*|\bflussi\s+finanziari\b"),
    ("conto_non_tecnico", r"\bconto\s+non\s+tecnico\b"),
    ("conto_tecnico", r"\bcont[oi]\s+tecnic\w*\b"),
    ("conto_economico", r"\bcont[oi]\s+economic\w*\b"),
    ("stato_patrimoniale", r"\bstat[oi]\s+patrimonial\w*\b"),
)

# parole che non rendono specifica una richiesta di prospetto
_FIXF_GENERIC_WORDS = (
    r"\b(?:mostr\w*|fammi|fai|farmi|faresti|potresti|puoi|mi|vedere|voglio|vorrei|visualizz\w*|"
    r"dove|si|trova\w*|sono|e|ed|il|lo|la|i|gli|le|l|un|una|del|dello|della|dei|degli|delle|dell|di|"
    r"nel|nello|nella|nei|negli|nelle|in|al|ai|da|dal|per|tutt\w*|inter[oaie]|complet\w*|"
    r"prospett[oi]|pagin[ae]|prim[ao]|original\w*|bilanci\w*|esercizi\w*|anno|anni|"
    r"generali|italia|compagnia|societa|"
    r"rami|ramo|vita|danni|attiv[oi]|passiv[oi])\b"
)


def fixf_statement_kind(text):
    t = _vr_normalize(text)
    for kind, pattern in _FIXF_KINDS:
        if re.search(pattern, t):
            return kind
    return None


def fixf_statement_request(query):
    """-> {kind, gestione, lato} se la domanda chiede di vedere un prospetto intero, altrimenti None."""
    q = normalize_text_for_metadata(query)
    if not (detect_explicit_visual_request(query) or re.search(_COMPARISON_VISUAL_REQUEST, q)):
        return None
    t = _vr_normalize(query)
    kind = fixf_statement_kind(t)
    if kind is None:
        return None
    rest = t
    for _k, pattern in _FIXF_KINDS:
        rest = re.sub(pattern, " ", rest)
    rest = re.sub(r"\b(?:19|20)\d{2}\b", " ", rest)
    rest = re.sub(_FIXF_GENERIC_WORDS, " ", rest)
    if re.sub(r"[\W_]+", "", rest):
        return None   # altre parole: una voce o una tabella specifica
    return {"kind": kind, "gestione": _vr_gestione(t), "lato": _vr_lato(t)}


def fixf_page_profile(year, page):
    """Prospetto della pagina secondo il titolo della Visual KB (None: pagina senza titolo di prospetto)."""
    kb = df_visual_kb[(df_visual_kb["year"].astype(int) == int(year)) & (df_visual_kb["page"].astype(int) == int(page))]
    if not len(kb):
        return None
    title = _vr_title(kb.iloc[0].to_dict())
    kind = fixf_statement_kind(title)
    if kind is None and comparison_page_section(year, page) == "Rendiconto finanziario":
        kind = "rendiconto"
    if kind is None:
        return None
    return {"kind": kind, "gestione": _vr_gestione(title), "lato": _vr_lato(title)}


def fixf_matches(request, profile):
    if profile is None:
        return False
    if request["kind"] == "conto_economico":
        if profile["kind"] not in {"conto_economico", "conto_tecnico", "conto_non_tecnico"}:
            return False
    elif profile["kind"] != request["kind"]:
        return False
    if request["gestione"] in {"vita", "danni"} and profile["gestione"] in {"vita", "danni"} \
            and profile["gestione"] != request["gestione"]:
        return False
    if request["lato"] in {"attivo", "passivo"} and profile["lato"] in {"attivo", "passivo"} \
            and profile["lato"] != request["lato"]:
        return False
    return True


def fixf_first_statement_page(year, page, request, max_back=12, max_neutral=3):
    """
    Prima pagina del prospetto che contiene (year, page), oppure None se la
    pagina non appartiene al prospetto richiesto. Si risale nella stessa sezione:
    le pagine senza titolo di prospetto (copertina, "valori dell'esercizio
    precedente") si attraversano, una pagina di un altro prospetto ferma la ricerca.
    """
    section = comparison_page_section(year, page)
    if section not in FIX_F_SECTIONS:
        return None
    if fixf_matches(request, fixf_page_profile(year, page)):
        first = page
    elif fixf_matches(request, fixf_page_profile(year, page - 1)):
        first = page - 1      # pagina dei valori dell'esercizio precedente del prospetto
    else:
        return None
    neutral, q = 0, first - 1
    while q > 0 and page - q <= max_back:
        sec = comparison_page_section(year, q)
        if sec is not None and sec != section:
            break
        profile = fixf_page_profile(year, q)
        if profile is None:
            neutral += 1
            if neutral > max_neutral:
                break
        elif fixf_matches(request, profile):
            first, neutral = q, 0
        else:
            break
        q -= 1
    return first


def build_visual_evidence(query, text_result, description_result, visual_mode="optional", zoom=3):
    evidence = _build_visual_evidence_v11(query, text_result, description_result, visual_mode, zoom)
    if not FIX_F_PRIMA_PAGINA_PROSPETTO or not isinstance(evidence, dict):
        return evidence
    request = fixf_statement_request(query)
    if request is None:
        return evidence
    year, page = int(evidence["year"]), int(evidence["page"])
    first = fixf_first_statement_page(year, page, request)
    if first is None:
        return evidence
    evidence["statement_page_confirmed"] = True
    if first == page and evidence.get("visual_type") == "page":
        return evidence
    # prospetto intero: pagina completa (il ritaglio di una sola tabella non basta)
    kb = df_visual_kb[(df_visual_kb["year"].astype(int) == year) & (df_visual_kb["page"].astype(int) == first)]
    text_pages = {(int(d["year"]), int(d["page"])) for d in ((text_result or {}).get("retrieved_docs") or [])
                  if d.get("year") is not None and d.get("page") is not None}
    return {
        **evidence,
        "page": first,
        "visual_type": "page",
        "visual_path": save_full_page_evidence(PDF_BY_YEAR[year], year, first,
                                               output_dir=CONSERVATIVE_VISUAL_DIR, zoom=zoom),
        "resolver_mode": "full_page_statement",
        "selected_description": ({**kb.iloc[0].to_dict(), "year": year, "page": first} if len(kb)
                                 else evidence.get("selected_description")),
        "selected_table": None,
        "cross_modal_support": (year, first) in text_pages,
        "page_selection_reason": f"prima pagina del prospetto (scelta del resolver: {year} p.{page}, "
                                 f"{evidence.get('visual_type')})",
        "statement_page_confirmed": True,
    }


def annual_align_visual_evidence(query, answer, visual_evidence, execution_results, zoom=3):
    # la pagina riconosciuta come parte del prospetto richiesto non viene
    # sostituita da una pagina citata nella risposta (es. una tabella di nota)
    if FIX_F_PRIMA_PAGINA_PROSPETTO and isinstance(visual_evidence, dict) \
            and visual_evidence.get("statement_page_confirmed"):
        return visual_evidence
    return _annual_align_visual_evidence_v11(query, answer, visual_evidence, execution_results, zoom)


def comparison_visual_evidence(spec, display_units, retrievals):
    evidences = _comparison_visual_evidence_v11(spec, display_units, retrievals)
    if not FIX_F_PRIMA_PAGINA_PROSPETTO:
        return evidences
    # due pagine dello stesso prospetto possono portare alla stessa prima pagina
    out = {}
    for ev in evidences:
        key = (int(ev["year"]), int(ev["page"]))
        if key in out:
            out[key]["comparison_years_covered"] = sorted(
                set(out[key].get("comparison_years_covered") or []) | set(ev.get("comparison_years_covered") or []))
        else:
            out[key] = ev
    return list(out.values())


# ============================================================
# FIX D - incertezza lieve (un solo lettore) e incompatibilita'
# ============================================================
# v11: qualunque valore non "verified" rendeva la comparabilita' "uncertain" e
# bloccava le variazioni. La fiducia nella lettura e la comparabilita' sono due
# cose diverse. Caso 1 (incertezza lieve): gli unici dubbi sono la mancata
# seconda conferma (un solo lettore, cifre non trovate nell'OCR degradato dei
# prospetti, scarto rispetto a una tabella gia' esclusa come non omogenea) ->
# le variazioni si calcolano, la verifica resta "parziale". Caso 2 (letture
# discordi, sottovoci, righe diverse, ordini di grandezza, esercizi mancanti) e
# caso 3 (issues: unita', perimetro, grandezze diverse): invariati.

FIX_D_WEAK_REASONS = (
    "trovato da un solo lettore",
    "non confermate dall'OCR",
    "confermato da una seconda fonte",
    "diverso dal valore della tabella non omogenea",
)

# categorie contabili contrapposte: la riga letta non deve appartenere
# all'opposta di quella richiesta (crediti/debiti, attivo/passivo, ...)
FIX_D_OPPOSITE = (("credit", "debit"), ("attiv", "passiv"), ("provent", "oner"), ("profitt", "perdit"),
                  ("debit", "attiv"), ("credit", "passiv"))


def fixd_opposite_category(focus, rec):
    asked = set(re.findall(r"[a-z]+", _vr_normalize(focus)))
    found = set(re.findall(r"[a-z]+", _vr_normalize(f"{rec.get('row_label')} {rec.get('table_title')}")))

    def has(words, stem):
        return any(w.startswith(stem) for w in words)

    for a, b in FIX_D_OPPOSITE + tuple((y, x) for x, y in FIX_D_OPPOSITE):
        if has(asked, a) and not has(asked, b) and has(found, b) and not has(found, a):
            return f"{a}/{b}"
    return None


def fixd_discordant_readings(rec, records):
    """Altre letture dello stesso esercizio (di qualunque stato) con un importo diverso."""
    tol = max(Decimal(1000), abs(rec["base_amount"]) * Decimal("0.0005"))
    return any(r["year"] == rec["year"] and comparison_unit_kind(r["unit"]) == "monetary"
               and abs(r["base_amount"] - rec["base_amount"]) > tol for r in records)


def fixd_only_weak(rec):
    return all(any(w in str(x) for w in FIX_D_WEAK_REASONS) for x in rec.get("reasons") or [])


def comparison_check(spec, chosen, records):
    check = _comparison_check_v11(spec, chosen, records)
    if not FIX_D_INCERTEZZA_LIEVE or check["status"] != "uncertain" or check["issues"]:
        return check
    isolated = fixa_isolated_years(chosen) if FIX_A_ANOMALIA_SERIE else []
    partial = []
    for warning in check["warnings"]:
        m = re.match(r"valore (\d{4}) da confermare \(", warning)
        rec = chosen.get(int(m.group(1))) if m else None
        if rec is None or not fixd_only_weak(rec) or rec["year"] in isolated \
                or fixd_discordant_readings(rec, records) \
                or fixd_opposite_category(spec["focus_by_year"].get(rec["year"], spec["focus_query"]), rec):
            return check   # incertezza sostanziale: comportamento v11
        partial.append(rec["year"])
    return {**check, "status": "compatible", "warnings": [],
            "notes": check["notes"] + [f"valore {y} confermato da un solo lettore" for y in partial],
            "confirmation": "parziale", "partial_years": partial, "warnings_v11": check["warnings"]}


_FIXD_UNIT_LINE = ("- Gli importi in euro e in migliaia di euro sono gia' stati convertiti nella stessa "
                   "unita' per il calcolo: unita' diverse tra le fonti non sono un limite al confronto.\n")


def comparison_answer_prompt(spec, chosen, check, calc, display, year_status=None):
    prompt = _comparison_answer_prompt_v11(spec, chosen, check, calc, display, year_status)
    if not FIX_D_INCERTEZZA_LIEVE:
        return prompt
    for year in check.get("partial_years") or []:
        r = chosen[year]
        reasons = "; ".join(r.get("reasons") or [])
        prompt = prompt.replace(f" | DA CONFERMARE: {reasons}",
                                f" | conferma parziale ({reasons}); utilizzabile per il confronto", 1)
    units = {r["unit"] for r in chosen.values() if comparison_unit_kind(r["unit"]) == "monetary"}
    # solo dove la v11 lasciava spazio a una falsa incompatibilita' di unita'
    if len(units) > 1 and not check["issues"] and (check.get("partial_years") or check["status"] != "compatible"):
        prompt = prompt.replace("ISTRUZIONI PER IL CONFRONTO:\n", "ISTRUZIONI PER IL CONFRONTO:\n" + _FIXD_UNIT_LINE, 1)
    return prompt


def comparison_agent(*args, **kwargs):
    result = _comparison_agent_v11(*args, **kwargs)
    if isinstance(result, dict) and (result.get("comparability") or {}).get("confirmation") == "parziale":
        result["verification_status"] = "verified_partial"
    return result


# ============================================================
# FIX A - esercizio isolato rispetto a una serie coerente (sperimentale)
# ============================================================
# v11: anomalo = oltre 50 volte la maggioranza degli altri esercizi. Una
# sottovoce o una rettifica letta al posto del totale (es. 25 volte piu'
# piccola) non supera la soglia. Regola aggiunta, solo con almeno tre esercizi:
# un esercizio e' anomalo se dista piu' di FIX_A_RATIO_SERIE volte da tutti gli
# altri e gli altri sono coerenti tra loro (entro FIX_A_RATIO_COERENZA).
# L'anomalia usa il ricontrollo gia' esistente (nuove fonti per quell'anno);
# se nessuna fonte indipendente conferma l'importo, il valore resta "da
# confermare" (niente variazioni costruite su una riga probabilmente sbagliata).

def _fixa_ratio(a, b):
    a, b = abs(Decimal(a)), abs(Decimal(b))
    return max(a, b) / max(min(a, b), Decimal(1))


def fixa_isolated_years(chosen):
    monetary = {y: r for y, r in chosen.items() if comparison_unit_kind(r["unit"]) == "monetary"}
    if len(monetary) < 3:
        return []
    # risultati in perdita, saldi azzerati: andamenti reali che il rapporto non descrive
    signs = {Decimal(r["base_amount"]).compare(0) for r in monetary.values()}
    if len(signs) > 1 or 0 in signs:
        return []
    flagged = []
    for y, r in monetary.items():
        others = [o["base_amount"] for yy, o in monetary.items() if yy != y]
        coherent = all(_fixa_ratio(a, b) <= FIX_A_RATIO_COERENZA for i, a in enumerate(others) for b in others[i + 1:])
        if coherent and all(_fixa_ratio(r["base_amount"], o) > FIX_A_RATIO_SERIE for o in others):
            flagged.append(y)
    return flagged


def comparison_outlier_years(spec, chosen):
    flagged = _comparison_outlier_years_v11(spec, chosen)
    if FIX_A_ANOMALIA_SERIE:
        flagged += [y for y in fixa_isolated_years(chosen) if y not in flagged]
    return flagged


def comparison_magnitude_consistent(spec, chosen, year, options):
    # tra fonti verificate discordanti per un esercizio isolato, vale quella
    # coerente con la serie degli altri esercizi (non la prima entro 50 volte)
    if FIX_A_ANOMALIA_SERIE and year in fixa_isolated_years(chosen):
        others = [r["base_amount"] for y, r in chosen.items()
                  if y != year and comparison_unit_kind(r["unit"]) == "monetary"]
        fitting = [r for r in options if comparison_unit_kind(r["unit"]) == "monetary"
                   and all(_fixa_ratio(r["base_amount"], o) <= FIX_A_RATIO_SERIE for o in others)]
        if fitting:
            return fitting[0]
    return _comparison_magnitude_consistent_v11(spec, chosen, year, options)


def comparison_homogenize_sources(spec, state, chosen, show_plan=True):
    chosen = _comparison_homogenize_sources_v11(spec, state, chosen, show_plan=show_plan)
    if not FIX_A_ANOMALIA_SERIE:
        return chosen
    for year in fixa_isolated_years(chosen):
        rec = chosen[year]
        tol = max(Decimal(1000), abs(rec["base_amount"]) * Decimal("0.0005"))
        twins = [r for r in state["records"] if r["year"] == year and r is not rec
                 and (r["report_year"], tuple(r["pages"])) != (rec["report_year"], tuple(rec["pages"]))
                 and comparison_unit_kind(r["unit"]) == "monetary"
                 and abs(r["base_amount"] - rec["base_amount"]) <= tol]
        if twins:
            continue   # confermato da una fonte indipendente: e' un andamento reale
        chosen[year] = {**rec, "status": "ambiguous", "reasons": list(rec.get("reasons") or []) + [
            "importo isolato rispetto agli altri esercizi, non confermato da una fonte indipendente"]}
        if show_plan:
            print(f"  anomalia {year}: {rec['value_raw']} resta da confermare")
    return chosen


for _name in _V12_WRAPPED:
    globals()[_name]._v12 = True

print("15.13 correzioni v12 | V:", FIX_V_VALORE_SOLO_INTERNO, "| F:", FIX_F_PRIMA_PAGINA_PROSPETTO,
      "| D:", FIX_D_INCERTEZZA_LIEVE, "| A:", FIX_A_ANOMALIA_SERIE)

# ==================================================================
# Original notebook cell 225 | 10_agent_orchestration
# ==================================================================
# ============================================================
# 15.14 - CORREZIONI v13: VALIDATOR (QW1, QW2)
# ============================================================
# Da eseguire dopo la 15.13 (v12). Ogni correzione ha un interruttore:
# con entrambi a False il comportamento e' quello della v12.
# Non cambia nessun importo letto e non aggiunge chiamate al modello:
# cambia solo lo stato (verified / ambiguous) di alcune letture.

QW1_CONCORDANZA_NON_CANCELLA_DUBBI = True
QW2_CATEGORIA_OPPOSTA = True

_V13_WRAPPED = ("comparison_assess_reading", "comparison_dual_read")
# come nella 15.13: si salva la funzione corrente solo se non e' gia' un wrapper v13
for _name in _V13_WRAPPED:
    if not getattr(globals()[_name], "_v13", False):
        globals()[f"_{_name}_v12"] = globals()[_name]


# ============================================================
# QW2 - categoria contabile opposta, su tutte le letture
# ============================================================
# v12: il controllo crediti/debiti, attivo/passivo, proventi/oneri,
# profitti/perdite (fixd_opposite_category, 15.13) era usato solo come cancello
# di Fix D. Una lettura della categoria opposta poteva restare "verified"
# ed essere scelta per il confronto. Ora diventa "da confermare" in
# comparison_assess_reading, per entrambi i lettori.

QW2_REASON = "riga o prospetto della categoria contabile opposta a quella richiesta"


def comparison_assess_reading(data, report_year, pages, focus, companion=False):
    records, decision = _comparison_assess_reading_v12(data, report_year, pages, focus, companion=companion)
    if not QW2_CATEGORIA_OPPOSTA or not records:
        return records, decision
    for rec in records:
        opposite = fixd_opposite_category(focus, rec)
        if not opposite:
            continue
        reason = f"{QW2_REASON} ({opposite})"
        rec["status"] = "ambiguous"
        rec["reasons"] = list(rec.get("reasons") or []) + [reason]
        if reason not in decision["reasons"]:
            decision["reasons"].append(reason)
    if decision.get("status") == "accepted" and any(r["status"] != "verified" for r in records):
        decision["status"] = "ambiguous"
    return records, decision


# ============================================================
# QW1 - la concordanza sull'importo non cancella un dubbio sulla riga
# ============================================================
# v12: in comparison_dual_read, se i due lettori leggono lo stesso importo il
# valore diventa "verified" quando almeno uno dei due lo era, anche se l'altro
# dubitava dell'identita' della riga (riconosciuta solo con le intestazioni,
# grandezza solo nel titolo / possibile sottovoce, solo nella nota). I due
# lettori confermano l'importo, non la riga: il dubbio deve restare.
# Inoltre si tenevano solo i motivi del lettore strutturato: ora si
# aggiungono i dubbi del lettore a riga singola.

QW1_IDENTITY_MARKERS = ("riconosciuta solo con le intestazioni", "possibile sottovoce",
                        "riconosciuta solo nella nota")
QW1_REASON = "interpretazione della riga non confermata (i due lettori concordano solo sull'importo)"


def qw1_doubts(reasons):
    markers = (QW1_IDENTITY_MARKERS if QW1_CONCORDANZA_NON_CANCELLA_DUBBI else ()) \
        + ((QW2_REASON,) if QW2_CATEGORIA_OPPOSTA else ())
    return [str(r) for r in reasons or [] if any(m in str(r) for m in markers)]


def comparison_dual_read(spec, report_year, page, focus, with_companion=False):
    out = _comparison_dual_read_v12(spec, report_year, page, focus, with_companion=with_companion)
    single = out.get("single_reading")
    if single is None:
        return out
    single_doubts = qw1_doubts((single.get("decision") or {}).get("reasons"))
    changed = False
    for rec in out.get("records") or []:
        if rec.get("dual") != "concordi":
            continue
        reasons = list(rec.get("reasons") or [])
        extra = [d for d in single_doubts if d not in reasons]
        doubts = qw1_doubts(reasons) + extra
        if not doubts:
            continue
        rec["reasons"] = extra + reasons
        if rec["status"] == "verified":
            rec["status"] = "ambiguous"
            rec["reasons"].append(QW1_REASON)
            changed = True
    decision = out.get("decision") or {}
    if changed and decision.get("status") == "accepted":
        decision["status"] = "ambiguous"
    return out


for _name in _V13_WRAPPED:
    globals()[_name]._v13 = True

print("15.14 correzioni v13 | QW1:", QW1_CONCORDANZA_NON_CANCELLA_DUBBI, "| QW2:", QW2_CATEGORIA_OPPOSTA)
