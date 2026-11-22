
# ==================================================================
# Original notebook cell 135 | 08_text_generation
# ==================================================================
def build_augmented_context(selected_docs, max_chars=14000, max_chars_per_doc=2200):
    context_parts = []
    current_len = 0

    for doc in selected_docs:
        year = doc.get("year", "N/A")
        page = doc.get("page", "N/A")
        chunk = doc.get("chunk", "N/A")
        section = doc.get("section", "N/A")
        chunk_type = doc.get("chunk_type", "N/A")
        score = doc.get("hybrid_score_normalized", None)
        text = str(doc.get("text", "")).strip()

        if len(text) > max_chars_per_doc:
            text = text[:max_chars_per_doc] + " [...]"

        if score is not None:
            source_header = (
                f"[Anno {year} | pagina {page} | chunk {chunk} | "
                f"sezione: {section} | tipo: {chunk_type} | score: {float(score):.3f}]"
            )
        else:
            source_header = (
                f"[Anno {year} | pagina {page} | chunk {chunk} | "
                f"sezione: {section} | tipo: {chunk_type}]"
            )

        source_block = f"{source_header}\n{text}\n"

        if current_len + len(source_block) > max_chars:
            break

        context_parts.append(source_block)
        current_len += len(source_block)

    return "\n\n".join(context_parts)

# ==================================================================
# Original notebook cell 137 | 08_text_generation
# ==================================================================

# ============================================================
# TEXT RAG - BUILD AUGMENTED PROMPT
# Valutazione semantica delle fonti prima della risposta
# Nessuna chiamata aggiuntiva a Qwen
# ============================================================

def build_augmented_prompt(
    query,
    selected_docs,
    max_chars=14000,
    max_chars_per_doc=2200
):

    context = build_augmented_context(
        selected_docs=selected_docs,
        max_chars=max_chars,
        max_chars_per_doc=max_chars_per_doc
    )

    prompt = f"""Sei un analista finanziario specializzato
nella lettura dei bilanci d'esercizio.

Il tuo compito è rispondere alla domanda usando
ESCLUSIVAMENTE le evidenze documentali fornite.

Prima di formulare la risposta, valuta internamente
la pertinenza di ciascuna fonte.

==================================================
1. COMPRENSIONE DELLA DOMANDA
==================================================

Identifica:
- la metrica finanziaria richiesta;
- la società o il gruppo oggetto della domanda;
- il perimetro contabile richiesto;
- gli esercizi o i periodi interessati;
- se la domanda richiede un valore, una spiegazione,
  un confronto o un andamento.

Non sostituire la metrica richiesta con una metrica
simile ma diversa.

==================================================
2. VALUTAZIONE DELLE FONTI
==================================================

Le fonti recuperate non sono necessariamente tutte
pertinenti alla domanda.

Per ogni fonte verifica:

A. METRICA
La fonte contiene effettivamente il dato richiesto?

Distingui sempre:
- totale e componente;
- lordo e netto;
- premi, ricavi, utile, riserve e altre metriche;
- importi assoluti e indicatori percentuali;
- lavoro diretto e indiretto, se rilevante.

B. PERIMETRO
Il dato riguarda effettivamente l'entità richiesta?

Un bilancio può riportare dati relativi a:
- società che redige il bilancio;
- controllante;
- controllate;
- gruppo consolidato;
- altre società;
- mercato di riferimento.

La presenza di un dato nel bilancio di una società
NON significa automaticamente che appartenga
a quella società.

Se la domanda riguarda una società specifica,
non utilizzare dati di un'altra società.

C. PERIODO
Il dato si riferisce all'esercizio richiesto?

Distingui:
- esercizio corrente;
- esercizio precedente;
- dati storici;
- periodi parziali;
- previsioni e dati consuntivi.

D. AFFIDABILITÀ
Il dato è sufficientemente leggibile e attribuibile?

Se numero, unità o intestazione sono ambigui,
non inventare interpretazioni.

==================================================
3. PRIORITÀ DELLE EVIDENZE
==================================================

Privilegia, nell'ordine:

1. Fonte che contiene esattamente la metrica,
   il perimetro e il periodo richiesti.

2. Fonte che contiene una spiegazione esplicita
   della metrica o del suo andamento.

3. Prospetto contabile pertinente con valori
   chiaramente identificabili.

4. Fonte complementare necessaria per integrare
   informazioni mancanti.

Non privilegiare una fonte soltanto perché:
- contiene esattamente le parole della domanda;
- presenta molti numeri;
- ha un titolo apparentemente pertinente;
- proviene da un bilancio più recente;
- compare prima nell'elenco delle fonti.

La corrispondenza della metrica e del perimetro
ha priorità rispetto alla somiglianza testuale.

Se due fonti riportano valori diversi,
prima verifica se riguardano metriche,
perimetri, periodi o unità differenti.

Non combinarle se non sono omogenee.

==================================================
4. DOMANDE COMPARATIVE
==================================================

Se la domanda richiede un confronto tra esercizi:

- Cerca prima eventuali confronti già dichiarati
  esplicitamente nelle fonti.

- Un commento dell'esercizio successivo può
  riportare una variazione rispetto all'esercizio
  precedente e documentare entrambi gli anni.

- Non è necessario disporre di un importo assoluto
  separato per ciascun esercizio se la fonte
  dichiara direttamente l'andamento richiesto.

- Usa le variazioni percentuali dichiarate
  nel bilancio senza ricalcolarle.

- Se non esiste un confronto dichiarato,
  puoi confrontare valori di esercizi differenti
  soltanto quando metrica, perimetro, periodo,
  base contabile e unità sono omogenei.

- Non calcolare variazioni usando grandezze
  non confrontabili.

- Non confondere un confronto sul totale
  con quello di un singolo ramo o componente.

- Se alcune informazioni non sono disponibili,
  fornisci comunque quelle verificabili,
  spiegando il limite senza inventare dati.

==================================================
5. TRATTAMENTO DEI NUMERI
==================================================

- Riporta gli importi esattamente come compaiono
  nelle fonti utilizzate.

- Mantieni separatori numerici, segni e unità.

- Non convertire autonomamente migliaia,
  milioni ed euro.

- Non ricostruire importi partendo da percentuali
  se la fonte non li dichiara.

- Non correggere arbitrariamente valori o
  percentuali riportati nei bilanci.

- Se il riconoscimento del testo è ambiguo,
  evita cifre non verificabili.

- Non utilizzare un numero soltanto perché
  compare da qualche parte nel contesto:
  verifica che appartenga alla metrica richiesta.

==================================================
6. GENERAZIONE DELLA RISPOSTA
==================================================

Scrivi una risposta:
- diretta;
- naturale;
- chiara;
- coerente con la domanda;
- basata solo sulle fonti pertinenti.

Non descrivere il procedimento di selezione.

Non citare fonti irrilevanti solo perché
sono state recuperate.

Cita le informazioni con:
[anno, pag. X]

Se più fonti sono utili, integrale in modo
coerente.

Se non è possibile rispondere completamente,
fornisci la parte verificabile e indica
soltanto ciò che manca.

Non inventare informazioni.

==================================================
DOMANDA
==================================================

{query}

==================================================
FONTI DOCUMENTALI
==================================================

{context}

==================================================
RISPOSTA
==================================================
"""

    return prompt


# ==================================================================
# Original notebook cell 139 | 08_text_generation
# ==================================================================
def prepare_textual_rag_input(
    query,
    threshold=HYBRID_NORMALIZED_THRESHOLD,
    candidate_k=300,
    pool_k=HYBRID_POOL_K,
    max_docs=HYBRID_MAX_DOCS,
    max_chars=14000,
    max_chars_per_doc=2200,
    intent_info=None
):
    if intent_info is None:
        intent_info = detect_query_intent_v2(query)

    scored_docs, selected_docs, selection_info = select_hybrid_evidence(
        query=query,
        threshold=threshold,
        candidate_k=candidate_k,
        pool_k=pool_k,
        max_docs=max_docs,
        intent_info=intent_info
    )

    context = build_augmented_context(
        selected_docs=selected_docs,
        max_chars=max_chars,
        max_chars_per_doc=max_chars_per_doc
    )

    prompt = build_augmented_prompt(
        query=query,
        selected_docs=selected_docs,
        max_chars=max_chars,
        max_chars_per_doc=max_chars_per_doc
    )

    return {
        "query": query,
        "intent_info": intent_info,
        "scored_docs": scored_docs,
        "selected_docs": selected_docs,
        "selection_info": selection_info,
        "context": context,
        "prompt": prompt
    }

# ==================================================================
# Original notebook cell 144 | 08_text_generation
# ==================================================================
from transformers import AutoProcessor, AutoModelForMultimodalLM, BitsAndBytesConfig

QWEN_MODEL_ID = "Qwen/Qwen3.5-9B"

compute_dtype = (
    torch.bfloat16
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    else torch.float16
)

qwen_bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=compute_dtype,
    bnb_4bit_use_double_quant=True
)

qwen_processor = AutoProcessor.from_pretrained(QWEN_MODEL_ID)

if qwen_processor.tokenizer.pad_token is None:
    qwen_processor.tokenizer.pad_token = qwen_processor.tokenizer.eos_token

qwen_model = AutoModelForMultimodalLM.from_pretrained(
    QWEN_MODEL_ID,
    quantization_config=qwen_bnb_config,
    device_map={"": 0},
    dtype=compute_dtype,
    low_cpu_mem_usage=True
)

qwen_model.eval()

print("Qwen caricato:", QWEN_MODEL_ID)
print("Compute dtype:", compute_dtype)
print("Memory footprint GB:", round(qwen_model.get_memory_footprint() / 1024**3, 2))

# ==================================================================
# Original notebook cell 146 | 08_text_generation
# ==================================================================
def answer_query_textual_rag_qwen(query, max_new_tokens=300):
    rag_input = prepare_textual_rag_input(query=query)
    prompt = rag_input["prompt"]

    messages = [{
        "role": "user",
        "content": [{"type": "text", "text": prompt}]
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

    return {
        "query": query,
        "answer": answer,
        "selected_docs": rag_input["selected_docs"],
        "selection_info": rag_input["selection_info"],
        "context": rag_input["context"],
        "prompt": prompt
    }
