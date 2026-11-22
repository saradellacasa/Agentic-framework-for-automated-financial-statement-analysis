"""Original notebook cell 22; migrated without changing algorithms.
Requires stage runner context; not intended for standalone import.
"""
# ============================================================
# 2.6 LLM VALIDATOR DEGLI ALERT - V6
# ============================================================
#
# Prende SOLO gli ERROR della 2.5.
#
# FIX V6:
# rimuove automaticamente gli input multimodali non supportati
# dal modello durante la generazione testuale.
#
# NON modifica df_pages.
# ============================================================

import re
import json
import ast
import pandas as pd
import torch


# ============================================================
# 1. CONFIGURAZIONE
# ============================================================

LLM_MIN_CONFIDENCE = 0.70

MAX_GLOBAL_CANDIDATES = 3

MAX_PAGE_CHARS = 2200


# ============================================================
# 2. TROVA DATAFRAME ALERT DELLA 2.5
# ============================================================

def find_alert_dataframe():

    required_columns = {
        "year",
        "severity",
        "type",
        "section",
        "detected_page",
        "suggested_page"
    }

    preferred_names = [
        "df_alerts",
        "alerts_df",
        "df_validation_alerts",
        "validation_alerts",
        "df_structural_alerts"
    ]

    for name in preferred_names:

        obj = globals().get(name)

        if (
            isinstance(obj, pd.DataFrame)
            and required_columns.issubset(obj.columns)
        ):
            return obj.copy()


    for name, obj in globals().items():

        if not isinstance(obj, pd.DataFrame):
            continue

        if required_columns.issubset(obj.columns):
            return obj.copy()


    raise RuntimeError(
        "Non trovo il DataFrame degli alert prodotto dalla 2.5."
    )


df_llm_alerts_source = find_alert_dataframe()


# ============================================================
# 3. SOLO ERROR
# ============================================================

df_llm_alerts = (
    df_llm_alerts_source[
        df_llm_alerts_source["severity"]
        .astype(str)
        .str.upper()
        .eq("ERROR")
    ]
    .copy()
    .reset_index(drop=True)
)


print("=" * 110)
print("2.6 - LLM VALIDATOR DEGLI ALERT V6")
print("=" * 110)

print(
    f"\nAlert totali 2.5: {len(df_llm_alerts_source)}"
)

print(
    f"ERROR inviati al modello: {len(df_llm_alerts)}"
)

display(
    df_llm_alerts[
        [
            "year",
            "type",
            "section",
            "detected_page",
            "suggested_page",
            "message"
        ]
    ]
)


# ============================================================
# 4. HELPER
# ============================================================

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
# 5. HEADING SCORE
# ============================================================

def get_heading_score(text, section):

    fn = globals().get("heading_score")

    if callable(fn):

        try:
            return float(
                fn(
                    text,
                    section
                )
            )
        except Exception:
            pass


    text_norm = (
        str(text)
        .lower()
        .replace("\n", " ")
    )


    aliases = globals().get(
        "SECTION_PATTERNS",
        {}
    ).get(
        section,
        [section]
    )


    best = 0.0


    for alias in aliases:

        alias_norm = str(alias).lower()

        pos = text_norm.find(alias_norm)

        if pos < 0:
            continue


        if pos <= 100:
            score = 1.0

        elif pos <= 300:
            score = 0.90

        elif pos <= 700:
            score = 0.70

        else:
            score = 0.40


        best = max(
            best,
            score
        )


    return best


# ============================================================
# 6. CANDIDATI GLOBALI
# ============================================================

def find_global_candidates(year, section):

    df_year = (
        df_pages[
            df_pages["year"] == year
        ]
        .sort_values("page")
        .copy()
    )


    rows = []


    for _, row in df_year.iterrows():

        page = int(row["page"])

        text = str(row["text"])

        score = get_heading_score(
            text,
            section
        )


        if score <= 0:
            continue


        rows.append(
            {
                "page": page,
                "score": score
            }
        )


    if not rows:
        return []


    df_candidates = (
        pd.DataFrame(rows)
        .sort_values(
            ["score", "page"],
            ascending=[False, True]
        )
        .drop_duplicates("page")
    )


    return (
        df_candidates
        .head(MAX_GLOBAL_CANDIDATES)["page"]
        .astype(int)
        .tolist()
    )


# ============================================================
# 7. COSTRUZIONE CANDIDATI
# ============================================================

def build_candidate_pages(alert_row):

    year = int(
        alert_row["year"]
    )

    section = str(
        alert_row["section"]
    )

    detected = safe_int(
        alert_row["detected_page"]
    )

    suggested = safe_int(
        alert_row["suggested_page"]
    )


    max_page = int(
        df_pages[
            df_pages["year"] == year
        ]["page"]
        .max()
    )


    candidates = set()


    # ========================================================
    # CASO A
    # Il validator deterministico ha già suggerito una pagina
    # ========================================================

    if suggested is not None:

        for delta in [-2, -1, 0, 1, 2]:

            p = suggested + delta

            if 1 <= p <= max_page:
                candidates.add(p)


        global_candidates = (
            find_global_candidates(
                year,
                section
            )
        )


        for p in global_candidates:

            if abs(p - suggested) <= 5:
                candidates.add(p)


    # ========================================================
    # CASO B
    # Nessun suggerimento deterministico
    # ========================================================

    else:

        if detected is not None:

            for delta in [-2, -1, 0, 1, 2]:

                p = detected + delta

                if 1 <= p <= max_page:
                    candidates.add(p)


        global_candidates = (
            find_global_candidates(
                year,
                section
            )
        )


        for p in global_candidates:

            for delta in [-1, 0, 1]:

                candidate_page = p + delta

                if (
                    1
                    <= candidate_page
                    <= max_page
                ):
                    candidates.add(
                        candidate_page
                    )


    return sorted(candidates)


# ============================================================
# 8. TESTO PAGINA
# ============================================================

def get_page_text(year, page):

    match = df_pages[
        (
            df_pages["year"] == year
        )
        &
        (
            df_pages["page"] == page
        )
    ]


    if match.empty:
        return ""


    return str(
        match.iloc[0]["text"]
    )


# ============================================================
# 9. CONTESTO
# ============================================================

def build_candidate_context(
    year,
    candidate_pages
):

    blocks = []


    for page in candidate_pages:

        text = get_page_text(
            year,
            page
        )


        if not text.strip():

            text = "[PAGINA SENZA TESTO OCR UTILE]"


        text = text[:MAX_PAGE_CHARS]


        blocks.append(
            f"""
===== PAGINA PDF {page} =====
{text}
""".strip()
        )


    return "\n\n".join(blocks)


# ============================================================
# 10. PROMPT
# ============================================================

def build_llm_prompt(
    alert_row,
    candidate_pages,
    context
):

    year = int(
        alert_row["year"]
    )

    section = str(
        alert_row["section"]
    )

    alert_type = str(
        alert_row["type"]
    )

    detected = safe_int(
        alert_row["detected_page"]
    )

    suggested = safe_int(
        alert_row["suggested_page"]
    )


    return f"""
Sei un validatore della struttura di un bilancio societario.

Devi trovare la pagina PDF che rappresenta l'inizio della seguente macro-sezione.

ANNO: {year}
SEZIONE: {section}

TIPO ALERT: {alert_type}

PAGINA ATTUALMENTE RILEVATA:
{detected}

PAGINA SUGGERITA DAL VALIDATORE DETERMINISTICO:
{suggested}

PAGINE CHE PUOI SCEGLIERE:
{candidate_pages}


REGOLE:

- Una pagina che contiene soltanto il titolo della sezione è valida.
- Una copertina della sezione è valida.
- Un indice interno specifico della sezione è valido.
- Una semplice menzione del nome della sezione dentro un testo NON è valida.
- Un riferimento contenuto in un'altra sezione NON è valido.
- Non scegliere automaticamente la prima occorrenza testuale.
- Valuta la funzione strutturale della pagina.
- Puoi scegliere ESCLUSIVAMENTE una pagina presente nella lista.
- Se nessuna pagina è sufficientemente supportata, usa UNSURE.


SIGNIFICATO STATUS:

CONFIRM:
la pagina detected_page è già corretta.

CORRECT:
la pagina corretta è diversa da detected_page
oppure la sezione era mancante ed hai trovato la pagina.

UNSURE:
non ci sono elementi sufficienti.


PAGINE:

{context}


Rispondi soltanto con questo formato:

{{
  "status": "CONFIRM oppure CORRECT oppure UNSURE",
  "selected_page": 123,
  "confidence": 0.95,
  "reason": "motivazione molto breve"
}}

Se sei UNSURE usa:

{{
  "status": "UNSURE",
  "selected_page": null,
  "confidence": 0.0,
  "reason": "motivazione molto breve"
}}
""".strip()


# ============================================================
# 11. QWEN
# ============================================================

def run_qwen_validator(prompt):

    messages = [
        {
            "role": "user",
            "content": prompt
        }
    ]


    # ========================================================
    # CHAT TEMPLATE
    # ========================================================

    try:

        text_prompt = (
            qwen_processor
            .apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False
            )
        )

    except TypeError:

        text_prompt = (
            qwen_processor
            .apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
        )


    # ========================================================
    # TOKENIZZAZIONE
    # ========================================================

    inputs = qwen_processor(
        text=text_prompt,
        return_tensors="pt"
    )


    model_device = next(
        qwen_model.parameters()
    ).device


    inputs = {
        key: value.to(model_device)
        for key, value
        in inputs.items()
    }


    # ========================================================
    # FIX IMPORTANTE
    #
    # AutoProcessor può produrre campi multimodali che
    # AutoModelForCausalLM non accetta in generate().
    #
    # Li eliminiamo prima della generazione.
    # ========================================================

    unsupported_keys = [
        "mm_token_type_ids",
        "pixel_values",
        "image_grid_thw",
        "video_grid_thw",
        "pixel_values_videos"
    ]


    for key in unsupported_keys:

        if key in inputs:

            inputs.pop(key)


    # ========================================================
    # GENERAZIONE
    # ========================================================

    with torch.no_grad():

        generated_ids = qwen_model.generate(
            **inputs,
            max_new_tokens=300,
            do_sample=False,
            repetition_penalty=1.02
        )


    input_length = (
        inputs["input_ids"]
        .shape[1]
    )


    new_tokens = generated_ids[
        :,
        input_length:
    ]


    output = (
        qwen_processor
        .batch_decode(
            new_tokens,
            skip_special_tokens=True
        )[0]
        .strip()
    )


    return output


# ============================================================
# 12. PULIZIA OUTPUT
# ============================================================

def clean_llm_output(raw_output):

    text = str(
        raw_output
    ).strip()


    text = re.sub(
        r"<think>.*?</think>",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE
    )


    text = text.replace(
        "```json",
        ""
    )

    text = text.replace(
        "```JSON",
        ""
    )

    text = text.replace(
        "```",
        ""
    )


    return text.strip()


# ============================================================
# 13. PARSER ROBUSTO
# ============================================================

def parse_llm_output(raw_output):

    text = clean_llm_output(
        raw_output
    )


    # ========================================================
    # A. JSON
    # ========================================================

    json_matches = re.findall(
        r"\{[\s\S]*?\}",
        text
    )


    for candidate in reversed(
        json_matches
    ):

        try:

            parsed = json.loads(
                candidate
            )

            if isinstance(
                parsed,
                dict
            ):
                return parsed

        except Exception:
            pass


    # ========================================================
    # B. PYTHON DICT
    # ========================================================

    for candidate in reversed(
        json_matches
    ):

        try:

            parsed = ast.literal_eval(
                candidate
            )

            if isinstance(
                parsed,
                dict
            ):
                return parsed

        except Exception:
            pass


    # ========================================================
    # C. FALLBACK REGEX
    # ========================================================

    status_match = re.search(
        r"\b(CONFIRM|CORRECT|UNSURE)\b",
        text,
        flags=re.IGNORECASE
    )


    page_match = re.search(
        r"(?:selected_page|pagina|page)"
        r'["\']?\s*[:=]\s*'
        r"(null|none|\d+)",
        text,
        flags=re.IGNORECASE
    )


    confidence_match = re.search(
        r"(?:confidence|confidenza)"
        r'["\']?\s*[:=]\s*'
        r"(0(?:\.\d+)?|1(?:\.0+)?)",
        text,
        flags=re.IGNORECASE
    )


    if status_match:

        status = (
            status_match
            .group(1)
            .upper()
        )


        selected_page = None


        if page_match:

            page_value = (
                page_match
                .group(1)
                .lower()
            )


            if page_value not in [
                "null",
                "none"
            ]:

                selected_page = int(
                    page_value
                )


        confidence = 0.0


        if confidence_match:

            confidence = float(
                confidence_match
                .group(1)
            )


        reason = (
            text[:500]
            .replace("\n", " ")
            .strip()
        )


        return {
            "status": status,
            "selected_page": selected_page,
            "confidence": confidence,
            "reason": reason
        }


    return None


# ============================================================
# 14. VALIDAZIONE
# ============================================================

llm_results = []


print(
    "\n"
    + "=" * 110
)

print(
    "VALIDAZIONE QWEN3.5-9B"
)

print(
    "=" * 110
)


for i, alert_row in df_llm_alerts.iterrows():

    year = int(
        alert_row["year"]
    )

    section = str(
        alert_row["section"]
    )


    print(
        f"\n[{i + 1}/{len(df_llm_alerts)}] "
        f"{year} | {section}"
    )


    candidate_pages = (
        build_candidate_pages(
            alert_row
        )
    )


    context = (
        build_candidate_context(
            year,
            candidate_pages
        )
    )


    prompt = (
        build_llm_prompt(
            alert_row,
            candidate_pages,
            context
        )
    )


    try:

        raw_output = (
            run_qwen_validator(
                prompt
            )
        )


        parsed = (
            parse_llm_output(
                raw_output
            )
        )


    except Exception as e:

        raw_output = (
            f"ERROR DURANTE GENERAZIONE: {e}"
        )

        parsed = None


    # ========================================================
    # PARSE ERROR
    # ========================================================

    if parsed is None:

        result = {
            "year": year,
            "section": section,
            "alert_type": alert_row["type"],

            "detected_page": safe_int(
                alert_row["detected_page"]
            ),

            "deterministic_suggestion": safe_int(
                alert_row["suggested_page"]
            ),

            "candidate_pages": candidate_pages,

            "llm_status": "PARSE_ERROR",

            "llm_selected_page": None,

            "llm_confidence": 0.0,

            "llm_reason": "Output non interpretabile.",

            "raw_output": raw_output
        }


    # ========================================================
    # OUTPUT INTERPRETABILE
    # ========================================================

    else:

        status = str(
            parsed.get(
                "status",
                "UNSURE"
            )
        ).upper()


        selected_page = safe_int(
            parsed.get(
                "selected_page"
            )
        )


        try:

            confidence = float(
                parsed.get(
                    "confidence",
                    0.0
                )
            )

        except Exception:

            confidence = 0.0


        confidence = max(
            0.0,
            min(
                1.0,
                confidence
            )
        )


        reason = str(
            parsed.get(
                "reason",
                ""
            )
        )


        if status not in [
            "CONFIRM",
            "CORRECT",
            "UNSURE"
        ]:

            status = "UNSURE"


        if (
            selected_page is not None
            and
            selected_page not in candidate_pages
        ):

            reason = (
                "Pagina proposta fuori dal set "
                "dei candidati. "
                + reason
            )

            status = "UNSURE"

            selected_page = None


        result = {
            "year": year,
            "section": section,
            "alert_type": alert_row["type"],

            "detected_page": safe_int(
                alert_row["detected_page"]
            ),

            "deterministic_suggestion": safe_int(
                alert_row["suggested_page"]
            ),

            "candidate_pages": candidate_pages,

            "llm_status": status,

            "llm_selected_page": selected_page,

            "llm_confidence": confidence,

            "llm_reason": reason,

            "raw_output": raw_output
        }


    llm_results.append(
        result
    )


    print(
        f"  candidati: {candidate_pages}"
    )

    print(
        f"  risultato: {result['llm_status']}"
    )

    print(
        f"  pagina: {result['llm_selected_page']}"
    )

    print(
        f"  confidence: {result['llm_confidence']:.2f}"
    )

    print(
        f"  motivo: {result['llm_reason']}"
    )


    if (
        result["llm_status"]
        ==
        "PARSE_ERROR"
    ):

        print(
            "\n--- RAW OUTPUT QWEN ---"
        )

        print(
            raw_output
        )

        print(
            "--- FINE RAW OUTPUT ---"
        )


# ============================================================
# 15. DATAFRAME RISULTATI
# ============================================================

df_llm_validation = (
    pd.DataFrame(
        llm_results
    )
)


print(
    "\n"
    + "=" * 110
)

print(
    "RISULTATI LLM VALIDATOR"
)

print(
    "=" * 110
)


display(
    df_llm_validation[
        [
            "year",
            "section",
            "alert_type",
            "detected_page",
            "deterministic_suggestion",
            "candidate_pages",
            "llm_status",
            "llm_selected_page",
            "llm_confidence",
            "llm_reason"
        ]
    ]
)


# ============================================================
# 16. CORREZIONI PROPOSTE
# ============================================================

df_llm_corrections = (
    df_llm_validation[
        (
            df_llm_validation["llm_status"]
            ==
            "CORRECT"
        )
        &
        (
            df_llm_validation["llm_confidence"]
            >=
            LLM_MIN_CONFIDENCE
        )
        &
        (
            df_llm_validation["llm_selected_page"]
            .notna()
        )
    ]
    .copy()
    .reset_index(drop=True)
)


print(
    "\n"
    + "=" * 110
)

print(
    "CORREZIONI PROPOSTE DAL MODELLO"
)

print(
    "=" * 110
)


if df_llm_corrections.empty:

    print(
        "Nessuna correzione automatica proposta."
    )

else:

    display(
        df_llm_corrections[
            [
                "year",
                "section",
                "detected_page",
                "deterministic_suggestion",
                "llm_selected_page",
                "llm_confidence",
                "llm_reason"
            ]
        ]
    )


print(
    "\nNOTA: df_pages NON è stato modificato."
)