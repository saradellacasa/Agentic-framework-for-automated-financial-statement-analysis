
# ==================================================================
# Original notebook cell 81 | 06_intent_classifier
# ==================================================================
# ============================================================
# LIBERA MEMORIA GPU PRIMA DEL TRAINING INTENT
# ============================================================

import gc
import torch


# Il classificatore TOPIC è già stato addestrato/valutato.
# Rimuoviamo dalla GPU gli oggetti pesanti che non servono
# durante il training del classificatore INTENT.

if "trainer" in globals():
    del trainer

if "model" in globals():
    del model


gc.collect()

if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()


print("Memoria GPU liberata.")

if torch.cuda.is_available():
    free_mem, total_mem = torch.cuda.mem_get_info()

    print(
        f"GPU libera: {free_mem / 1024**3:.2f} GB "
        f"/ {total_mem / 1024**3:.2f} GB"
    )

# ==================================================================
# Original notebook cell 82 | 06_intent_classifier
# ==================================================================
# Checkpoint originale della tesi, letto da Drive (percorso e controlli: src/drive_inputs.py).
# Nessun addestramento e nessuna scrittura nella cartella del modello.
INTENT_MODEL_CHECKPOINT = str(INTENT_MODEL_DIR)
INTENT_LABEL_MAP = {
    "lookup": 0,
    "explanation": 1,
    "comparison": 2,
    "summary": 3,
    "list": 4,
    "location": 5
}

INTENT_ID2LABEL = {
    value: key
    for key, value in INTENT_LABEL_MAP.items()
}


intent_df = pd.read_csv(
    intent_classifier_dataset_path
)

intent_df = intent_df[
    ["split", "label", "question"]
].dropna()


intent_df["split"] = (
    intent_df["split"]
    .astype(str)
    .str.strip()
    .str.lower()
)

intent_df["label"] = (
    intent_df["label"]
    .astype(str)
    .str.strip()
)

intent_df["question"] = (
    intent_df["question"]
    .astype(str)
    .str.strip()
)


intent_df["label_id"] = (
    intent_df["label"]
    .map(INTENT_LABEL_MAP)
)


if intent_df["label_id"].isna().any():
    raise ValueError(
        "Sono presenti intent non riconosciuti."
    )


print("Dataset intent:", intent_df.shape)

print("\nSplit:")
print(
    intent_df["split"].value_counts()
)

print("\nDistribuzione intent:")
print(
    intent_df["label"].value_counts()
)

# ==================================================================
# Original notebook cell 83 | 06_intent_classifier
# ==================================================================
intent_train_df = (
    intent_df[intent_df["split"] == "train"][["question", "label_id"]]
    .rename(columns={"question": "text", "label_id": "label"})
    .reset_index(drop=True)
)

intent_eval_df = (
    intent_df[intent_df["split"] == "validation"][["question", "label_id"]]
    .rename(columns={"question": "text", "label_id": "label"})
    .reset_index(drop=True)
)

intent_test_df = (
    intent_df[intent_df["split"] == "test"][["question", "label_id"]]
    .rename(columns={"question": "text", "label_id": "label"})
    .reset_index(drop=True)
)

intent_train_dataset = Dataset.from_pandas(intent_train_df)
intent_eval_dataset = Dataset.from_pandas(intent_eval_df)
intent_test_dataset = Dataset.from_pandas(intent_test_df)

intent_tokenizer = AutoTokenizer.from_pretrained(INTENT_MODEL_CHECKPOINT, local_files_only=True)


def tokenize_intent_batch(examples):
    return intent_tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=128
    )


intent_train_tokenized = intent_train_dataset.map(
    tokenize_intent_batch, batched=True, remove_columns=["text"]
)

intent_eval_tokenized = intent_eval_dataset.map(
    tokenize_intent_batch, batched=True, remove_columns=["text"]
)

intent_test_tokenized = intent_test_dataset.map(
    tokenize_intent_batch, batched=True, remove_columns=["text"]
)

print("Train:", len(intent_train_tokenized))
print("Validation:", len(intent_eval_tokenized))
print("Test:", len(intent_test_tokenized))

# ==================================================================
# Original notebook cell 85 | 06_intent_classifier
# (training replaced by the loading of the thesis checkpoint, as in
#  cell 7 of the original notebook)
# ==================================================================
intent_model, intent_loading_info = AutoModelForSequenceClassification.from_pretrained(
    INTENT_MODEL_CHECKPOINT,
    local_files_only=True,
    output_loading_info=True
)

# Tutti i pesi devono arrivare dal checkpoint: nessuno inizializzato a caso.
intent_loading_problems = {
    key: sorted(map(str, intent_loading_info.get(key) or []))
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
}
if any(intent_loading_problems.values()):
    raise RuntimeError(
        "Intent classifier: i pesi del checkpoint non corrispondono al modello "
        f"({ {k: v[:5] for k, v in intent_loading_problems.items() if v} }). "
        "Fase interrotta, nessun addestramento."
    )

if {int(k): v for k, v in intent_model.config.id2label.items()} != INTENT_ID2LABEL:
    raise RuntimeError(
        f"Intent classifier: etichette del checkpoint diverse da quelle attese: {intent_model.config.id2label}"
    )

print(f"Intent classifier originale della tesi caricato (nessun addestramento): {INTENT_MODEL_CHECKPOINT}")

# ==================================================================
# Original notebook cell 89 | 06_intent_classifier
# ==================================================================
intent_classifier = intent_model
intent_classifier.to(device)
intent_classifier.eval()


def detect_query_intent_v2(query):
    """
    Classifica l'intent operativo della query
    utilizzando DeBERTa fine-tuned.

    Output compatibile con il precedente
    semantic intent detector.
    """

    inputs = intent_tokenizer(
        query,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    ).to(device)

    with torch.no_grad():
        outputs = intent_classifier(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=-1)[0]
    ranked_ids = torch.argsort(probabilities, descending=True)

    ranked_intents = []

    for intent_id in ranked_ids:
        intent_id = int(intent_id.item())
        intent_name = INTENT_ID2LABEL[intent_id]
        score = float(probabilities[intent_id].item())

        ranked_intents.append((intent_name, score))

    primary_intent = ranked_intents[0][0]
    primary_score = ranked_intents[0][1]
    second_score = ranked_intents[1][1] if len(ranked_intents) > 1 else 0.0

    return {
        "primary_intent": primary_intent,
        "primary_score": primary_score,
        "margin": primary_score - second_score,
        "top_intents": ranked_intents[:3],
        "all_scores": {intent: score for intent, score in ranked_intents},
        "classifier": "deberta_intent_v1"
    }


print("DeBERTa Intent classifier attivo.")

# ==================================================================
# Original notebook cell 92 | 06_intent_classifier
# ==================================================================
# ============================================================
# RIPORTA TOPIC CLASSIFIER SU GPU
# ============================================================

deberta_classifier.to(device)
deberta_classifier.eval()

print("DeBERTa topic classifier device:", next(deberta_classifier.parameters()).device)

# ==================================================================
# Original notebook cell 93 | 06_intent_classifier
# ==================================================================
# ============================================================
# RIPORTA INTENT CLASSIFIER SU GPU
# ============================================================

intent_classifier.to(device)
intent_classifier.eval()

print("Intent classifier device:", next(intent_classifier.parameters()).device)
