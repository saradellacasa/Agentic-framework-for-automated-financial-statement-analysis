
# ==================================================================
# Original notebook cell 56 | 05_topic_classifier
# ==================================================================
from datasets import Dataset
from scipy.special import softmax
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# CHECKPOINT DeBERTa italiano
model_checkpoint = "osiria/deberta-base-italian"

print("Model checkpoint:", model_checkpoint)

# ==================================================================
# Original notebook cell 57 | 05_topic_classifier
# ==================================================================
dataset_file = classifier_dataset_path

df = pd.read_csv(dataset_file)

df = df[
    ["split", "label", "question"]
].dropna()

df["split"] = (
    df["split"]
    .astype(str)
    .str.strip()
    .str.lower()
)

df["label"] = (
    df["label"]
    .astype(str)
    .str.strip()
)

df["question"] = (
    df["question"]
    .astype(str)
    .str.strip()
)

df = df.rename(
    columns={
        "question": "text"
    }
)

print(
    "Dataset loaded:",
    dataset_file
)

print(
    "Colonne:",
    df.columns.tolist()
)

print(
    df["split"]
    .value_counts()
)

# ==================================================================
# Original notebook cell 58 | 05_topic_classifier
# ==================================================================
label_map = {
    "assemblea_destinazione_utile": 0,
    "indicatori_economici": 1,
    "investimenti": 2,
    "premi": 3,
    "relazione_collegio_sindacale": 4,
    "relazione_gestione": 5,
    "relazione_revisione": 6,
    "rendiconto_finanziario": 7,
    "riserve_tecniche": 8,
    "risultato_esercizio": 9,
    "sinistri_indicatori_danni": 10,
    "sintesi_generale": 11,
    "situazione_patrimoniale": 12
}

reverse_label_map = {v: k for k, v in label_map.items()}

df["label"] = df["label"].map(label_map)

if df["label"].isna().any():
    print("Label non mappate:")
    display(df[df["label"].isna()])
    raise ValueError("Ci sono label non mappate. Controlla label_map.")

print("Label mappate correttamente.")
print("Numero classi:", len(label_map))
print(label_map)

# ==================================================================
# Original notebook cell 59 | 05_topic_classifier
# ==================================================================
train_df = df[df["split"] == "train"][["label", "text"]].reset_index(drop=True)

eval_df = df[
    df["split"].isin(["validation", "val", "eval"])
][["label", "text"]].reset_index(drop=True)

test_df = df[df["split"] == "test"][["label", "text"]].reset_index(drop=True)

print("train_df:", train_df.shape)
print("eval_df:", eval_df.shape)
print("test_df:", test_df.shape)

print("\nDistribuzione train:")
print(train_df["label"].value_counts().sort_index())

print("\nDistribuzione validation:")
print(eval_df["label"].value_counts().sort_index())

print("\nDistribuzione test:")
print(test_df["label"].value_counts().sort_index())

# ==================================================================
# Original notebook cell 60 | 05_topic_classifier
# ==================================================================
train_dataset = Dataset.from_pandas(train_df.reset_index(drop=True))
eval_dataset = Dataset.from_pandas(eval_df.reset_index(drop=True))
test_dataset = Dataset.from_pandas(test_df.reset_index(drop=True))

print(train_dataset)
print(eval_dataset)
print(test_dataset)

# ==================================================================
# Original notebook cell 62 | 05_topic_classifier
# ==================================================================
# Tokenizer del checkpoint originale se si usa quello; altrimenti come finora (src/drive_inputs.py).
tokenizer = AutoTokenizer.from_pretrained(
    str(TOPIC_TOKENIZER_DIR) if TOPIC_TOKENIZER_DIR else model_checkpoint
)


def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=128
    )


tokenized_train = train_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["text"],
    load_from_cache_file=False
)

tokenized_eval = eval_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["text"],
    load_from_cache_file=False
)

tokenized_test = test_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["text"],
    load_from_cache_file=False
)


# ============================================================
# LABEL ESPLICITA PER HUGGING FACE TRAINER
# ============================================================

if "label" in tokenized_train.column_names:
    tokenized_train = tokenized_train.rename_column(
        "label",
        "labels"
    )

if "label" in tokenized_eval.column_names:
    tokenized_eval = tokenized_eval.rename_column(
        "label",
        "labels"
    )

if "label" in tokenized_test.column_names:
    tokenized_test = tokenized_test.rename_column(
        "label",
        "labels"
    )


print("Tokenizzazione completata.")

print(
    "Colonne train:",
    tokenized_train.column_names
)

print(
    "Colonne validation:",
    tokenized_eval.column_names
)

print(
    "Colonne test:",
    tokenized_test.column_names
)

print("\nEsempio:")
print(tokenized_train[0])

print("\nEsempio lunghezze input_ids:")
print(len(tokenized_train[0]["input_ids"]))
print(len(tokenized_train[1]["input_ids"]))
print(len(tokenized_train[2]["input_ids"]))

# ==================================================================
# Original notebook cell 66 | 05_topic_classifier
# (training replaced by the loading of the saved checkpoint, as in
#  cell 7 of the original notebook; cells 64, 67 and 72 removed)
# ==================================================================
# TOPIC_MODEL_DIR: il checkpoint originale della tesi, oppure quello usato finora
# se i suoi pesi sono identici all'originale. Sola lettura, nessun addestramento.
topic_model_dir = Path(TOPIC_MODEL_DIR)

if "trainer" in globals():
    del trainer

if "model" in globals():
    del model

model, topic_loading_info = AutoModelForSequenceClassification.from_pretrained(
    str(topic_model_dir),
    local_files_only=True,
    output_loading_info=True
)

# Tutti i pesi devono arrivare dal checkpoint: nessuno inizializzato a caso.
topic_loading_problems = {
    key: sorted(map(str, topic_loading_info.get(key) or []))
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
}
if any(topic_loading_problems.values()):
    raise RuntimeError(
        "Topic classifier: i pesi del checkpoint non corrispondono al modello "
        f"({ {k: v[:5] for k, v in topic_loading_problems.items() if v} }). "
        "Fase interrotta, nessun addestramento."
    )
if model.config.num_labels != len(label_map):
    raise RuntimeError(
        f"Topic classifier: {model.config.num_labels} classi nel checkpoint, attese {len(label_map)}."
    )

model.to(device)

print(f"Topic classifier caricato (nessun addestramento): {topic_model_dir}")
print("Numero label:", model.config.num_labels)
print("Device:", next(model.parameters()).device)

# ==================================================================
# Original notebook cell 73 | 05_topic_classifier
# ==================================================================
id2label = {v: k for k, v in label_map.items()}

deberta_classifier = model
deberta_classifier.eval()

def predict_query_type_deberta_topk(query: str, top_k: int = 3):
    inputs = tokenizer(
        query,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    ).to(device)

    with torch.no_grad():
        outputs = deberta_classifier(**inputs)

    probs = torch.softmax(outputs.logits, dim=-1)[0]
    top_probs, top_ids = torch.topk(probs, k=top_k)

    predictions = []

    for prob, pred_id in zip(top_probs, top_ids):
        predictions.append({
            "query_type": id2label[int(pred_id.item())],
            "confidence": float(prob.item())
        })

    return predictions

# ==================================================================
# Original notebook cell 74 | 05_topic_classifier
# ==================================================================
label_config = {

    "risultato_esercizio": {
        "preferred_chunk_types": [
            "verbale_assemblea",
            "risultato_esercizio",
            "conto_economico"
        ],
        "preferred_sections": [
            "Verbale assemblea",
            "Prospetti contabili",
            "Nota integrativa"
        ]
    },

    "premi": {
        "preferred_chunk_types": [
            "premi",
            "conto_economico",
            "relazione_gestione"
        ],
        "preferred_sections": [
            "Prospetti contabili",
            "Nota integrativa"
        ]
    },

    "riserve_tecniche": {
        "preferred_chunk_types": [
            "riserve_tecniche",
            "stato_patrimoniale",
            "relazione_revisione"
        ],
        "preferred_sections": [
            "Nota integrativa",
            "Prospetti contabili",
            "Relazione Società di Revisione"
        ]
    },

    "rendiconto_finanziario": {
        "preferred_chunk_types": [
            "rendiconto_finanziario"
        ],
        "preferred_sections": [
            "Rendiconto finanziario"
        ]
    },

    "situazione_patrimoniale": {
        "preferred_chunk_types": [
            "stato_patrimoniale",
            "investimenti_titoli",
            "riserve_tecniche"
        ],
        "preferred_sections": [
            "Prospetti contabili",
            "Nota integrativa"
        ]
    },

    "indicatori_economici": {
        "preferred_chunk_types": [
            "conto_economico",
            "risultato_esercizio",
            "premi",
            "sinistri"
        ],
        "preferred_sections": [
            "Prospetti contabili",
            "Relazione sulla gestione",
            "Nota integrativa"
        ]
    },

    "investimenti": {
        "preferred_chunk_types": [
            "investimenti_titoli",
            "relazione_gestione"
        ],
        "preferred_sections": [
            "Nota integrativa",
            "Relazione sulla gestione"
        ]
    },

    "sinistri_indicatori_danni": {
        "preferred_chunk_types": [
            "sinistri",
            "relazione_gestione",
            "conto_economico",
            "riserve_tecniche"
        ],
        "preferred_sections": [
            "Relazione sulla gestione",
            "Nota integrativa"
        ]
    },

    "assemblea_destinazione_utile": {
        "preferred_chunk_types": [
            "verbale_assemblea",
            "risultato_esercizio"
        ],
        "preferred_sections": [
            "Verbale assemblea",
            "Relazione sulla gestione"
        ]
    },

    "relazione_gestione": {
        "preferred_chunk_types": [
            "relazione_gestione"
        ],
        "preferred_sections": [
            "Relazione sulla gestione"
        ]
    },

    "relazione_revisione": {
        "preferred_chunk_types": [
            "relazione_revisione"
        ],
        "preferred_sections": [
            "Relazione Società di Revisione"
        ]
    },

    "relazione_collegio_sindacale": {
        "preferred_chunk_types": [
            "relazione_collegio_sindacale"
        ],
        "preferred_sections": [
            "Relazione Collegio Sindacale"
        ]
    },

    "sintesi_generale": {
        "preferred_chunk_types": [
            "verbale_assemblea",
            "risultato_esercizio",
            "relazione_gestione",
            "conto_economico",
            "stato_patrimoniale",
            "rendiconto_finanziario",
            "relazione_revisione",
            "relazione_collegio_sindacale"
        ],
        "preferred_sections": [
            "Verbale assemblea",
            "Relazione sulla gestione",
            "Prospetti contabili",
            "Nota integrativa",
            "Rendiconto finanziario",
            "Relazione Società di Revisione",
            "Relazione Collegio Sindacale"
        ]
    }
}

# ==================================================================
# Original notebook cell 75 | 05_topic_classifier
# ==================================================================
def classify_query(query: str, top_k: int = 3) -> Dict:
    preds = predict_query_type_deberta_topk(query, top_k=top_k)

    preferred_chunk_types = []
    preferred_sections = []

    for pred in preds:
        config = label_config.get(pred["query_type"], {})

        preferred_chunk_types.extend(
            config.get("preferred_chunk_types", [])
        )

        preferred_sections.extend(
            config.get("preferred_sections", [])
        )

    preferred_chunk_types = list(dict.fromkeys(preferred_chunk_types))
    preferred_sections = list(dict.fromkeys(preferred_sections))

    return {
        "query_type": preds[0]["query_type"],
        "confidence": preds[0]["confidence"],
        "top_predictions": preds,
        "preferred_chunk_types": preferred_chunk_types,
        "preferred_sections": preferred_sections,
        "classifier": "deberta_top3"
    }

# ==================================================================
# Original notebook cell 77 | 05_topic_classifier
# ==================================================================
def extract_query_features(query):
    q = normalize_text_for_metadata(query)

    # Gestione semplice delle negazioni
    negates_sinistri = (
        "non i sinistri" in q
        or "non sinistri" in q
        or "non dei sinistri" in q
        or "non riguarda i sinistri" in q
    )

    return {
        # Ramo assicurativo
        "asks_danni": contains_any(
            q,
            ["danni", "rami danni", "gestione danni"]
        ),

        "asks_vita": contains_any(
            q,
            ["vita", "rami vita", "gestione vita"]
        ),

        # Risultato / utile
        "asks_utile": contains_any(
            q,
            [
                "utile",
                "risultato",
                "guadagnato",
                "guadagno",
                "risultato finale"
            ]
        ),

        # Premi / raccolta assicurativa
        "asks_premi": contains_any(
            q,
            [
                "premi",
                "premi lordi",
                "premi contabilizzati",
                "raccolta",
                "raccolto",
                "contratti assicurativi",
                "raccolta premi"
            ]
        ),

        # Sinistri e indicatori danni
        "asks_sinistri": (
            not negates_sinistri
            and contains_any(
                q,
                [
                    "sinistri",
                    "oneri relativi ai sinistri",
                    "rapporto sinistri"
                ]
            )
        ),

        # Riserve tecniche
        "asks_riserve": contains_any(
            q,
            [
                "riserve",
                "riserva",
                "riserve tecniche",
                "accantonamenti tecnici",
                "accantonamenti"
            ]
        ),

        # Investimenti
        "asks_investimenti": contains_any(
            q,
            [
                "investimenti",
                "titoli",
                "obbligazioni",
                "azioni",
                "partecipazioni"
            ]
        ),

        # Stato patrimoniale
        "asks_stato_patrimoniale": contains_any(
            q,
            [
                "stato patrimoniale",
                "situazione patrimoniale",
                "patrimonialmente",
                "attivo",
                "passivo",
                "patrimonio",
                "patrimonio netto",
                "crediti",
                "debiti",
                "ratei",
                "risconti"
            ]
        ),

        # Solvency / capitale
        "asks_solvency": contains_any(
            q,
            [
                "solvency",
                "solvibilità",
                "scr",
                "mcr"
            ]
        ),

        # Indicatori tecnici Danni
        "asks_indicatori_danni": contains_any(
            q,
            [
                "combined ratio",
                "loss ratio",
                "expense ratio",
                "sinistri a premi"
            ]
        ),

        # Assemblea / destinazione utile
        "asks_governance_assemblea": contains_any(
            q,
            [
                "assemblea",
                "azionista",
                "delibera",
                "deliberazione",
                "verbale",
                "destinazione dell'utile",
                "destinazione utile"
            ]
        ),

        # Revisione / controllo
        "asks_revisione_controllo": contains_any(
            q,
            [
                "revisione",
                "revisore",
                "kpmg",
                "collegio sindacale",
                "società di revisione",
                "organo di controllo",
                "controllo interno",
                "sindaci"
            ]
        ),

        # Domanda numerica
        "asks_number": contains_any(
            q,
            [
                "qual è",
                "quanto",
                "pari a",
                "importo",
                "valore",
                "valori",
                "dimensione",
                "dimensioni"
            ]
        ),

        # Percentuali / ratio
        "asks_percentage": (
            "%" in q
            or contains_any(
                q,
                [
                    "ratio",
                    "percentuale",
                    "percentuali"
                ]
            )
        )
    }
