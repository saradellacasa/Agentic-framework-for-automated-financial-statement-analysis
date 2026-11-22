"""Original notebook cell 21; migrated without changing algorithms.
Requires stage runner context; not intended for standalone import.
"""
# ============================================================
# 2.6A CARICAMENTO QWEN3.5-9B
# ============================================================
#
# CREA:
# - qwen_processor
# - qwen_model
#
# Da eseguire PRIMA della 2.6
# ============================================================

import torch

from transformers import (
    AutoProcessor,
    AutoModelForCausalLM
)


# ============================================================
# 1. MODELLO
# ============================================================

QWEN_MODEL_NAME = "Qwen/Qwen3.5-9B"


# ============================================================
# 2. DEVICE
# ============================================================

if torch.cuda.is_available():

    print(
        "GPU disponibile:",
        torch.cuda.get_device_name(0)
    )

else:

    print(
        "ATTENZIONE: GPU non disponibile."
    )


# ============================================================
# 3. PROCESSOR
# ============================================================

print(
    "\nCaricamento processor..."
)


qwen_processor = (
    AutoProcessor
    .from_pretrained(
        QWEN_MODEL_NAME,
        trust_remote_code=True
    )
)


print(
    "Processor caricato."
)


# ============================================================
# 4. MODELLO
# ============================================================

print(
    "\nCaricamento modello..."
)


qwen_model = (
    AutoModelForCausalLM
    .from_pretrained(
        QWEN_MODEL_NAME,
        torch_dtype=(
            torch.bfloat16
            if torch.cuda.is_available()
            else torch.float32
        ),
        device_map="auto",
        trust_remote_code=True
    )
)


qwen_model.eval()


print(
    "Modello caricato."
)


# ============================================================
# 5. CHECK
# ============================================================

print(
    "\n"
    + "=" * 80
)

print(
    "CHECK QWEN"
)

print(
    "=" * 80
)


print(
    "qwen_processor:",
    type(qwen_processor)
)


print(
    "qwen_model:",
    type(qwen_model)
)


print(
    "device modello:",
    next(qwen_model.parameters()).device
)


print(
    "\nQwen pronto per la sezione 2.6."
)