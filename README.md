# Agentic framework for financial statement analysis

Repository Python estratta dal notebook di ricerca sui bilanci Generali Italia 2023–2025. Il package si chiama **`src`**. Questo repository mantiene i moduli operativi 03–10 nell'ordine originario, con namespace condiviso, per preservare le dipendenze del notebook. Non è ancora un refactor con stage indipendenti.

## Ambienti

- **VS Code e GitHub** per modifiche e versionamento.
- **Google Colab con GPU** per training e inferenza; Qwen3.5-9B senza quantizzazione può eccedere la VRAM di una T4.
- **Google Drive** per conservare modelli e file visuali tra runtime.

## Requisiti

```bash
pip install -r requirements.txt
```

In Colab, per OCR: `!apt-get install -y tesseract-ocr tesseract-ocr-ita`.
La dipendenza CUDA `causal-conv1d` è opzionale e potrebbe richiedere compilazione: non è necessaria al funzionamento di base.

## Input

- `data/raw/AnnualReport2023.pdf` (e 2024, 2025)
- `data/ocr/ocr_2023.pkl` (e 2024, 2025) per riusare l'OCR
- `data/datasets/topic_classifier.csv`, `intent_classifier.csv`, `intent_challenge.csv`

## Primi stage, eseguiti dalla root

```bash
python -m src.cli import
python -m src.cli extract
python -m src.cli segment
python -m src.cli validate
python -m src.cli qwen-validate
python -m src.cli analyze
```

Se sono presenti `data/processed/df_pages_final.pkl` e `documents_registry.json`, non ripetere l'OCR. I checkpoint in `data/processed/` sono file pickle: caricare solo file fidati.

## Stage operativi 03–10 con artefatti persistenti

Montare Drive in Colab:

```python
from google.colab import drive
drive.mount('/content/drive')
```

Poi dalla root:

```bash
python -m src.full_pipeline run --until 03_knowledge_base --artifacts-dir '/content/drive/MyDrive/TESI FINAL/artifacts_segmentazione_corretta' --topic-model-dir '/content/drive/MyDrive/TESI FINAL/artifacts/models/topic'
python -m src.full_pipeline run --artifacts-dir '/content/drive/MyDrive/TESI FINAL/artifacts_segmentazione_corretta' --topic-model-dir '/content/drive/MyDrive/TESI FINAL/artifacts/models/topic' --visual-dir '/content/drive/MyDrive/TESI FINAL/visual'
```

Le fasi 03–10 leggono da Drive la segmentazione corretta e i classificatori originali Topic e Intent della tesi (percorsi e controlli in `ISTRUZIONI-FASI-E-RISULTATI.md`). Il Topic indicato con `--topic-model-dir` viene usato solo se i suoi pesi sono identici all'originale. Nessuna opzione addestra i classificatori. Come `--artifacts-dir` usa una cartella nuova: quelle della vecchia esecuzione vengono rifiutate. **Non cancellare le cartelle dei modelli**. La CLI ricalcola attualmente KB e indici testuali (rapidi), e ricarica i classificatori, ma **non salta in modo affidabile gli stage 07–10**, che mantengono variabili condivise. Il marker `execution_status.json` è solo informativo.

I checkpoint della fase 2 in `data/processed/` non alimentano più le fasi 03–10. Il `documents_registry.json` deve puntare a PDF esistenti nel nuovo runtime.

La cartella visuale (`--visual-dir`) contiene screening, descrizioni delle pagine, immagini e mappe delle tabelle. La produzione è incrementale in alcune sezioni, ma **non esiste ancora un resume generale transazionale** per tutto lo stage 09.

## Limitazioni documentate

- Le celle originarie contengono effetti collaterali e dipendenze tra stage; mantenuti per fedeltà all'implementazione della ricerca.
- **Riproducibilità dei risultati della tesi:** vedi `RIPRODUCIBILITA.md`. Il notebook `notebooks/TESI_pipeline_fasi_01_10_e_risultati.ipynb` si esegue in ordine B (pipeline), A (analisi e confronto), C (end-to-end, disattivato). Il protocollo LLM-as-a-Judge è nella parte C e non è mai stato rieseguito in questa revisione.
- I file originali possono contenere dati da non distribuire pubblicamente. Valuta prima di rendere pubblica la repository.
- Nessuna esecuzione end-to-end con GPU è stata condotta durante questa revisione.

Per il disegno dei moduli e i limiti della ripresa, vedi `docs/architecture.md`.
