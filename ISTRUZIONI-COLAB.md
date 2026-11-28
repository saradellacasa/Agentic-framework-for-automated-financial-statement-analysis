# Esecuzione Colab notturna, TESI FINAL

Questa modifica riguarda `src/full_pipeline.py` e **non cambia gli algoritmi** del notebook.

## Che cosa fa

- `--drive-root` indirizza gli artefatti gestiti dalla CLI verso `TESI FINAL/artifacts_segmentazione_corretta` (il Topic in `artifacts/models/topic` è solo confrontato con l'originale) e i file visuali verso `TESI FINAL/visual`.
- Legge da Drive la segmentazione corretta e il classificatore Intent originale, dopo averli controllati (`ISTRUZIONI-FASI-E-RISULTATI.md`).
- Prima del run salva su Drive una copia dei checkpoint della fase 2 in `TESI FINAL/processed`, ripristinando i checkpoint **mancanti** in `data/processed` quando necessario.
- Topic classifier: usa quello di `artifacts/models/topic` solo se i pesi sono identici all'originale della tesi, altrimenti carica l'originale. L'Intent classifier è sempre quello originale.
- Il Visual Retrieval continua a usare le cache CSV incrementali già previste dal modulo originale.
- Controlla prima dell'esecuzione che i PDF siano realmente disponibili nei percorsi del registro.

## Limite importante

**Non è un resume completo per stage**: le funzioni tra 03 e 10 condividono variabili e devono essere ricostruite nello stesso processo. In un nuovo run, 03 e 04 si rieseguono, i classificatori riutilizzano i modelli salvati, lo stage 09 può riprendere le proprie scansioni già presenti su Drive. L'intero stage 09 può comunque ripetere ulteriori operazioni. `execution_status.json` rimane descrittivo, non decide cosa saltare.

## Colab, eseguire dopo aver fatto push e aggiornato la clone

```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/Agentic-framework-for-automated-financial-statement-analysis
!pip install -q -r requirements.txt
!python -m src.full_pipeline run --drive-root '/content/drive/MyDrive/TESI FINAL'
```

Assicurati che `data/raw/` contenga i tre PDF e che esista `data/processed/documents_registry.json` (`python -m src.cli import`). Le pagine con le sezioni non vengono lette da `data/processed`: arrivano da `test_segmentazione_2025/`. Gli OCR non sono ricalcolati da questa CLI. La CLI per le fasi 09 e successive non ha i controlli sullo screening visuale del notebook: per l'esecuzione usa il notebook.

**Nessun addestramento:** le fasi 05 e 06 possono solo caricare. Se manca un checkpoint originale, la CLI si ferma.

**Disconnessione Colab:** il processo si interrompe. I file già scritti su Drive rimangono; il comando va avviato di nuovo manualmente, non riprende da solo in background.

## Controllo file su Drive

```python
from pathlib import Path
p = Path('/content/drive/MyDrive/TESI FINAL')
for folder in ['test_segmentazione_2025', '../TESI/final_artifacts/classifiers/topic', '../TESI/final_artifacts/classifiers/intent']:
    q = p/folder
    print(folder, q.exists(), len(list(q.iterdir())) if q.is_dir() else 0)
```

Non pubblicare su GitHub PDF, file di Drive, token o checkpoint.
