# Architettura e stato della migrazione

**Stato:** migration bridge fedelmente estratto dal notebook, non una pipeline indipendente per stage.

`src/pipeline.py` esegue importazione, OCR, segmentazione, validazione strutturale e Qwen fino al checkpoint `df_pages_final.pkl`.

`src/full_pipeline.py` rilegge il checkpoint, carica i moduli 03–10 in un unico contesto Python e conserva gli indici e i modelli in una cartella configurabile. Il cache dei due classificatori impedisce un training ripetuto se il modello finale esiste. Il file `execution_status.json` non autorizza a saltare stage, perché gli oggetti Python e le funzioni non sono interamente serializzabili.

## Che cosa manca per uno stage-runner veramente autonomo

1. Esplicitare input/output di ogni modulo e rifattorizzare le funzioni che dipendono da globali condivise.
2. Definire un loader verificabile per ogni stage, comprensivo di funzioni, pesi, metadati e versioni dei modelli.
3. Completare il salvataggio atomico e il controllo della compatibilità dei checkpoint.
4. Migrare separatamente benchmark, giudici LLM e varianti di evaluation dal notebook, escludendo il materiale marcato 'DA BUTTARE'.

## Riproducibilità

Per gli esperimenti salvare commit Git, versioni Python/PyTorch/CUDA, modello e configurazioni, insieme ai dati di input. Alcuni pacchetti in requirements non sono ancora pinning rigoroso per versione. Non sostituire i risultati scientifici precedenti con quelli di questa migrazione senza una verifica quantitativa.
