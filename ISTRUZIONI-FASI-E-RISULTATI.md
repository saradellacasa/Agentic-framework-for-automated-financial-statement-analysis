# Fasi 01–10 e risultati della tesi su Drive

Notebook: `notebooks/TESI_pipeline_fasi_01_10_e_risultati.ipynb`.

## Input letti da Drive (28/11)

| Fase | Percorso in `MyDrive` | Controlli prima dell'uso |
|---|---|---|
| 02 | `TESI FINAL/test_segmentazione_2025/df_pages_corretto_verifica_pdf.pkl` | 939 pagine (309/314/316) senza doppioni; colonne; 30 confini uguali alla tesi; se c'è `TESI FINAL/processed/df_pages_final.pkl`: testi identici, colonna `method` non persa, 286 sezioni cambiate (90 del 2024, 196 del 2025) |
| 05 | `TESI/final_artifacts/classifiers/topic/` | file presenti; 13 etichette uguali a quelle della fase 05 in `labels.json` e `config.json`; testa a 13 classi; `model.safetensors` completo; al caricamento nessun peso mancante o inizializzato a caso |
| 06 | `TESI/final_artifacts/classifiers/intent/` | file presenti; sei etichette uguali in `labels.json` e `config.json`; testa a 6 classi; `model.safetensors` completo; pesi diversi da quelli riaddestrati; al caricamento nessun peso mancante o inizializzato a caso |

- Se un controllo fallisce l'esecuzione si ferma con il motivo. La fase 2 non viene rieseguita e non parte alcun addestramento.
- Dopo la fase 03 devono risultare 1.439 chunk iniziali, 93 esclusi, 1.346 finali (anche per anno), altrimenti ci si ferma prima di scrivere `df_kb.pkl`.
- `INTENT_SHA256_ATTESO` (facoltativo): lo SHA256 del `model.safetensors` originale. Senza questo valore i controlli provano che il checkpoint ha la struttura giusta e non è quello riaddestrato, non che sia proprio quel file.
- La cartella degli artefatti nuovi ricorda con quali input è stata costruita (`input_verificati.json`): non accetta input diversi e il programma rifiuta le cartelle della vecchia esecuzione.
- Codice: `src/drive_inputs.py` (percorsi e controlli). Moduli operativi toccati: `05_topic_classifier.py` e `06_intent_classifier.py` (caricamento al posto dell'addestramento). Etichette, `max_length`, `label_config`, funzioni di predizione, segmentazione, chunking, retrieval e parametri: invariati. Non esiste più un modo di addestrare i classificatori (tolta anche l'opzione `--force-train`).

## Quale modello Topic viene usato

La verifica degli input confronta con SHA256 l'originale con `TESI FINAL/artifacts/models/topic/` (usato finora), sul file `model.safetensors` e sui soli pesi (nome, tipo, forma e contenuto di ogni tensore).

| Esito | Modello caricato | Tokenizer |
|---|---|---|
| pesi identici | quello usato finora | come finora (`osiria/deberta-base-italian`) |
| pesi diversi, o modello attuale assente o illeggibile | originale della tesi | quello salvato con l'originale |

L'originale deve sempre esserci e superare i controlli, altrimenti ci si ferma. **Il confronto avviene su Colab: al momento della consegna il risultato non è noto**, perché i file sono solo su Drive. La scelta è scritta nell'output della verifica e in `checkpoint_topic.json` (report della fase 05). Per confrontare subito i due file, anche prima del push, in una cella Colab con Drive montato:

```bash
!sha256sum "/content/drive/MyDrive/TESI/final_artifacts/classifiers/topic/model.safetensors" "/content/drive/MyDrive/TESI FINAL/artifacts/models/topic/model.safetensors"
```

Se i due valori coincidono i file sono identici. Se differiscono, il confronto sui soli pesi del notebook dice se cambia il modello o solo il file.

## Artefatti della vecchia esecuzione

Nessuno viene cancellato o sovrascritto dalla parte B.

**Da non riusare** (in `TESI FINAL/`):

| File o cartella | Perché |
|---|---|
| `processed/df_pages_final.pkl` (e `df_pages_2_3.pkl`, se c'è) | sezioni sbagliate in 286 pagine. Resta solo per il confronto dei testi |
| `processed/df_pages_final__structure_boundaries_final.pkl`, `__df_llm_validation.pkl`, `__df_llm_corrections.pkl`, `df_pages_segmented*.pkl`, `df_pages_structurally_checked*.pkl` | passaggi intermedi della vecchia segmentazione; nei report sono marcati ATTENZIONE |
| `artifacts/df_kb.pkl` | contiene `section`, `title`, `chunk_type` e i metadati finanziari derivati |
| `artifacts/text_index.faiss` | il testo trasformato in embedding contiene SEZIONE e TIPO CONTENUTO |
| `artifacts/execution_status.json`, `last_completed_stage.txt` | descrivono la vecchia esecuzione |
| `artifacts/models/intent/` (con `training/`) | modello riaddestrato |
| `logs/pipeline_*.log` | output delle fasi 03–10 con metadati e Intent vecchi. Dai log vecchi si riprendono solo valori che non dipendono dalle sezioni, dichiarandolo |
| risposte, confronti o test prodotti dalla vecchia pipeline; l'intera cartella `risultati_tesi/`, se già generata con la versione precedente (tutte le fasi: contiene anche i log vecchi) | dipendono dai metadati o dall'Intent vecchi. I report nuovi vanno in `risultati_tesi_segmentazione_corretta/` |

**Riusabili:** PDF, OCR e dataset; file visuali in `TESI/` (screening, `visual_descriptions_kb.csv`, mappe e ritagli delle tabelle), perché nascono dall'immagine della pagina e nei prompt entra al massimo il numero di pagina; file di `TESI/evaluation/` della tesi.

`artifacts/visual_index.faiss` non dipende dalle sezioni (embedding di anno, pagina e descrizione), ma la fase 09 lo ricostruisce comunque in memoria e salva la nuova copia in `artifacts_segmentazione_corretta/`. Sezioni e famiglie documentali delle pagine visuali sono ricalcolate dalla nuova KB.

`artifacts/models/topic/` non dipende dalla segmentazione. Viene usato solo se i suoi pesi sono identici all'originale; se sono diversi non è riutilizzabile, e nemmeno le risposte o i log prodotti con quel modello. Non viene comunque modificato.

## Correzione della fase 03

**Correzione della fase 03 (28/11), richiesta da Giovanni.** In `src/operational/03_knowledge_base.py`, riga 102, ora c'è `text = "" if pd.isna(row["text"]) else str(row["text"]).strip()`. Prima le 15 pagine senza testo (`NaN`) diventavano la parola "nan" e generavano 15 chunk finti, poi eliminati dalla pulizia. Test isolato sugli OCR reali, senza scrivere artefatti:
- prima: 1.454 chunk iniziali, 108 esclusi, 1.346 finali;
- dopo: 1.439 iniziali (478/474/487), 93 esclusi (19/28/46), 1.346 finali (459/446/441), come nella tesi.

I 1.346 chunk finali e i loro metadati restano identici; cambia solo il numero progressivo `id`, che le fasi 04–10 non usano. Chunking, pulizia e configurazioni non sono stati toccati.

## Cosa fa (ordine di esecuzione: B, poi A, poi C)

- **Parte B, pipeline.** I moduli `src/operational/` girano una fase per cella (`src/phases.py`). Il runner si ferma invece di addestrare classificatori o rifare lo screening visuale, e scrive artefatti e log in `TESI FINAL/artifacts_segmentazione_corretta` e `logs_segmentazione_corretta`.
- **Parte A, analisi e confronto.** Crea `TESI FINAL/risultati_tesi_segmentazione_corretta/` con una cartella per fase (`00_inventario` … `12_latenza`): `report_fase_NN.pdf`, `LEGGIMI.md`, `confronto_tesi.csv` (con l'**origine** di ogni valore), `input_usati.csv`. Nella radice: `INDICE_risultati_tesi.pdf`, `provenienza_metriche.csv`, `input_usati.csv`, `ambiente_esecuzione.json`. Con la sessione della parte B riesegue calibrazione, ranking testuali e visuali e routing, con Qwen bloccato. I classificatori vengono sempre ricalcolati in sola inferenza. Il contenuto precedente di una cartella va in `_archivio/`.
  Da riga di comando (senza le riesecuzioni che richiedono la sessione): `python -m src.results.export --fasi 00-12`.
- **Parte C, LLM-as-a-Judge.** Le celle del protocollo della tesi (CELLA 1–8) usano le 30 domande di `e2e_thesis_corrected_v3/benchmark_30_v3.csv` e scrivono in una cartella nuova. Sono bloccate da `ESEGUI_LLM_JUDGE = False`. La cella «Controllo di eseguibilità» (`src/results/e2e_preflight.py`) verifica i prerequisiti senza avviare nulla, GPU compresa: per riprodurre la tesi serve una NVIDIA L4 (bfloat16, 24 GB). Per riprendere un'esecuzione interrotta si scrive il nome della sua cartella in `RIPRENDI_RUN_ID`.

## Come leggere un confronto

Solo **«uguale: riprodotto»** vuol dire che il numero è stato riottenuto rieseguendo il codice. «uguale: ricalcolata su dati salvati» ricalcola la metrica ma non l'esperimento. «coincide: NON prova la riproducibilità» è un numero copiato.

## Da dove vengono i risultati

La mappa completa, risultato per risultato, con i limiti, è in [`RIPRODUCIBILITA-tecnico.md`](RIPRODUCIBILITA-tecnico.md); la sintesi è in [`RIPRODUCIBILITA.md`](RIPRODUCIBILITA.md). I valori della tesi non vengono più ripresi dai log, nemmeno da quello della vecchia esecuzione: i log sono solo allegati.

## File che la parte A legge in più (su Drive)

| File | A cosa serve |
|---|---|
| `TESI/retrieval_validation_30_reviewed.csv` | A/B e Tabella 3.2 |
| `TESI/evaluation/visual_retrieval_qrels_pdf_confirmed_targeted.csv` (con benchmark e jsonl) | Tabella 4.5 |
| `TESI/evaluation/e2e_thesis_corrected_v3/judgments_30_v3.jsonl`, `responses_30_v3.jsonl` | controllo dei giudizi |
| `TESI/evaluation/latenza_L4/latency_records_L4.jsonl` (o lo zip dei risultati) | Tabelle 5.1 e 5.2 |

Se un file manca, il risultato è `MANCANTE`: non viene sostituito.

## Prima di usarlo su Colab

Il notebook clona il repository da GitHub: serve il push di questa versione (`src/` intero, compresi `src/results/verify/` e `src/results/thesis_cells/originale/`, poi `results/notebook_originale/`, `notebooks/`, `tools/`).

Ordine: setup → verifica degli input → parte B → parte A. Parte C solo quando deciso.

## Controlli del codice

- `python tools/test_input_drive.py`: controlli sugli input, con dati fittizi.
- `python tools/test_verifiche.py`: livello di riproducibilità (senza modelli, senza Drive).
- `python tools/test_namespace_e_report.py`: nomi globali dei moduli 03–10, routing temporale, report storici senza origine, benchmark definitivo, CELLE 2 e 3 della parte C con un agente finto (OOM e ripresa dal checkpoint).
- `python tools/estrai_celle_originali.py`: rigenera le copie delle celle originali e le tabelle storiche (serve `references/`).

Nessuno esegue la pipeline, usa Qwen o addestra modelli.
