# Mappa della riproducibilità, risultato per risultato (28/11)

Documento tecnico di `RIPRODUCIBILITA.md`.

**Colonna «Verificato qui».** «Sì» = rieseguito il 28/11 sul Mac su dati veri e coincidente. «Colab» = il codice c'è ed è collaudato, ma i dati veri stanno solo su Drive: il valore **non è stato verificato**. Il collaudo locale ha usato classificatori riaddestrati sul Mac e file di valutazione finti: quei numeri non sono risultati della tesi.

## Ostacoli trovati nella versione precedente

| # | Problema | Correzione |
|---|---|---|
| 1 | Le confusion matrix dei classificatori erano copiate dal notebook e risultavano «uguali» alla tesi. La verifica era facoltativa, non controllava i pesi mancanti e preparava il dataset in modo diverso dalla pipeline | Inferenza di default sul checkpoint originale, con dataset e tokenizzazione del codice delle fasi 05/06, stop se manca un peso, SHA256 prima e dopo |
| 2 | Tabella 4.5: se esisteva `visual_retrieval_metrics.csv` veniva usato così com'era; i qrels confermati sul PDF non erano mai letti | Calcolo dai tre file indicati, ultima riga per domanda. Il CSV salvato è solo diagnostica |
| 3 | Grid search, A/B, Tabella 3.2 e soglia: solo output storici. La Tabella 3.2 era ritrascritta a mano da `thesis_reference.py` | Celle originali rieseguite nella sessione; confronto cella per cella con le tabelle salvate a precisione piena |
| 4 | Conteggi 598 / 596 / 22 / 9 e configurazioni letti dai log, anche da quello della **vecchia esecuzione** | Conteggi dai file di screening e KB; configurazioni dal codice; i log sono solo allegati |
| 5 | Routing: metriche solo sulle predizioni salvate | Anche routing rieseguito sulle 120 domande (cella originale 242), confrontato caso per caso |
| 6 | Capitolo 5 (Tabelle 5.1 e 5.2) assente | Nuova fase 12 dai record grezzi |
| 7 | Audit manuale (numeri trascritti) con grafico marcato «GENERATO» | Marcato `TESTO_TESI`, `ATTENZIONE`, non riproducibile |
| 8 | I file di una vecchia esportazione restavano nella cartella accanto ai nuovi | La cartella precedente viene spostata in `_archivio/` |
| 9 | Nessuna impronta di input, codice o ambiente | `input_usati.csv`, `ambiente_esecuzione.json`, `provenienza_metriche.csv` |
| 10 | La cella 248 creava una cartella dentro `TESI/evaluation` | Ricollocata nella cartella dei risultati |

## Mappa per fase

| Risultato (tesi) | Da dove viene ora | Origine | Verificato qui | Dipendenze e limiti |
|---|---|---|---|---|
| Tab. 3.1, pagine | PDF | RICALCOLATO | Sì | |
| 902/939 pagine con <60 caratteri nativi | PyMuPDF sui PDF | RICALCOLATO | Sì | versione PyMuPDF non fissata |
| 1,40 M caratteri, 234 mila parole, 84 e 15 pagine, 1.483–1.499 medi | testo OCR salvato | SU_SALVATI | Sì (copia locale dell'OCR) | OCR non rieseguito |
| Fig. 3.2–3.4 | `exploratory_analysis.py` | SU_SALVATI | Sì, generate | confronto visivo con `storico/` |
| Confini e pagine per sezione | `df_pages_corretto_verifica_pdf.pkl` | DRIVE | No | **circolare**: il file è accettato solo se i confini sono quelli della tesi. Il modo in cui è stato costruito non è nella repository |
| Alert del validatore (1 warning nel 2023 e 2024, 0 errori), correzioni di Qwen 42→198 e mancante→34 | output salvati delle celle 19 e 23 | NOTEBOOK | No | validatore, OCR dei sommari e Qwen non rieseguiti |
| Composizione dei benchmark (Tab. 4.1) e validazione 18+12 | file di benchmark | SU_SALVATI | **Colab** | |
| Test sul bilancio 2021 di 358 pagine (3.3.2) | nessuna fonte | assente | No | **non riproducibile** |
| 1.439 / 93 / 1.346 e statistiche dei chunk | codice della fase 03 | RICALCOLATO | Sì | ingresso: OCR salvato |
| Indice FAISS | confronto indice salvato / vettori della sessione | RICALCOLATO con sessione, altrimenti DRIVE | Sì (indice scritto dal banco di prova) | modello di embedding senza revisione fissata |
| Tab. 4.1, split dei dataset; nessun duplicato esatto tra split | dataset CSV, cella 237 | RICALCOLATO | Sì (copie in `dati_drive`) | SHA256 diverso dalla copia nota = ATTENZIONE |
| Tab. 4.2 classificatori, Fig. 4.1–4.2, errori citati | inferenza sul checkpoint originale | RICALCOLATO | **Colab** | in locale: stesse predizioni delle funzioni della pipeline, 650/650 e 300/300 |
| Pesi 0,15/0,50/0,35, soglia 0,40 | codice del modulo 07 | CODICE | Sì | |
| Grid search 120×24, soglia 13 valori (3.4.3) | celle 109–116, 126, 129, 131 | RICALCOLATO | **Colab** | vedi «Calibrazione» sotto |
| A/B e Tab. 3.2 | celle 118–124 | RICALCOLATO | **Colab** | serve `TESI/retrieval_validation_30_reviewed.csv` (annotazioni riviste a mano) |
| Tab. 4.3 e 4.4 | celle 248–251 e 258 sui file salvati | SU_SALVATI | **Colab** | **nessuna cella del notebook crea** `retrieval_source_judgments_900_provisional.csv` né `text_evidence_selection_results.csv` |
| Ranking testuali rigenerati | procedura ricostruita | RICALCOLATO | **Colab** | vale solo dove le pagine coincidono; la procedura BM25 è la più incerta |
| 4.1, nessuna domanda in comune con calibrazione e validazione | cella 253 | RICALCOLATO | **Colab** | servono QRELS e i set storici |
| Configurazione di Qwen (3.5) | testo dei moduli 08 e 10 | CODICE | Sì | confronto Mistral/Qwen solo qualitativo, non rieseguito |
| 598 (199/199/200), 596, 22 chart, 9 mixed | screening e KB con il codice delle celle 155/164/168 | SU_SALVATI | Sì (copie in `dati_drive`) | screening e descrizioni di Qwen non rieseguiti |
| Mappa delle tabelle, Fig. 3.5 | mappa salvata e figure storiche | DRIVE / NOTEBOOK | No | **Fig. 3.5 non rigenerata** |
| Tab. 4.5 sui ranking salvati | cella 271 + i tre file | SU_SALVATI | **Colab** | la funzione è collaudata su valori calcolati a mano |
| Tab. 4.5 sui ranking rigenerati | parametri della cella 270 | RICALCOLATO | **Colab** | |
| Tab. 4.2 routing, Fig. 4.3 sulle predizioni salvate | celle 242/245 (copie della versione «metriche finali») | SU_SALVATI | **Colab** | |
| Routing rieseguito | `evaluate_routing_decision`, cella originale 242 | RICALCOLATO | **Colab** | dipende dai due classificatori. In origine un primo run era fallito per la mappa delle etichette (cella 241): ora è controllata |
| Tab. 4.6 e copertura Faithfulness | medie dei punteggi salvati, confronto con i giudizi grezzi | SU_SALVATI | **Colab** | risposte e giudizi non rigenerati. 25 giudizi su 30 vengono da uno zip caricato a mano (cella 287): **la loro generazione non è ricostruibile** |
| Audit PASS/WARNING/FAIL, Tab. 4.7, Fig. 4.4 | testo della tesi | TESTO_TESI | No | **non riproducibile**: non esiste un file |
| Casi di studio 4.5.4, Fig. 4.5–4.10 | file salvati | DRIVE | No | non rigenerati |
| Tab. 5.1, quote, correlazioni, ripetibilità | record grezzi L4 | SU_SALVATI | **Sì, tutti** | misura non ripetuta |
| Tab. 5.2, 205 letture, 104/101, 58 esercizi | record grezzi L4 | SU_SALVATI | **Sì, tutti** | classificazione delle letture secondo le regole dell'analisi del 23/11 |
| p < 0,001 delle correlazioni, «circa 92%» del tempo in letture, 3,5 letture per esercizio | record grezzi L4 | SU_SALVATI | **Sì** | |

## Regole sugli esiti (dopo la revisione indipendente)

- **Controlli di coerenza** (classifiche identiche, celle diverse dallo storico, giudizi contro tabella): esito a parte, mai contati come «riprodotto».
- **Ranking testuali rigenerati:** una riga delle Tabelle 4.3/4.4 vale «riprodotto» solo se quel sistema (o pool e selezione) restituisce le stesse pagine per tutte le 60 domande. Altrimenti l'origine è `RICOSTRUITO_NON_CONFERMATO`.
- **`text_index.faiss` e `df_kb.pkl`:** dopo la parte B sono i file appena scritti dalla stessa sessione. Il confronto è di integrità; la prova è il calcolo in memoria.
- Ogni riga del quadro porta sessione, data e SHA del codice; ogni cartella ha il proprio `ambiente_esecuzione.json`. Se il quadro unisce esecuzioni diverse compare un avviso.
- Le tabelle storiche si confrontano a 4 decimali; della griglia si controlla anche l'ordine delle prime 15.

## Calibrazione: cosa è emerso

1. **Il punteggio calibrato non è quello operativo.** Le celle di calibrazione sommano FAISS, BM25 e metadati. `retrieve_documents_smart_v2` aggiunge il bonus di perimetro contabile, non nullo nel 4,8% dei candidati in cache nel collaudo locale. È così anche nel notebook originale: non è stato cambiato.
2. **Collaudo locale (classificatori riaddestrati).**
   - Migliore della griglia ancora 0,15/0,25/0,60; soglia migliore ancora 0,45, con copertura e completezza uguali a 0,40.
   - Valori diversi: obiettivo del migliore 0,4830 contro 0,5366; soglie 0,4023 / 0,4017 contro 0,4033 / 0,4027.
   - I Top 5 stampati nel notebook per C15 e C22 sono identici (4 classifiche su 4).
   - Nella griglia lo scarto del Hit@5 per la configurazione B corrisponde a due domande, C04 e C10.
   - **La causa non è dimostrata.** L'ipotesi è che le confidenze del Topic riaddestrato cambino il punteggio dei metadati (`compute_metadata_score_v2` le usa). La prova è la riesecuzione su Colab con i checkpoint originali; `ranking_per_domanda_C01_C24.csv` mostra le domande interessate.
3. La validazione A/B non è stata collaudata sui dati veri: manca il CSV delle 30 domande riviste. La tesi stessa nota che quelle annotazioni sono state ampliate dopo aver guardato i risultati.

## Ambiente

`requirements.txt` non fissa le versioni, a parte `transformers>=4.57.0`, e nessun modello Hugging Face ha una revisione fissata (MiniLM, tokenizer `osiria/deberta-base-italian`, Qwen3.5-9B). Le versioni del run della tesi non sono ricostruibili con certezza. Ogni esportazione ora salva le versioni usate. Ho aggiunto, senza versione, `opencv-python-headless`, `scipy` e `ipython`: sono usati dal codice e in Colab ci sono già. Nessuna versione è stata fissata a posteriori. **La parte A non è stata provata con pandas 2**, la serie di Colab: in locale c'è pandas 3, e provarlo richiede di scaricare pacchetti.

## Come sono fatte le riesecuzioni

- Celle originali copiate byte per byte in `src/results/thesis_cells/originale/` (`tools/estrai_celle_originali.py`); se una copia cambia, il codice si ferma. I numeri sono quelli di `references/notebook_originale_tesi.ipynb`.
- Quando una cella scrive su Drive (242, 270, 271) si usano solo le sue funzioni.
- Girano in una copia del namespace e con `qwen_model.generate` bloccato.

## Collaudi del 28/11

- **Test end-to-end e LLM-as-a-Judge: mai avviati.** Controllo solo statico: sintassi, nomi definiti, firma di `agentic_financial_assistant`, celle 3–8 identiche all'originale (la 1 cambia la cartella di uscita; la 2 il file del benchmark e tre colonne facoltative). In più c'è `src/results/e2e_preflight.py`, che controlla i prerequisiti su Colab senza chiamare modelli; i suoi test usano un agente finto che fallisce se chiamato.
- Clone pulito (come dopo il push), anche senza `references/`: nessun file escluso da `.gitignore`, test superati (saltato solo quello che richiede il notebook originale).
- `tools/test_input_drive.py`: 72/72. Tre test sono stati riscritti **di proposito**: prima richiedevano di prendere valori dal log della vecchia esecuzione, ora richiedono il contrario. Un quarto legge il nuovo nome del file delle metriche.
- `tools/test_verifiche.py` (nuovo): provenienza, fedeltà delle celle, Tabella 4.5 su valori calcolati a mano, ultima esecuzione, file mancanti, blocco di Qwen, ordine del notebook.
- `tools/test_fase03_valori_mancanti.py`: superato.
- `src/operational/`, `src/stage2/` e i runner sono identici alla versione precedente.
- Banco di prova sul Mac: fasi 03–07, 09 e 10 senza Qwen (fase 08 saltata), poi le celle della parte A del notebook, con e senza sessione. `TESI` invariata e sessione non modificata. **Nessuna esecuzione su Colab o con GPU.**

## Correzioni e diagnosi del 29/11

### Correzioni (applicate)

| # | Problema visto su Colab | Causa | Correzione | Prova |
|---|---|---|---|---|
| 1 | `NameError: available_years` (fase 10, `get_agent_target_years`) | nel notebook originale lo definiva la cella 5 (import dei bilanci, `list(documents_registry.keys())`), ridefinito con lo stesso valore dalla cella 106; nessuna delle due è un modulo operativo | `_bootstrap` (`src/full_pipeline.py`) lo mette nel namespace accanto a `documents_registry`, di cui è il gemello; dopo la fase 03 `_check_available_years` ferma la sessione se gli anni del registro non sono quelli di `df_kb` (stessa espressione di `get_available_years`, usata nella correzione temporanea). Moduli 07 e 10 invariati | piano temporale identico a quello della correzione di Colab su 5 domande tipo (anno di default, anno singolo, confronto, anno assente) |
| 2 | `NameError: pytesseract` (fase 09, `localize_tables_on_page`) | importato dalla cella 11 (OCR della fase 1) | importato in `_bootstrap` come gli altri globali delle fasi 01–02. `requirements.txt` lo dichiarava già (due volte: tolti i doppioni di `pytesseract` e `scikit-learn`); Tesseract con `ita` è installato dalla cella di setup. Il preflight ora controlla che Tesseract risponda e abbia l'italiano | test statico su tutti i moduli 03–10: oltre a questi due, nessun nome globale letto e mai definito (esclusi `_..._v11/_v12`, creati con `globals()[...]`) |
| 3 | diciture su sostituzioni, `source_case`, `e2e_original`, `new_test_…` | colonna di lavorazione del CSV del benchmark su Drive, copiata nei file di esecuzione e nei report | CELLA 2 tiene solo le colonne del protocollo (`id`, `question`, `expected_route`, `target_years`, `task_type`, `reference_pages`); niente stampa delle sostituzioni; la copia congelata non contiene la colonna, e una copia precedente diversa viene spostata in `<RUN>/tracciabilita/` (mai cancellata); si salva lo SHA256 del CSV sorgente. CELLA 3 e CELLA 8 non scrivono più `source_case`. Fase 11: punteggi, riepilogo e benchmark presentati senza colonne di lavorazione (una colonna sconosciuta con quei riferimenti viene segnalata, non tolta); `provenance_30_v3.csv` e la provenienza dei giudizi vanno in `risultati…/_tracciabilita/11_end_to_end/`. Domande, risposte, punteggi e file su Drive non cambiano | test sulle CELLE 2 e 3 eseguite con dati finti; test della fase 11: nessun riferimento nei file della cartella, Drive intatto |
| 4 | `KeyError: 'origine'` nel quadro finale | `collect_provenance` e `show_phase` leggono anche le cartelle di fase scritte da una versione precedente del codice (prima di `origine`); basta esportare una sola fase perché le altre vecchie entrino nel quadro | `read_comparisons` / `read_status` (`src/results/core.py`): righe senza origine → origine `NON_DICHIARATA` (non dichiarabile da codice nuovo) ed esito «report storico senza origine: non verificabile»; l'esito scritto nel vecchio report resta in `esito_dichiarato`; il quadro avvisa quali fasi sono storiche | test: un vecchio «uguale: riprodotto» non conta mai come riprodotto |

Restano invariati: chiavi del checkpoint (`case_sha` su `id`, `question`, `expected_route`, `target_years`) e `RUN_VERSION`. Il nome di `RUN_VERSION` contiene ancora `revised_benchmark`: cambiarlo renderebbe incompatibili le 6 risposte salvate, per costruzione della CELLA 3. La CELLA 7 cambia solo nei commenti; rubrica, modello e parametri sono identici. Le celle 3–8 quindi non sono più identiche all'originale: le differenze sono solo quelle elencate qui.

### Memoria GPU nella parte C: diagnosi

**Cosa resta in VRAM dopo la parte B** (oggetti con parametri su GPU nel namespace; nessun embedding è su GPU, `encode` restituisce array numpy):

| Oggetto | Fase | Serve all'agente nell'E2E? | Dove |
|---|---|---|---|
| `qwen_model` (Qwen3.5-9B, 4 bit NF4) + `qwen_processor` | 08 | sì: resolver visuale, risposta, letture della Comparison | 10: 727, 2500, 3889 |
| `deberta_classifier` (Topic; alias del vecchio `model`, cancellato dalla 06) | 05 | sì: `classify_query` nel planner | 10: `agent_planner` |
| `intent_classifier` (= `intent_model`) | 06 | sì: `detect_query_intent_v2` | 10: `agent_planner` |
| `embedding_model` (MiniLM-L12) | 04 | sì: query del retrieval testuale e visuale | 07: 323; 09: 1531, 2021 |

Non c'è un quinto modello da liberare. La parte A carica altre copie dei classificatori solo dentro `verify/classifiers.infer`, che le cancella e svuota la cache CUDA. Le riesecuzioni usano una copia superficiale del namespace (stessi oggetti, nessuna copia dei pesi). **Scaricare uno dei quattro modelli romperebbe l'agente**; spostarli in CPU o in fp16 cambierebbe i calcoli (rischio sul routing): scartato.

**Perché la T4 va in OOM.**
1. La tesi dichiara L4 (24 GB) per la valutazione sperimentale e per le misure di latenza (cap. 5). La T4 ha circa 15 GB utilizzabili.
2. Sulla T4 `torch.cuda.is_bf16_supported()` è falso: la fase 08 sceglie `compute_dtype = float16` invece di `bfloat16`. Le risposte ottenute sulla T4 non sono quindi nell'ambiente numerico della tesi.
3. Il picco non viene dai pesi ma dalle generazioni multimodali: fino a 2 pagine sorgente a zoom 2 nelle annuali (`MAX_SOURCE_IMAGES = 2`), pagine a zoom 1,8 nelle letture della Comparison (con eventuale pagina gemella), zoom 3 per le evidenze visuali. Il processore non riduce la risoluzione: ogni pagina diventa migliaia di token visivi.
   **Stima, non misurata.** Va verificata con i nuovi campi `gpu.peak_allocated_gb` dei record.
4. Effetto a cascata: `comparison_qwen` svuota la cache CUDA dopo ogni chiamata, mentre resolver e risposta annuale no. Dopo un OOM la memoria riservata e frammentata può far fallire anche le domande seguenti. È un'ipotesi coerente con 24 fallimenti su 30, non dimostrata.
5. Da controllare nel log della fase 08: se `transformers` avvisa che il «fast path» dei livelli lineari non è disponibile (manca `causal-conv1d` / `flash-linear-attention`), l'implementazione di ripiego in PyTorch usa più memoria. Non verificato.

**Risposte valide e checkpoint.**
- Un OOM che arriva alla CELLA 3 viene già salvato come `status='error'` e la domanda viene rigenerata alla ripresa.
- **Prima del 29/11 un OOM poteva però produrre una risposta «completata».** Resolver visuale (10: 745), valore strutturato annuale (2394), allineamento visuale (2608), resolver e visual della Comparison (3765, 5277) intercettano qualsiasi eccezione e proseguono con un ripiego: prima pagina del retrieval, nessun valore strutturato, pagina intera. Ora la CELLA 3 confronta il contatore `num_ooms` dell'allocatore CUDA prima e dopo ogni domanda. Se è cresciuto, la risposta finisce in `discarded_answer` con stato `error`. È solo osservazione: la pipeline non cambia.
- **Le 6 risposte già completate non hanno questo controllo** e sono state generate in float16 su T4. Alla ripresa la cella le elenca con un avviso.
- Ripresa: il file JSONL è solo in aggiunta e `read_latest` tiene l'ultima riga per domanda. Le completate si saltano, le fallite si rigenerano, l'esportazione ha una riga per domanda (test: 32 righe scritte, 30 domande, nessuna persa né doppia). Rischio residuo: una riga troncata da un'interruzione durante la scrittura blocca la lettura (errore JSON) invece di essere ignorata. Nessun dato si perde, ma serve un intervento a mano.

### Proposte (NON applicate: da decidere)

| | Proposta | Beneficio | Rischio | Verifica |
|---|---|---|---|---|
| P1 | **Eseguire la parte C su L4**, in una cartella nuova (`RIPRENDI_RUN_ID = None`); la cartella della T4 resta com'è come storico | stesso ambiente della tesi (bfloat16, 24 GB); nessuna modifica al codice | costo Colab; le 6 risposte T4 non si riusano | preflight senza righe «diverso dalla tesi»; `gpu.cuda_ooms = 0` in tutti i record |
| P2 | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` nella cella di setup, prima di importare torch | meno frammentazione dopo picchi diversi | richiede il riavvio della sessione; nessun effetto sui valori | confronto di `peak_allocated_gb` e dei fallimenti su 2–3 domande, con e senza |
| P3 | Nella CELLA 3, dopo ogni domanda: `gc.collect()` e `torch.cuda.empty_cache()` (fuori dal tempo misurato) | una domanda fallita non lascia memoria riservata alla successiva | qualche secondo in più per domanda; valori invariati | stesse risposte su 2 domande ripetute; `reserved_gb` che torna giù tra una domanda e l'altra |
| P4 | Solo se si resta su T4: rieseguire le domande fallite una alla volta (`MAX_NEW = 1`) dopo P2 e P3 | verifica se l'OOM è a cascata o strutturale | float16 resta diverso dalla tesi | `cuda_ooms` e picco per domanda |

Scartate perché cambiano il comportamento: risoluzione o numero delle immagini, `max_new_tokens`, altra quantizzazione o altro modello, classificatori o MiniLM in CPU / fp16, rimozione di chiamate a Qwen.
