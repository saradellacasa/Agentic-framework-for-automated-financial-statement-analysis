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
