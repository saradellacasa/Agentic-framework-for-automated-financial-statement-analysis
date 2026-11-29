# Riproducibilità della tesi: a che punto siamo (28/11)

## Da fare, in quest'ordine

1. **Push** di questa versione su GitHub: il notebook scarica il codice da lì. Non è stato fatto.
2. **Controllare che su Drive ci sia** `TESI/retrieval_validation_30_reviewed.csv`. Senza, A/B e Tabella 3.2 restano solo storiche.
3. **Eseguire su Colab:** setup → parte B → parte A, tutta nella stessa sessione. La parte C resta spenta.
4. **Leggere il «Quadro finale»**, ultima cella della parte A: elenca i valori diversi, mancanti o solo copiati.

## Cosa si può già affermare

Rifatto in locale, con esito identico alla tesi:
- pagine dei tre bilanci e pagine senza testo nativo (dai PDF);
- 1.439 / 93 / 1.346 chunk e le loro statistiche (dalle copie locali dell'OCR; le sezioni sono state ricostruite con i confini della tesi, perché il file corretto sta su Drive);
- 598 pagine candidate, 596 nella base visuale, 22 grafici e 9 miste (dai file di screening salvati);
- **Tabelle 5.1 e 5.2 sulla latenza**, dai record grezzi (la misura non è stata ripetuta).

## Cosa NON è ancora verificato

I file di valutazione e i classificatori originali stanno solo su Drive. Il codice è pronto, ma **questi numeri non sono stati controllati**:
- Tabella 4.5 (86,67% · 0,6140 · 0,4580 · 66,67%);
- classificatori Topic e Intent;
- grid search, Tabella 3.2 e soglia;
- Tabelle 4.3, 4.4 e 4.6, routing.

## Rischi da conoscere

- **Calibrazione.** In una prova con classificatori riaddestrati sul Mac, le scelte restano le stesse (stessa migliore della griglia, stessa soglia), ma i valori cambiano: 0,483 invece di 0,537. Con i modelli originali devono tornare; se non tornano, quella parte della tesi va spiegata. Inoltre la calibrazione usa un punteggio un po' diverso da quello del sistema finale, che aggiunge un bonus sul perimetro contabile. Succedeva già nell'originale.
- **Tabelle 4.3 e 4.4.** Partono da due file che nessuna cella del notebook originale crea. La verifica li ricostruisce: conta solo se le pagine coincidono.
- **Valutazione end-to-end.** 25 dei 30 giudizi di Gemini arrivano da uno zip caricato a mano: come sono stati generati non si può ricostruire.
- **Versioni.** Le librerie e i modelli non erano fissati. Da ora ogni esecuzione registra quelli usati.

## Cosa non è riproducibile oggi

| Risultato | Cosa servirebbe |
|---|---|
| Audit manuale (21 PASS, 5 WARNING, 4 FAIL), Tabella 4.7, Figura 4.4 | il registro dei 30 giudizi manuali |
| Test sul bilancio 2021 di 358 pagine (par. 3.3.2) | documento, codice e risultati |
| Costruzione della segmentazione corretta | il procedimento con cui è stato creato il file; oggi i confini si possono solo confrontare in modo circolare |
| Origine dei ranking testuali salvati e dei 25 giudizi | le celle o gli script mancanti |
| Figura 3.5 | non viene ridisegnata: si mostra quella originale |

**Decisione per te:** se hai il registro dell'audit e gli script mancanti, aggiungerli chiude i buchi più esposti a una domanda in commissione. Consiglio di cominciare dall'audit.

## I test sono eseguibili?

- **Test del codice:** eseguiti e superati, anche su un clone pulito della repository.
- **End-to-end e LLM-as-a-Judge:** avviati una volta su Colab con una **T4**: 6 risposte completate e 24 tentativi falliti per memoria GPU esaurita. Il controllo statico del 28/11 non aveva visto due nomi mancanti nei moduli 09 e 10 (corretti il 29/11, sotto). Su Colab, la cella «Controllo di eseguibilità» verifica sessione, benchmark, PDF, librerie, chiave Gemini e GPU senza chiamare nessun modello.
- Resta sconosciuto, finché non li avvii: se Gemini accetta il modello `gemini-3.8-flash`, la quota e il comportamento su GPU.
- Se Colab si interrompe, per riprendere il giorno dopo scrivi il nome della cartella in `RIPRENDI_RUN_ID`.

## Correzioni del 29/11

- **Routing (fase 10) e visual retrieval (fase 09).** `available_years` e `pytesseract` nel notebook originale nascevano nelle celle 5 e 11, che la repository non esegue. Ora li crea la sessione all'avvio, come già faceva per il registro dei bilanci; i moduli della pipeline non sono cambiati. Dopo la fase 03 la sessione controlla che gli anni siano quelli della knowledge base (gli stessi della correzione provata su Colab, che ha ridato le 120 predizioni e il 92,50%).
- **Benchmark definitivo.** Parte C e report della fase 11 non mostrano più colonne o diciture su sostituzioni e versioni precedenti. I file su Drive non sono toccati; la storia del benchmark va in `_tracciabilita/`, fuori dai risultati.
- **Report storici.** Il quadro finale non si ferma più su report senza la colonna `origine`: quelle righe risultano «origine non dichiarata» e non contano mai come riprodotte.
- **Memoria GPU.** Diagnosi e proposte sono in `RIPRODUCIBILITA-tecnico.md`. In breve: in VRAM non resta nessun modello inutile; la T4 non basta e non calcola in bfloat16 come la L4 della tesi. In più, la CELLA 3 ora scarta una risposta se durante la sua generazione la GPU ha esaurito la memoria, anche quando la pipeline ha intercettato l'errore ed è andata avanti con un ripiego.

## Come leggere i report

Vale come riproduzione solo **«uguale: riprodotto»**. Un «controllo di coerenza» (per esempio 30 classifiche identiche) è contato a parte. «Ricalcolata su dati salvati» rifà il conto, non l'esperimento. «Coincide: non prova la riproducibilità» è un numero copiato.

Il dettaglio per ogni risultato è in `RIPRODUCIBILITA-tecnico.md`.
