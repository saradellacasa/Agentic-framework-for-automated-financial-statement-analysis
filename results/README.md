# Historical results

`notebook_originale/` contains the saved outputs of the original thesis notebook (text, tables and PNG figures), copied as they are: **nothing in this folder was recomputed**. Only cells that support figures, tables or numbers in chapters 3–4 of the thesis are archived; `index.json` maps each folder (`cNNN_<topic>`, where NNN is the cell number) to its thesis paragraph.

Part A uses these files as the historical reference (`storico/` in its reports, origin `NOTEBOOK_ORIGINALE`). A value that only coincides with them does not prove reproducibility; see `docs/reproducibility.md`.

How the folder was produced:
- `tools/estrai_output_notebook_originale.py` archives the outputs from the final-metrics export of the thesis notebook (not included in the repository);
- `tools/estrai_celle_originali.py` adds the calibration tables (`c115_grid_search/`, `c121_validazione_ab/`, `c124_tabella_3_2/`, `c126_soglia/`) at full printed precision from the original thesis notebook (not distributed; expected at `references/notebook_originale_tesi.ipynb`).

File names and labels are in Italian, as in the notebook.
