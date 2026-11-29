"""Isolated test of stage 03: NaN texts, before vs after the fix. Writes no artifact.

Needs the real OCR files and the pre-fix version of the module, so it is not part of the offline suite.
Usage: python tools/test_fase03_valori_mancanti.py <repo> <folder with df_pages_ocr_<year>*.pkl and the PDFs> <pre-fix 03_knowledge_base.py>
"""
import sys, glob, io, contextlib, json, re, os
from pathlib import Path
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
REPO=Path(sys.argv[1]); DD=Path(sys.argv[2]); BEFORE=Path(sys.argv[3])
sys.path.insert(0,str(REPO)); from src.results import thesis_reference as T
frames=[]; reg={}
for y in (2023,2024,2025):
    d=pd.read_pickle(glob.glob(str(DD/f'df_pages_ocr_{y}*.pkl'))[0])   # NaN kept, as in the TESI FINAL checkpoint
    d['year']=y; d['source']=f'AnnualReport{y}.pdf'
    b=sorted(T.SECTION_BOUNDARIES[y].items(), key=lambda kv: kv[1]); d['section']=[[s for s,p in b if p<=pg][-1] for pg in d['page']]
    frames.append(d); reg[y]={'pdf_path':str(DD/f'AnnualReport{y}.pdf')}
df_pages=pd.concat(frames,ignore_index=True)
print('pagine con testo NaN:', int(df_pages['text'].isna().sum()))
def run(path):
    ctx={'__name__':'t','pd':pd,'np':np,'plt':plt,'re':re,'os':os,'df_pages':df_pages.copy(),'documents_registry':reg,
         'display':lambda *a,**k:None,'Path':Path}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(Path(path).read_text(),str(path),'exec'),ctx)
    plt.close('all'); return ctx
def counts(ctx):
    b,e,k=ctx['df_kb_before_cleaning'],ctx['df_kb_excluded'],ctx['df_kb']
    t=pd.DataFrame({'iniziali':b.groupby('year').size(),'esclusi':e.groupby('year').size(),'finali':k.groupby('year').size()})
    t.loc['Totale']=t.sum(); return t
old=run(BEFORE); new=run(REPO/'src/operational/03_knowledge_base.py')
print('PRIMA della correzione\n', counts(old)); print('DOPO la correzione\n', counts(new))
c=counts(new)
exp={2023:(478,19,459),2024:(474,28,446),2025:(487,46,441),'Totale':(1439,93,1346)}
for y,v in exp.items(): assert tuple(int(x) for x in c.loc[y])==v, (y, tuple(c.loc[y]), v)
cols=['year','page','chunk','section','text']
a=old['df_kb'][cols].reset_index(drop=True); b=new['df_kb'][cols].reset_index(drop=True)
assert a.equals(b), 'contenuto dei chunk finali diverso'
nan_chunks=int(old['df_kb_before_cleaning']['text'].astype(str).str.strip().eq('nan').sum())
print(f"chunk 'nan' prima: {nan_chunks}; dopo: {int(new['df_kb_before_cleaning']['text'].astype(str).str.strip().eq('nan').sum())}")
print('1.346 chunk finali identici (anno, pagina, chunk, sezione, testo):', a.equals(b))
print('Metadati finanziari identici:', old['df_kb'].drop(columns=['id'],errors='ignore').reset_index(drop=True).equals(new['df_kb'].drop(columns=['id'],errors='ignore').reset_index(drop=True)))
print('id progressivi identici:', list(old['df_kb']['id'])==list(new['df_kb']['id']))
print('TEST FASE 03 SUPERATO')
