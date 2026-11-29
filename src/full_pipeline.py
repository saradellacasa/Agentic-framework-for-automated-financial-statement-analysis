"""Execute source-faithful extracted operational modules in notebook order.

These modules intentionally share a namespace, since the original notebook uses
mutable globals and monkey-patches. This is a reproducible migration bridge,
not a claimed fully stateless refactor.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import shutil
from datetime import datetime, timezone
from pathlib import Path

from . import drive_inputs as di

STAGES = [
    "03_knowledge_base", "04_text_index", "05_topic_classifier",
    "06_intent_classifier", "07_hybrid_retrieval", "08_text_generation",
    "09_visual_retrieval", "10_agent_orchestration",
]

def _sync_processed(processed: Path, durable: Path) -> None:
    """Restore missing stage-2 checkpoints, then back up local outputs to Drive.

    This is storage synchronization, NOT a mechanism to skip execution stages.
    Only files in data/processed are copied. Source PDFs must still exist locally.
    """
    processed.mkdir(parents=True, exist_ok=True)
    durable.mkdir(parents=True, exist_ok=True)
    names = ("documents_registry.json", "df_pages_final.pkl", "df_pages_2_3.pkl",
             "df_pages.pkl", "df_pages_segmented.pkl", "df_pages_structurally_checked.pkl")
    for name in names:
        local, saved = processed / name, durable / name
        if not local.exists() and saved.is_file():
            shutil.copy2(saved, local)
            print(f"[RESTORED stage2] {name}", flush=True)
        if local.is_file() and (not saved.exists() or
                local.stat().st_size != saved.stat().st_size or
                local.stat().st_mtime > saved.stat().st_mtime + 1):
            temp = saved.with_name(saved.name + ".incomplete")
            shutil.copy2(local, temp)
            os.replace(temp, saved)
            print(f"[BACKUP stage2] {name}", flush=True)


def _check_pdfs(project: Path, processed: Path) -> None:
    registry_path = processed / "documents_registry.json"
    if not registry_path.exists():
        raise FileNotFoundError(f"Missing {registry_path}. Run `python -m src.cli import` first.")
    registry = json.loads(registry_path.read_text(encoding="utf8"))
    missing = [f"{year}: {info.get('pdf_path')}" for year, info in registry.items()
               if not Path(info.get("pdf_path", "")).is_file()]
    if missing:
        raise FileNotFoundError("PDF files missing from recorded paths: " + "; ".join(missing)
                                + ". Restore data/raw and rerun `python -m src.cli import`.")


def _storage(project: Path, artifacts_dir: str, visual_dir: str | None,
             drive_root: str | None) -> tuple[Path, Path, Path | None]:
    if drive_root:
        root = Path(drive_root).expanduser().resolve()
        if not Path("/content/drive/MyDrive").is_dir():
            raise FileNotFoundError("Google Drive is not mounted. Call drive.mount('/content/drive') first.")
        if not root.is_relative_to(Path("/content/drive/MyDrive")):
            raise ValueError("--drive-root must be within /content/drive/MyDrive")
        root.mkdir(parents=True, exist_ok=True)
        output = root / di.RUN_ARTIFACTS_NAME   # "artifacts" of the previous run is left untouched
        visual_root = root / "visual"
    else:
        root = None
        output = Path(artifacts_dir).expanduser()
        if not output.is_absolute():
            output = project / output
        visual_root = Path(visual_dir).expanduser() if visual_dir else output / "visual"
        if not visual_root.is_absolute():
            visual_root = project / visual_root
    output = output.resolve()
    visual_root = visual_root.resolve()
    output.mkdir(parents=True,exist_ok=True)
    visual_root.mkdir(parents=True,exist_ok=True)
    return output, visual_root, root


def _verify_inputs(processed: Path, pages_path, intent_dir, intent_sha256,
                   topic_original_dir, topic_current_dir):
    """The Drive inputs, checked before anything is created or loaded."""
    df_pages, pages_report, intent_report, topic_report = di.verify_inputs(
        pages_path, intent_dir, intent_sha256, fallback_checkpoint=processed / "df_pages_final.pkl",
        topic_original_dir=topic_original_dir, topic_current_dir=topic_current_dir)
    print(di.describe_inputs(pages_report, intent_report, topic_report), flush=True)
    return df_pages, pages_report, intent_report, topic_report


def _classifier_context(intent_report: dict, topic_report: dict) -> dict:
    """Where stages 05 and 06 load their saved classifiers from."""
    tokenizer = topic_report["tokenizer_dir"]
    return {"TOPIC_MODEL_DIR": Path(topic_report["path"]),
            "TOPIC_TOKENIZER_DIR": Path(tokenizer) if tokenizer else None,
            "INTENT_MODEL_DIR": Path(intent_report["path"])}


def _bootstrap(project: Path, processed: Path, datasets: Path, df_pages):
    import numpy as np
    import pandas as pd
    import torch
    import matplotlib.pyplot as plt
    from IPython.display import display
    import pymupdf as fitz
    from typing import List, Dict, Tuple
    import re, time, warnings, os
    from PIL import Image
    import faiss
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer
    from datasets import Dataset
    from transformers import set_seed
    from langchain_core.documents import Document
    from sklearn.metrics.pairwise import cosine_similarity
    import pytesseract  # notebook cell 11 (OCR, stage 1): used by localize_tables_on_page in module 09
    warnings.filterwarnings("ignore", category=FutureWarning)
    set_seed(42)
    registry_file = processed / "documents_registry.json"
    if not registry_file.exists():
        raise FileNotFoundError(f"Missing {registry_file}; execute import/extract/segment/validate/qwen-validate first.")
    registry = {int(k):v for k,v in json.loads(registry_file.read_text()).items()}
    # Notebook cell 5 (document import) defined, next to documents_registry,
    # available_years = list(documents_registry.keys()) after sorting the registry.
    # Module 10 (get_agent_target_years) reads it as a global; cell 5 is not one of
    # the operational modules, so the namespace provides it here, like the registry.
    available_years = sorted(registry)
    import builtins
    ctx={"__name__":"__financial_pipeline__", "__builtins__":builtins,
         "pd":pd,"np":np,"torch":torch,"plt":plt,"fitz":fitz,
         "display":display,"Image":Image,"faiss":faiss,"re":re,"time":time,
         "os":os,"List":List,"Dict":Dict,"Tuple":Tuple,"BM25Okapi":BM25Okapi,
         "SentenceTransformer":SentenceTransformer,"Dataset":Dataset,
         "Document":Document,"cosine_similarity":cosine_similarity,
         "device":torch.device("cuda" if torch.cuda.is_available() else "cpu"),
         "df_pages":df_pages,"documents_registry":registry,"available_years":available_years,
         "pytesseract":pytesseract,
         "classifier_dataset_path":str(datasets/"topic_classifier.csv"),
         "intent_classifier_dataset_path":str(datasets/"intent_classifier.csv"),
         "intent_challenge_dataset_path":str(datasets/"intent_challenge.csv"),
    }
    return ctx

def _check_available_years(ctx) -> None:
    """After stage 03: the years of the registry must be those of the knowledge base.

    In the original notebook available_years was set twice with the same value: from
    the registry (cell 5) and from df_kb (cell 106, same expression as
    get_available_years of module 07). The check only stops the run if they differ.
    """
    import pandas as pd
    kb_years = sorted(pd.to_numeric(ctx["df_kb"]["year"], errors="coerce").dropna().astype(int).unique().tolist())
    if kb_years != list(ctx["available_years"]):
        raise di.InputError(f"Anni dei bilanci registrati {ctx['available_years']} diversi da quelli della "
                            f"knowledge base {kb_years}: controlla documents_registry.json e la fase 02.")

def run_until(until: str="10_agent_orchestration", project: str=".",
              processed: str="data/processed", datasets: str="data/datasets",
              artifacts_dir: str="data/artifacts", visual_dir: str | None=None,
              drive_root: str | None=None,
              topic_model_dir: str | None=None, pages_path: str | None=None,
              intent_dir: str | None=None, intent_sha256: str | None=None,
              topic_original_dir: str | None=None):
    import pandas as pd
    import faiss
    project=Path(project).resolve()
    processed=(project/processed).resolve()
    datasets=(project/datasets).resolve()
    df_pages, pages_report, intent_report, topic_report = _verify_inputs(
        processed, pages_path, intent_dir, intent_sha256, topic_original_dir, topic_model_dir)
    output, visual_root, durable_root = _storage(project,artifacts_dir,visual_dir,drive_root)
    di.bind_artifacts_dir(output, pages_report, intent_report, topic_report)
    if durable_root is not None:
        _sync_processed(processed, durable_root / "processed")
    _check_pdfs(project,processed)
    ctx=_bootstrap(project,processed,datasets,df_pages)
    # The original notebook modules share one namespace. Cached models are loaded
    # into that namespace instead of pretending each stage is process-independent.
    ctx.update({"ARTIFACTS_DIR":output, "VISUAL_ROOT":visual_root, "Path":Path,
                **_classifier_context(intent_report, topic_report)})
    print(f"Persistent artifacts directory: {output}",flush=True)
    print(f"Visual files directory: {visual_root}",flush=True)
    modules=Path(__file__).parent/"operational"
    for name in STAGES:
        print(f"\n{'='*72}\nRunning stage {name}\n{'='*72}",flush=True)
        path=modules/f"{name}.py"
        ctx["__file__"]=str(path)
        try:
            exec(compile(path.read_text(encoding="utf8"),str(path),"exec"),ctx)
        except Exception as err:
            print(f"FAILED {name}: {type(err).__name__}: {err}",file=sys.stderr)
            print("Previous completed stage outputs remain in data/artifacts.",file=sys.stderr)
            raise
        if name=="03_knowledge_base":
            di.check_chunk_counts(ctx["df_kb_before_cleaning"],ctx["df_kb_excluded"],ctx["df_kb"])
            _check_available_years(ctx)
        if name=="03_knowledge_base" and isinstance(ctx.get("df_kb"),pd.DataFrame):
            ctx["df_kb"].to_pickle(output/"df_kb.pkl")
        if name=="04_text_index" and "index" in ctx:
            faiss.write_index(ctx["index"],str(output/"text_index.faiss"))
        if name=="09_visual_retrieval" and "visual_index" in ctx:
            faiss.write_index(ctx["visual_index"],str(output/"visual_index.faiss"))
        # Observational manifest only: this is not used to skip stages.
        manifest_path=output/"execution_status.json"
        status=json.loads(manifest_path.read_text(encoding="utf8")) if manifest_path.exists() else {}
        status[name]={"state":"completed", "timestamp_utc":datetime.now(timezone.utc).isoformat()}
        manifest_path.write_text(json.dumps(status,indent=2),encoding="utf8")
        (output/"last_completed_stage.txt").write_text(name,encoding="utf8")
        if name==until:
            break
    return ctx

def main():
    parser=argparse.ArgumentParser(description="Full financial-agent pipeline migration")
    sub=parser.add_subparsers(dest="command",required=True)
    run=sub.add_parser("run",help="Execute operational stages 3-10 in same process")
    run.add_argument("--until",choices=STAGES,default=STAGES[-1])
    run.add_argument("--project",default=".")
    run.add_argument("--processed",default="data/processed")
    run.add_argument("--datasets",default="data/datasets")
    run.add_argument("--artifacts-dir",default="data/artifacts",help="Persistent folder for model checkpoints and indices")
    run.add_argument("--visual-dir",default=None,help="Persistent folder for visual CSV/crops (default: artifacts/visual)")
    run.add_argument("--drive-root",default=None,help="Drive folder containing artifacts/, visual/, processed/ (e.g. /content/drive/MyDrive/TESI FINAL)")
    run.add_argument("--topic-model-dir",default=None,help="Topic model used until now, compared with the thesis original (default: TESI FINAL/artifacts/models/topic)")
    run.add_argument("--intent-sha256",default=None,help="Expected SHA256 of the original Intent model.safetensors (optional)")
    ask=sub.add_parser("ask",help="Run pipeline and ask one question (loads models)")
    ask.add_argument("question")
    ask.add_argument("--project",default=".")
    ask.add_argument("--artifacts-dir",default="data/artifacts")
    ask.add_argument("--visual-dir",default=None)
    ask.add_argument("--drive-root",default=None)
    args=parser.parse_args()
    if args.command=="run":
        run_until(args.until,args.project,args.processed,args.datasets,
                  args.artifacts_dir,args.visual_dir,args.drive_root,
                  topic_model_dir=args.topic_model_dir,intent_sha256=args.intent_sha256)
    else:
        ctx=run_until(project=args.project,artifacts_dir=args.artifacts_dir,visual_dir=args.visual_dir,drive_root=args.drive_root)
        names=["agentic_financial_assistant", "run_agentic_financial_assistant",
               "agentic_pipeline", "answer_financial_question"]
        found={key:ctx[key] for key in names if callable(ctx.get(key))}
        if not found:
            print("Pipeline initialized, but no verified canonical ask entrypoint was identified. Available ask-like functions:")
            print([x for x,v in ctx.items() if callable(v) and ("agent" in x.lower() or "answer" in x.lower())])
            raise SystemExit(2)
        name,fn=next(iter(found.items()))
        print(f"Invoking {name}")
        print(fn(args.question))
if __name__=="__main__":main()
