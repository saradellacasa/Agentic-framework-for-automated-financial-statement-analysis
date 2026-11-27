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
        output = root / "artifacts"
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


def _bootstrap(project: Path, processed: Path, datasets: Path):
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
    warnings.filterwarnings("ignore", category=FutureWarning)
    set_seed(42)
    registry_file = processed / "documents_registry.json"
    if not registry_file.exists():
        raise FileNotFoundError(f"Missing {registry_file}; execute import/extract/segment/validate/qwen-validate first.")
    checkpoint = next((processed/x for x in ("df_pages_final.pkl", "df_pages_2_3.pkl") if (processed/x).exists()), None)
    if checkpoint is None:
        raise FileNotFoundError("Missing df_pages_final.pkl. Finish stage 2.2 before starting the full pipeline.")
    registry = {int(k):v for k,v in json.loads(registry_file.read_text()).items()}
    import builtins
    ctx={"__name__":"__financial_pipeline__", "__builtins__":builtins,
         "pd":pd,"np":np,"torch":torch,"plt":plt,"fitz":fitz,
         "display":display,"Image":Image,"faiss":faiss,"re":re,"time":time,
         "os":os,"List":List,"Dict":Dict,"Tuple":Tuple,"BM25Okapi":BM25Okapi,
         "SentenceTransformer":SentenceTransformer,"Dataset":Dataset,
         "Document":Document,"cosine_similarity":cosine_similarity,
         "device":torch.device("cuda" if torch.cuda.is_available() else "cpu"),
         "df_pages":pd.read_pickle(checkpoint),"documents_registry":registry,
         "classifier_dataset_path":str(datasets/"topic_classifier.csv"),
         "intent_classifier_dataset_path":str(datasets/"intent_classifier.csv"),
         "intent_challenge_dataset_path":str(datasets/"intent_challenge.csv"),
    }
    return ctx

def run_until(until: str="10_agent_orchestration", project: str=".",
              processed: str="data/processed", datasets: str="data/datasets",
              artifacts_dir: str="data/artifacts", visual_dir: str | None=None,
              force_train: bool=False, drive_root: str | None=None):
    import pandas as pd
    import faiss
    project=Path(project).resolve()
    processed=(project/processed).resolve()
    datasets=(project/datasets).resolve()
    output, visual_root, durable_root = _storage(project,artifacts_dir,visual_dir,drive_root)
    if durable_root is not None:
        _sync_processed(processed, durable_root / "processed")
    _check_pdfs(project,processed)
    ctx=_bootstrap(project,processed,datasets)
    # The original notebook modules share one namespace. Cached models are loaded
    # into that namespace instead of pretending each stage is process-independent.
    ctx.update({"ARTIFACTS_DIR":output, "VISUAL_ROOT":visual_root,
                "FORCE_TRAIN":force_train, "Path":Path})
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
    run.add_argument("--force-train",action="store_true",help="Re-train classifiers even if cached weights exist")
    run.add_argument("--drive-root",default=None,help="Drive folder containing artifacts/, visual/, processed/ (e.g. /content/drive/MyDrive/TESI FINAL)")
    ask=sub.add_parser("ask",help="Run pipeline and ask one question (loads models)")
    ask.add_argument("question")
    ask.add_argument("--project",default=".")
    ask.add_argument("--artifacts-dir",default="data/artifacts")
    ask.add_argument("--visual-dir",default=None)
    ask.add_argument("--drive-root",default=None)
    args=parser.parse_args()
    if args.command=="run":
        run_until(args.until,args.project,args.processed,args.datasets,
                  args.artifacts_dir,args.visual_dir,args.force_train,args.drive_root)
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
