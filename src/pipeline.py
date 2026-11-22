"""Restartable runner for original notebook stages 1–2.3.

Checkpoints are trusted local pandas pickle files. Do not load untrusted pickle.
The original algorithm cells are separate .py modules executed within an explicit
shared execution context because they use numerous notebook-level variables.
"""
import json
import gc
import ast
from pathlib import Path

import pandas as pd
from IPython.display import display

from .ingestion import build_registry
from .extraction import extract_all, quality_report

STAGE_DIR = Path(__file__).parent / "stage2"


def _run(module, context):
    path = STAGE_DIR / (module + ".py")
    context["__file__"] = str(path)
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), context)


def _registry(pdf_dir, ocr_dir, output, refresh=False):
    path = output / "documents_registry.json"
    if path.exists() and not refresh:
        registry = json.loads(path.read_text(encoding="utf-8"))
        return {int(k): v for k, v in registry.items()}
    registry = build_registry(pdf_dir, ocr_dir)
    path.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    return registry


def _save(context, output, name, frames):
    for key in frames:
        if key in context and isinstance(context[key], pd.DataFrame):
            context[key].to_pickle(output / (name + "__" + key + ".pkl"))
    if "df_pages" in context:
        context["df_pages"].to_pickle(output / (name + ".pkl"))
    print(f"Checkpoint salvato: {name}.pkl")


def _load_context(output, registry, checkpoint, extras=()):
    path = output / (checkpoint + ".pkl")
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint mancante: {path}. Esegui prima lo stage precedente.")
    ctx = {"__name__": "__stage_runner__", "display": display,
           "df_pages": pd.read_pickle(path), "documents_registry": registry}
    for name in extras:
        p = output / (name + ".pkl")
        if not p.exists():
            raise FileNotFoundError(f"Artefatto mancante: {p}")
        ctx[name.split("__", 1)[-1]] = pd.read_pickle(p)
    return ctx


def _add_segmentation_definitions(context):
    """Restore only constants/functions required by later notebook stages."""
    import ast
    tree = ast.parse((STAGE_DIR / "segmentation.py").read_text(encoding="utf-8"))
    selected = []
    allowed = {"SECTION_PATTERNS", "ALL_SECTIONS", "TOC_FIRST_PAGES",
               "HEADING_SEARCH_RADIUS", "MIN_HEADING_SCORE"}
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef)):
            selected.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in allowed for target in node.targets
        ):
            selected.append(node)
    exec(compile(ast.Module(body=selected, type_ignores=[]), "segmentation_definitions", "exec"), context)


def run(stage, pdf_dir="data/raw", ocr_dir="data/ocr", out="data/processed"):
    output = Path(out)
    output.mkdir(parents=True, exist_ok=True)
    registry = _registry(pdf_dir, ocr_dir, output, refresh=stage in ("import", "extract"))
    if stage == "import":
        print(f"Indice 1 OK: {len(registry)} bilanci, anni {sorted(registry)}")
        return
    if stage == "extract":
        frames = extract_all(registry)
        frames.to_pickle(output / "df_pages.pkl")
        quality = quality_report(frames)
        quality.drop(columns=["text"]).to_csv(output / "quality.csv", index=False)
        print(f"Estrazione completata: {len(frames)} pagine. Checkpoint: df_pages.pkl")
        return
    if stage == "segment":
        ctx = _load_context(output, registry, "df_pages")
        _run("toc_ocr", ctx)
        _run("segmentation", ctx)
        _save(ctx, output, "df_pages_segmented", ["df_toc_fast_scan", "df_toc_candidates", "df_toc_strong_results", "df_boundaries_summary"])
        return
    if stage == "validate":
        ctx = _load_context(output, registry, "df_pages_segmented")
        _add_segmentation_definitions(ctx)
        _run("structural_validation", ctx)
        _save(ctx, output, "df_pages_structurally_checked", ["df_boundary_validation", "df_alerts"])
        return
    if stage == "qwen-validate":
        ctx = _load_context(output, registry, "df_pages_structurally_checked", ["df_pages_structurally_checked__df_alerts"])
        _add_segmentation_definitions(ctx)
        # The notebook validator requires also structural helper functions/constants.
        sv = ast.parse((STAGE_DIR / "structural_validation.py").read_text(encoding="utf-8"))
        selected = [node for node in sv.body if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef)) or
                    isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in
                      ("BOUNDARY_RADIUS", "MIN_HEADING_EVIDENCE", "MIN_MISSING_SECTION_SCORE", "FINAL_SECTIONS", "ACCOUNTING_SECTIONS") for t in node.targets)]
        exec(compile(ast.Module(body=selected, type_ignores=[]), "structural_definitions", "exec"), ctx)
        _run("qwen_loader", ctx)
        try:
            _run("qwen_validation", ctx)
            _run("apply_corrections", ctx)
            _save(ctx, output, "df_pages_final", ["df_llm_validation", "df_llm_corrections", "structure_boundaries_final"])
        finally:
            ctx.pop("qwen_model", None)
            ctx.pop("qwen_processor", None)
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available(): torch.cuda.empty_cache()
            except ImportError:
                pass
        return
    if stage == "analyze":
        ctx = _load_context(output, registry, "df_pages_final", ["df_pages_final__structure_boundaries_final"])
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        old_show = plt.show
        count = [0]
        def save_figure(*args, **kwargs):
            count[0] += 1
            plt.savefig(output / f"eda_{count[0]:02d}.png", bbox_inches="tight", dpi=130)
            plt.close()
        plt.show = save_figure
        try:
            _run("exploratory_analysis", ctx)
            # Publish final checkpoint only when exploratory diagnostics succeeded.
            ctx["df_pages"].to_pickle(output / "df_pages_2_3.pkl")
        finally:
            plt.show = old_show
        print(f"2.3 completata, {count[0]} grafici e df_pages_2_3.pkl")
        return
    raise ValueError(f"Stage sconosciuto: {stage}")
