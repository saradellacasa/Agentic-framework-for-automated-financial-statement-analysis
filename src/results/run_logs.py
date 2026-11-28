"""Split the log of the working pipeline run into one readable file per stage."""
from __future__ import annotations

import re
from pathlib import Path

_PROGRESS = re.compile(r"(\d+%\|)|(it/s\]|s/it\]|examples/s\])|^\s*\[A\s*$")


def latest_pipeline_log(logs_dir: Path):
    logs = sorted(Path(logs_dir).glob("pipeline_*.log")) if Path(logs_dir).exists() else []
    return logs[-1] if logs else None


def split_by_stage(log_path: Path) -> dict:
    """Return {stage_name: text} with progress-bar lines removed."""
    text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    parts = {"preambolo": []}
    current = "preambolo"
    for line in text.splitlines():
        m = re.match(r"Running stage (\S+)", line)
        if m:
            current = m.group(1)
            parts[current] = []
            continue
        if _PROGRESS.search(line) or set(line.strip()) <= {"="} and line.strip():
            continue
        parts[current].append(line.replace("\x1b[A", "").replace("[A{", "{"))
    return {k: "\n".join(v).strip() + "\n" for k, v in parts.items()}


def stage_number(stage: str) -> str:
    return stage[:2]


def find_int(text: str, pattern: str):
    m = re.search(pattern, text or "")
    return int(m.group(1)) if m else None
