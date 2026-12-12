"""Turning processed windows into model inputs + label arrays (framework independent)."""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

from ..constants import FAULT_TYPES, LINE_SEP, MC_CLASSES
from ..utils import read_jsonl

SPLITS = ["train", "val", "test", "test_ood"]


def join_lines(lines: List[str]) -> str:
    """The ONE place that defines how a window becomes text (training, XAI, case study)."""
    return LINE_SEP.join(lines) if lines else LINE_SEP.strip()


def join_lines_with_spans(lines: List[str]) -> Tuple[str, List[Tuple[int, int]]]:
    """Same as join_lines, plus the character span of every line (for line-level XAI)."""
    parts, spans, pos = [], [], 0
    for i, line in enumerate(lines):
        if i:
            parts.append(LINE_SEP)
            pos += len(LINE_SEP)
        spans.append((pos, pos + len(line)))
        parts.append(line)
        pos += len(line)
    if not lines:
        return LINE_SEP.strip(), []
    return "".join(parts), spans


def window_lines(rec: dict, view: str = "mapped") -> List[str]:
    return rec["lines_template"] if view == "template" else rec["lines_mapped"]


def label_arrays(records: List[dict]):
    import numpy as np
    y_anom = np.array([r["anomaly"] for r in records], dtype=np.int64)
    y_faults = np.zeros((len(records), len(FAULT_TYPES)), dtype=np.int64)
    for i, r in enumerate(records):
        for f in r["faults"]:
            y_faults[i, FAULT_TYPES.index(f)] = 1
    y_primary = np.array([MC_CLASSES.index(r["primary_fault"]) for r in records], dtype=np.int64)
    return y_anom, y_faults, y_primary


def load_split(paths: dict, split: str, view: str = "mapped") -> dict:
    path = Path(paths["processed"]) / f"{split}.jsonl"
    records = read_jsonl(path)
    lines = [window_lines(r, view) for r in records]
    y_anom, y_faults, y_primary = label_arrays(records)
    return {
        "records": records,
        "lines": lines,
        "texts": [join_lines(ls) for ls in lines],
        "y_anom": y_anom,
        "y_faults": y_faults,
        "y_primary": y_primary,
    }


def available_splits(paths: dict) -> List[str]:
    return [s for s in SPLITS if (Path(paths["processed"]) / f"{s}.jsonl").exists()]
