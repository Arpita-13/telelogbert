"""Human-readable root-cause evidence chains + HTML highlighting."""
from __future__ import annotations

import html
from typing import List, Optional

import numpy as np

from .fault_kb import FAULT_KB


def evidence_chain(lines: List[str], scores: np.ndarray, fault: str, prob: Optional[float] = None,
                   top_k: int = 3) -> dict:
    order = np.argsort(-scores, kind="stable")[:top_k]
    root = int(order[0])
    steps = []
    for i in sorted(int(j) for j in order):
        role = "PROBABLE ROOT CAUSE" if i == root else ("precursor" if i < root else "consequence")
        steps.append({"line": i, "role": role, "score": float(scores[i]), "text": lines[i]})
    kb = FAULT_KB.get(fault, {})
    head = f"Diagnosis: {fault}" + (f" (p={prob:.2f})" if prob is not None else "")
    body = [head, f"What it means: {kb.get('description', '-')}", "Evidence chain (chronological):"]
    for n, s in enumerate(steps):
        arrow = "   " if n == 0 else " ->"
        body.append(f"{arrow} [L{s['line']:02d}] {s['text']}   <{s['role']}, attr={s['score']:+.3f}>")
    body.append(f"Standard reference: {kb.get('reference', '-')}")
    body.append(f"Recommended action: {kb.get('actions', '-')}")
    return {"fault": fault, "prob": prob, "root_line": root, "steps": steps, "text": "\n".join(body)}


def highlight_html(lines: List[str], scores: np.ndarray, title: str, roles: Optional[List[str]] = None) -> str:
    s = np.clip(scores, 0, None)
    s = s / s.max() if s.max() > 0 else s
    rows = []
    for i, (l, w) in enumerate(zip(lines, s)):
        tag = ""
        if roles and roles[i] != "normal":
            tag = f"<span style='color:#888;font-size:11px'> [{html.escape(roles[i])}]</span>"
        rows.append(f"<div style='background:rgba(220,60,40,{w:.2f});padding:1px 4px;font-family:monospace;"
                    f"font-size:12px'>L{i:02d} {html.escape(l)}{tag}</div>")
    return f"<h3>{html.escape(title)}</h3>" + "\n".join(rows)
