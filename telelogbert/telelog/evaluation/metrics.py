"""
Evaluation metrics (Section 3.8).

Anomaly detection : F1, precision, recall, AUC-ROC, PR-AUC
Fault classification : macro/micro-F1, per-class P/R/F1/AUC, subset accuracy, Hamming loss
Fault ranking     : Top-1 / Top-3 accuracy of the fault category ranking
Subsets           : macro-F1 on single-fault vs multi-fault windows (Experiment 3)
(Root-cause *line* Top-k and XAI faithfulness live in telelog/xai.)
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, hamming_loss,
                             precision_recall_fscore_support, precision_score, recall_score,
                             roc_auc_score)


def _safe(fn, *a, **k) -> float:
    try:
        return float(fn(*a, **k))
    except ValueError:
        return float("nan")


# ----------------------------------------------------------------------------- thresholds / decisions
def tune_threshold(y: np.ndarray, p: np.ndarray) -> float:
    best_t, best_f = 0.5, -1.0
    for t in np.arange(0.05, 0.96, 0.025):
        f = f1_score(y, p >= t, zero_division=0)
        if f > best_f:
            best_t, best_f = float(t), f
    return best_t


def tune_thresholds(val_pred: dict, y_anom, y_faults, formulation: str) -> dict:
    th = {"anomaly": tune_threshold(y_anom, val_pred["anom"])}
    if formulation == "multilabel":
        th["fault"] = [tune_threshold(y_faults[:, k], val_pred["fault"][:, k]) for k in range(y_faults.shape[1])]
    return th


def decide(pred: dict, formulation: str, th: Optional[dict] = None):
    th = th or {}
    anom_pred = (pred["anom"] >= th.get("anomaly", 0.5)).astype(int)
    if formulation == "multilabel":
        t = np.asarray(th.get("fault", [0.5] * pred["fault"].shape[1]))
        fault_pred = (pred["fault"] >= t[None, :]).astype(int)
    else:
        arg = pred["mc"].argmax(1)
        fault_pred = np.zeros_like(pred["fault"], dtype=int)
        rows = np.where(arg > 0)[0]
        fault_pred[rows, arg[rows] - 1] = 1
    return anom_pred, fault_pred


# ----------------------------------------------------------------------------- metrics
def anomaly_metrics(y, p, pred) -> Dict[str, float]:
    return {
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "auc_roc": _safe(roc_auc_score, y, p),
        "pr_auc": _safe(average_precision_score, y, p),
    }


def fault_metrics(Y, P, Pred, names: List[str]) -> dict:
    pr, rc, f1, sup = precision_recall_fscore_support(Y, Pred, average=None, zero_division=0)
    per_class = {
        n: {"precision": float(pr[k]), "recall": float(rc[k]), "f1": float(f1[k]),
            "support": int(sup[k]), "auc_roc": _safe(roc_auc_score, Y[:, k], P[:, k])}
        for k, n in enumerate(names)
    }
    aucs = [v["auc_roc"] for v in per_class.values() if not np.isnan(v["auc_roc"])]
    return {
        "macro_f1": float(f1_score(Y, Pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(Y, Pred, average="micro", zero_division=0)),
        "weighted_f1": float(f1_score(Y, Pred, average="weighted", zero_division=0)),
        "macro_auc": float(np.mean(aucs)) if aucs else float("nan"),
        "subset_accuracy": float(accuracy_score(Y, Pred)),
        "hamming_loss": float(hamming_loss(Y, Pred)),
        "per_class": per_class,
    }


def fault_topk(Y, P, ks=(1, 3)) -> Dict[str, float]:
    """Among anomalous windows: is a true fault among the k highest-scored categories?"""
    rows = np.where(Y.sum(1) > 0)[0]
    if len(rows) == 0:
        return {f"top{k}": float("nan") for k in ks}
    order = np.argsort(-P[rows], axis=1)
    out = {}
    for k in ks:
        hits = [Y[r, order[i, :k]].any() for i, r in enumerate(rows)]
        out[f"top{k}"] = float(np.mean(hits))
    return out


def subset_macro_f1(Y, Pred) -> Dict[str, float]:
    n = Y.sum(1)
    out = {}
    for name, mask in (("single_fault", n <= 1), ("multi_fault", n >= 2)):
        out[name] = float(f1_score(Y[mask], Pred[mask], average="macro", zero_division=0)) if mask.any() else float("nan")
    return out


def compute_all(y_anom, y_faults, pred: dict, anom_pred, fault_pred, names: List[str]) -> dict:
    return {
        "anomaly": anomaly_metrics(y_anom, pred["anom"], anom_pred),
        "fault": fault_metrics(y_faults, pred["fault"], fault_pred, names),
        "fault_topk": fault_topk(y_faults, pred["fault"]),
        "subsets": subset_macro_f1(y_faults, fault_pred),
    }


def flatten_summary(m: dict) -> Dict[str, float]:
    """Headline numbers for tables."""
    return {
        "anomaly_f1": m["anomaly"]["f1"],
        "anomaly_auc": m["anomaly"]["auc_roc"],
        "anomaly_pr_auc": m["anomaly"]["pr_auc"],
        "fault_macro_f1": m["fault"]["macro_f1"],
        "fault_micro_f1": m["fault"]["micro_f1"],
        "fault_macro_auc": m["fault"]["macro_auc"],
        "subset_acc": m["fault"]["subset_accuracy"],
        "top1": m["fault_topk"]["top1"],
        "top3": m["fault_topk"]["top3"],
        "single_fault_macro_f1": m["subsets"]["single_fault"],
        "multi_fault_macro_f1": m["subsets"]["multi_fault"],
    }
