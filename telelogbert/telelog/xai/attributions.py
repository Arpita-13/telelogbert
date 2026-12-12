"""
Line-level attribution methods (Experiment 4).

Root-cause analysis in logs is a *line* question ("which event caused this?"),
so every method is reduced to one score per log line:

  attention : last-layer [CLS] attention, mean over heads       (class-agnostic)
  rollout   : attention rollout across layers (Abnar & Zuidema 2020) (class-agnostic)
  ig        : Integrated Gradients on input embeddings (Sundararajan 2017), class-specific
  lime      : LIME with log lines as interpretable features (Ribeiro 2016)
  shap      : KernelSHAP (shap lib) or Monte-Carlo permutation Shapley, lines as players
  heuristic : rank by severity (ERROR > WARN > INFO), then earliest   (non-ML baseline)
  random    : random ranking                                         (lower bound)
"""
from __future__ import annotations

import contextlib
from typing import List

import numpy as np

from ..parsing.param_mapper import level_of

SEVERITY = {"FATAL": 4, "CRITICAL": 4, "ERROR": 3, "WARNING": 2, "WARN": 2, "INFO": 0, "DEBUG": 0, "TRACE": 0}
TOKEN_METHODS = {"attention", "rollout", "ig"}


def _aggregate(tok_scores, tok2line, n_lines: int, agg: str = "sum") -> np.ndarray:
    out = np.zeros(n_lines)
    buckets = [[] for _ in range(n_lines)]
    for s, j in zip(tok_scores, tok2line):
        if 0 <= j < n_lines:
            buckets[j].append(float(s))
    for j, b in enumerate(buckets):
        if b:
            out[j] = {"sum": np.sum, "mean": np.mean, "max": np.max}[agg](b)
    return out


def _pad_id(pred) -> int:
    return pred.tok.pad_token_id if pred.kind == "transformer" else 0


# ----------------------------------------------------------------------------- token-level -> line
def attention_scores(pred, lines: List[str], k: int, rollout: bool = False, agg: str = "sum") -> np.ndarray:
    import torch
    ids, t2l, _ = pred.encode_with_line_map(lines)
    with torch.no_grad():
        out, _, _ = pred._forward_ids([ids], _pad_id(pred), output_attentions=True)
    att = out["attentions"]
    if pred.kind == "bilstm":                    # attention-pooling weights (1, T)
        tok = att[0].float().cpu().numpy()
    elif not rollout:
        tok = att[-1][0].float().mean(0)[0].cpu().numpy()
    else:
        T = att[0].shape[-1]
        eye = torch.eye(T, device=att[0].device)
        R = eye.clone()
        for A in att:
            A = 0.5 * A[0].float().mean(0) + 0.5 * eye
            A = A / A.sum(-1, keepdim=True)
            R = A @ R
        tok = R[0].cpu().numpy()
    return _aggregate(tok, t2l, len(lines), agg)


def integrated_gradients(pred, lines: List[str], k: int, steps: int = 32, batch: int = 8,
                         agg: str = "sum") -> np.ndarray:
    import torch
    ids, t2l, special = pred.encode_with_line_map(lines)
    dev = pred.device
    ids_t = torch.tensor([ids], device=dev)
    base_t = torch.tensor([[i if s else _pad_id(pred) for i, s in zip(ids, special)]], device=dev)
    mask = torch.ones_like(ids_t)
    emb = pred.model.input_embeddings()
    with torch.no_grad():
        x, x0 = emb(ids_t), emb(base_t)
    target = pred.target_index(k)
    grads = torch.zeros_like(x)
    alphas = torch.linspace(1.0 / steps, 1.0, steps, device=dev)
    # cuDNN RNN backward refuses eval mode -> disable cuDNN for the BiLSTM
    ctx = torch.backends.cudnn.flags(enabled=False) if pred.kind == "bilstm" else contextlib.nullcontext()
    with ctx, torch.enable_grad():
        for chunk in alphas.split(batch):
            xs = (x0 + chunk.view(-1, 1, 1) * (x - x0)).detach().requires_grad_(True)
            out = pred.model(inputs_embeds=xs, attention_mask=mask.expand(len(chunk), -1))
            g, = torch.autograd.grad(out["fault_logits"][:, target].sum(), xs)
            grads += g.sum(0, keepdim=True)
    tok = ((x - x0) * grads / steps).sum(-1)[0].detach().float().cpu().numpy()
    return _aggregate(tok, t2l, len(lines), agg)


# ----------------------------------------------------------------------------- perturbation (model-agnostic)
def _masked(lines, Z):
    return [[l for l, z in zip(lines, row) if z] for row in Z]


def lime_lines(pred, lines: List[str], k: int, n_samples: int, rng, kernel_width: float = 0.25) -> np.ndarray:
    from sklearn.linear_model import Ridge
    n = len(lines)
    Z = rng.integers(0, 2, size=(n_samples, n))
    Z[0] = 1
    y = pred.class_prob(_masked(lines, Z), k)
    on = Z.sum(1)
    cos = on / (np.sqrt(np.maximum(on, 1)) * np.sqrt(n))
    w = np.exp(-((1 - cos) ** 2) / kernel_width ** 2)
    return Ridge(alpha=1.0).fit(Z, y, sample_weight=w).coef_


def permutation_shap(pred, lines: List[str], k: int, n_samples: int, rng) -> np.ndarray:
    n = len(lines)
    P = max(1, n_samples // (n + 1))
    phi = np.zeros(n)
    for _ in range(P):
        perm = rng.permutation(n)
        cur = np.zeros(n, dtype=bool)
        masks = [cur.copy()]
        for j in perm:
            cur[j] = True
            masks.append(cur.copy())
        v = pred.class_prob(_masked(lines, masks), k)
        phi[perm] += np.diff(v)
    return phi / P


def kernel_shap(pred, lines: List[str], k: int, n_samples: int) -> np.ndarray:
    import shap
    n = len(lines)
    f = lambda M: pred.class_prob(_masked(lines, M > 0.5), k)
    ex = shap.KernelExplainer(f, np.zeros((1, n)))
    sv = ex.shap_values(np.ones((1, n)), nsamples=n_samples, silent=True)
    return np.asarray(sv).reshape(-1)[:n]


def shap_lines(pred, lines, k, n_samples, rng, backend: str = "auto") -> np.ndarray:
    if backend in ("auto", "shap"):
        try:
            return kernel_shap(pred, lines, k, n_samples)
        except ImportError:
            if backend == "shap":
                raise
    return permutation_shap(pred, lines, k, n_samples, rng)


# ----------------------------------------------------------------------------- baselines
def heuristic_scores(lines: List[str]) -> np.ndarray:
    n = len(lines)
    return np.array([SEVERITY.get(level_of(l), 0) * 1000.0 - i for i, l in enumerate(lines)]) if n else np.zeros(0)


def random_scores(lines, rng) -> np.ndarray:
    return rng.random(len(lines))


# ----------------------------------------------------------------------------- dispatcher
def supported_methods(pred) -> List[str]:
    if pred.kind == "transformer":
        return ["attention", "rollout", "ig", "lime", "shap", "heuristic", "random"]
    if pred.kind == "bilstm":
        return ["attention", "ig", "lime", "shap", "heuristic", "random"]
    return ["lime", "shap", "heuristic", "random"]


def explain(method: str, pred, lines: List[str], k: int, xcfg: dict, rng) -> np.ndarray:
    agg = xcfg.get("line_agg", "sum")
    if method == "attention":
        return attention_scores(pred, lines, k, rollout=False, agg=agg)
    if method == "rollout":
        return attention_scores(pred, lines, k, rollout=True, agg=agg)
    if method == "ig":
        return integrated_gradients(pred, lines, k, steps=xcfg.get("ig_steps", 32), agg=agg)
    if method == "lime":
        return lime_lines(pred, lines, k, xcfg.get("lime_samples", 300), rng)
    if method == "shap":
        return shap_lines(pred, lines, k, xcfg.get("shap_samples", 300), rng, xcfg.get("shap_backend", "auto"))
    if method == "heuristic":
        return heuristic_scores(lines)
    if method == "random":
        return random_scores(lines, rng)
    raise ValueError(method)
