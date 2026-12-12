"""Generic training loop for any model returning {anomaly_logits, fault_logits} (BiLSTM, BERT, RoBERTa)."""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..evaluation.metrics import decide, anomaly_metrics
from sklearn.metrics import f1_score


def compute_loss(out: dict, batch: dict, formulation: str, fault_w: float, pos_weight=None):
    l_anom = F.binary_cross_entropy_with_logits(out["anomaly_logits"], batch["y_anom"])
    if formulation == "multilabel":
        l_fault = F.binary_cross_entropy_with_logits(out["fault_logits"], batch["y_faults"], pos_weight=pos_weight)
    else:
        l_fault = F.cross_entropy(out["fault_logits"], batch["y_primary"])
    return l_anom + fault_w * l_fault


@torch.no_grad()
def predict(model, loader, device, formulation: str) -> dict:
    model.eval()
    anom, fault, mc = [], [], []
    for batch in loader:
        out = model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device))
        anom.append(torch.sigmoid(out["anomaly_logits"]).float().cpu().numpy())
        if formulation == "multilabel":
            fault.append(torch.sigmoid(out["fault_logits"]).float().cpu().numpy())
        else:
            p = torch.softmax(out["fault_logits"].float(), -1).cpu().numpy()
            mc.append(p)
            fault.append(p[:, 1:])
    return {"anom": np.concatenate(anom), "fault": np.concatenate(fault),
            "mc": np.concatenate(mc) if mc else None}


def _val_score(pred, y_anom, y_faults, formulation):
    a_pred, f_pred = decide(pred, formulation)
    return 0.5 * (anomaly_metrics(y_anom, pred["anom"], a_pred)["f1"]
                  + f1_score(y_faults, f_pred, average="macro", zero_division=0))


def fit(model, train_loader, val_loader, val_labels, tcfg: dict, formulation: str, device, log) -> dict:
    """Train with AdamW + linear warmup/decay, early stopping on validation score. Returns history."""
    model.to(device)
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight", "norm.weight")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         "weight_decay": tcfg.get("weight_decay", 0.01)},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=float(tcfg["lr"]))
    epochs = int(tcfg["epochs"])
    total = max(1, epochs * len(train_loader))
    warm = int(tcfg.get("warmup_ratio", 0.1) * total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (total - s) / max(1, total - warm)))

    use_amp = bool(tcfg.get("fp16", False)) and device.type == "cuda"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    y_anom_v, y_faults_v = val_labels
    best, best_state, bad, history = -math.inf, None, 0, []
    fw = float(tcfg.get("fault_loss_weight", 1.0))
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type="cuda" if device.type == "cuda" else "cpu",
                                dtype=torch.float16, enabled=use_amp):
                out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
                loss = compute_loss(out, batch, formulation, fw)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg.get("grad_clip", 1.0)))
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
            nb += 1
        vpred = predict(model, val_loader, device, formulation)
        score = _val_score(vpred, y_anom_v, y_faults_v, formulation)
        history.append({"epoch": ep, "train_loss": tot / max(1, nb), "val_score": score,
                        "elapsed_s": time.time() - t0})
        log.info(f"epoch {ep}/{epochs}  loss={tot / max(1, nb):.4f}  val_score={score:.4f}")
        if score > best:
            best, bad = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= int(tcfg.get("patience", 2)):
                log.info("early stopping")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"history": history, "best_val_score": best, "train_time_s": time.time() - t0}


def count_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))
