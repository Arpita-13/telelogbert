"""
Step 4: fine-tune / train one system and evaluate it on val, test and test_ood.

Examples
  python scripts/04_train.py --model tfidf   --formulation multilabel --seed 42
  python scripts/04_train.py --model bilstm  --formulation multilabel --seed 42
  python scripts/04_train.py --model bert    --init generic --seed 42
  python scripts/04_train.py --model bert    --init domain  --seed 42     # TeleLogBERT
  python scripts/04_train.py --model roberta --init domain  --seed 42     # TeleLogRoBERTa
  python scripts/04_train.py --model roberta --init none    --seed 42     # no pretraining (ablation)
  python scripts/04_train.py --model bert    --init domain  --formulation multiclass

Writes outputs/runs/<model>_<init>_<formulation>_s<seed>/
  run_config.json, history.json, thresholds.json, efficiency.json,
  metrics_{val,test,test_ood}.json, preds_{test,test_ood}.npz, model files
"""
import argparse
import time

import _bootstrap  # noqa: F401
import numpy as np

from telelog.constants import FAULT_TYPES
from telelog.data.dataset import available_splits, load_split
from telelog.evaluation.metrics import compute_all, decide, flatten_summary, tune_thresholds
from telelog.utils import add_common_args, get_logger, get_paths, load_config, save_json, set_seed


def evaluate_and_save(name, pred, data, formulation, th, run_dir, log):
    a_pred, f_pred = decide(pred, formulation, th)
    m = compute_all(data["y_anom"], data["y_faults"], pred, a_pred, f_pred, FAULT_TYPES)
    save_json(run_dir / f"metrics_{name}.json", m)
    np.savez_compressed(run_dir / f"preds_{name}.npz", y_anom=data["y_anom"], y_faults=data["y_faults"],
                        y_primary=data["y_primary"], anom_prob=pred["anom"], fault_prob=pred["fault"],
                        anom_pred=a_pred, fault_pred=f_pred,
                        mc_prob=pred["mc"] if pred.get("mc") is not None else np.zeros(0))
    s = flatten_summary(m)
    log.info(f"[{name}] anomaly F1={s['anomaly_f1']:.4f} AUC={s['anomaly_auc']:.4f} | "
             f"fault macro-F1={s['fault_macro_f1']:.4f} top1={s['top1']:.4f} | "
             f"single={s['single_fault_macro_f1']:.4f} multi={s['multi_fault_macro_f1']:.4f}")
    return m


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--model", required=True, help="tfidf | bilstm | <key in models:> (bert, roberta, ...)")
    ap.add_argument("--init", default="domain", choices=["none", "generic", "domain"])
    ap.add_argument("--formulation", default="multilabel", choices=["multilabel", "multiclass"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-domain-tokens", action="store_true", help="tokenizer ablation (generic/none init only)")
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    P = get_paths(cfg)
    view = cfg["data"].get("input_view", "mapped")
    classical = args.model in ("tfidf", "bilstm")
    init = "na" if classical else args.init
    tok_tag = "_notok" if args.no_domain_tokens else ""
    run_name = args.run_name or f"{args.model}_{init}_{args.formulation}_s{args.seed}{tok_tag}"
    run_dir = P["runs"] / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger(log_file=run_dir / "train.log")
    log.info(f"=== {run_name} ===")
    set_seed(args.seed)

    data = {s: load_split(P, s, view) for s in available_splits(P)}
    K = len(FAULT_TYPES)
    n_out = K if args.formulation == "multilabel" else K + 1
    run_cfg = {"run_name": run_name, "model": args.model, "init": init, "formulation": args.formulation,
               "seed": args.seed, "domain_tokens": not args.no_domain_tokens, "input_view": view}
    eff = {}

    # ------------------------------------------------------------------ TF-IDF + LR
    if args.model == "tfidf":
        import joblib
        from telelog.models.tfidf import TfidfLR
        tc = cfg["tfidf"]
        clf = TfidfLR(args.formulation, K, tc["ngram_max"], tc["max_features"], tc["C"], args.seed)
        t0 = time.time()
        clf.fit(data["train"]["texts"], data["train"]["y_anom"], data["train"]["y_faults"], data["train"]["y_primary"])
        eff["train_time_s"] = time.time() - t0
        joblib.dump(clf, run_dir / "tfidf.joblib")
        predict_fn = lambda d: clf.predict_proba(d["texts"])
        eff["n_params"] = clf.n_params()
        run_cfg.update(model_type="tfidf")

    # ------------------------------------------------------------------ neural models
    else:
        import torch
        from telelog.training.torch_data import WindowDataset, encode_transformer, make_loader
        from telelog.training.trainer import count_params, fit, predict
        from telelog.utils import get_device

        device = get_device()
        log.info(f"device: {device}")
        if args.model == "bilstm":
            from telelog.models.bilstm import BiLSTMAttn, Vocab
            tcfg = {**cfg["finetune"], **cfg["bilstm"], "fp16": False}
            vocab = Vocab.build(data["train"]["texts"])
            vocab.save(run_dir / "vocab.json")
            model = BiLSTMAttn(len(vocab), n_out, tcfg["emb_dim"], tcfg["hidden"], tcfg["layers"], tcfg["dropout"])
            encode = lambda texts: ([vocab.encode(t, tcfg["max_len"]) for t in texts], {})
            pad_id = 0
            run_cfg.update(model_type="bilstm", max_len=tcfg["max_len"],
                           bilstm={k: tcfg[k] for k in ("emb_dim", "hidden", "layers", "dropout")})
        else:
            from telelog.models.transformer import LogClassifier, build_tokenizer_and_encoder, save_transformer
            tcfg = dict(cfg["finetune"])
            tok, enc = build_tokenizer_and_encoder(cfg, P, args.model, init, not args.no_domain_tokens)
            model = LogClassifier(enc, n_out, tcfg["dropout"])
            encode = lambda texts: encode_transformer(tok, texts, tcfg["max_len"])
            pad_id = tok.pad_token_id
            run_cfg.update(model_type="transformer", max_len=tcfg["max_len"],
                           hf_name=cfg["models"][args.model]["hf_name"], vocab_size=len(tok))

        loaders = {}
        for s, d in data.items():
            ids, st = encode(d["texts"])
            if st:
                log.info(f"{s}: tokens mean={st['mean_len']:.0f} p95={st['p95_len']:.0f} truncated={st['truncated_frac']:.1%}")
                eff[f"tokens_{s}"] = st
            ds = WindowDataset(ids, d["y_anom"], d["y_faults"], d["y_primary"])
            bs = tcfg["batch_size"] if s == "train" else tcfg.get("eval_batch_size", tcfg["batch_size"])
            loaders[s] = make_loader(ds, bs, pad_id, shuffle=(s == "train"), seed=args.seed)

        res = fit(model, loaders["train"], loaders["val"], (data["val"]["y_anom"], data["val"]["y_faults"]),
                  tcfg, args.formulation, device, log)
        save_json(run_dir / "history.json", res)
        eff.update(train_time_s=res["train_time_s"], n_params=count_params(model))
        split_pred = {}
        for s in [x for x in data if x != "train"]:
            t0 = time.time()
            split_pred[s] = predict(model, loaders[s], device, args.formulation)
            if s == "test":
                eff["infer_ms_per_window"] = 1000 * (time.time() - t0) / len(data[s]["texts"])
        predict_fn = None
        if tcfg.get("save_checkpoint", True):
            if args.model == "bilstm":
                torch.save(model.state_dict(), run_dir / "model.pt")
            else:
                save_transformer(run_dir, model, tok)

    # ------------------------------------------------------------------ evaluation
    preds = {}
    for s in [x for x in data if x != "train"]:
        if predict_fn is not None:
            t0 = time.time()
            preds[s] = predict_fn(data[s])
            if s == "test":
                eff["infer_ms_per_window"] = 1000 * (time.time() - t0) / len(data[s]["texts"])
        else:
            preds[s] = split_pred[s]

    th = (tune_thresholds(preds["val"], data["val"]["y_anom"], data["val"]["y_faults"], args.formulation)
          if cfg["finetune"].get("tune_thresholds", True) else {})
    save_json(run_dir / "thresholds.json", th)
    for s in preds:
        evaluate_and_save(s, preds[s], data[s], args.formulation, th, run_dir, log)
    save_json(run_dir / "efficiency.json", eff)
    save_json(run_dir / "run_config.json", run_cfg)
    log.info(f"params={eff.get('n_params'):,}  train_time={eff.get('train_time_s', 0):.0f}s  "
             f"latency={eff.get('infer_ms_per_window', 0):.2f} ms/window")


if __name__ == "__main__":
    main()
