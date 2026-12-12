"""
Step 6: Experiment 4 - XAI evaluation + evidence-chain generation (architecture block 5).

    python scripts/06_xai.py --runs outputs/runs/bert_domain_multilabel_s42 outputs/runs/roberta_domain_multilabel_s42

For n anomalous test windows and each anomaly family k present (Janus gives the anomalous line numbers):
  * line attributions from every method (attention, rollout, IG, LIME, SHAP, heuristic, random)
  * plausibility : rank of the best-ranked annotated anomalous line -> Top-1, Top-3, MRR
  * faithfulness : comprehensiveness / sufficiency (line removal)
  * cost         : seconds per explanation
Also writes evidence chains, an HTML highlight report and a blinded human-evaluation form.

Outputs in <run>/xai/: xai_summary.json, per_sample.jsonl, evidence_chains.md,
                       highlights.html, human_eval_form.csv, human_eval_key.csv
"""
import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

from telelog.constants import FAULT_TYPES
from telelog.data.dataset import load_split
from telelog.xai.attributions import explain, supported_methods
from telelog.xai.evidence import evidence_chain, highlight_html
from telelog.xai.faithfulness import faithfulness, rank_of
from telelog.xai.predictors import load_predictor
from telelog.utils import add_common_args, get_logger, get_paths, load_config, load_json, save_json, write_jsonl


def run_xai(run_dir: Path, cfg: dict, P: dict, split: str, log):
    xc = cfg["xai"]
    rc = load_json(run_dir / "run_config.json")
    pred = load_predictor(run_dir)
    methods = [m for m in xc["methods"] + ["heuristic", "random"] if m in supported_methods(pred)]
    methods = list(dict.fromkeys(methods))
    data = load_split(P, split, rc.get("input_view", "mapped"))
    rng = np.random.default_rng(0)

    cand = [i for i, r in enumerate(data["records"]) if r.get("anomaly_lines")]
    rng.shuffle(cand)
    cand = cand[: xc["n_samples"]]
    log.info(f"{run_dir.name}: explaining {len(cand)} windows with {methods}")

    agg = defaultdict(lambda: defaultdict(list))
    per_sample, chains_md, html_parts, human_rows = [], [], [], []
    for n, i in enumerate(cand):
        rec, lines = data["records"][i], data["lines"][i]
        probs = pred.predict_lines([lines])
        for fault, root_idx in rec["anomaly_lines"].items():
            k = FAULT_TYPES.index(fault)
            p_k = float(probs["fault"][0, k])
            entry = {"id": rec["id"], "fault": fault, "root_line": root_idx, "n_lines": len(lines),
                     "p_fault": p_k, "methods": {}}
            for m in methods:
                t0 = time.time()
                scores = explain(m, pred, lines, k, xc, rng)
                dt = time.time() - t0
                r = rank_of(scores, root_idx)
                fa = faithfulness(pred, lines, k, scores, xc["faithfulness_k"])
                for key, val in (("top1", r <= 1), ("top3", r <= 3), ("mrr", 1.0 / r), ("sec", dt),
                                 ("comprehensiveness", fa["comprehensiveness"]), ("sufficiency", fa["sufficiency"])):
                    agg[m][key].append(float(val))
                entry["methods"][m] = {"rank": r, "scores": np.round(scores, 5).tolist(), **fa}
                if m not in ("random",):
                    ch = evidence_chain(lines, scores, fault, p_k, xc["evidence_top_k"])
                    if n < 15:
                        chains_md.append(f"### {rec['id']} | {fault} | method={m} | true anomalous lines={root_idx}\n"
                                         f"```\n{ch['text']}\n```\n")
                    if n < xc["human_eval_n"] and m in ("attention", "ig", "lime", "shap"):
                        human_rows.append({"sample": rec["id"], "fault": fault, "method": m, "chain": ch["text"]})
                if n < 10 and m in ("ig", "lime", "shap", "attention"):
                    html_parts.append(highlight_html(lines, scores, f"{rec['id']} | {fault} | {m} | best rank of a true anomalous line = {r}",
                                                     rec["roles"]))
            per_sample.append(entry)
        if (n + 1) % 10 == 0:
            log.info(f"  {n + 1}/{len(cand)} windows; running top1: " +
                     ", ".join(f"{m}={np.mean(agg[m]['top1']):.2f}" for m in methods))

    summary = {"run": run_dir.name, "split": split, "n_explanations": len(per_sample), "methods": {}}
    for m in methods:
        a = agg[m]
        summary["methods"][m] = {"top1": float(np.mean(a["top1"])), "top3": float(np.mean(a["top3"])),
                                 "mrr": float(np.mean(a["mrr"])),
                                 "comprehensiveness": float(np.mean(a["comprehensiveness"])),
                                 "sufficiency": float(np.mean(a["sufficiency"])),
                                 "sec_per_explanation": float(np.mean(a["sec"]))}
    out = run_dir / "xai"
    out.mkdir(exist_ok=True)
    save_json(out / "xai_summary.json", summary)
    write_jsonl(out / "per_sample.jsonl", per_sample)
    (out / "evidence_chains.md").write_text("# Evidence chains\n\n" + "\n".join(chains_md))
    (out / "highlights.html").write_text("<html><body>" + "\n<hr>\n".join(html_parts) + "</body></html>")

    # blinded human-evaluation form (methods shuffled and anonymised as A/B/C/D per sample)
    by_sample = defaultdict(list)
    for r in human_rows:
        by_sample[(r["sample"], r["fault"])].append(r)
    with open(out / "human_eval_form.csv", "w", newline="") as f1, open(out / "human_eval_key.csv", "w", newline="") as f2:
        w1 = csv.writer(f1)
        w2 = csv.writer(f2)
        w1.writerow(["item_id", "sample", "fault", "explanation_id", "evidence_chain",
                     "correctness_1to5", "usefulness_1to5", "comment"])
        w2.writerow(["item_id", "method"])
        item = 0
        for (s, fault), rows in by_sample.items():
            order = rng.permutation(len(rows))
            for letter, j in zip("ABCDEFG", order):
                w1.writerow([item, s, fault, letter, rows[j]["chain"], "", "", ""])
                w2.writerow([item, rows[j]["method"]])
                item += 1

    log.info("summary:\n" + "\n".join(f"  {m:10s} top1={v['top1']:.3f} top3={v['top3']:.3f} mrr={v['mrr']:.3f} "
                                       f"comp={v['comprehensiveness']:.3f} suff={v['sufficiency']:.3f} "
                                       f"{v['sec_per_explanation']:.2f}s" for m, v in summary["methods"].items()))
    return summary


if __name__ == "__main__":
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    P = get_paths(cfg)
    log = get_logger()
    for r in args.runs:
        run_xai(Path(r), cfg, P, args.split, log)
