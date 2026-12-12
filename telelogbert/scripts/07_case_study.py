"""
Step 7: Experiment 5 - qualitative case studies on Janus.

  (a) one annotated test window per anomaly family (or a specific one with --id)
  (b) one real defect from GitHub issues (test_ood, source=defect), if available
For every given run: predictions, line attributions (IG / attention / LIME / SHAP) and the evidence chain.

    python scripts/07_case_study.py --runs outputs/runs/bert_domain_multilabel_s42 outputs/runs/roberta_domain_multilabel_s42
Outputs: outputs/results/case_study/case_study.md and case_study.html
"""
import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

from telelog.constants import FAULT_TYPES, display_name
from telelog.data.dataset import available_splits, load_split
from telelog.xai.attributions import explain, supported_methods
from telelog.xai.evidence import evidence_chain, highlight_html
from telelog.xai.faithfulness import rank_of
from telelog.xai.predictors import load_predictor
from telelog.utils import add_common_args, get_paths, load_config, load_json


def pick_cases(P, view, wanted_id=None):
    test = load_split(P, "test", view)
    cases = []
    for i, r in enumerate(test["records"]):
        if wanted_id and r["id"] == wanted_id:
            return [("test", r, test["lines"][i])]
    if wanted_id:
        raise SystemExit(f"id {wanted_id} not in test split")
    for fam in FAULT_TYPES:   # cleanest example: exactly one family, one anomalous line
        for i, r in enumerate(test["records"]):
            if r["faults"] == [fam] and len(r["anomaly_lines"][fam]) == 1:
                cases.append(("test", r, test["lines"][i]))
                break
    if "test_ood" in available_splits(P):
        ood = load_split(P, "test_ood", view)
        for i, r in enumerate(ood["records"]):
            if r.get("source") == "defect":
                cases.append(("real defect", r, ood["lines"][i]))
                break
    return cases


if __name__ == "__main__":
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--id", default=None, help="explain one specific test window id")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    P = get_paths(cfg)
    out = P["results"] / "case_study"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    preds = {Path(r): load_predictor(r) for r in args.runs}

    md, html = ["# Case studies on Janus (Open5GS 5G Core)", ""], []
    for kind, rec, lines in pick_cases(P, cfg["data"].get("input_view", "mapped"), args.id):
        truth = rec.get("anomaly_lines", {})
        md += [f"## {kind}: {rec['id']}  (NF={rec.get('nf')}, faults={rec['faults'] or 'unlabelled defect'})", "", "```"]
        md += [f"L{i:02d} {raw}   [{role}]" for i, (raw, role) in enumerate(zip(rec["lines"], rec["roles"]))]
        md += ["```", ""]
        html.append(f"<h2>{kind}: {rec['id']}</h2>")
        for rd, pred in preds.items():
            rc = load_json(rd / "run_config.json")
            name = display_name(rc["model"], rc["init"])
            p = pred.predict_lines([lines])
            ranking = np.argsort(-p["fault"][0])
            k = FAULT_TYPES.index(rec["faults"][0]) if rec["faults"] else int(ranking[0])
            md += [f"### {name}", f"- anomaly probability: **{p['anom'][0]:.3f}**",
                   "- family ranking: " + ", ".join(f"{FAULT_TYPES[j]}={p['fault'][0, j]:.3f}" for j in ranking), ""]
            for m in [m for m in ("ig", "attention", "lime", "shap") if m in supported_methods(pred)]:
                s = explain(m, pred, lines, k, cfg["xai"], rng)
                r = rank_of(s, truth[FAULT_TYPES[k]]) if FAULT_TYPES[k] in truth else None
                ch = evidence_chain(lines, s, FAULT_TYPES[k], float(p["fault"][0, k]), cfg["xai"]["evidence_top_k"])
                md += [f"#### {m}" + (f"  (best rank of a true anomalous line = {r})" if r else ""),
                       "```", ch["text"], "```", ""]
                html.append(highlight_html(lines, s, f"{name} | {m}" + (f" | best true rank {r}" if r else ""),
                                           rec["roles"]))
    (out / "case_study.md").write_text("\n".join(md))
    (out / "case_study.html").write_text("<html><body>" + "\n<hr>\n".join(html) + "</body></html>")
    print("\n".join(md))
    print(f"\nwritten {out / 'case_study.md'} and {out / 'case_study.html'}")
