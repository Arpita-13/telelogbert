"""
Step 8 (after annotation): score the blinded human-evaluation forms.

Give each annotator a copy of <run>/xai/human_eval_form.csv, collect the filled files, then:
    python scripts/08_score_human_eval.py --key outputs/runs/<run>/xai/human_eval_key.csv \
           --forms annot_A.csv annot_B.csv
Reports mean ± std correctness/usefulness per XAI method and pairwise quadratic-weighted Cohen's kappa.
"""
import argparse
from itertools import combinations

import _bootstrap  # noqa: F401
import pandas as pd
from sklearn.metrics import cohen_kappa_score

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True)
    ap.add_argument("--forms", nargs="+", required=True)
    args = ap.parse_args()
    key = pd.read_csv(args.key)
    frames = []
    for i, f in enumerate(args.forms):
        d = pd.read_csv(f).merge(key, on="item_id")
        d["annotator"] = i
        frames.append(d)
    df = pd.concat(frames)
    for col in ("correctness_1to5", "usefulness_1to5"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    print("Mean ratings per method:")
    print(df.groupby("method")[["correctness_1to5", "usefulness_1to5"]].agg(["mean", "std", "count"]).round(3))
    if len(frames) > 1:
        print("\nInter-annotator agreement (quadratic-weighted Cohen's kappa):")
        for a, b in combinations(range(len(frames)), 2):
            m = frames[a].merge(frames[b], on="item_id", suffixes=("_a", "_b"))
            for col in ("correctness_1to5", "usefulness_1to5"):
                x = pd.to_numeric(m[f"{col}_a"], errors="coerce")
                y = pd.to_numeric(m[f"{col}_b"], errors="coerce")
                ok = x.notna() & y.notna()
                if ok.sum():
                    k = cohen_kappa_score(x[ok].astype(int), y[ok].astype(int), weights="quadratic")
                    print(f"  annotators {a} vs {b} | {col}: kappa={k:.3f} (n={ok.sum()})")
