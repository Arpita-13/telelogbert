"""
Step 5: aggregate every run into result tables, significance tests and figures.

  outputs/results/all_runs.csv                every run, every headline metric
  outputs/results/summary.md                  Exp 1, 2, 3, BERT-vs-RoBERTa, (Exp 4 if XAI was run)
  outputs/results/significance.json           paired bootstrap / McNemar / seed t-tests
  outputs/results/figures/*.png
"""
import argparse
from collections import defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from telelog.constants import FAULT_TYPES, display_name
from telelog.evaluation.metrics import flatten_summary
from telelog.evaluation.stats import binary_f1, macro_f1, mcnemar, paired_bootstrap, seeds_ttest
from telelog.utils import add_common_args, get_paths, load_config, load_json, save_json

KEY = ["model", "init", "formulation", "domain_tokens"]
HEAD = ["anomaly_f1", "anomaly_auc", "fault_macro_f1", "fault_micro_f1", "top1", "top3",
        "single_fault_macro_f1", "multi_fault_macro_f1"]
ORDER = {"tfidf": 0, "bilstm": 1, "bert": 2, "roberta": 3}
INIT_ORDER = {"na": 0, "none": 1, "generic": 2, "domain": 3}


def collect(runs_dir: Path) -> pd.DataFrame:
    rows = []
    for rd in sorted(runs_dir.iterdir()):
        if not (rd / "metrics_test.json").exists() or not (rd / "run_config.json").exists():
            continue
        rc = load_json(rd / "run_config.json")
        row = {"run": rd.name, **{k: rc[k] for k in KEY}, "seed": rc["seed"]}
        row.update(flatten_summary(load_json(rd / "metrics_test.json")))
        if (rd / "metrics_test_ood.json").exists():
            row.update({f"ood_{k}": v for k, v in flatten_summary(load_json(rd / "metrics_test_ood.json")).items()})
        m = load_json(rd / "metrics_test.json")
        row.update({f"f1_{c}": m["fault"]["per_class"][c]["f1"] for c in FAULT_TYPES})
        if (rd / "efficiency.json").exists():
            e = load_json(rd / "efficiency.json")
            row.update(n_params=e.get("n_params"), train_time_s=e.get("train_time_s"),
                       infer_ms=e.get("infer_ms_per_window"))
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):
        df["system"] = [display_name(m, i) for m, i in zip(df.model, df.init)]
        df["_o"] = df.model.map(ORDER).fillna(9) * 10 + df.init.map(INIT_ORDER).fillna(9)
        df = df.sort_values(["_o", "formulation", "seed"]).drop(columns="_o")
    return df


def ms(series) -> str:
    s = series.dropna()
    if len(s) == 0:
        return "-"
    return f"{s.mean():.4f}" if len(s) == 1 else f"{s.mean():.4f} ± {s.std(ddof=1):.4f}"


def md_table(df: pd.DataFrame, cols, labels=None) -> str:
    labels = labels or cols
    out = ["| System | " + " | ".join(labels) + " |", "|---" * (len(cols) + 1) + "|"]
    for sysname, g in df.groupby("system", sort=False):
        cells = []
        for c in cols:
            if c not in g:
                cells.append("-")
            elif c in ("n_params",):
                cells.append(f"{g[c].iloc[0] / 1e6:.1f}M" if pd.notna(g[c].iloc[0]) else "-")
            elif c in ("infer_ms", "train_time_s"):
                cells.append(f"{g[c].mean():.1f}")
            else:
                cells.append(ms(g[c]))
        out.append(f"| {sysname} (n={len(g)}) | " + " | ".join(cells) + " |")
    return "\n".join(out)


def load_preds(runs_dir, run):
    return np.load(runs_dir / run / "preds_test.npz")


def compare_pair(df, runs_dir, a_filter, b_filter, label):
    """Seed-matched comparison of system A vs system B."""
    A = df.query(a_filter).set_index("seed")
    B = df.query(b_filter).set_index("seed")
    seeds = sorted(set(A.index) & set(B.index))
    if not seeds:
        return None
    res = {"label": label, "seeds": seeds, "per_seed": {}}
    for s in seeds:
        pa, pb = load_preds(runs_dir, A.loc[s, "run"]), load_preds(runs_dir, B.loc[s, "run"])
        res["per_seed"][int(s)] = {
            "fault_macro_f1_bootstrap": paired_bootstrap(pa["y_faults"], pa["fault_pred"], pb["fault_pred"], macro_f1),
            "anomaly_f1_bootstrap": paired_bootstrap(pa["y_anom"], pa["anom_pred"], pb["anom_pred"], binary_f1),
            "anomaly_mcnemar": mcnemar(pa["y_anom"], pa["anom_pred"], pb["anom_pred"]),
        }
    for metric in ("fault_macro_f1", "anomaly_f1", "ood_anomaly_f1", "ood_anomaly_auc"):
        if metric in A and metric in B:
            res[f"seed_ttest_{metric}"] = seeds_ttest(A.loc[seeds, metric].values, B.loc[seeds, metric].values)
    return res


def sig_md(r) -> str:
    lines = [f"**{r['label']}**  (seeds {r['seeds']})", "",
             "| seed | Δ fault macro-F1 [95% CI] | p (bootstrap) | Δ anomaly F1 [95% CI] | McNemar p |",
             "|---|---|---|---|---|"]
    for s, v in r["per_seed"].items():
        f, a, m = v["fault_macro_f1_bootstrap"], v["anomaly_f1_bootstrap"], v["anomaly_mcnemar"]
        lines.append(f"| {s} | {f['diff']:+.4f} [{f['ci_low']:+.4f}, {f['ci_high']:+.4f}] | {f['p_value']:.3f} | "
                     f"{a['diff']:+.4f} [{a['ci_low']:+.4f}, {a['ci_high']:+.4f}] | {m['p_value']:.3f} |")
    for k in ("seed_ttest_fault_macro_f1", "seed_ttest_anomaly_f1", "seed_ttest_ood_anomaly_f1", "seed_ttest_ood_anomaly_auc"):
        if k in r:
            t = r[k]
            lines.append(f"\nPaired t-test over seeds ({k.replace('seed_ttest_', '')}): "
                         f"mean Δ={t['mean_diff']:+.4f}, p={t['p_value']:.3f} (n={t['n']})")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- figures
def fig_bars(df, out, title, cols=("fault_macro_f1", "anomaly_f1", "ood_anomaly_f1"),
             labels=("fault macro-F1 (test)", "anomaly F1 (test)", "anomaly F1 (real defects)")):
    g = df.groupby("system", sort=False)
    systems = list(g.groups)
    x = np.arange(len(systems))
    w = 0.8 / len(cols)
    fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(systems)), 4))
    for i, (c, lab) in enumerate(zip(cols, labels)):
        if c not in df:
            continue
        ax.bar(x + i * w, g[c].mean().values, w, yerr=g[c].std().fillna(0).values, capsize=3, label=lab)
    ax.set_xticks(x + w * (len(cols) - 1) / 2)
    ax.set_xticklabels(systems, rotation=20, ha="right")
    ax.set_ylabel("F1")
    ax.set_title(title)
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_ablation(df, out):
    fig, ax = plt.subplots(figsize=(6, 4))
    for model in ("bert", "roberta"):
        d = df[(df.model == model) & (df.formulation == "multilabel") & df.domain_tokens]
        if d.empty:
            continue
        inits = [i for i in ("none", "generic", "domain") if i in set(d.init)]
        g = d.groupby("init")["fault_macro_f1"]
        ax.errorbar(inits, [g.mean()[i] for i in inits], yerr=[g.std().fillna(0)[i] for i in inits],
                    marker="o", capsize=4, label=display_name(model, "na"))
    ax.set_xlabel("Initialisation")
    ax.set_ylabel("Fault macro-F1 (test)")
    ax.set_title("Exp 2: pretraining ablation")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_per_class(df, out, systems):
    d = df[df.system.isin(systems)]
    if d.empty:
        return
    x = np.arange(len(FAULT_TYPES))
    w = 0.8 / len(systems)
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, s in enumerate(systems):
        g = d[d.system == s]
        if g.empty:
            continue
        ax.bar(x + i * w, [g[f"f1_{c}"].mean() for c in FAULT_TYPES], w,
               yerr=[g[f"f1_{c}"].std() if len(g) > 1 else 0 for c in FAULT_TYPES], capsize=2, label=s)
    ax.set_xticks(x + w * (len(systems) - 1) / 2)
    ax.set_xticklabels([c.replace("_", "\n") for c in FAULT_TYPES], fontsize=8)
    ax.set_ylabel("F1")
    ax.set_ylim(0, 1.05)
    ax.set_title("Per-class F1")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_roc(df, runs_dir, out):
    fig, ax = plt.subplots(figsize=(5, 5))
    for sysname, g in df.groupby("system", sort=False):
        p = load_preds(runs_dir, g.iloc[0]["run"])
        fpr, tpr, _ = roc_curve(p["y_anom"], p["anom_prob"])
        ax.plot(fpr, tpr, label=f"{sysname} (AUC={g['anomaly_auc'].mean():.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Anomaly detection ROC (test)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def xai_table(runs_dir) -> str:
    rows = []
    for rd in sorted(runs_dir.iterdir()):
        f = rd / "xai" / "xai_summary.json"
        if f.exists():
            rc = load_json(rd / "run_config.json")
            for meth, v in load_json(f)["methods"].items():
                rows.append((display_name(rc["model"], rc["init"]) + f" s{rc['seed']}", meth, v))
    if not rows:
        return "_No XAI results yet - run scripts/06_xai.py_"
    out = ["| System | Method | RCA Top-1 | RCA Top-3 | MRR | Comprehensiveness ↑ | Sufficiency ↓ | sec/expl |",
           "|---|---|---|---|---|---|---|---|"]
    for s, m, v in rows:
        out.append(f"| {s} | {m} | {v['top1']:.3f} | {v['top3']:.3f} | {v['mrr']:.3f} | "
                   f"{v.get('comprehensiveness', float('nan')):.3f} | {v.get('sufficiency', float('nan')):.3f} | "
                   f"{v['sec_per_explanation']:.3f} |")
    return "\n".join(out)


def main():
    args = add_common_args(argparse.ArgumentParser()).parse_args()
    cfg = load_config(args.config, args.set)
    P = get_paths(cfg)
    res_dir, fig_dir = P["results"], P["results"] / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    df = collect(P["runs"])
    if df.empty:
        print("no finished runs found in", P["runs"])
        return
    df.to_csv(res_dir / "all_runs.csv", index=False)

    ml = df[(df.formulation == "multilabel") & df.domain_tokens]
    md = ["# TeleLogBERT - results summary", ""]

    # ---- Exp 1
    e1 = ml[ml.init.isin(["na", "generic", "domain"])]
    md += ["## Experiment 1 - Baseline comparison (multi-label, test)", "",
           md_table(e1, ["anomaly_f1", "anomaly_auc", "fault_macro_f1", "top1", "ood_anomaly_f1", "ood_anomaly_auc",
                         "n_params", "infer_ms"],
                    ["Anomaly F1", "AUC-ROC", "Family macro-F1", "Top-1", "Defect F1", "Defect AUC",
                     "Params", "ms/window"]), "",
           "_Defect F1/AUC = anomaly detection on real GitHub-issue defects (Janus defect_data), never seen in training._", ""]
    fig_bars(e1, fig_dir / "exp1_scores.png", "Exp 1: Janus test and real-defect OOD")
    fig_roc(e1, P["runs"], fig_dir / "exp1_roc.png")

    # ---- Exp 2
    e2 = ml[ml.model.isin(["bert", "roberta"])]
    md += ["## Experiment 2 - Pretraining ablation", "",
           md_table(e2, ["anomaly_f1", "fault_macro_f1", "ood_anomaly_f1", "ood_anomaly_auc"],
                    ["Anomaly F1", "Family macro-F1", "Defect F1", "Defect AUC"]), ""]
    for model in ("bert", "roberta"):
        g = e2[e2.model == model].groupby("init")["fault_macro_f1"].mean()
        if "domain" in g:
            parts = [f"Δ vs {b}: {g['domain'] - g[b]:+.4f}" for b in ("none", "generic") if b in g]
            md.append(f"- {display_name(model, 'domain')}: " + ", ".join(parts))
    md.append("")
    fig_ablation(df, fig_dir / "exp2_ablation.png")

    # ---- Exp 3
    e3 = df[(df.init == "domain") & df.domain_tokens]
    md += ["## Experiment 3 - Multi-label vs multi-class (domain models; Janus lines can carry 2 families)", ""]
    for form, g in e3.groupby("formulation"):
        md += [f"**{form}**", "", md_table(g, ["fault_macro_f1", "single_fault_macro_f1", "multi_fault_macro_f1", "top1"],
                                           ["Macro-F1 (all)", "Macro-F1 single-family", "Macro-F1 multi-family", "Top-1"]), ""]

    # ---- BERT vs RoBERTa (faculty request)
    md += ["## BERT vs RoBERTa - head-to-head on the same dataset", ""]
    sig = []
    for init in ("none", "generic", "domain"):
        for form in ("multilabel", "multiclass"):
            r = compare_pair(df, P["runs"],
                             f"model=='bert' and init=='{init}' and formulation=='{form}' and domain_tokens",
                             f"model=='roberta' and init=='{init}' and formulation=='{form}' and domain_tokens",
                             f"BERT vs RoBERTa | init={init} | {form}  (Δ = BERT − RoBERTa)")
            if r:
                sig.append(r)
                md += [sig_md(r), ""]
    for model in ("bert", "roberta"):
        r = compare_pair(df, P["runs"],
                         f"model=='{model}' and init=='domain' and formulation=='multilabel' and domain_tokens",
                         f"model=='{model}' and init=='generic' and formulation=='multilabel' and domain_tokens",
                         f"{model}: domain vs generic pretraining (Δ = domain − generic)")
        if r:
            sig.append(r)
            md += [sig_md(r), ""]
    save_json(res_dir / "significance.json", sig)
    best_init = "domain" if (ml.init == "domain").any() else "generic"
    fig_per_class(ml, fig_dir / "bert_vs_roberta_per_class.png",
                  [display_name("bert", best_init), display_name("roberta", best_init)])

    # ---- tokenizer ablation, if any
    notok = df[~df.domain_tokens]
    if not notok.empty:
        md += ["## Tokenizer ablation (without domain tokens)", "",
               md_table(notok, ["fault_macro_f1", "ood_anomaly_f1"], ["Family macro-F1", "Defect F1"]), ""]

    # ---- Exp 4
    md += ["## Experiment 4 - Explainability (root-cause line localisation & faithfulness)", "", xai_table(P["runs"]), ""]

    (res_dir / "summary.md").write_text("\n".join(md))
    print("\n".join(md))
    print(f"\nwritten: {res_dir / 'summary.md'}, {res_dir / 'all_runs.csv'}, figures in {fig_dir}")


if __name__ == "__main__":
    main()
