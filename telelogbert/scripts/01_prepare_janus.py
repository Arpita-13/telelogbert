"""
Step 1: turn the Janus dataset into labelled windows.

  train / val / test : windows of clean + anomaly-injected Open5GS logs, split by group
                       (anomalous: <nf>/<batch>, clean: <call-flow>/<nf>) so no file is in two splits
  test_ood           : real defects from GitHub issues (preprocessed_data/defect_data) + an equal number
                       of normal test windows -> generalisation from injected to real anomalies
  data/pretrain/janus_pretrain.jsonl : unlabelled train-split windows for domain-adaptive MLM

Outputs data/raw/{train,val,test,test_ood}.jsonl and data/raw/stats.json
"""
import argparse
import random
from collections import Counter

import _bootstrap  # noqa: F401
from telelog.constants import FAULT_TYPES
from telelog.data.janus import (group_split, iter_anomalous_files, iter_clean_files, iter_defect_files,
                                load_line_metadata, lookup, make_windows, nf_of, read_log)
from telelog.utils import PROJECT_ROOT, add_common_args, get_paths, load_config, save_json, write_jsonl


def main():
    args = add_common_args(argparse.ArgumentParser()).parse_args()
    cfg = load_config(args.config, args.set)
    P, jc = get_paths(cfg), cfg["janus"]
    root = PROJECT_ROOT / jc["root"]
    W, S = jc["window_lines"], jc["stride"]
    ratios, sseed = tuple(jc["split_ratios"]), jc.get("split_seed", 0)
    excl = jc.get("exclude_pods", [])
    rng = random.Random(sseed)

    meta_path = root / "raw_data" / "anomalous_logs" / "metadata.json"
    if not meta_path.exists():
        raise SystemExit(f"{meta_path} not found - run scripts/00_download_janus.py first")
    table, unknown = load_line_metadata(meta_path)
    if unknown:
        msg = ", ".join(f"{k} ({v})" for k, v in sorted(unknown.items(), key=lambda x: -x[1]))
        if not jc.get("ignore_unknown_families", False):
            raise SystemExit(f"Unknown anomaly families in metadata: {msg}\n"
                             f"Add them to FAULT_TYPES in telelog/constants.py, or set "
                             f"janus.ignore_unknown_families=true to skip those lines.")
        print("WARNING: ignoring unknown families:", msg)

    splits = {"train": [], "val": [], "test": []}
    pre_chunks, missing = [], 0
    max_files = jc.get("max_files", 0)

    anom_files = list(iter_anomalous_files(root, excl))
    if max_files:
        rng.shuffle(anom_files)
        anom_files = anom_files[:max_files]
    for p in anom_files:
        anoms = lookup(table, root, p)
        if anoms is None:          # no metadata row -> labels unknown, do not use for supervision
            missing += 1
            continue
        nf, batch = nf_of(p), p.parent.name
        split = group_split(f"anom/{nf}/{batch}", ratios, sseed)
        rel = p.relative_to(root).as_posix()
        wins = make_windows(read_log(p), anoms, W, S,
                            {"file": rel, "nf": nf, "source": "anomalous", "group": f"{nf}/{batch}"})
        splits[split] += wins
        if split == "train":
            pre_chunks += [{"nf": nf, "lines": w["lines"]} for w in wins[::2]]

    if jc.get("use_clean_logs", True):
        for p in iter_clean_files(root, excl):
            nf, flow = nf_of(p), p.parent.name
            split = group_split(f"clean/{flow}/{nf}", ratios, sseed)
            wins = make_windows(read_log(p), {}, W, S, {"file": p.relative_to(root).as_posix(), "nf": nf,
                                                        "source": "clean", "group": f"{flow}/{nf}"})
            splits[split] += wins
            if split == "train":
                pre_chunks += [{"nf": nf, "lines": w["lines"]} for w in wins[::2]]

    # optional class balancing of the TRAIN split only (val/test keep the natural distribution)
    ratio = jc.get("train_normal_per_anomalous", 0)
    if ratio:
        an = [w for w in splits["train"] if w["anomaly"]]
        no = [w for w in splits["train"] if not w["anomaly"]]
        rng.shuffle(no)
        splits["train"] = an + no[: int(ratio * len(an))]
        rng.shuffle(splits["train"])

    # ---- OOD: real defects from GitHub issues
    ood = []
    dmeta = root / "preprocessed_data" / "defect_data" / "metadata.json"
    dtable = load_line_metadata(dmeta)[0] if dmeta.exists() else {}
    for p in iter_defect_files(root):
        lines = read_log(p)
        anoms = lookup(dtable, root, p) or {}
        meta = {"file": p.relative_to(root).as_posix(), "nf": nf_of(p), "source": "defect", "group": p.stem}
        wins = make_windows(lines, anoms, W, S, meta) if anoms else []
        if wins:
            ood += [dict(w, label_level="line") for w in wins]
        elif lines:   # no line annotation: the whole (short) defect sample is one anomalous sample
            rec = make_windows(lines[: 2 * W], {}, 2 * W, 2 * W, meta)[0]
            rec.update(anomaly=1, label_level="file")
            ood.append(rec)
    if ood:
        normals = [w for w in splits["test"] if not w["anomaly"]]
        rng.shuffle(normals)
        ood += [dict(w, label_level="line") for w in normals[: int(jc.get("ood_normal_per_defect", 1.0) * len(ood))]]
        rng.shuffle(ood)
        splits["test_ood"] = ood

    stats = {"window_lines": W, "stride": S, "anomalous_files_without_metadata": missing}
    for name, recs in splits.items():
        write_jsonl(P["raw"] / f"{name}.jsonl", recs)
        c = Counter(f for r in recs for f in r["faults"])
        stats[name] = {"windows": len(recs), "anomalous": sum(r["anomaly"] for r in recs),
                       "multi_label": sum(len(r["faults"]) >= 2 for r in recs),
                       "groups": len({r["group"] for r in recs}),
                       "per_nf": dict(Counter(r["nf"] for r in recs)),
                       "per_fault": {f: c.get(f, 0) for f in FAULT_TYPES}}
        print(f"{name:9s} windows={len(recs):6d} anomalous={stats[name]['anomalous']:6d} "
              f"multi-label={stats[name]['multi_label']:5d} faults={stats[name]['per_fault']}")
    write_jsonl(P["pretrain"] / "janus_pretrain.jsonl", pre_chunks)
    stats["pretrain_chunks"] = len(pre_chunks)
    save_json(P["raw"] / "stats.json", stats)
    if missing:
        print(f"note: {missing} anomalous files had no metadata row and were skipped")


if __name__ == "__main__":
    main()
