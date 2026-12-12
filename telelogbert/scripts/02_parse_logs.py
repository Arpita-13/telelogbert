"""
Step 2: log parsing + protocol-parameter mapping (architecture blocks 1 & 2).

For every Janus window:
  raw lines --param mapping (window context)--> '<NF_AMF> <DT_MS> [gmm] INFO [<IMSI_1>] Registration complete @gmm-sm.c'
            --Drain-->                           template id + template text

Outputs
  data/processed/{split}.jsonl  (+ lines_mapped, lines_template, template_ids)
  data/processed/templates.tsv
  data/processed/parsing_report.json
"""
import argparse
from collections import Counter

import _bootstrap  # noqa: F401
from telelog.data.dataset import SPLITS
from telelog.parsing.drain import Drain
from telelog.parsing.param_mapper import map_window
from telelog.utils import add_common_args, get_paths, load_config, read_jsonl, save_json, write_jsonl

if __name__ == "__main__":
    args = add_common_args(argparse.ArgumentParser()).parse_args()
    cfg = load_config(args.config, args.set)
    P, pc = get_paths(cfg), cfg["parsing"]
    drain = Drain(depth=pc["drain_depth"], sim_th=pc["drain_sim_th"], max_children=pc["drain_max_children"])

    report = {}
    for split in SPLITS:
        path = P["raw"] / f"{split}.jsonl"
        if not path.exists():
            continue
        recs = read_jsonl(path)
        for r in recs:
            r["lines_mapped"] = map_window(r["lines"], r.get("nf", ""), pc)
            # Drain sees the line without the window-relative prefix tokens (NF, time delta)
            r["template_ids"] = [drain.add(m.split(" ", 2)[2] if m.count(" ") >= 2 else m) for m in r["lines_mapped"]]
        for r in recs:
            r["lines_template"] = [" ".join(m.split(" ", 2)[:2] + [drain.template(t)])
                                   for m, t in zip(r["lines_mapped"], r["template_ids"])]
        write_jsonl(P["processed"] / f"{split}.jsonl", recs)
        anom_tpl = Counter(t for r in recs for t, role in zip(r["template_ids"], r["roles"]) if role != "normal")
        report[split] = {"windows": len(recs), "lines": sum(len(r["lines"]) for r in recs),
                         "distinct_templates": len({t for r in recs for t in r["template_ids"]}),
                         "templates_seen_on_anomalous_lines": len(anom_tpl)}
        print(f"{split:9s} {report[split]}")

    report["n_templates"] = len(drain.clusters)
    with open(P["processed"] / "templates.tsv", "w") as f:
        f.write("id\tsize\ttemplate\n")
        for c in drain.clusters:
            f.write(f"{c.cid}\t{c.size}\t{c.text()}\n")
    save_json(P["processed"] / "parsing_report.json", report)
    print(f"Drain templates: {report['n_templates']}")
    r0 = read_jsonl(P["processed"] / "train.jsonl")[0]
    print("example:\n  " + "\n  ".join(f"{a}\n    -> {b}" for a, b in list(zip(r0["lines"], r0["lines_mapped"]))[:4]))
