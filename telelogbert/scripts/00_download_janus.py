"""
Step 0: download the Janus dataset (https://huggingface.co/datasets/umakantk/janusdata).

Only the folders this project uses are fetched (config janus.download_folders):
  raw_data/logs, raw_data/anomalous_logs, preprocessed_data/defect_data   (~ a few tens of MB)
  raw_data/spec_3gpp                                                       (~22 MB, MLM pretraining text)
Already-downloaded files are skipped, so the script can be re-run.
Cite: Kulkarni & Fahmy, Proc. ACM Meas. Anal. Comput. Syst. 10(1), Art. 14, 2026, doi:10.1145/3788096
"""
import argparse

import _bootstrap  # noqa: F401
from telelog.data.janus import download_janus
from telelog.utils import PROJECT_ROOT, add_common_args, load_config

if __name__ == "__main__":
    args = add_common_args(argparse.ArgumentParser()).parse_args()
    jc = load_config(args.config, args.set)["janus"]
    root = PROJECT_ROOT / jc["root"]
    download_janus(jc["repo_id"], root, jc["download_folders"])
    print("Janus data in", root)
