"""Step 0 (optional): fetch LogHub 2k samples (HDFS, BGL, Thunderbird) for MLM pretraining."""
import argparse

import _bootstrap  # noqa: F401
from telelog.data.loghub import download_samples
from telelog.utils import add_common_args, get_paths, load_config

if __name__ == "__main__":
    args = add_common_args(argparse.ArgumentParser()).parse_args()
    paths = get_paths(load_config(args.config, args.set))
    download_samples(paths["loghub"])
    print("Done. For full-size corpora download from https://zenodo.org/records/8196385 into", paths["loghub"])
