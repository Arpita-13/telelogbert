"""
LogHub corpora used as *generic-log* data for domain-adaptive MLM pretraining.

The 2k-line samples are fetched from the public LogHub GitHub repository.
For the full datasets (millions of lines) download from Zenodo
(https://zenodo.org/records/8196385) and drop the .log files into data/loghub/.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Iterator

LOGHUB_SAMPLES = {
    "HDFS": "https://raw.githubusercontent.com/logpai/loghub/master/HDFS/HDFS_2k.log",
    "BGL": "https://raw.githubusercontent.com/logpai/loghub/master/BGL/BGL_2k.log",
    "Thunderbird": "https://raw.githubusercontent.com/logpai/loghub/master/Thunderbird/Thunderbird_2k.log",
}

# number of leading whitespace-separated header fields (timestamps, node ids) to drop
HEADER_FIELDS = {"HDFS": 3, "BGL": 6, "Thunderbird": 7}


def download_samples(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, url in LOGHUB_SAMPLES.items():
        dst = out_dir / f"{name}_2k.log"
        if dst.exists():
            print(f"[skip] {dst} exists")
            continue
        print(f"[get ] {url}")
        urllib.request.urlretrieve(url, dst)


def dataset_name(path: Path) -> str:
    for k in HEADER_FIELDS:
        if path.name.lower().startswith(k.lower()):
            return k
    return "generic"


def iter_contents(path: Path) -> Iterator[str]:
    """Yield the message part of every line (header fields stripped)."""
    n = HEADER_FIELDS.get(dataset_name(path), 0)
    with open(path, errors="ignore") as f:
        for line in f:
            parts = line.strip().split(maxsplit=n)
            if len(parts) > n:
                yield parts[n]
