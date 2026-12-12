"""
Janus 5G-Core log dataset (Kulkarni & Fahmy, "Janus: A Dual-Mask Attention Transformer for
Log-based Anomaly Detection in Cellular Networks", Proc. ACM Meas. Anal. Comput. Syst. 10(1), 2026,
doi:10.1145/3788096).  Data: https://huggingface.co/datasets/umakantk/janusdata

Layout used here (relative to the dataset root):
  raw_data/logs/<CALL-FLOW>/open5gs-<nf>-deployment-<hash>-<pod>-<nf>.log     clean Open5GS logs
  raw_data/anomalous_logs/<nf>/batch_NNN_<nf>/<nf>_<pod-file>.log              logs with injected anomalies
  raw_data/anomalous_logs/metadata.json   {"rows": [{"file", "nf", "batch", "lines": [
                                           {"anomaly_line_number" (1-based), "family", ...}]}]}
  preprocessed_data/defect_data/<nf>/issue-<id>-sample-<n>-<nf>.log            real defects (GitHub issues)
  preprocessed_data/defect_data/metadata.json
  raw_data/spec_3gpp/filtered_3gpp_specs_part*.json                            3GPP text (pretraining)

A *sample* is a window of W consecutive lines of one NF log file. Labels:
  anomaly = any annotated anomalous line inside the window
  faults  = set of anomaly families on those lines (multi-label)
  anomaly_lines = {family: [line indices inside the window]}   -> ground truth for root-cause localisation
Splits are made by group (anomalous: nf+batch, clean: call-flow+nf) so no file is in two splits.
"""
from __future__ import annotations

import hashlib
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from ..constants import FAMILY_TO_LABEL, FAULT_TYPES

ANSI_RE = re.compile(r"\x1B\[[0-9;]*[A-Za-z]")
NF_FROM_FILE = re.compile(r"-([A-Za-z0-9]+)\.log$")


# ----------------------------------------------------------------------------- download
def _get(url: str) -> Tuple[bytes, str]:
    """HTTP GET -> (body, Link header). Falls back to curl when Python has no CA certificates
    (common with the python.org macOS installer; fix with 'Install Certificates.command')."""
    import ssl
    import subprocess
    req = urllib.request.Request(url, headers={"User-Agent": "telelog-loader"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.read(), r.headers.get("Link", "")
    except urllib.error.URLError as e:
        if not isinstance(getattr(e, "reason", None), ssl.SSLError):
            raise
    out = subprocess.run(["curl", "-sSfL", "-D", "-", "-o", "-", "-A", "telelog-loader", url],
                         capture_output=True, check=True).stdout
    head, _, body = out.partition(b"\r\n\r\n")
    while body.startswith(b"HTTP/"):          # redirects: several header blocks
        head, _, body = body.partition(b"\r\n\r\n")
    link = next((l.split(":", 1)[1].strip() for l in head.decode(errors="ignore").splitlines()
                 if l.lower().startswith("link:")), "")
    return body, link


def _hf_tree(repo_id: str, path: str = "") -> List[dict]:
    """List all files under `path` in a HF dataset repo (handles pagination)."""
    url = (f"https://huggingface.co/api/datasets/{repo_id}/tree/main/{urllib.parse.quote(path)}"
           f"?recursive=true&expand=false")
    out = []
    while url:
        body, link = _get(url)
        out += json.loads(body.decode())
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
    return [e for e in out if e.get("type") == "file"]


def download_janus(repo_id: str, local_dir: Path, include: Iterable[str]) -> None:
    """Download the selected sub-folders of the Janus dataset (skips files already present)."""
    local_dir.mkdir(parents=True, exist_ok=True)
    for prefix in include:
        files = _hf_tree(repo_id, prefix)
        total = sum(f.get("size", 0) for f in files)
        print(f"[janus] {prefix}: {len(files)} files, {total / 1e6:.1f} MB")
        for f in files:
            dst = local_dir / f["path"]
            if dst.exists() and dst.stat().st_size == f.get("size", -1):
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{urllib.parse.quote(f['path'])}"
            body, _ = _get(url)
            with open(dst, "wb") as out:
                out.write(body)


# ----------------------------------------------------------------------------- files & labels
def read_log(path: Path) -> List[Tuple[int, str]]:
    """[(1-based original line number, ANSI-stripped line)] without empty lines."""
    out = []
    with open(path, errors="replace") as f:
        for i, line in enumerate(f, start=1):
            line = ANSI_RE.sub("", line.rstrip("\n")).strip()
            if line:
                out.append((i, line))
    return out


def nf_of(path: Path) -> str:
    m = NF_FROM_FILE.search(path.name)
    return m.group(1).lower() if m else "other"


def parse_families(raw) -> List[str]:
    """'level_flip,timestamp_skew' -> ['LEVEL_FLIP', 'TIMESTAMP_SKEW']"""
    if raw is None:
        return []
    parts = raw if isinstance(raw, list) else re.split(r"[,;|+ ]+", str(raw))
    out = []
    for p in parts:
        p = p.strip().lower()
        if not p:
            continue
        if p not in FAMILY_TO_LABEL:
            raise KeyError(p)
        out.append(FAMILY_TO_LABEL[p])
    return out


def load_line_metadata(meta_path: Path) -> Tuple[Dict[str, Dict[int, List[str]]], Dict[str, int]]:
    """
    Returns ({file key -> {1-based anomalous line number -> [labels]}}, {unknown family -> count}).
    File keys are stored both as the given relative path and as the basename (robust matching).
    """
    with open(meta_path) as f:
        meta = json.load(f)
    rows = meta.get("rows", meta if isinstance(meta, list) else [])
    table: Dict[str, Dict[int, List[str]]] = {}
    unknown: Dict[str, int] = {}
    for row in rows:
        fkey = row.get("file") or row.get("path")
        if not fkey:
            continue
        lines: Dict[int, List[str]] = {}
        for e in row.get("lines", []) or []:
            n = e.get("anomaly_line_number")
            if n is None:
                continue
            try:
                labs = parse_families(e.get("family") or e.get("micro_transforms"))
            except KeyError as err:
                unknown[str(err.args[0])] = unknown.get(str(err.args[0]), 0) + 1
                continue
            lines.setdefault(int(n), [])
            for lab in labs:
                if lab not in lines[int(n)]:
                    lines[int(n)].append(lab)
        table[fkey] = lines
    # basenames repeat across batches, so only add a basename key when it is unique
    names: Dict[str, list] = {}
    for k in list(table):
        names.setdefault(Path(k).name, []).append(k)
    for name, keys in names.items():
        if len(keys) == 1 and name not in table:
            table[name] = table[keys[0]]
    return table, unknown


def lookup(table: dict, root: Path, path: Path) -> Optional[Dict[int, List[str]]]:
    """Find a file's annotations: try paths relative to root, raw_data/, preprocessed_data/, then basename."""
    keys = []
    for base in (root, root / "raw_data", root / "preprocessed_data"):
        try:
            keys.append(path.relative_to(base).as_posix())
        except ValueError:
            pass
    keys.append(path.name)
    for key in keys:
        if key in table:
            return table[key]
    return None


def group_split(key: str, ratios=(0.7, 0.1, 0.2), seed: int = 0) -> str:
    h = int(hashlib.md5(f"{seed}:{key}".encode()).hexdigest(), 16) % 10_000 / 10_000
    if h < ratios[0]:
        return "train"
    if h < ratios[0] + ratios[1]:
        return "val"
    return "test"


# ----------------------------------------------------------------------------- windows
def make_windows(lines: List[Tuple[int, str]], anoms: Dict[int, List[str]], W: int, stride: int,
                 meta: dict) -> List[dict]:
    """Slice one file into windows of W lines with full line-level ground truth."""
    out = []
    if not lines:
        return out
    starts = list(range(0, max(1, len(lines) - W + 1), stride))
    if starts[-1] + W < len(lines):
        starts.append(len(lines) - W)
    for s in starts:
        chunk = lines[s:s + W]
        roles, anomaly_lines = [], {}
        for j, (ln, _) in enumerate(chunk):
            labs = anoms.get(ln, [])
            roles.append("anomaly:" + ",".join(labs) if labs else "normal")
            for lab in labs:
                anomaly_lines.setdefault(lab, []).append(j)
        faults = [f for f in FAULT_TYPES if f in anomaly_lines]
        primary = min(faults, key=lambda f: anomaly_lines[f][0]) if faults else "NORMAL"
        out.append({
            **meta,
            "id": f"{meta['file']}#{chunk[0][0]}",
            "start_line": chunk[0][0],
            "lines": [l for _, l in chunk],
            "line_numbers": [n for n, _ in chunk],
            "roles": roles,
            "anomaly": int(bool(faults)),
            "faults": faults,
            "primary_fault": primary,
            "anomaly_lines": anomaly_lines,
            "root_cause_lines": {f: v[0] for f, v in anomaly_lines.items()},   # first anomalous line per family
        })
    return out


def iter_clean_files(root: Path, exclude: Iterable[str]):
    for p in sorted((root / "raw_data" / "logs").glob("*/*.log")):
        if not any(x in p.name for x in exclude) and p.stat().st_size > 0:
            yield p


def iter_anomalous_files(root: Path, exclude: Iterable[str]):
    for p in sorted((root / "raw_data" / "anomalous_logs").glob("*/*/*.log")):
        if not any(x in p.name for x in exclude) and p.stat().st_size > 0:
            yield p


def iter_defect_files(root: Path):
    yield from sorted((root / "preprocessed_data" / "defect_data").glob("*/*.log"))


def iter_spec_texts(root: Path, max_docs: int = 0):
    n = 0
    for fp in sorted((root / "raw_data" / "spec_3gpp").glob("*.json")):
        with open(fp) as f:
            items = json.load(f)
        for it in items if isinstance(items, list) else []:
            text = it.get("content") if isinstance(it, dict) else None
            if text:
                yield text
                n += 1
                if max_docs and n >= max_docs:
                    return
