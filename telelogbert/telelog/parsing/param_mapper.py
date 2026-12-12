"""
Protocol-parameter mapping for Open5GS 5G-Core logs (architecture step 2, "Domain Tokenization").

Raw line:  07/10 01:52:26.169: [gmm] INFO: [imsi-208930000000003] Registration complete (../src/amf/gmm-sm.c:2288)
Mapped  :  <NF_AMF> <DT_MS> [gmm] INFO [<IMSI_1>] Registration complete @gmm-sm.c

Generic log preprocessing replaces every identifier/number/timestamp with one wildcard.
That would make Janus' anomaly families invisible:
  TIMESTAMP_SKEW      -> needs time ORDER        => window-relative time-delta tokens  (<DT_NEG>, <DT_HOUR_PLUS> ...)
  IDENTIFIER_CONFLICT -> needs id CO-REFERENCE    => window-local canonical ids (<IMSI_1>, <IMSI_2>, <UUID_1> ...)
  RANGE_FUZZ          -> needs value MAGNITUDE    => numeric magnitude buckets (<NUM_S>, <NUM_L>, <NUM_NEG> ...)
  LEVEL_FLIP          -> needs severity + message => severity kept verbatim, source file kept
Each choice can be switched off for an ablation (parsing.canonical_ids / bucket_numbers / time_deltas).
"""
from __future__ import annotations

import datetime as dt
import re
from typing import Dict, List, Optional

LINE_RE = re.compile(
    r"^(?P<ts>\d{2}/\d{2} \d{2}:\d{2}:\d{2}\.\d{3}):\s*"
    r"(?:\[(?P<mod>[A-Za-z0-9_\-]+)\]\s*)?"
    r"(?:(?P<level>DEBUG|INFO|WARNING|WARN|ERROR|FATAL|CRITICAL|TRACE):\s*)?"
    r"(?P<msg>.*?)"
    r"(?:\s*\((?P<src>[^()\s]+:\d+)\))?$"
)
LEVELS = {"DEBUG", "INFO", "WARNING", "WARN", "ERROR", "FATAL", "CRITICAL", "TRACE"}

ID_PATTERNS = [   # (name, regex) - applied in order, each distinct value gets <NAME_k> within a window
    ("IMSI", re.compile(r"\b(?:imsi|supi|suci)-[0-9a-fA-F\-]+")),
    ("UUID", re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")),
    ("IP", re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b")),
    ("HEX", re.compile(r"\b0x[0-9a-fA-F]+\b")),
]
NUM_RE = re.compile(r"(?<![\w.<{])-?\d+(?:\.\d+)?(?![\w.>}])")
MAX_IDS = 8


def parse_ts(ts: Optional[str]) -> Optional[dt.datetime]:
    if not ts:
        return None
    try:   # Open5GS omits the year; 2024 is a leap year so 02/29 parses
        return dt.datetime.strptime("2024/" + ts, "%Y/%m/%d %H:%M:%S.%f")
    except ValueError:
        return None


def parse_line(raw: str) -> dict:
    m = LINE_RE.match(raw)
    if not m:
        return {"ts": None, "mod": None, "level": None, "msg": raw, "src": None}
    d = m.groupdict()
    if d["level"] is None:   # e.g. "[sbi] ERROR something" without colon
        first = d["msg"].split(" ", 1)
        if first and first[0].rstrip(":") in LEVELS:
            d["level"] = first[0].rstrip(":")
            d["msg"] = first[1] if len(first) > 1 else ""
    return d


def delta_token(prev: Optional[dt.datetime], cur: Optional[dt.datetime]) -> str:
    if cur is None:
        return "<NOTS>"
    if prev is None:
        return "<DT_START>"
    s = (cur - prev).total_seconds()
    if s < 0:
        return "<DT_NEG>"
    if s == 0:
        return "<DT_ZERO>"
    if s < 1:
        return "<DT_MS>"
    if s < 60:
        return "<DT_SEC>"
    if s < 3600:
        return "<DT_MIN>"
    return "<DT_HOUR_PLUS>"


def num_bucket(tok: str, bucket: bool) -> str:
    if not bucket:
        return "<NUM>"
    v = float(tok)
    if v < 0:
        return "<NUM_NEG>"
    if v == 0:
        return "<NUM_0>"
    if v < 10:
        return "<NUM_S>"
    if v < 1000:
        return "<NUM_M>"
    if v < 1_000_000:
        return "<NUM_L>"
    return "<NUM_XL>"


class Canonicalizer:
    """Window-local identifier canonicalisation: same raw id -> same token, new id -> next index."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.maps: Dict[str, Dict[str, str]] = {}

    def __call__(self, msg: str) -> str:
        for name, rx in ID_PATTERNS:
            def rep(m, name=name):
                if not self.enabled:
                    return f"<{name}>"
                d = self.maps.setdefault(name, {})
                if m.group(0) not in d:
                    d[m.group(0)] = f"<{name}_{len(d) + 1}>" if len(d) < MAX_IDS else f"<{name}_X>"
                return d[m.group(0)]
            msg = rx.sub(rep, msg)
        return msg


def map_window(lines: List[str], nf: str, pcfg: Optional[dict] = None) -> List[str]:
    """Map the raw (ANSI-stripped) lines of ONE window. Context-dependent, so always map whole windows."""
    pcfg = pcfg or {}
    bucket = pcfg.get("bucket_numbers", True)
    deltas = pcfg.get("time_deltas", True)
    canon = Canonicalizer(pcfg.get("canonical_ids", True))
    nf_tok = f"<NF_{nf.upper()}>" if nf else "<NF_OTHER>"
    prev, out = None, []
    for raw in lines:
        p = parse_line(raw)
        ts = parse_ts(p["ts"])
        dtok = delta_token(prev, ts) if deltas else ("<TS>" if ts else "<NOTS>")
        if ts is not None:
            prev = ts
        msg = canon(p["msg"])
        msg = NUM_RE.sub(lambda m: num_bucket(m.group(0), bucket), msg)
        mod = f"[{p['mod']}]" if p["mod"] else "<NOMOD>"
        level = p["level"] or "<NOLVL>"
        src = "@" + p["src"].rsplit("/", 1)[-1].rsplit(":", 1)[0] if p["src"] else "<NOSRC>"
        out.append(re.sub(r"\s+", " ", f"{nf_tok} {dtok} {mod} {level} {msg} {src}").strip())
    return out


def map_generic_line(content: str, bucket_numbers: bool = True) -> str:
    """For optional LogHub corpora (HDFS/BGL/Thunderbird) used only in MLM pretraining."""
    msg = Canonicalizer(enabled=False)(content)
    msg = re.sub(r"\bblk_-?\d+\b", "<BLK>", msg)
    msg = NUM_RE.sub(lambda m: num_bucket(m.group(0), bucket_numbers), msg)
    return re.sub(r"\s+", " ", msg).strip()


def level_of(mapped_line: str) -> str:
    for tok in mapped_line.split()[:5]:
        if tok in LEVELS:
            return tok
    return "INFO"
