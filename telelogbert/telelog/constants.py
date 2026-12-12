"""Project-wide constants (label space, separators, display names)."""

# Janus (Kulkarni & Fahmy, POMACS 2026) injects anomalies into Open5GS 5G-Core logs.
# Each anomalous line carries one or more "families" in raw_data/anomalous_logs/metadata.json.
# These become our multi-label fault categories.
FAULT_TYPES = [
    "LEVEL_FLIP",           # severity inconsistent with the message (INFO <-> ERROR/WARNING)
    "TIMESTAMP_SKEW",       # timestamp out of order / shifted by days
    "RANGE_FUZZ",           # numeric field outside its valid range
    "IDENTIFIER_CONFLICT",  # identifiers (IMSI, UUID, IP, TEID ...) inconsistent with the context
]
# raw family string in metadata -> label. Unknown families raise a clear error in 01_prepare_janus.py.
FAMILY_TO_LABEL = {f.lower(): f for f in FAULT_TYPES}

# Multi-class formulation: index 0 = NORMAL, i+1 = FAULT_TYPES[i]
MC_CLASSES = ["NORMAL"] + FAULT_TYPES

# Open5GS network functions present in Janus
NETWORK_FUNCTIONS = ["amf", "ausf", "bsf", "nrf", "nssf", "pcf", "scp", "smf", "udm", "udr", "upf"]

# Separator inserted between log lines when a window is turned into one text.
LINE_SEP = " <EOL> "

MODEL_DISPLAY = {
    "tfidf": "TF-IDF + LR",
    "bilstm": "BiLSTM-Attention",
    "bert": "BERT",
    "roberta": "RoBERTa",
}
INIT_DISPLAY = {"na": "", "none": "random-init", "generic": "generic", "domain": "domain-adapted"}


def display_name(model: str, init: str) -> str:
    """Human readable system name used in tables/plots."""
    base = MODEL_DISPLAY.get(model, model)
    if init == "domain" and model in ("bert", "roberta"):
        return "TeleLog" + base          # TeleLogBERT / TeleLogRoBERTa
    if init in ("none", "generic"):
        return f"{base} ({INIT_DISPLAY[init]})"
    return base
