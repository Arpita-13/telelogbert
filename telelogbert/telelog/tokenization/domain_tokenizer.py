"""
Domain vocabulary extension for any HuggingFace tokenizer (BERT WordPiece or RoBERTa BPE).

Generic tokenizers shatter 5G-Core terms ('PDUSessionResourceSetupRequest' -> 8+ pieces).
We add (a) the typed placeholders produced by param_mapper and (b) Open5GS / 3GPP terms
as whole tokens. New embeddings are initialised with the MEAN of the sub-word
embeddings they replace (better than random; cf. exBERT / AdaptaBERT).
"""
from __future__ import annotations

from typing import List

from ..constants import NETWORK_FUNCTIONS
from ..parsing.param_mapper import MAX_IDS

PLACEHOLDERS = (
    ["<EOL>", "<NOTS>", "<NOMOD>", "<NOLVL>", "<NOSRC>", "<TS>",
     "<DT_START>", "<DT_NEG>", "<DT_ZERO>", "<DT_MS>", "<DT_SEC>", "<DT_MIN>", "<DT_HOUR_PLUS>",
     "<NUM>", "<NUM_NEG>", "<NUM_0>", "<NUM_S>", "<NUM_M>", "<NUM_L>", "<NUM_XL>", "<BLK>",
     "<IMSI>", "<UUID>", "<IP>", "<HEX>"]
    + [f"<{n}_{i}>" for n in ("IMSI", "UUID", "IP", "HEX") for i in list(range(1, MAX_IDS + 1)) + ["X"]]
    + [f"<NF_{nf.upper()}>" for nf in NETWORK_FUNCTIONS + ["other"]]
)

TELECOM_TERMS = [
    "Open5GS", "AMF", "SMF", "UPF", "AUSF", "UDM", "UDR", "PCF", "NRF", "NSSF", "BSF", "SCP", "gNB", "gNB-N2",
    "NGAP", "NAS", "PFCP", "GTP-U", "SBI", "SCTP", "GMM", "IMSI", "SUPI", "SUCI", "GUTI", "TEID", "SEID",
    "PDR", "FAR", "QER", "URR", "DNN", "S-NSSAI", "PDU", "InitialUEMessage", "InitialContextSetupRequest",
    "PDUSessionResourceSetupRequest", "PDUSessionResourceSetupResponse", "PDUSessionResourceReleaseCommand",
    "UEContextReleaseCommand", "UEContextReleaseComplete", "Registration", "Deregistration",
    "ServiceRequest", "Paging", "Heartbeat", "sm-contexts", "nsmf-pdusession", "namf-comm",
    "nudm-sdm", "nudm-uecm", "nausf-auth", "npcf-smpolicycontrol", "nnrf-nfm", "nnrf-disc",
    "ogs_sbi_client_handler", "ngap-handler.c", "gmm-sm.c", "amf-sm.c", "nsmf-handler.c", "nf-sm.c",
    "WARNING", "ERROR", "INFO",
]


def _is_lowercasing(tokenizer) -> bool:
    return not any(ch.isupper() for ch in "".join(tokenizer.tokenize("PRACH XYZ")))


def _is_byte_level(tokenizer) -> bool:
    return any(t.startswith("Ġ") for t in tokenizer.tokenize("a b"))


def domain_token_list(tokenizer, use_terms: bool = True) -> List[str]:
    lower = _is_lowercasing(tokenizer)
    toks = PLACEHOLDERS + (TELECOM_TERMS if use_terms else [])
    toks = [t.lower() if lower else t for t in toks]
    vocab = tokenizer.get_vocab()
    seen, out = set(), []
    for t in toks:
        if t not in vocab and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def add_domain_tokens(tokenizer, model=None, use_terms: bool = True) -> int:
    """Add domain tokens to `tokenizer` and (optionally) resize + mean-init `model` embeddings."""
    from tokenizers import AddedToken

    new = domain_token_list(tokenizer, use_terms)
    if not new:
        return 0
    old_pieces = {t: tokenizer(t, add_special_tokens=False)["input_ids"] for t in new}
    byte_level = _is_byte_level(tokenizer)
    added = []
    for t in new:
        is_placeholder = t.startswith("<") and t.endswith(">")
        added.append(AddedToken(t, lstrip=byte_level, rstrip=False,
                                single_word=not is_placeholder, normalized=True))
    n = tokenizer.add_tokens(added)
    if model is not None and n:
        import torch
        model.resize_token_embeddings(len(tokenizer))
        emb = model.get_input_embeddings().weight
        with torch.no_grad():
            for t in new:
                nid = tokenizer.convert_tokens_to_ids(t)
                pieces = [p for p in old_pieces[t] if p < emb.shape[0]]
                if pieces and nid is not None and nid >= 0:
                    emb[nid] = emb[pieces].mean(0)
    return n
