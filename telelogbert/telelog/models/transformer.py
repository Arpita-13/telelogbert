"""
Transformer encoder (BERT or RoBERTa) + two task heads.

    [CLS]/<s> representation
        |-- anomaly head : 1 logit              (BCE)        -> anomaly detection
        |-- fault head   : K logits (multilabel, BCE)        -> fault categories
                           K+1 logits (multiclass, CE; 0=NORMAL)

The same class is used for BERT and RoBERTa: the encoder is chosen by
`models.<key>.hf_name` in the config, which is exactly what makes the
BERT-vs-RoBERTa comparison fair (same data, head, loss, schedule, seeds).

init modes (Experiment 2 ablation):
    none    : architecture only, random weights                 (no pretraining)
    generic : public checkpoint (bert-base-uncased / roberta-base)
    domain  : generic + continued MLM on 5G/LogHub corpus        (TeleLogBERT / TeleLogRoBERTa)
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from ..tokenization.domain_tokenizer import add_domain_tokens


def domain_checkpoint_dir(paths: dict, model_key: str) -> Path:
    return Path(paths["pretrained"]) / f"{model_key}_domain"


def build_tokenizer_and_encoder(cfg: dict, paths: dict, model_key: str, init: str,
                                use_domain_tokens: bool = True):
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    hf_name = cfg["models"][model_key]["hf_name"]
    if init == "domain":
        src = domain_checkpoint_dir(paths, model_key)
        if not src.exists():
            raise FileNotFoundError(f"{src} not found - run scripts/03_pretrain_mlm.py --model {model_key} first")
        tok = AutoTokenizer.from_pretrained(src, use_fast=True)
        enc = AutoModel.from_pretrained(src, attn_implementation="eager")
        return tok, enc

    tok = AutoTokenizer.from_pretrained(hf_name, use_fast=True)
    if init == "generic":
        enc = AutoModel.from_pretrained(hf_name, attn_implementation="eager")
    elif init == "none":
        conf = AutoConfig.from_pretrained(hf_name)
        enc = AutoModel.from_config(conf, attn_implementation="eager")
    else:
        raise ValueError(init)
    if use_domain_tokens:
        add_domain_tokens(tok, enc)
    return tok, enc


class LogClassifier(nn.Module):
    def __init__(self, encoder: nn.Module, n_fault_outputs: int, dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        h = encoder.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.anomaly_head = nn.Linear(h, 1)
        self.fault_head = nn.Linear(h, n_fault_outputs)

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, output_attentions=False):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                           inputs_embeds=inputs_embeds, output_attentions=output_attentions)
        h = self.drop(out.last_hidden_state[:, 0])
        return {
            "anomaly_logits": self.anomaly_head(h).squeeze(-1),
            "fault_logits": self.fault_head(h),
            "attentions": out.attentions if output_attentions else None,
        }

    def input_embeddings(self) -> nn.Module:
        return self.encoder.get_input_embeddings()


def save_transformer(run_dir: Path, model: LogClassifier, tokenizer) -> None:
    run_dir = Path(run_dir)
    tokenizer.save_pretrained(run_dir / "tokenizer")
    model.encoder.config.save_pretrained(run_dir / "encoder_config")
    torch.save(model.state_dict(), run_dir / "model.pt")


def load_transformer(run_dir: Path, n_fault_outputs: int, device="cpu"):
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    run_dir = Path(run_dir)
    tok = AutoTokenizer.from_pretrained(run_dir / "tokenizer", use_fast=True)
    conf = AutoConfig.from_pretrained(run_dir / "encoder_config")
    enc = AutoModel.from_config(conf, attn_implementation="eager")
    if enc.get_input_embeddings().weight.shape[0] != len(tok):
        enc.resize_token_embeddings(len(tok))
    model = LogClassifier(enc, n_fault_outputs)
    state = torch.load(run_dir / "model.pt", map_location=device)
    model.load_state_dict(state)
    return tok, model.to(device).eval()
