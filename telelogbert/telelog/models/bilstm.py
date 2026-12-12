"""BiLSTM + additive attention baseline (DeepLog / LogRobust style), same heads as the transformers."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

TOKEN_RE = re.compile(r"<[A-Za-z_]+>|[A-Za-z0-9][A-Za-z0-9\-_.\[\]]*|[^\sA-Za-z0-9]")


class Vocab:
    PAD, UNK = "<pad>", "<unk>"

    def __init__(self, itos: List[str]):
        self.itos = itos
        self.stoi = {t: i for i, t in enumerate(itos)}

    @classmethod
    def build(cls, texts: List[str], min_freq: int = 1, max_size: int = 30000) -> "Vocab":
        c = Counter(t for s in texts for t in TOKEN_RE.findall(s))
        itos = [cls.PAD, cls.UNK] + [t for t, n in c.most_common(max_size) if n >= min_freq]
        return cls(itos)

    def encode(self, text: str, max_len: int) -> List[int]:
        ids = [self.stoi.get(t, 1) for t in TOKEN_RE.findall(text)][:max_len]
        return ids or [1]

    def encode_with_offsets(self, text: str, max_len: int) -> Tuple[List[int], List[Tuple[int, int]]]:
        ids, offs = [], []
        for m in TOKEN_RE.finditer(text):
            if len(ids) >= max_len:
                break
            ids.append(self.stoi.get(m.group(0), 1))
            offs.append((m.start(), m.end()))
        if not ids:
            return [1], [(0, 0)]
        return ids, offs

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.itos))

    @classmethod
    def load(cls, path: Path) -> "Vocab":
        return cls(json.loads(Path(path).read_text()))

    def __len__(self):
        return len(self.itos)


class BiLSTMAttn(nn.Module):
    def __init__(self, vocab_size: int, n_fault_outputs: int, emb_dim: int = 128, hidden: int = 128,
                 layers: int = 1, dropout: float = 0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden, layers, batch_first=True, bidirectional=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.att = nn.Linear(2 * hidden, 1)
        self.drop = nn.Dropout(dropout)
        self.anomaly_head = nn.Linear(2 * hidden, 1)
        self.fault_head = nn.Linear(2 * hidden, n_fault_outputs)

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, output_attentions=False):
        x = self.emb(input_ids) if inputs_embeds is None else inputs_embeds
        lengths = attention_mask.sum(1).clamp(min=1).cpu()
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        scores = self.att(torch.tanh(out)).squeeze(-1).masked_fill(attention_mask == 0, -1e9)
        a = torch.softmax(scores, dim=-1)
        h = self.drop((a.unsqueeze(-1) * out).sum(1))
        return {
            "anomaly_logits": self.anomaly_head(h).squeeze(-1),
            "fault_logits": self.fault_head(h),
            "attentions": a if output_attentions else None,   # (B, T) attention-pooling weights
        }

    def input_embeddings(self) -> nn.Module:
        return self.emb
