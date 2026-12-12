"""Torch datasets / collate shared by BiLSTM, BERT and RoBERTa."""
from __future__ import annotations

from typing import Callable, List

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def encode_transformer(tokenizer, texts: List[str], max_len: int):
    """Tokenise once without truncation (to measure truncation), then truncate keeping the final special token."""
    enc = tokenizer(texts, add_special_tokens=True, truncation=False)["input_ids"]
    lengths = np.array([len(x) for x in enc])
    ids = [x if len(x) <= max_len else x[: max_len - 1] + [x[-1]] for x in enc]
    stats = {"mean_len": float(lengths.mean()), "p95_len": float(np.percentile(lengths, 95)),
             "truncated_frac": float((lengths > max_len).mean())}
    return ids, stats


class WindowDataset(Dataset):
    def __init__(self, input_ids: List[List[int]], y_anom, y_faults, y_primary):
        self.input_ids = input_ids
        self.y_anom = np.asarray(y_anom)
        self.y_faults = np.asarray(y_faults)
        self.y_primary = np.asarray(y_primary)

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, i):
        return {"input_ids": self.input_ids[i], "y_anom": self.y_anom[i],
                "y_faults": self.y_faults[i], "y_primary": self.y_primary[i]}


def make_collate(pad_id: int) -> Callable:
    def collate(batch):
        T = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), T), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), T), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"], dtype=torch.long)
            mask[i, :n] = 1
        return {
            "input_ids": ids,
            "attention_mask": mask,
            "y_anom": torch.tensor(np.array([b["y_anom"] for b in batch]), dtype=torch.float),
            "y_faults": torch.tensor(np.array([b["y_faults"] for b in batch]), dtype=torch.float),
            "y_primary": torch.tensor(np.array([b["y_primary"] for b in batch]), dtype=torch.long),
        }
    return collate


def make_loader(ds: Dataset, batch_size: int, pad_id: int, shuffle: bool, num_workers: int = 0, seed: int = 0):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=make_collate(pad_id),
                      num_workers=num_workers, generator=g if shuffle else None)
