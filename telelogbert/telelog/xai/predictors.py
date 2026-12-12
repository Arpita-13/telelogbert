"""
Uniform prediction interface over every trained system so XAI is model-agnostic.

    predictor.predict_lines(list_of_windows) -> {"anom": (N,), "fault": (N,K)}
    predictor.class_prob(list_of_windows, k) -> (N,)   probability of fault class k
A "window" is a list of mapped log lines; text is built with dataset.join_lines.
"""
from __future__ import annotations

import bisect
from pathlib import Path
from typing import List

import numpy as np

from ..constants import FAULT_TYPES
from ..data.dataset import join_lines, join_lines_with_spans
from ..utils import load_json


class BasePredictor:
    kind = "base"
    formulation = "multilabel"
    batch_size = 32

    def predict_texts(self, texts: List[str]) -> dict:
        raise NotImplementedError

    def predict_lines(self, windows: List[List[str]]) -> dict:
        texts = [join_lines(w) for w in windows]
        outs = [self.predict_texts(texts[i:i + self.batch_size]) for i in range(0, len(texts), self.batch_size)]
        return {"anom": np.concatenate([o["anom"] for o in outs]),
                "fault": np.concatenate([o["fault"] for o in outs])}

    def class_prob(self, windows: List[List[str]], k: int) -> np.ndarray:
        return self.predict_lines(windows)["fault"][:, k]


# ----------------------------------------------------------------------------- torch models
class _TorchPredictor(BasePredictor):
    def __init__(self, model, device, formulation, max_len):
        self.model, self.device, self.formulation, self.max_len = model, device, formulation, max_len

    def _forward_ids(self, ids_list: List[List[int]], pad_id: int, output_attentions=False):
        import torch
        T = max(len(x) for x in ids_list)
        ids = torch.full((len(ids_list), T), pad_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, x in enumerate(ids_list):
            ids[i, :len(x)] = torch.tensor(x)
            mask[i, :len(x)] = 1
        return self.model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device),
                          output_attentions=output_attentions), ids, mask

    def _probs(self, out) -> dict:
        import torch
        anom = torch.sigmoid(out["anomaly_logits"]).float().cpu().numpy()
        if self.formulation == "multilabel":
            fault = torch.sigmoid(out["fault_logits"]).float().cpu().numpy()
        else:
            fault = torch.softmax(out["fault_logits"].float(), -1).cpu().numpy()[:, 1:]
        return {"anom": anom, "fault": fault}

    def target_index(self, k: int) -> int:
        return k if self.formulation == "multilabel" else k + 1


class TransformerPredictor(_TorchPredictor):
    kind = "transformer"

    def __init__(self, model, tokenizer, device, formulation, max_len):
        super().__init__(model, device, formulation, max_len)
        self.tok = tokenizer

    def _ids(self, texts):
        enc = self.tok(texts, truncation=True, max_length=self.max_len)["input_ids"]
        return enc

    def predict_texts(self, texts):
        import torch
        with torch.no_grad():
            out, _, _ = self._forward_ids(self._ids(texts), self.tok.pad_token_id)
        return self._probs(out)

    def encode_with_line_map(self, lines: List[str]):
        """input ids + token->line index (-1 for special/separator tokens)."""
        text, spans = join_lines_with_spans(lines)
        enc = self.tok(text, truncation=True, max_length=self.max_len,
                       return_offsets_mapping=True, return_special_tokens_mask=True)
        starts = [s for s, _ in spans]
        tok2line = []
        for (s, e), sp in zip(enc["offset_mapping"], enc["special_tokens_mask"]):
            if sp or e <= s:
                tok2line.append(-1)
                continue
            pos = e - 1
            j = bisect.bisect_right(starts, pos) - 1
            tok2line.append(j if j >= 0 and spans[j][0] <= pos < spans[j][1] else -1)
        return enc["input_ids"], tok2line, enc["special_tokens_mask"]


class BiLSTMPredictor(_TorchPredictor):
    kind = "bilstm"

    def __init__(self, model, vocab, device, formulation, max_len):
        super().__init__(model, device, formulation, max_len)
        self.vocab = vocab

    def predict_texts(self, texts):
        import torch
        with torch.no_grad():
            out, _, _ = self._forward_ids([self.vocab.encode(t, self.max_len) for t in texts], 0)
        return self._probs(out)

    def encode_with_line_map(self, lines: List[str]):
        text, spans = join_lines_with_spans(lines)
        ids, offs = self.vocab.encode_with_offsets(text, self.max_len)
        starts = [s for s, _ in spans]
        tok2line = []
        for s, e in offs:
            pos = e - 1
            j = bisect.bisect_right(starts, pos) - 1
            tok2line.append(j if e > s and j >= 0 and spans[j][0] <= pos < spans[j][1] else -1)
        return ids, tok2line, [0] * len(ids)


class TfidfPredictor(BasePredictor):
    kind = "tfidf"

    def __init__(self, clf, formulation):
        self.clf, self.formulation = clf, formulation

    def predict_texts(self, texts):
        p = self.clf.predict_proba(texts)
        return {"anom": p["anom"], "fault": p["fault"]}


# ----------------------------------------------------------------------------- loader
def load_predictor(run_dir, device=None) -> BasePredictor:
    run_dir = Path(run_dir)
    rc = load_json(run_dir / "run_config.json")
    K = len(FAULT_TYPES)
    n_out = K if rc["formulation"] == "multilabel" else K + 1
    if rc["model_type"] == "tfidf":
        import joblib
        return TfidfPredictor(joblib.load(run_dir / "tfidf.joblib"), rc["formulation"])
    import torch
    from ..utils import get_device
    device = device or get_device()
    if rc["model_type"] == "bilstm":
        from ..models.bilstm import BiLSTMAttn, Vocab
        vocab = Vocab.load(run_dir / "vocab.json")
        h = rc["bilstm"]
        model = BiLSTMAttn(len(vocab), n_out, h["emb_dim"], h["hidden"], h["layers"], h["dropout"])
        model.load_state_dict(torch.load(run_dir / "model.pt", map_location=device))
        return BiLSTMPredictor(model.to(device).eval(), vocab, device, rc["formulation"], rc["max_len"])
    from ..models.transformer import load_transformer
    tok, model = load_transformer(run_dir, n_out, device)
    return TransformerPredictor(model, tok, device, rc["formulation"], rc["max_len"])
