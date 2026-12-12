"""
Step 3: domain-adaptive MLM pretraining (architecture block 3) for BERT *and* RoBERTa.

    python scripts/03_pretrain_mlm.py --model bert      -> outputs/pretrained/bert_domain     (TeleLogBERT)
    python scripts/03_pretrain_mlm.py --model roberta   -> outputs/pretrained/roberta_domain  (TeleLogRoBERTa)

Corpus (labels never used):
  * Janus train-split Open5GS log windows, mapped exactly like fine-tuning inputs
  * optional 3GPP specification text shipped with Janus (raw_data/spec_3gpp)  -> pretrain.use_specs
  * optional LogHub HDFS/BGL/Thunderbird                                      -> pretrain.use_loghub
Reports held-out Janus-log perplexity of the generic checkpoint vs. the domain-adapted
one (evidence for research gap #2).
"""
import argparse
import math
import random

import _bootstrap  # noqa: F401
import torch
from torch.utils.data import Dataset
from transformers import (AutoModelForMaskedLM, AutoTokenizer, DataCollatorForLanguageModeling, Trainer,
                          TrainingArguments)

from telelog.data.dataset import join_lines
from telelog.data.janus import iter_spec_texts
from telelog.data.loghub import iter_contents
from telelog.models.transformer import domain_checkpoint_dir
from telelog.parsing.param_mapper import map_generic_line, map_window
from telelog.tokenization.domain_tokenizer import add_domain_tokens
from telelog.utils import PROJECT_ROOT, read_jsonl, add_common_args, get_logger, get_paths, load_config, save_json, set_seed


class ChunkDataset(Dataset):
    def __init__(self, enc):
        self.enc = enc

    def __len__(self):
        return len(self.enc)

    def __getitem__(self, i):
        return {"input_ids": self.enc[i]}


def chunk(lines, n):
    return [join_lines(lines[i:i + n]) for i in range(0, len(lines), n) if lines[i:i + n]]


if __name__ == "__main__":
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--model", required=True, help="key under models: in the config (bert / roberta)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    P, pc = get_paths(cfg), cfg["pretrain"]
    bucket = cfg["parsing"]["bucket_numbers"]
    log = get_logger()
    set_seed(args.seed)

    # ---------------- corpus
    raw = read_jsonl(P["pretrain"] / "janus_pretrain.jsonl")
    chunks_log = [join_lines(map_window(c["lines"], c["nf"], cfg["parsing"])) for c in raw]
    random.Random(args.seed).shuffle(chunks_log)
    n_eval = max(1, int(len(chunks_log) * pc["eval_fraction"]))
    eval_chunks, train_chunks = chunks_log[:n_eval], chunks_log[n_eval:]
    if pc.get("use_specs", True):
        root = PROJECT_ROOT / cfg["janus"]["root"]
        n0 = len(train_chunks)
        for text in iter_spec_texts(root, pc.get("max_spec_docs", 0)):
            words = text.split()
            step = pc.get("spec_words_per_chunk", 256)
            train_chunks += [" ".join(words[i:i + step]) for i in range(0, len(words), step)]
        log.info(f"3GPP spec chunks: {len(train_chunks) - n0}")
    if pc.get("use_loghub", True):
        for fp in sorted(P["loghub"].glob("*.log")):
            lh = [map_generic_line(c, bucket) for c in iter_contents(fp)]
            train_chunks += chunk(lh, cfg["janus"]["window_lines"])
            log.info(f"LogHub {fp.name}: {len(lh)} lines")
    random.Random(args.seed).shuffle(train_chunks)
    log.info(f"train chunks={len(train_chunks)}  eval chunks (Janus logs only)={len(eval_chunks)}")

    # ---------------- model + domain vocabulary
    hf = cfg["models"][args.model]["hf_name"]
    tok = AutoTokenizer.from_pretrained(hf, use_fast=True)
    model = AutoModelForMaskedLM.from_pretrained(hf)
    n_new = add_domain_tokens(tok, model)
    log.info(f"{hf}: added {n_new} domain tokens -> vocab {len(tok)}")
    sample = eval_chunks[0][:300]
    log.info(f"tokenisation sample: {tok.tokenize(sample)[:40]}")

    def encode(texts):
        return tok(texts, truncation=True, max_length=pc["max_len"])["input_ids"]

    train_ds, eval_ds = ChunkDataset(encode(train_chunks)), ChunkDataset(encode(eval_chunks))
    collator = DataCollatorForLanguageModeling(tok, mlm=True, mlm_probability=pc["mlm_probability"])

    bs = pc["batch_size"]
    steps = pc["max_steps"] if pc["max_steps"] > 0 else math.ceil(len(train_ds) / bs) * pc["epochs"]
    targs = TrainingArguments(
        output_dir=str(P["outputs"] / "mlm_tmp" / args.model),
        per_device_train_batch_size=bs, per_device_eval_batch_size=bs,
        num_train_epochs=pc["epochs"], max_steps=pc["max_steps"],
        learning_rate=float(pc["lr"]), weight_decay=pc["weight_decay"],
        warmup_steps=int(pc["warmup_ratio"] * steps),
        logging_steps=50, save_strategy="no", report_to="none",
        fp16=torch.cuda.is_available(), seed=args.seed, dataloader_num_workers=0,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=eval_ds, data_collator=collator)

    set_seed(0)
    before = trainer.evaluate()["eval_loss"]
    log.info(f"Janus held-out MLM loss BEFORE domain pretraining: {before:.4f} (ppl {math.exp(before):.2f})")
    trainer.train()
    set_seed(0)
    after = trainer.evaluate()["eval_loss"]
    log.info(f"Janus held-out MLM loss AFTER  domain pretraining: {after:.4f} (ppl {math.exp(after):.2f})")

    out = domain_checkpoint_dir(P, args.model)
    trainer.save_model(str(out))
    tok.save_pretrained(out)
    save_json(out / "pretrain_report.json", {
        "base_model": hf, "added_tokens": n_new, "train_chunks": len(train_chunks), "eval_chunks": len(eval_chunks),
        "steps": steps, "eval_loss_generic": before, "eval_loss_domain": after,
        "ppl_generic": math.exp(before), "ppl_domain": math.exp(after),
    })
    log.info(f"saved -> {out}")
