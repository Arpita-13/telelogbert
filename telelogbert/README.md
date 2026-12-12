# TeleLogBERT vs TeleLogRoBERTa on the Janus 5G-Core log dataset

**Domain-adapted language models for explainable anomaly detection and root-cause localisation in 5G network logs**

This is the code for the whole M.Tech project. It covers: the Janus dataset, log parsing, domain-adaptive pretraining, BERT **and RoBERTa** classifiers, baselines, five experiments, XAI evaluation, significance tests, and the figures and tables for the thesis.

**Dataset:** Janus. Cite: U. Kulkarni and S. Fahmy, *"Janus: A Dual-Mask Attention Transformer for Log-based Anomaly Detection in Cellular Networks"*, Proc. ACM Meas. Anal. Comput. Syst. 10(1), Art. 14, 2026, doi:10.1145/3788096.
Data: https://huggingface.co/datasets/umakantk/janusdata · Code: https://github.com/UmakantKulkarni/Janus
(No licence is stated on the dataset card. Cite the paper, and ask the authors before redistributing the data.)

---

## 1. The Janus dataset and how it is used

Janus contains **Open5GS 5G-Core logs**: AMF, SMF, UPF, AUSF, UDM, UDR, PCF, NRF, NSSF, BSF and SCP, grouped by call flow (UE deregistration, PDU session release, service request).

| Janus folder | Used for |
|---|---|
| `raw_data/logs/<call-flow>/*.log` | clean logs → normal windows |
| `raw_data/anomalous_logs/<nf>/batch_*/*.log` + `metadata.json` | logs with injected anomalies. **Every anomalous line is annotated** with its line number and anomaly family |
| `preprocessed_data/defect_data/` | **real defects** reproduced from Open5GS GitHub issues → out-of-distribution (OOD) test set |
| `raw_data/spec_3gpp/*.json` | 3GPP specification text → extra domain-adaptive pretraining corpus |

**One sample is a window** of 16 consecutive lines from one NF log (stride 8). Each window gets:
- `anomaly`: 1 if any annotated anomalous line falls inside the window
- `faults` (multi-label): the anomaly families on those lines. These are **LEVEL_FLIP, TIMESTAMP_SKEW, RANGE_FUZZ, IDENTIFIER_CONFLICT**. A single line can carry two families, which is why multi-label matters (Experiment 3).
- `anomaly_lines`: the indices of the annotated lines in the window. This is the ground truth for root-cause line localisation (Experiment 4).

**Splits** are made by group: anomalous files by `<nf>/<batch>`, clean files by `<call-flow>/<nf>`. No file appears in two splits. Normal windows are downsampled in **train only**; val and test keep the natural class balance.

**OOD test (`test_ood`)** = the real GitHub-issue defects plus an equal number of normal test windows. Defects only have file-level labels, so this set measures **anomaly detection** (F1 and AUC on "real defects"), not family classification.

---

## 2. Second model: RoBERTa (why it was chosen)

At the viva, the faculty asked for a second model next to BERT, compared on the same dataset. This framework uses **RoBERTa** and runs it through **exactly the same pipeline**.

| | BERT | RoBERTa |
|---|---|---|
| Tokeniser | WordPiece 30k, uncased | Byte-level BPE 50k, cased |
| Pretraining objective | MLM + Next-Sentence Prediction, static masking | MLM only, dynamic masking |
| Pretraining data | 16 GB | 160 GB |
| Size (base) | 110M | 125M |

Why this is a good comparison for 5G-Core logs:
1. **Tokenisation is the main variable.** Open5GS logs mix case-sensitive identifiers (`PDUSessionResourceSetupRequest`, `ogs_sbi_client_handler`, `/nsmf-pdusession/v1/sm-contexts`). BERT lowercases and splits into WordPiece units. RoBERTa keeps case, uses byte-level BPE and never produces `[UNK]`.
2. **Pretraining objective.** RoBERTa dropped NSP. Here we test whether that still matters after domain-adaptive MLM.
3. **Fair comparison.** Only the encoder changes. Heads, loss, optimiser, schedule, data, seeds and XAI stay the same.
4. Both models get the same domain adaptation (MLM on Janus logs and 3GPP text, plus a domain vocabulary). This gives two proposed models: **TeleLogBERT** and **TeleLogRoBERTa**.

To swap in a different second model (DeBERTa-v3, ELECTRA …), change one line in the config: `models.roberta.hf_name`.

---

## 3. Architecture → code

| Architecture block (Sec 3.5) | Code |
|---|---|
| Janus 5G logs → labelled windows | `telelog/data/janus.py`, `scripts/00_download_janus.py`, `scripts/01_prepare_janus.py` |
| 1. Log parsing (Drain) + template extraction | `telelog/parsing/drain.py`, `scripts/02_parse_logs.py` |
| 2. Tokenisation + protocol-parameter mapping | `telelog/parsing/param_mapper.py`, `telelog/tokenization/domain_tokenizer.py` |
| 3. Domain-adaptive MLM pretraining | `scripts/03_pretrain_mlm.py` |
| 4. Multi-label head (+ anomaly head) | `telelog/models/transformer.py`, `telelog/training/trainer.py` |
| 5. XAI: attention, rollout, IG, LIME, SHAP → evidence chains | `telelog/xai/*`, `scripts/06_xai.py` |
| Baselines | `telelog/models/tfidf.py`, `telelog/models/bilstm.py` |
| Metrics + significance | `telelog/evaluation/metrics.py`, `telelog/evaluation/stats.py` |

### The protocol-parameter mapping (a contribution you can claim)
```
raw    : 07/14 01:52:25.965: [gmm] INFO: [imsi-208930000000777] Registration complete (../src/amf/gmm-sm.c:2288)
mapped : <NF_AMF> <DT_HOUR_PLUS> [gmm] INFO [<IMSI_2>] Registration complete @gmm-sm.c
```
Generic log preprocessing replaces every timestamp, ID and number with one wildcard. That erases exactly the evidence the Janus anomaly families depend on. This mapper keeps it instead:

| Janus family | What a generic parser loses | What this mapper keeps |
|---|---|---|
| TIMESTAMP_SKEW | time order | time-delta tokens to the previous line: `<DT_NEG>`, `<DT_MS>` … `<DT_HOUR_PLUS>` |
| IDENTIFIER_CONFLICT | whether the same ID repeats | window-local canonical IDs: first IMSI is `<IMSI_1>`, a different one is `<IMSI_2>` |
| RANGE_FUZZ | size of values | magnitude buckets: `<NUM_S>`, `<NUM_M>`, `<NUM_L>`, `<NUM_XL>`, `<NUM_NEG>` |
| LEVEL_FLIP | (nothing) | severity kept verbatim, plus the source file (`@gmm-sm.c`) |

You can switch each one off for an ablation: `parsing.time_deltas`, `parsing.canonical_ids`, `parsing.bucket_numbers` (see §6).

---

## 4. Setup and running

Use Python 3.10–3.12. A GPU (Colab or Kaggle) is recommended for the full run.
```bash
pip install -r requirements.txt
```
Full pipeline (download → all experiments → tables):
```bash
bash scripts/run_all.sh
```
Quick check on a laptop CPU (uses 40 anomalous files and tiny models; numbers are meaningless):
```bash
CONFIG=configs/smoke.yaml SEEDS="42" bash scripts/run_all.sh
```
Step by step:
```bash
python scripts/00_download_janus.py      # only the folders listed in janus.download_folders
python scripts/01_prepare_janus.py       # windows + labels + group splits + real-defect OOD set
python scripts/02_parse_logs.py          # mapping + Drain templates
python scripts/03_pretrain_mlm.py --model bert       # -> outputs/pretrained/bert_domain     (TeleLogBERT)
python scripts/03_pretrain_mlm.py --model roberta    # -> outputs/pretrained/roberta_domain  (TeleLogRoBERTa)
python scripts/04_train.py --model roberta --init domain --seed 42
python scripts/06_xai.py --runs outputs/runs/bert_domain_multilabel_s42 outputs/runs/roberta_domain_multilabel_s42
python scripts/07_case_study.py --runs outputs/runs/bert_domain_multilabel_s42 outputs/runs/roberta_domain_multilabel_s42
python scripts/05_compare.py
```
You can override any config value from the command line, e.g. `--set finetune.epochs=2 janus.window_lines=12`.

If `01_prepare_janus.py` reports **unknown anomaly families**, the metadata contains more families than the four listed above. Add them to `FAULT_TYPES` in `telelog/constants.py`, or set `janus.ignore_unknown_families=true`.

---

## 5. Experiments (Sec 3.7)

| # | Experiment | Runs (`04_train.py`) | Output |
|---|---|---|---|
| 1 | Baseline comparison | `tfidf`, `bilstm`, `bert/roberta --init generic`, `--init domain` | `summary.md` Exp 1, `exp1_scores.png`, `exp1_roc.png` |
| 2 | Pretraining ablation | `--init none / generic / domain` for both models | ΔF1 table, `exp2_ablation.png` |
| 3 | Multi-label vs multi-class | `--formulation multiclass` | macro-F1 on all, single-family and multi-family windows |
| ★ | **BERT vs RoBERTa** | paired runs, same seeds | bootstrap CI, McNemar, seed t-test, per-class F1 plot |
| 4 | XAI evaluation | `06_xai.py` | Top-1/Top-3/MRR localisation of annotated anomalous lines, comprehensiveness, sufficiency, cost, human-eval form |
| 5 | Case studies | `07_case_study.py` | one window per anomaly family + one real GitHub-issue defect, with evidence chains |
| + | Generalisation | every run is scored on `test_ood` | "Defect F1 / AUC" columns |
| + | Tokeniser ablation | `--no-domain-tokens` | Tokeniser ablation table |

**Metrics (Sec 3.8)**
- Anomaly: F1, AUC-ROC, PR-AUC
- Families: macro/micro-F1, per-class P/R/F1/AUC, subset accuracy, Hamming loss, Top-1/Top-3
- Root cause: Top-1/Top-3/MRR rank of the annotated anomalous line
- XAI: ERASER comprehensiveness and sufficiency, plus blinded human evaluation (`08_score_human_eval.py`, Cohen's κ)
- Efficiency: parameter count, training time, ms per window

---

## 6. Mapping ablation (recommended extra experiment)

Run the whole pipeline with one mapping feature switched off. Write it to separate folders so it doesn't overwrite your main results:
```bash
python scripts/02_parse_logs.py --set parsing.canonical_ids=false paths.data_dir=data_noids
```
```bash
python scripts/04_train.py --model roberta --init domain --set paths.data_dir=data_noids paths.output_dir=outputs_noids
```
(Copy `data/raw` to `data_noids/raw` first.) The expected effect is a drop in IDENTIFIER_CONFLICT F1. Do the same with `time_deltas=false` (TIMESTAMP_SKEW) and `bucket_numbers=false` (RANGE_FUZZ). The per-class F1 columns in `all_runs.csv` show the effect.

---

## 7. Compute estimate (default config, one T4 GPU)

| Step | Time |
|---|---|
| Janus download (selected folders) | a few minutes |
| MLM pretraining, per model (logs + 3GPP text) | ~30–60 min (`pretrain.max_spec_docs` limits the spec text) |
| One BERT/RoBERTa fine-tuning run | ~10–20 min |
| All runs (2 models × 4 settings × 3 seeds + baselines) | ~6–8 h |

On a small GPU, use `configs/lite.yaml` (DistilBERT vs DistilRoBERTa).

---

## 8. Things to say honestly in the thesis

- **Janus is 5G Core (Open5GS), not RAN (gNodeB).** Update the problem statement accordingly. The original "RAR timeout → PRACH failure" case study is a RAN procedure and is not in Janus. It is replaced by per-family case studies and a real GitHub-issue defect.
- Janus anomalies in `anomalous_logs` are **injected** (four mutation families). Only `defect_data` is real. That is why the real-defect OOD results are the strongest evidence of generalisation.
- The anomalous files are mutated copies of the same clean pod logs, so normal content repeats across splits. Group splitting prevents the same file appearing in two splits, but the dataset itself contains this repetition. Mention it.
- Attention and rollout are class-agnostic. IG, LIME and SHAP are class-specific. Compare them on faithfulness, not only on how plausible they look.
- Report mean ± std over seeds. With 3 seeds the t-test has low power, so the paired bootstrap on the test set is the main evidence.
