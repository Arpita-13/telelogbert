#!/usr/bin/env bash
# Full pipeline: Janus download -> windows -> parsing -> MLM -> all experiments -> XAI -> case study -> tables.
#   bash scripts/run_all.sh                         # full run (configs/default.yaml)
#   CONFIG=configs/smoke.yaml SEEDS="42" bash scripts/run_all.sh   # quick CPU check
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG=${CONFIG:-configs/default.yaml}
SEEDS=${SEEDS:-"13 42 2024"}
MODELS=${MODELS:-"bert roberta"}
PY=${PY:-python}
OUT=$($PY -c "from telelog.utils import load_config; print(load_config('$CONFIG')['paths']['output_dir'])")
RUNS="$OUT/runs"
S1=$(echo $SEEDS | awk '{print $1}')

echo "== 0/1/2: Janus data =="
$PY scripts/00_download_janus.py  --config $CONFIG
$PY scripts/01_prepare_janus.py   --config $CONFIG
$PY scripts/02_parse_logs.py      --config $CONFIG

echo "== 3: domain-adaptive MLM pretraining =="
for m in $MODELS; do $PY scripts/03_pretrain_mlm.py --config $CONFIG --model $m; done

for s in $SEEDS; do
  echo "== seed $s: Exp 1 baselines =="
  $PY scripts/04_train.py --config $CONFIG --model tfidf  --formulation multilabel --seed $s
  $PY scripts/04_train.py --config $CONFIG --model bilstm --formulation multilabel --seed $s
  for m in $MODELS; do
    echo "== seed $s: $m  (Exp 1 + Exp 2: none / generic / domain) =="
    for init in none generic domain; do
      $PY scripts/04_train.py --config $CONFIG --model $m --init $init --formulation multilabel --seed $s
    done
    echo "== seed $s: $m  (Exp 3: multi-class) =="
    $PY scripts/04_train.py --config $CONFIG --model $m --init domain --formulation multiclass --seed $s
  done
done

echo "== Optional tokenizer ablation (first seed) =="
for m in $MODELS; do
  $PY scripts/04_train.py --config $CONFIG --model $m --init generic --no-domain-tokens --seed $S1
done

echo "== Exp 4: XAI (first seed) =="
XRUNS=""
for m in $MODELS; do XRUNS="$XRUNS $RUNS/${m}_domain_multilabel_s$S1"; done
$PY scripts/06_xai.py --config $CONFIG --runs $XRUNS $RUNS/bilstm_na_multilabel_s$S1

echo "== Exp 5: case study =="
$PY scripts/07_case_study.py --config $CONFIG --runs $XRUNS $RUNS/tfidf_na_multilabel_s$S1

echo "== tables, significance, figures =="
$PY scripts/05_compare.py --config $CONFIG
