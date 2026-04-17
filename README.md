# RumorGNN Mini Project (Twitter15_16 Only)

This repository is focused on the Twitter15/Twitter16 rumor detection pipeline.

## Twitter-focused project layout

```text
checkpoint/
  best_twitter15_full.pt
  best_twitter15_noedge.pt
  best_twitter16_full.pt
  best_twitter16_noedge.pt

data/
  twitter15_16/
    twitter15.train
    twitter15.dev
    twitter15.test
    twitter15_graph.txt
    twitter16.train
    twitter16.dev
    twitter16.test
    twitter16_graph.txt

twitter processing/
  download_dataset.py
  preprocess.py
  build_phase2_data.py
  inspect_phase2_data.py

processed/
  twitter15_16/
    twitter15_train.pt
    twitter15_dev.pt
    twitter15_test.pt
    twitter16_train.pt
    twitter16_dev.pt
    twitter16_test.pt
    user_vocab.json

models/
  twitter/
    model.py
    train.py
    evaluate.py
    sanity_predict.py
    explain.py
```

## Setup

Create and activate your virtual environment, then install dependencies:

```bash
pip install -r requirements.txt
```

## Data preparation (Twitter15_16)

Run from project root:

```bash
python "twitter processing/download_dataset.py"
python "twitter processing/preprocess.py"
python "twitter processing/build_phase2_data.py"
python "twitter processing/inspect_phase2_data.py" --pt-file "processed/twitter15_16/twitter15_train.pt" --samples 2
```

Optional processing scope controls:

```bash
python "twitter processing/build_phase2_data.py" --datasets twitter15 twitter16 --splits train dev test
```

## Training

Run from `models/twitter`:

```bash
cd "models/twitter"
python train.py --dataset twitter15 --epochs 100 --log-every 5
python train.py --dataset twitter16 --epochs 100 --no-edge-weights
```

## Baseline + full-model evaluation

Run from `models/twitter`:

```bash
cd "models/twitter"
python evaluate.py --datasets twitter15 twitter16 --epochs 100 --log-every 10
```

Optional detailed reports:

```bash
python evaluate.py --datasets twitter15 twitter16 --report
```

## Sanity prediction checks

Run from `models/twitter`:

```bash
cd "models/twitter"
python sanity_predict.py --dataset twitter16 --split test --num-samples 8 --variant auto
```

## Explanation / attention demo

Run from `models/twitter`:

```bash
cd "models/twitter"
python explain.py --dataset twitter15 --split test --demo-index 42 --checkpoint "checkpoint/best_twitter15_full.pt"
```