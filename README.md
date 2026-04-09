# RumorGNN Mini Project

This project now supports two separate preprocessing pipelines:

1. Twitter15/Twitter16 rumor dataset pipeline.
2. UPFD (FakeNewsNet-derived) pipeline using `torch_geometric.datasets.UPFD`.

## Current folder layout

### Data folders

- `data/twitter15_16/`: Twitter15/Twitter16 split files and graph files.
- `data/UPFD/`: UPFD raw and processed cache used by PyG.

### Processed output folders

- `processed/twitter15_16/`: joined Twitter JSON files, vocab, `.pt`, and preview JSON.
- `processed/fakenewsnet/politifact/`: UPFD politifact `.pt`, full JSON, preview JSON.
- `processed/fakenewsnet/gossipcop/`: UPFD gossipcop `.pt`, full JSON, preview JSON.

### Script folders

- `twitter processing/`
  - `download_dataset.py`
  - `preprocess.py`
  - `build_phase2_data.py`
  - `inspect_phase2_data.py`
- `fakenewsnet processing/`
  - `preprocess_upfd.py`

## Setup

1. Create and activate a virtual environment.
2. Install base dependencies:

```bash
pip install -r requirements.txt
```

3. Install SciPy (required by PyG UPFD processing):

```bash
pip install scipy
```

## Twitter15/16 workflow

Run from project root:

```bash
python "twitter processing/download_dataset.py"
python "twitter processing/preprocess.py"
python "twitter processing/build_phase2_data.py"
python "twitter processing/inspect_phase2_data.py" --pt-file "processed/twitter15_16/twitter15_train.pt" --samples 2
```

## UPFD workflow (politifact + gossipcop)

Run from project root:

```bash
python "fakenewsnet processing/preprocess_upfd.py"
```

This script:

1. Loads UPFD split data from `data/UPFD/<dataset>/raw`.
2. Converts tree graphs to your Star Graph format.
3. Saves `.pt` graph lists for training.
4. Saves full JSON and preview JSON for inspection.
5. Processes both datasets (`politifact`, `gossipcop`) across `train`, `val`, `test`.

## Notes

- `.gitignore` excludes large/generated folders: `data/`, `processed/`, and `upfd_data/`.
- If PyG download links fail, manually place UPFD raw files under `data/UPFD/<dataset>/raw`.