# RumorGNN Mini Project

This project prepares Twitter15/Twitter16 rumor data and builds phase-2 graph data objects for RumorGNN-style experiments.

## Project scripts

- `download_dataset.py`: downloads and copies required dataset files into `data/`.
- `preprocess.py`: joins split files with graph neighbors and builds user vocabulary.
- `build_phase2_data.py`: encodes tweet text with BERT and builds PyG `Data` objects.
- `inspect_phase2_data.py`: inspects saved `.pt` graph data and exports previews.

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Typical workflow

1. Download dataset files:

   ```bash
   python download_dataset.py
   ```

2. Run phase-1 preprocessing:

   ```bash
   python preprocess.py
   ```

3. Build phase-2 graph tensors:

   ```bash
   python build_phase2_data.py
   ```

4. Inspect generated tensors (optional):

   ```bash
   python inspect_phase2_data.py --pt-file processed/twitter15_train.pt --samples 2
   ```

## Notes

- Large dataset and generated files are ignored via `.gitignore`.
- Use Python 3.10+ for best compatibility.