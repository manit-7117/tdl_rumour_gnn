import json
from pathlib import Path
from urllib.error import HTTPError

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.datasets import UPFD


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "processed" / "fakenewsnet"
UPFD_ROOT = PROJECT_ROOT / "data" / "UPFD"
REQUIRED_RAW_FILES = [
    "node_graph_id.npy",
    "graph_labels.npy",
    "A.txt",
    "train_idx.npy",
    "val_idx.npy",
    "test_idx.npy",
    "new_bert_feature.npz",
]
PREVIEW_SAMPLES = 3
TWEET_VEC_HEAD_VALUES = 32
SPLITS = ("train", "val", "test")


def _missing_raw_files(dataset_name):
    raw_dir = UPFD_ROOT / dataset_name / "raw"
    missing = [name for name in REQUIRED_RAW_FILES if not (raw_dir / name).exists()]
    return raw_dir, missing


def _dataset_output_dir(dataset_name):
    out_dir = PROCESSED_DIR / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _split_index_path(dataset_name: str, split_name: str) -> Path:
    return UPFD_ROOT / dataset_name / "raw" / f"{split_name}_idx.npy"


def _load_split_indices(dataset_name: str, split_name: str) -> np.ndarray:
    path = _split_index_path(dataset_name, split_name)
    if not path.exists():
        raise FileNotFoundError(f"Missing split index file: {path}")
    return np.load(path)


def _load_upfd_split(dataset_name, split_name, missing_raw, raw_dir):
    try:
        return UPFD(
            root=str(UPFD_ROOT),
            name=dataset_name,
            feature="bert",
            split=split_name,
        )
    except HTTPError as exc:
        if exc.code == 404:
            missing_text = "\n".join(f"  - {raw_dir / name}" for name in missing_raw)
            if not missing_text:
                missing_text = "  - No missing raw files detected in preflight."
            raise RuntimeError(
                "UPFD download failed with HTTP 404 from PyG's Google Drive URL. "
                "This is usually an upstream link issue in the installed torch_geometric "
                "version, not a bug in this script.\n"
                "Manual fix: place UPFD raw files under data/UPFD/<dataset>/raw.\n"
                "Expected files:\n"
                f"{missing_text}"
            ) from exc
        raise


def _build_global_user_vocab(dataset_name, split_datasets, split_indices):
    mapping = {}

    for split_name in SPLITS:
        dataset = split_datasets[split_name]
        idx = split_indices[split_name]
        if len(dataset) != len(idx):
            raise ValueError(
                f"{dataset_name}/{split_name}: split index count ({len(idx)}) does not match "
                f"dataset size ({len(dataset)})."
            )

        for sample_i, data in enumerate(dataset):
            graph_id = int(idx[sample_i])
            num_users = max(int(data.num_nodes) - 1, 0)

            for local_user_idx in range(1, num_users + 1):
                key = f"{graph_id}:{local_user_idx}"
                if key not in mapping:
                    mapping[key] = len(mapping) + 1

    out_dir = _dataset_output_dir(dataset_name)
    vocab_path = out_dir / f"{dataset_name}_user_vocab.json"
    payload = {
        "dataset": dataset_name,
        "format": "graph_id:local_user_index",
        "vocab_size": len(mapping),
        "mapping": mapping,
    }
    with vocab_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    print(f"Saved global user vocab: {vocab_path} (size={len(mapping)})")
    return mapping


def _convert_split(dataset_name, split_name, dataset, split_idx, user_vocab):
    processed_graphs = []

    if len(dataset) != len(split_idx):
        raise ValueError(
            f"{dataset_name}/{split_name}: split index count ({len(split_idx)}) does not match "
            f"dataset size ({len(dataset)})."
        )

    for sample_i, data in enumerate(dataset):
        graph_id = int(split_idx[sample_i])
        num_nodes = int(data.num_nodes)
        tweet_vec = data.x[0]

        if num_nodes == 1:
            user_ids = torch.empty(0, dtype=torch.long)
            edge_index = torch.tensor([[0], [0]], dtype=torch.long)
            edge_attr = torch.tensor([[1.0]], dtype=torch.float)
        else:
            remapped_user_ids = []
            for local_user_idx in range(1, num_nodes):
                key = f"{graph_id}:{local_user_idx}"
                if key not in user_vocab:
                    raise KeyError(f"Missing global user id for key '{key}'")
                remapped_user_ids.append(user_vocab[key])
            user_ids = torch.tensor(remapped_user_ids, dtype=torch.long)

            degrees = torch.bincount(data.edge_index[0], minlength=num_nodes)
            user_degrees = degrees[1:]

            max_degree = user_degrees.max().float()
            if max_degree.item() == 0:
                max_degree = torch.tensor(1.0)

            interaction_intensity = user_degrees.float() / max_degree

            edge_pairs = []
            edge_attrs = []
            for user_node in range(1, num_nodes):
                edge_pairs.append([0, user_node])
                edge_attrs.append([1.0])

                reverse_weight = float(interaction_intensity[user_node - 1].item())
                edge_pairs.append([user_node, 0])
                edge_attrs.append([reverse_weight])

            edge_index = torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attrs, dtype=torch.float)

        converted = Data(
            tweet_vec=tweet_vec,
            user_ids=user_ids,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=data.y,
            graph_id=torch.tensor([graph_id], dtype=torch.long),
        )
        processed_graphs.append(converted)

    output_dir = _dataset_output_dir(dataset_name)
    output_path = output_dir / f"{dataset_name}_{split_name}.pt"
    torch.save(processed_graphs, output_path)
    print(f"Saved {len(processed_graphs)} graphs to {output_path}")

    return processed_graphs


def _data_to_json_record(data_obj, sample_index):
    tweet_vec = data_obj.tweet_vec.detach().cpu().tolist()
    graph_id = None
    if hasattr(data_obj, "graph_id") and data_obj.graph_id is not None:
        graph_id = int(data_obj.graph_id.view(-1)[0].item())

    return {
        "sample_index": sample_index,
        "graph_id": graph_id,
        "tweet_vec_shape": list(data_obj.tweet_vec.shape),
        "tweet_vec": tweet_vec[:TWEET_VEC_HEAD_VALUES],
        "tweet_vec_head_values": TWEET_VEC_HEAD_VALUES,
        "user_ids_shape": list(data_obj.user_ids.shape),
        "user_ids": data_obj.user_ids.detach().cpu().tolist(),
        "edge_index_shape": list(data_obj.edge_index.shape),
        "edge_index": data_obj.edge_index.detach().cpu().tolist(),
        "edge_attr_shape": list(data_obj.edge_attr.shape),
        "edge_attr": data_obj.edge_attr.detach().cpu().tolist(),
        "y": data_obj.y.detach().cpu().tolist(),
    }


def save_json_exports(dataset_name, split_name, data_list):
    records = [_data_to_json_record(d, i) for i, d in enumerate(data_list)]
    output_dir = _dataset_output_dir(dataset_name)

    full_json_path = output_dir / f"{dataset_name}_{split_name}.json"
    with full_json_path.open("w", encoding="utf-8") as handle:
        json.dump(records, handle, indent=2)
    print(f"Saved full JSON export: {full_json_path}")

    preview_json_path = output_dir / f"{dataset_name}_{split_name}_preview.json"
    with preview_json_path.open("w", encoding="utf-8") as handle:
        json.dump(records[:PREVIEW_SAMPLES], handle, indent=2)
    print(f"Saved preview JSON export: {preview_json_path}")


def print_shape_check(dataset_name, split_name, data_list):
    """Print shape details for the first processed Data object in a split."""
    if not data_list:
        print(f"No samples in split '{split_name}'.")
        return

    first = data_list[0]
    print(f"\nShape check for {dataset_name}.{split_name} (first sample):")
    print(f"  tweet_vec: {tuple(first.tweet_vec.shape)}")
    print(f"  user_ids:  {tuple(first.user_ids.shape)}")
    print(f"  edge_index:{tuple(first.edge_index.shape)}")
    print(f"  edge_attr: {tuple(first.edge_attr.shape)}")


if __name__ == "__main__":
    for dataset_name in ["politifact", "gossipcop"]:
        print(f"\n=== Processing dataset: {dataset_name} ===")

        raw_dir, missing_raw = _missing_raw_files(dataset_name)
        if missing_raw:
            print("UPFD preflight: missing raw files for local load:")
            for name in missing_raw:
                print(f"  - {raw_dir / name}")
            print("PyG will attempt to download the missing UPFD data.")

        split_datasets = {}
        split_indices = {}
        for split_name in SPLITS:
            split_datasets[split_name] = _load_upfd_split(dataset_name, split_name, missing_raw, raw_dir)
            split_indices[split_name] = _load_split_indices(dataset_name, split_name)

        user_vocab = _build_global_user_vocab(dataset_name, split_datasets, split_indices)

        for split_name in SPLITS:
            split_graphs = _convert_split(
                dataset_name,
                split_name,
                split_datasets[split_name],
                split_indices[split_name],
                user_vocab,
            )
            save_json_exports(dataset_name, split_name, split_graphs)
            print_shape_check(dataset_name, split_name, split_graphs)