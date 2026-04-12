import json
import sys
import argparse
from pathlib import Path

import torch
from torch_geometric.data import Data
from transformers import BertModel, BertTokenizer

from preprocess import DATA_DIR, PROCESSED_DIR, load_and_join

PROJECT_ROOT = Path(__file__).resolve().parent

BERT_MODEL_NAME = "bert-base-uncased"
MAX_TOKENS = 128
PREVIEW_SAMPLES = 2
PREVIEW_VALUES = 10

_TOKENIZER = None
_BERT_MODEL = None


def _get_bert_components():
    """Lazily load tokenizer/model once and keep model in eval mode."""
    global _TOKENIZER, _BERT_MODEL
    if _TOKENIZER is None:
        _TOKENIZER = BertTokenizer.from_pretrained(BERT_MODEL_NAME)
    if _BERT_MODEL is None:
        _BERT_MODEL = BertModel.from_pretrained(BERT_MODEL_NAME)
        _BERT_MODEL.eval()
    return _TOKENIZER, _BERT_MODEL


def bert_encode(text):
    """Encode text and return [CLS] embedding with shape [768]."""
    tokenizer, bert_model = _get_bert_components()
    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_TOKENS,
        padding="max_length",
    )
    with torch.no_grad():
        out = bert_model(**encoded)
    return out.last_hidden_state[:, 0, :].squeeze(0)


def build_data_object(sample, vocab):
    """Build one PyG Data object from one joined sample."""
    neighbors = sample["neighbors"]

    tweet_vec = bert_encode(sample["text"])
    user_ids = torch.tensor(
        [vocab.get(uid, 0) for uid in neighbors.keys()],
        dtype=torch.long,
    )

    edge_src = []
    edge_dst = []
    edge_w = []

    for local_idx, (_, weight) in enumerate(neighbors.items(), start=1):
        edge_src.append(0)
        edge_dst.append(local_idx)
        edge_w.append(1.0)

        edge_src.append(local_idx)
        edge_dst.append(0)
        edge_w.append(float(weight))

    if not neighbors:
        edge_src = [0]
        edge_dst = [0]
        edge_w = [1.0]

    edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
    edge_attr = torch.tensor(edge_w, dtype=torch.float).unsqueeze(1)

    return Data(
        tweet_vec=tweet_vec,
        user_ids=user_ids,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=torch.tensor([sample["label"]], dtype=torch.long),
    )


def _validate_data_object_structure(data_obj, sample_index, split_name):
    """Fail fast if graph structure is malformed before writing .pt files."""
    if data_obj.tweet_vec.dim() != 1 or data_obj.tweet_vec.shape[0] != 768:
        raise ValueError(
            f"Invalid tweet_vec shape at {split_name}[{sample_index}]: "
            f"{tuple(data_obj.tweet_vec.shape)}"
        )

    if data_obj.edge_index.shape[0] != 2:
        raise ValueError(
            f"Invalid edge_index shape at {split_name}[{sample_index}]: "
            f"{tuple(data_obj.edge_index.shape)}"
        )

    if data_obj.edge_attr.dim() != 2 or data_obj.edge_attr.shape[1] != 1:
        raise ValueError(
            f"Invalid edge_attr shape at {split_name}[{sample_index}]: "
            f"{tuple(data_obj.edge_attr.shape)}"
        )

    edge_count = data_obj.edge_index.shape[1]
    if data_obj.edge_attr.shape[0] != edge_count:
        raise ValueError(
            f"edge_attr rows must match edge count at {split_name}[{sample_index}]"
        )

    user_count = int(data_obj.user_ids.shape[0])
    if user_count == 0:
        if edge_count != 1:
            raise ValueError(
                f"Expected exactly one self-loop edge for empty graph at "
                f"{split_name}[{sample_index}], got {edge_count}"
            )
        src = int(data_obj.edge_index[0, 0].item())
        dst = int(data_obj.edge_index[1, 0].item())
        weight = float(data_obj.edge_attr[0, 0].item())
        if not (src == 0 and dst == 0 and weight == 1.0):
            raise ValueError(
                f"Invalid self-loop fallback at {split_name}[{sample_index}]"
            )
        return

    expected_edges = 2 * user_count
    if edge_count != expected_edges:
        raise ValueError(
            f"Expected {expected_edges} edges at {split_name}[{sample_index}], "
            f"got {edge_count}"
        )

    edge_index = data_obj.edge_index.detach().cpu()
    edge_attr = data_obj.edge_attr.detach().cpu().view(-1)

    tweet_to_user = 0
    user_to_tweet = 0
    for i in range(edge_count):
        src = int(edge_index[0, i].item())
        dst = int(edge_index[1, i].item())
        w = float(edge_attr[i].item())

        if src == 0 and dst != 0:
            tweet_to_user += 1
            if w != 1.0:
                raise ValueError(
                    f"tweet->user edge must have weight 1.0 at {split_name}[{sample_index}]"
                )
        elif src != 0 and dst == 0:
            user_to_tweet += 1
        else:
            raise ValueError(
                f"Unexpected edge direction ({src}->{dst}) at {split_name}[{sample_index}]"
            )

    if tweet_to_user != user_count or user_to_tweet != user_count:
        raise ValueError(
            f"Bidirectional counts mismatch at {split_name}[{sample_index}]: "
            f"tweet->user={tweet_to_user}, user->tweet={user_to_tweet}, users={user_count}"
        )


def _load_vocab(vocab_path):
    if not vocab_path.exists():
        raise FileNotFoundError(
            f"Missing vocab file at {vocab_path}. Run preprocess.py (Phase 1) first."
        )
    with vocab_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _print_shape_check(data_list, dataset_name, split_name):
    if not data_list:
        print(f"No data objects built for {dataset_name}.{split_name}.")
        return

    d = data_list[0]
    print(f"Shape check for {dataset_name}.{split_name} (first sample):")
    print(f"  d.tweet_vec.shape: {tuple(d.tweet_vec.shape)}")
    print(f"  d.user_ids.shape:  {tuple(d.user_ids.shape)}")
    print(f"  d.edge_index.shape:{tuple(d.edge_index.shape)}")
    print(f"  d.edge_attr.shape: {tuple(d.edge_attr.shape)}")
    print(f"  d.y:               {d.y}")


def _tensor_preview(tensor, max_values=10):
    flat = tensor.detach().cpu().view(-1).tolist()
    return flat[:max_values]


def _edge_triplets_preview(data_obj, max_edges=10):
    edge_index = data_obj.edge_index.detach().cpu()
    edge_attr = data_obj.edge_attr.detach().cpu().view(-1)

    triplets = []
    edge_count = min(edge_index.shape[1], max_edges)
    for i in range(edge_count):
        src = int(edge_index[0, i].item())
        dst = int(edge_index[1, i].item())
        w = float(edge_attr[i].item())
        triplets.append([src, dst, w])
    return triplets


def _edge_direction_counts(data_obj):
    edge_index = data_obj.edge_index.detach().cpu()
    tweet_to_user = 0
    user_to_tweet = 0
    other = 0

    for i in range(edge_index.shape[1]):
        src = int(edge_index[0, i].item())
        dst = int(edge_index[1, i].item())
        if src == 0 and dst != 0:
            tweet_to_user += 1
        elif src != 0 and dst == 0:
            user_to_tweet += 1
        else:
            other += 1

    return {
        "tweet_to_user": tweet_to_user,
        "user_to_tweet": user_to_tweet,
        "other": other,
    }


def _build_preview_record(data_obj, idx, max_values=10):
    edge_index = data_obj.edge_index.detach().cpu()
    edge_pairs_head = []
    for i in range(min(edge_index.shape[1], max_values)):
        edge_pairs_head.append([
            int(edge_index[0, i].item()),
            int(edge_index[1, i].item()),
        ])

    return {
        "sample_index": idx,
        "y": data_obj.y.detach().cpu().tolist(),
        "tweet_vec_shape": list(data_obj.tweet_vec.shape),
        "tweet_vec_head": _tensor_preview(data_obj.tweet_vec, max_values=max_values),
        "user_ids_shape": list(data_obj.user_ids.shape),
        "user_ids_head": _tensor_preview(data_obj.user_ids, max_values=max_values),
        "edge_index_shape": list(data_obj.edge_index.shape),
        "edge_index_head": _tensor_preview(data_obj.edge_index, max_values=max_values),
        "edge_pairs_head": edge_pairs_head,
        "edge_attr_shape": list(data_obj.edge_attr.shape),
        "edge_attr_head": _tensor_preview(data_obj.edge_attr, max_values=max_values),
        "edge_triplets_head": _edge_triplets_preview(data_obj, max_edges=max_values),
        "edge_direction_counts": _edge_direction_counts(data_obj),
    }


def _save_preview_json(data_list, dataset_name, split_name, max_samples=2, max_values=10):
    preview_records = []
    for idx, data_obj in enumerate(data_list[:max_samples]):
        preview_records.append(_build_preview_record(data_obj, idx, max_values=max_values))

    preview_path = PROCESSED_DIR / f"{dataset_name}_{split_name}_preview.json"
    with preview_path.open("w", encoding="utf-8") as handle:
        json.dump(preview_records, handle, indent=2)
    print(f"Saved preview json: {preview_path}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["twitter15", "twitter16"],
        choices=["twitter15", "twitter16"],
        help="Which datasets to process.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "dev", "test"],
        choices=["train", "dev", "test"],
        help="Which splits to process.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    vocab_path = PROCESSED_DIR / "user_vocab.json"
    vocab = _load_vocab(vocab_path)

    graph_files = {
        "twitter15": DATA_DIR / "twitter15_graph.txt",
        "twitter16": DATA_DIR / "twitter16_graph.txt",
    }

    for dataset_name in args.datasets:
        graph_path = graph_files[dataset_name]
        for split in args.splits:
            split_path = DATA_DIR / f"{dataset_name}.{split}"
            samples = load_and_join(split_path, graph_path)

            data_list = [build_data_object(sample, vocab) for sample in samples]

            for idx, data_obj in enumerate(data_list):
                _validate_data_object_structure(
                    data_obj,
                    sample_index=idx,
                    split_name=f"{dataset_name}.{split}",
                )

            out_path = PROCESSED_DIR / f"{dataset_name}_{split}.pt"
            torch.save(data_list, out_path)
            print(f"Saved {len(data_list)} graphs to {out_path}")

            _save_preview_json(
                data_list,
                dataset_name,
                split,
                max_samples=PREVIEW_SAMPLES,
                max_values=PREVIEW_VALUES,
            )

            _print_shape_check(data_list, dataset_name, split)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
