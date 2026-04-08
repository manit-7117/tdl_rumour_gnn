import argparse
import json
import sys
from pathlib import Path

import torch

from preprocess import PROCESSED_DIR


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


def _sample_summary(data_obj, idx, max_values=10):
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


def inspect_pt_file(pt_path, samples=2, max_values=10, output_json=None):
    if not pt_path.exists():
        raise FileNotFoundError(f"PT file not found: {pt_path}")

    # This file is generated locally by build_phase2_data.py and stores PyG Data objects.
    data_list = torch.load(pt_path, weights_only=False)
    if not isinstance(data_list, list):
        raise TypeError(f"Expected list from torch.load, got {type(data_list)}")

    print(f"Loaded {len(data_list)} Data objects from {pt_path}")

    summaries = []
    for idx, data_obj in enumerate(data_list[:samples]):
        summary = _sample_summary(data_obj, idx, max_values=max_values)
        summaries.append(summary)
        print(json.dumps(summary, indent=2))

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with output_json.open("w", encoding="utf-8") as handle:
            json.dump(summaries, handle, indent=2)
        print(f"Wrote inspection preview to {output_json}")


def main():
    parser = argparse.ArgumentParser(
        description="Inspect PyG Data objects stored in a .pt file."
    )
    parser.add_argument(
        "--pt-file",
        default=str(PROCESSED_DIR / "twitter15_train.pt"),
        help="Path to .pt file containing list[Data]",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=2,
        help="Number of samples to print",
    )
    parser.add_argument(
        "--max-values",
        type=int,
        default=10,
        help="Max flattened tensor values to show per field",
    )
    parser.add_argument(
        "--output-json",
        default="",
        help="Optional path to save printed summaries as JSON",
    )

    args = parser.parse_args()

    output_json = Path(args.output_json) if args.output_json else None
    inspect_pt_file(
        pt_path=Path(args.pt_file),
        samples=args.samples,
        max_values=args.max_values,
        output_json=output_json,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
