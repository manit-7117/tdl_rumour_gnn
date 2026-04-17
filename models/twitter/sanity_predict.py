import argparse
import json
import random
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

from model import RumorGNN


LABEL_NAMES = ["true", "false", "unverified", "non-rumor"]
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["twitter15", "twitter16"], default="twitter16")
    parser.add_argument("--split", choices=["train", "dev", "test"], default="test")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--indices", nargs="*", type=int, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--variant", choices=["auto", "full", "noedge"], default="auto")
    return parser.parse_args()


def resolve_processed_file(filename: str) -> Path:
    candidates = [
        PROJECT_ROOT / "processed" / filename,
        PROJECT_ROOT / "processed" / "twitter15_16" / filename,
    ]
    for path in candidates:
        if path.exists():
            return path
    joined = "\n".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Could not find {filename}. Checked:\n{joined}")


def resolve_checkpoint(dataset: str, checkpoint_override: str | None) -> Path:
    if checkpoint_override:
        path = Path(checkpoint_override)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        return path

    candidates = [
        PROJECT_ROOT / "checkpoint" / f"best_{dataset}_full.pt",
        PROJECT_ROOT / "checkpoint" / f"best_{dataset}_noedge.pt",
        PROJECT_ROOT / "checkpoint" / "best.pt",
    ]
    for path in candidates:
        if path.exists():
            return path

    joined = "\n".join(str(p) for p in candidates)
    raise FileNotFoundError(f"No checkpoint found. Tried:\n{joined}")


def pick_indices(total_size: int, requested_indices, num_samples: int, seed: int):
    if requested_indices:
        valid = [idx for idx in requested_indices if 0 <= idx < total_size]
        if not valid:
            raise ValueError("Provided --indices are out of range.")
        return valid

    k = min(num_samples, total_size)
    rng = random.Random(seed)
    return sorted(rng.sample(range(total_size), k))


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocab_path = resolve_processed_file("user_vocab.json")
    with vocab_path.open("r", encoding="utf-8") as handle:
        vocab = json.load(handle)

    split_path = resolve_processed_file(f"{args.dataset}_{args.split}.pt")
    data_list = torch.load(split_path, weights_only=False)
    for data in data_list:
        data.num_nodes = 1 + int(data.user_ids.numel())

    indices = pick_indices(len(data_list), args.indices, args.num_samples, args.seed)
    subset = [data_list[i] for i in indices]

    ckpt_path = resolve_checkpoint(args.dataset, args.checkpoint)
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    ckpt_variant = checkpoint.get("variant", "full")
    variant = ckpt_variant if args.variant == "auto" else args.variant

    model = RumorGNN(num_users=len(vocab)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    loader = DataLoader(subset, batch_size=1, shuffle=False)
    correct = 0

    print(f"Checkpoint: {ckpt_path}")
    print(f"Dataset/split: {args.dataset}/{args.split}")
    print(f"Variant used: {variant}")
    print(f"Inspecting {len(indices)} samples: {indices}\n")

    with torch.no_grad():
        for i, (sample_idx, batch) in enumerate(zip(indices, loader), 1):
            batch = batch.to(device)

            if variant == "noedge":
                batch.edge_attr = torch.ones_like(batch.edge_attr)

            logits = model(batch)
            probs = torch.softmax(logits, dim=1)[0].detach().cpu()

            pred = int(torch.argmax(probs).item())
            true = int(batch.y.view(-1)[0].item())
            conf = float(probs[pred].item())
            correct += int(pred == true)

            prob_text = ", ".join(
                f"{LABEL_NAMES[j]}={float(probs[j]):.3f}" for j in range(len(LABEL_NAMES))
            )

            verdict = "OK" if pred == true else "WRONG"
            print(
                f"[{i}] sample={sample_idx} true={LABEL_NAMES[true]} "
                f"pred={LABEL_NAMES[pred]} conf={conf:.3f} {verdict}"
            )
            print(f"    probs: {prob_text}")

    acc = correct / max(len(indices), 1)
    print(f"\nSampled accuracy: {correct}/{len(indices)} = {acc:.3f}")


if __name__ == "__main__":
    main()