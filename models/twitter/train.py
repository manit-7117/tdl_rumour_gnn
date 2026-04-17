import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch_geometric.loader import DataLoader
from torch_scatter import scatter_softmax, scatter_sum

from model import RumorGNN


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoint"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--dataset", choices=["twitter15", "twitter16"], default="twitter15")
    parser.add_argument(
        "--no-edge-weights",
        action="store_true",
        help="Ignore edge_attr values and use 1.0 for all edges (often stronger on twitter16).",
    )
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


def load_split(filename: str):
    data_list = torch.load(resolve_processed_file(filename), weights_only=False)

    # Explicit num_nodes removes repetitive PyG collation warnings.
    for data in data_list:
        data.num_nodes = 1 + int(data.user_ids.numel())

    return data_list


def extract_labels(data_list):
    labels = []
    for data in data_list:
        labels.append(int(data.y.view(-1)[0].item()))
    return labels


class RumorGNNNoEdgeWeights(RumorGNN):
    def forward(self, data, return_attn: bool = False):
        edge_attr = torch.ones_like(data.edge_attr)

        tweet_vec = data.tweet_vec
        if tweet_vec.dim() == 1:
            tweet_vec = tweet_vec.view(-1, 768)

        u = self.user_proj(self.user_emb(data.user_ids))
        t = self.tweet_proj(tweet_vec)
        x = self._assemble_node_features(t, u, data)

        x = self._run_gnn(x, data.edge_index, edge_attr)

        raw = self.pool_attn(x)
        alpha = scatter_softmax(raw, data.batch, dim=0)
        g = scatter_sum(alpha * x, data.batch, dim=0)

        logits = self.classifier(g)
        if return_attn:
            return logits, alpha
        return logits


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    total_examples = 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)

        logits = model(batch)
        labels = batch.y.view(-1)

        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        bs = labels.shape[0]
        total_examples += bs
        total_loss += loss.item() * bs

    return total_loss / max(total_examples, 1)


def full_eval(model, loader, device):
    model.eval()
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch)
            preds = torch.argmax(logits, dim=1)

            all_labels.extend(batch.y.view(-1).detach().cpu().tolist())
            all_preds.extend(preds.detach().cpu().tolist())

    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return macro_f1, all_labels, all_preds


def make_progress_bar(current: int, total: int, width: int = 28) -> str:
    total = max(total, 1)
    filled = int(width * current / total)
    return "[" + ("=" * filled) + ("." * (width - filled)) + "]"


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocab_path = resolve_processed_file("user_vocab.json")
    with vocab_path.open("r", encoding="utf-8") as handle:
        vocab = json.load(handle)

    ds = args.dataset
    train_data = load_split(f"{ds}_train.pt")
    val_data = load_split(f"{ds}_dev.pt")
    test_data = load_split(f"{ds}_test.pt")

    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

    train_labels = extract_labels(train_data)
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array([0, 1, 2, 3]),
        y=train_labels,
    )
    class_weights = torch.tensor(class_weights, dtype=torch.float32, device=device)

    model_cls = RumorGNNNoEdgeWeights if args.no_edge_weights else RumorGNN
    model = model_cls(num_users=len(vocab)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        patience=5,
        factor=0.5,
    )

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    variant = "noedge" if args.no_edge_weights else "full"
    best_path = CHECKPOINT_DIR / f"best_{ds}_{variant}.pt"
    latest_path = CHECKPOINT_DIR / "best.pt"
    best_val_f1 = -1.0

    for epoch in range(1, args.epochs + 1):
        avg_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_f1, _, _ = full_eval(model, val_loader, device)
        scheduler.step(val_f1)

        is_best = val_f1 > best_val_f1
        if is_best:
            best_val_f1 = val_f1
            torch.save(
                {
                    "epoch": epoch,
                    "val_f1": val_f1,
                    "dataset": ds,
                    "variant": variant,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                },
                best_path,
            )
            torch.save(
                {
                    "epoch": epoch,
                    "val_f1": val_f1,
                    "dataset": ds,
                    "variant": variant,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                },
                latest_path,
            )

        bar = make_progress_bar(epoch, args.epochs)
        status = (
            f"\r{bar} {epoch:03d}/{args.epochs:03d} "
            f"| loss {avg_loss:.4f} | val_F1 {val_f1:.4f} | best {best_val_f1:.4f}"
        )
        print(status, end="", flush=True)

        should_log = is_best or epoch % max(args.log_every, 1) == 0 or epoch == args.epochs
        if should_log:
            tag = "BEST" if is_best else "CHKPT"
            print(f"\n[{tag}] epoch={epoch:03d} loss={avg_loss:.4f} val_F1={val_f1:.4f}")

    print()

    if not best_path.exists():
        raise RuntimeError(f"No checkpoint saved to {best_path}.")

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_f1, y_true, y_pred = full_eval(model, test_loader, device)
    print(f"Dataset: {ds} | Variant: {variant}")
    print(f"Best checkpoint: {best_path}")
    print("\nTest classification report:")
    print(classification_report(y_true, y_pred, digits=4, zero_division=0))
    print(f"Test macro F1: {test_f1:.4f}")


if __name__ == "__main__":
    main()