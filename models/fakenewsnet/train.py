import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch_geometric.loader import DataLoader
from torch_scatter import scatter_softmax, scatter_sum

from model import RumorGNN
from user_vocab import load_user_vocab, validate_split_user_ids


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoint" / "fakenewsnet"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=20,
        help="Stop if val_F1 does not improve for N epochs. Use 0 to disable.",
    )
    parser.add_argument(
        "--min-epochs",
        type=int,
        default=15,
        help="Do not early-stop before this many epochs.",
    )
    parser.add_argument("--dataset", choices=["gossipcop", "politifact"], default="gossipcop")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Use deterministic ops where possible for repeatable runs.",
    )
    parser.add_argument(
        "--no-edge-weights",
        action="store_true",
        help="Ignore edge_attr values and use 1.0 for all edges.",
    )
    return parser.parse_args()


def set_seed(seed: int, deterministic: bool):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_split_file(dataset: str, split: str) -> Path:
    path = PROJECT_ROOT / "processed" / "fakenewsnet" / dataset / f"{dataset}_{split}.pt"
    if not path.exists():
        raise FileNotFoundError(f"Could not find split file: {path}")
    return path


def load_split(dataset: str, split: str):
    data_list = torch.load(resolve_split_file(dataset, split), weights_only=False)

    # Explicit num_nodes removes repetitive PyG collation warnings.
    for data in data_list:
        data.num_nodes = 1 + int(data.user_ids.numel())

    return data_list


def extract_labels(data_list):
    return [int(data.y.view(-1)[0].item()) for data in data_list]


def class_names(num_classes: int):
    if num_classes == 2:
        return ["class_0", "class_1"]
    return [f"class_{i}" for i in range(num_classes)]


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
    set_seed(args.seed, args.deterministic)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = args.dataset
    train_data = load_split(ds, "train")
    val_data = load_split(ds, "val")
    test_data = load_split(ds, "test")

    user_vocab, vocab_path = load_user_vocab(ds)
    num_users = len(user_vocab)
    validate_split_user_ids(train_data, num_users, ds, "train")
    validate_split_user_ids(val_data, num_users, ds, "val")
    validate_split_user_ids(test_data, num_users, ds, "test")

    print(f"Using global user vocab: {vocab_path} (size={num_users})")
    print(f"Seed: {args.seed} | Deterministic: {args.deterministic}")

    train_gen = torch.Generator()
    train_gen.manual_seed(args.seed)

    train_loader = DataLoader(train_data, batch_size=32, shuffle=True, generator=train_gen)
    val_loader = DataLoader(val_data, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

    train_labels = extract_labels(train_data)
    class_ids = np.array(sorted(set(train_labels)))
    num_classes = int(class_ids.max()) + 1

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=class_ids,
        y=train_labels,
    )
    class_weights = torch.tensor(class_weights, dtype=torch.float32, device=device)

    model_cls = RumorGNNNoEdgeWeights if args.no_edge_weights else RumorGNN
    model = model_cls(num_users=num_users, num_classes=num_classes).to(device)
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
    best_seed_path = CHECKPOINT_DIR / f"best_{ds}_{variant}_s{args.seed}.pt"
    latest_path = CHECKPOINT_DIR / "best.pt"
    best_val_f1 = -1.0
    epochs_since_improve = 0

    for epoch in range(1, args.epochs + 1):
        avg_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_f1, _, _ = full_eval(model, val_loader, device)
        scheduler.step(val_f1)

        is_best = val_f1 > best_val_f1
        if is_best:
            best_val_f1 = val_f1
            epochs_since_improve = 0
            payload = {
                "epoch": epoch,
                "val_f1": val_f1,
                "dataset": ds,
                "variant": variant,
                "num_users": num_users,
                "num_classes": num_classes,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
            }
            torch.save(payload, best_path)
            torch.save(payload, best_seed_path)
            torch.save(payload, latest_path)
        else:
            epochs_since_improve += 1

        lr = optimizer.param_groups[0]["lr"]
        bar = make_progress_bar(epoch, args.epochs)
        status = (
            f"\r{bar} {epoch:03d}/{args.epochs:03d} "
            f"| loss {avg_loss:.4f} | val_F1 {val_f1:.4f} | best {best_val_f1:.4f} | lr {lr:.2e}"
        )
        print(status, end="", flush=True)

        should_log = is_best or epoch % max(args.log_every, 1) == 0 or epoch == args.epochs
        if should_log:
            tag = "BEST" if is_best else "CHKPT"
            print(f"\n[{tag}] epoch={epoch:03d} loss={avg_loss:.4f} val_F1={val_f1:.4f} lr={lr:.2e}")

        if (
            args.early_stop_patience > 0
            and epoch >= args.min_epochs
            and epochs_since_improve >= args.early_stop_patience
        ):
            print(
                f"\n[EARLY-STOP] No val_F1 improvement for {epochs_since_improve} epochs "
                f"(patience={args.early_stop_patience})."
            )
            break

    print()

    if not best_path.exists():
        raise RuntimeError(f"No checkpoint saved to {best_path}.")

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_f1, y_true, y_pred = full_eval(model, test_loader, device)
    names = class_names(num_classes)
    print(f"Dataset: {ds} | Variant: {variant}")
    print(f"Best checkpoint: {best_path}")
    print(f"Seed checkpoint: {best_seed_path}")
    print("\nTest classification report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(num_classes)),
            target_names=names,
            digits=4,
            zero_division=0,
        )
    )
    print(f"Test macro F1: {test_f1:.4f}")


if __name__ == "__main__":
    main()
