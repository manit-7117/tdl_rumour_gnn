import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv
from torch_scatter import scatter_softmax, scatter_sum

from model import RumorGNN
from user_vocab import load_user_vocab, validate_split_user_ids


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoint" / "fakenewsnet" / "eval"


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


def class_names(num_classes: int):
    if num_classes == 2:
        return ["class_0", "class_1"]
    return [f"class_{i}" for i in range(num_classes)]


def get_dataset_bundle(dataset: str):
    train_data = load_split(dataset, "train")
    val_data = load_split(dataset, "val")
    test_data = load_split(dataset, "test")

    user_vocab, vocab_path = load_user_vocab(dataset)
    num_users = len(user_vocab)
    validate_split_user_ids(train_data, num_users, dataset, "train")
    validate_split_user_ids(val_data, num_users, dataset, "val")
    validate_split_user_ids(test_data, num_users, dataset, "test")

    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

    train_labels = [int(data.y.view(-1)[0].item()) for data in train_data]
    class_ids = np.array(sorted(set(train_labels)))
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=class_ids,
        y=train_labels,
    )

    num_classes = int(class_ids.max()) + 1
    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "class_weights": class_weights,
        "num_classes": num_classes,
        "num_users": num_users,
        "vocab_path": str(vocab_path),
    }


def _tweet_matrix(tweet_vec: torch.Tensor) -> torch.Tensor:
    if tweet_vec.dim() == 1:
        return tweet_vec.view(-1, 768)
    return tweet_vec


def _get_ptr(data):
    if hasattr(data, "ptr") and data.ptr is not None:
        return data.ptr

    batch = data.batch
    num_graphs = int(batch.max().item()) + 1
    counts = torch.bincount(batch, minlength=num_graphs)
    ptr = torch.zeros(num_graphs + 1, dtype=torch.long, device=batch.device)
    ptr[1:] = torch.cumsum(counts, dim=0)
    return ptr


def _assemble_node_features(tweet_feats: torch.Tensor, user_feats: torch.Tensor, data) -> torch.Tensor:
    ptr = _get_ptr(data)
    num_graphs = int(ptr.numel() - 1)

    if tweet_feats.shape[0] != num_graphs:
        raise ValueError(
            f"tweet_vec rows ({tweet_feats.shape[0]}) must match number of graphs ({num_graphs})."
        )

    user_counts = ptr[1:] - ptr[:-1] - 1
    total_users_expected = int(user_counts.sum().item())
    if user_feats.shape[0] != total_users_expected:
        raise ValueError(
            f"user feature rows ({user_feats.shape[0]}) must match expected users ({total_users_expected})."
        )

    total_nodes = int(ptr[-1].item())
    x = tweet_feats.new_empty((total_nodes, tweet_feats.shape[1]))

    user_cursor = 0
    for graph_idx in range(num_graphs):
        start = int(ptr[graph_idx].item())
        x[start] = tweet_feats[graph_idx]

        n_users = int(user_counts[graph_idx].item())
        if n_users > 0:
            x[start + 1 : start + 1 + n_users] = user_feats[user_cursor : user_cursor + n_users]
            user_cursor += n_users

    return x


class BERTOnly(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, data):
        t = _tweet_matrix(data.tweet_vec)
        return self.classifier(t)


class GCNBaseline(nn.Module):
    def __init__(self, num_users: int, num_classes: int):
        super().__init__()

        self.user_emb = nn.Embedding(num_users + 1, 64, padding_idx=0)
        self.tweet_proj = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        self.user_proj = nn.Sequential(
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
        )

        self.gcn1 = GCNConv(256, 256)
        self.gcn2 = GCNConv(256, 256)
        self.pool_attn = nn.Linear(256, 1)

        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, data):
        u = self.user_proj(self.user_emb(data.user_ids))
        t = self.tweet_proj(_tweet_matrix(data.tweet_vec))
        x = _assemble_node_features(t, u, data)

        x = F.relu(self.gcn1(x, data.edge_index))
        x = F.relu(self.gcn2(x, data.edge_index))

        raw = self.pool_attn(x)
        alpha = scatter_softmax(raw, data.batch, dim=0)
        g = scatter_sum(alpha * x, data.batch, dim=0)
        return self.classifier(g)


class BiLSTMBaseline(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.lstm = nn.LSTM(768, 128, bidirectional=True, batch_first=True)
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, data):
        t = _tweet_matrix(data.tweet_vec).unsqueeze(1)
        _, (h, _) = self.lstm(t)
        feat = torch.cat([h[0], h[1]], dim=1)
        return self.classifier(feat)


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


def _predict(model, loader, device):
    model.eval()
    y_true = []
    y_pred = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch)
            preds = torch.argmax(logits, dim=1)

            y_true.extend(batch.y.view(-1).detach().cpu().tolist())
            y_pred.extend(preds.detach().cpu().tolist())

    return y_true, y_pred


def full_eval(model, loader, device, labels, target_names, print_report: bool = True):
    y_true, y_pred = _predict(model, loader, device)
    if print_report:
        print(
            classification_report(
                y_true,
                y_pred,
                labels=labels,
                target_names=target_names,
                digits=4,
                zero_division=0,
            )
        )
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return macro_f1


def make_progress_bar(current: int, total: int, width: int = 28) -> str:
    total = max(total, 1)
    filled = int(width * current / total)
    return "[" + ("=" * filled) + ("." * (width - filled)) + "]"


def fit_model(
    model,
    train_loader,
    val_loader,
    class_weights,
    device,
    epochs,
    log_every,
):
    class_weights = torch.tensor(class_weights, dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        patience=5,
        factor=0.5,
    )

    best_val_f1 = -1.0
    best_epoch = -1
    best_state = None

    for epoch in range(1, epochs + 1):
        avg_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)

        y_true, y_pred = _predict(model, val_loader, device)
        val_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        scheduler.step(val_f1)

        is_best = val_f1 > best_val_f1
        if is_best:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state = {
                "model_state_dict": copy.deepcopy(model.state_dict()),
                "optimizer_state_dict": copy.deepcopy(optimizer.state_dict()),
            }

        bar = make_progress_bar(epoch, epochs)
        status = (
            f"\r{bar} {epoch:03d}/{epochs:03d} "
            f"| loss {avg_loss:.4f} | val_F1 {val_f1:.4f} | best {best_val_f1:.4f}"
        )
        print(status, end="", flush=True)

        should_log = is_best or epoch % max(log_every, 1) == 0 or epoch == epochs
        if should_log:
            tag = "BEST" if is_best else "CHKPT"
            print(f"\n[{tag}] epoch={epoch:03d} loss={avg_loss:.4f} val_F1={val_f1:.4f}")

    print()

    if best_state is None:
        raise RuntimeError("Training completed without selecting a best checkpoint.")

    model.load_state_dict(best_state["model_state_dict"])
    return best_val_f1, best_epoch, best_state


def run_single_experiment(
    name,
    model_builder,
    dataset,
    bundle,
    device,
    epochs,
    log_every,
    print_report,
):
    print(f"\n=== {name} on {dataset} ===")
    print(f"Global user vocab: {bundle['vocab_path']} (size={bundle['num_users']})")

    model = model_builder(bundle["num_users"], bundle["num_classes"]).to(device)
    best_val_f1, best_epoch, best_state = fit_model(
        model,
        bundle["train_loader"],
        bundle["val_loader"],
        bundle["class_weights"],
        device,
        epochs,
        log_every,
    )

    labels = list(range(bundle["num_classes"]))
    target_names = class_names(bundle["num_classes"])

    if print_report:
        print("\nTest classification report:")
    else:
        print("\nTest evaluation:")
    test_f1 = full_eval(
        model,
        bundle["test_loader"],
        device,
        labels=labels,
        target_names=target_names,
        print_report=print_report,
    )
    if not print_report:
        print("(classification_report suppressed; pass --report to enable)")
    print(f"Test macro F1: {test_f1:.4f}")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CHECKPOINT_DIR / f"{dataset}_{name.lower().replace(' ', '_')}.pt"
    torch.save(
        {
            "dataset": dataset,
            "model": name,
            "best_epoch": best_epoch,
            "best_val_f1": best_val_f1,
            "test_macro_f1": test_f1,
            "num_users": bundle["num_users"],
            "num_classes": bundle["num_classes"],
            "model_state_dict": best_state["model_state_dict"],
            "optimizer_state_dict": best_state["optimizer_state_dict"],
        },
        ckpt_path,
    )
    print(f"Saved checkpoint: {ckpt_path}")

    return test_f1


def print_results_table(results):
    header = "Model                      | GossipCop F1 | PolitiFact F1"
    print("\n" + header)
    print("-" * len(header))

    row_order = list(results.keys())

    for name in row_order:
        gc = results.get(name, {}).get("gossipcop")
        pf = results.get(name, {}).get("politifact")
        gc_str = f"{gc:.4f}" if isinstance(gc, float) else "N/A"
        pf_str = f"{pf:.4f}" if isinstance(pf, float) else "N/A"
        print(f"{name:<26} | {gc_str:<12} | {pf_str:<12}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--datasets", nargs="+", default=["gossipcop", "politifact"])
    parser.add_argument(
        "--report",
        action="store_true",
        help="Print full sklearn classification_report for each experiment.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    experiments = [
        ("BERT only", lambda _n_users, n_classes: BERTOnly(n_classes)),
        ("GCN", lambda n_users, n_classes: GCNBaseline(n_users, n_classes)),
        ("BiLSTM", lambda _n_users, n_classes: BiLSTMBaseline(n_classes)),
        ("RumorGNN full", lambda n_users, n_classes: RumorGNN(n_users, n_classes)),
    ]

    print(f"Running FakeNewsNet baseline evaluation with {len(experiments)} models.")

    datasets = args.datasets
    results = {name: {} for name, _ in experiments}

    for dataset in datasets:
        try:
            bundle = get_dataset_bundle(dataset)
        except FileNotFoundError as exc:
            print(f"\nSkipping {dataset}: {exc}")
            continue

        for name, builder in experiments:
            test_f1 = run_single_experiment(
                name=name,
                model_builder=builder,
                dataset=dataset,
                bundle=bundle,
                device=device,
                epochs=args.epochs,
                log_every=args.log_every,
                print_report=args.report,
            )
            results[name][dataset] = test_f1

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    results_path = CHECKPOINT_DIR / "results_summary.json"
    with results_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    print_results_table(results)
    print(f"\nSaved results summary: {results_path}")


if __name__ == "__main__":
    main()
