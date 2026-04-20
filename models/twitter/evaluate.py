import argparse
import copy
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv
from torch_scatter import scatter_softmax, scatter_sum

from model import RumorGNN


TARGET_NAMES = ["true", "false", "unverified", "non-rumor"]
CLASS_IDS = np.array([0, 1, 2, 3])

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoint" / "eval"
PLOT_DIR = CHECKPOINT_DIR / "plots"


def _slugify(name: str) -> str:
    return name.lower().replace(" ", "_")


def plot_training_convergence(history: dict, dataset: str, model_name: str):
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, ax_loss = plt.subplots(figsize=(9, 5))

    ax_loss.plot(epochs, history["train_loss"], color="#1f77b4", linewidth=2.0, label="Training Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Training Loss", color="#1f77b4")
    ax_loss.tick_params(axis="y", labelcolor="#1f77b4")
    ax_loss.grid(alpha=0.25)

    ax_f1 = ax_loss.twinx()
    ax_f1.plot(epochs, history["val_f1"], color="#d62728", linewidth=2.0, label="Validation Macro F1")
    ax_f1.set_ylabel("Validation Macro F1", color="#d62728")
    ax_f1.tick_params(axis="y", labelcolor="#d62728")

    lines_a, labels_a = ax_loss.get_legend_handles_labels()
    lines_b, labels_b = ax_f1.get_legend_handles_labels()
    ax_loss.legend(lines_a + lines_b, labels_a + labels_b, loc="best")

    ax_loss.set_title(f"Training Convergence: {model_name} on {dataset}")
    fig.tight_layout()

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PLOT_DIR / f"{dataset}_{_slugify(model_name)}_convergence.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved convergence curve: {out_path}")


def plot_confusion_matrix_heatmap(y_true, y_pred, dataset: str, model_name: str):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])

    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    im = ax.imshow(cm, cmap="Blues")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Count")

    ax.set_xticks(np.arange(len(TARGET_NAMES)))
    ax.set_yticks(np.arange(len(TARGET_NAMES)))
    ax.set_xticklabels(TARGET_NAMES, rotation=25, ha="right")
    ax.set_yticklabels(TARGET_NAMES)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Confusion Matrix: {model_name} on {dataset}")

    threshold = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = int(cm[i, j])
            color = "white" if value > threshold else "black"
            ax.text(j, i, str(value), ha="center", va="center", color=color, fontsize=10)

    fig.tight_layout()
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PLOT_DIR / f"{dataset}_{_slugify(model_name)}_confusion_matrix.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved confusion matrix heatmap: {out_path}")


def plot_baseline_comparison(results: dict, datasets: list[str]):
    model_names = list(results.keys())
    if not model_names:
        return

    x = np.arange(len(model_names), dtype=float)
    n_sets = max(len(datasets), 1)
    width = 0.8 / n_sets

    fig, ax = plt.subplots(figsize=(10, 5.8))

    for idx, dataset in enumerate(datasets):
        offsets = x + (idx - (n_sets - 1) / 2.0) * width
        vals = [results[name].get(dataset, np.nan) for name in model_names]
        bars = ax.bar(offsets, vals, width=width, label=dataset)

        for bar, val in zip(bars, vals):
            if isinstance(val, float) and np.isfinite(val):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + 0.01,
                    f"{val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=15, ha="right")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Test Macro F1")
    ax.set_title("Baseline Comparative Bar Chart (BERT / BiLSTM / GCN / RumorGNN)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PLOT_DIR / "baseline_comparative_macro_f1.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved baseline comparative chart: {out_path}")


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


def load_split(dataset: str, split: str):
    filename = f"{dataset}_{split}.pt"
    data_list = torch.load(resolve_processed_file(filename), weights_only=False)

    # Explicit num_nodes removes repetitive PyG collation warnings.
    for data in data_list:
        data.num_nodes = 1 + int(data.user_ids.numel())

    return data_list


def get_dataset_loaders(dataset: str):
    train_data = load_split(dataset, "train")
    val_data = load_split(dataset, "dev")
    test_data = load_split(dataset, "test")

    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

    train_labels = [int(data.y.view(-1)[0].item()) for data in train_data]
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=CLASS_IDS,
        y=train_labels,
    )

    return train_loader, val_loader, test_loader, class_weights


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
    def __init__(self):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 4),
        )

    def forward(self, data):
        t = _tweet_matrix(data.tweet_vec)
        return self.classifier(t)


class GCNBaseline(nn.Module):
    def __init__(self, num_users: int):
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
            nn.Linear(128, 4),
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
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(768, 128, bidirectional=True, batch_first=True)
        self.classifier = nn.Linear(256, 4)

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


def full_eval(model, loader, device, print_report: bool = True):
    y_true, y_pred = _predict(model, loader, device)
    if print_report:
        print(
            classification_report(
                y_true,
                y_pred,
                labels=[0, 1, 2, 3],
                target_names=TARGET_NAMES,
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
    history = {"train_loss": [], "val_f1": []}

    for epoch in range(1, epochs + 1):
        avg_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)

        y_true, y_pred = _predict(model, val_loader, device)
        val_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        history["train_loss"].append(float(avg_loss))
        history["val_f1"].append(float(val_f1))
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
    return best_val_f1, best_epoch, best_state, history


def run_single_experiment(
    name,
    model_builder,
    dataset,
    num_users,
    device,
    epochs,
    log_every,
    print_report,
):
    print(f"\n=== {name} on {dataset} ===")
    train_loader, val_loader, test_loader, class_weights = get_dataset_loaders(dataset)

    model = model_builder(num_users).to(device)
    best_val_f1, best_epoch, best_state, history = fit_model(
        model,
        train_loader,
        val_loader,
        class_weights,
        device,
        epochs,
        log_every,
    )
    plot_training_convergence(history, dataset=dataset, model_name=name)

    y_true_test, y_pred_test = _predict(model, test_loader, device)
    if print_report:
        print("\nTest classification report:")
        print(
            classification_report(
                y_true_test,
                y_pred_test,
                labels=[0, 1, 2, 3],
                target_names=TARGET_NAMES,
                digits=4,
                zero_division=0,
            )
        )
    else:
        print("\nTest evaluation:")

    test_f1 = f1_score(y_true_test, y_pred_test, average="macro", zero_division=0)
    plot_confusion_matrix_heatmap(y_true_test, y_pred_test, dataset=dataset, model_name=name)
    if not print_report:
        # Keep headline compact when reports are disabled.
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
            "model_state_dict": best_state["model_state_dict"],
            "optimizer_state_dict": best_state["optimizer_state_dict"],
        },
        ckpt_path,
    )
    print(f"Saved checkpoint: {ckpt_path}")

    return test_f1


def print_results_table(results):
    header = "Model                      | T15 macro F1 | T16 macro F1"
    print("\n" + header)
    print("-" * len(header))

    row_order = list(results.keys())

    for name in row_order:
        t15 = results.get(name, {}).get("twitter15")
        t16 = results.get(name, {}).get("twitter16")
        t15_str = f"{t15:.4f}" if isinstance(t15, float) else "N/A"
        t16_str = f"{t16:.4f}" if isinstance(t16, float) else "N/A"
        print(f"{name:<26} | {t15_str:<12} | {t16_str:<12}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--datasets", nargs="+", default=["twitter15", "twitter16"])
    parser.add_argument(
        "--report",
        action="store_true",
        help="Print full sklearn classification_report for each experiment.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocab_path = resolve_processed_file("user_vocab.json")
    with vocab_path.open("r", encoding="utf-8") as handle:
        vocab = json.load(handle)
    num_users = len(vocab)

    experiments = [
        ("BERT only", lambda _num_users: BERTOnly()),
        ("GCN", lambda n: GCNBaseline(n)),
        ("BiLSTM", lambda _num_users: BiLSTMBaseline()),
        ("RumorGNN full", lambda n: RumorGNN(n)),
    ]

    print(f"Running baseline evaluation with {len(experiments)} models.")

    datasets = args.datasets
    results = {name: {} for name, _ in experiments}

    for dataset in datasets:
        try:
            resolve_processed_file(f"{dataset}_train.pt")
            resolve_processed_file(f"{dataset}_dev.pt")
            resolve_processed_file(f"{dataset}_test.pt")
        except FileNotFoundError as exc:
            print(f"\nSkipping {dataset}: {exc}")
            continue

        for name, builder in experiments:
            test_f1 = run_single_experiment(
                name=name,
                model_builder=builder,
                dataset=dataset,
                num_users=num_users,
                device=device,
                epochs=args.epochs,
                log_every=args.log_every,
                print_report=args.report,
            )
            results[name][dataset] = test_f1

    plot_baseline_comparison(results, datasets)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    results_path = CHECKPOINT_DIR / "results_summary.json"
    with results_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    print_results_table(results)
    print(f"\nSaved results summary: {results_path}")


if __name__ == "__main__":
    main()