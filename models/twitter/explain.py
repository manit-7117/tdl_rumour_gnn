import argparse
import copy
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch
from sklearn.metrics import f1_score

from model import RumorGNN


LABEL_NAMES = ["true", "false", "unverified", "non-rumor"]
PROJECT_ROOT = Path(__file__).resolve().parents[2]
XAI_PLOT_DIR = PROJECT_ROOT / "checkpoint" / "eval" / "plots"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["twitter15", "twitter16"],
        default=None,
        help="Single dataset to explain. If omitted, both twitter15 and twitter16 are processed.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["twitter15", "twitter16"],
        default=None,
        help="Optional list of datasets to explain in one run.",
    )
    parser.add_argument("--split", choices=["train", "dev", "test"], default="test")
    parser.add_argument("--demo-index", type=int, default=42)
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="",
        help=(
            "Checkpoint path. Optional. Supports '{dataset}' placeholder for multi-dataset runs. "
            "If omitted, tries checkpoint/best_<dataset>_full.pt then checkpoint/best.pt."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _select_datasets(args) -> list[str]:
    if args.datasets:
        return args.datasets
    if args.dataset:
        return [args.dataset]
    return ["twitter15", "twitter16"]


def _resolve_checkpoint_for_dataset(dataset: str, checkpoint_arg: str) -> Path:
    if checkpoint_arg:
        rendered = checkpoint_arg.format(dataset=dataset)
        path = resolve_path(rendered)
        if path.exists():
            return path
        raise FileNotFoundError(f"Checkpoint not found for {dataset}: {path}")

    candidates = [
        PROJECT_ROOT / "checkpoint" / f"best_{dataset}_full.pt",
        PROJECT_ROOT / "checkpoint" / "best.pt",
    ]
    for path in candidates:
        if path.exists():
            return path
    joined = "\n".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Could not find checkpoint for {dataset}. Checked:\n{joined}")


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


def load_vocab_inv() -> dict[int, str]:
    vocab_path = resolve_processed_file("user_vocab.json")
    with vocab_path.open("r", encoding="utf-8") as handle:
        vocab = json.load(handle)

    vocab_inv = {int(v): k for k, v in vocab.items()}
    vocab_inv[0] = "<UNK>"
    return vocab_inv


def load_test_data(dataset: str, split: str):
    pt_path = resolve_processed_file(f"{dataset}_{split}.pt")
    data_list = torch.load(pt_path, weights_only=False)
    for data in data_list:
        data.num_nodes = 1 + int(data.user_ids.numel())
    return data_list


def load_model_and_variant(checkpoint_path: Path, vocab_inv: dict[int, str], device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    variant = checkpoint.get("variant", "full")

    num_users = max(vocab_inv.keys())
    model = RumorGNN(num_users=num_users).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, variant


def _prep_single_graph(data, device: torch.device):
    d = copy.deepcopy(data).to(device)
    total_nodes = 1 + int(d.user_ids.numel())
    d.batch = torch.zeros(total_nodes, dtype=torch.long, device=device)
    d.num_nodes = total_nodes
    return d


def _forward_variant(model, data, variant: str, return_attn: bool):
    if variant == "noedge":
        data.edge_attr = torch.ones_like(data.edge_attr)
    return model(data, return_attn=return_attn)


def extract_attention(model, data, device, variant="full"):
    d = _prep_single_graph(data, device)

    with torch.no_grad():
        logits, alpha = _forward_variant(model, d, variant=variant, return_attn=True)

    scores = alpha.squeeze(1).detach().cpu()
    tweet_score = float(scores[0].item())
    user_scores = scores[1:]
    return scores, tweet_score, user_scores, logits.detach().cpu()


def explain_alpha_computation(model, data, device, variant="full"):
    d = _prep_single_graph(data, device)

    if variant == "noedge":
        d.edge_attr = torch.ones_like(d.edge_attr)

    with torch.no_grad():
        tweet_vec = d.tweet_vec
        if tweet_vec.dim() == 1:
            tweet_vec = tweet_vec.view(-1, 768)

        u = model.user_proj(model.user_emb(d.user_ids))
        t = model.tweet_proj(tweet_vec)
        x = model._assemble_node_features(t, u, d)
        x = model._run_gnn(x, d.edge_index, d.edge_attr)

        # In single-graph explain mode, graph-wise softmax is equivalent to softmax over all nodes.
        raw = model.pool_attn(x).squeeze(-1)
        alpha = torch.softmax(raw, dim=0)

    raw_cpu = raw.detach().cpu()
    alpha_cpu = alpha.detach().cpu()

    print("\nHow alpha is computed in RumorGNN:")
    print("1) After GAT layers, each node has embedding x_i in R^256.")
    print("2) A linear scorer produces raw attention logit: raw_i = w^T x_i + b.")
    print("3) Node weights are normalized with graph-wise softmax:")
    print("   alpha_i = exp(raw_i) / sum_j exp(raw_j)")
    print("4) Graph embedding is weighted sum: g = sum_i alpha_i * x_i")
    print(f"Check: sum(alpha) = {float(alpha_cpu.sum().item()):.6f}")

    print("\nPer-node raw logits and alpha (top 5 by alpha):")
    order = torch.argsort(alpha_cpu, descending=True)
    k = min(5, int(order.numel()))
    for rank in range(k):
        node_i = int(order[rank].item())
        if node_i == 0:
            node_name = "tweet"
        else:
            uid_idx = int(data.user_ids[node_i - 1].item())
            node_name = f"user[{uid_idx}]"

        print(
            f"{rank + 1}. node={node_name:<14} | raw={float(raw_cpu[node_i].item()): .4f} | "
            f"alpha={float(alpha_cpu[node_i].item()):.4f}"
        )


def rank_users(data, user_scores, vocab_inv, top_k=5):
    print("\nTop users by attention:")
    if user_scores.numel() == 0:
        print("No user nodes in this sample.")
        return

    order = torch.argsort(user_scores, descending=True)
    k = min(top_k, int(order.numel()))

    for rank in range(k):
        local_i = int(order[rank].item())
        uid_idx = int(data.user_ids[local_i].item())
        uid_str = vocab_inv.get(uid_idx, f"<UNK:{uid_idx}>")
        alpha = float(user_scores[local_i].item())

        edge_i = 2 * local_i + 1
        if edge_i < int(data.edge_attr.shape[0]):
            edge_w = float(data.edge_attr[edge_i].item())
        else:
            edge_w = float("nan")

        print(f"{rank + 1}. user={uid_str} (id={uid_idx}) | alpha={alpha:.4f} | user->tweet_w={edge_w:.4f}")


def _star_layout(total_nodes: int) -> dict[int, tuple[float, float]]:
    pos = {0: (0.0, 0.0)}
    n_users = total_nodes - 1
    if n_users <= 0:
        return pos

    angles = np.linspace(0.0, 2.0 * np.pi, n_users, endpoint=False)
    radius = 1.0
    for i, theta in enumerate(angles, start=1):
        pos[i] = (radius * float(np.cos(theta)), radius * float(np.sin(theta)))
    return pos


def plot_explanation(data, scores, vocab_inv, pred_label, dataset: str):
    total_nodes = 1 + int(data.user_ids.numel())
    g = nx.Graph()

    g.add_node(0)
    for i in range(1, total_nodes):
        g.add_node(i)
        g.add_edge(0, i)

    values = scores.numpy()
    vmin, vmax = float(values.min()), float(values.max())
    spread = max(vmax - vmin, 1e-8)
    sizes = 260.0 + 1700.0 * ((values - vmin) / spread)

    pos = _star_layout(total_nodes)
    fig, ax = plt.subplots(figsize=(10, 8))

    top_nodes = np.argsort(values)[::-1][: min(4, total_nodes)]
    for node_i in top_nodes:
        glow_size = float(sizes[int(node_i)] * 2.3)
        nx.draw_networkx_nodes(
            g,
            pos,
            nodelist=[int(node_i)],
            node_size=[glow_size],
            node_color="#ffd54f",
            alpha=0.25,
            linewidths=0.0,
            ax=ax,
        )

    nodes = nx.draw_networkx_nodes(
        g,
        pos,
        node_size=sizes,
        node_color=values,
        cmap=plt.cm.RdYlGn_r,
        vmin=vmin,
        vmax=vmax,
        ax=ax,
    )
    nx.draw_networkx_edges(g, pos, alpha=0.5, width=1.25, edge_color="#616161", ax=ax)

    label_map = {}
    for node_i in np.argsort(values)[::-1][: min(4, total_nodes)]:
        node_i = int(node_i)
        if node_i == 0:
            name = "tweet"
        else:
            uid_idx = int(data.user_ids[node_i - 1].item())
            name = vocab_inv.get(uid_idx, f"u:{uid_idx}")
        label_map[node_i] = f"{name}\nα={values[node_i]:.3f}"

    nx.draw_networkx_labels(g, pos, labels=label_map, font_size=8, font_weight="bold", ax=ax)
    cbar = plt.colorbar(nodes, ax=ax)
    cbar.set_label("Attention alpha")
    ax.set_title(f"XAI Topology Star Graph | Prediction: {pred_label}")
    ax.set_axis_off()

    XAI_PLOT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = XAI_PLOT_DIR / f"xai_topology_graph_{dataset}.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved explanation plot: {out_path}")


def generate_explanation(data, scores, logits, vocab_inv):
    probs = torch.softmax(logits, dim=1)[0]
    pred_idx = int(torch.argmax(probs).item())
    pred_label = LABEL_NAMES[pred_idx]
    conf = float(probs[pred_idx].item() * 100.0)

    total_users = int(data.user_ids.numel())
    known_users = int((data.user_ids != 0).sum().item())
    coverage = (known_users / max(total_users, 1)) * 100.0

    if total_users > 0:
        user_scores = scores[1:]
        key_local = int(torch.argmax(user_scores).item())
        key_uid_idx = int(data.user_ids[key_local].item())
        key_actor = vocab_inv.get(key_uid_idx, f"<UNK:{key_uid_idx}>")
        key_alpha = float(user_scores[key_local].item())
    else:
        key_actor = "N/A"
        key_alpha = 0.0

    print("\nExplanation summary:")
    print(f"PREDICTION: {pred_label}")
    print(f"CONFIDENCE: {conf:.2f}%")
    print(f"COVERAGE: {known_users}/{total_users} users ({coverage:.2f}%)")
    print(f"KEY ACTOR: {key_actor} (alpha={key_alpha:.4f})")
    print(
        f"One-line explanation: The model predicts '{pred_label}' because attention concentrates on key "
        f"users (especially {key_actor}) and their interaction pattern with the source tweet."
    )

    return pred_label


def _pred_after_user_drop(model, data, drop_local_idx: int, device, variant="full"):
    d = _prep_single_graph(data, device)
    if int(d.user_ids.numel()) > 0:
        d.user_ids[drop_local_idx] = 0

    with torch.no_grad():
        logits = _forward_variant(model, d, variant=variant, return_attn=False)
    pred = int(torch.argmax(logits, dim=1).item())
    return pred


def faithfulness_test(model, test_data, device, variant="full", seed=42):
    rng = random.Random(seed)
    y_true = []
    y_pred_drop_top = []
    y_pred_drop_rand = []

    evaluated = 0
    for data in test_data:
        if int(data.user_ids.numel()) == 0:
            continue

        scores, _, user_scores, _ = extract_attention(model, data, device, variant=variant)
        _ = scores
        top_idx = int(torch.argmax(user_scores).item())
        rand_idx = rng.randrange(int(data.user_ids.numel()))

        true = int(data.y.view(-1)[0].item())
        pred_top = _pred_after_user_drop(model, data, top_idx, device, variant=variant)
        pred_rand = _pred_after_user_drop(model, data, rand_idx, device, variant=variant)

        y_true.append(true)
        y_pred_drop_top.append(pred_top)
        y_pred_drop_rand.append(pred_rand)
        evaluated += 1

    if evaluated == 0:
        raise RuntimeError("No evaluable samples for faithfulness test.")

    f1_drop_top = f1_score(y_true, y_pred_drop_top, average="macro", zero_division=0)
    f1_drop_rand = f1_score(y_true, y_pred_drop_rand, average="macro", zero_division=0)
    gap = f1_drop_rand - f1_drop_top

    print("\nFaithfulness test:")
    print(f"Samples evaluated: {evaluated}")
    print(f"Macro F1 after dropping top-alpha user:    {f1_drop_top:.4f}")
    print(f"Macro F1 after dropping random user:       {f1_drop_rand:.4f}")
    print(f"Faithfulness gap (random - top):           {gap:.4f}")

    return f1_drop_top, f1_drop_rand, gap


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocab_inv = load_vocab_inv()
    for dataset in _select_datasets(args):
        checkpoint_path = _resolve_checkpoint_for_dataset(dataset, args.checkpoint)
        test_data = load_test_data(dataset, args.split)

        if args.demo_index < 0 or args.demo_index >= len(test_data):
            raise IndexError(f"demo-index {args.demo_index} is out of range for {dataset}_{args.split}")

        model, variant = load_model_and_variant(checkpoint_path, vocab_inv, device)

        print("\n" + "=" * 72)
        print(f"Loaded checkpoint: {checkpoint_path}")
        print(f"Detected checkpoint variant: {variant}")
        print(f"Dataset: {dataset}_{args.split} | samples={len(test_data)}")

        demo = test_data[args.demo_index]
        scores, tweet_score, user_scores, logits = extract_attention(
            model,
            demo,
            device,
            variant=variant,
        )

        explain_alpha_computation(model, demo, device, variant=variant)

        print(f"\nDemo sample index: {args.demo_index}")
        print(f"Tweet attention score: {tweet_score:.4f}")
        rank_users(demo, user_scores, vocab_inv, top_k=10)

        pred_label = generate_explanation(demo, scores, logits, vocab_inv)
        plot_explanation(demo, scores, vocab_inv, pred_label, dataset=dataset)

        faithfulness_test(model, test_data, device, variant=variant, seed=args.seed)


if __name__ == "__main__":
    main()