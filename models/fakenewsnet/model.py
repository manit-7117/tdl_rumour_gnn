import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATConv
from torch_scatter import scatter_softmax, scatter_sum


class RumorGNN(nn.Module):
    def __init__(self, num_users: int, num_classes: int = 2):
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

        self.gat1 = GATConv(256, 64, heads=4, edge_dim=1, dropout=0.3)
        self.gat2 = GATConv(256, 256, heads=1, edge_dim=1, dropout=0.3)
        self.norm1 = nn.LayerNorm(256)
        self.norm2 = nn.LayerNorm(256)

        # Learns how much to trust edge weights vs. uniform edges.
        self.edge_mix_logit = nn.Parameter(torch.tensor(0.0))

        self.pool_attn = nn.Linear(256, 1)

        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    @staticmethod
    def _get_ptr(data):
        if hasattr(data, "ptr") and data.ptr is not None:
            return data.ptr

        if not hasattr(data, "batch"):
            raise ValueError("Data object must include 'batch' for graph-wise pooling.")

        batch = data.batch
        num_graphs = int(batch.max().item()) + 1
        counts = torch.bincount(batch, minlength=num_graphs)
        ptr = torch.zeros(num_graphs + 1, dtype=torch.long, device=batch.device)
        ptr[1:] = torch.cumsum(counts, dim=0)
        return ptr

    def _assemble_node_features(self, tweet_feats, user_feats, data):
        ptr = self._get_ptr(data)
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

    def _prepare_edge_attr(self, edge_attr: torch.Tensor) -> torch.Tensor:
        edge_attr = edge_attr.view(-1, 1).float().clamp(min=1e-6, max=1.0)

        # Compress long-tail edge weights while preserving ordering.
        edge_attr = torch.log1p(20.0 * edge_attr) / torch.log1p(
            torch.tensor(20.0, dtype=edge_attr.dtype, device=edge_attr.device)
        )

        mix = torch.sigmoid(self.edge_mix_logit)
        return mix * edge_attr + (1.0 - mix) * torch.ones_like(edge_attr)

    def _run_gnn(self, x, edge_index, edge_attr):
        edge_attr = self._prepare_edge_attr(edge_attr)

        h1 = F.relu(self.gat1(x, edge_index, edge_attr))
        x = self.norm1(x + h1)

        h2 = F.relu(self.gat2(x, edge_index, edge_attr))
        x = self.norm2(x + h2)
        return x

    def forward(self, data: Data, return_attn: bool = False):
        tweet_vec = data.tweet_vec
        if tweet_vec.dim() == 1:
            tweet_vec = tweet_vec.view(-1, 768)

        u = self.user_proj(self.user_emb(data.user_ids))
        t = self.tweet_proj(tweet_vec)
        x = self._assemble_node_features(t, u, data)

        x = self._run_gnn(x, data.edge_index, data.edge_attr)

        raw = self.pool_attn(x)
        alpha = scatter_softmax(raw, data.batch, dim=0)
        g = scatter_sum(alpha * x, data.batch, dim=0)

        logits = self.classifier(g)

        if return_attn:
            return logits, alpha
        return logits


if __name__ == "__main__":
    torch.manual_seed(7)

    model = RumorGNN(num_users=1000, num_classes=2)
    model.eval()

    num_users_in_graph = 5
    total_nodes = 1 + num_users_in_graph

    tweet_vec = torch.randn(1, 768)
    user_ids = torch.tensor([12, 76, 305, 999, 41], dtype=torch.long)

    edge_src = []
    edge_dst = []
    edge_w = []
    for user_node in range(1, num_users_in_graph + 1):
        edge_src.extend([0, user_node])
        edge_dst.extend([user_node, 0])
        edge_w.extend([1.0, 1.0])

    edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
    edge_attr = torch.tensor(edge_w, dtype=torch.float32).unsqueeze(1)
    batch = torch.zeros(total_nodes, dtype=torch.long)

    fake_data = Data(
        tweet_vec=tweet_vec,
        user_ids=user_ids,
        edge_index=edge_index,
        edge_attr=edge_attr,
        batch=batch,
    )

    with torch.no_grad():
        logits, alpha = model(fake_data, return_attn=True)

    print("logits shape:", tuple(logits.shape))
    print("alpha shape:", tuple(alpha.shape))
