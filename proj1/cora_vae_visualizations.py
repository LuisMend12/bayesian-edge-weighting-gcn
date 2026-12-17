"""Cora dataset visualizations for VAE-guided GCN research.

Install: pip install torch torch-geometric numpy matplotlib scikit-learn
Run: python cora_vae_visualizations.py --epochs 100
Figures are saved to --outdir (default: cora_figures).
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import to_undirected
from sklearn.decomposition import PCA


class FeatureVAE(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, latent_dim=32):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU())
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.mu(h), self.logvar(h)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        return self.decoder(z), mu, logvar


def train_vae(x, epochs, beta, device):
    model = FeatureVAE(x.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    # Cora Planetoid features are row-normalized nonnegative bag-of-words.
    # MSE avoids treating these normalized features as binary Bernoulli targets.
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        recon, mu, logvar = model(x)
        reconstruction = F.mse_loss(recon, x, reduction='sum') / x.shape[0]
        kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum()) / x.shape[0]
        loss = reconstruction + beta * kl
        loss.backward()
        optimizer.step()
        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            print(f'Epoch {epoch:3d} | reconstruction={reconstruction.item():.4f} '
                  f'KL={kl.item():.4f} total={loss.item():.4f}')
    model.eval()
    with torch.no_grad():
        mu, logvar = model.encode(x)
    return mu.cpu().numpy(), logvar.cpu().numpy()


def pair_cosine(embeddings, pairs):
    a, b = embeddings[pairs[:, 0]], embeddings[pairs[:, 1]]
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.sum(a * b, axis=1) / np.maximum(denom, 1e-12)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--beta', type=float, default=0.001,
                        help='KL weight; tune to avoid posterior collapse on sparse features')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--outdir', type=Path, default=Path('cora_figures'))
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    dataset = Planetoid(root='data/Cora', name='Cora')
    data = dataset[0]
    X = data.x.cpu().numpy()
    y = data.y.cpu().numpy()
    n = data.num_nodes
    edge_index = to_undirected(data.edge_index, num_nodes=n)
    edges = edge_index.t().cpu().numpy()
    edges = edges[edges[:, 0] < edges[:, 1]]
    print(f'Cora: {n} nodes, {len(edges)} unique undirected edges, {X.shape[1]} features')

    # 1. Degree distribution
    degree = torch.bincount(edge_index[0].cpu(), minlength=n).numpy()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(degree, bins=np.arange(degree.max() + 2) - 0.5,
            color='steelblue', edgecolor='white')
    ax.set_xlim(-0.5, min(60, degree.max() + 1))
    ax.set_xlabel('Number of citation neighbors')
    ax.set_ylabel('Number of papers')
    ax.set_title('Cora: Node degree distribution (zoomed to 0–60)')
    fig.tight_layout()
    fig.savefig(args.outdir / '01_degree_distribution.png', dpi=200)
    plt.close(fig)

    # 2. PCA of original features
    coords = PCA(n_components=2, random_state=args.seed).fit_transform(X)
    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(coords[:, 0], coords[:, 1], c=y, cmap='tab10', s=9, alpha=0.65,
                    vmin=-0.5, vmax=9.5)
    cbar = fig.colorbar(sc, ax=ax, ticks=np.arange(7))
    cbar.set_label('Topic label')
    ax.set_xlabel('Principal component 1')
    ax.set_ylabel('Principal component 2')
    ax.set_title('Cora: PCA of original paper features')
    fig.tight_layout()
    fig.savefig(args.outdir / '02_feature_pca.png', dpi=200)
    plt.close(fig)

    # 3. Sample distinct fake edges from graph non-edges
    existing = set(map(tuple, edges))
    fake = set()
    while len(fake) < len(edges):
        u, v = map(int, rng.integers(0, n, size=2))
        if u == v:
            continue
        pair = (min(u, v), max(u, v))
        if pair not in existing:
            fake.add(pair)
    fake_edges = np.asarray(sorted(fake), dtype=int)
    real_scores = pair_cosine(X, edges)
    fake_scores = pair_cosine(X, fake_edges)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(real_scores, bins=35, density=True, alpha=0.6,
            label=f'Observed edges (mean={real_scores.mean():.3f})')
    ax.hist(fake_scores, bins=35, density=True, alpha=0.6,
            label=f'Random non-edges (mean={fake_scores.mean():.3f})')
    ax.set_xlabel('Cosine similarity of paper features')
    ax.set_ylabel('Density')
    ax.set_title('Cora: Observed edges vs random injected edges')
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.outdir / '03_real_vs_fake_similarity.png', dpi=200)
    plt.close(fig)

    # 4. Train feature VAE and plot latent means (not stochastic samples)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    mu, logvar = train_vae(data.x.to(device), args.epochs, args.beta, device)
    latent_coords = PCA(n_components=2, random_state=args.seed).fit_transform(mu)
    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(latent_coords[:, 0], latent_coords[:, 1], c=y, cmap='tab10',
                    s=9, alpha=0.65, vmin=-0.5, vmax=9.5)
    cbar = fig.colorbar(sc, ax=ax, ticks=np.arange(7))
    cbar.set_label('Topic label')
    ax.set_xlabel('Principal component 1')
    ax.set_ylabel('Principal component 2')
    ax.set_title('Cora: PCA of VAE latent means')
    fig.tight_layout()
    fig.savefig(args.outdir / '04_vae_latent_pca.png', dpi=200)
    plt.close(fig)

    print('\nSaved figures to:', args.outdir.resolve())
    print(f'Original feature cosine: real={real_scores.mean():.4f}, fake={fake_scores.mean():.4f}')
    print(f'VAE posterior mean variance across nodes: {mu.var(axis=0).mean():.6f}')
    print('NOTE: Small posterior mean variance may indicate latent collapse.')


if __name__ == '__main__':
    main()
