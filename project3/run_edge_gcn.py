"""Cora run: plain GCN vs. Bayesian edge-weighted GCN under random added edges.

The skeleton (signatures + TODO comments) was set up by Claude; see the AI-use
section of final_paper.tex for how AI was used in this project. Uses:
    proj1/cora_vae_visualizations.py  (train_vae, pair_cosine)
    project3/edge_gibbs.py            (gibbs_edges)

The settings below are the PubMed runs (Table 2 of the paper). See README.md for
the Cora settings (Table 1).

Run from this folder:
    python run_edge_gcn.py
"""

import csv
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.metrics import accuracy_score
from torch_geometric.datasets import Planetoid
from deeprobust.graph.data import Pyg2Dpr
from deeprobust.graph.global_attack import Random
from deeprobust.graph.defense import GCN

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "proj1"))
from cora_vae_visualizations import train_vae, pair_cosine  # noqa: E402
from edge_gibbs import gibbs_edges  # noqa: E402

# Experiment settings (start small for the talk; full grid for the paper)
NOISE_FRACS = [0.10, 0.20, 0.50]
NUM_TRIALS = 5
VAE_EPOCHS = 100
VAE_BETA =  0.001
GIBBS_ITERS = 2000
GIBBS_BURN_IN = 500
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATASET_NAME = "PubMed"  # Cora, CiteSeer, PubMed
DATA_ROOT = HERE / "data"
OUT_CSV = HERE / f"edge_gcn_results_{DATASET_NAME}.csv"


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dataset(
    name: str = DATASET_NAME,
    data_root: Path = DATA_ROOT,
):
    """Load a Planetoid dataset for PyG and DeepRobust."""

    dataset = Planetoid(
        root=str(data_root / name),
        name=name,
    )

    pyg_data = dataset[0]
    dpr_data = Pyg2Dpr(dataset)

    return pyg_data, dpr_data


def n_undirected_edges(adj: sp.spmatrix) -> int:
    """Number of undirected edges (upper triangle, no diagonal)."""
    return sp.triu(adj, k=1).nnz


def make_noisy_adj(adj: sp.csr_matrix, n_added: int, seed: int) -> sp.csr_matrix:
    """Add n_added random edges (DeepRobust Random, type='add'); return the noisy adjacency."""
    seed_everything(seed)

    if n_added == 0:
        return adj.copy().tocsr()

    attacker = Random()
    attacker.attack(adj, n_perturbations=n_added, type="add")
    noisy_adj = sp.csr_matrix(attacker.modified_adj)

    # The adjacency is symmetric, so count each undirected edge once (upper triangle);
    # counting both directions would give 2 * n_added.
    added = n_undirected_edges(noisy_adj) - n_undirected_edges(adj)
    assert added == n_added, f"expected {n_added} added edges, got {added}"
    return noisy_adj


def get_vae_means(x: torch.Tensor, seed: int) -> np.ndarray:
    """Train the feature VAE once and return the posterior means mu, shape (n_nodes, d)."""
    seed_everything(seed)
    mu, _logvar = train_vae(x, VAE_EPOCHS, VAE_BETA, DEVICE)
    mu = np.asarray(mu)
    return mu


def edges_once(adj: sp.csr_matrix) -> np.ndarray:
    """Every undirected edge exactly ONCE as an array of pairs, shape (n_edges, 2), with i < j."""
    upper = sp.triu(adj, k=1)
    rows, cols = upper.nonzero()
    return np.stack([rows, cols], axis=1).astype(np.int64)


def weighted_adj(pairs: np.ndarray, weights: np.ndarray, n_nodes: int) -> sp.csr_matrix:
    """Symmetric weighted adjacency: weight w at (i, j) AND (j, i), zero diagonal
    (DeepRobust adds the self-loop of weight 1 itself)."""
    weights = np.asarray(weights, dtype=np.float32)
    upper = sp.coo_matrix((weights, (pairs[:, 0], pairs[:, 1])), shape=(n_nodes, n_nodes)).tocsr()
    adj = (upper + upper.T).tocsr()
    adj.setdiag(0)
    adj.eliminate_zeros()
    return adj


def train_eval_gcn(dpr_data, adj: sp.csr_matrix, seed: int) -> float:
    """Train DeepRobust GCN on (features, adj) and return test accuracy."""
    seed_everything(seed)

    features = dpr_data.features
    labels = dpr_data.labels
    idx_train, idx_val, idx_test = dpr_data.idx_train, dpr_data.idx_val, dpr_data.idx_test

    model = GCN(
        nfeat=features.shape[1],
        nhid=16,
        nclass=int(labels.max()) + 1,
        dropout=0.5,
        lr=0.01,
        weight_decay=5e-4,
        device=DEVICE,
    ).to(DEVICE)

    # normalize stays at its default (True): DeepRobust adds the self-loop and does
    # the symmetric normalization D^-1/2 (A + I) D^-1/2.
    model.fit(features, adj, labels, idx_train, idx_val,
              train_iters=200, patience=30, verbose=False)

    model.eval()
    with torch.no_grad():
        output = model.predict()
    preds = output.argmax(dim=1).cpu().numpy()

    return float(accuracy_score(labels[idx_test], preds[idx_test]))


def main() -> None:
    pyg_data, dpr_data = load_dataset(DATASET_NAME, DATA_ROOT)
    clean_adj = sp.csr_matrix(dpr_data.adj)
    n_nodes = clean_adj.shape[0]
    n_clean = n_undirected_edges(clean_adj)
    results = []

    for trial in range(1, NUM_TRIALS + 1):
        seed = trial

        # VAE trained ONCE PER TRIAL, not once per noise level: the VAE sees only the
        # node features, and edge noise does not change the features. Re-training per
        # noise level would only add VAE randomness that has nothing to do with the
        # noise. Within a trial all noise levels share the same mu, so differences
        # between noise levels come from the noise alone; across trials the seed
        # changes, so the VAE's own variability is still part of the trial-to-trial
        # spread.
        mu = get_vae_means(pyg_data.x, seed)
        print(f"[trial {trial}] mu shape {mu.shape}, mean per-dim var "
              f"{mu.var(axis=0).mean():.4f}")
        mu_centered = mu - mu.mean(axis=0)

        for frac in NOISE_FRACS:
            n_added = int(round(frac * n_clean))
            noisy = make_noisy_adj(clean_adj, n_added, seed)
            plain_acc = train_eval_gcn(dpr_data, noisy, seed)

            pairs = edges_once(noisy)
            p = 1.0 / (1.0 + frac)
            prior_strength = 1000

            a = prior_strength * p
            b = prior_strength * (1.0 - p)
            s = pair_cosine(pyg_data.x.numpy(), pairs)
            weights = np.asarray(
                gibbs_edges(
                    s,
                    GIBBS_ITERS,
                    GIBBS_BURN_IN,
                    seed,
                    prior_beta_a=a,
                    prior_beta_b=b,
                )["weights"]
            ).ravel()

            w_adj = weighted_adj(pairs, weights, n_nodes)
            weighted_acc = train_eval_gcn(dpr_data, w_adj, seed)

            # Diagnostic: an edge is "added" if it is in noisy but not in the clean adj.
            in_clean = np.asarray(clean_adj[pairs[:, 0], pairs[:, 1]]).ravel() != 0
            mean_w_orig = float(weights[in_clean].mean()) if in_clean.any() else float("nan")
            mean_w_added = float(weights[~in_clean].mean()) if (~in_clean).any() else float("nan")

            row = {
                "trial": trial,
                "noise_frac": frac,
                "added_edges": n_added,
                "n_edges_noisy": len(pairs),
                "plain_acc": round(plain_acc, 4),
                "prior_beta_a": round(a, 2),
                "prior_beta_b": round(b, 2),
                "weighted_acc": round(weighted_acc, 4),
                "delta": round(weighted_acc - plain_acc, 4),
                "mean_w_original": round(mean_w_orig, 4),
                "mean_w_added": round(mean_w_added, 4),
            }
            results.append(row)
            print(row)

    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"Wrote {len(results)} rows to {OUT_CSV}")


if __name__ == "__main__":
    main()