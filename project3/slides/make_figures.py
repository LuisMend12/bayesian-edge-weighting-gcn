"""Figures for the slides (plotting only; made with Claude's help).

Run from project3/slides with the project2 venv:
    ..\\..\\project2\\.venv\\Scripts\\python.exe make_figures.py
"""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT.parent / "proj1"))
import run_edge_gcn as rg  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"   # validated categorical slots 1-2
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True,
})


def scores_real_vs_added(name: str, n_added: int, seed: int = 1):
    """Cosine scores of original vs. added edges on one noisy graph."""
    pyg, dpr = rg.load_dataset(name)
    clean = sp.csr_matrix(dpr.adj)
    noisy = rg.make_noisy_adj(clean, n_added, seed)
    pairs = rg.edges_once(noisy)
    s = rg.pair_cosine(pyg.x.numpy(), pairs)
    in_clean = np.asarray(clean[pairs[:, 0], pairs[:, 1]]).ravel() != 0
    return s[in_clean], s[~in_clean]


def fig_scores() -> None:
    cases = [("Cora", 1000, "Cora, 1000 added edges"),
             ("PubMed", 4432, "PubMed, 10% added edges")]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9))
    bins = np.linspace(0, 1, 41)
    for ax, (name, n_added, title) in zip(axes, cases):
        real, fake = scores_real_vs_added(name, n_added)
        ax.hist(real, bins=bins, density=True, histtype="step", color=BLUE,
                linewidth=1.8, label=f"real edges (mean {real.mean():.2f})")
        ax.hist(fake, bins=bins, density=True, histtype="step", color=ORANGE,
                linewidth=1.8, label=f"added edges (mean {fake.mean():.2f})")
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        ax.set_title(title, color=TEXT, fontsize=10, loc="left")
        ax.set_xlabel("edge score  $s_{ij}$ = cosine of word features")
        ax.set_xlim(0, 0.8)
    axes[0].set_ylabel("density")
    fig.tight_layout()
    fig.savefig(HERE / "fig_scores.pdf")
    plt.close(fig)


def load_stats(csv_name: str, n_clean: int, key_x: str):
    """Mean and sd per noise level; x = added edges as % of the clean edges."""
    rows = list(csv.DictReader(open(PROJECT / csv_name)))
    levels = sorted({int(r["added_edges"]) for r in rows})
    out = {"x": np.array(levels) / n_clean * 100}
    for key in ["plain_acc", "weighted_acc", "mean_w_original", "mean_w_added"]:
        vals = [[float(r[key]) for r in rows if int(r["added_edges"]) == n] for n in levels]
        out[key] = (np.array([np.nanmean(v) if not np.all(np.isnan(v)) else np.nan for v in vals]),
                    np.array([np.nanstd(v, ddof=1) if len(v) > 1 else 0.0 for v in vals]))
    return out


def fig_results() -> None:
    cora = load_stats("edge_gcn_results_cora_grid_unequal_beta840_10trials.csv", 5278, "added_edges")
    pub = load_stats("edge_gcn_results_PubMed.csv", 44324, "added_edges")
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7), gridspec_kw={"wspace": 0.45})

    for ax, d, title in [(axes[0], cora, "Cora (10 trials)"), (axes[1], pub, "PubMed (5 trials)")]:
        for key, color, label in [("plain_acc", ORANGE, "plain"), ("weighted_acc", BLUE, "weighted")]:
            m, s = d[key]
            ax.errorbar(d["x"], m, yerr=s, color=color, lw=2, marker="o", ms=4, capsize=2)
            ax.annotate(label, (d["x"][-1], m[-1]), xytext=(5, 0), textcoords="offset points",
                        va="center", color=TEXT, fontsize=8)
        ax.set_title(title, color=TEXT, fontsize=9, loc="left")
        ax.set_xlabel("added edges (% of clean)")
        ax.set_ylim(0.66, 0.82)
        ax.set_xlim(-5, 125)
        ax.set_xticks([0, 25, 50, 75, 100])
    axes[0].set_ylabel("test accuracy (mean $\\pm$ sd)")

    ax = axes[2]
    for d, ls, mk in [(cora, "-", "o"), (pub, "--", "s")]:
        for key, color in [("mean_w_original", BLUE), ("mean_w_added", ORANGE)]:
            m, _ = d[key]
            ok = ~np.isnan(m)
            ax.plot(d["x"][ok], m[ok], color=color, lw=2, ls=ls, marker=mk, ms=4)
    ax.text(100, 0.80, "real edges", color=TEXT, fontsize=8, ha="right")
    ax.text(100, 0.13, "fake edges", color=TEXT, fontsize=8, ha="right")
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], color=MUTED, ls="-", marker="o", ms=4),
               Line2D([], [], color=MUTED, ls="--", marker="s", ms=4)],
              ["Cora", "PubMed"], frameon=False, fontsize=7, loc="center right")
    ax.set_title("Mean edge weight", color=TEXT, fontsize=9, loc="left")
    ax.set_xlabel("added edges (% of clean)")
    ax.set_ylabel("$P(r_{ij}=1\\mid s)$")
    ax.set_ylim(0, 1)
    ax.set_xlim(-5, 105)
    ax.set_xticks([0, 25, 50, 75, 100])
    fig.subplots_adjust(left=0.08, right=0.97, bottom=0.17, top=0.9)
    fig.savefig(HERE / "fig_results.pdf")
    plt.close(fig)


CLASS_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600",
                "#ee7fac", "#008a17", "#6a4ce2"]   # validated, fixed order


def bfs_sample(adj: sp.csr_matrix, start: int, n_max: int) -> list:
    """First n_max nodes reached by breadth-first search from start."""
    seen, order, frontier = {start}, [start], [start]
    while frontier and len(order) < n_max:
        nxt = []
        for u in frontier:
            for v in adj.indices[adj.indptr[u]:adj.indptr[u + 1]]:
                if v not in seen and len(order) < n_max:
                    seen.add(v); order.append(v); nxt.append(v)
        frontier = nxt
    return order


def fig_graphs() -> None:
    import networkx as nx
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.9))
    # start node = k-th highest degree; chosen so the sample shows several topics
    for ax, name, k in zip(axes, ["Cora", "PubMed"], [40, 150]):
        _, dpr = rg.load_dataset(name)
        adj = sp.csr_matrix(dpr.adj)
        labels = np.asarray(dpr.labels)
        deg = np.asarray(adj.sum(axis=1)).ravel()
        start = int(np.argsort(deg)[-k])
        nodes = bfs_sample(adj, start, 160)
        g = nx.from_scipy_sparse_array(adj[nodes][:, nodes])
        same = np.mean([labels[nodes[u]] == labels[nodes[v]] for u, v in g.edges()])
        pos = nx.spring_layout(g, seed=3, k=0.18, iterations=200)
        nx.draw_networkx_edges(g, pos, ax=ax, edge_color="#b5b5b5", width=0.35)
        nx.draw_networkx_nodes(g, pos, ax=ax, node_size=6, linewidths=0.2,
                               edgecolors="white",
                               node_color=[CLASS_COLORS[labels[n]] for n in nodes])
        ax.set_title(f"{name} sample:\n{same:.0%} of edges same topic", color=TEXT, fontsize=8, loc="left")
        ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.80, bottom=0.01, wspace=0.06)
    fig.savefig(HERE / "fig_graphs.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_scores()
    fig_results()
    fig_graphs()
    print("wrote fig_scores.pdf, fig_results.pdf, fig_graphs.pdf")
