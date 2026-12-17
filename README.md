# Bayesian Edge Weighting for Robust GCNs

Code for my CSE 5825 (Bayesian Machine Learning, UConn, Fall 2026) final project.

GCNs average each node with its neighbors, so fake edges mix in the wrong classes.
This project gives every observed edge a hidden flag (real or fake), models the
cosine similarity of the two nodes' raw features with a two-component Gaussian
mixture, and uses Gibbs sampling to get the probability that each edge is real.
Those probabilities become edge weights in a standard GCN.

## Files

| File | What it does |
|---|---|
| `project3/edge_gibbs.py` | Gibbs sampler for the real/fake edge mixture (flags, pi, two means, two variances) |
| `project3/run_edge_gcn.py` | Adds random edges, scores them, runs the sampler, trains plain vs. weighted GCN |
| `proj1/cora_vae_visualizations.py` | Helpers (`pair_cosine`, feature VAE from an earlier stage of the project) |
| `project3/slides/make_figures.py` | Plots for the slides |
| `project3/edge_gcn_results_cora_grid_unequal_beta840_10trials.csv` | Cora results (Table 1 of the paper) |
| `project3/edge_gcn_results_PubMed.csv` | PubMed results (Table 2 of the paper) |

## Setup

```bash
pip install -r requirements.txt
```

The Cora and PubMed datasets are downloaded automatically by PyTorch Geometric
into `project3/data/` the first time you run the script.

## Running

```bash
cd project3
python edge_gibbs.py      # quick check of the sampler on synthetic scores
python run_edge_gcn.py    # full experiment; writes a results CSV
```

`run_edge_gcn.py` is currently set to the **PubMed** runs: 10%, 20% and 50% added
edges, 5 trials (seeds 1-5), and a prior on pi matched to each noise level.

The **Cora** table used: 0, 500, 1000, 2000 and 5000 added edges, 10 trials
(seeds 1-10), and a fixed prior Beta(840, 160) at every level. Both use 2000 Gibbs
iterations with 500 burn-in.

## AI use

This project was built with help from AI tools (Claude, ChatGPT and Codex). The
AI-use section of the paper describes how.
