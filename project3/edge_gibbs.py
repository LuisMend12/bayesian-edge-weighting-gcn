"""Gibbs sampler for the real/fake edge mixture (CSE 5825 final project).

The skeleton (signatures + TODO comments) was set up by Claude; see the AI-use
section of final_paper.tex for how AI was used in this project.

Model (from final_paper.tex, Methods):
    pi                 ~ Beta(a, b)       Beta(840, 160) on Cora; matched to the noise level on PubMed
    m_1, m_0           ~ N(0, 10)         10 = variance
    sigma2_1, sigma2_0 ~ Inverse-Gamma(2, 0.1), one variance per component
    r_ij               ~ Bernoulli(pi)    1 = real, 0 = fake
    s_ij | r_ij = 1    ~ N(m_1, sigma2_1)
    s_ij | r_ij = 0    ~ N(m_0, sigma2_0)
    constraint: m_1 > m_0 (enforced by swapping labels; 0 swaps in all 65 paper runs)

Sampling order (paper, Inference): r -> pi -> m_1, m_0 -> swap -> sigma2_1, sigma2_0.
Weights = mean of r over the iterations after burn-in = estimate of P(r_ij = 1 | s).
"""

import numpy as np
from scipy.stats import norm

# Priors I chose (final_paper.tex, Methods)
PRIOR_BETA_A = 840.0  # Beta(a, b) on pi
PRIOR_BETA_B = 160.0
PRIOR_M_MEAN = 0.0  # Normal prior on m_1 and m_0
PRIOR_M_VAR = 10.0
PRIOR_IG_A = 2.0  # Inverse-Gamma(a, b) on each variance (sigma2_1 and sigma2_0)
PRIOR_IG_B = 0.1


def sample_r(s: np.ndarray, pi: float, m1: float, m0: float, sigma2_gen: float, sigma2_fake: float,
             rng: np.random.Generator) -> np.ndarray:
    """Draw every r_ij from its complete conditional. Returns an int array (0/1), same length as s."""
    log_prior_genuine = np.log(pi)
    log_prior_fake = np.log(1 - pi)
    log_posterior_genuine = log_prior_genuine + norm.logpdf(s, loc=m1, scale=np.sqrt(sigma2_gen))
    log_posterior_fake = log_prior_fake + norm.logpdf(s, loc=m0, scale=np.sqrt(sigma2_fake))
    log_normalizer = np.logaddexp(log_posterior_genuine, log_posterior_fake)
    probs = np.exp(log_posterior_genuine - log_normalizer)
    r = rng.binomial(1, probs)
    return r


def sample_pi(r: np.ndarray, rng: np.random.Generator, prior_a: float, prior_b: float) -> float:
    """Draw pi from its complete conditional (Beta)."""
    # TODO 1: count genuine edges and fake edges
    num_genuine = np.sum(r)
    num_fake = len(r) - num_genuine
    # TODO 2: draw pi from the Beta posterior (my conditional from the docstring)
    a_post = prior_a + num_genuine
    b_post = prior_b + num_fake
    pi = rng.beta(a_post, b_post)
    return pi

def sample_m(s: np.ndarray, r: np.ndarray, sigma2_gen: float, sigma2_fake: float,
             rng: np.random.Generator) -> tuple[float, float]:
    """Draw m_1 (genuine mean) and m_0 (fake mean). Returns (m1, m0)."""
    # TODO 1: scores of edges flagged genuine; scores of edges flagged fake
    s_genuine = s[r == 1]
    s_fake = s[r == 0]
    # TODO 2: for each group, the posterior mean and variance (my derivation; HW1 sample_mu
    #         had likelihood variance 1 -- here it is sigma2)
    n_genuine = len(s_genuine)
    n_fake = len(s_fake)
    # Posterior parameters for m1
    post_var_m1 = 1 / (n_genuine / sigma2_gen + 1 / PRIOR_M_VAR)
    post_mean_m1 = post_var_m1 * (np.sum(s_genuine) / sigma2_gen + PRIOR_M_MEAN / PRIOR_M_VAR)
    # Posterior parameters for m0
    post_var_m0 = 1 / (n_fake / sigma2_fake + 1 / PRIOR_M_VAR)
    post_mean_m0 = post_var_m0 * (np.sum(s_fake) / sigma2_fake + PRIOR_M_MEAN / PRIOR_M_VAR)
    # TODO 3: draw m1 and m0
    m1 = rng.normal(loc=post_mean_m1, scale=np.sqrt(post_var_m1))
    m0 = rng.normal(loc=post_mean_m0, scale=np.sqrt(post_var_m0))
    return m1, m0


def swap_labels(m1, m0, r, pi):
    if m1 <= m0:
        return m0, m1, 1 - r, 1 - pi

    return m1, m0, r, pi


def sample_sigma2(s: np.ndarray, r: np.ndarray, m1: float, m0: float,
                  rng: np.random.Generator) -> float:
    """Draw the shared variance sigma2 from its Inverse-Gamma conditional."""
    is_gen = (r == 1)
    is_fake = ~is_gen
    s_gen = s[is_gen]
    s_fake = s[is_fake]
    ss_gen = np.sum((s_gen - m1)**2)
    ss_fake = np.sum((s_fake - m0)**2)
    a_gen = PRIOR_IG_A + len(s_gen)/2
    b_gen = PRIOR_IG_B + 0.5 * ss_gen
    a_fake = PRIOR_IG_A + len(s_fake)/2
    b_fake = PRIOR_IG_B + 0.5 * ss_fake
    sigma2_gen  = 1 / rng.gamma(shape=a_gen, scale=1 / b_gen)
    sigma2_fake = 1 / rng.gamma(shape=a_fake, scale=1 / b_fake)
    return sigma2_gen, sigma2_fake

def gibbs_edges(s: np.ndarray, n_iters: int = 2000, burn_in: int = 500,
                seed: int = 0, prior_beta_a: float = 1.0, prior_beta_b: float = 1.0) -> dict:
    """Run the sampler on the edge scores s (shape (n,)).

    Returns a dict with:
        "weights": average of r over the kept samples (one per edge) = estimate of P(r_ij = 1 | s)
        "m1", "m0", "sigma2", "pi": traces (lists), for checking convergence
    """
    rng = np.random.default_rng(seed)
    # TODO 1: starting values for r, pi, m1, m0, sigma2
    r = rng.binomial(n=1, p=0.5, size=len(s))
    m1 = np.quantile(s, 0.75)
    m0 = np.quantile(s, 0.25)
    sigma2_gen = max(np.var(s), 1e-6)
    sigma2_fake = max(np.var(s), 1e-6)
    pi = 0.5
    # TODO 2: storage for traces and for the running sum of r
    traces = {"m1": [], "m0": [], "sigma2": [], "pi": []}
    running_sum_r = np.zeros_like(r)
    # TODO 3: loop n_iters times, in my order: r -> pi -> m -> swap -> sigma2
    for i in range(n_iters):
        r = sample_r(s, pi, m1, m0, sigma2_gen, sigma2_fake, rng)
        pi = sample_pi(r, rng, prior_beta_a, prior_beta_b)
        m1, m0 = sample_m(s, r, sigma2_gen, sigma2_fake, rng)
        m1, m0, r, pi = swap_labels(m1, m0, r, pi)
        sigma2_gen, sigma2_fake = sample_sigma2(s, r, m1, m0, rng)
        # Record traces
        traces["m1"].append(m1)
        traces["m0"].append(m0)
        traces["sigma2"].append((sigma2_gen, sigma2_fake))
        traces["pi"].append(pi)
        # After burn-in, add to running sum of r
        if i >= burn_in:
            running_sum_r += r
    # Compute weights as the average of r over the kept samples
    weights = running_sum_r / (n_iters - burn_in)
    return {"weights": weights, "m1": traces["m1"], "m0": traces["m0"], "sigma2": traces["sigma2"], "pi": traces["pi"]}
    # TODO 4: after burn_in, add r to the running sum; always record the traces
    # TODO 5: weights = running sum / number of kept samples


if __name__ == "__main__":
    # Synthetic check (no real data yet):
    # TODO 1: make 900 "genuine" scores from N(0.3, 0.1^2) and 100 "fake" from N(0.05, 0.1^2)
    rng_data = np.random.default_rng(123)

    s_genuine = rng_data.normal(loc=0.3, scale=0.1, size=900)
    s_fake = rng_data.normal(loc=0.05, scale=0.03, size=100)
    s = np.concatenate([s_genuine, s_fake])
    # TODO 2: run gibbs_edges on them
    burn_in = 500
    results = gibbs_edges(s, n_iters=2000, burn_in=burn_in, seed=0) 
    # TODO 3: print the average of m1, m0, sigma2, pi after burn-in
    #         expect roughly m1 = 0.3, m0 = 0.05, sigma2 = 0.01, pi = 0.9
    print("Average values after burn-in:")
    print(f"m1: {np.mean(results['m1'][burn_in:]):.4f}")
    print(f"m0: {np.mean(results['m0'][burn_in:]):.4f}")
    print(f"sigma2: {np.mean([x[0] for x in results['sigma2'][burn_in:]]):.4f}")
    print(f"pi: {np.mean(results['pi'][burn_in:]):.4f}")
    weights_genuine = results['weights'][:900]
    weights_fake = results['weights'][900:1000]
    print(f"Mean weight of genuine scores: {np.mean(weights_genuine):.4f}")
    print(f"Mean weight of fake scores: {np.mean(weights_fake):.4f}")
