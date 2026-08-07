"""
Monte Carlo Pricing of European Options under the Black-Scholes Model

This module prices a European call option three ways:

    1. Naive Monte Carlo         -- simulate terminal prices, average payoffs
    2. Antithetic variates       -- variance reduction using +Z and -Z pairs
    3. Control variates          -- variance reduction using the known E[S_T]

Each Monte Carlo price is validated against the exact Black-Scholes formula.
"""

import numpy as np
from scipy.stats import norm

# 1. THE EXACT ANSWER: Black-Scholes closed-form formula

def black_scholes_call(S0, K, r, sigma, T):

    d1 = (np.log(S0 / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    # N(d1), N(d2) are standard-normal CDF values.
    return S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


# 2. NAIVE MONTE CARLO

def mc_call_naive(S0, K, r, sigma, T, n_sims, rng):
    """Naive Monte Carlo price of a European call. Returns (price, std_error)."""
    Z = rng.standard_normal(n_sims)
    ST = S0 * np.exp((r - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * Z)
    payoffs = np.maximum(ST - K, 0.0)
    discounted = np.exp(-r * T) * payoffs

    price = discounted.mean()
    std_error = discounted.std(ddof=1) / np.sqrt(n_sims)
    return price, std_error

# 3. ANTITHETIC VARIATES  (variance reduction technique #1)

def mc_call_antithetic(S0, K, r, sigma, T, n_sims, rng):
    """Antithetic-variates price. Uses n_sims draws total (n_sims/2 pairs)."""
    half = n_sims // 2
    Z = rng.standard_normal(half)
    Z_all = np.concatenate([Z, -Z])          # the antithetic pairs

    ST = S0 * np.exp((r - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * Z_all)
    payoffs = np.maximum(ST - K, 0.0)
    discounted = np.exp(-r * T) * payoffs

    pair_means = 0.5 * (discounted[:half] + discounted[half:])
    price = pair_means.mean()
    std_error = pair_means.std(ddof=1) / np.sqrt(half)
    return price, std_error


# 4. CONTROL VARIATES  (variance reduction technique #2)

def mc_call_control(S0, K, r, sigma, T, n_sims, rng):
    """Control-variates price using S_T as the control. Returns (price, std_error)."""
    Z = rng.standard_normal(n_sims)
    ST = S0 * np.exp((r - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * Z)
    discounted_payoff = np.exp(-r * T) * np.maximum(ST - K, 0.0)

    expected_ST = S0 * np.exp(r * T)       

    cov = np.cov(discounted_payoff, ST, ddof=1)
    c_star = cov[0, 1] / cov[1, 1]

    adjusted = discounted_payoff - c_star * (ST - expected_ST)
    price = adjusted.mean()
    std_error = adjusted.std(ddof=1) / np.sqrt(n_sims)
    return price, std_error


# 5. DEMO / SANITY CHECK


if __name__ == "__main__":
    S0, K, r, sigma, T = 100.0, 105.0, 0.05, 0.20, 1.0
    n_sims = 200_000
    rng = np.random.default_rng(seed=42)

    exact = black_scholes_call(S0, K, r, sigma, T)

    p_naive, se_naive = mc_call_naive(S0, K, r, sigma, T, n_sims, rng)
    p_anti,  se_anti  = mc_call_antithetic(S0, K, r, sigma, T, n_sims, rng)
    p_ctrl,  se_ctrl  = mc_call_control(S0, K, r, sigma, T, n_sims, rng)

    print(f"Parameters: S0={S0}, K={K}, r={r}, sigma={sigma}, T={T}, n={n_sims:,}\n")
    print(f"Black-Scholes (exact)   : {exact:.4f}\n")
    print(f"{'Method':<22}{'Price':>10}{'Std error':>12}{'Var. reduction':>16}")
    print("-" * 60)
    print(f"{'Naive MC':<22}{p_naive:>10.4f}{se_naive:>12.5f}{'1.0x (base)':>16}")
    print(f"{'Antithetic variates':<22}{p_anti:>10.4f}{se_anti:>12.5f}"
          f"{(se_naive/se_anti)**2:>14.1f}x")
    print(f"{'Control variates':<22}{p_ctrl:>10.4f}{se_ctrl:>12.5f}"
          f"{(se_naive/se_ctrl)**2:>14.1f}x")
