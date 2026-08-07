"""
Generates convergence_plot.png: shows the Monte Carlo estimate approaching the
exact Black-Scholes price as the number of simulations grows, with a shrinking
confidence band. This is the law of large numbers + central limit theorem,
made visible.
"""

import numpy as np
import matplotlib.pyplot as plt
from monte_carlo_pricing import black_scholes_call

S0, K, r, sigma, T = 100.0, 105.0, 0.05, 0.20, 1.0
exact = black_scholes_call(S0, K, r, sigma, T)

rng = np.random.default_rng(seed=1)
n_max = 100_000

# Simulate once, then look at the running average as n grows.
Z = rng.standard_normal(n_max)
ST = S0 * np.exp((r - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * Z)
discounted = np.exp(-r * T) * np.maximum(ST - K, 0.0)

running_mean = np.cumsum(discounted) / np.arange(1, n_max + 1)
# Running standard error (CLT): std / sqrt(n).
running_std = np.array([discounted[:i].std(ddof=1) for i in range(100, n_max + 1, 500)])
ns = np.arange(100, n_max + 1, 500)
running_se = running_std / np.sqrt(ns)
running_mean_sampled = running_mean[ns - 1]

fig, ax = plt.subplots(figsize=(9, 5.2))

ax.axhline(exact, color="#c0392b", lw=1.6, ls="--",
           label=f"Black-Scholes exact = {exact:.4f}")
ax.plot(ns, running_mean_sampled, color="#1f3a5f", lw=1.3,
        label="Monte Carlo running estimate")
# 95% confidence band = estimate +/- 1.96 * standard error.
ax.fill_between(ns,
                running_mean_sampled - 1.96 * running_se,
                running_mean_sampled + 1.96 * running_se,
                color="#1f3a5f", alpha=0.15, label="95% confidence band")

ax.set_xlabel("Number of simulations  (n)")
ax.set_ylabel("Estimated call price")
ax.set_title("Monte Carlo convergence to the Black-Scholes price")
ax.set_ylim(exact - 0.6, exact + 0.6)
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("convergence_plot.png", dpi=140)
print("Saved convergence_plot.png")
