# mc-pricer

A production-grade Monte Carlo option pricing engine built on Geometric Brownian Motion (GBM), with fully vectorized NumPy path generation, antithetic variance reduction, and closed-form Black-Scholes-Merton validation.

## 1. Mathematical Formulations

### 1.1 The GBM Stochastic Differential Equation

The underlying asset price $S_t$ evolves under the risk-neutral measure according to:

$$
dS_t = r\,S_t \, dt + \sigma\,S_t \, dW_t
$$

where $r$ is the risk-free rate, $\sigma$ is volatility, and $W_t$ is a standard Brownian motion.

### 1.2 Discretized Integration Step

Rather than an Euler-Maruyama approximation, the engine ([engine.py](src/mc_pricer/engine.py)) uses the **exact** log-normal solution of the SDE, which carries zero discretization bias regardless of step size $\Delta t$:

$$
S_{t + \Delta t} = S_t \cdot \exp\!\left[\left(r - \tfrac{1}{2}\sigma^2\right)\Delta t \;+\; \sigma\sqrt{\Delta t}\,Z\right], \qquad Z \sim \mathcal{N}(0, 1)
$$

Applied recursively across the full time grid, the terminal log-price is a cumulative sum of i.i.d. Gaussian increments — which is what allows the entire path matrix to be built via a single vectorized `cumsum`, with no Python-level loop over time steps.

### 1.3 Antithetic Variates

For each independent draw $Z$, the engine additionally evaluates the mirrored draw $-Z$, halving the number of independent random draws required:

$$
\hat{V}_{\text{anti}} = \frac{1}{2}\Big(f(Z) + f(-Z)\Big)
$$

Since $Z$ and $-Z$ are perfectly negatively correlated, pairing them cancels first-order sampling noise for payoffs that are (locally) monotonic in $Z$, reducing the variance of the price estimator without any increase in the number of independent normal draws.

Because antithetic pairs are correlated by construction, treating all `n_paths` discounted payoffs as i.i.d. would understate the true variance reduction. [`BaseOption._antithetic_standard_error`](src/mc_pricer/options.py) instead averages each pair $\big(\text{payoff}(Z_i) + \text{payoff}(-Z_i)\big)/2$ *before* computing the sample standard deviation, so the reported standard error correctly reflects the reduced-variance estimator rather than the raw sample count.

### 1.4 Central Limit Theorem & Error Scaling

The Monte Carlo price estimator is the discounted sample mean of $N$ simulated payoffs:

$$
\hat{C}_N = e^{-rT} \cdot \frac{1}{N}\sum_{i=1}^{N} \text{payoff}\!\left(S_T^{(i)}\right)
$$

By the Central Limit Theorem, as $N \to \infty$:

$$
\sqrt{N}\left(\hat{C}_N - C\right) \;\xrightarrow{d}\; \mathcal{N}\!\left(0,\ \sigma_{\text{payoff}}^2\right)
$$

so the standard error of the estimator shrinks at the canonical Monte Carlo rate:

$$
\text{SE}\!\left(\hat{C}_N\right) = \frac{\sigma_{\text{payoff}}}{\sqrt{N}} = O\!\left(\frac{1}{\sqrt{N}}\right)
$$

This is why quadrupling the path count only halves the error — and why variance reduction techniques (§1.3) that shrink $\sigma_{\text{payoff}}$ itself are far more valuable than brute-force scaling of $N$.

## 2. Performance Matrix

Benchmarked locally for a European call ($S_0=100$, $K=100$, $T=1$, $r=5\%$, $\sigma=20\%$, 252 steps, seed=42) against the analytical Black-Scholes price of **10.450584**:

| Paths | Method | Time (ms) | MC Price | Abs. Error | Rel. Error |
|---:|:---|---:|---:|---:|---:|
| 10,000 | Standard MC | 27.90 | 10.5575 | 0.1069 | 1.023% |
| 10,000 | Antithetic MC | 24.49 | 10.2988 | 0.1518 | 1.453% |
| 100,000 | Standard MC | 281.68 | 10.4829 | 0.0323 | 0.309% |
| 100,000 | Antithetic MC | 257.65 | 10.4333 | 0.0173 | 0.165% |
| 1,000,000 | Standard MC | 5,944.61 | 10.4648 | 0.0142 | 0.136% |
| 1,000,000 | Antithetic MC | 4,601.45 | 10.4565 | 0.0059 | 0.056% |

At 100K and 1M paths, antithetic variates deliver **both** a lower wall-clock time (fewer independent RNG draws) and roughly half the pricing error against the analytical benchmark. At 10,000 paths the antithetic run happens to land slightly further from the analytical price on this particular seed — a reminder that variance reduction lowers the *standard error* of the estimator asymptotically, it does not guarantee every single realization beats the naive estimator.

## 3. Local Dev Setup

Dependencies are managed with [Poetry](https://python-poetry.org/).

```bash
# 1. Clone and enter the repo
git clone <repo-url>
cd mc-pricer

# 2. Install dependencies into an isolated virtualenv
poetry install

# 3. Run the test suite
poetry run pytest -v

# 4. Run the CLI pricer
poetry run python main.py --option-type asian_call --s0 100 --k 100 --paths 100000 --steps 252 --antithetic
```

Other supported `--option-type` values: `call`, `put`, `asian_call`, `barrier_call` (the latter requires `--barrier <level>`). Run `poetry run python main.py --help` for the full flag list.
