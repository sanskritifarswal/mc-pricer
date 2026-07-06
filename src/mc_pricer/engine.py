"""Vectorized Geometric Brownian Motion (GBM) Monte Carlo simulation engine."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from mc_pricer.utils import time_it

logger = logging.getLogger("mc_pricer.engine")


class GBMEngine:
    """Simulates underlying asset price paths under Geometric Brownian Motion.

    The engine generates full sample paths of the risk-neutral GBM
    stochastic differential equation:

        dS_t = r * S_t * dt + sigma * S_t * dW_t

    via the exact log-normal discretization (which carries no discretization
    bias, independent of step size):

        S_{t+dt} = S_t * exp((r - 0.5 * sigma^2) * dt + sigma * sqrt(dt) * Z)

    Path generation is fully vectorized across both the path and time-step
    dimensions using NumPy array operations; no Python-level loops are used
    across paths or time steps.

    Attributes:
        s0: Initial asset price.
        r: Risk-free interest rate (annualized, continuously compounded).
        sigma: Volatility of the underlying asset (annualized).
        maturity: Time to maturity, in years.
        n_steps: Number of discrete time steps between 0 and maturity.
        n_paths: Number of simulated Monte Carlo paths.
        antithetic: Whether antithetic variates variance reduction is enabled.
        seed: Seed used to construct the reproducible random number generator.
    """

    def __init__(
        self,
        s0: float,
        r: float,
        sigma: float,
        maturity: float,
        n_steps: int,
        n_paths: int,
        antithetic: bool = False,
        seed: Optional[int] = None,
    ) -> None:
        """Initializes the GBM simulation engine.

        Args:
            s0: Initial underlying asset price. Must be positive.
            r: Risk-free interest rate (continuously compounded, annualized).
            sigma: Annualized volatility of the underlying. Must be positive.
            maturity: Time to maturity, in years. Must be positive.
            n_steps: Number of time steps used to discretize [0, maturity].
                Must be positive.
            n_paths: Number of Monte Carlo sample paths to simulate. Must be
                positive.
            antithetic: If True, uses antithetic variates for variance
                reduction, pairing each standard normal draw Z with its
                mirror image -Z.
            seed: Optional seed for the underlying `np.random.Generator`,
                guaranteeing strict statistical reproducibility.

        Raises:
            ValueError: If s0, sigma, maturity, n_steps, or n_paths are
                non-positive.
        """
        if s0 <= 0:
            raise ValueError(f"s0 must be positive, got {s0}")
        if sigma <= 0:
            raise ValueError(f"sigma must be positive, got {sigma}")
        if maturity <= 0:
            raise ValueError(f"maturity must be positive, got {maturity}")
        if n_steps <= 0:
            raise ValueError(f"n_steps must be positive, got {n_steps}")
        if n_paths <= 0:
            raise ValueError(f"n_paths must be positive, got {n_paths}")

        self.s0 = s0
        self.r = r
        self.sigma = sigma
        self.maturity = maturity
        self.n_steps = n_steps
        self.n_paths = n_paths
        self.antithetic = antithetic
        self.seed = seed
        self._rng: np.random.Generator = np.random.default_rng(seed)

        logger.debug(
            "Initialized GBMEngine(s0=%.4f, r=%.4f, sigma=%.4f, T=%.4f, "
            "steps=%d, paths=%d, antithetic=%s, seed=%s)",
            s0,
            r,
            sigma,
            maturity,
            n_steps,
            n_paths,
            antithetic,
            seed,
        )

    @property
    def dt(self) -> float:
        """float: Length of a single simulation time step, in years."""
        return self.maturity / self.n_steps

    @property
    def T(self) -> float:  # noqa: N802 - conventional quant-finance notation
        """float: Alias for `maturity`, following standard quant notation."""
        return self.maturity

    @property
    def half_paths(self) -> int:
        """int: Number of independent draws before antithetic mirroring.

        Equal to `ceil(n_paths / 2)`. When `antithetic` is enabled, path `i`
        (for `i < n_paths - half_paths`) is the antithetic mirror of path
        `i + half_paths`; this offset is the single source of truth shared
        with `BaseOption`'s standard-error calculation so the two stay in
        sync.
        """
        return (self.n_paths + 1) // 2

    def _draw_standard_normals(self) -> np.ndarray:
        """Draws the standard normal shocks used to build Brownian increments.

        When antithetic variates are enabled, only `half_paths` independent
        draws are generated; the remaining rows are their exact mirror
        images (-Z). The result is concatenated and truncated to exactly
        `n_paths` rows.

        Returns:
            np.ndarray: Array of shape (n_paths, n_steps) of standard normal
            draws.
        """
        if self.antithetic:
            z_half = self._rng.standard_normal(size=(self.half_paths, self.n_steps))
            z = np.concatenate([z_half, -z_half], axis=0)[: self.n_paths]
        else:
            z = self._rng.standard_normal(size=(self.n_paths, self.n_steps))
        return z

    @time_it
    def simulate_paths(self) -> np.ndarray:
        """Generates full GBM asset price sample paths.

        Fully vectorized: the entire (n_paths x n_steps) grid of log-return
        increments is generated and cumulatively summed in a single set of
        NumPy operations, with no Python-level looping across paths or time
        steps.

        Returns:
            np.ndarray: Array of shape (n_paths, n_steps + 1) where column 0
            equals `s0` for every path and column j holds the simulated
            asset price at time `j * dt`.
        """
        z = self._draw_standard_normals()

        drift = (self.r - 0.5 * self.sigma**2) * self.dt
        diffusion = self.sigma * np.sqrt(self.dt) * z
        log_increments = drift + diffusion

        cumulative_log_returns = np.cumsum(log_increments, axis=1)
        log_paths = np.hstack([np.zeros((self.n_paths, 1)), cumulative_log_returns])

        paths = self.s0 * np.exp(log_paths)

        logger.info(
            "Simulated %d paths x %d steps (antithetic=%s)",
            self.n_paths,
            self.n_steps,
            self.antithetic,
        )
        return paths
