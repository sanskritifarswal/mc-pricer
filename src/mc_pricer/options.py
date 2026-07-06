"""Option contract definitions: payoff logic and Monte Carlo pricing."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Optional, Tuple

import numpy as np

from mc_pricer.engine import GBMEngine

logger = logging.getLogger("mc_pricer.options")


class BaseOption(ABC):
    """Abstract base class for all option contracts priced via Monte Carlo.

    Attributes:
        strike: The option's strike price.
        standard_error: Standard error of the most recent Monte Carlo price
            estimate. `None` until `price` has been called at least once.
    """

    def __init__(self, strike: float) -> None:
        """Initializes the option contract.

        Args:
            strike: Strike price of the option. Must be positive.

        Raises:
            ValueError: If strike is non-positive.
        """
        if strike <= 0:
            raise ValueError(f"strike must be positive, got {strike}")
        self.strike = strike
        self.standard_error: Optional[float] = None

    @abstractmethod
    def payoff(self, paths: np.ndarray) -> np.ndarray:
        """Computes the per-path, undiscounted payoff.

        Args:
            paths: Simulated asset price paths of shape
                (n_paths, n_steps + 1), as produced by
                `GBMEngine.simulate_paths`.

        Returns:
            np.ndarray: 1-D array of shape (n_paths,) holding the
            undiscounted payoff of each simulated path.
        """
        raise NotImplementedError

    @abstractmethod
    def price(self, engine: GBMEngine) -> float:
        """Prices the option via Monte Carlo simulation using `engine`.

        Args:
            engine: A configured `GBMEngine` instance used to simulate the
                underlying asset price paths.

        Returns:
            float: The discounted Monte Carlo price estimate.
        """
        raise NotImplementedError

    @staticmethod
    def _antithetic_standard_error(discounted: np.ndarray, half_paths: int) -> float:
        """Computes the standard error of the mean under antithetic pairing.

        Antithetic path `i` and path `i + half_paths` are built from
        negatively-correlated draws (Z and -Z) and are therefore not
        independent samples: treating the full array as i.i.d. (as a naive
        `std(x) / sqrt(n)` would) understates the true variance reduction.
        Instead, each pair is averaged first -- cancelling the correlated
        noise -- and the standard error is computed over those `n // 2`
        (approximately independent) pair-means.

        Args:
            discounted: 1-D array of discounted per-path payoffs, ordered so
                that path `i` and path `i + half_paths` form an antithetic
                pair (matching `GBMEngine`'s draw layout).
            half_paths: Number of independent draws before mirroring, i.e.
                `GBMEngine.half_paths`.

        Returns:
            float: Standard error of the mean, computed over paired averages.
        """
        n_paths = discounted.size
        pair_count = n_paths // 2
        paired_means = (
            discounted[:pair_count] + discounted[half_paths : half_paths + pair_count]
        ) / 2.0

        if n_paths % 2:
            # One independent draw was left unmirrored (odd n_paths); include
            # it as-is rather than discarding a sample.
            paired_means = np.append(paired_means, discounted[half_paths - 1])

        return float(np.std(paired_means, ddof=1) / np.sqrt(paired_means.size))

    @staticmethod
    def _discount_and_aggregate(payoffs: np.ndarray, engine: GBMEngine) -> Tuple[float, float]:
        """Discounts per-path payoffs and aggregates them into price statistics.

        Args:
            payoffs: 1-D array of undiscounted per-path payoffs.
            engine: The `GBMEngine` the payoffs were simulated from, used for
                discounting (`r`, `maturity`) and, when antithetic variates
                are enabled, for the correct paired standard-error formula.

        Returns:
            Tuple[float, float]: `(price, standard_error)`, where `price` is
            the sample mean of the discounted payoffs and `standard_error`
            is the standard error of that mean estimate.
        """
        discounted = np.exp(-engine.r * engine.maturity) * payoffs
        price = float(np.mean(discounted))

        if engine.antithetic:
            standard_error = BaseOption._antithetic_standard_error(discounted, engine.half_paths)
        else:
            standard_error = float(np.std(discounted, ddof=1) / np.sqrt(discounted.size))

        return price, standard_error

    def _price_from_engine(self, engine: GBMEngine) -> float:
        """Shared Monte Carlo pricing routine used by all concrete subclasses.

        Simulates paths from `engine`, computes payoffs via `self.payoff`,
        discounts and aggregates them, records the resulting standard error
        on `self.standard_error`, and logs the outcome.

        Args:
            engine: The GBM simulation engine to draw paths from.

        Returns:
            float: The discounted Monte Carlo price estimate.
        """
        paths = engine.simulate_paths()
        payoffs = self.payoff(paths)
        price, standard_error = self._discount_and_aggregate(payoffs, engine)
        self.standard_error = standard_error

        logger.info(
            "%s priced at %.6f (std_error=%.6f, n_paths=%d)",
            type(self).__name__,
            price,
            standard_error,
            engine.n_paths,
        )
        return price


class EuropeanCallOption(BaseOption):
    """European call option: max(S_T - K, 0), evaluated at maturity only."""

    def payoff(self, paths: np.ndarray) -> np.ndarray:
        """Computes the terminal call payoff.

        Args:
            paths: Simulated paths of shape (n_paths, n_steps + 1).

        Returns:
            np.ndarray: Per-path payoff, max(S_T - K, 0).
        """
        terminal = paths[:, -1]
        return np.maximum(terminal - self.strike, 0.0)

    def price(self, engine: GBMEngine) -> float:
        """Prices the European call via Monte Carlo simulation.

        Args:
            engine: Configured `GBMEngine` instance.

        Returns:
            float: Discounted Monte Carlo price estimate.
        """
        return self._price_from_engine(engine)


class EuropeanPutOption(BaseOption):
    """European put option: max(K - S_T, 0), evaluated at maturity only."""

    def payoff(self, paths: np.ndarray) -> np.ndarray:
        """Computes the terminal put payoff.

        Args:
            paths: Simulated paths of shape (n_paths, n_steps + 1).

        Returns:
            np.ndarray: Per-path payoff, max(K - S_T, 0).
        """
        terminal = paths[:, -1]
        return np.maximum(self.strike - terminal, 0.0)

    def price(self, engine: GBMEngine) -> float:
        """Prices the European put via Monte Carlo simulation.

        Args:
            engine: Configured `GBMEngine` instance.

        Returns:
            float: Discounted Monte Carlo price estimate.
        """
        return self._price_from_engine(engine)


class AsianCallOption(BaseOption):
    """Arithmetic-average Asian call option: max(mean(S_t) - K, 0).

    The arithmetic average is taken over all monitoring dates excluding
    t=0, i.e. over columns 1..n_steps of the simulated path grid.
    """

    def payoff(self, paths: np.ndarray) -> np.ndarray:
        """Computes the arithmetic-average Asian call payoff.

        Args:
            paths: Simulated paths of shape (n_paths, n_steps + 1).

        Returns:
            np.ndarray: Per-path payoff, max(average(S) - K, 0), where the
            average is computed over all post-t0 monitoring dates.
        """
        average_price = paths[:, 1:].mean(axis=1)
        return np.maximum(average_price - self.strike, 0.0)

    def price(self, engine: GBMEngine) -> float:
        """Prices the Asian call via Monte Carlo simulation.

        Args:
            engine: Configured `GBMEngine` instance.

        Returns:
            float: Discounted Monte Carlo price estimate.
        """
        return self._price_from_engine(engine)


class UpAndOutBarrierCallOption(BaseOption):
    """Up-and-out barrier call option.

    Behaves as a standard European call, max(S_T - K, 0), unless the asset
    price hits or exceeds the barrier level at any monitored point along
    the path -- in which case the option knocks out and pays zero.

    Attributes:
        barrier: The knock-out barrier level. Should exceed the strike (and
            the initial price) for a standard up-and-out call to retain
            positive value.
    """

    def __init__(self, strike: float, barrier: float) -> None:
        """Initializes the up-and-out barrier call.

        Args:
            strike: Strike price of the option. Must be positive.
            barrier: Knock-out barrier level. Must be positive.

        Raises:
            ValueError: If strike or barrier are non-positive.
        """
        super().__init__(strike)
        if barrier <= 0:
            raise ValueError(f"barrier must be positive, got {barrier}")
        self.barrier = barrier

    def payoff(self, paths: np.ndarray) -> np.ndarray:
        """Computes the up-and-out barrier call payoff.

        Args:
            paths: Simulated paths of shape (n_paths, n_steps + 1).

        Returns:
            np.ndarray: Per-path payoff; zero for any path whose maximum
            price reaches or exceeds the barrier at any monitored step,
            otherwise max(S_T - K, 0).
        """
        knocked_out = np.any(paths >= self.barrier, axis=1)
        vanilla_payoff = np.maximum(paths[:, -1] - self.strike, 0.0)
        return np.where(knocked_out, 0.0, vanilla_payoff)

    def price(self, engine: GBMEngine) -> float:
        """Prices the up-and-out barrier call via Monte Carlo simulation.

        Args:
            engine: Configured `GBMEngine` instance.

        Returns:
            float: Discounted Monte Carlo price estimate.
        """
        return self._price_from_engine(engine)
