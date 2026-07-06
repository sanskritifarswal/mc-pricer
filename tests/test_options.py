"""Unit tests for the mc_pricer GBM engine, option contracts, and analytics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pytest

from mc_pricer.analytical import black_scholes_call_price, black_scholes_put_price
from mc_pricer.engine import GBMEngine
from mc_pricer.options import (
    AsianCallOption,
    EuropeanCallOption,
    EuropeanPutOption,
    UpAndOutBarrierCallOption,
)

EngineFactory = Callable[..., GBMEngine]


@dataclass(frozen=True)
class MarketParams:
    """Immutable snapshot of a standard market environment.

    Attributes:
        s0: Initial underlying asset price.
        k: Strike price.
        t: Time to maturity, in years.
        r: Risk-free interest rate.
        sigma: Volatility of the underlying asset.
        seed: Default RNG seed for reproducible draws.
    """

    s0: float
    k: float
    t: float
    r: float
    sigma: float
    seed: int


@pytest.fixture
def market() -> MarketParams:
    """Standard market environment (S0=100, K=100, r=5%, sigma=20%, T=1y)
    shared across the test suite so every test prices under identical
    assumptions."""
    return MarketParams(s0=100.0, k=100.0, t=1.0, r=0.05, sigma=0.20, seed=42)


@pytest.fixture
def make_engine(market: MarketParams) -> EngineFactory:
    """Factory fixture producing `GBMEngine` instances under the shared
    `market` environment, letting individual tests vary only what matters
    to them (path/step count, antithetic flag, seed).

    Args:
        market: The standard market environment fixture.

    Returns:
        Callable[..., GBMEngine]: A factory accepting `n_paths`, `n_steps`,
        and optional `antithetic`/`seed` overrides.
    """

    def _make(
        n_paths: int,
        n_steps: int,
        antithetic: bool = False,
        seed: Optional[int] = None,
    ) -> GBMEngine:
        return GBMEngine(
            s0=market.s0,
            r=market.r,
            sigma=market.sigma,
            maturity=market.t,
            n_steps=n_steps,
            n_paths=n_paths,
            antithetic=antithetic,
            seed=market.seed if seed is None else seed,
        )

    return _make


@pytest.fixture
def engine(make_engine: EngineFactory) -> GBMEngine:
    """A small, fast GBMEngine under the standard market environment, for
    shape/sanity tests that don't need convergence-grade path counts."""
    return make_engine(n_paths=20_000, n_steps=50)


class TestGBMEngine:
    """Tests for the vectorized GBM path-simulation engine."""

    def test_simulate_paths_shape(self, engine: GBMEngine) -> None:
        paths = engine.simulate_paths()
        assert paths.shape == (20_000, 51)

    def test_initial_price_column(self, engine: GBMEngine, market: MarketParams) -> None:
        paths = engine.simulate_paths()
        assert np.allclose(paths[:, 0], market.s0)

    def test_prices_are_positive(self, engine: GBMEngine) -> None:
        paths = engine.simulate_paths()
        assert np.all(paths > 0)

    def test_reproducibility_with_seed(self, make_engine: EngineFactory) -> None:
        engine_a = make_engine(n_paths=100, n_steps=10, seed=7)
        engine_b = make_engine(n_paths=100, n_steps=10, seed=7)
        np.testing.assert_array_equal(engine_a.simulate_paths(), engine_b.simulate_paths())

    def test_antithetic_variates_are_mirrored(self, make_engine: EngineFactory) -> None:
        """The second half of the standard-normal draw matrix must be the
        exact negation of the first half when antithetic variates are on."""
        engine_anti = make_engine(n_paths=10, n_steps=5, antithetic=True, seed=1)
        z = engine_anti._draw_standard_normals()
        half = z.shape[0] // 2
        np.testing.assert_allclose(z[:half], -z[half : 2 * half])

    def test_invalid_parameters_raise(self, market: MarketParams) -> None:
        with pytest.raises(ValueError):
            GBMEngine(s0=-1, r=market.r, sigma=market.sigma, maturity=market.t, n_steps=10, n_paths=10)
        with pytest.raises(ValueError):
            GBMEngine(s0=market.s0, r=market.r, sigma=market.sigma, maturity=market.t, n_steps=0, n_paths=10)


class TestEuropeanOptions:
    """Tests for European call/put payoff logic and MC-vs-analytical convergence."""

    def test_call_payoff_is_never_negative(self, engine: GBMEngine, market: MarketParams) -> None:
        paths = engine.simulate_paths()
        payoff = EuropeanCallOption(strike=market.k).payoff(paths)
        assert np.all(payoff >= 0)

    def test_put_call_parity_holds_approximately(
        self, make_engine: EngineFactory, market: MarketParams
    ) -> None:
        engine_c = make_engine(n_paths=200_000, n_steps=100, antithetic=True)
        engine_p = make_engine(n_paths=200_000, n_steps=100, antithetic=True)
        call_price = EuropeanCallOption(strike=market.k).price(engine_c)
        put_price = EuropeanPutOption(strike=market.k).price(engine_p)

        parity_lhs = call_price - put_price
        parity_rhs = market.s0 - market.k * np.exp(-market.r * market.t)
        assert parity_lhs == pytest.approx(parity_rhs, abs=0.5)

    @pytest.mark.parametrize("antithetic", [False, True])
    def test_mc_call_converges_to_black_scholes(
        self, make_engine: EngineFactory, market: MarketParams, antithetic: bool
    ) -> None:
        """High path-count MC call price must match BSM within 1% relative tolerance."""
        mc_engine = make_engine(n_paths=100_000, n_steps=252, antithetic=antithetic)
        option = EuropeanCallOption(strike=market.k)
        mc_price = option.price(mc_engine)

        analytical_price = black_scholes_call_price(
            market.s0, market.k, market.t, market.r, market.sigma
        )

        relative_error = abs(mc_price - analytical_price) / analytical_price
        assert relative_error < 0.01, (
            f"MC price {mc_price:.4f} deviates from BSM price "
            f"{analytical_price:.4f} by {relative_error:.2%}, exceeding 1% tolerance"
        )

    def test_mc_put_converges_to_black_scholes(
        self, make_engine: EngineFactory, market: MarketParams
    ) -> None:
        mc_engine = make_engine(n_paths=100_000, n_steps=252, antithetic=True)
        option = EuropeanPutOption(strike=market.k)
        mc_price = option.price(mc_engine)
        analytical_price = black_scholes_put_price(
            market.s0, market.k, market.t, market.r, market.sigma
        )

        relative_error = abs(mc_price - analytical_price) / analytical_price
        assert relative_error < 0.01

    def test_antithetic_standard_error_is_lower_than_standard(
        self, make_engine: EngineFactory, market: MarketParams
    ) -> None:
        """The paired-average standard error under antithetic variates must be
        meaningfully lower than the naive i.i.d. standard error for the same
        path count and seed -- guards against silently regressing to the
        old, statistically incorrect formula that ignored pair correlation."""
        standard_engine = make_engine(n_paths=100_000, n_steps=252, antithetic=False)
        antithetic_engine = make_engine(n_paths=100_000, n_steps=252, antithetic=True)

        option_standard = EuropeanCallOption(strike=market.k)
        option_standard.price(standard_engine)
        option_antithetic = EuropeanCallOption(strike=market.k)
        option_antithetic.price(antithetic_engine)

        assert option_antithetic.standard_error < 0.8 * option_standard.standard_error

    @pytest.mark.parametrize("n_paths", [9999, 10000, 10001])
    def test_antithetic_standard_error_handles_odd_and_even_paths(
        self, market: MarketParams, n_paths: int
    ) -> None:
        """The paired standard-error computation must not crash or produce
        NaN/inf regardless of whether n_paths is even or odd."""
        mc_engine = GBMEngine(
            s0=market.s0, r=market.r, sigma=market.sigma, maturity=market.t,
            n_steps=50, n_paths=n_paths, antithetic=True, seed=market.seed,
        )
        option = EuropeanCallOption(strike=market.k)
        option.price(mc_engine)

        assert option.standard_error is not None
        assert np.isfinite(option.standard_error)
        assert option.standard_error > 0


class TestAsianOption:
    """Tests for the arithmetic-average Asian call option."""

    def test_asian_payoff_never_negative(self, engine: GBMEngine, market: MarketParams) -> None:
        paths = engine.simulate_paths()
        payoff = AsianCallOption(strike=market.k).payoff(paths)
        assert np.all(payoff >= 0)

    def test_asian_price_below_european_price(
        self, make_engine: EngineFactory, market: MarketParams
    ) -> None:
        """Averaging reduces effective volatility, so the Asian call must be
        cheaper than the equivalent European call under identical paths."""
        mc_engine_asian = make_engine(n_paths=50_000, n_steps=100, antithetic=True)
        mc_engine_euro = make_engine(n_paths=50_000, n_steps=100, antithetic=True)
        asian_price = AsianCallOption(strike=market.k).price(mc_engine_asian)
        euro_price = EuropeanCallOption(strike=market.k).price(mc_engine_euro)

        assert asian_price < euro_price


class TestBarrierOption:
    """Tests for the up-and-out barrier call option."""

    def test_barrier_payoff_zero_when_breached(self) -> None:
        paths = np.array(
            [
                [100.0, 105.0, 150.0, 120.0],
                [100.0, 101.0, 102.0, 103.0],
            ]
        )
        option = UpAndOutBarrierCallOption(strike=100.0, barrier=140.0)
        payoff = option.payoff(paths)

        assert payoff[0] == 0.0
        assert payoff[1] == pytest.approx(3.0)

    def test_barrier_price_is_cheaper_than_vanilla_call(
        self, make_engine: EngineFactory, market: MarketParams
    ) -> None:
        """A knock-out barrier call can never be worth more than the vanilla call."""
        mc_engine_barrier = make_engine(n_paths=50_000, n_steps=100, antithetic=True)
        mc_engine_vanilla = make_engine(n_paths=50_000, n_steps=100, antithetic=True)
        barrier_price = UpAndOutBarrierCallOption(strike=market.k, barrier=130.0).price(
            mc_engine_barrier
        )
        vanilla_price = EuropeanCallOption(strike=market.k).price(mc_engine_vanilla)

        assert barrier_price <= vanilla_price

    def test_invalid_barrier_raises(self, market: MarketParams) -> None:
        with pytest.raises(ValueError):
            UpAndOutBarrierCallOption(strike=market.k, barrier=-10)


class TestBlackScholesAnalytical:
    """Sanity checks for the closed-form Black-Scholes-Merton formulas."""

    def test_call_price_matches_known_value(self, market: MarketParams) -> None:
        price = black_scholes_call_price(
            s0=market.s0, k=market.k, maturity=market.t, r=market.r, sigma=market.sigma
        )
        assert price == pytest.approx(10.4506, abs=0.01)

    def test_put_call_parity_analytical(self, market: MarketParams) -> None:
        call = black_scholes_call_price(market.s0, market.k, market.t, market.r, market.sigma)
        put = black_scholes_put_price(market.s0, market.k, market.t, market.r, market.sigma)
        assert call - put == pytest.approx(
            market.s0 - market.k * np.exp(-market.r * market.t), abs=1e-8
        )
