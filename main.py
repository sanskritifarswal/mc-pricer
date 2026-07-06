#!/usr/bin/env python3
"""Production CLI entry point for the Monte Carlo option pricing engine.

Runs a full simulate -> price -> validate pipeline: it simulates asset
paths under GBM, prices the requested option contract via Monte Carlo,
compares the result against a closed-form Black-Scholes-Merton price when
applicable, and reports absolute/relative error bounds and execution
timing metrics.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from typing import List, Optional

from mc_pricer.analytical import black_scholes_call_price, black_scholes_put_price
from mc_pricer.engine import GBMEngine
from mc_pricer.options import (
    AsianCallOption,
    BaseOption,
    EuropeanCallOption,
    EuropeanPutOption,
    UpAndOutBarrierCallOption,
)
from mc_pricer.utils import configure_logging, time_it

logger = configure_logging(logging.INFO)

_OPTION_CHOICES = ("call", "put", "asian_call", "barrier_call")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parses command-line arguments for the Monte Carlo pricing pipeline.

    Args:
        argv: Optional list of argument strings; defaults to `sys.argv[1:]`.

    Returns:
        argparse.Namespace: The parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(
        description="Monte Carlo Option Pricing Engine (Geometric Brownian Motion).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--s0", type=float, default=100.0, help="Initial asset price.")
    parser.add_argument("--k", type=float, default=100.0, help="Strike price.")
    parser.add_argument("--t", type=float, default=1.0, help="Time to maturity, in years.")
    parser.add_argument("--r", type=float, default=0.05, help="Risk-free interest rate.")
    parser.add_argument("--sigma", type=float, default=0.20, help="Volatility of the underlying.")
    parser.add_argument(
        "--paths", type=int, default=100_000, help="Number of Monte Carlo paths."
    )
    parser.add_argument("--steps", type=int, default=252, help="Number of time steps.")
    parser.add_argument(
        "--option-type",
        type=str,
        default="call",
        choices=_OPTION_CHOICES,
        help="Option contract type to price.",
    )
    parser.add_argument(
        "--barrier",
        type=float,
        default=None,
        help="Barrier level (required for --option-type=barrier_call).",
    )
    parser.add_argument(
        "--antithetic",
        action="store_true",
        help="Enable antithetic variates variance reduction.",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for reproducibility.")
    return parser.parse_args(argv)


def build_option(args: argparse.Namespace) -> BaseOption:
    """Constructs the option contract instance requested via CLI arguments.

    Args:
        args: Parsed CLI arguments from `parse_args`.

    Returns:
        BaseOption: The constructed option contract.

    Raises:
        ValueError: If `--option-type=barrier_call` is selected without a
            `--barrier` value.
    """
    if args.option_type == "call":
        return EuropeanCallOption(strike=args.k)
    if args.option_type == "put":
        return EuropeanPutOption(strike=args.k)
    if args.option_type == "asian_call":
        return AsianCallOption(strike=args.k)
    if args.option_type == "barrier_call":
        if args.barrier is None:
            raise ValueError("--barrier is required when --option-type=barrier_call")
        return UpAndOutBarrierCallOption(strike=args.k, barrier=args.barrier)
    raise ValueError(f"Unsupported option type: {args.option_type}")  # pragma: no cover


@dataclass(frozen=True)
class PricingResult:
    """Container for the results of a single pricing run.

    Attributes:
        mc_price: The Monte Carlo price estimate.
        standard_error: Standard error of the Monte Carlo estimate.
        analytical_price: Closed-form price, if available for this contract.
        absolute_error: |mc_price - analytical_price|, if applicable.
        relative_error: absolute_error / analytical_price, if applicable.
    """

    mc_price: float
    standard_error: Optional[float]
    analytical_price: Optional[float]
    absolute_error: Optional[float]
    relative_error: Optional[float]


@time_it
def run_pricing_pipeline(args: argparse.Namespace) -> PricingResult:
    """Executes the full simulate -> price -> validate pipeline.

    Args:
        args: Parsed CLI arguments describing the simulation and contract.

    Returns:
        PricingResult: Aggregated pricing and validation-error metrics.
    """
    engine = GBMEngine(
        s0=args.s0,
        r=args.r,
        sigma=args.sigma,
        maturity=args.t,
        n_steps=args.steps,
        n_paths=args.paths,
        antithetic=args.antithetic,
        seed=args.seed,
    )
    option = build_option(args)

    mc_price = option.price(engine)

    analytical_price: Optional[float] = None
    if args.option_type == "call":
        analytical_price = black_scholes_call_price(args.s0, args.k, args.t, args.r, args.sigma)
    elif args.option_type == "put":
        analytical_price = black_scholes_put_price(args.s0, args.k, args.t, args.r, args.sigma)

    absolute_error: Optional[float] = None
    relative_error: Optional[float] = None
    if analytical_price is not None:
        absolute_error = abs(mc_price - analytical_price)
        relative_error = (
            absolute_error / analytical_price if analytical_price != 0 else float("nan")
        )

    return PricingResult(
        mc_price=mc_price,
        standard_error=option.standard_error,
        analytical_price=analytical_price,
        absolute_error=absolute_error,
        relative_error=relative_error,
    )


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point.

    Args:
        argv: Optional list of argument strings; defaults to `sys.argv[1:]`.

    Returns:
        int: Process exit code (0 on success).
    """
    args = parse_args(argv)

    logger.info(
        "Starting pricing run: option_type=%s, paths=%d, steps=%d, antithetic=%s",
        args.option_type,
        args.paths,
        args.steps,
        args.antithetic,
    )

    result = run_pricing_pipeline(args)

    logger.info("=" * 60)
    logger.info("Monte Carlo price      : %.6f", result.mc_price)
    if result.standard_error is not None:
        logger.info("Standard error         : %.6f", result.standard_error)
        ci_low = result.mc_price - 1.96 * result.standard_error
        ci_high = result.mc_price + 1.96 * result.standard_error
        logger.info("95%% confidence interval: [%.6f, %.6f]", ci_low, ci_high)
    if result.analytical_price is not None:
        logger.info("Analytical (BSM) price : %.6f", result.analytical_price)
        logger.info("Absolute error         : %.6f", result.absolute_error)
        logger.info("Relative error         : %.6f%%", result.relative_error * 100)
    logger.info("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
