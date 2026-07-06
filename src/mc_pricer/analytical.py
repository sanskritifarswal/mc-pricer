"""Closed-form Black-Scholes-Merton pricing formulas for European options.

These act as the analytical "gold standard" validation layer against which
Monte Carlo price estimates are benchmarked.
"""

from __future__ import annotations

import logging
import math
from typing import Tuple

from scipy.stats import norm

logger = logging.getLogger("mc_pricer.analytical")


def _d1_d2(s0: float, k: float, maturity: float, r: float, sigma: float) -> Tuple[float, float]:
    """Computes the Black-Scholes d1 and d2 terms.

    Args:
        s0: Initial underlying asset price.
        k: Strike price.
        maturity: Time to maturity, in years.
        r: Risk-free interest rate.
        sigma: Volatility of the underlying asset.

    Returns:
        Tuple[float, float]: The (d1, d2) terms.
    """
    sqrt_t = math.sqrt(maturity)
    d1 = (math.log(s0 / k) + (r + 0.5 * sigma**2) * maturity) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    return d1, d2


def black_scholes_call_price(
    s0: float, k: float, maturity: float, r: float, sigma: float
) -> float:
    """Computes the closed-form Black-Scholes-Merton European call price.

    Args:
        s0: Initial underlying asset price.
        k: Strike price.
        maturity: Time to maturity, in years.
        r: Continuously compounded risk-free interest rate.
        sigma: Annualized volatility of the underlying asset.

    Returns:
        float: The analytical European call option price.
    """
    d1, d2 = _d1_d2(s0, k, maturity, r, sigma)
    price = s0 * norm.cdf(d1) - k * math.exp(-r * maturity) * norm.cdf(d2)
    logger.debug("Black-Scholes call price = %.6f (d1=%.6f, d2=%.6f)", price, d1, d2)
    return float(price)


def black_scholes_put_price(
    s0: float, k: float, maturity: float, r: float, sigma: float
) -> float:
    """Computes the closed-form Black-Scholes-Merton European put price.

    Args:
        s0: Initial underlying asset price.
        k: Strike price.
        maturity: Time to maturity, in years.
        r: Continuously compounded risk-free interest rate.
        sigma: Annualized volatility of the underlying asset.

    Returns:
        float: The analytical European put option price.
    """
    d1, d2 = _d1_d2(s0, k, maturity, r, sigma)
    price = k * math.exp(-r * maturity) * norm.cdf(-d2) - s0 * norm.cdf(-d1)
    logger.debug("Black-Scholes put price = %.6f (d1=%.6f, d2=%.6f)", price, d1, d2)
    return float(price)
