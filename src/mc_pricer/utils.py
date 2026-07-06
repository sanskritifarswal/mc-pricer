"""Shared utilities: logging configuration and a performance timing decorator."""

from __future__ import annotations

import functools
import logging
import sys
import time
from typing import Any, Callable, TypeVar, cast

F = TypeVar("F", bound=Callable[..., Any])

_LOG_FORMAT = "%(asctime)s.%(msecs)03d | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configures the shared "mc_pricer" logger.

    Idempotent: safe to call multiple times without creating duplicate
    handlers or duplicated log lines.

    Args:
        level: Logging level threshold (e.g. `logging.INFO`, `logging.DEBUG`).

    Returns:
        logging.Logger: The configured "mc_pricer" logger instance.
    """
    logger = logging.getLogger("mc_pricer")
    logger.setLevel(level)

    if not logger.handlers:
        handler = logging.StreamHandler(stream=sys.stdout)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
        logger.addHandler(handler)
        logger.propagate = False

    return logger


logger = configure_logging()


def time_it(func: F) -> F:
    """Decorator that measures and logs a function's execution latency.

    Uses `time.perf_counter`, a monotonic high-resolution clock, to report
    latency in microseconds -- suitable for benchmarking numerically
    intensive routines such as vectorized Monte Carlo path generation.

    Args:
        func: The callable to be timed.

    Returns:
        Callable: A wrapped version of `func` with identical signature and
        return value, which additionally logs its execution latency at
        INFO level upon completion (including on exceptions).
    """

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        try:
            result = func(*args, **kwargs)
        finally:
            elapsed_seconds = time.perf_counter() - start
            elapsed_us = elapsed_seconds * 1_000_000
            logger.info(
                "PERF | %s executed in %.3f microseconds (%.6f s)",
                func.__qualname__,
                elapsed_us,
                elapsed_seconds,
            )
        return result

    return cast(F, wrapper)
