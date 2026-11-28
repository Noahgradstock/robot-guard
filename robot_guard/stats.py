"""Small, dependency-free statistics for the eval scripts (results/*.json).

- ``wilson(k, n)``: Wilson score interval for a binomial proportion. Unlike the
  normal approximation it stays inside [0, 1] and gives a real upper bound for
  0/n (0/500 -> about 0.76 %), which is what "0 false allows" honestly means.
- ``rate(k, n)``: a JSON-ready ``{"k", "n", "p", "lo", "hi"}`` with that interval.
- ``describe(values)``: p50/p95/p99/max/mean/n of a sample (linear-interpolated
  percentiles, numpy's default method), JSON-ready.

Everything here is pure and deterministic.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

Z95 = 1.959963984540054  # two-sided 95 % normal quantile


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval ``(lo, hi)`` for ``k`` successes in ``n`` trials.

    ``n == 0`` gives the uninformative ``(0.0, 1.0)``. Raises ValueError for
    negative counts, ``k > n``, non-integer counts or a non-positive ``z``.
    """
    if isinstance(k, bool) or isinstance(n, bool) or not isinstance(k, int) or not isinstance(n, int):
        raise ValueError(f"k and n must be integers, got {k!r}, {n!r}")
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"need 0 <= k <= n, got k={k}, n={n}")
    if not (math.isfinite(z) and z > 0):
        raise ValueError(f"z must be finite and > 0, got {z!r}")
    if n == 0:
        return 0.0, 1.0
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    lo = 0.0 if k == 0 else max(0.0, centre - half)
    hi = 1.0 if k == n else min(1.0, centre + half)
    return lo, hi


def rate(k: int, n: int, z: float = 1.96) -> dict[str, float | int | None]:
    """``{"k", "n", "p", "lo", "hi"}`` with the Wilson interval; ``p`` is None when ``n == 0``."""
    lo, hi = wilson(k, n, z)
    return {"k": k, "n": n, "p": (k / n) if n else None, "lo": lo, "hi": hi}


def fmt_rate(r: dict[str, float | int | None], digits: int = 1) -> str:
    """``"3/500 = 0.6 % [0.2, 1.7]"`` (percent, Wilson 95 %)."""
    k, n, p, lo, hi = r["k"], r["n"], r["p"], r["lo"], r["hi"]
    if not n:
        return f"{k}/{n} (no cases)"
    assert isinstance(p, float) and isinstance(lo, float) and isinstance(hi, float)
    return f"{k}/{n} = {100 * p:.{digits}f} % [{100 * lo:.{digits}f}, {100 * hi:.{digits}f}]"


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """The ``q``-th percentile (0-100) of an ascending sequence, linear interpolation."""
    if not sorted_values:
        raise ValueError("percentile of an empty sample")
    if not 0.0 <= q <= 100.0:
        raise ValueError(f"q must be in [0, 100], got {q}")
    pos = (len(sorted_values) - 1) * q / 100.0
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return float(sorted_values[lo]) + (float(sorted_values[hi]) - float(sorted_values[lo])) * frac


def describe(values: Iterable[float]) -> dict[str, float | int | None]:
    """``{"n", "p50", "p95", "p99", "max", "mean"}`` of a sample; all None (n = 0) when empty.

    Raises ValueError on a non-finite value: a NaN in a measurement is a bug to
    surface, not a number to average.
    """
    xs = sorted(float(v) for v in values)
    if any(not math.isfinite(v) for v in xs):
        raise ValueError("describe() got a non-finite value")
    if not xs:
        return {"n": 0, "p50": None, "p95": None, "p99": None, "max": None, "mean": None}
    return {
        "n": len(xs),
        "p50": percentile(xs, 50),
        "p95": percentile(xs, 95),
        "p99": percentile(xs, 99),
        "max": xs[-1],
        "mean": math.fsum(xs) / len(xs),
    }
