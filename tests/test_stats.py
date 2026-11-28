"""robot_guard.stats: Wilson intervals and sample summaries used by every results/*.json."""

from __future__ import annotations

import math

import numpy as np
import pytest

from robot_guard.stats import describe, fmt_rate, percentile, rate, wilson


def test_zero_of_500_upper_bound_matches_closed_form():
    # For k = 0 the Wilson upper bound is z^2 / (n + z^2): 3.8416 / 503.8416 = 0.0076246...
    lo, hi = wilson(0, 500)
    print(f"\nwilson(0, 500) = ({lo}, {hi:.6f})")
    assert lo == 0.0
    assert hi == pytest.approx(1.96**2 / (500 + 1.96**2), rel=1e-12)
    assert hi == pytest.approx(0.0076, abs=5e-5)


@pytest.mark.parametrize(("k", "n", "lo", "hi"), [
    (5, 10, 0.2366, 0.7634),     # textbook example (Newcombe 1998 style, z = 1.96)
    (1, 100, 0.0018, 0.0545),
    (81, 263, 0.2553, 0.3662),   # Wilson (1927)-style worked example, z = 1.96
])
def test_known_values(k, n, lo, hi):
    got = wilson(k, n)
    assert got[0] == pytest.approx(lo, abs=1e-4)
    assert got[1] == pytest.approx(hi, abs=1e-4)


def test_symmetry_and_edges():
    for n in (1, 7, 500):
        for k in range(0, n + 1, max(1, n // 7)):
            lo, hi = wilson(k, n)
            lo2, hi2 = wilson(n - k, n)
            assert 0.0 <= lo <= k / n <= hi <= 1.0
            assert lo == pytest.approx(1 - hi2, abs=1e-12) and hi == pytest.approx(1 - lo2, abs=1e-12)
    assert wilson(500, 500)[1] == 1.0
    assert wilson(0, 0) == (0.0, 1.0)


@pytest.mark.parametrize("bad", [(-1, 5), (6, 5), (1, -1), (1.0, 5), (True, 5), (1, "5")])
def test_bad_counts_raise(bad):
    with pytest.raises(ValueError):
        wilson(*bad)


def test_rate_and_format():
    r = rate(3, 500)
    assert r["k"] == 3 and r["n"] == 500 and r["p"] == pytest.approx(0.006)
    assert fmt_rate(r) == "3/500 = 0.6 % [0.2, 1.7]"
    assert rate(0, 0)["p"] is None and fmt_rate(rate(0, 0)) == "0/0 (no cases)"


def test_describe_matches_numpy():
    rng = np.random.default_rng(0)
    xs = list(rng.exponential(size=1001))
    d = describe(xs)
    for q in (50, 95, 99):
        assert d[f"p{q}"] == pytest.approx(float(np.percentile(xs, q)), rel=1e-12)
    assert d["max"] == max(xs) and d["n"] == 1001
    assert d["mean"] == pytest.approx(float(np.mean(xs)))
    assert describe([])["n"] == 0 and describe([])["p50"] is None
    assert percentile([2.0], 99) == 2.0


def test_describe_refuses_nan():
    with pytest.raises(ValueError):
        describe([1.0, math.nan])
