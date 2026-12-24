"""Checks that try to break a backtest. Every check returns a Result; returns are fractions (0.01 = 1%)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np

NORMAL = NormalDist()
EULER = 0.5772156649015329


@dataclass
class Result:
    name: str
    passed: bool
    detail: str
    values: dict = field(default_factory=dict)


def clean(returns) -> np.ndarray:
    x = np.asarray(returns, dtype=float).ravel()
    return x[np.isfinite(x)]


def sharpe(returns, periods: float = 252) -> float:
    """Annualised Sharpe ratio. NaN when it cannot be computed."""
    x = clean(returns)
    if len(x) < 2:
        return math.nan
    deviation = x.std(ddof=1)
    # a constant series leaves rounding noise instead of an exact zero
    return float(x.mean() / deviation * math.sqrt(periods)) if deviation > 1e-15 else math.nan


def honest_fill(side: int, kind: str, level: float, open_: float, high: float, low: float) -> tuple[float, str]:
    """The price an order would really have got on its bar.

    side: +1 buy, -1 sell. kind: "market", "stop" or "limit".
    Status: "ok", "gap" (the bar opened beyond a stop), "queue" (a limit was only touched, so a fill is doubtful), "missed".
    """
    if side not in (1, -1):
        raise ValueError("side must be +1 or -1")
    if kind == "market":
        return open_, "ok"
    if kind == "stop":
        if (open_ - level) * side > 0:
            return open_, "gap"
        reached = high >= level if side > 0 else low <= level
        return (level, "ok") if reached else (math.nan, "missed")
    if kind == "limit":
        if (level - open_) * side > 0:
            return open_, "ok"
        traded_through = low < level if side > 0 else high > level
        touched = low <= level if side > 0 else high >= level
        if traded_through:
            return level, "ok"
        return (level, "queue") if touched else (math.nan, "missed")
    raise ValueError(f"unknown order kind: {kind!r}")


def check_fills(orders, returns, max_loss: float = 0.25, max_bad: float = 0.02) -> Result:
    """Re-price every entry on its own bar.

    orders: one dict per trade with side, kind, level, booked (the price the backtest used), open, high, low.
    The correction moves the entry only. It does not re-simulate later stops and targets.
    """
    x = np.asarray(returns, dtype=float)
    if len(orders) != len(x):
        raise ValueError("one order per return is required")
    if not len(x):
        return Result("fills", False, "no trades")
    honest, status = np.empty(len(x)), []
    for i, o in enumerate(orders):
        price, s = honest_fill(o["side"], o["kind"], o["level"], o["open"], o["high"], o["low"])
        honest[i] = x[i] - o["side"] * (price - o["booked"]) / o["booked"]
        status.append(s)
    share = {s: status.count(s) / len(status) for s in ("gap", "queue", "missed")}
    before, after = float(np.nanmean(x)), float(np.nanmean(honest)) if np.isfinite(honest).any() else math.nan
    lost = (before - after) / before if before > 0 else math.nan
    passed = before > 0 and after > 0 and lost <= max_loss and share["missed"] + share["queue"] <= max_bad
    detail = (f"mean trade {before:+.3%} -> {after:+.3%} at honest prices; "
              f"gapped {share['gap']:.0%}, only touched {share['queue']:.0%}, never filled {share['missed']:.0%}")
    return Result("fills", bool(passed), detail, dict(returns=honest, status=status, before=before, after=after))


def check_missing(returns, universe: int, worst: float, max_missing: float = 0.02) -> Result:
    """Survivorship. universe: how many events really happened. worst: the return to assume for the ones without data."""
    x = clean(returns)
    if universe < len(x):
        raise ValueError("the universe cannot be smaller than the sample")
    if not len(x):
        return Result("missing", False, "no measured trades")
    gone = universe - len(x)
    share = gone / universe
    stressed = float(np.concatenate([x, np.full(gone, worst)]).mean())
    passed = x.mean() > 0 and (share <= max_missing or stressed > 0)
    return Result("missing", bool(passed), f"{gone} of {universe} events have no outcome ({share:.0%}); "
                  f"mean {x.mean():+.3%} -> {stressed:+.3%} if they returned {worst:+.0%}", dict(share=share, stressed=stressed))


def check_lag(backtest, max_loss: float = 0.5, periods: float = 252) -> Result:
    """Look-ahead. backtest(k) reruns the same rule with the signal k bars later. A real edge fades, a leak collapses."""
    now, late = sharpe(backtest(0), periods), sharpe(backtest(1), periods)
    passed = now > 0 and late > 0 and late >= now * (1 - max_loss)
    return Result("lag", bool(passed), f"Sharpe {now:.2f} -> {late:.2f} with the signal one bar later", dict(now=now, late=late))


def check_direction(gross, cost: float = 0.0, runs: int = 5000, seed: int = 0, alpha: float = 0.05) -> Result:
    """Does choosing long or short matter? Flip the side of every trade at random and compare the mean.

    gross: returns before cost, already multiplied by the side.
    """
    x = clean(gross)
    if not len(x):
        return Result("direction", False, "no trades")
    rng = np.random.default_rng(seed)
    beaten = sum(int((rng.choice([-1.0, 1.0], size=(min(500, runs - i), len(x))) @ x >= x.sum()).sum()) for i in range(0, runs, 500))
    p = (beaten + 1) / (runs + 1)
    net = float(x.mean() - cost)
    return Result("direction", bool(p <= alpha and net > 0), f"p = {p:.4f} against random sides; mean after cost {net:+.3%}", dict(p=p, net=net))


def check_luck(returns, trials: int, trial_sharpes=None, threshold: float = 0.95) -> Result:
    """Deflated Sharpe ratio (Bailey and Lopez de Prado, 2014).

    trials: EVERYTHING you tried, including what you threw away.
    trial_sharpes: per-period Sharpe of each trial, not annualised. Without it, the spread expected from pure noise is used.
    """
    if trials < 1:
        raise ValueError("trials must be at least 1")
    x = clean(returns)
    n = len(x)
    sr = sharpe(x, periods=1)
    if n < 10 or math.isnan(sr):
        return Result("luck", False, "not enough data", dict(probability=math.nan))
    spread = float(np.std(trial_sharpes, ddof=1)) if trial_sharpes is not None and len(trial_sharpes) > 1 else 1 / math.sqrt(n)
    hurdle = 0.0
    if trials > 1:
        hurdle = spread * ((1 - EULER) * NORMAL.inv_cdf(1 - 1 / trials) + EULER * NORMAL.inv_cdf(1 - 1 / (trials * math.e)))
    z = (x - x.mean()) / x.std()
    skew, kurtosis = float((z ** 3).mean()), float((z ** 4).mean())
    error = math.sqrt(max(1 - skew * sr + (kurtosis - 1) / 4 * sr ** 2, 1e-9))
    probability = NORMAL.cdf((sr - hurdle) * math.sqrt(n - 1) / error)
    return Result("luck", probability >= threshold, f"{probability:.1%} chance the Sharpe is real after {trials} trials", dict(probability=probability, hurdle=hurdle))


def check_path(returns, runs: int = 5000, block: int = 5, seed: int = 0, max_p_loss: float = 0.05) -> Result:
    """Block bootstrap: how often would the same trades, redrawn in blocks, have ended in a loss?"""
    x = clean(returns)
    if len(x) < 2 * block:
        return Result("path", False, "not enough trades")
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(x) - block + 1, size=(runs, math.ceil(len(x) / block)))
    totals, drawdowns = np.empty(runs), np.empty(runs)
    for i, s in enumerate(starts):
        curve = np.cumsum(x[(s[:, None] + np.arange(block)).ravel()[: len(x)]])
        totals[i] = curve[-1]
        drawdowns[i] = (np.maximum(np.maximum.accumulate(curve), 0) - curve).max()
    p, dd = float((totals < 0).mean()), float(np.percentile(drawdowns, 95))
    return Result("path", p <= max_p_loss, f"{p:.1%} of redrawn histories lose money; drawdown {dd:.1%} in the worst 5%", dict(p_loss=p, drawdown_95=dd))
