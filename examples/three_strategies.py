"""Three strategies on invented prices. All three look great. Only one is.

    python examples/three_strategies.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from liedetector import Report, check_direction, check_lag, check_luck, check_path, sharpe  # noqa: E402

DAYS, COST = 1500, 0.0002
NO_ORDERS = "daily close-to-close returns, there are no price levels to fill"
NO_GAPS = "invented prices, every day has an outcome by construction"


def run(signal, returns, lag=0):
    """Position decided on day t, earned on day t + 1 + lag. Returns (gross, net)."""
    n = len(returns) - 1 - lag
    gross = signal[:n] * returns[1 + lag:]
    return gross, gross - COST * (signal[:n] != 0)


def judge(name, signal, returns, trials, trial_sharpes=None):
    gross, net = run(signal, returns)
    report = Report(f"{name}: backtest Sharpe {sharpe(net):.1f}")
    report.waive("fills", NO_ORDERS)
    report.waive("missing", NO_GAPS)
    report.add(check_lag(lambda k: run(signal, returns, k)[1]))
    report.add(check_direction(gross, COST))
    report.add(check_luck(net, trials, trial_sharpes))
    report.add(check_path(net))
    return report


def leak(rng):
    """The signal quietly contains a hint of tomorrow, as when a daily bar is stamped with its opening time."""
    r = rng.normal(0, 0.01, DAYS)
    tomorrow = np.append(r[1:], 0.0)
    return judge("1. The time traveller", np.sign(tomorrow + rng.normal(0, 0.03, DAYS)), r, trials=1)


def lucky(rng):
    """Four hundred coin-flipping rules. We only show you the best one."""
    r = rng.normal(0, 0.01, DAYS)
    rules = rng.choice([-1.0, 1.0], size=(400, DAYS))
    daily = [sharpe(run(s, r)[1], periods=1) for s in rules]
    return judge("2. The best of 400", rules[int(np.argmax(daily))], r, trials=400, trial_sharpes=daily)


def real(rng):
    """A slow state really does move the price, and the signal sees it through noise."""
    state = np.empty(DAYS)
    state[0] = 0.0
    for t in range(1, DAYS):
        state[t] = 0.97 * state[t - 1] + rng.normal(0, 0.25)
    r = np.append(0.0, 0.0016 * state[:-1]) + rng.normal(0, 0.01, DAYS)
    return judge("3. The boring one", np.sign(state + rng.normal(0, 0.3, DAYS)), r, trials=5)


def main(seed=7):
    return [f(np.random.default_rng(seed)) for f in (leak, lucky, real)]


if __name__ == "__main__":
    print("\n\n".join(str(r) for r in main()))
