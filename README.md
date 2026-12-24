# backtest-lie-detector

[![tests](https://github.com/onbyledger/backtest-lie-detector/actions/workflows/tests.yml/badge.svg)](https://github.com/onbyledger/backtest-lie-detector/actions/workflows/tests.yml)

Checks that try to break a backtest before the market does.

Most backtests that look great are wrong, and they are wrong in a handful of familiar ways. Each check here targets one of them. They were written after being fooled.

| Check | The lie it catches |
|---|---|
| `fills` | Orders filled at prices that never traded: stops booked at their level when the bar opened far beyond it, limits that were only touched |
| `missing` | Survivorship: the events with no outcome are rarely a random sample |
| `lag` | Look-ahead: move the signal one bar later. A real edge fades, a leak collapses |
| `direction` | A rule whose longs and shorts are no better than coin flips |
| `luck` | The best of many attempts: deflated Sharpe ratio, counting everything you tried |
| `path` | A profit that rests on a few lucky stretches: redraw the trades in blocks and count how often they lose |

There is also a `HoldoutLog`: you reserve a test period before looking at it, and it opens for one rule only.

## Try it

```
pip install -e ".[test]"
python examples/three_strategies.py
pytest
```

The example runs three strategies on invented prices. All three make money in the backtest. Showing only the failed checks:

```
1. The time traveller: backtest Sharpe 3.1
  FAIL lag        Sharpe 3.06 -> -0.19 with the signal one bar later
  => REJECTED

2. The best of 400: backtest Sharpe 0.9
  FAIL lag        Sharpe 0.86 -> 0.11 with the signal one bar later
  FAIL luck       17.7% chance the Sharpe is real after 400 trials
  => REJECTED

3. The boring one: backtest Sharpe 2.6
  => PASSED
```

## Use it

```python
from liedetector import Report, check_lag, check_luck

report = Report("my strategy")
report.add(check_lag(lambda k: my_backtest(signal_delay=k)))
report.add(check_luck(returns, trials=120))
report.waive("fills", "market orders at the close, no price levels involved")
print(report)
```

A check can be skipped only with a written reason, and one that has been run cannot be waived. Until every check is run or waived, the verdict is `INCOMPLETE`.

## What it cannot do

- Passing does not mean a strategy will make money. It means these particular lies were not found.
- It rejects good strategies too. In the example, over 40 random seeds, the real edge was wrongly rejected 4 times.
- `luck` is only as honest as the number of trials you give it.
- `lag` finds many look-ahead bugs, not all of them. You still have to read the code line by line.
- `lag` is unfair to strategies that live for a single bar. Waive it with a reason, or use finer data.

This is a research tool, not investment advice.

## Reference

D. H. Bailey and M. López de Prado, *The Deflated Sharpe Ratio*, Journal of Portfolio Management, 2014.

*Related: [Why most edges die](https://github.com/onbyledger/why-most-edges-die) · [sealed-ledger](https://github.com/onbyledger/sealed-ledger)*
