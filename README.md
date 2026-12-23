# beat-the-index

**Can a trading algorithm beat simply buying and holding Nifty 50 stocks, once costs are included?**

This project replays about 10 years of daily prices one day at a time and lets each algorithm trade as if it were running live. Every algorithm gets the same data, the same rules and the same scorecard, from simple moving averages to machine learning.

**Answer so far: no.** None of the five strategies tested beat buy-and-hold on return or Sharpe ratio, and the two machine learning models lost money.

## Results

Real prices from Yahoo Finance, scored from 28 Dec 2017 to 23 Dec 2026, starting with ₹10,00,000. Cost is 0.1% per trade.

| Algorithm | Total return | Yearly return | Sharpe | Max drop | Trades | Costs paid | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Buy and hold (benchmark)** | **314.9%** | **17.2%** | **0.95** | **-37.7%** | 47 | ₹999 | – |
| Moving average crossover | 252.3% | 15.0% | 0.93 | -39.0% | 15,478 | ₹1,06,485 | – |
| Momentum | 242.0% | 14.7% | 0.80 | -42.6% | 1,386 | ₹1,55,126 | – |
| Mean reversion | 71.6% | 6.2% | 0.40 | -42.0% | 29,782 | ₹8,75,375 | – |
| Online logistic regression | -44.2% | -6.3% | -0.18 | -55.7% | 46,236 | ₹11,80,360 | 50.2% |
| XGBoost | -83.4% | -18.1% | -0.76 | -84.6% | 29,511 | ₹14,41,135 | 50.9% |

- The machine learning models predicted the next day's direction about as well as a coin flip, and traded often enough to pay more in costs than the money they started with.
- The benchmark is an equal split across the stocks below, bought once and held. It is not the official Nifty 50 index.
- These returns are flattering. Please read [Limits](#limits) before quoting them.

## How the replay works

1. At each day's close, the algorithm sees prices up to that day and nothing later.
2. It returns portfolio weights: how much of the money to put in each stock.
3. The trade happens at the **next** day's open, and costs are charged.
4. Models that learn may update or retrain, using only what they have seen so far.

The first 252 trading days are warm-up and are not scored. There is no short selling, and spare money stays in cash earning nothing. An automated test changes future prices and checks that earlier results stay the same, to catch look-ahead mistakes.

## Algorithms

| Name | Idea | During the replay |
|---|---|---|
| `buy_hold` | Split money equally, then do nothing | Fixed |
| `ma_crossover` | Hold stocks whose 50-day average is above their 200-day average | Fixed rule |
| `momentum` | Every 21 trading days, hold the 10 best performers of the last 126 | Fixed rule |
| `mean_reversion` | Buy stocks well below their 20-day average, sell when they recover | Fixed rule |
| `online_logistic` | Predict whether each stock rises tomorrow | Updates daily |
| `xgboost` | Same prediction, using boosted decision trees | Retrains every 63 trading days |

**Planned:** LSTM, Transformer, then finance theory models such as Markowitz.

## Run it

Needs Python 3.10 or newer. Download this repository, open a terminal in its folder, then:

**Windows (Command Prompt)**

```
python -m venv .venv
.venv\Scripts\activate
```

**Mac or Linux**

```
python3 -m venv .venv
source .venv/bin/activate
```

**Then, on any system**

```
pip install -r requirements.txt
python run.py test --demo                      # made-up prices, checks your setup
python run.py download                         # real prices
python run.py test                             # all algorithms
python run.py test --algo momentum,xgboost     # only some
python run.py list                             # names of all algorithms
python -m pytest                               # automated tests
```

Demo mode uses random prices, so its numbers mean nothing. Stocks, costs and other settings are in `config.yaml`.

## Add an algorithm

Create a file in `algorithms/`. It is picked up automatically.

```python
from bench.algorithm import Algorithm, equal_weight

class MyIdea(Algorithm):
    name = "my_idea"

    def on_day(self, view):              # view.close: (days so far, stocks)
        if len(view.close) < 2:
            return None                  # None = keep the current portfolio
        return equal_weight(view.close[-1] > view.close[-2])
```

## Project layout

```
algorithms/    one file per family of strategies
bench/         replay engine, data download, scorecard
tests/         automated tests
config.yaml    stocks, dates, costs
run.py         terminal commands
```

Each run saves `summary.csv`, `equity.csv` and `meta.json` in `results/`, so a UI can be added later without changing the engine.

## Limits

- **Survivorship bias:** it uses a recent list of Nifty 50 members, so companies that dropped out are missing and every return looks better than it would have been.
- **Newer listings:** some stocks have short histories. Buy-and-hold buys only those available on its first day.
- **Simplified trading:** fractional shares, no slippage and no taxes.
- **Timing gap:** the models predict close-to-close moves but trade at the next open.
- **Part-day price:** the results above were run during market hours, so the final day is not a true closing price.
- **XGBoost varies between runs:** its total return ranged from about -79% to -91% across different random seeds and library versions. It lost heavily every time.
- **Sharpe ratio:** uses a risk-free rate of 0%.
- **Settings:** chosen before the run and not tuned to improve these results, but still chosen with today's knowledge of markets.

This is a learning project, not investment advice.
