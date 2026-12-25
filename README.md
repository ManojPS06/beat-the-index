# beat-the-index

**Do more complex trading algorithms do better? Can any of them beat the Nifty 50, once costs are included?**

This is a study of how algorithms of rising complexity would have performed if run live. It replays about 10 years of daily prices one day at a time and lets each algorithm trade as if it were running live. On every date, algorithms can only pick from the companies that were **really in the Nifty 50 on that date**, including ones that later collapsed, merged or were dropped.

**Answer so far: no.** None of the five algorithms beat a Nifty 50 index fund, or simply holding the same companies with no algorithm. Predicting tomorrow's direction with machine learning did worst of all.

## Results

Real prices from Yahoo Finance, scored from 28 Dec 2017 to 23 Dec 2026, starting with ₹10,00,000. Cost is 0.1% per trade.

**Algorithms, simplest first**

| Algorithm | Total return | Yearly return | Sharpe | Max drop | Trades | Costs paid | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Moving average crossover | 111.6% | 8.7% | 0.60 | -37.8% | 16,404 | ₹79,988 | – |
| Momentum | 92.8% | 7.6% | 0.48 | -42.7% | 1,405 | ₹1,07,164 | – |
| Mean reversion | 35.2% | 3.4% | 0.27 | -39.7% | 32,700 | ₹7,75,020 | – |
| Online logistic regression | 0.1% | 0.0% | 0.12 | -47.8% | 45,564 | ₹16,70,158 | 50.2% |
| XGBoost | -84.0% | -18.4% | -0.78 | -84.2% | 23,737 | ₹12,97,440 | 50.7% |

**Reference lines, for comparison only**

| Reference | Total return | Yearly return | Sharpe | Max drop | Trades | Costs paid | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| No algorithm (same companies) | 200.3% | 13.0% | 0.83 | -39.1% | 872 | ₹5,918 | – |
| Nifty 50 index fund | 168.3% | 11.6% | 0.82 | -36.3% | 1 | ₹999 | – |

- The machine learning models predicted the next day's direction about as well as a coin flip, and traded so often that they paid more in costs than the money they started with.
- Their results also depend on luck. With five different random seeds, logistic regression ended anywhere from -27% to +24%. XGBoost lost between 84% and 92% in every run. No seed came close to either reference line.
- Holding the same companies with no algorithm earned more than the index fund, but with a similar Sharpe ratio and a deeper worst fall. It is a control for the study, not one of the algorithms.

### What the stock list was hiding

The first version of this project used a recent Nifty 50 list for every year. That looks harmless, but it lets algorithms buy tomorrow's winners before they became winners, and never hold the companies that failed. This is called survivorship bias. Same prices, same code, only the list changed:

| Yearly return | Recent list | Real members on each date |
|---|---:|---:|
| No algorithm | 17.5% | 13.0% |
| Moving average crossover | 14.9% | 8.7% |
| Momentum | 14.7% | 7.6% |
| Mean reversion | 6.3% | 3.4% |
| Nifty 50 index fund | 11.6% | 11.6% |

With the recent list, moving average and momentum seemed to beat the index fund. With the real one, neither did. Trent shows why: it joined the index in September 2024, after its price had already risen about 24 times since 2017.

### The two reference lines

- **Nifty 50 index fund:** Nippon India ETF Nifty 50 BeES (`NIFTYBEES.NS`), bought once and held. This is what an investor could really have bought. Algorithms never see or trade it.
- **No algorithm, same companies (`buy_hold`):** money split equally across the index members, and split again only when the members change. This separates an algorithm's choices from the effect of simply owning these companies.

## How the replay works

1. At each day's close, the algorithm sees prices up to that day and nothing later.
2. It returns portfolio weights: how much of the money to put in each stock.
3. The trade happens at the **next** day's open, and costs are charged.
4. A company that leaves the index is sold at that day's open, or at its last price if it stopped trading. Index changes are announced in advance, so algorithms know the next day's members.
5. Models that learn may update or retrain, using only what they have seen so far.

The first 252 trading days are warm-up and are not scored. There is no short selling, and spare money stays in cash earning nothing. An automated test changes future prices and checks that earlier results stay the same, to catch look-ahead mistakes.

## Algorithms

| Name | Idea | During the replay |
|---|---|---|
| `nifty_50_etf` | Buy a Nifty 50 index fund and hold it | Reference line |
| `buy_hold` | No algorithm: split money equally, trade only when the index members change | Reference line |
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

Demo mode uses random prices, so its numbers mean nothing. Costs and other settings are in `config.yaml`, and the dated list of index members is in `members/nifty50.csv`.

## Add an algorithm

Create a file in `algorithms/`. It is picked up automatically.

```python
from bench.algorithm import Algorithm, equal_weight

class MyIdea(Algorithm):
    name, title = "my_idea", "My idea"
    kind, level = "My algorithms", 10    # heading and position in the results

    def on_day(self, view):              # view.close: (days so far, stocks)
        if len(view.close) < 2:
            return None                  # None = keep the current portfolio
        return equal_weight((view.close[-1] > view.close[-2]) & view.member)
```

`view.member` marks the companies in the index at the next open. Holding anything else is refused.

## Project layout

```
algorithms/    one file per family of strategies
members/       who was in the Nifty 50 on each date, and where that comes from
bench/         replay engine, data download, scorecard, terminal display
tests/         automated tests
config.yaml    dates, costs, file locations
run.py         terminal commands
```

Each run saves `summary.csv`, `equity.csv` and `meta.json` in `results/`, so a UI can be added later without changing the engine.

## Limits

- **Index list:** rebuilt from NSE announcements by an independent project and checked against a second one. It is not official data. See [members/SOURCES.md](members/SOURCES.md). The list must be updated by hand when the index changes.
- **HDFC Ltd:** no longer on Yahoo, so its prices are included in this repository, without dividends.
- **Simplified trading:** fractional shares, no slippage and no taxes.
- **Timing gap:** the models predict close-to-close moves but trade at the next open.
- **Machine learning results vary:** they shift with random seeds, library versions and small price changes, so your numbers for those two rows will differ.
- **Price data errors:** Yahoo shows false one-day falls for Tata Motors (2025 demerger) and Trent (2026 bonus issue). They are corrected using `members/price_fixes.csv`. Two days with wrong index fund prices (19 and 20 December 2019) are detected and ignored. All 77 companies were compared with NSE prices, and no other large errors were found.
- **Missing sessions:** Yahoo has no prices for a few special weekend sessions, and the final day above is a part-day price.
- **Sharpe ratio:** uses a risk-free rate of 0%.
- **Settings:** chosen before the run and not tuned to improve these results, but still chosen with today's knowledge of markets.

This is a learning project, not investment advice.
