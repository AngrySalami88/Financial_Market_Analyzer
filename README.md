# Financial Markets Analysis Portal v2

A concise, research‑oriented toolkit that mirrors the statistical rigor of our Powerball work for markets. It keeps your original UI and flow, then adds regime context, Bayesian indicator scoring, multi‑strategy signals, and a compact backtest.

> Educational use only. This is not financial advice.

---

## What this repo contains

* `financial_market_analyzer_v2.py` — Core library for data fetch, indicators, regime detection, Bayesian scoring, signal generation, optimizer, and backtesting.
* `streamlit_financial_v2.py` — Streamlit portal with the same look and layout you built, plus presets, gauges, charts, signals table, and a logging panel.

---

## Key features

* Regime detection: uptrend, downtrend, chop, high‑volatility, with per‑regime multipliers.
* Benchmark tailwind factor: SPY or DIA or QQQ for equities, BTC for crypto.
* Bayesian indicator scoring with tunable prior and recency half‑life.
* Multi‑strategy engine: trend, mean‑reversion, breakout, and hybrid.
* Event backtest: hold‑days, take‑profit, stop‑loss, with hit‑rate, avg return, Sharpe, and max drawdown.
* Presets and thresholds in the sidebar. Same UI feel as your v1.
* Markdown logging: every run writes a structured `.md` log.

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate   # on macOS/Linux
# .venv\Scripts\activate    # on Windows

pip install --upgrade pip
pip install yfinance pandas numpy plotly streamlit
```

Python 3.9+ is recommended.

---

## Quick start

### Launch the Streamlit portal

```bash
streamlit run streamlit_financial_v2.py
```

### Use the analyzer from the CLI

```bash
python financial_market_analyzer_v2.py \
  --symbol AAPL \
  --market sp500 \
  --lookback 60 \
  --signals 10 \
  --strategies trend,meanrev,breakout,hybrid \
  --prior 10 \
  --halflife 30
```

The CLI prints a JSON summary with metrics, top signals, and a backtest snapshot.

---

## How the system works

1. **Data fetch**

   * Uses `yfinance` for daily OHLCV. Default analysis window is 2 years.
2. **Indicators**

   * RSI, MACD (line, signal, histogram), Bollinger position, Volume ratio, 10‑day momentum, ATR.
3. **Regime detection**

   * 50/200 SMA relationship and rolling volatility flag a regime. Each regime applies a multiplier to scores.
4. **Benchmark tailwind**

   * A compact score based on MA50 trend and 20‑day momentum of the market benchmark.
5. **Bayesian indicator scoring**

   * Each indicator is mapped to a −1..1 score using a simple Beta‑style posterior with a configurable prior strength and a recency half‑life.
6. **Signal generation**

   * Strategies weight the indicator set differently, then apply regime multipliers and buy/sell thresholds.
7. **Optimizer**

   * Greedy beam‑style pass stitches buy and sell events into profitable pairs for illustration.
8. **Backtesting**

   * Event‑driven snapshot: fixed hold‑days, TP, SL. Reports trades, hit‑rate, avg return, Sharpe, and max drawdown.
9. **Logging**

   * A Markdown log file (for example `market_log_YYYYMMDD_HHMMSS.md`) captures parameters and results for every session.

---

## Streamlit portal overview

* **Sidebar**

  * Market family and symbols
  * Preset selector
  * Analysis parameters: lookback, max signals
  * Strategies: trend, meanrev, breakout, hybrid
  * Indicator weights and regime multipliers
  * Decision thresholds for buy and sell
  * Backtest options: hold‑days, take‑profit, stop‑loss
  * Advanced: prior strength, half‑life, beam width

* **Tabs**

  * **Analysis**: price, vol, tailwind, regime badge, and optional backtest tiles
  * **Charts**: candlesticks with Bollinger bands, RSI, MACD, and volume
  * **Signals**: sortable table with time, strategy, action, strength, confidence, price, ATR, plus optimal entry‑exit pairs
  * **Log**: in‑app view of the Markdown log, with download

---

## Presets

| Preset          | Strategies                       |  Buy |  Sell | Notes                       |
| --------------- | -------------------------------- | ---: | ----: | --------------------------- |
| Default         | trend, meanrev, breakout, hybrid | 0.30 | −0.30 | Balanced weights            |
| Trend Following | trend                            | 0.25 | −0.25 | Heavier MACD and momentum   |
| Mean Reversion  | meanrev                          | 0.35 | −0.35 | Heavier RSI and bands       |
| Breakout        | breakout                         | 0.40 | −0.40 | Heavier volume and momentum |
| Exploratory     | all                              | 0.20 | −0.20 | Broad discovery mode        |

You can still fine‑tune indicator weights, multipliers, and thresholds after selecting a preset.

---

## Configuration knobs

* **Indicator weights**: adjust the influence of RSI, MACD, Bollinger position, Volume ratio, Momentum.
* **Regime multipliers**: default uptrend 1.10, downtrend 0.85, chop 0.95, high‑vol 0.90.
* **Thresholds**: default buy 0.20, sell −0.20.
* **Recency half‑life**: exponential decay for recent observations in scoring.
* **Prior strength**: pulls scores toward neutral when data is thin.
* **Backtest**: hold‑days, TP, SL.

---

## Directory layout

```
.
├── financial_market_analyzer_v2.py
├── streamlit_financial_v2.py
└── README.md
```

Log files are emitted to the working directory, for example `market_log_20250826_153015.md`.

---

## Troubleshooting

* **No data for symbol**: check the ticker string and market family. Try a longer period or another symbol.
* **Streamlit runs but charts are empty**: run an analysis first. The chart tab uses the current run context.
* **yfinance is slow**: it can be rate‑limited. Retry or limit the symbol list.
* **Mixed numeric type errors in Streamlit**: keep slider min, max, value, and step as the same numeric type.

---

## Roadmap ideas

* Walk‑forward cross‑validation and parameter sweeps
* Portfolio slate with diversification rules and a risk budget allocator
* Regime‑aware position sizing using ATR and target volatility
* Persistent user presets

---

## Disclaimer

Use at your own risk. Markets involve risk of loss. This tool is for research and education.
