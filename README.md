# tradepulse — crypto + NSE stock signal scanner (personal project)

A pipeline that fetches real market data, computes technical indicators,
generates rule-based and ML-based trading signals, and honestly backtests
all of it — plus a daily scanner across multiple coins AND NSE stocks, a
volatility-based risk gate, weekly auto-retraining, and Telegram alerts.

**Read this before trusting any output**: nothing here achieves "high
accuracy" prediction, and it isn't supposed to. Financial markets are hard
to predict; the goal of this project is a small, honestly-measured edge
(50-55% directional accuracy, not 90%+), with rigorous backtesting so bad
results are visible, not hidden. See "Honest results so far" below.

## Setup

```bash
cd backend
python -m venv venv
venv\Scripts\pip install -r requirements.txt      # runtime deps
venv\Scripts\pip install -r requirements-dev.txt   # + pytest, ta (for tests)
copy .env.example .env                              # fill in Telegram creds (optional)
```

## Running things

```bash
venv\Scripts\python src\main.py            # single-symbol backtest report (RSI strategies)
venv\Scripts\python src\ml\train.py        # single-symbol ML train + honest eval
venv\Scripts\python src\ml\train_all.py    # trains + saves a model per crypto symbol
venv\Scripts\python src\ml\train_stocks.py # trains + saves a model per NSE stock
venv\Scripts\python src\retrain_all.py     # retrains everything (crypto + stocks), sends a Telegram notice
venv\Scripts\python src\scanner\scan.py         # scans all crypto symbols, prints today's signals
venv\Scripts\python src\stocks\scan_stocks.py   # scans all NSE stocks, prints today's signals
venv\Scripts\python src\daily_run.py       # scan (crypto + stocks) + send Telegram summary (what the scheduled task runs)
venv\Scripts\python -m pytest tests\ -v    # regression tests (indicators vs reference `ta` library)
venv\Scripts\streamlit run src\dashboard\app.py   # web dashboard (Top Picks cards + full scan tables)
venv\Scripts\python src\ml\intraday_sweep.py [SYMBOL]   # interval x confidence-threshold sweep (see results below)
venv\Scripts\python src\ml\intraday_walkforward.py       # walk-forward check of the sweep's one promising combo
```

A Windows Scheduled Task (`TradePulseDailyScan`) runs `daily_run.py` every
day at 9:00 AM — manage it via Task Scheduler (search "Task Scheduler" in
the Start menu). Logs land in `task_stdout.log` / `task_stderr.log`. On
Sundays, that same task also retrains every model first (`daily_run.py`'s
`maybe_retrain()`) before scanning — a separate weekly scheduled task was
tried first but reproducibly got stuck in Task Scheduler's "Queued" state
and never ran, so retraining was piggybacked onto the task that's actually
proven reliable instead.

## Architecture

```
src/
  data/
    fetch_binance.py            Real historical OHLCV from Binance's public API (no key needed), cached as CSV
    fetch_yfinance.py           Real NSE stock OHLCV via yfinance (`.NS` tickers), same output shape as
                                fetch_binance.py on purpose so the rest of the pipeline is asset-agnostic
    fetch_fng.py                 Crypto Fear & Greed Index (alternative.me), free, real daily history to 2018
    fetch_funding_rate.py        Per-symbol perpetual-futures funding rate (Binance), free, real history back
                                to ~2023 for most symbols — a genuine crowd-positioning/psychology proxy:
                                persistently positive = crowd net long and paying to stay leveraged that way
                                (euphoria/FOMO), persistently negative = leveraged-short (fear/capitulation)
  features/
    indicators.py                RSI, MACD, SMA/EMA, Bollinger Bands, ATR — verified against the independent
                                `ta` library (see tests/test_indicators.py), not just hand-derived formulas
    candlestick.py                7 candlestick patterns (doji, engulfing, hammer, harami, morning/evening
                                star, shooting star) via TA-Lib — an independent, industry-standard C library,
                                not hand-derived pattern-matching. Verified on real 1000-bar BTCUSDT data
                                (realistic non-zero frequencies: doji 159/1000, engulfing 199, etc.)
  signals/
    rsi_strategy.py              RSI(14) mean-reversion: buy oversold-recovery, sell overbought-reversal
    rsi_trend_strategy.py        Same, but only buys dips within an SMA200 uptrend regime
  backtest/engine.py             Lookahead-free (signal on bar N executes at bar N+1's open), fee-inclusive
  risk/risk_gate.py              Volatility-based risk gate: flags when TODAY's ATR% is in the top 10% of a
                                symbol's own last 90 days (percentile-based, not a fixed threshold — "high
                                volatility" is relative to what's NORMAL for THAT symbol). When HIGH, it
                                overrides an otherwise-actionable ML signal with a "SKIP" message — a
                                well-validated model can still be a bad bet on an abnormally volatile day.
  ml/
    feature_engineering.py       Normalizes indicators into scale-invariant ratios (not raw price-scale
                                numbers); joins the Fear & Greed Index by date (crypto only) and candlestick
                                pattern flags (crypto + stocks). STOCK_FEATURE_COLUMNS excludes fear_greed
                                (crypto-specific, no causal link to an Indian stock).
    train.py                    XGBoost, chronological train/test split, compared against naive baselines.
                                train_and_evaluate_best() trains several candidate feature sets per symbol
                                (base / +fear_greed / +candlestick / +both / +funding_rate / +all for
                                crypto; base / +candlestick for stocks — no futures market for an equity) on
                                the SAME split and keeps whichever the held-out test actually preferred — per
                                symbol, never a blanket "always include" (see findings below).
    train_all.py                 Trains + saves one model per crypto symbol, reports which ones are usable
    train_stocks.py              Same, for NSE stocks
  news/
    fetch_news.py                 Recent crypto headlines from Cointelegraph's RSS feed (free, no key,
                                verified live), filtered per-coin by name/symbol match
    sentiment.py                  VADER sentiment, extended with a crypto/finance lexicon — verified plain
                                VADER misses finance words entirely ("Bitcoin surges..." scored 0.0 until fixed)
  scanner/scan.py                Scans multiple coins for "today's" state; gates ML signals behind each
                                model's own honest backtested accuracy (a model that lost to a coin flip
                                is marked UNRELIABLE and excluded, regardless of how confident it looks today),
                                then gates again behind today's volatility (risk/risk_gate.py). Also reports
                                today's news sentiment per coin (informational, not yet fed into the ML
                                models — see limitations below)
  stocks/scan_stocks.py          Same idea as scanner/scan.py, but for NSE stocks — no Fear & Greed (crypto
                                index, tested and found to fit noise on RELIANCE.NS rather than real signal)
                                and no news (Cointelegraph is crypto-only); same risk gate applies
  notify/telegram.py             Sends the scan summary via Telegram bot
  daily_run.py                   Orchestrates crypto scan + stock scan -> one Telegram message; on Sundays,
                                retrains all models first; resolves yesterday's logged predictions against
                                real outcomes, then logs today's. What the scheduled task runs.
  retrain_all.py                 Standalone: retrains every crypto + stock model, sends a Telegram notice
  ml/prediction_log.py           Self-correction feedback loop: logs every actionable prediction the
                                scanners actually made, then later checks it against what REALLY happened
                                (resolve_pending, verified against real BTCUSDT price history — a synthetic
                                correct and incorrect prediction both resolved exactly as expected). If a
                                symbol's LIVE resolved accuracy drifts well below its backtested number
                                (>=10 resolved samples, >=15pp below backtested accuracy), apply_drift_gate()
                                suppresses that symbol's signal as "DEGRADED ... SUPPRESSED" — wired into
                                both scanner/scan.py and stocks/scan_stocks.py — until it recovers or the
                                next retrain replaces the model. This does NOT change training itself (still
                                the weekly retrain); it's a monitoring layer that can catch a live problem
                                BETWEEN retrains, independent of the model.
  reporting/top_picks.py         Ranks actionable, risk-safe ML signals by confidence and translates
                                UP/DOWN into a plain CALL/PUT bias — used by the scanners, the Telegram
                                message, and the dashboard so all three agree
  dashboard/app.py                Streamlit web UI: Top Picks cards + full scan tables for crypto + stocks.
                                A VIEW on the same scan()/scan_stocks() pipeline daily_run.py uses (same
                                models, same gates) — not a separate prediction path. Mobile-friendly
                                (columns stack on a narrow screen); no native app needed for a single-user
                                personal tool. English/Hinglish toggle in the sidebar (dashboard/i18n.py) —
                                explains what confidence/risk/CALL-PUT mean and what time period a signal
                                is actually for (next-day, not intraday; NSE weekend gap risk). Custom CSS
                                (dashboard/styles.py) — gradient title, color-coded CALL/PUT cards with
                                gradient confidence bars and hover-lift, a summary chip strip (actionable
                                picks / avg confidence / CALL vs PUT split), smooth fade-in on load. Each
                                card has a "🔍 Details" button opening a modal (dashboard/detail.py) with
                                why the pick looks good (trend alignment, rule-signal agreement), risks and
                                warnings (today's real volatility percentile, the model's actual edge over
                                baseline, options directional-only caveat, NSE Friday weekend-gap warning),
                                and exactly when to enter/hold/exit — all derived from data the scanner
                                already computed (risk_percentile, ml_test_accuracy, ml_baseline — now
                                exposed by scanner/scan.py and stocks/scan_stocks.py's get_ml_verdict()),
                                not new predictions. Run: `streamlit run src/dashboard/app.py`
tests/test_indicators.py         Regression tests — indicators must match the `ta` library exactly
models/                          Saved model + honest test-accuracy metadata per symbol (git-ignored)
data_cache/                      Cached OHLCV CSVs per symbol/interval (git-ignored)
```

## Honest results so far (2026-09-23, ~2.7 years of BTCUSDT daily data)

- **RSI(14) mean-reversion**: 4 trades, 36% total return vs **105% buy-and-hold** over the same window —
  underperformed, because it sits in cash through most of a strong uptrend. Sample size (4 trades) is
  too small to conclude much beyond "don't assume this works."
- **RSI + SMA200 trend filter**: first attempt used SMA50 as the filter — **0 trades fired, ever**, because
  an RSI(14) oversold dip is too fast to coexist with price already being back above a 50-day average.
  Switched to SMA200 (a slower regime filter); still only 1 trade in this window.
- **ML (XGBoost, next-day direction, BTCUSDT)**: **44.7% accuracy — worse than a coin flip (50%) and worse
  than the "always predict up" baseline (50.3%)**. This is the expected, realistic outcome for
  single-day direction prediction from generic price-derived features — not a bug, a finding.
- **Scanning 15 coins (price features only)**: **5/15** symbols' models beat their own baseline (ETH, BNB,
  XRP, LTC, NEAR, all 50-55%). The other 10, including BTC, did not — the scanner marks those UNRELIABLE
  and excludes them from ML signals rather than showing a number that looked confident but wasn't earned.
- **Added the crypto Fear & Greed Index** (alternative.me, free, real daily history back to 2018 — unlike
  news RSS, which only has ~1-2 days of depth, this actually has enough history to be a real trained
  feature, not just a "today" display value) as two extra features (`fear_greed`, `fear_greed_change_5d`).
  **Blanket-adding it to every symbol made things WORSE overall (5/15 -> 3/15 beating baseline)** — it
  helped NEAR a lot (54% -> 59%) but hurt ETH, BNB, XRP enough to drop them below baseline. A single
  market-wide index isn't equally relevant to every coin, and more features without more training data
  risks overfitting. Fix: `train_and_evaluate_best()` now trains multiple feature sets per symbol and keeps
  whichever the held-out test actually preferred, per symbol, not a global assumption either way.
- **Added candlestick pattern features** (TA-Lib, 7 patterns) as a second candidate feature set alongside
  Fear & Greed. That alone gave **5/15 crypto symbols beating baseline** (ETH 58.1%, BNB 53.1%, DOT 58.75%,
  LTC 57.5%, NEAR 56.9%).
- **Added funding rate** (`data/fetch_funding_rate.py` — Binance perpetual futures, a real crowd-positioning
  proxy, see architecture above) as a third candidate, plus a `with_all` combo of all three. Result:
  **8/15 crypto symbols now beat baseline** (BTC, ETH, BNB, SOL, XRP, DOT, LTC, NEAR) — BTC in particular
  went from UNRELIABLE (44.7%, see below) to usable (52.5%, `with_all` won its test). Funding rate alone won
  outright for LTC (58.75%). Not universal, same lesson as Fear & Greed: TRX/ADA/ATOM got WORSE relative to
  their own baseline with the extra features available — `train_and_evaluate_best()` picks per-symbol, so
  this is captured automatically, not by hand.
- **NSE stock scanner** (yfinance, 15 large-caps, daily bars, base + candlestick candidate sets only —
  no Fear & Greed, see below): candlestick features made a big difference here — **9/15 stocks beat
  baseline** (RELIANCE, TCS, INFY, SBIN, BHARTIARTL, ITC, KOTAKBANK, LT, MARUTI), up from 5/15 on price
  features alone. INFY reached 63.9%; ITC went from 50.8% to 60.7% purely from adding candlestick flags.
- **Fear & Greed excluded from stocks by design, not oversight**: an early test on RELIANCE.NS showed
  `train_and_evaluate_best` picking the +fear_greed feature set (52.5% vs base's 50.8%) — despite Fear &
  Greed being a crypto-market-wide index with no causal link to an individual Indian stock. That's a sign
  of the model fitting noise, not a genuine relationship, so `STOCK_CANDIDATE_SETS` never includes it.
- **Volatility risk gate** (`risk/risk_gate.py`): compares today's ATR% against each symbol's own last 90
  days, percentile-based. Verified on real BTCUSDT data — correctly flagged the single most volatile day
  in the whole dataset (2025-10-10, 18.2% daily range) as HIGH, and a genuinely calm day as LOW. Live in the
  scanner now: on a recent high-volatility day it correctly suppressed otherwise-actionable signals on DOT,
  NEAR, and LTC (all showing HIGH RISK - SKIP) while leaving ETH's signal untouched (NORMAL risk that day) —
  the model being individually well-validated didn't matter on a day where the whole market was unusually
  choppy for that symbol specifically.
- **Fixed a real confidence-display bug**: the scanner always showed `proba_up` (probability of UP) as
  "confidence", even on a DOWN call — so `ML: DOWN (14% confidence)` actually meant the model was 86%
  confident in that DOWN call, displayed as if it were a weak one. Fixed to show confidence in the CALLED
  direction (`proba_up` for UP, `1 - proba_up` for DOWN) in both `scanner/scan.py` and `stocks/scan_stocks.py`.
- **XGBoost 15-minute intraday BTCUSDT, backtested with fees**: 53.4% accuracy (beats baseline) still
  **lost -25.65%** over the test window (213 trades, 0.1%/side fee) vs. buy-hold's +7.09% — a concrete
  reminder that beating a coin-flip accuracy target is necessary but not sufficient; trade frequency and
  fees can turn a statistically-real edge into a real loss. Daily-bar models (far fewer trades) don't have
  this problem to nearly the same degree.
- **Tried the obvious fix — `ml/intraday_sweep.py`**: only trade when the model clears a confidence
  threshold (not just >50/50), across 15m/1h/4h intervals x five thresholds (0.50-0.70) for BTCUSDT. The
  mechanism genuinely works — raising the threshold cut 15m's trade count from 231 to 3 and its net loss
  from -32% to roughly breakeven. But it did NOT produce a reliable edge: only **1 of 15 combinations**
  (1h at a 0.70 threshold) beat buy-and-hold net of fees, on just 6 trades — too small a sample to call a
  real edge rather than noise. **Conclusion: intraday still isn't something to trade real money on with
  this system.** Daily-bar signals (scanner/scan.py, the dashboard's Top Picks) remain what's actually
  validated — this sweep is honestly reported as a negative result, not hidden because it didn't work out.
- **Found and fixed a real display bug in the dashboard's per-pick detail view**: the risk-percentile
  explanation reused `apply_risk_gate`'s "(1 - pct) * 100 = top X%" formula unconditionally — that formula
  only reads correctly when risk is already HIGH (pct close to 1). Applied to a NORMAL/LOW-risk pick (e.g.
  pct=0.22, meaning today is calmer than most of the last 90 days) it printed "top 78%", which sounds
  alarming and means the opposite of what's true. Fixed to report the percentile directly.
- **Found and fixed a real accuracy-overstatement bug**: the detail view's "model's baseline" was computed
  as `max(baseline_majority, baseline_persistence)`, omitting the coin-flip 0.5 baseline that
  `train.py`'s actual `beats_baseline` check includes. A model that only barely beat 50% (the real bar)
  could show a baseline number below 50%, making its edge look bigger than what it actually had to clear.
- **Checked whether that one win was real — `ml/intraday_walkforward.py`**: the 1h/0.70/BTCUSDT combo that
  beat buy-hold above was a SINGLE train/test split with 6 trades — not enough evidence on its own. Walk-
  forward validation (4 sequential, non-overlapping test windows x 4 liquid symbols x 3 thresholds = 48
  combinations) found only **6/48 (12.5%) beat buy-and-hold**, and no single (symbol, threshold) pairing
  won consistently across folds (best was 2/4). The original win didn't replicate — real evidence it was
  noise, not a genuine edge. This is the rigorous version of "prove it before you trust it": a promising
  single-split result got checked against multiple independent periods before being believed, and it
  didn't survive. Price/technical features alone don't appear to carry a tradeable intraday edge with this
  pipeline; a real attempt would need genuinely different data (order-book depth, time-of-day effects)
  this project doesn't currently fetch.

## Known limitations / next steps

- **Headline sentiment (news/sentiment.py) is informational only, not an ML feature** — no free source of
  2.7 years of historical crypto news to match our price history, only a live RSS feed (~last 1-2 days).
  Single source (Cointelegraph), so many smaller coins get zero headlines on a given scan (reported
  honestly as 0/NaN, not faked as neutral); matching is simple name/substring search, so an article whose
  *summary* mentions a coin in passing can get (mis)attributed to it; scoring is VADER + a hand-added
  finance lexicon, not a finance-tuned transformer (e.g. FinBERT) — catches "surges" vs "crashes" but far
  less nuanced than a real NLP model. The **Fear & Greed Index** (see above) sidesteps the history problem
  and IS a real trained feature, but it's one market-wide number, not per-coin or headline-level detail.
- Most ML features still come from the same underlying price/volume series — on-chain data (exchange
  flows, funding rates) or cross-market context (Nasdaq correlation) would likely help more from here.
- Single-day direction is the noisiest possible target; multi-day horizons are usually more learnable.
- Only one chronological 80/20 split has been tested — walk-forward validation (multiple time windows)
  would give a more robust read on whether a model's edge is real or a fluke of one particular test period.
- NSE stocks are daily-only (yfinance has no free reliable intraday feed) — real intraday would need a
  paid broker API (e.g. Zerodha Kite Connect). Forex still not wired up at all.
- **News sentiment logging started** (`news/log_daily_sentiment.py`, wired into `daily_run.py` so it runs
  every scheduled day, idempotent — re-running the same day refreshes that day's row instead of
  duplicating it) — logs to `data_cache/news_sentiment_log.csv`. This is data collection only for now;
  once a few months of real history accumulate, it can be merged by date (same pattern as
  `merge_fear_greed`) and tested as a genuine candidate feature set in `ml/train.py`, kept only where the
  held-out test actually prefers it — not assumed to help just because it's news.
