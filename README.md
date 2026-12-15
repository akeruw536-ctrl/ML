# ML — machine-learning Rise/Fall bot for Deriv volatility indices

ML trades **Rise/Fall** on the ten volatility indices
(`R_10, R_25, R_50, R_75, R_100, 1HZ10V, 1HZ25V, 1HZ50V, 1HZ75V, 1HZ100V`)
with holds of **1–10 ticks or 1–10 minutes**. It opens a trade only when its
signal layer is **at least 70% sure of the side, and that 70% has been
proven** on data the models never trained on.

Everything except the market scan and the signal layer comes from QE: the
Deriv connection (OTP auth, reconnects, rate limiting), staking ladder,
session target and stop-loss, daily exposure cap, shadow mode, settlement
watchdog, restart safety, health endpoint and the Postgres/SQLite journal.

---

## How a decision is made (every 5 seconds, all indices at once)

```
tick stream ─► ~110 engineered features ─► 12 models ─► duration-aware stacker
           ─► calibrated P(rise), P(fall) for 20 holds (1-10t, 1-10m)
           ─► paper-trade every call ≥ 60%   (evidence for the gate, never stops)
           ─► candidates: side ≥ 70% AND proven for that hold
           ─► hold = best expected value among candidates
           ─► reward agent: keep / switch hold, take / skip
           ─► Deriv quote ─► payout floor + edge at the real payout
           ─► staking ladder ─► buy (or shadow trade)
```

If nothing qualifies, the log says exactly why, for example:

```
R_50 WAITING: FALL 9m at 84% but NOT PROVEN: 9m: 5/30 proven predictions at >=70% so far (collecting from paper trades)
1HZ50V WAITING: NO CONFIDENT CALL: best is FALL 3m at 57.2% (needs 70%)
1HZ50V SIGNAL RISE 4t: P=72.5% | 1HZ50V 4t: PROVEN 90% over 67 predictions (cautious 84%) | AGENT KEEPS 4t; takes it | payout 1.950x stake 1.0
```

---

## Features (app/ml/features.py)

All features are measured in the index's own volatility units, so one model
learns across all ten indices (a 2-sigma move means the same on R_10 and on
1HZ100V). Training and live use **the same code**; a test checks that the
live tail reproduces the full-history numbers.

**Tick scale**
| Feature | What it measures |
|---|---|
| `t_mom_1 … t_mom_100` | move over the last 1, 2, 3, 5, 10, 20, 50, 100 ticks, in sigmas |
| `t_vol_10 … t_vol_300` | short-window volatility vs the 1000-tick level (expanding/contracting) |
| `t_volvol` | volatility of volatility |
| `t_skew`, `t_kurt` | asymmetry and fat tails of recent moves |
| `t_acf_1 … t_acf_5` | autocorrelation: do moves continue (+) or reverse (−)? |
| `t_vr_5`, `t_vr_10`, `t_hurst` | variance ratios / Hurst: trending vs mean-reverting at tick scale |
| `t_run` | current run of consecutive up or down ticks |
| `t_up_10`, `t_up_50`, `t_entropy` | share of up-ticks; how random the up/down sequence is |
| `t_dmax_*`, `t_dmin_*`, `t_since_max`, `t_since_min` | distance to and time since the recent high/low |
| `t_ema_5_20`, `t_ema_20_100`, `t_ema_slope` | moving-average spreads and slope |
| `t_z_20`, `t_z_100` | stretch from the 20/100-tick average |
| `t_rsi`, `t_stoch`, `t_cci`, `t_bb`, `t_macd` | classic oscillators on ticks |
| `t_digit` | last digit of the price |
| `t_fft_period`, `t_fft_share` | dominant cycle in the last 128 ticks and how strong it is |

**Minute scale** (1-minute bars built from ticks; only completed bars)
| Feature | What it measures |
|---|---|
| `b_mom_1 … b_mom_60` | move over the last 1–60 minutes, in sigmas |
| `b_park_5`, `b_park_20`, `b_gk_20` | Parkinson and Garman–Klass (high/low) volatility |
| `b_garch` | GARCH(1,1) volatility vs its long-run level |
| `b_adx`, `b_di`, `b_rsi`, `b_macd`, `b_bb`, `b_stoch`, `b_cci` | trend strength and oscillators |
| `b_acf_1..3`, `b_vr_5` | autocorrelation / variance ratio at minute scale |
| `b_df_t`, `b_ou_hl`, `b_ou_gap` | Dickey–Fuller t, Ornstein–Uhlenbeck half-life, gap from the mean (mean reversion) |
| `b_body`, `b_uwick`, `b_lwick`, `b_engulf`, `b_doji`, `b_three` | candlestick patterns |
| `b_dhi_60`, `b_dlo_60` | distance to the hour's high/low |
| `b_hmm_0..2` | hidden Markov model regime probabilities (bear / flat / bull) |
| `b_secs` | seconds into the current minute |

**Across indices, calendar, index**
| Feature | What it measures |
|---|---|
| `x_basket_60/300`, `x_rel_60/300`, `x_corr` | how the other indices moved; this index relative to them; correlation |
| `c_hour_*`, `c_dow_*` | hour of day and weekday (cyclic) |
| `sym_vol_class`, `sym_is_1s` | which volatility class; 1-second or 2-second ticks |

### Duration features (one row per candidate hold)
The hold is chosen by a model, not a rule, so every candidate hold gets its
own features describing **how the current market projects over exactly that
hold**:

| Feature | Meaning for the hold |
|---|---|
| `h_is_tick`, `h_d`, `h_log_secs` | which hold it is |
| `h_mom_match` | momentum measured over a lookback equal to the hold |
| `h_persist` | autocorrelation carried into the hold (continuation vs reversal) |
| `h_vr` | variance ratio at the hold's own length |
| `h_ou_pull`, `h_ou_ratio` | mean-reversion pull expected within the hold; OU half-life vs hold |
| `h_cycle`, `h_cycle_ratio` | how far the dominant cycle advances during the hold |
| `h_garch_path` | where GARCH says volatility goes during the hold |
| `h_drift_z` | recent drift projected over the hold, against noise |
| `h_tie_risk` | one pip vs the expected move (risk of an unchanged exit) |

---

## The models (app/ml/models.py, app/ml/deep.py)

| Model | Family | Why it's in the council |
|---|---|---|
| Logistic regression | regression | linear baseline; stable and well calibrated |
| Ridge linear regression | regression | predicts the *size* of the move; P(rise) from its error |
| SVR (RBF) | support vector regression | non-linear move size |
| SVM (RBF) | support vector machine | non-linear rise/fall boundary |
| Decision tree | trees | readable non-linear splits |
| Random forest | trees | many decorrelated trees, robust against overfitting |
| XGBoost | gradient boosting | strongest family on structured data |
| LightGBM | gradient boosting | same family, different tree growth: diversity |
| ARIMA(2,1,1) | time series | linear forecast at tick and at minute scale |
| k-nearest shapes | pattern recognition | finds the most similar past price shapes, votes on what followed |
| LSTM | recurrent network | long dependencies in the tick and minute paths |
| 1-D CNN | convolutional network | local shapes / motifs in the paths |

The SVMs use an RBF kernel through a Nystroem map so they scale to
hundreds of thousands of rows. The networks have 20 output heads, one per hold.

**Stacker (the duration model).** A meta-model learns how much to trust
each model *for each kind of hold*: its inputs are every model's log-odds,
the same split by tick/minute, the hold itself, and the duration features.
Then **isotonic calibration** turns its output into honest probabilities:
"70%" should win 70% of the time. Weights are logged after every training.

**Reinforcement learning (app/ml/agent.py).** A contextual bandit:
context = index | ticks-or-minutes | confidence band; arms = hold 1–10.
Rewards are profit per stake, punishments −1. It learns from every settled
trade and from every paper trade at ≥ 70% (half weight). It may switch to a
hold with a clearly better record, and skips only when its own record for
that situation loses money at the real payout (with occasional retries).

**Not included:** NLP sentiment (there's no news or text stream that moves
these indices) and HFT (Deriv's round trip is hundreds of milliseconds and the
shortest contract is one tick; the tick-level models cover the fast end).

---

## Training (app/ml/dataset.py, app/ml/trainer.py)

* Startup downloads `HISTORY_DAYS` (default 3) of ticks for every index.
* Decision points every `TRAIN_STRIDE_SECONDS` (15 s); each labelled for all
  20 holds **exactly as Deriv settles them**: entry = first tick after the
  purchase moment (`ENTRY_LATENCY_SECONDS`, 1 s); exit = the d-th tick after
  entry, or the last tick at or before expiry. Unchanged exit = a loss.
* Split by time, never shuffled: **train 70% | calib 15% | test 15%**, with
  a 10-minute gap at each boundary so no label crosses it.
* Test predictions are thinned so holds never overlap, and they're the honest
  score logged after training (accuracy, calibration table, hit rate at ≥ 70%).
* Training runs in a **separate process**; the bot keeps streaming, scoring
  and trading on the previous model meanwhile. It retrains every
  `RETRAIN_HOURS` (6) on the latest ticks, and saves the model so a restart
  reuses it.

---

## The 70% gate, and why it can't deadlock (app/ml/gate.py)

A trade needs **both**:
1. the calibrated probability of the side ≥ `MIN_CONFIDENCE` (0.70), and
2. **proof for that hold**: the current model's predictions at ≥ 70% for that
   hold won ≥ `MIN_PROVEN_HIT` (70%) over at least `MIN_EVIDENCE` (30) scored
   predictions, and the cautious (90% lower bound) win rate beats
   `BREAK_EVEN` (53%). Per index when it has enough evidence, otherwise
   pooled across indices for that hold — unless the index's own record is
   already losing.

The proof never depends on trading:
* every training seeds the gate with the model's untouched **test** predictions;
* live, **every call ≥ 60% is paper-traded** and scored at its real expiry
  tick, traded or not, even while a position is open or the session is
  paused. Holds waiting for proof keep collecting it; a proven hold that
  starts failing loses its pass;
* the model retrains on fresh data every few hours.

If no hold reaches a proven 70%, the bot waits and logs the closest call
and what it's missing. It doesn't lower the bar on its own.

---

## Railway variables

Same as QE/RF for connection, database, staking and limits
(`DERIV_API_TOKEN`, `DERIV_APP_ID`, `DERIV_ACCOUNT_MODE`, `DATABASE_URL`,
`SHADOW_MODE`, `FIRST_STAKE`, `MARTINGALE_FACTOR`, `MARTINGALE_LEVEL`,
`STAKING_MAXIMUM_STAKE`, `TARGET_PROFIT`, `STOP_LOSS`,
`MAX_CONCURRENT_CONTRACTS`, `TRADE_COOLDOWN_SECONDS`, …). New:

| Variable | Default | Meaning |
|---|---|---|
| `SYMBOLS` | all ten volatility indices | indices to trade |
| `TICK_DURATIONS` | `1-10` | tick holds allowed |
| `MINUTE_DURATIONS` | `1-10` | minute holds allowed |
| `MIN_CONFIDENCE` | `0.70` | side probability needed |
| `MIN_PROVEN_HIT` | `0.70` | proven win rate needed at that confidence |
| `MIN_EVIDENCE` | `30` | scored predictions the proof needs |
| `BREAK_EVEN` | `0.53` | cautious win rate must beat this |
| `PAPER_MIN_CONFIDENCE` | `0.60` | paper-score calls from this level |
| `EVAL_INTERVAL_SECONDS` | `5` | how often every index is evaluated |
| `HISTORY_DAYS` | `3` | tick history for training |
| `RETRAIN_HOURS` | `6` | retraining interval |
| `TRAIN_STRIDE_SECONDS` | `15` | spacing of training decision points |
| `ENTRY_LATENCY_SECONDS` | `1.0` | decision-to-purchase delay assumed in labels |
| `USE_DEEP_MODELS` | `true` | LSTM + CNN (PyTorch) |
| `MODEL_DIR` | `data/models` | where the trained model is saved |
| `DB_SCHEMA` | `ml` | Postgres schema (separate from QE/RF) |

Start with `SHADOW_MODE=true` on `DERIV_ACCOUNT_MODE=DEMO`.

`GET /stats` shows the model's test report, stacker weights, the gate's
evidence per hold, the agent's memory, and the latest best call per index.
The `predictions` table holds every paper-scored call.

## Files

```
run.py                   bot: startup, history, training process, evaluation loop, trades, settlement
app/ml/features.py       feature engineering + labels (shared by training and live)
app/ml/dataset.py        decision points, labels for 20 holds, time split
app/ml/models.py         10 classical models
app/ml/deep.py           LSTM and CNN (PyTorch)
app/ml/trainer.py        training pipeline, stacker, calibration, test report, save/load
app/ml/engine.py         live signal layer, tick store
app/ml/gate.py           the 70% gate and paper scoring
app/ml/agent.py          reinforcement-learning agent
app/deriv/client.py      Deriv API (adds tick-duration proposals and tick history pages)
app/data/storage.py      journal (adds the predictions table and ML columns)
```
