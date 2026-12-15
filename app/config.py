"""
Central configuration for ML (machine-learning Rise/Fall bot). Everything
secret or environment-specific comes from env vars so the same image runs
unmodified on Railway. Connection, database, staking and safety settings use
the same variable names as QE/RF, so an existing setup carries over.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import List

try:  # on a PC, settings can live in a .env file next to run.py (Railway uses real env vars)
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))
except ImportError:
    pass


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _env_list(name: str, default: List[str]) -> List[str]:
    val = os.getenv(name)
    if not val:
        return default
    return [s.strip() for s in val.split(",") if s.strip()]


def parse_durations(raw: str) -> List[int]:
    """'1-10' or '1,2,5' or '3-7,10' -> sorted minutes."""
    out = set()
    for part in (raw or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = (int(x) for x in part.split("-", 1))
            out.update(range(min(a, b), max(a, b) + 1))
        else:
            out.add(int(part))
    return sorted(d for d in out if d >= 1)


@dataclass
class StakingConfig:
    # "xml_martingale" (the XML's ladder) or "fixed"
    mode: str = field(default_factory=lambda: os.getenv("STAKING_MODE", "xml_martingale"))
    # [XML] First Stake = 1
    first_stake: float = field(default_factory=lambda: float(os.getenv("FIRST_STAKE", "1.0")))
    minimum_stake: float = field(default_factory=lambda: float(os.getenv("STAKING_MINIMUM_STAKE", "0.35")))
    # [ADDED] hard ceiling applied AFTER the ladder. The XML had none: with
    # first stake 1 / factor 1.5 / level 5 its top rung is 97.66. Set this to
    # 100 to reproduce the XML exactly.
    maximum_stake: float = field(default_factory=lambda: float(os.getenv("STAKING_MAXIMUM_STAKE", "25.0")))
    # [XML] Martingale Factor = 1.5: each loss does Stake += Stake * factor,
    # i.e. the stake is multiplied by (1 + factor) = 2.5.
    martingale_factor: float = field(default_factory=lambda: float(os.getenv("MARTINGALE_FACTOR", "1.5")))
    # [XML] Martingale Level = 5: escalate through the first 5 losses, then
    # drop back to the first stake until a win resets the streak.
    martingale_level: int = field(default_factory=lambda: int(os.getenv("MARTINGALE_LEVEL", "5")))
    # [XML] Do Martingale After = 1: start escalating from the 1st loss.
    martingale_start: int = field(default_factory=lambda: int(os.getenv("MARTINGALE_START", "1")))
@dataclass
class Config:
    # --- Deriv connection ---
    deriv_api_token: str = field(default_factory=lambda: os.getenv("DERIV_API_TOKEN", ""))
    deriv_app_id: str = field(default_factory=lambda: os.getenv("DERIV_APP_ID", "1089"))
    deriv_endpoint: str = field(
        default_factory=lambda: os.getenv("DERIV_WS_URL", "wss://ws.derivws.com/websockets/v3")
    )
    # DEMO is the only default that is safe; LIVE must be requested explicitly.
    account_mode: str = field(default_factory=lambda: os.getenv("DERIV_ACCOUNT_MODE", "DEMO").upper())

    # --- persistence ---
    database_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", ""))
    sqlite_path: str = field(default_factory=lambda: os.getenv("SQLITE_PATH", "data/ml.db"))
    # own Postgres schema so ML never collides with QE/RF tables in one database
    db_schema: str = field(default_factory=lambda: os.getenv("DB_SCHEMA", "ml").strip())
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    # --- market and contract ---
    symbols: List[str] = field(default_factory=lambda: _env_list(
        "SYMBOLS", ["R_10", "R_25", "R_50", "R_75", "R_100",
                    "1HZ10V", "1HZ25V", "1HZ50V", "1HZ75V", "1HZ100V"]))
    # holds the signal layer may choose from
    tick_durations: List[int] = field(default_factory=lambda: parse_durations(os.getenv("TICK_DURATIONS", "1-10")))
    minute_durations: List[int] = field(default_factory=lambda: parse_durations(os.getenv("MINUTE_DURATIONS", "1-10")))

    # --- the signal layer ---
    # THE trading rule: the calibrated probability of the chosen side must be
    # at least this, AND proven (see gate.py)
    min_confidence: float = field(default_factory=lambda: float(os.getenv("MIN_CONFIDENCE", "0.70")))
    # predictions at >= MIN_CONFIDENCE must have won at least this often ...
    min_proven_hit: float = field(default_factory=lambda: float(os.getenv("MIN_PROVEN_HIT", "0.70")))
    # ... over at least this many scored predictions
    min_evidence: int = field(default_factory=lambda: int(os.getenv("MIN_EVIDENCE", "30")))
    # ... and the cautious (90% lower-bound) win rate must beat this
    break_even: float = field(default_factory=lambda: float(os.getenv("BREAK_EVEN", "0.53")))
    # paper-trade every prediction at or above this (the gate's evidence; 0.6 also
    # shows how well 60-70% calls do)
    paper_min_confidence: float = field(default_factory=lambda: float(os.getenv("PAPER_MIN_CONFIDENCE", "0.60")))
    # which signals may open trades: "model" (calibrated probability + 70% gate),
    # "vote" (feature vote: the strongest call across all indices), or "both"
    signal_mode: str = field(default_factory=lambda: os.getenv("SIGNAL_MODE", "both").strip().lower())
    # feature vote: share of the 16 feature groups that must agree on the side
    vote_min_agreement: float = field(default_factory=lambda: float(os.getenv("VOTE_MIN_AGREEMENT", "0.75")))
    # seconds between evaluations of every index
    eval_interval_seconds: float = field(default_factory=lambda: float(os.getenv("EVAL_INTERVAL_SECONDS", "5")))
    # --- training ---
    history_days: float = field(default_factory=lambda: float(os.getenv("HISTORY_DAYS", "3")))
    retrain_hours: float = field(default_factory=lambda: float(os.getenv("RETRAIN_HOURS", "6")))
    train_stride_seconds: float = field(default_factory=lambda: float(os.getenv("TRAIN_STRIDE_SECONDS", "15")))
    # seconds from decision to purchase: labels assume the entry tick is the
    # first tick after this delay, as it is live
    entry_latency_seconds: float = field(default_factory=lambda: float(os.getenv("ENTRY_LATENCY_SECONDS", "1.0")))
    use_deep_models: bool = field(default_factory=lambda: _env_bool("USE_DEEP_MODELS", True))
    model_dir: str = field(default_factory=lambda: os.getenv("MODEL_DIR", "data/models"))

    # --- quote sanity ---
    # never buy a quote paying less than this multiple of the stake
    min_payout_multiplier: float = field(default_factory=lambda: float(os.getenv("MIN_PAYOUT_MULTIPLIER", "1.5")))
    # after a decision whose quote was refused, wait this long on that index
    quote_cooldown_seconds: float = field(default_factory=lambda: float(os.getenv("QUOTE_COOLDOWN_SECONDS", "30")))
    # rest after every settled trade (0 = no rest)
    trade_cooldown_seconds: float = field(default_factory=lambda: float(os.getenv("TRADE_COOLDOWN_SECONDS", "0")))
    # --- session limits (UTC day, restart-safe, from the journal) ---
    target_profit: float = field(default_factory=lambda: float(os.getenv("TARGET_PROFIT", "62")))
    stop_loss: float = field(default_factory=lambda: float(os.getenv("STOP_LOSS", "200")))
    session_halt: bool = field(default_factory=lambda: _env_bool("SESSION_HALT", True))

    # --- risk rails ---
    max_concurrent_contracts: int = field(default_factory=lambda: int(os.getenv("MAX_CONCURRENT_CONTRACTS", "1")))
    max_concurrent_per_symbol: int = 1
    max_daily_exposure: float = field(default_factory=lambda: float(os.getenv("MAX_DAILY_EXPOSURE", "0")))
    # 0 = no cap
    caution_cooldown_seconds: int = field(default_factory=lambda: int(os.getenv("CAUTION_COOLDOWN_SECONDS", "120")))
    # --- execution ---
    # true = decide, log and settle against the real market, but never buy
    shadow_mode: bool = field(default_factory=lambda: _env_bool("SHADOW_MODE", True))
    scan_interval_seconds: float = field(default_factory=lambda: float(os.getenv("SCAN_INTERVAL_SECONDS", "10")))
    health_port: int = field(default_factory=lambda: int(os.getenv("PORT", "8080")))
    staking: StakingConfig = field(default_factory=StakingConfig)

    def holds(self) -> List[tuple]:
        return [("t", d) for d in self.tick_durations] + [("m", d) for d in self.minute_durations]

    def is_live(self) -> bool:
        return self.account_mode == "LIVE"

    def validate(self) -> List[str]:
        problems = []
        if self.is_live() and not self.deriv_api_token:
            problems.append("LIVE mode requested but DERIV_API_TOKEN is not set.")
        if self.staking.mode not in ("xml_martingale", "fixed"):
            problems.append("STAKING_MODE must be 'xml_martingale' or 'fixed'.")
        if self.staking.first_stake < self.staking.minimum_stake:
            problems.append("FIRST_STAKE below STAKING_MINIMUM_STAKE.")
        if self.staking.maximum_stake < self.staking.first_stake:
            problems.append("STAKING_MAXIMUM_STAKE below FIRST_STAKE.")
        if self.staking.martingale_factor < 0:
            problems.append("MARTINGALE_FACTOR must be >= 0.")
        if not self.symbols:
            problems.append("SYMBOLS is empty.")
        if any(d > 10 for d in self.tick_durations) or any(d > 10 for d in self.minute_durations):
            problems.append("TICK_DURATIONS and MINUTE_DURATIONS must be within 1-10.")
        if not self.tick_durations and not self.minute_durations:
            problems.append("No durations: set TICK_DURATIONS and/or MINUTE_DURATIONS.")
        if not 0.5 < self.min_confidence < 1.0:
            problems.append("MIN_CONFIDENCE must be between 0.5 and 1 (e.g. 0.70).")
        if self.signal_mode not in ("model", "vote", "both"):
            problems.append("SIGNAL_MODE must be model, vote or both.")
        if not 0.0 < self.vote_min_agreement <= 1.0:
            problems.append("VOTE_MIN_AGREEMENT must be between 0 and 1 (e.g. 0.75).")
        if self.min_evidence < 10:
            problems.append("MIN_EVIDENCE must be at least 10.")
        if not 0.5 <= self.history_days <= 30:
            problems.append("HISTORY_DAYS must be 0.5-30.")
        if self.retrain_hours < 0.5:
            problems.append("RETRAIN_HOURS must be at least 0.5.")
        if self.min_payout_multiplier < 1.0:
            problems.append("MIN_PAYOUT_MULTIPLIER must be >= 1.0.")
        if self.db_schema and not re.fullmatch(r"[a-z_][a-z0-9_]*", self.db_schema):
            problems.append("DB_SCHEMA must be lowercase letters, digits and _ (e.g. ml).")
        return problems


def load_config() -> Config:
    return Config()
