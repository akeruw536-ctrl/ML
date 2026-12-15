"""
Reinforcement-learning agent (contextual bandit) -- the bot's own
rewards and punishments.

  Context = index | tick-or-minute holds | confidence band (70-75, 75-80, 80+)
  Arms    = hold length 1..10 (ticks or minutes)
  Reward  = +profit/stake for a win (e.g. +0.95), punishment -1 for a loss.
            Learns from every settled trade (weight 1) and from every paper
            trade the signal layer scored at >= 70% (weight 0.5) -- so it
            keeps learning while the bot waits, and never needs trades to
            start learning.
  Memory  = recency-weighted (DECAY per update in a context) so it adapts.

What it decides, AFTER the 70% gate has passed:
  * hold: the duration model's best proven hold, unless another proven hold
    has a clearly better record in this context (>= MIN_EVIDENCE results);
  * take/skip: takes the trade unless its own record for this context and
    hold loses money at the real payout. A punished situation is still
    retried now and then (Thompson sampling) so it can recover.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

MIN_EVIDENCE = 10.0
DECAY = 0.995
DEFAULT_PAYOUT = 1.95
PAPER_WEIGHT = 0.5


def band(p: float) -> str:
    if p >= 0.80:
        return "p80+"
    if p >= 0.75:
        return "p75-80"
    return "p70-75"


def context_key(symbol: str, unit: str, p: float, kind: str = "model") -> str:
    if kind == "vote":
        a = "a90+" if p >= 0.9 else ("a80-90" if p >= 0.8 else "a<80")
        return f"vote|{symbol}|{'ticks' if unit == 't' else 'minutes'}|{a}"
    return f"{symbol}|{'ticks' if unit == 't' else 'minutes'}|{band(p)}"


@dataclass
class AgentDecision:
    take: bool
    duration: int
    reason: str
    context: str


class RewardAgent:
    def __init__(self, seed: Optional[int] = None):
        self.won: Dict[str, np.ndarray] = {}
        self.lost: Dict[str, np.ndarray] = {}
        self.payout: Dict[tuple, float] = {}
        self.rng = np.random.default_rng(seed)
        self.updates = 0
        self.reward_total = 0.0

    def _arms(self, ctx):
        if ctx not in self.won:
            self.won[ctx] = np.zeros(10)
            self.lost[ctx] = np.zeros(10)
        return self.won[ctx], self.lost[ctx]

    def typical_payout(self, symbol: str, unit: str, d: int) -> float:
        return self.payout.get((symbol, unit, d), DEFAULT_PAYOUT)

    def observe_quote(self, symbol: str, unit: str, d: int, mult: float) -> None:
        if mult and mult > 1:
            k = (symbol, unit, d)
            self.payout[k] = mult if k not in self.payout else 0.8 * self.payout[k] + 0.2 * mult

    def record(self, ctx: str, d: int):
        w, l = self._arms(ctx)
        return float(w[d - 1]), float(l[d - 1])

    def _proven_value(self, ctx, symbol, unit, d) -> Optional[float]:
        w, l = self.record(ctx, d)
        if w + l < MIN_EVIDENCE:
            return None
        return (w + 1) / (w + l + 2) * self.typical_payout(symbol, unit, d) - 1.0

    def decide(self, symbol: str, unit: str, p_side: float, best_d: int, proven: List[int],
               multiplier: Optional[float] = None, kind: str = "model") -> AgentDecision:
        ctx = context_key(symbol, unit, p_side, kind)
        d = best_d
        reason = f"AGENT KEEPS {d}{unit}"
        base = self._proven_value(ctx, symbol, unit, d)
        for alt in proven:
            v = self._proven_value(ctx, symbol, unit, alt)
            if alt != d and v is not None and v > (base if base is not None else 0.0) + 0.03:
                d, base, reason = alt, v, f"AGENT SWITCHED TO {alt}{unit} (better record here)"
        w, l = self.record(ctx, d)
        mult = multiplier or self.typical_payout(symbol, unit, d)
        if w + l < MIN_EVIDENCE:
            return AgentDecision(True, d, f"{reason}; takes it ({w + l:.0f}/{MIN_EVIDENCE:.0f} results so far)", ctx)
        rate = (w + 1) / (w + l + 2)
        if rate * mult - 1 > 0:
            return AgentDecision(True, d, f"{reason}; takes it (record {rate:.0%} pays at {mult:.2f}x)", ctx)
        if float(self.rng.beta(w + 1, l + 1)) * mult - 1 > 0:
            return AgentDecision(True, d, f"{reason}; RETRIES (record {rate:.0%} loses; exploring)", ctx)
        return AgentDecision(False, d, f"AGENT SKIPS: record {rate:.0%} for {d}{unit} in '{ctx}' "
                                       f"loses at {mult:.2f}x", ctx)

    def learn(self, ctx: str, d: int, won: bool, profit_per_stake: float, weight: float = 1.0) -> None:
        if not ctx or not 1 <= d <= 10:
            return
        w, l = self._arms(ctx)
        w *= DECAY ** weight
        l *= DECAY ** weight
        if won:
            w[d - 1] += weight
        else:
            l[d - 1] += weight
        self.updates += 1
        self.reward_total += weight * profit_per_stake

    def learn_paper(self, rec: dict) -> None:
        if rec["p_side"] < 0.70:
            return
        ctx = context_key(rec["symbol"], rec["unit"], rec["p_side"])
        mult = self.typical_payout(rec["symbol"], rec["unit"], rec["duration"])
        self.learn(ctx, rec["duration"], rec["won"], (mult - 1) if rec["won"] else -1.0, PAPER_WEIGHT)

    def summary(self) -> dict:
        out = {}
        for ctx in sorted(self.won):
            w, l = self.won[ctx], self.lost[ctx]
            arms = {d + 1: f"{w[d]:.1f}W/{l[d]:.1f}L" for d in range(10) if w[d] + l[d] >= 0.5}
            if arms:
                out[ctx] = arms
        return {"updates": self.updates, "reward_per_stake": round(self.reward_total, 2), "contexts": out}
