"""
The 70% gate, and how it avoids deadlock.

A prediction may open a trade only when:
  1. its calibrated probability for the chosen side is >= MIN_CONFIDENCE (0.70)
  2. that 70% is PROVEN for this hold: predictions the CURRENT model scored
     at >= 70% for this hold actually won >= MIN_HIT (70%) of the time, on
     data it never trained on, over at least MIN_EVIDENCE of them, and even
     the cautious (90% Wilson lower bound) win rate beats break-even.
     Evidence is taken per index when it has enough, otherwise pooled across
     indices for the same hold -- unless that index's own record is already
     clearly losing.

No deadlock: the evidence NEVER depends on trades.
  * Each training scores the new model on its untouched TEST slice. Those
    predictions seed the gate before the first live decision.
  * Live, every prediction at >= PAPER_MIN is paper-traded: the bot notes
    the side, waits for the real expiry tick and scores it, whether or not
    a trade was opened. So a hold that is waiting for proof keeps collecting
    it, a hold that was proven and then started failing loses its pass, and
    the model keeps retraining on fresh data every few hours.
"""
from __future__ import annotations

import math
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple



def wilson_lower(wins: float, n: float, z: float = 1.2816) -> float:
    if n <= 0:
        return 0.0
    p = wins / n
    den = 1 + z * z / n
    centre = p + z * z / (2 * n)
    rad = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - rad) / den


@dataclass
class GateStatus:
    passed: bool
    reason: str
    n: float
    hit: Optional[float]
    lower: Optional[float]
    scope: str                     # "index" | "pooled" | "-"


class Validator:
    def __init__(self, min_conf: float = 0.70, min_hit: float = 0.70, min_evidence: int = 30,
                 break_even: float = 0.53, halflife_hours: float = 72.0, max_per_hold: int = 20_000):
        self.min_conf, self.min_hit, self.min_evidence = min_conf, min_hit, min_evidence
        self.break_even = break_even
        self.lam = math.log(2) / (halflife_hours * 3600.0)
        self.max_per_hold = max_per_hold
        self.model_id: Optional[str] = None
        self._lock = threading.Lock()
        self.by_hold: Dict[tuple, deque] = defaultdict(lambda: deque(maxlen=self.max_per_hold))
        self.scored = 0

    def set_model(self, model_id: str, seed_records: List[dict]) -> None:
        """New model: its own test-slice predictions are its starting evidence."""
        with self._lock:
            self.model_id = model_id
            self.by_hold = defaultdict(lambda: deque(maxlen=self.max_per_hold))
            self.scored = 0
        for r in seed_records:
            self.add(dict(r, model_id=model_id))

    def add(self, rec: dict) -> None:
        if rec.get("model_id") != self.model_id:
            return
        with self._lock:
            self.scored += 1
            if rec["p_side"] >= self.min_conf:      # only confident calls count toward the gate
                self.by_hold[(rec["unit"], int(rec["duration"]))].append(
                    (rec["symbol"], float(rec["t"]), bool(rec["won"]), rec.get("source") == "test"))

    def _stats(self, symbol: Optional[str], unit: str, d: int, now: float) -> Tuple[float, float]:
        with self._lock:
            recs = list(self.by_hold.get((unit, d), ()))
        n = w = 0.0
        for sym, t, won, is_test in recs:
            if symbol is not None and sym != symbol:
                continue
            wt = 1.0 if is_test else math.exp(-self.lam * max(0.0, now - t))
            n += wt
            w += wt * won
        return n, w

    def status(self, symbol: str, unit: str, d: int, now: Optional[float] = None) -> GateStatus:
        now = now or time.time()
        hold = f"{d}{unit}"
        ns, ws = self._stats(symbol, unit, d, now)
        if ns >= self.min_evidence:
            return self._judge(ns, ws, f"{symbol} {hold}", "index")
        if ns >= 10 and (ws + 1) / (ns + 2) < self.break_even:
            return GateStatus(False, f"{symbol} {hold}: its own record at >=70% is losing "
                                     f"({ws:.0f}/{ns:.0f})", ns, ws / ns, wilson_lower(ws, ns), "index")
        nh, wh = self._stats(None, unit, d, now)
        if nh >= self.min_evidence:
            return self._judge(nh, wh, f"{hold} (all indices)", "pooled")
        return GateStatus(False, f"{hold}: {nh:.0f}/{self.min_evidence} proven predictions at >=70% so far "
                                 f"(collecting from paper trades)", nh, (wh / nh) if nh else None, None, "-")

    def _judge(self, n, w, label, scope) -> GateStatus:
        hit = w / n
        lo = wilson_lower(w, n)
        if hit < self.min_hit:
            return GateStatus(False, f"{label}: predictions at >=70% won only {hit:.0%} ({w:.0f}/{n:.0f})",
                              n, hit, lo, scope)
        if lo < self.break_even:
            return GateStatus(False, f"{label}: won {hit:.0%} but on too little evidence "
                                     f"(cautious {lo:.0%} < break-even {self.break_even:.0%})", n, hit, lo, scope)
        return GateStatus(True, f"{label}: PROVEN {hit:.0%} over {n:.0f} predictions (cautious {lo:.0%})",
                          n, hit, lo, scope)

    def summary(self, holds: List[tuple]) -> dict:
        now = time.time()
        out = {}
        for unit, d in holds:
            n, w = self._stats(None, unit, d, now)
            out[f"{d}{unit}"] = {"n_at_70": round(n, 1), "hit": round(w / n, 3) if n else None,
                                 "proven": n >= self.min_evidence and self._judge(n, w, "", "").passed}
        return {"model_id": self.model_id, "predictions_scored": self.scored, "by_hold": out}


class PaperBook:
    """Paper trades scored at the real expiry tick exactly the way Deriv
    settles Rise/Fall: entry = first tick after the purchase moment; exit =
    the d-th tick after entry (tick holds) or the last tick at or before
    expiry (minute holds).

    Used twice: for the gate's evidence (one open paper per index+hold, so
    nothing is double counted) and for SHADOW_MODE trades (keyed by trade id).
    Must be called from one thread (the event loop)."""

    def __init__(self, paper_min: float = 0.60, latency: float = 1.0):
        self.paper_min = paper_min
        self.latency = latency
        self.open: Dict[object, dict] = {}

    def offer(self, model_id: str, symbol: str, unit: str, d: int, side: str, p_side: float,
              t_decision: float) -> bool:
        key = (symbol, unit, d)
        if p_side < self.paper_min or key in self.open:
            return False
        self.track(key, symbol, unit, d, side, t_decision, model_id=model_id, p_side=p_side)
        return True

    def track(self, key, symbol: str, unit: str, d: int, side: str, t_decision: float, **extra) -> None:
        self.open[key] = {"key": key, "symbol": symbol, "unit": unit, "duration": int(d), "side": side,
                          "t": float(t_decision), "t_buy": float(t_decision) + self.latency,
                          "entry": None, "ticks_after": 0, "last": None, **extra}

    def on_tick(self, symbol: str, t: float, price: float) -> List[dict]:
        """Feed every tick of `symbol`; returns the papers it settled."""
        done = []
        for key in [k for k, p in self.open.items() if p["symbol"] == symbol]:
            p = self.open[key]
            if p["entry"] is None:
                if t > p["t_buy"]:
                    p["entry"], p["entry_t"], p["last"] = price, t, price
                continue
            if p["unit"] == "t":
                p["ticks_after"] += 1
                if p["ticks_after"] >= p["duration"]:
                    done.append(self._close(key, price))
            else:
                if t > p["t_buy"] + 60.0 * p["duration"]:   # the previous tick was the exit
                    done.append(self._close(key, p["last"]))
                else:
                    p["last"] = price
        return done

    def _close(self, key, exit_price) -> dict:
        p = self.open.pop(key)
        if p["side"] == "RISE":
            won = exit_price > p["entry"]
        else:
            won = exit_price < p["entry"]
        out = dict(p)
        out.update({"won": bool(won), "exit": exit_price, "source": "paper"})
        return out

    def drop_stale(self, now: float, max_age: float = 1200.0) -> int:
        """Papers whose ticks stopped arriving (long disconnect) are dropped, never guessed."""
        stale = [k for k, p in self.open.items() if now - p["t"] > max_age]
        for k in stale:
            self.open.pop(k)
        return len(stale)
