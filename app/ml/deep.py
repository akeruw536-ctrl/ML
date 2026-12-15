"""
Deep sequence models (PyTorch, CPU).

Input per decision point:
  * the last 64 tick returns (in sigma units)
  * the last 30 one-minute bars: return, high-low range, body (sigma units)
  * the duration features are not needed: the network has one output per
    hold (20 heads: 1-10 ticks, 1-10 minutes) and learns each directly.

  lstm : two LSTM encoders (ticks, bars) -> concat -> dense -> 20 logits
  cnn  : two stacks of dilated 1-D convolutions -> global pooling -> 20 logits

Trained with a masked binary cross-entropy (a hold contributes only where
its label exists), AdamW, early stopping on the latest 10% of the training
slice.
"""
from __future__ import annotations

import os
import time
from typing import Dict

import numpy as np

from app.ml.dataset import Rows
from app.ml.features import BAR_SEQ, HORIZONS, TICK_SEQ, FeatureBlock
from app.ml.models import BaseModel

NH = len(HORIZONS)


def _torch():
    import torch
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    return torch


def _build(kind: str):
    torch = _torch()
    nn = torch.nn

    class LSTMNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.t = nn.LSTM(1, 32, batch_first=True)
            self.b = nn.LSTM(3, 24, batch_first=True)
            self.head = nn.Sequential(nn.Linear(56, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, NH))

        def forward(self, ts, bs):
            _, (ht, _) = self.t(ts.unsqueeze(-1))
            _, (hb, _) = self.b(bs)
            return self.head(torch.cat([ht[-1], hb[-1]], 1))

    class CNNNet(nn.Module):
        def __init__(self):
            super().__init__()
            def stack(cin, ch):
                return nn.Sequential(
                    nn.Conv1d(cin, ch, 3, padding=1), nn.ReLU(),
                    nn.Conv1d(ch, ch, 3, padding=2, dilation=2), nn.ReLU(),
                    nn.Conv1d(ch, ch, 3, padding=4, dilation=4), nn.ReLU())
            self.t = stack(1, 24)
            self.b = stack(3, 16)
            self.head = nn.Sequential(nn.Linear(24 * 2 + 16 * 2, 64), nn.ReLU(), nn.Dropout(0.2),
                                      nn.Linear(64, NH))

        def forward(self, ts, bs):
            a = self.t(ts.unsqueeze(1))
            b = self.b(bs.transpose(1, 2))
            z = torch.cat([a.mean(-1), a[..., -8:].mean(-1), b.mean(-1), b[..., -4:].mean(-1)], 1)
            return self.head(z)

    return LSTMNet() if kind == "lstm" else CNNNet()


class DeepSeq(BaseModel):
    kind = "series"

    def __init__(self, arch: str, epochs: int = 6, max_points: int = 120_000, time_budget: float = 600.0):
        self.name = arch
        self.arch = arch
        self.epochs = epochs
        self.max_points = max_points
        self.time_budget = time_budget

    @staticmethod
    def _points(rows: Rows):
        keys = np.char.add(rows.symbol.astype(str), np.char.add("|", rows.point.astype(str)))
        uk, inv = np.unique(keys, return_inverse=True)
        return uk, inv

    def _gather(self, rows: Rows, blocks: Dict[str, FeatureBlock]):
        uk, inv = self._points(rows)
        n = len(uk)
        TS = np.zeros((n, TICK_SEQ), np.float32)
        BS = np.zeros((n, BAR_SEQ, 3), np.float32)
        Y = np.full((n, NH), np.nan, np.float32)
        sym = np.array([k.split("|")[0] for k in uk])
        pt = np.array([int(k.split("|")[1]) for k in uk])
        for s in np.unique(sym):
            m = sym == s
            TS[m] = blocks[s].tick_seq[pt[m]]
            BS[m] = blocks[s].bar_seq[pt[m]]
        Y[inv, rows.hk] = rows.y
        return TS, BS, Y, inv

    def fit(self, rows, blocks, prep, rng):
        torch = _torch()
        torch.manual_seed(0)
        TS, BS, Y, _ = self._gather(rows, blocks)
        # time order for early stopping
        t_point = np.zeros(len(TS))
        uk, inv = self._points(rows)
        t_point[inv] = rows.t
        o = np.argsort(t_point)
        if len(o) > self.max_points:
            o = np.sort(rng.choice(o, self.max_points, replace=False))
            o = o[np.argsort(t_point[o])]
        n_val = max(1, len(o) // 10)
        tr, va = o[:-n_val], o[-n_val:]
        self.net = _build(self.arch)
        opt = torch.optim.AdamW(self.net.parameters(), lr=2e-3, weight_decay=1e-3)
        tsT, bsT, yT = torch.from_numpy(TS), torch.from_numpy(BS), torch.from_numpy(Y)

        def loss_on(ix):
            logit = self.net(tsT[ix], bsT[ix])
            y = yT[ix]
            mask = ~torch.isnan(y)
            return torch.nn.functional.binary_cross_entropy_with_logits(
                logit[mask], torch.nan_to_num(y)[mask])

        best, best_state, bad = np.inf, None, 0
        t0 = time.time()
        for ep in range(self.epochs):
            self.net.train()
            perm = rng.permutation(tr)
            for i in range(0, len(perm), 512):
                ix = torch.from_numpy(perm[i:i + 512])
                opt.zero_grad()
                loss = loss_on(ix)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                if time.time() - t0 > self.time_budget:
                    break
            self.net.eval()
            with torch.no_grad():
                vl = float(loss_on(torch.from_numpy(va)))
            if vl < best - 1e-5:
                best, bad = vl, 0
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= 2:
                    break
            if time.time() - t0 > self.time_budget:
                break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        self.val_loss = best

    def predict(self, rows, blocks, prep):
        torch = _torch()
        TS, BS, _, inv = self._gather(rows, blocks)
        out = np.zeros((len(TS), NH), np.float32)
        with torch.no_grad():
            for i in range(0, len(TS), 4096):
                out[i:i + 4096] = torch.sigmoid(self.net(torch.from_numpy(TS[i:i + 4096]),
                                                          torch.from_numpy(BS[i:i + 4096]))).numpy()
        return out[inv, rows.hk].astype(float)

    # pickling: store weights, rebuild the net on load
    def __getstate__(self):
        d = dict(self.__dict__)
        if "net" in d:
            d["net_state"] = {k: v.cpu().numpy() for k, v in d.pop("net").state_dict().items()}
        return d

    def __setstate__(self, d):
        state = d.pop("net_state", None)
        self.__dict__.update(d)
        if state is not None:
            torch = _torch()
            self.net = _build(self.arch)
            self.net.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})
            self.net.eval()
