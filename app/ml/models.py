"""
The model zoo. Every model answers the same question for a (decision point,
hold) pair: the probability that Rise wins. The stacker (stacker.py) then
learns how much to trust each one, per kind of hold.

Tabular models see ~110 columns: the state features + the duration features.
Sequence models see the raw recent path. All of them are trained on the
TRAIN slice only.

  name         family                      why it's here
  logistic     regression (classification) linear baseline; robust, calibrated
  linreg       regression (Ridge)          predicts the size of the move, P from its error
  svr          support vector regression   non-linear move size (RBF via Nystroem map)
  svm          support vector machine      non-linear rise/fall boundary (RBF via Nystroem)
  tree         decision tree               readable non-linear splits
  forest       random forest               many decorrelated trees: robust to overfitting
  xgboost      gradient boosting           strong on structured data
  lightgbm     gradient boosting           same family, different tree growth: diversity
  arima        time series (ARIMA(2,0,1))  linear forecast of returns at tick and minute scale
  knn          pattern recognition         finds the most similar past shapes, votes on what followed
  lstm         recurrent neural network    long dependencies in the tick + minute paths
  cnn          1-D convolutional network   local shapes / motifs in the paths
"""
from __future__ import annotations

import warnings
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.stats import norm

from app.ml.dataset import Rows
from app.ml.features import HORIZONS, FeatureBlock

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def _clip_p(p):
    return np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)


class Prep:
    """Median imputation + standardisation fitted on the training rows."""

    def fit(self, X: pd.DataFrame):
        self.cols = list(X.columns)
        A = X.to_numpy(dtype=np.float32)
        self.med = np.nanmedian(A, axis=0).astype(np.float64)
        self.med = np.where(np.isfinite(self.med), self.med, 0.0)
        A = np.where(np.isfinite(A), A, self.med)
        self.mu = A.mean(0)
        self.sd = A.std(0) + 1e-9
        return self

    def impute(self, X: pd.DataFrame) -> np.ndarray:
        A = X[self.cols].to_numpy(dtype=np.float32)
        return np.where(np.isfinite(A), A, self.med.astype(np.float32))

    def scale(self, X: pd.DataFrame) -> np.ndarray:
        return np.clip((self.impute(X) - self.mu.astype(np.float32)) / self.sd.astype(np.float32), -8, 8)


class BaseModel:
    name = "base"
    kind = "tabular"

    def fit(self, rows: Rows, blocks: Dict[str, FeatureBlock], prep: Prep, rng): ...

    def predict(self, rows: Rows, blocks: Dict[str, FeatureBlock], prep: Prep) -> np.ndarray: ...


def _sample(n, cap, rng):
    return np.arange(n) if n <= cap else np.sort(rng.choice(n, cap, replace=False))


# ------------------------------------------------------------- regression
class Logistic(BaseModel):
    name = "logistic"

    def fit(self, rows, blocks, prep, rng):
        from sklearn.linear_model import LogisticRegression
        s = _sample(len(rows.y), 300_000, rng)
        self.m = LogisticRegression(C=0.05, max_iter=300).fit(prep.scale(rows.X.iloc[s]), rows.y[s])

    def predict(self, rows, blocks, prep):
        return self.m.predict_proba(prep.scale(rows.X))[:, 1]


class _MoveModel(BaseModel):
    """Predicts the move over the hold in its own sigma; P(rise) = Phi(pred / error)."""

    def _finish(self, pred_train, z):
        self.err = float(np.std(z - pred_train)) or 1.0

    def _p(self, pred):
        return norm.cdf(pred / self.err)


class LinReg(_MoveModel):
    name = "linreg"

    def fit(self, rows, blocks, prep, rng):
        from sklearn.linear_model import Ridge
        s = _sample(len(rows.y), 300_000, rng)
        X = prep.scale(rows.X.iloc[s])
        self.m = Ridge(alpha=50.0).fit(X, rows.zret[s])
        self._finish(self.m.predict(X), rows.zret[s])

    def predict(self, rows, blocks, prep):
        return self._p(self.m.predict(prep.scale(rows.X)))


class SVR(_MoveModel):
    name = "svr"

    def fit(self, rows, blocks, prep, rng):
        from sklearn.kernel_approximation import Nystroem
        from sklearn.svm import LinearSVR
        s = _sample(len(rows.y), 60_000, rng)
        X = prep.scale(rows.X.iloc[s])
        self.map = Nystroem(gamma=1.0 / X.shape[1], n_components=300, random_state=1).fit(X[:5000])
        Z = self.map.transform(X)
        self.m = LinearSVR(C=0.01, epsilon=0.0, max_iter=3000, dual="auto").fit(Z, rows.zret[s])
        self._finish(self.m.predict(Z), rows.zret[s])

    def predict(self, rows, blocks, prep):
        return self._p(self.m.predict(self.map.transform(prep.scale(rows.X))))


class SVM(BaseModel):
    name = "svm"

    def fit(self, rows, blocks, prep, rng):
        from sklearn.kernel_approximation import Nystroem
        from sklearn.linear_model import LogisticRegression
        from sklearn.svm import LinearSVC
        s = _sample(len(rows.y), 60_000, rng)
        X = prep.scale(rows.X.iloc[s])
        self.map = Nystroem(gamma=1.0 / X.shape[1], n_components=300, random_state=2).fit(X[:5000])
        Z = self.map.transform(X)
        self.m = LinearSVC(C=0.01, max_iter=3000, dual="auto").fit(Z, rows.y[s])
        # Platt scaling of the margin
        self.platt = LogisticRegression().fit(self.m.decision_function(Z)[:, None], rows.y[s])

    def predict(self, rows, blocks, prep):
        dfn = self.m.decision_function(self.map.transform(prep.scale(rows.X)))
        return self.platt.predict_proba(dfn[:, None])[:, 1]


# ------------------------------------------------------------------ trees
class Tree(BaseModel):
    name = "tree"

    def fit(self, rows, blocks, prep, rng):
        from sklearn.tree import DecisionTreeClassifier
        s = _sample(len(rows.y), 300_000, rng)
        self.m = DecisionTreeClassifier(max_depth=6, min_samples_leaf=400, random_state=0).fit(
            prep.impute(rows.X.iloc[s]), rows.y[s])

    def predict(self, rows, blocks, prep):
        return self.m.predict_proba(prep.impute(rows.X))[:, 1]


class Forest(BaseModel):
    name = "forest"

    def fit(self, rows, blocks, prep, rng):
        from sklearn.ensemble import RandomForestClassifier
        s = _sample(len(rows.y), 120_000, rng)
        self.m = RandomForestClassifier(n_estimators=150, max_depth=10, min_samples_leaf=100,
                                        max_features="sqrt", n_jobs=-1, random_state=0).fit(
            prep.impute(rows.X.iloc[s]), rows.y[s])

    def predict(self, rows, blocks, prep):
        return self.m.predict_proba(prep.impute(rows.X))[:, 1]


class XGB(BaseModel):
    name = "xgboost"

    def fit(self, rows, blocks, prep, rng):
        import xgboost as xgb
        s = _sample(len(rows.y), 400_000, rng)
        X = rows.X.iloc[s].to_numpy(np.float32)
        n_val = max(1, len(s) // 10)        # last 10% (latest in time) for early stopping
        o = np.argsort(rows.t[s])
        tr, va = o[:-n_val], o[-n_val:]
        self.m = xgb.XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
                                   colsample_bytree=0.6, min_child_weight=50, reg_lambda=5.0,
                                   tree_method="hist", n_jobs=0, early_stopping_rounds=40,
                                   eval_metric="logloss", verbosity=0)
        self.m.fit(X[tr], rows.y[s][tr], eval_set=[(X[va], rows.y[s][va])], verbose=False)

    def predict(self, rows, blocks, prep):
        return self.m.predict_proba(rows.X.to_numpy(np.float32))[:, 1]


class LGBM(BaseModel):
    name = "lightgbm"

    def fit(self, rows, blocks, prep, rng):
        import lightgbm as lgb
        s = _sample(len(rows.y), 400_000, rng)
        X = rows.X.iloc[s].to_numpy(np.float32)
        n_val = max(1, len(s) // 10)
        o = np.argsort(rows.t[s])
        tr, va = o[:-n_val], o[-n_val:]
        self.m = lgb.LGBMClassifier(n_estimators=500, num_leaves=31, learning_rate=0.03, subsample=0.8,
                                    subsample_freq=1, colsample_bytree=0.6, min_child_samples=200,
                                    reg_lambda=5.0, verbose=-1)
        self.m.fit(X[tr], rows.y[s][tr], eval_set=[(X[va], rows.y[s][va])],
                   callbacks=[lgb.early_stopping(40, verbose=False)])

    def predict(self, rows, blocks, prep):
        return self.m.predict_proba(rows.X.to_numpy(np.float32))[:, 1]


# ------------------------------------------------------------------ ARIMA
class Arima(BaseModel):
    """ARIMA(2,0,1) on volatility-normalised returns (= ARIMA(2,1,1) on the
    log price), fitted per index at tick scale and at minute scale."""
    name = "arima"
    kind = "series"

    def fit(self, rows, blocks, prep, rng):
        self.par: Dict[tuple, tuple] = {}
        for sym, b in blocks.items():
            mine = rows.point[rows.symbol == sym]
            last = int(mine.max()) if len(mine) else len(b.idx) - 1
            tcut, bcut = int(b.idx[last]), int(max(b.aux["bpos"][last], 1))
            series = {"t": b.aux["rz_full"][:tcut + 1][-20000:],
                      "m": b.aux["bz_full"][:bcut + 1][-3000:]}
            for unit, x in series.items():
                self.par[(sym, unit)] = _fit_arma(x)

    def predict(self, rows, blocks, prep):
        out = np.full(len(rows.y), 0.5)
        for sym in np.unique(rows.symbol):
            b = blocks[sym]
            for unit in ("t", "m"):
                par = self.par.get((sym, unit))
                if par is None:
                    continue
                c, p1, p2, th = par
                x = b.aux["rz_full"] if unit == "t" else b.aux["bz_full"]
                e = lfilter([1.0], [1.0, th], x - c - p1 * _lag(x, 1) - p2 * _lag(x, 2))
                m = (rows.symbol == sym) & np.array([HORIZONS[k][0] == unit for k in rows.hk])
                if not np.any(m):
                    continue
                pts = rows.point[m]
                pos = b.idx[pts] if unit == "t" else b.aux["bpos"][pts]
                pos = np.clip(pos, 2, len(x) - 1)
                d = np.array([HORIZONS[k][1] for k in rows.hk[m]])
                f1 = c + p1 * x[pos] + p2 * x[pos - 1] + th * e[pos]
                f0 = x[pos]
                tot = np.zeros(len(pos)); prev2, prev1 = f0, f1
                tot += f1 * (d >= 1)
                for h in range(2, 11):
                    fh = c + p1 * prev1 + p2 * prev2
                    tot += fh * (d >= h)
                    prev2, prev1 = prev1, fh
                out[m] = norm.cdf(tot / np.sqrt(d))
        return out


def _lag(x, k):
    return np.concatenate([np.zeros(k), x[:-k]])


def _fit_arma(x: np.ndarray):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 300:
        return None
    try:
        from statsmodels.tsa.arima.model import ARIMA
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = ARIMA(x, order=(2, 0, 1), trend="c").fit(method_kwargs={"maxiter": 50})
        ar = r.arparams; ma = r.maparams
        c = float(r.params[0]) * (1 - ar.sum())       # statsmodels reports the mean
        return (c, float(ar[0]), float(ar[1]), float(np.clip(ma[0], -0.95, 0.95)))
    except Exception:  # noqa: BLE001 -- Yule-Walker AR(2) fallback
        r0 = np.dot(x - x.mean(), x - x.mean()) / len(x)
        r1 = np.dot(x[1:] - x.mean(), x[:-1] - x.mean()) / len(x)
        r2 = np.dot(x[2:] - x.mean(), x[:-2] - x.mean()) / len(x)
        R = np.array([[r0, r1], [r1, r0]])
        try:
            p = np.linalg.solve(R, [r1, r2])
        except np.linalg.LinAlgError:
            return None
        return (x.mean() * (1 - p.sum()), float(p[0]), float(p[1]), 0.0)


# ------------------------------------------------------ pattern recognition
class KNNPatterns(BaseModel):
    """Nearest past shapes (last 30 ticks / last 20 minutes, in sigma units);
    P(rise) = what followed the 150 most similar shapes."""
    name = "knn"
    kind = "series"
    K = 150

    def fit(self, rows, blocks, prep, rng):
        from sklearn.neighbors import NearestNeighbors
        self.nn = {}
        for unit in ("t", "m"):
            m = np.array([HORIZONS[k][0] == unit for k in rows.hk])
            if not np.any(m):
                continue
            # one row per (symbol, point): the shape and its outcomes for all holds of the unit
            keys = pd.DataFrame({"s": rows.symbol[m], "p": rows.point[m], "k": rows.hk[m], "y": rows.y[m]})
            piv = keys.pivot_table(index=["s", "p"], columns="k", values="y", aggfunc="first")
            if len(piv) > 80_000:
                piv = piv.iloc[np.sort(rng.choice(len(piv), 80_000, replace=False))]
            shapes = self._shapes(blocks, piv.index, unit)
            Y = piv.to_numpy(dtype=float)                 # NaN where not sampled
            self.nn[unit] = (NearestNeighbors(n_neighbors=self.K).fit(shapes), Y, list(piv.columns))

    @staticmethod
    def _shape(b: FeatureBlock, pts, unit):
        return b.shape_t[pts] if unit == "t" else b.shape_b[pts]

    def _shapes(self, blocks, index, unit):
        df = pd.DataFrame(list(index), columns=["s", "p"])
        out = np.zeros((len(df), 30 if unit == "t" else 20))
        for s, g in df.groupby("s"):
            out[g.index.to_numpy()] = self._shape(blocks[s], g["p"].to_numpy(), unit)
        return out

    def predict(self, rows, blocks, prep):
        out = np.full(len(rows.y), 0.5)
        for unit, (nn, Y, cols) in self.nn.items():
            m = np.array([HORIZONS[k][0] == unit for k in rows.hk])
            if not np.any(m):
                continue
            q = np.zeros((int(m.sum()), 30 if unit == "t" else 20))
            sym, pts = rows.symbol[m], rows.point[m]
            for s in np.unique(sym):
                mm = sym == s
                q[mm] = self._shape(blocks[s], pts[mm], unit)
            _, nb = nn.kneighbors(q)
            col = {c: j for j, c in enumerate(cols)}
            ks = rows.hk[m]
            res = np.full(len(ks), 0.5)
            for k in np.unique(ks):
                if k not in col:
                    continue
                sel = ks == k
                v = Y[nb[sel], col[k]]                     # (n, K)
                cnt = np.sum(np.isfinite(v), 1)
                res[sel] = (np.nansum(v, 1) + 1.0) / (cnt + 2.0)   # Laplace
            out[m] = res
        return out


def all_base_models(use_deep: bool = True) -> List[BaseModel]:
    models = [Logistic(), LinReg(), SVR(), SVM(), Tree(), Forest(), XGB(), LGBM(), Arima(), KNNPatterns()]
    if use_deep:
        from app.ml.deep import DeepSeq
        models += [DeepSeq("lstm"), DeepSeq("cnn")]
    return models
