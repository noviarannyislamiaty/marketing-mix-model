"""MMM fitter.

Two-level estimation:
  * outer: search over per-channel (adstock decay, Hill K, Hill slope) using a
    grid-based coordinate descent followed by a bounded Powell polish;
  * inner: ridge regression with sign constraints (media coefficients >= 0),
    solved as a bounded least-squares problem (scipy.optimize.lsq_linear).
The ridge strength is chosen by expanding-window time-series cross-validation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear, minimize

from .metrics import mape, r2
from .transforms import media_transform

DEFAULT_DECAYS = np.round(np.arange(0.0, 0.81, 0.1), 2)
DEFAULT_HALF_SATS = np.array([0.4, 0.6, 0.8, 1.0, 1.3, 1.7, 2.2])
DEFAULT_SLOPES = np.array([1.0, 1.5, 2.0, 2.5])
DEFAULT_ALPHAS = np.array([0.0, 1e-4, 1e-3, 1e-2, 1e-1])

BOUNDS = {"decay": (0.0, 0.9), "half_sat": (0.2, 3.0), "slope": (0.5, 3.5)}


def control_matrix(n: int, promo: np.ndarray, t0: int = 0, n_ref: int | None = None) -> np.ndarray:
    """Intercept, linear trend, yearly Fourier (1 harmonic) and promo dummy."""
    t = np.arange(t0, t0 + n, dtype=float)
    n_ref = n_ref or n
    return np.column_stack([
        np.ones(n),
        t / n_ref,
        np.sin(2 * np.pi * t / 52.0),
        np.cos(2 * np.pi * t / 52.0),
        np.asarray(promo, dtype=float),
    ])


CONTROL_NAMES = ["intercept", "trend", "season_sin", "season_cos", "promo"]


def solve_coefs(X_media: np.ndarray, X_ctrl: np.ndarray, y: np.ndarray, alpha: float):
    """Ridge with non-negative media coefficients. Intercept is not penalised.

    Returns (media_coefs, control_coefs). Inputs/outputs are on the scale of y.
    """
    X = np.hstack([X_media, X_ctrl])
    n_m = X_media.shape[1]
    y_scale = np.mean(np.abs(y)) or 1.0
    ys = y / y_scale
    lb = np.r_[np.zeros(n_m), np.full(X_ctrl.shape[1], -np.inf)]
    ub = np.full(X.shape[1], np.inf)
    if alpha > 0:
        pen = np.sqrt(alpha * X.shape[0]) * np.eye(X.shape[1])
        pen[n_m, n_m] = 0.0  # intercept column (first control) unpenalised
        X = np.vstack([X, pen])
        ys = np.r_[ys, np.zeros(X.shape[1])]
    res = lsq_linear(X, ys, bounds=(lb, ub), method="bvls")
    coef = res.x * y_scale
    return coef[:n_m], coef[n_m:]


@dataclass
class FitResult:
    channels: list
    params: pd.DataFrame          # decay, half_sat, slope, beta, scale per channel
    control_coefs: pd.Series
    alpha: float
    cv_mape: float
    train_r2: float
    train_mape: float
    holdout_r2: float = float("nan")
    holdout_mape: float = float("nan")
    n_train: int = 0
    cv_table: pd.DataFrame = field(default_factory=pd.DataFrame)


class MMM:
    """Marketing mix model with geometric adstock + Hill saturation."""

    def __init__(self, channels, decays=DEFAULT_DECAYS, half_sats=DEFAULT_HALF_SATS,
                 slopes=DEFAULT_SLOPES, alphas=DEFAULT_ALPHAS, n_sweeps: int = 3,
                 polish: bool = True, cv_splits: int = 4, search_alpha: float = 1e-3):
        self.channels = list(channels)
        self.decays = np.asarray(decays)
        self.half_sats = np.asarray(half_sats)
        self.slopes = np.asarray(slopes)
        self.alphas = np.asarray(alphas)
        self.n_sweeps = n_sweeps
        self.polish = polish
        self.cv_splits = cv_splits
        self.search_alpha = search_alpha
        self.result: FitResult | None = None
        self._n_ref = None

    # ------------------------------------------------------------------ utils
    def _features(self, spend: np.ndarray, hp: np.ndarray, scales: np.ndarray) -> np.ndarray:
        cols = [media_transform(spend[:, j], *hp[j], scale=scales[j]) for j in range(len(self.channels))]
        return np.column_stack(cols)

    @staticmethod
    def _sse(X_media, X_ctrl, y, alpha):
        bm, bc = solve_coefs(X_media, X_ctrl, y, alpha)
        resid = y - X_media @ bm - X_ctrl @ bc
        return float(resid @ resid)

    # ------------------------------------------------------- hyper-param search
    def search_hyperparams(self, spend, X_ctrl, y, scales) -> np.ndarray:
        """Coordinate-descent grid search, then optional Powell polish."""
        k = len(self.channels)
        hp = np.tile([0.3, 1.0, 1.5], (k, 1)).astype(float)
        feats = self._features(spend, hp, scales)
        best = self._sse(feats, X_ctrl, y, self.search_alpha)
        for _ in range(self.n_sweeps):
            improved = False
            for j in range(k):
                cache = {}
                for d in self.decays:
                    for K in self.half_sats:
                        for s in self.slopes:
                            col = media_transform(spend[:, j], d, K, s, scales[j])
                            trial = feats.copy()
                            trial[:, j] = col
                            sse = self._sse(trial, X_ctrl, y, self.search_alpha)
                            cache[(d, K, s)] = (sse, col)
                (d, K, s), (sse, col) = min(cache.items(), key=lambda kv: kv[1][0])
                if sse < best - 1e-9:
                    best = sse
                    hp[j] = [d, K, s]
                    feats[:, j] = col
                    improved = True
            if not improved:
                break

        if self.polish:
            lo = np.array([BOUNDS["decay"][0], BOUNDS["half_sat"][0], BOUNDS["slope"][0]] * k)
            hi = np.array([BOUNDS["decay"][1], BOUNDS["half_sat"][1], BOUNDS["slope"][1]] * k)

            def obj(v):
                v = np.clip(v, lo, hi)
                return self._sse(self._features(spend, v.reshape(k, 3), scales), X_ctrl, y,
                                 self.search_alpha)

            res = minimize(obj, hp.ravel(), method="Powell",
                           bounds=list(zip(lo, hi)), options={"maxfev": 3000, "xtol": 1e-3})
            if res.fun < best:
                hp = np.clip(res.x, lo, hi).reshape(k, 3)
        return hp

    # ----------------------------------------------------------------- CV
    @staticmethod
    def ts_splits(n: int, n_splits: int, min_train: int | None = None):
        """Expanding-window splits: train = [0, a), validate = [a, b)."""
        min_train = min_train or max(n // 2, 10)
        fold = (n - min_train) // n_splits
        if fold < 1:
            raise ValueError("not enough rows for the requested number of splits")
        for i in range(n_splits):
            a = min_train + i * fold
            b = a + fold if i < n_splits - 1 else n
            yield np.arange(0, a), np.arange(a, b)

    def select_alpha(self, feats, X_ctrl, y):
        rows = []
        for alpha in self.alphas:
            errs = []
            for tr, va in self.ts_splits(len(y), self.cv_splits):
                bm, bc = solve_coefs(feats[tr], X_ctrl[tr], y[tr], alpha)
                pred = feats[va] @ bm + X_ctrl[va] @ bc
                errs.append(mape(y[va], pred))
            rows.append({"alpha": alpha, "cv_mape": float(np.mean(errs)),
                         **{f"fold{i + 1}_mape": e for i, e in enumerate(errs)}})
        table = pd.DataFrame(rows)
        best = table.loc[table["cv_mape"].idxmin()]
        return float(best["alpha"]), float(best["cv_mape"]), table

    # ---------------------------------------------------------------- fit
    def fit(self, df: pd.DataFrame, target: str = "revenue", holdout_weeks: int = 0) -> FitResult:
        n = len(df)
        n_train = n - holdout_weeks
        self._n_ref = n_train
        spend_all = df[self.channels].to_numpy(float)
        y_all = df[target].to_numpy(float)
        X_ctrl_all = control_matrix(n, df["promo"].to_numpy(), n_ref=n_train)
        scales = spend_all[:n_train].mean(axis=0)
        scales[scales <= 0] = 1.0

        spend, y, X_ctrl = spend_all[:n_train], y_all[:n_train], X_ctrl_all[:n_train]
        hp = self.search_hyperparams(spend, X_ctrl, y, scales)
        feats = self._features(spend, hp, scales)
        alpha, cv_mape, table = self.select_alpha(feats, X_ctrl, y)
        bm, bc = solve_coefs(feats, X_ctrl, y, alpha)

        params = pd.DataFrame(hp, columns=["decay", "half_sat", "slope"], index=self.channels)
        params["beta"] = bm
        params["scale"] = scales
        params.index.name = "channel"
        self.result = FitResult(
            channels=self.channels, params=params,
            control_coefs=pd.Series(bc, index=CONTROL_NAMES), alpha=alpha, cv_mape=cv_mape,
            train_r2=0.0, train_mape=0.0, n_train=n_train, cv_table=table)
        pred = self.predict(df)
        self.result.train_r2 = r2(y, pred[:n_train])
        self.result.train_mape = mape(y, pred[:n_train])
        if holdout_weeks > 0:
            self.result.holdout_r2 = r2(y_all[n_train:], pred[n_train:])
            self.result.holdout_mape = mape(y_all[n_train:], pred[n_train:])
        return self.result

    # ------------------------------------------------------------ predict
    def _check(self):
        if self.result is None:
            raise RuntimeError("model is not fitted")

    def channel_contributions(self, df: pd.DataFrame, spend_override: dict | None = None) -> pd.DataFrame:
        """Per-week contribution of each channel (USD)."""
        self._check()
        p = self.result.params
        out = {}
        for c in self.channels:
            s = df[c].to_numpy(float)
            if spend_override and c in spend_override:
                s = np.asarray(spend_override[c], float)
            out[c] = p.at[c, "beta"] * media_transform(s, p.at[c, "decay"], p.at[c, "half_sat"],
                                                      p.at[c, "slope"], p.at[c, "scale"])
        return pd.DataFrame(out, index=df.index)

    def baseline(self, df: pd.DataFrame) -> np.ndarray:
        self._check()
        X_ctrl = control_matrix(len(df), df["promo"].to_numpy(), n_ref=self._n_ref)
        return X_ctrl @ self.result.control_coefs.to_numpy()

    def predict(self, df: pd.DataFrame, spend_override: dict | None = None) -> np.ndarray:
        return self.baseline(df) + self.channel_contributions(df, spend_override).sum(axis=1).to_numpy()
