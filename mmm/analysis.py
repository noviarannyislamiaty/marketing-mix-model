"""Decomposition, ROI / marginal ROI, response curves, budget optimizer, bootstrap."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .model import MMM, control_matrix, solve_coefs
from .transforms import hill, hill_derivative, media_transform


# --------------------------------------------------------------- contributions
def contributions_from_params(df: pd.DataFrame, params: pd.DataFrame,
                              multipliers: dict | None = None) -> pd.DataFrame:
    """Weekly contribution per channel for any parameter table
    (columns: decay, half_sat, slope, beta, scale). Works for fitted or true params."""
    out = {}
    for c in params.index:
        s = df[c].to_numpy(float) * (multipliers or {}).get(c, 1.0)
        p = params.loc[c]
        out[c] = p["beta"] * media_transform(s, p["decay"], p["half_sat"], p["slope"], p["scale"])
    return pd.DataFrame(out, index=df.index)


def truth_params(df: pd.DataFrame, truth) -> pd.DataFrame:
    tp = truth.to_frame()[["decay", "half_sat", "slope", "beta"]].copy()
    tp["scale"] = [df[c].mean() for c in tp.index]
    return tp


def decomposition(model: MMM, df: pd.DataFrame) -> pd.DataFrame:
    """Weekly decomposition: baseline + channel contributions + fitted total."""
    contrib = model.channel_contributions(df)
    out = pd.DataFrame({"date": df["date"].to_numpy(), "actual": df["revenue"].to_numpy(),
                        "baseline": model.baseline(df)}, index=df.index)
    out = pd.concat([out, contrib], axis=1)
    out["fitted"] = out["baseline"] + contrib.sum(axis=1)
    return out


# ------------------------------------------------------------------ ROI
def roi_table(df: pd.DataFrame, params: pd.DataFrame, delta: float = 0.01) -> pd.DataFrame:
    """ROI = contribution / spend; marginal ROI = d(revenue) / d(spend) for a +1% change."""
    base = contributions_from_params(df, params)
    rows = []
    for c in params.index:
        spend = df[c].sum()
        up = contributions_from_params(df, params.loc[[c]], {c: 1 + delta})[c].sum()
        rows.append({"channel": c, "spend": spend, "contribution": base[c].sum(),
                     "roi": base[c].sum() / spend if spend else np.nan,
                     "mroi": (up - base[c].sum()) / (delta * spend) if spend else np.nan})
    t = pd.DataFrame(rows).set_index("channel")
    t["contribution_share"] = t["contribution"] / t["contribution"].sum()
    return t


# ---------------------------------------------------------- response curves
def steady_state_response(params: pd.DataFrame, weekly_spend: dict) -> pd.Series:
    """Weekly revenue each channel drives at a constant weekly spend level.

    With normalised adstock, constant spend S has adstock S, so response is
    beta * hill(S / scale)."""
    return pd.Series({c: params.at[c, "beta"] * float(hill(np.array([weekly_spend[c] / params.at[c, "scale"]]),
                                                           params.at[c, "half_sat"], params.at[c, "slope"])[0])
                      for c in params.index})


def response_curves(params: pd.DataFrame, max_multiple: float = 3.0, n: int = 61) -> pd.DataFrame:
    rows = []
    for c in params.index:
        p = params.loc[c]
        grid = np.linspace(0, max_multiple * p["scale"], n)
        resp = p["beta"] * hill(grid / p["scale"], p["half_sat"], p["slope"])
        for s, r in zip(grid, resp):
            rows.append({"channel": c, "weekly_spend": s, "weekly_revenue": r})
    return pd.DataFrame(rows)


# -------------------------------------------------------------- optimizer
def optimize_budget(params: pd.DataFrame, current: dict, total_budget: float | None = None,
                    min_mult: float | dict = 0.3, max_mult: float | dict = 2.0,
                    n_starts: int = 8, seed: int = 0) -> pd.DataFrame:
    """Maximise steady-state weekly media revenue subject to
    sum(spend) == total_budget and per-channel min/max (multiples of current spend)."""
    ch = list(params.index)
    cur = np.array([current[c] for c in ch], float)
    B = float(total_budget if total_budget is not None else cur.sum())

    def _m(v, c):
        return v[c] if isinstance(v, dict) else v
    lo = np.array([_m(min_mult, c) * current[c] for c in ch])
    hi = np.array([_m(max_mult, c) * current[c] for c in ch])
    if lo.sum() > B + 1e-6 or hi.sum() < B - 1e-6:
        raise ValueError("budget is infeasible with the given per-channel bounds")

    beta = params["beta"].to_numpy(float)
    K = params["half_sat"].to_numpy(float)
    s = params["slope"].to_numpy(float)
    sc = params["scale"].to_numpy(float)
    u = B  # rescale decision variables for numerical stability

    def neg_rev(x):
        return -float(np.sum(beta * hill(x * u / sc, K, s)))

    def neg_grad(x):
        return -beta * hill_derivative(x * u / sc, K, s) * u / sc

    cons = [{"type": "eq", "fun": lambda x: x.sum() - 1.0, "jac": lambda x: np.ones_like(x)}]
    bnds = list(zip(lo / u, hi / u))
    rng = np.random.default_rng(seed)
    starts = [np.clip(cur / cur.sum(), lo / u, hi / u)]
    for _ in range(n_starts - 1):
        w = rng.dirichlet(np.ones(len(ch)))
        starts.append(lo / u + w * (B - lo.sum()) / u)
    best = None
    for x0 in starts:
        res = minimize(neg_rev, x0, jac=neg_grad, method="SLSQP", bounds=bnds, constraints=cons,
                       options={"maxiter": 500, "ftol": 1e-12})
        x = np.clip(res.x, lo / u, hi / u)
        if abs(x.sum() - 1) < 1e-5 and (best is None or neg_rev(x) < neg_rev(best)):
            best = x
    if best is None:
        best = _greedy(neg_grad, lo / u, hi / u)
    opt = best * u
    cur_rev = steady_state_response(params, dict(zip(ch, cur)))
    opt_rev = steady_state_response(params, dict(zip(ch, opt)))
    out = pd.DataFrame({"current_spend": cur, "optimal_spend": opt,
                        "min_spend": lo, "max_spend": hi,
                        "current_revenue": cur_rev.to_numpy(), "optimal_revenue": opt_rev.to_numpy()},
                       index=pd.Index(ch, name="channel"))
    out["spend_change_pct"] = (out["optimal_spend"] / out["current_spend"] - 1) * 100
    return out


def _greedy(neg_grad, lo, hi, steps: int = 2000):
    """Fallback allocator: start at the lower bounds and hand out the remaining
    budget in small increments to the channel with the highest marginal return."""
    x = lo.copy()
    inc = (1.0 - x.sum()) / steps
    for _ in range(steps):
        g = -neg_grad(x)
        g[x + inc > hi + 1e-12] = -np.inf
        x[int(np.argmax(g))] += inc
    return x


def uplift_summary(alloc: pd.DataFrame) -> dict:
    cur = alloc["current_revenue"].sum()
    opt = alloc["optimal_revenue"].sum()
    return {"current_weekly_media_revenue": cur, "optimal_weekly_media_revenue": opt,
            "weekly_uplift": opt - cur, "uplift_pct_of_media_revenue": (opt / cur - 1) * 100,
            "weekly_budget": alloc["current_spend"].sum(),
            "optimal_budget": alloc["optimal_spend"].sum()}


def replay_uplift(df: pd.DataFrame, params: pd.DataFrame, alloc: pd.DataFrame) -> float:
    """Historical replay: scale each channel's actual weekly series by optimal/current
    and compare total media revenue over the whole period (captures adstock + flighting)."""
    mult = (alloc["optimal_spend"] / alloc["current_spend"]).to_dict()
    base = contributions_from_params(df, params).to_numpy().sum()
    new = contributions_from_params(df, params, mult).to_numpy().sum()
    return float(new - base)


# --------------------------------------------------------------- bootstrap
def bootstrap_roi(model: MMM, df: pd.DataFrame, n_boot: int = 200, block: int = 8,
                  seed: int = 7, ci: float = 0.90, refit_hyper: bool = False) -> pd.DataFrame:
    """Moving-block residual bootstrap.

    y* = fitted + block-resampled residuals (training weeks only). By default the
    adstock/saturation hyper-parameters are held at their fitted values and only
    the ridge/NNLS coefficients are re-estimated (fast, but it ignores
    hyper-parameter uncertainty, so intervals are too narrow). With
    ``refit_hyper=True`` the grid search (no Powell polish) is re-run on every
    resample as well, which gives wider and more honest intervals.
    Returns ROI / mROI point estimates with percentile intervals."""
    res = model.result
    n = res.n_train
    train = df.iloc[:n]
    p = res.params
    feats = np.column_stack([media_transform(train[c].to_numpy(float), p.at[c, "decay"], p.at[c, "half_sat"],
                                             p.at[c, "slope"], p.at[c, "scale"]) for c in res.channels])
    X_ctrl = control_matrix(n, train["promo"].to_numpy(), n_ref=n)
    fitted = feats @ p["beta"].to_numpy() + X_ctrl @ res.control_coefs.to_numpy()
    resid = train["revenue"].to_numpy(float) - fitted
    spend = train[res.channels].to_numpy(float)
    searcher = MMM(res.channels, decays=model.decays, half_sats=model.half_sats, slopes=model.slopes,
                   n_sweeps=2, polish=False, search_alpha=model.search_alpha)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    rois, mrois = [], []
    for _ in range(n_boot):
        starts = rng.integers(0, n - block + 1, n_blocks)
        r = np.concatenate([resid[s:s + block] for s in starts])[:n]
        y_star = fitted + r
        pb = p.copy()
        if refit_hyper:
            hp = searcher.search_hyperparams(spend, X_ctrl, y_star, p["scale"].to_numpy())
            pb[["decay", "half_sat", "slope"]] = hp
            f_star = searcher._features(spend, hp, p["scale"].to_numpy())
        else:
            f_star = feats
        bm, _ = solve_coefs(f_star, X_ctrl, y_star, res.alpha)
        pb["beta"] = bm
        t = roi_table(df, pb)
        rois.append(t["roi"])
        mrois.append(t["mroi"])
    rois, mrois = pd.DataFrame(rois), pd.DataFrame(mrois)
    lo_q, hi_q = (1 - ci) / 2, 1 - (1 - ci) / 2
    point = roi_table(df, p)
    return pd.DataFrame({
        "roi": point["roi"], "roi_lo": rois.quantile(lo_q), "roi_hi": rois.quantile(hi_q),
        "mroi": point["mroi"], "mroi_lo": mrois.quantile(lo_q), "mroi_hi": mrois.quantile(hi_q),
    })
