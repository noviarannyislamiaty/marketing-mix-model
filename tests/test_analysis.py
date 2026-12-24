import numpy as np
import pandas as pd
import pytest

from mmm import CHANNELS
from mmm.analysis import (bootstrap_roi, optimize_budget, replay_uplift, response_curves, roi_table,
                          steady_state_response, truth_params, uplift_summary)


@pytest.fixture
def params():
    return pd.DataFrame({"decay": [0.2, 0.5, 0.3], "half_sat": [1.0, 1.0, 0.5],
                         "slope": [1.5, 1.0, 2.0], "beta": [50_000, 20_000, 30_000],
                         "scale": [10_000, 5_000, 8_000]}, index=["a", "b", "c"])


def test_optimizer_respects_budget_and_bounds(params):
    cur = {"a": 10_000, "b": 5_000, "c": 8_000}
    alloc = optimize_budget(params, cur, min_mult=0.5, max_mult=1.5)
    assert alloc["optimal_spend"].sum() == pytest.approx(23_000, rel=1e-6)
    assert (alloc["optimal_spend"] >= alloc["min_spend"] - 1e-6).all()
    assert (alloc["optimal_spend"] <= alloc["max_spend"] + 1e-6).all()


def test_optimizer_never_worse_than_current(params):
    cur = {"a": 10_000, "b": 5_000, "c": 8_000}
    s = uplift_summary(optimize_budget(params, cur))
    assert s["weekly_uplift"] >= -1e-6


def test_optimizer_equalizes_identical_channels():
    p = pd.DataFrame({"decay": [0.3] * 3, "half_sat": [1.0] * 3, "slope": [1.0] * 3,
                      "beta": [10_000] * 3, "scale": [1_000] * 3}, index=list("xyz"))
    alloc = optimize_budget(p, {"x": 500, "y": 1_000, "z": 1_500}, min_mult=0.1, max_mult=5)
    assert np.allclose(alloc["optimal_spend"], 1_000, rtol=1e-3)


def test_optimizer_matches_kkt_marginal_returns(params):
    """At an interior optimum all channels have equal marginal return."""
    from mmm.transforms import hill_derivative
    alloc = optimize_budget(params, {"a": 10_000, "b": 5_000, "c": 8_000}, min_mult=0.01, max_mult=10)
    x = alloc["optimal_spend"]
    mr = params["beta"] * hill_derivative(x / params["scale"], params["half_sat"], params["slope"]) / params["scale"]
    assert mr.max() / mr.min() < 1.01


def test_optimizer_infeasible_bounds_raise(params):
    with pytest.raises(ValueError):
        optimize_budget(params, {"a": 1, "b": 1, "c": 1}, total_budget=100, min_mult=0.5, max_mult=2)


def test_higher_budget_gives_more_revenue(params):
    cur = {"a": 10_000, "b": 5_000, "c": 8_000}
    lo = optimize_budget(params, cur, total_budget=20_000, min_mult=0.2, max_mult=3)
    hi = optimize_budget(params, cur, total_budget=30_000, min_mult=0.2, max_mult=3)
    assert hi["optimal_revenue"].sum() > lo["optimal_revenue"].sum()


def test_response_curves_monotone_and_start_at_zero(params):
    rc = response_curves(params)
    for _, g in rc.groupby("channel"):
        assert g["weekly_revenue"].iloc[0] == 0
        assert np.all(np.diff(g["weekly_revenue"]) >= 0)


def test_steady_state_response_below_beta(params):
    r = steady_state_response(params, {"a": 1e9, "b": 1e9, "c": 1e9})
    assert (r <= params["beta"] + 1e-6).all()


def test_true_mroi_below_roi_for_concave_channel(data):
    df, _, truth = data
    t = roi_table(df, truth_params(df, truth))
    # social and email have slope <= 1.2 (concave everywhere): marginal ROI < average ROI
    assert t.at["social_ads", "mroi"] < t.at["social_ads", "roi"]
    assert t.at["email", "mroi"] < t.at["email", "roi"]
    assert t["contribution_share"].sum() == pytest.approx(1.0)


def test_recommended_plan_improves_true_revenue(fitted, data):
    """The decisive check: the plan from the fitted model must also help under the TRUE curves."""
    df, _, truth = data
    cur = {c: df[c].mean() for c in CHANNELS}
    alloc = optimize_budget(fitted.result.params, cur, min_mult=0.5, max_mult=1.75)
    tp = truth_params(df, truth)
    gain = steady_state_response(tp, alloc["optimal_spend"].to_dict()).sum() - steady_state_response(tp, cur).sum()
    assert gain > 0
    assert replay_uplift(df, fitted.result.params, alloc) > 0


def test_bootstrap_interval_contains_point_estimate(fitted, data):
    df = data[0]
    ci = bootstrap_roi(fitted, df, n_boot=40, seed=1)
    assert (ci["roi_lo"] <= ci["roi"] + 1e-9).all() and (ci["roi"] <= ci["roi_hi"] + 1e-9).all()
    assert (ci["roi_hi"] - ci["roi_lo"] > 0).all()


def test_bootstrap_with_hyper_refit_is_wider(fitted, data):
    df = data[0]
    narrow = bootstrap_roi(fitted, df, n_boot=15, seed=2)
    wide = bootstrap_roi(fitted, df, n_boot=15, seed=2, refit_hyper=True)
    w_n = (narrow["roi_hi"] - narrow["roi_lo"]).mean()
    w_w = (wide["roi_hi"] - wide["roi_lo"]).mean()
    assert w_w > w_n
