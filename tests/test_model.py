import numpy as np
import pytest

from mmm import CHANNELS, MMM, generate
from mmm.analysis import roi_table, truth_params
from mmm.metrics import mape, r2
from mmm.model import solve_coefs


def test_metrics_basic():
    y = np.array([100.0, 200, 300])
    assert r2(y, y) == 1.0
    assert mape(y, y * 1.1) == pytest.approx(10.0)


def test_time_series_splits_never_leak_future():
    for tr, va in MMM.ts_splits(100, 4):
        assert tr.max() < va.min()
        assert tr[0] == 0
    splits = list(MMM.ts_splits(100, 4))
    assert splits[-1][1][-1] == 99


def test_solver_enforces_nonnegative_media():
    rng = np.random.default_rng(0)
    Xm = rng.random((80, 2))
    Xc = np.ones((80, 1))
    y = 10 - 5 * Xm[:, 0] + 3 * Xm[:, 1] + rng.normal(0, 0.1, 80)
    bm, bc = solve_coefs(Xm, Xc, y, 0.0)
    assert bm[0] == 0.0 and bm[1] > 0


def test_solver_recovers_exact_linear_model():
    rng = np.random.default_rng(1)
    Xm = rng.random((60, 3))
    Xc = np.column_stack([np.ones(60), rng.normal(size=60)])
    y = Xm @ [2, 4, 1] + Xc @ [50, -3]
    bm, bc = solve_coefs(Xm, Xc, y, 0.0)
    assert np.allclose(bm, [2, 4, 1], atol=1e-6) and np.allclose(bc, [50, -3], atol=1e-6)


def test_fit_quality_on_holdout(fitted):
    r = fitted.result
    assert r.train_r2 > 0.9
    assert r.holdout_r2 > 0.8
    assert r.holdout_mape < 4.0
    assert np.isfinite(r.cv_mape)


def test_media_coefficients_nonnegative(fitted):
    assert (fitted.result.params["beta"] >= 0).all()


def test_decay_recovery_for_long_carryover_channel(fitted, data):
    # TV has the strongest carry-over (true decay 0.7) and must be recovered as such
    p = fitted.result.params
    assert p.at["tv", "decay"] == pytest.approx(0.7, abs=0.15)
    assert p.at["tv", "decay"] > p.at["search_ads", "decay"]


def test_roi_recovery_for_large_channels(fitted, data):
    df, _, truth = data
    est = roi_table(df, fitted.result.params)["roi"]
    tru = roi_table(df, truth_params(df, truth))["roi"]
    for c in ["search_ads", "tv", "social_ads"]:
        assert abs(est[c] / tru[c] - 1) < 0.25, c


def test_decomposition_adds_up(fitted, data):
    from mmm.analysis import decomposition
    df = data[0]
    d = decomposition(fitted, df)
    assert np.allclose(d["fitted"], fitted.predict(df))
    assert np.allclose(d["baseline"] + d[CHANNELS].sum(axis=1), d["fitted"])


def test_predict_requires_fit():
    with pytest.raises(RuntimeError):
        MMM(CHANNELS).predict(generate(n_weeks=60, seed=0)[0])


def test_no_media_effect_gives_small_media_share():
    """If revenue does not depend on media, the model must not invent large effects."""
    df, _, _ = generate(seed=5)
    rng = np.random.default_rng(0)
    t = np.arange(len(df))
    df["revenue"] = 200_000 + 100 * t + 15_000 * np.sin(2 * np.pi * t / 52) + 20_000 * df["promo"] \
        + rng.normal(0, 4_000, len(df))
    m = MMM(CHANNELS, decays=[0.0, 0.4, 0.8], half_sats=[0.6, 1.2], slopes=[1.0, 2.0], n_sweeps=1,
            polish=False)
    m.fit(df, holdout_weeks=0)
    media = m.channel_contributions(df).to_numpy().sum()
    assert media / df["revenue"].sum() < 0.05
