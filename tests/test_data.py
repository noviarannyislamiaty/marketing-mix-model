import numpy as np
import pandas as pd

from mmm import CHANNELS, generate, true_roi


def test_generation_is_reproducible():
    a, _, _ = generate(seed=3)
    b, _, _ = generate(seed=3)
    pd.testing.assert_frame_equal(a, b)
    c, _, _ = generate(seed=4)
    assert not a["revenue"].equals(c["revenue"])


def test_shape_columns_and_nonnegative_spend(data):
    df, contrib, truth = data
    assert len(df) == 156
    assert set(CHANNELS + ["date", "revenue", "promo"]) <= set(df.columns)
    assert (df[CHANNELS] >= 0).all().all()
    assert df["date"].diff().dropna().dt.days.eq(7).all()


def test_revenue_equals_sum_of_true_components(data):
    df, contrib, _ = data
    total = contrib.drop(columns="date").sum(axis=1)
    assert np.allclose(df["revenue"], total, atol=0.01)


def test_realized_mean_spend_matches_truth(data):
    df, _, truth = data
    for c, t in truth.channels.items():
        assert abs(df[c].mean() / t.mean_spend - 1) < 1e-6


def test_true_roi_positive(data):
    df, contrib, _ = data
    r = true_roi(df, contrib)
    assert (r > 0).all() and list(r.index) == CHANNELS
