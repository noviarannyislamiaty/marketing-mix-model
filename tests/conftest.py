import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mmm import CHANNELS, MMM, generate  # noqa: E402

FAST = dict(decays=[0.0, 0.2, 0.4, 0.6, 0.8], half_sats=[0.5, 0.8, 1.2, 1.7],
            slopes=[1.0, 1.5, 2.0], n_sweeps=2)


@pytest.fixture(scope="session")
def data():
    return generate(seed=42)


@pytest.fixture(scope="session")
def fitted(data):
    df, contrib, truth = data
    m = MMM(CHANNELS, **FAST)
    m.fit(df, holdout_weeks=26)
    return m
