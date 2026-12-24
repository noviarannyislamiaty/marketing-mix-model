import numpy as np
import pytest

from mmm.transforms import geometric_adstock, hill, hill_derivative, media_transform


def test_adstock_zero_decay_is_identity():
    x = np.array([5.0, 0, 3, 1])
    assert np.allclose(geometric_adstock(x, 0.0), x)


def test_adstock_impulse_decays_geometrically():
    x = np.zeros(6)
    x[0] = 1.0
    out = geometric_adstock(x, 0.5, normalize=False)
    assert np.allclose(out, 0.5 ** np.arange(6))


def test_normalized_adstock_converges_to_constant_spend():
    out = geometric_adstock(np.full(400, 100.0), 0.8)
    assert out[-1] == pytest.approx(100.0, rel=1e-6)


def test_adstock_preserves_total_mass_when_normalized():
    x = np.r_[np.random.default_rng(0).random(50) * 10, np.zeros(200)]
    assert geometric_adstock(x, 0.6).sum() == pytest.approx(x.sum(), rel=1e-6)


def test_adstock_rejects_invalid_decay():
    with pytest.raises(ValueError):
        geometric_adstock(np.ones(3), 1.0)


def test_hill_half_saturation_point():
    assert hill(np.array([2.0]), 2.0, 1.7)[0] == pytest.approx(0.5)


def test_hill_is_bounded_and_monotone():
    x = np.linspace(0, 50, 200)
    y = hill(x, 1.0, 2.0)
    assert y.min() >= 0 and y.max() < 1
    assert np.all(np.diff(y) >= 0)


def test_hill_derivative_matches_finite_difference():
    x = np.array([0.3, 1.0, 2.5])
    h = 1e-6
    fd = (hill(x + h, 1.2, 1.8) - hill(x - h, 1.2, 1.8)) / (2 * h)
    assert np.allclose(hill_derivative(x, 1.2, 1.8), fd, rtol=1e-4)


def test_media_transform_zero_spend_gives_zero():
    assert np.all(media_transform(np.zeros(10), 0.5, 1.0, 1.5, 100.0) == 0)
