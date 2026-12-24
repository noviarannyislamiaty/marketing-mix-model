"""Media transformations: geometric adstock (carry-over) and Hill saturation."""
from __future__ import annotations

import numpy as np


def geometric_adstock(x: np.ndarray, decay: float, normalize: bool = True) -> np.ndarray:
    """Geometric adstock: a_t = x_t + decay * a_{t-1}.

    With ``normalize=True`` the result is multiplied by (1 - decay) so that a
    constant spend S converges to S (weights sum to 1). This keeps the scale of
    the adstocked series comparable to raw spend, which makes the Hill
    half-saturation point interpretable as "multiple of typical spend".
    """
    if not 0.0 <= decay < 1.0:
        raise ValueError(f"decay must be in [0, 1), got {decay}")
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    carry = 0.0
    for t in range(x.shape[0]):
        carry = x[t] + decay * carry
        out[t] = carry
    if normalize:
        out *= 1.0 - decay
    return out


def hill(x: np.ndarray, half_sat: float, slope: float) -> np.ndarray:
    """Hill saturation curve in [0, 1): x^s / (x^s + K^s).

    ``half_sat`` (K) is the input level giving 50% of maximum effect.
    """
    if np.any(np.asarray(half_sat) <= 0) or np.any(np.asarray(slope) <= 0):
        raise ValueError("half_sat and slope must be positive")
    x = np.clip(np.asarray(x, dtype=float), 0.0, None)
    xs = np.power(x, slope)
    return xs / (xs + half_sat ** slope)


def hill_derivative(x: np.ndarray, half_sat: float, slope: float) -> np.ndarray:
    """Analytic derivative of :func:`hill` with respect to x."""
    x = np.clip(np.asarray(x, dtype=float), 1e-12, None)
    ks = half_sat ** slope
    xs = np.power(x, slope)
    return slope * ks * np.power(x, slope - 1) / (xs + ks) ** 2


def media_transform(spend: np.ndarray, decay: float, half_sat: float, slope: float,
                    scale: float) -> np.ndarray:
    """Full channel transform: adstock -> divide by scale (mean spend) -> Hill."""
    ad = geometric_adstock(spend, decay)
    return hill(ad / scale, half_sat, slope)
