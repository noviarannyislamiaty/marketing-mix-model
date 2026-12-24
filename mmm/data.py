"""Synthetic weekly marketing data generated from KNOWN ground-truth parameters.

Client: "Velvetfern Skincare (fictional)", a direct-to-consumer skincare brand.
All numbers are synthetic and produced locally with a fixed random seed.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

from .transforms import media_transform

CHANNELS = ["search_ads", "social_ads", "tv", "email", "influencer"]


@dataclass
class ChannelTruth:
    mean_spend: float   # typical weekly spend (USD)
    decay: float        # geometric adstock decay
    half_sat: float     # Hill K, as a multiple of mean spend
    slope: float        # Hill slope
    beta: float         # max weekly revenue the channel can drive (USD)
    pattern: str        # spend pattern: "always_on", "flighted", "bursty"


@dataclass
class GroundTruth:
    channels: dict = field(default_factory=lambda: {
        "search_ads": ChannelTruth(20_000, 0.20, 1.5, 1.5, 90_000, "always_on"),
        "social_ads": ChannelTruth(15_000, 0.40, 1.0, 1.2, 40_000, "always_on"),
        "tv":         ChannelTruth(30_000, 0.70, 0.5, 2.0, 50_000, "flighted"),
        "email":      ChannelTruth(3_000, 0.10, 0.6, 1.0, 14_000, "always_on"),
        "influencer": ChannelTruth(8_000, 0.50, 0.9, 1.5, 16_000, "bursty"),
    })
    base: float = 150_000.0        # baseline weekly revenue
    trend_per_week: float = 300.0  # linear organic growth
    season_amp: float = 20_000.0   # yearly seasonality amplitude
    promo_lift: float = 25_000.0   # lift in promo weeks
    noise_sd: float = 6_000.0      # Gaussian noise

    def to_frame(self) -> pd.DataFrame:
        rows = []
        for name, c in self.channels.items():
            d = asdict(c)
            d["channel"] = name
            rows.append(d)
        return pd.DataFrame(rows).set_index("channel")


def _spend_series(rng: np.random.Generator, n: int, c: ChannelTruth) -> np.ndarray:
    t = np.arange(n)
    if c.pattern == "always_on":
        # smooth budget drift (AR(1) in logs) + weekly jitter + two "go-dark" test windows
        drift = np.zeros(n)
        for i in range(1, n):
            drift[i] = 0.85 * drift[i - 1] + rng.normal(0, 0.15)
        s = c.mean_spend * np.exp(drift) * rng.lognormal(0, 0.30, n)
        for start in rng.choice(np.arange(8, n - 8), size=2, replace=False):
            s[start:start + 3] *= 0.15
    elif c.pattern == "flighted":
        on = np.zeros(n, dtype=bool)
        i = 0
        while i < n:
            dur_on = rng.integers(4, 9)
            dur_off = rng.integers(3, 8)
            on[i:i + dur_on] = True
            i += dur_on + dur_off
        s = np.where(on, c.mean_spend * 1.8 * rng.lognormal(0, 0.3, n), 0.0)
    elif c.pattern == "bursty":
        on = rng.random(n) < 0.35
        s = np.where(on, c.mean_spend * 2.5 * rng.lognormal(0, 0.4, n), 0.0)
    else:
        raise ValueError(c.pattern)
    # rescale so the realized mean matches the target typical spend
    return s * (c.mean_spend / s.mean())


def generate(n_weeks: int = 156, seed: int = 42, truth: GroundTruth | None = None,
             start: str = "2024-01-01") -> tuple[pd.DataFrame, pd.DataFrame, GroundTruth]:
    """Generate weekly data.

    Returns
    -------
    df : columns date, revenue, promo, <channel spend columns>
    contrib : ground-truth contribution per component (baseline + each channel)
    truth : the ground-truth parameters used
    """
    truth = truth or GroundTruth()
    rng = np.random.default_rng(seed)
    t = np.arange(n_weeks)
    dates = pd.date_range(start, periods=n_weeks, freq="W-MON")

    df = pd.DataFrame({"date": dates})
    contrib = pd.DataFrame({"date": dates})
    for name, c in truth.channels.items():
        df[name] = np.round(_spend_series(rng, n_weeks, c), 2)

    promo = (rng.random(n_weeks) < 0.10).astype(int)
    baseline = (truth.base + truth.trend_per_week * t
                + truth.season_amp * np.sin(2 * np.pi * t / 52.0)
                + 0.5 * truth.season_amp * np.cos(2 * np.pi * t / 52.0)
                + truth.promo_lift * promo)
    contrib["baseline"] = baseline
    total = baseline.copy()
    for name, c in truth.channels.items():
        # scale is the channel's realized mean spend, same convention as the fitter
        sat = media_transform(df[name].to_numpy(), c.decay, c.half_sat, c.slope,
                              scale=df[name].mean())
        contrib[name] = c.beta * sat
        total += contrib[name].to_numpy()
    noise = rng.normal(0, truth.noise_sd, n_weeks)
    df["promo"] = promo
    df["revenue"] = np.round(total + noise, 2)
    contrib["noise"] = noise
    return df, contrib, truth


def true_roi(df: pd.DataFrame, contrib: pd.DataFrame, channels=CHANNELS) -> pd.Series:
    """Ground-truth ROI = total channel contribution / total channel spend."""
    return pd.Series({c: contrib[c].sum() / df[c].sum() for c in channels}, name="true_roi")
