"""Static PNG charts (matplotlib, Agg backend)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
GRAY = "#9a9a9a"
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _k(x):
    return f"${x / 1e6:.1f}M" if abs(x) >= 1e6 else f"${x / 1e3:.0f}k"


def waterfall(decomp: pd.DataFrame, channels, path):
    vals = [decomp["baseline"].sum()] + [decomp[c].sum() for c in channels]
    labels = ["baseline"] + list(channels)
    colors = [GRAY] + SERIES[: len(channels)]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bottom = 0.0
    for i, (lab, v, col) in enumerate(zip(labels, vals, colors)):
        ax.bar(i, v, bottom=bottom, color=col, width=0.62, edgecolor="white", linewidth=2)
        ax.text(i, bottom + v + max(vals) * 0.012, _k(v), ha="center", va="bottom", fontsize=9, color=TEXT)
        bottom += v
    ax.bar(len(labels), bottom, color="#5a5a5a", width=0.62)
    ax.text(len(labels), bottom * 1.005, _k(bottom), ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_xticks(range(len(labels) + 1), labels + ["total (fitted)"], fontsize=9)
    lo = vals[0] * 0.85
    ax.set_ylim(lo, bottom * 1.06)
    ax.yaxis.set_major_formatter(lambda x, _: _k(x))
    ax.set_title("Revenue decomposition over 3 years (fitted model, synthetic data)",
                 loc="left", fontsize=11, color=TEXT, pad=18)
    ax.text(0, 1.01, "y-axis starts above zero to make channel steps visible", transform=ax.transAxes,
            fontsize=8, color=TEXT2, va="bottom")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def response_curves_plot(fit_curves: pd.DataFrame, true_curves: pd.DataFrame | None, current: dict,
                         optimal: dict | None, path):
    chans = list(fit_curves["channel"].unique())
    fig, axes = plt.subplots(1, len(chans), figsize=(3.2 * len(chans), 3.6))
    for ax, c, col in zip(np.atleast_1d(axes), chans, SERIES):
        f = fit_curves[fit_curves.channel == c]
        ax.plot(f.weekly_spend / 1e3, f.weekly_revenue / 1e3, color=col, lw=2, label="fitted")
        if true_curves is not None:
            t = true_curves[true_curves.channel == c]
            ax.plot(t.weekly_spend / 1e3, t.weekly_revenue / 1e3, color=TEXT2, lw=1.5, ls="--",
                    label="ground truth")
        ax.axvline(current[c] / 1e3, color=GRAY, lw=1, ls=":")
        if optimal:
            ax.axvline(optimal[c] / 1e3, color=col, lw=1, alpha=0.6)
        ax.set_title(c, fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("weekly spend ($k)", fontsize=8, color=TEXT2)
        _style(ax)
    np.atleast_1d(axes)[0].set_ylabel("weekly revenue ($k)", fontsize=8, color=TEXT2)
    np.atleast_1d(axes)[0].legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle("Response curves: fitted vs ground truth  (dotted = current spend, thin = optimal)",
                 x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def roi_plot(roi_ci: pd.DataFrame, true_roi: pd.Series, path):
    chans = list(roi_ci.index)
    y = np.arange(len(chans))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.errorbar(roi_ci["roi"], y + 0.12, xerr=[(roi_ci["roi"] - roi_ci["roi_lo"]).clip(lower=0),
                                                     (roi_ci["roi_hi"] - roi_ci["roi"]).clip(lower=0)],
                fmt="o", color=SERIES[0], ms=8, lw=2, capsize=4, label="recovered (90% bootstrap CI)")
    ax.plot(true_roi.loc[chans], y - 0.12, "D", color=SERIES[1], ms=8, label="ground truth")
    ax.set_yticks(y, chans)
    ax.invert_yaxis()
    ax.set_xlabel("ROI (revenue per $1 spend)", fontsize=9, color=TEXT2)
    ax.set_title("Recovered vs true ROI by channel (synthetic data)", loc="left", fontsize=11, color=TEXT)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _style(ax)
    ax.grid(axis="x", color=GRID)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fit_plot(decomp: pd.DataFrame, n_train: int, path):
    fig, ax = plt.subplots(figsize=(10, 4))
    x = pd.to_datetime(decomp["date"])
    ax.plot(x, decomp["actual"] / 1e3, color=GRAY, lw=1.5, label="actual")
    ax.plot(x, decomp["fitted"] / 1e3, color=SERIES[0], lw=2, label="model")
    if n_train < len(decomp):
        ax.axvspan(x.iloc[n_train], x.iloc[-1], color="#f2f2f2", zorder=0)
        ax.text(x.iloc[n_train], ax.get_ylim()[1], " holdout", va="top", fontsize=9, color=TEXT2)
    ax.set_ylabel("weekly revenue ($k)", fontsize=9, color=TEXT2)
    ax.set_title("Actual vs model, weekly revenue (synthetic data)", loc="left", fontsize=11, color=TEXT)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def budget_plot(alloc: pd.DataFrame, path):
    chans = list(alloc.index)
    y = np.arange(len(chans))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(y - 0.2, alloc["current_spend"] / 1e3, height=0.38, color=GRAY, label="current")
    ax.barh(y + 0.2, alloc["optimal_spend"] / 1e3, height=0.38, color=SERIES[0], label="optimized")
    for i, c in enumerate(chans):
        ax.text(alloc.at[c, "optimal_spend"] / 1e3 + 0.4, i + 0.2, f"{alloc.at[c, 'spend_change_pct']:+.0f}%",
                va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y, chans)
    ax.invert_yaxis()
    ax.set_xlabel("weekly spend ($k)", fontsize=9, color=TEXT2)
    ax.set_title("Budget reallocation at the same total weekly budget", loc="left", fontsize=11, color=TEXT)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _style(ax)
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
