"""End-to-end pipeline: fit -> decompose -> ROI -> bootstrap -> optimize -> export."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import plots
from .analysis import (bootstrap_roi, decomposition, optimize_budget, replay_uplift, response_curves,
                       roi_table, steady_state_response, uplift_summary)
from .data import CHANNELS
from .model import MMM


def truth_params_from_frame(df: pd.DataFrame, truth_frame: pd.DataFrame) -> pd.DataFrame:
    tp = truth_frame[["decay", "half_sat", "slope", "beta"]].astype(float).copy()
    tp["scale"] = [df[c].mean() for c in tp.index]
    return tp


def run(df: pd.DataFrame, out_dir: str | Path, truth_frame: pd.DataFrame | None = None,
        channels=CHANNELS, holdout_weeks: int = 26, n_boot: int = 200, total_budget: float | None = None,
        min_mult: float = 0.5, max_mult: float = 1.75, chart_dir: str | Path | None = None,
        model_kwargs: dict | None = None, make_charts: bool = True,
        refit_hyper: bool = True) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    chart_dir = Path(chart_dir) if chart_dir else out
    chart_dir.mkdir(parents=True, exist_ok=True)

    model = MMM(channels, **(model_kwargs or {}))
    res = model.fit(df, holdout_weeks=holdout_weeks)
    decomp = decomposition(model, df)
    roi = roi_table(df, res.params)
    ci = bootstrap_roi(model, df, n_boot=n_boot, refit_hyper=refit_hyper) if n_boot > 0 else None

    current = {c: df[c].mean() for c in channels}
    alloc = optimize_budget(res.params, current, total_budget, min_mult, max_mult)
    summary_up = uplift_summary(alloc)
    summary_up["replay_uplift_total_period"] = replay_uplift(df, res.params, alloc)

    metrics = {
        "n_weeks": len(df), "n_train": res.n_train, "holdout_weeks": holdout_weeks,
        "alpha": res.alpha, "cv_mape_pct": res.cv_mape,
        "train_r2": res.train_r2, "train_mape_pct": res.train_mape,
        "holdout_r2": res.holdout_r2, "holdout_mape_pct": res.holdout_mape,
        **{f"optimizer_{k}": v for k, v in summary_up.items()},
    }

    roi_out = roi.copy()
    if ci is not None:
        for col in ["roi_lo", "roi_hi", "mroi_lo", "mroi_hi"]:
            roi_out[col] = ci[col]
    tp = None
    if truth_frame is not None:
        tp = truth_params_from_frame(df, truth_frame)
        troi = roi_table(df, tp)
        roi_out["true_roi"] = troi["roi"]
        roi_out["true_mroi"] = troi["mroi"]
        roi_out["roi_abs_err"] = (roi_out["roi"] - roi_out["true_roi"]).abs()
        if ci is not None:
            roi_out["true_roi_in_ci"] = (roi_out["true_roi"] >= roi_out["roi_lo"]) & (
                roi_out["true_roi"] <= roi_out["roi_hi"])
        # how good is the recommended allocation if the TRUE response curves hold?
        true_cur = steady_state_response(tp, current).sum()
        true_new = steady_state_response(tp, alloc["optimal_spend"].to_dict()).sum()
        true_best = uplift_summary(optimize_budget(tp, current, total_budget, min_mult, max_mult))
        metrics["true_weekly_uplift_of_recommended_plan"] = true_new - true_cur
        metrics["true_weekly_uplift_of_oracle_plan"] = true_best["weekly_uplift"]
        metrics["roi_mean_abs_err"] = float(roi_out["roi_abs_err"].mean())
        recov = res.params[["decay", "half_sat", "slope", "beta"]].join(
            tp[["decay", "half_sat", "slope", "beta"]], rsuffix="_true")
    else:
        recov = res.params

    curves = response_curves(res.params)

    # ---------------------------------------------------------------- export
    decomp.to_csv(out / "decomposition.csv", index=False)
    roi_out.to_csv(out / "roi.csv")
    alloc.to_csv(out / "budget_allocation.csv")
    curves.to_csv(out / "response_curves.csv", index=False)
    recov.to_csv(out / "parameters.csv")
    res.cv_table.to_csv(out / "cv_alpha.csv", index=False)
    with open(out / "metrics.json", "w") as fh:
        json.dump({k: (None if isinstance(v, float) and np.isnan(v) else float(v) if isinstance(v, (float, np.floating)) else v)
                   for k, v in metrics.items()}, fh, indent=2)
    with pd.ExcelWriter(out / "mmm_report.xlsx", engine="openpyxl") as xw:
        pd.Series(metrics, name="value").to_frame().to_excel(xw, sheet_name="summary")
        roi_out.to_excel(xw, sheet_name="roi")
        alloc.to_excel(xw, sheet_name="budget")
        recov.to_excel(xw, sheet_name="parameters")
        res.control_coefs.to_frame("coef").to_excel(xw, sheet_name="controls")
        res.cv_table.to_excel(xw, sheet_name="cv_alpha", index=False)
        decomp.to_excel(xw, sheet_name="decomposition", index=False)

    if make_charts:
        plots.waterfall(decomp, channels, chart_dir / "contribution_waterfall.png")
        plots.response_curves_plot(curves, response_curves(tp) if tp is not None else None, current,
                                   alloc["optimal_spend"].to_dict(), chart_dir / "response_curves.png")
        plots.fit_plot(decomp, res.n_train, chart_dir / "actual_vs_fitted.png")
        plots.budget_plot(alloc, chart_dir / "budget_reallocation.png")
        if ci is not None and truth_frame is not None:
            plots.roi_plot(ci, roi_out["true_roi"], chart_dir / "roi_recovered_vs_true.png")

    return {"model": model, "metrics": metrics, "roi": roi_out, "alloc": alloc, "decomp": decomp,
            "params": recov}
