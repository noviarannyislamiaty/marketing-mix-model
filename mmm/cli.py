"""Command-line interface.

    python -m mmm generate --out data/
    python -m mmm fit --data data/weekly_marketing.csv --truth data/ground_truth.csv --out outputs/
    python -m mmm optimize --params outputs/parameters.csv --data data/weekly_marketing.csv --budget 80000
    python -m mmm demo                # generate + fit + charts, everything with defaults
    python -m mmm robustness --seeds 1 2 3 4 5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import optimize_budget, uplift_summary
from .data import CHANNELS, generate, true_roi
from .pipeline import run


def _load(path):
    return pd.read_csv(path, parse_dates=["date"])


def cmd_generate(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df, contrib, truth = generate(n_weeks=a.weeks, seed=a.seed)
    df.to_csv(out / "weekly_marketing.csv", index=False)
    contrib.to_csv(out / "true_contributions.csv", index=False)
    tf = truth.to_frame()
    tf["true_roi"] = true_roi(df, contrib)
    tf.to_csv(out / "ground_truth.csv")
    print(f"wrote {len(df)} weeks to {out}/weekly_marketing.csv (seed={a.seed})")
    return 0


def _print_summary(r):
    m = r["metrics"]
    print(f"train R2={m['train_r2']:.3f}  train MAPE={m['train_mape_pct']:.2f}%  "
          f"CV MAPE={m['cv_mape_pct']:.2f}%  holdout R2={m['holdout_r2']:.3f}  "
          f"holdout MAPE={m['holdout_mape_pct']:.2f}%  alpha={m['alpha']}")
    cols = [c for c in ["roi", "roi_lo", "roi_hi", "true_roi", "mroi", "true_mroi"] if c in r["roi"]]
    print(r["roi"][cols].round(2).to_string())
    print(r["alloc"][["current_spend", "optimal_spend", "spend_change_pct"]].round(0).to_string())
    print(f"optimizer: weekly uplift ${m['optimizer_weekly_uplift']:,.0f} "
          f"({m['optimizer_uplift_pct_of_media_revenue']:+.1f}% of media-driven revenue)")
    if "true_weekly_uplift_of_recommended_plan" in m:
        print(f"under TRUE curves: recommended plan uplift ${m['true_weekly_uplift_of_recommended_plan']:,.0f}/wk, "
              f"oracle best ${m['true_weekly_uplift_of_oracle_plan']:,.0f}/wk")


def cmd_fit(a):
    df = _load(a.data)
    truth = pd.read_csv(a.truth, index_col=0) if a.truth else None
    r = run(df, a.out, truth, holdout_weeks=a.holdout, n_boot=a.boot, total_budget=a.budget,
            min_mult=a.min_mult, max_mult=a.max_mult, chart_dir=a.charts, refit_hyper=not a.fast_boot)
    _print_summary(r)
    print(f"outputs written to {a.out}")
    return 0


def cmd_optimize(a):
    df = _load(a.data)
    params = pd.read_csv(a.params, index_col=0)
    params = params[["decay", "half_sat", "slope", "beta"]].copy()
    params["scale"] = [df[c].iloc[: len(df) - a.holdout].mean() for c in params.index]
    current = {c: df[c].mean() for c in params.index}
    alloc = optimize_budget(params, current, a.budget, a.min_mult, a.max_mult)
    print(alloc.round(0).to_string())
    print(json.dumps({k: round(v, 2) for k, v in uplift_summary(alloc).items()}, indent=2))
    if a.out:
        alloc.to_csv(a.out)
    return 0


def cmd_demo(a):
    root = Path(a.root)
    cmd_generate(argparse.Namespace(out=root / "data", weeks=156, seed=a.seed))
    df = _load(root / "data" / "weekly_marketing.csv")
    truth = pd.read_csv(root / "data" / "ground_truth.csv", index_col=0)
    r = run(df, root / "outputs", truth, n_boot=a.boot, chart_dir=root / "docs", refit_hyper=not a.fast_boot)
    _print_summary(r)
    return 0


def cmd_robustness(a):
    rows = []
    for seed in a.seeds:
        df, contrib, truth = generate(seed=seed)
        r = run(df, Path(a.out) / f"seed_{seed}", truth.to_frame(), n_boot=a.boot, make_charts=False,
                refit_hyper=not a.fast_boot)
        m = r["metrics"]
        row = {"seed": seed, "holdout_r2": m["holdout_r2"], "holdout_mape_pct": m["holdout_mape_pct"],
               "roi_mean_abs_err": m["roi_mean_abs_err"],
               "pred_uplift": m["optimizer_weekly_uplift"],
               "true_uplift_of_plan": m["true_weekly_uplift_of_recommended_plan"],
               "oracle_uplift": m["true_weekly_uplift_of_oracle_plan"]}
        if "true_roi_in_ci" in r["roi"]:
            row["ci_coverage"] = float(r["roi"]["true_roi_in_ci"].mean())
        for c in CHANNELS:
            row[f"roi_err_{c}"] = r["roi"].at[c, "roi"] - r["roi"].at[c, "true_roi"]
        rows.append(row)
    t = pd.DataFrame(rows)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    t.to_csv(Path(a.out) / "robustness.csv", index=False)
    print(t.round(3).to_string(index=False))
    print("mean:\n" + t.drop(columns="seed").mean().round(3).to_string())
    return 0


def build_parser():
    p = argparse.ArgumentParser(prog="mmm", description="Marketing Mix Model & Budget Optimizer")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="generate synthetic weekly data with known ground truth")
    g.add_argument("--out", default="data")
    g.add_argument("--weeks", type=int, default=156)
    g.add_argument("--seed", type=int, default=42)
    g.set_defaults(func=cmd_generate)

    def budget_args(sp):
        sp.add_argument("--budget", type=float, default=None, help="total weekly budget (default: current)")
        sp.add_argument("--min-mult", type=float, default=0.5, help="min spend as multiple of current")
        sp.add_argument("--max-mult", type=float, default=1.75, help="max spend as multiple of current")

    f = sub.add_parser("fit", help="fit MMM, decompose, ROI, bootstrap, optimize, export")
    f.add_argument("--data", required=True)
    f.add_argument("--truth", default=None, help="optional ground-truth CSV for recovery check")
    f.add_argument("--out", default="outputs")
    f.add_argument("--charts", default=None, help="folder for PNG charts (default: --out)")
    f.add_argument("--holdout", type=int, default=26)
    f.add_argument("--boot", type=int, default=200)
    budget_args(f)
    f.add_argument("--fast-boot", action="store_true",
                   help="bootstrap only the regression stage (fast, CIs too narrow)")
    f.set_defaults(func=cmd_fit)

    o = sub.add_parser("optimize", help="re-run the budget optimizer from saved parameters")
    o.add_argument("--data", required=True)
    o.add_argument("--params", required=True)
    o.add_argument("--holdout", type=int, default=26, help="must match the fit (scale = train mean)")
    o.add_argument("--out", default=None)
    budget_args(o)
    o.set_defaults(func=cmd_optimize)

    d = sub.add_parser("demo", help="generate + fit + charts with defaults")
    d.add_argument("--root", default=".")
    d.add_argument("--seed", type=int, default=42)
    d.add_argument("--boot", type=int, default=200)
    d.add_argument("--fast-boot", action="store_true",
                   help="bootstrap only the regression stage (fast, CIs too narrow)")
    d.set_defaults(func=cmd_demo)

    r = sub.add_parser("robustness", help="repeat generate+fit over several seeds")
    r.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    r.add_argument("--out", default="outputs/robustness")
    r.add_argument("--boot", type=int, default=100)
    r.add_argument("--fast-boot", action="store_true",
                   help="bootstrap only the regression stage (fast, CIs too narrow)")
    r.set_defaults(func=cmd_robustness)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    np.seterr(all="ignore")
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
