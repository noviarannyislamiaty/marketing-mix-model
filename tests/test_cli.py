import json

import pandas as pd

from mmm.cli import main


def test_cli_generate_fit_optimize_end_to_end(tmp_path, monkeypatch):
    import mmm.pipeline as pl
    from conftest import FAST
    orig = pl.run

    def fast_run(*a, **k):
        k["model_kwargs"] = FAST
        return orig(*a, **k)
    monkeypatch.setattr("mmm.cli.run", fast_run)

    assert main(["generate", "--out", str(tmp_path / "data"), "--seed", "11"]) == 0
    data = tmp_path / "data" / "weekly_marketing.csv"
    assert main(["fit", "--data", str(data), "--truth", str(tmp_path / "data" / "ground_truth.csv"),
                 "--out", str(tmp_path / "out"), "--boot", "10", "--fast-boot"]) == 0
    out = tmp_path / "out"
    for f in ["decomposition.csv", "roi.csv", "budget_allocation.csv", "response_curves.csv",
              "parameters.csv", "metrics.json", "mmm_report.xlsx", "contribution_waterfall.png",
              "response_curves.png", "roi_recovered_vs_true.png"]:
        assert (out / f).exists(), f
    m = json.loads((out / "metrics.json").read_text())
    assert m["holdout_r2"] > 0.7 and "true_weekly_uplift_of_recommended_plan" in m
    sheets = pd.ExcelFile(out / "mmm_report.xlsx").sheet_names
    assert {"summary", "roi", "budget", "parameters", "decomposition"} <= set(sheets)

    assert main(["optimize", "--data", str(data), "--params", str(out / "parameters.csv"),
                 "--budget", "80000", "--out", str(tmp_path / "alloc.csv")]) == 0
    alloc = pd.read_csv(tmp_path / "alloc.csv", index_col=0)
    assert abs(alloc["optimal_spend"].sum() - 80000) < 1
