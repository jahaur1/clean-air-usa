"""Evaluate the locked v4 ensemble across W1, W2, W3, and AprDec (9-month holdout)
and compute residual/error-analysis diagnostics for the competition report.

Run from the repository root:

    python code/validate_windows.py --train data/train.csv --out run/validation_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from v4_pipeline import fit_predict_ensemble  # noqa: E402

RECIPE = json.loads((HERE / "frozen_recipe.json").read_text(encoding="utf-8"))


def mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y, dtype=float) - np.asarray(p, dtype=float))))


def calendar_baselines(history: pd.DataFrame, future: pd.DataFrame) -> tuple[float, float]:
    h = history.assign(month=history.date.dt.month)
    f = future.assign(month=future.date.dt.month)
    g_mean = float(h.pm25.mean())
    g_med = float(h.pm25.median())

    m_mean = h.groupby("month").pm25.mean()
    p_m_mean = f.month.map(m_mean).fillna(g_mean).to_numpy(dtype=float)

    sm_med = h.groupby(["site", "month"]).pm25.median()
    m_med = h.groupby("month").pm25.median()
    p_sm_med = pd.Series(
        f.set_index(["site", "month"]).index.map(sm_med),
        index=f.index,
    ).fillna(f.month.map(m_med)).fillna(g_med).to_numpy(dtype=float)

    return mae(f.pm25, p_m_mean), mae(f.pm25, p_sm_med)


def compute_error_analysis(df: pd.DataFrame, pred_col: str = "pred") -> dict:
    err = np.abs(df["pm25"] - df[pred_col])
    bias = df[pred_col] - df["pm25"]
    sorted_err = np.sort(err.to_numpy())
    top5_share = float(sorted_err[int(len(sorted_err) * 0.95):].sum() / err.sum())
    high15 = df["pm25"] >= 15.0

    work = df.copy()
    work["abs_err"] = err
    work["bias"] = bias
    work["pm_bin"] = pd.cut(
        work["pm25"],
        [-10.0, 5.0, 10.0, 15.0, 25.0, 500.0],
        labels=["<5", "5-10", "10-15", "15-25", ">=25"],
    )
    work["wind_q"] = pd.qcut(work["wind_ms"], 4, duplicates="drop")
    dry = work["precip_mm"] <= 0

    return {
        "rows": int(len(work)),
        "mae": round(float(err.mean()), 4),
        "worst_5pct_error_share": round(top5_share, 4),
        "p99_abs_error": round(float(np.quantile(err, 0.99)), 2),
        "max_abs_error": round(float(err.max()), 2),
        "rows_pm_ge_15_share": round(float(high15.mean()), 4),
        "abs_error_pm_ge_15_share": round(float(err[high15].sum() / err.sum()), 4),
        "by_pm_bin": {
            str(k): {
                "mae": round(float(g["abs_err"].mean()), 3),
                "bias": round(float(g["bias"].mean()), 3),
                "n": int(len(g)),
            }
            for k, g in work.groupby("pm_bin", observed=True)
        },
        "by_wind_quartile": {
            str(k): round(float(g["abs_err"].mean()), 3)
            for k, g in work.groupby("wind_q", observed=True)
        },
        "dry_mae": round(float(work.loc[dry, "abs_err"].mean()), 3),
        "wet_mae": round(float(work.loc[~dry, "abs_err"].mean()), 3),
        "by_month": {
            str(int(m)): {
                "mae": round(float(g["abs_err"].mean()), 3),
                "bias": round(float(g["bias"].mean()), 3),
                "n": int(len(g)),
            }
            for m, g in work.groupby(work["date"].dt.month)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the v4 ensemble across forward windows.")
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--out", type=Path, default=Path("run/validation_report.json"))
    args = parser.parse_args()

    train = pd.read_csv(args.train, parse_dates=["date"])
    train["site"] = train["site"].astype(str)

    split_rows = []
    w123_frames = []
    aprdec_frame = None

    for name, (fit_end, start, end) in RECIPE["windows"].items():
        hist = train[train.date <= fit_end].copy()
        fut = train[(train.date >= start) & (train.date <= end)].copy()
        y = fut["pm25"].to_numpy(dtype=float)

        m_mean_mae, sm_med_mae = calendar_baselines(hist, fut)
        blend, comps = fit_predict_ensemble(hist, fut, RECIPE, val_start=pd.Timestamp(start))

        row = {
            "window": name,
            "fit_end": fit_end,
            "val_start": start,
            "val_end": end,
            "rows": int(len(fut)),
            "month_mean_baseline": round(m_mean_mae, 4),
            "site_month_median_baseline": round(sm_med_mae, 4),
            "xgb_recursive": round(mae(y, comps["xgb_recursive"]), 4),
            "lgbm_recursive": round(mae(y, comps["lgbm_recursive"]), 4),
            "lgbm_direct": round(mae(y, comps["lgbm_direct"]), 4),
            "xgb_direct": round(mae(y, comps["xgb_direct"]), 4),
            "site_weather_tcn": round(mae(y, comps["site_weather_tcn"]), 4),
            "ensemble": round(mae(y, blend), 4),
        }
        split_rows.append(row)
        print(f"[{name}] {row}", flush=True)

        scored = fut[["id", "site", "date", "division", "wind_ms", "precip_mm", "pm25"]].copy()
        scored["pred"] = blend
        if name in ("W1", "W2", "W3"):
            w123_frames.append(scored)
        elif name == "AprDec":
            aprdec_frame = scored

    df = pd.DataFrame(split_rows)
    metric_cols = [
        "month_mean_baseline",
        "site_month_median_baseline",
        "xgb_recursive",
        "lgbm_recursive",
        "lgbm_direct",
        "xgb_direct",
        "site_weather_tcn",
        "ensemble",
    ]
    w123_mean = df[df.window.isin(["W1", "W2", "W3"])][metric_cols].mean().round(4).to_dict()

    report = {
        "recipe_version": RECIPE["version"],
        "splits": split_rows,
        "w1_w3_equal_mean": w123_mean,
        "error_analysis_w1_w3": compute_error_analysis(pd.concat(w123_frames, ignore_index=True)),
        "error_analysis_apr_dec": compute_error_analysis(aprdec_frame) if aprdec_frame is not None else {},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
