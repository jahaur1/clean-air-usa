"""Reproduce the 2.444126 public-leaderboard submission cleanly from frozen_recipe.json.

Run from the repository root:

    python code/reproduce_submission.py --train data/train.csv --test data/test.csv --sample data/sample_submission.csv --out run/submission.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from v4_pipeline import WEATHER, fit_predict_ensemble  # noqa: E402

RECIPE = json.loads((HERE / "frozen_recipe.json").read_text(encoding="utf-8"))
REQUIRED_COLS = {"id", "site", "date", "division", "lat_r", "lon_r", *WEATHER}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce the clean-air-usa v4 ensemble submission.")
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--test", type=Path, default=Path("data/test.csv"))
    parser.add_argument("--sample", type=Path, default=Path("data/sample_submission.csv"))
    parser.add_argument("--out", type=Path, default=Path("run/submission.csv"))
    args = parser.parse_args()

    train = pd.read_csv(args.train, parse_dates=["date"])
    test = pd.read_csv(args.test, parse_dates=["date"])
    if not REQUIRED_COLS.issubset(train.columns) or "pm25" not in train.columns:
        raise ValueError("train.csv is missing required competition columns")
    if not REQUIRED_COLS.issubset(test.columns):
        raise ValueError("test.csv is missing required competition columns")

    train["site"] = train["site"].astype(str)
    test["site"] = test["site"].astype(str)

    blend, _ = fit_predict_ensemble(train, test, RECIPE)

    if args.sample.exists():
        sample = pd.read_csv(args.sample)[["id"]].copy()
        if len(sample) != len(test):
            raise RuntimeError(f"sample row count {len(sample)} != test row count {len(test)}")
    else:
        sample = test[["id"]].copy()

    submission = sample.copy()
    mapped = pd.Series(blend, index=test["id"]).reindex(submission["id"]).to_numpy(dtype=float)
    decimals = int(RECIPE.get("round_decimals", 4))
    submission["pm25"] = np.round(mapped, decimals)

    if submission["pm25"].isna().any() or not np.isfinite(submission["pm25"]).all():
        raise RuntimeError("submission contains NaN or non-finite predictions")
    if submission["id"].duplicated().any():
        raise RuntimeError("submission contains duplicate IDs")
    if (submission["pm25"] < 0).any():
        raise RuntimeError("submission contains negative PM2.5 predictions")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.out, index=False)

    print(
        f"wrote {args.out} rows={len(submission)} sha256={sha256_file(args.out)[:16]} "
        f"min={submission.pm25.min():.4f} median={submission.pm25.median():.4f} "
        f"mean={submission.pm25.mean():.4f} max={submission.pm25.max():.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
