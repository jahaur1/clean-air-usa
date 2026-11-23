"""Self-contained v4 feature engineering, GBDT models, and SiteWeatherTCN."""

from __future__ import annotations

import os
import random

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb

WEATHER = [
    "temp_c", "temp_max_c", "temp_min_c", "rh_pct",
    "wind_ms", "precip_mm", "pressure_kpa", "ghi_kwh_m2",
]
SPATIAL_WEATHER_COLS = ["temp_c", "rh_pct", "wind_ms", "precip_mm", "pressure_kpa", "ghi_kwh_m2"]
KNN5_WEATHER_COLS = ["temp_c", "wind_ms", "precip_mm", "pressure_kpa", "rh_pct"]
KNN15_WEATHER_COLS = ["temp_c", "wind_ms", "precip_mm", "pressure_kpa"]
CAT_COLS = ["site", "division"]

BASE_NO_YEAR_FEATURES = WEATHER + CAT_COLS + [
    "month", "doy_sin", "doy_cos",
    "temp_range", "dewpoint_proxy", "wind_precip", "dry_windy",
]
HISTORY_NO_ROLLS = [
    "pm_lag1", "pm_expanding", "pm_roll30_std", "site_month_past_mean",
]
WEATHER_MEM = [f"{c}_lag1" for c in WEATHER] + [f"{c}_roll7" for c in WEATHER]
REGIME = ["dry_run", "temp_delta1", "pressure_delta1", "temp_anom", "wind_anom"]
KNOWN_EXTRA = WEATHER_MEM + ["pm_ly"] + REGIME + ["dow", "weekend"]

SPATIAL_EXTRA = (
    ["lat_r", "lon_r", "pm_ly_win7", "knn5_pm_ly_win7", "site_past_med", "site_month_past_med"]
    + [f"div_{c}" for c in SPATIAL_WEATHER_COLS]
    + [f"{c}_div_diff" for c in SPATIAL_WEATHER_COLS]
    + [f"knn5_{c}" for c in KNN5_WEATHER_COLS]
    + [f"{c}_knn5_diff" for c in KNN5_WEATHER_COLS]
)

V4_EXTRA = [
    *[f"{c}_roll3" for c in SPATIAL_WEATHER_COLS],
    *[f"{c}_roll14" for c in SPATIAL_WEATHER_COLS],
    "precip_3d_sum",
    "temp_c_vs_r7", "wind_ms_vs_r7", "pressure_kpa_vs_r7", "rh_pct_vs_r7",
    *[f"knn15_{c}" for c in KNN15_WEATHER_COLS],
    *[f"idw10_{c}" for c in KNN15_WEATHER_COLS],
    "knn5_wind_roll3", "knn5_precip_3d",
    "pm_ly_win15", "site_doy_win15_med", "knn5_pm_ly_win15", "knn15_pm_ly_win15",
]

DIRECT_FEATURES = BASE_NO_YEAR_FEATURES + KNOWN_EXTRA + SPATIAL_EXTRA + V4_EXTRA
RECURSIVE_FEATURES = BASE_NO_YEAR_FEATURES + HISTORY_NO_ROLLS + KNOWN_EXTRA + SPATIAL_EXTRA + V4_EXTRA


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_site_knn_with_weights(
    df: pd.DataFrame, k: int = 15
) -> tuple[dict[str, list[str]], dict[str, np.ndarray]]:
    """Precompute k-nearest neighbor sites and 10-NN inverse-distance weights."""
    coords = df[["site", "lat_r", "lon_r"]].drop_duplicates("site").sort_values("site")
    sites = coords["site"].astype(str).tolist()
    lat = np.radians(coords["lat_r"].to_numpy(dtype=float))
    lon = np.radians(coords["lon_r"].to_numpy(dtype=float))
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
    dist_km = 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    np.fill_diagonal(dist_km, np.inf)
    knn, idw_w = {}, {}
    for i, site in enumerate(sites):
        idx = np.argsort(dist_km[i])[:k]
        knn[site] = [sites[j] for j in idx]
        w = 1.0 / (dist_km[i, idx[:10]] + 25.0)
        idw_w[site] = w / w.sum()
    return knn, idw_w


def add_v4_weather_spatial(
    df: pd.DataFrame,
    knn15: dict[str, list[str]],
    idw10: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Compute strictly causal calendar, weather-memory, and same-day spatial features."""
    x = df.sort_values(["site", "date"]).copy()
    x["month"] = x.date.dt.month.astype(np.int8)
    g = x.groupby("site", sort=False)

    for col in WEATHER:
        x[f"{col}_lag1"] = g[col].shift(1)
        x[f"{col}_roll7"] = g[col].transform(lambda s: s.shift(1).rolling(7, min_periods=3).mean())
    x["temp_delta1"] = g["temp_c"].diff()
    x["pressure_delta1"] = g["pressure_kpa"].diff()

    dry_parts = []
    for _, s in g["precip_mm"]:
        run = 0
        vals = []
        for v in s.to_numpy():
            run = run + 1 if v <= 0 else 0
            vals.append(run)
        dry_parts.append(pd.Series(vals, index=s.index))
    x["dry_run"] = pd.concat(dry_parts).sort_index()

    x["dow"] = x.date.dt.dayofweek.astype(np.int8)
    x["weekend"] = (x["dow"] >= 5).astype(np.int8)
    for col, out in (("temp_c", "temp_anom"), ("wind_ms", "wind_anom")):
        past = x.groupby(["site", "month"], sort=False)[col].transform(
            lambda s: s.shift(1).expanding(min_periods=3).mean()
        )
        x[out] = x[col] - past

    doy = x.date.dt.dayofyear.to_numpy()
    x["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    x["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    x["temp_range"] = x.temp_max_c - x.temp_min_c
    x["dewpoint_proxy"] = x.temp_c - (100 - x.rh_pct) / 5.0
    rain = x.precip_mm.clip(lower=0)
    x["wind_precip"] = x.wind_ms * np.log1p(rain)
    x["dry_windy"] = x.wind_ms / (1.0 + rain)
    for col in CAT_COLS:
        x[col] = x[col].astype("category")

    div_means = x.groupby(["date", "division"], observed=True)[SPATIAL_WEATHER_COLS].transform("mean")
    for col in SPATIAL_WEATHER_COLS:
        x[f"div_{col}"] = div_means[col].astype(np.float32)
        x[f"{col}_div_diff"] = (x[col] - div_means[col]).astype(np.float32)

    for col in KNN5_WEATHER_COLS:
        piv = x.pivot(index="date", columns="site", values=col)
        k5_df = pd.DataFrame({s: piv[nbrs[:5]].mean(axis=1) for s, nbrs in knn15.items()}, index=piv.index)
        k5_m = k5_df.stack().rename(f"knn5_{col}").reset_index()
        k5_m.columns = ["date", "site", f"knn5_{col}"]
        x = x.merge(k5_m, on=["date", "site"], how="left")
        x[f"{col}_knn5_diff"] = (x[col] - x[f"knn5_{col}"]).astype(np.float32)

    x = x.sort_values(["site", "date"]).copy()
    g = x.groupby("site", sort=False)
    for col in SPATIAL_WEATHER_COLS:
        x[f"{col}_roll3"] = g[col].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean()).astype(np.float32)
        x[f"{col}_roll14"] = g[col].transform(lambda s: s.shift(1).rolling(14, min_periods=5).mean()).astype(np.float32)
    x["precip_3d_sum"] = g["precip_mm"].transform(
        lambda s: s.clip(lower=0).rolling(3, min_periods=1).sum()
    ).astype(np.float32)
    for col in ["temp_c", "wind_ms", "pressure_kpa", "rh_pct"]:
        x[f"{col}_vs_r7"] = (x[col] - x[f"{col}_roll7"]).astype(np.float32)

    for col in KNN15_WEATHER_COLS:
        piv = x.pivot(index="date", columns="site", values=col)
        k15_df = pd.DataFrame({s: piv[nbrs].mean(axis=1) for s, nbrs in knn15.items()}, index=piv.index)
        idw_cols = {}
        for s, nbrs in knn15.items():
            vals = piv[nbrs[:10]].to_numpy(dtype=float)
            mask = ~np.isnan(vals)
            w = mask * idw10[s][None, :]
            denom = w.sum(axis=1)
            num = np.nansum(vals * idw10[s][None, :], axis=1)
            idw_cols[s] = np.where(denom > 0, num / np.where(denom > 0, denom, 1.0), np.nan)
        idw_df = pd.DataFrame(idw_cols, index=piv.index)

        m15 = k15_df.stack().rename(f"knn15_{col}").reset_index()
        m15.columns = ["date", "site", f"knn15_{col}"]
        midw = idw_df.stack().rename(f"idw10_{col}").reset_index()
        midw.columns = ["date", "site", f"idw10_{col}"]
        x = x.merge(m15, on=["date", "site"], how="left")
        x = x.merge(midw, on=["date", "site"], how="left")

    for col, out_name in [("wind_ms", "knn5_wind_roll3"), ("precip_mm", "knn5_precip_3d")]:
        piv = x.pivot(index="date", columns="site", values=col)
        k5 = pd.DataFrame({s: piv[nbrs[:5]].mean(axis=1) for s, nbrs in knn15.items()}, index=piv.index)
        if col == "precip_mm":
            k5 = k5.clip(lower=0).rolling(3, min_periods=1).sum()
        else:
            k5 = k5.rolling(3, min_periods=1).mean()
        ms = k5.stack().rename(out_name).reset_index()
        ms.columns = ["date", "site", out_name]
        x = x.merge(ms, on=["date", "site"], how="left")

    return x


def add_split_target_features(
    history: pd.DataFrame,
    future: pd.DataFrame,
    knn15: dict[str, list[str]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach strictly past-only PM2.5 climatology (pm_ly, DOY-smoothed, site medians)."""
    h = history.sort_values(["site", "date"]).copy()
    f = future.sort_values(["site", "date"]).copy()

    pm_piv = h.pivot(index="date", columns="site", values="pm25")
    full_idx = pd.date_range(pm_piv.index.min(), pm_piv.index.max(), freq="D")
    pm_daily = pm_piv.reindex(full_idx)

    pm_exact_s = pm_daily.stack()
    pm_win7_med = pm_daily.rolling(7, center=True, min_periods=1).median()
    pm_win7_s = pm_win7_med.stack()
    pm_win15_med = pm_daily.rolling(15, center=True, min_periods=3).median()
    pm_win15_s = pm_win15_med.stack()

    nbr5_win7 = pd.DataFrame(
        {s: pm_win7_med[nbrs[:5]].mean(axis=1) for s, nbrs in knn15.items()},
        index=pm_win7_med.index,
    ).stack()
    nbr5_win15 = pd.DataFrame(
        {s: pm_win15_med[nbrs[:5]].mean(axis=1) for s, nbrs in knn15.items()},
        index=pm_win15_med.index,
    ).stack()
    nbr15_win15 = pd.DataFrame(
        {s: pm_win15_med[nbrs].mean(axis=1) for s, nbrs in knn15.items()},
        index=pm_win15_med.index,
    ).stack()

    def attach_ly(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        d1 = out["date"] - pd.Timedelta(days=365)
        d2 = out["date"] - pd.Timedelta(days=730)
        k1 = pd.MultiIndex.from_arrays([d1, out["site"].astype(str)])
        k2 = pd.MultiIndex.from_arrays([d2, out["site"].astype(str)])
        exact_vals = pm_exact_s.reindex(k1).to_numpy(dtype=float)
        win7_vals = pm_win7_s.reindex(k1).to_numpy(dtype=float)
        out["pm_ly"] = exact_vals
        out["pm_ly_win7"] = np.where(np.isnan(exact_vals), win7_vals, exact_vals)
        out["knn5_pm_ly_win7"] = nbr5_win7.reindex(k1).to_numpy(dtype=float)

        v1 = pm_win15_s.reindex(k1).to_numpy(dtype=float)
        v2 = pm_win15_s.reindex(k2).to_numpy(dtype=float)
        out["pm_ly_win15"] = v1
        both_yrs = np.vstack([v1, v2])
        with np.errstate(all="ignore"):
            out["site_doy_win15_med"] = np.nanmedian(both_yrs, axis=0)
        out["knn5_pm_ly_win15"] = nbr5_win15.reindex(k1).to_numpy(dtype=float)
        out["knn15_pm_ly_win15"] = nbr15_win15.reindex(k1).to_numpy(dtype=float)
        return out

    h = attach_ly(h)
    f = attach_ly(f)

    h_sm_med = np.full(len(h), np.nan, dtype=float)
    for _, grp in h.groupby(["site", "month"], observed=True, sort=False):
        vals = grp["pm25"].to_numpy(dtype=float)
        idx = grp.index.to_numpy()
        for pos in range(1, len(vals)):
            h_sm_med[h.index.get_loc(idx[pos])] = float(np.median(vals[:pos]))

    h_site_med = np.full(len(h), np.nan, dtype=float)
    for _, grp in h.groupby("site", observed=True, sort=False):
        vals = grp["pm25"].to_numpy(dtype=float)
        idx = grp.index.to_numpy()
        for pos in range(1, len(vals)):
            h_site_med[h.index.get_loc(idx[pos])] = float(np.median(vals[:pos]))

    h["site_past_med"] = h_site_med
    h["site_month_past_med"] = np.where(np.isnan(h_sm_med), h_site_med, h_sm_med)

    site_med_map = h.groupby("site", observed=True)["pm25"].median().to_dict()
    sm_med_map = h.groupby(["site", "month"], observed=True)["pm25"].median().to_dict()
    f["site_past_med"] = f["site"].astype(str).map(site_med_map).to_numpy(dtype=float)
    f["site_month_past_med"] = [
        sm_med_map.get((str(s), int(m)), site_med_map.get(str(s), np.nan))
        for s, m in zip(f["site"], f["month"])
    ]
    return h, f


def _add_recursive_train_cols(df: pd.DataFrame) -> pd.DataFrame:
    x = df.sort_values(["site", "date"]).copy()
    g = x.groupby("site", observed=True, sort=False)["pm25"]
    x["pm_lag1"] = g.shift(1)
    x["pm_expanding"] = g.transform(lambda s: s.shift(1).expanding(min_periods=5).mean())
    x["pm_roll30_std"] = g.transform(lambda s: s.shift(1).rolling(30, min_periods=6).std())

    tmp = x[["site", "month", "pm25"]].copy()
    grp = tmp.groupby(["site", "month"], observed=True, sort=False)["pm25"]
    count = grp.cumcount()
    prior_sum = grp.cumsum() - tmp["pm25"]
    x["site_month_past_mean"] = (prior_sum / count.replace(0, np.nan)).fillna(x["pm_expanding"])
    return x


def _recursive_day_frame(
    day: pd.DataFrame,
    histories: dict[str, list[float]],
    monthly_sum: dict[tuple[str, int], float],
    monthly_count: dict[tuple[str, int], int],
    fill_mean: float,
    fill_std: float,
) -> pd.DataFrame:
    x = day.copy()
    lag, expanding, std30, smmean = [], [], [], []
    for row in x.itertuples(index=False):
        site = str(row.site)
        arr = histories.get(site, [])
        lag.append(arr[-1] if arr else np.nan)
        std30.append(float(np.std(arr[-30:], ddof=1)) if len(arr) > 1 else np.nan)
        expanding.append(float(np.mean(arr)) if arr else np.nan)
        key = (site, int(row.month))
        n = monthly_count.get(key, 0)
        smmean.append(monthly_sum.get(key, 0.0) / n if n else np.nan)
    x["pm_lag1"] = lag
    x["pm_expanding"] = expanding
    x["pm_roll30_std"] = std30
    x["site_month_past_mean"] = smmean
    for col in HISTORY_NO_ROLLS:
        x[col] = x[col].fillna(fill_std if col == "pm_roll30_std" else fill_mean)
    return x


def _roll_recursive_predict(
    predict_fn,
    history: pd.DataFrame,
    future: pd.DataFrame,
    features: list[str],
    fill_mean: float,
    fill_std: float,
) -> np.ndarray:
    histories = {
        str(s): g.sort_values("date").pm25.astype(float).tolist()
        for s, g in history.groupby("site", sort=False)
    }
    monthly = history.assign(_month=history.date.dt.month)
    monthly_sum = {
        (str(s), int(m)): float(v)
        for (s, m), v in monthly.groupby(["site", "_month"], observed=True).pm25.sum().items()
    }
    monthly_count = {
        (str(s), int(m)): int(v)
        for (s, m), v in monthly.groupby(["site", "_month"], observed=True).pm25.count().items()
    }
    ordered = future.sort_values(["date", "site"]).copy()
    for c in CAT_COLS:
        ordered[c] = ordered[c].astype("category")
    out = {}
    for _, day in ordered.groupby("date", sort=True):
        xx = _recursive_day_frame(day, histories, monthly_sum, monthly_count, fill_mean, fill_std)
        pred = np.clip(predict_fn(xx[features]), 0, None)
        for rid, site, month, value in zip(xx.id, xx.site, xx.month, pred):
            site = str(site)
            out[rid] = float(value)
            histories.setdefault(site, []).append(float(value))
            key = (site, int(month))
            monthly_sum[key] = monthly_sum.get(key, 0.0) + float(value)
            monthly_count[key] = monthly_count.get(key, 0) + 1
    return future.id.map(out).to_numpy(dtype=float)


def fit_predict_lgbm(
    history: pd.DataFrame,
    future: pd.DataFrame,
    features: list[str],
    use_recursive: bool,
    params: dict,
) -> np.ndarray:
    hist = _add_recursive_train_cols(history) if use_recursive else history.copy()
    gmean = float(hist.pm25.mean())
    gstd = float(hist.pm25.std())
    if use_recursive:
        for col in HISTORY_NO_ROLLS:
            hist[col] = hist[col].fillna(gstd if col == "pm_roll30_std" else gmean)
    for c in CAT_COLS:
        hist[c] = hist[c].astype("category")
    model = lgb.LGBMRegressor(**params, verbosity=-1)
    model.fit(hist[features], hist.pm25, categorical_feature=CAT_COLS)

    if not use_recursive:
        fut = future.copy()
        for c in CAT_COLS:
            fut[c] = fut[c].astype("category")
        return np.clip(model.predict(fut[features]), 0, None)
    return _roll_recursive_predict(model.predict, history, future, features, gmean, gstd)


def fit_predict_xgb(
    history: pd.DataFrame,
    future: pd.DataFrame,
    features: list[str],
    use_recursive: bool,
    params: dict,
) -> np.ndarray:
    hist = _add_recursive_train_cols(history) if use_recursive else history.copy()
    gmean = float(hist.pm25.mean())
    gstd = float(hist.pm25.std())
    if use_recursive:
        for col in HISTORY_NO_ROLLS:
            hist[col] = hist[col].fillna(gstd if col == "pm_roll30_std" else gmean)
    for c in CAT_COLS:
        hist[c] = hist[c].astype("category")
    model = xgb.XGBRegressor(
        tree_method="hist",
        device="cuda" if torch.cuda.is_available() else "cpu",
        enable_categorical=True,
        n_jobs=-1,
        **params,
    )
    model.fit(hist[features], hist.pm25)
    model.set_params(device="cpu")

    if not use_recursive:
        fut = future.copy()
        for c in CAT_COLS:
            fut[c] = fut[c].astype("category")
        return np.clip(model.predict(fut[features]), 0, None)
    return _roll_recursive_predict(model.predict, history, future, features, gmean, gstd)


class _CausalBlock(nn.Module):
    def __init__(self, cin: int, cout: int, dilation: int, dropout: float):
        super().__init__()
        self.dilation = dilation
        self.conv = nn.Conv1d(cin, cout, kernel_size=3, dilation=dilation)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.skip = nn.Conv1d(cin, cout, kernel_size=1) if cin != cout else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.drop(F.gelu(self.conv(F.pad(x, (2 * self.dilation, 0)))))
        return z + self.skip(x)


class SiteWeatherTCN(nn.Module):
    """Non-recursive dilated causal TCN over daily site + division weather sequences."""

    def __init__(self, n_sites: int, seq_dim: int, static_dim: int, cfg: dict):
        super().__init__()
        channels = int(cfg["channels"])
        dilations = [int(d) for d in cfg["dilations"]]
        dropout = float(cfg["dropout"])
        self.site_emb = nn.Embedding(n_sites, 4)
        blocks = []
        cin = seq_dim
        for d in dilations:
            blocks.append(_CausalBlock(cin, channels, d, dropout))
            cin = channels
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Sequential(
            nn.Linear(channels + 4 + static_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, seq: torch.Tensor, static: torch.Tensor, site: torch.Tensor) -> torch.Tensor:
        z = seq.transpose(1, 2)
        for blk in self.blocks:
            z = blk(z)
        return self.head(torch.cat([z[:, :, -1], self.site_emb(site), static], dim=1)).squeeze(1)


def fit_predict_site_weather_tcn(
    all_df: pd.DataFrame,
    target_ids: pd.Series,
    cfg: dict,
    val_start: pd.Timestamp | None = None,
    base_seed: int = 2026,
) -> np.ndarray:
    """Train non-recursive SiteWeatherTCN on past weather sequences and predict target rows."""
    channels = int(cfg["channels"])
    dilations = [int(d) for d in cfg["dilations"]]
    context = int(cfg["context"])
    epochs = int(cfg["epochs"])
    batch_size = int(cfg["batch_size"])
    seed_everything(base_seed + channels + len(dilations))

    seq_cols = SPATIAL_WEATHER_COLS + ["temp_max_c", "temp_min_c"] + [f"div_{c}" for c in SPATIAL_WEATHER_COLS]
    df = all_df.sort_values(["site", "date"]).copy()
    site_names = sorted(df.site.astype(str).unique())
    site_to_idx = {s: i for i, s in enumerate(site_names)}

    seqs_tr, sta_tr, si_tr, y_tr = [], [], [], []
    seqs_te, sta_te, si_te, ids_te = [], [], [], []

    for site, g in df.groupby("site", sort=False):
        g = g.sort_values("date")
        mat = g[seq_cols].to_numpy(dtype=np.float32)
        gaps = g.date.diff().dt.days.fillna(1).to_numpy(dtype=np.float32)[:, None]
        full = np.hstack([mat, gaps]).astype(np.float32)
        if len(g) < context:
            continue
        windows = np.lib.stride_tricks.sliding_window_view(full, context, axis=0)
        windows = np.ascontiguousarray(windows.transpose(0, 2, 1))
        sub = g.iloc[context - 1:]
        doy = sub.date.dt.dayofyear.to_numpy(dtype=np.float32)
        sta = np.column_stack([
            np.sin(2 * np.pi * doy / 365.25),
            np.cos(2 * np.pi * doy / 365.25),
            sub.lat_r.to_numpy(dtype=np.float32) / 50.0,
            sub.lon_r.to_numpy(dtype=np.float32) / 130.0,
        ]).astype(np.float32)
        s_idx = np.full(len(sub), site_to_idx[str(site)], dtype=np.int64)
        ys = sub.pm25.to_numpy(dtype=np.float32)
        is_fut = (
            sub.date.to_numpy() >= np.datetime64(val_start)
            if val_start is not None
            else sub.pm25.isna().to_numpy()
        )
        if (~is_fut).any():
            seqs_tr.append(windows[~is_fut])
            sta_tr.append(sta[~is_fut])
            si_tr.append(s_idx[~is_fut])
            y_tr.append(ys[~is_fut])
        if is_fut.any():
            seqs_te.append(windows[is_fut])
            sta_te.append(sta[is_fut])
            si_te.append(s_idx[is_fut])
            ids_te.append(sub.id.to_numpy()[is_fut])

    seq_tr = np.concatenate(seqs_tr)
    sta_tr_a = np.concatenate(sta_tr)
    si_tr_a = np.concatenate(si_tr)
    y_tr_a = np.concatenate(y_tr)

    seq_te = np.concatenate(seqs_te)
    sta_te_a = np.concatenate(sta_te)
    si_te_a = np.concatenate(si_te)
    id_te = np.concatenate(ids_te)

    mean = seq_tr.reshape(-1, seq_tr.shape[-1]).mean(axis=0)
    std = np.maximum(seq_tr.reshape(-1, seq_tr.shape[-1]).std(axis=0), 1e-5)
    seq_tr = (seq_tr - mean) / std
    seq_te = (seq_te - mean) / std

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SiteWeatherTCN(len(site_names), seq_tr.shape[-1], sta_tr_a.shape[-1], cfg).to(device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["learning_rate"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    n = len(y_tr_a)
    for ep in range(1, epochs + 1):
        model.train()
        order = np.random.default_rng(base_seed + channels + ep).permutation(n)
        for st in range(0, n, batch_size):
            ix = order[st:st + batch_size]
            opt.zero_grad(set_to_none=True)
            pred = model(
                torch.from_numpy(seq_tr[ix]).to(device),
                torch.from_numpy(sta_tr_a[ix]).to(device),
                torch.from_numpy(si_tr_a[ix]).to(device),
            )
            loss = F.l1_loss(pred, torch.from_numpy(y_tr_a[ix]).to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    model.eval()
    preds = []
    with torch.no_grad():
        for st in range(0, len(seq_te), batch_size):
            sl = slice(st, st + batch_size)
            preds.append(
                model(
                    torch.from_numpy(seq_te[sl]).to(device),
                    torch.from_numpy(sta_te_a[sl]).to(device),
                    torch.from_numpy(si_te_a[sl]).to(device),
                ).detach().cpu().numpy()
            )
    pred_arr = np.clip(np.concatenate(preds), 0, None)
    pred_map = dict(zip(id_te.tolist(), pred_arr.tolist()))
    return target_ids.map(pred_map).to_numpy(dtype=float)


def fit_predict_ensemble(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    recipe: dict,
    val_start: pd.Timestamp | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Run the full 5-component ensemble and return blended + component predictions."""
    held = test_df.copy()
    held["pm25"] = np.nan
    both = pd.concat([train_df, held], ignore_index=True)

    knn15, idw10 = build_site_knn_with_weights(both, k=15)
    featured = add_v4_weather_spatial(both, knn15, idw10)
    hist_raw = featured[featured.pm25.notna()].copy()
    fut_raw = featured[featured.pm25.isna()].copy()
    r_hist, r_fut = add_split_target_features(hist_raw, fut_raw, knn15)

    p_xgb_rec = pd.Series(
        fit_predict_xgb(r_hist, r_fut, RECURSIVE_FEATURES, True, recipe["xgboost"]),
        index=r_fut.id,
    ).reindex(test_df.id).to_numpy(dtype=float)

    p_lgb_rec = pd.Series(
        fit_predict_lgbm(r_hist, r_fut, RECURSIVE_FEATURES, True, recipe["lightgbm"]),
        index=r_fut.id,
    ).reindex(test_df.id).to_numpy(dtype=float)

    p_lgb_dir = pd.Series(
        fit_predict_lgbm(r_hist, r_fut, DIRECT_FEATURES, False, recipe["lightgbm"]),
        index=r_fut.id,
    ).reindex(test_df.id).to_numpy(dtype=float)

    p_xgb_dir = pd.Series(
        fit_predict_xgb(r_hist, r_fut, DIRECT_FEATURES, False, recipe["xgboost"]),
        index=r_fut.id,
    ).reindex(test_df.id).to_numpy(dtype=float)

    tcn_input = featured if val_start is not None else featured
    p_tcn_sw = fit_predict_site_weather_tcn(
        tcn_input,
        test_df.id,
        recipe["site_weather_tcn"],
        val_start=val_start,
        base_seed=int(recipe["seed"]),
    )

    w = recipe["blend_weights"]
    blend = (
        float(w["xgb_recursive"]) * p_xgb_rec
        + float(w["lgbm_recursive"]) * p_lgb_rec
        + float(w["lgbm_direct"]) * p_lgb_dir
        + float(w["xgb_direct"]) * p_xgb_dir
        + float(w["site_weather_tcn"]) * p_tcn_sw
    )
    if recipe.get("clip_lower_zero", True):
        blend = np.clip(blend, 0.0, None)

    components = {
        "xgb_recursive": p_xgb_rec,
        "lgbm_recursive": p_lgb_rec,
        "lgbm_direct": p_lgb_dir,
        "xgb_direct": p_xgb_dir,
        "site_weather_tcn": p_tcn_sw,
    }
    return blend, components
