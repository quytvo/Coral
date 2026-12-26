"""Build the strictly causal master dataset, locked `splits/splits.json`, and `tiny_sample.parquet`.

Implements Component 1 (`src/data/build_causal_dataset.py`):
- Preprocesses once with fixed deterministic `seed` (default `42`), exporting Snappy Parquet to
  `data/processed/causal_panel_scs.parquet`.
- Generates and locks `splits/splits.json` (committed to Git per DATA_RULES.md Section 3):
    * `initial_train_issue_dates` (`1985-01-07` .. `2004-12-07`)
    * `oof_calibration_buffer_issue_dates` (`1995-01-07` .. `2009-12-07`, includes 1997-1998 Super El Nino, M2)
    * `walk_forward_test_issue_dates` (`2010-01-07` .. `2025-12-07`)
    * `dev_subset_issue_dates` (15% of timeline, strictly inside `<= 2004`, M4)
    * `tiny_sample_issue_dates` (3% of timeline = 15 issue dates / 225 cluster-lead rows)
- Exports `data/samples/tiny_sample.parquet` for Writing Lead (`Người B`) plotting & error analysis scripts.
- Exact daily decomposition of the 84-day NOAA CRW DHW window at `target_date = t_issue + 7*h`:
    DHW(t_issue + 7*h) = DHW_known(t_issue, h) + Delta_DHW_future(t_issue, h)
  where `DHW_known` sums `[t_issue + 7*h - 83, t_issue]` (<= t_issue) and `Delta_DHW_future` sums
  `[t_issue + 1, t_issue + 7*h]` (> t_issue).
- Computes strictly causal historical anomalies (`ssrd_anom_mean`, `wind10m_anom_mean`) using ONLY
  prior SEAS5 runs (`nominal_init_date < current_nominal_init_date`), preventing any future SEAS5 archive leakage (m4).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.data.compute_enso_ep_cp import (
    compute_causal_enso_table_from_grid,
    generate_synthetic_ersst_v5_grid,
)
from src.data.curate_gcbd import curate_gcbd_records, generate_synthetic_gcbd_raw
from src.data.download_crw import generate_synthetic_crw_for_clusters
from src.data.download_seas5 import generate_synthetic_seas5_clusters_daily
from src.utils.config import load_domain_config, resolve_project_path
from src.utils.seed import set_all_seeds

LOGGER = logging.getLogger(__name__)


def decompose_dhw_at_issue(
    daily_contrib_series: pd.Series,
    issue_date: pd.Timestamp,
    lead_weeks: int,
    dhw_window_days: int = 84,
) -> Tuple[float, float, float]:
    """Decompose `DHW(t_issue + 7*h)` exactly into `DHW_known(<= t_issue)` + `Delta_DHW_future(> t_issue)`.

    Parameters
    ----------
    daily_contrib_series : pd.Series
        Daily series indexed by normalized `pd.DatetimeIndex` containing `(1/7) * HotSpot_d * I(HotSpot_d >= 1.0)`.
    issue_date : pd.Timestamp
        Operational forecast issue date `t_issue` (day `07` of month).
    lead_weeks : int
        Forecast horizon `h` in weeks (`4, 8, 12` -> `28, 56, 84` days).
    dhw_window_days : int
        NOAA CRW DHW accumulation window in days (`84`).

    Returns
    -------
    dhw_target : float
        Exact 84-day DHW at `T = t_issue + 7*h` covering `[T - 83, T]`.
    dhw_known : float
        Observed component already occurred on or before `t_issue`: `[T - 83, t_issue]`.
    delta_dhw_future : float
        Unobserved future thermal stress after `t_issue`: `[max(t_issue + 1, T - 83), T]`.
    """
    t_issue = pd.Timestamp(issue_date).normalize()
    lead_days = 7 * int(lead_weeks)
    if lead_days <= 0:
        raise ValueError(f"lead_weeks must be positive, got {lead_weeks}")

    target_date = t_issue + pd.Timedelta(days=lead_days)
    window_start = target_date - pd.Timedelta(days=int(dhw_window_days) - 1)

    if target_date > daily_contrib_series.index.max():
        return (np.nan, np.nan, np.nan)

    # Known window: [window_start, t_issue] (empty when lead_days >= dhw_window_days, e.g., h=12 -> 84d)
    if window_start <= t_issue:
        known_slice = daily_contrib_series.loc[window_start:t_issue]
        dhw_known = float(known_slice.sum()) if len(known_slice) > 0 else 0.0
    else:
        dhw_known = 0.0

    # Future window: [max(t_issue + 1d, window_start), target_date]
    future_start = max(t_issue + pd.Timedelta(days=1), window_start)
    future_slice = daily_contrib_series.loc[future_start:target_date]
    delta_dhw_future = float(future_slice.sum()) if len(future_slice) > 0 else 0.0

    total_slice = daily_contrib_series.loc[window_start:target_date]
    dhw_target = float(total_slice.sum()) if len(total_slice) > 0 else 0.0

    return dhw_target, dhw_known, delta_dhw_future


def compute_causal_ols_slope(values: np.ndarray) -> float:
    """Compute OLS linear slope (`deg C / day`) over a trailing 1D window without future leakage."""
    arr = np.asarray(values, dtype=np.float64)
    valid = ~np.isnan(arr)
    if int(np.sum(valid)) < 2:
        return 0.0
    x = np.arange(len(arr), dtype=np.float64)[valid]
    y = arr[valid]
    x_c = x - np.mean(x)
    denom = float(np.dot(x_c, x_c))
    if denom <= 0.0:
        return 0.0
    return float(np.dot(x_c, y - np.mean(y)) / denom)


def is_causally_settled_mask(
    past_issue_dates: pd.Series,
    past_lead_weeks: pd.Series,
    current_issue_date: pd.Timestamp,
) -> pd.Series:
    """Exact Julian-day purge rule (`t_i + 7*h < t_issue`, Peer-Review M4)."""
    t_curr = pd.Timestamp(current_issue_date).normalize()
    past_targets = pd.to_datetime(past_issue_dates).dt.normalize() + pd.to_timedelta(
        7 * past_lead_weeks.astype(int), unit="D"
    )
    return past_targets < t_curr


def build_locked_splits_dict(
    cfg: Dict[str, Any],
    all_issue_dates: Sequence[pd.Timestamp],
    seed: int = 42,
) -> Dict[str, Any]:
    """Build deterministic `splits/splits.json` payload enforcing 3-tier Sample-First & <= 2004 dev boundary."""
    set_all_seeds(seed)
    t_cfg = cfg["temporal_protocol"]
    tiers_cfg = cfg["dataset_tiers"]

    sorted_dates = sorted({pd.Timestamp(d).normalize() for d in all_issue_dates})
    n_total = len(sorted_dates)

    train_y0, train_y1 = int(t_cfg["initial_train_years"][0]), int(t_cfg["initial_train_years"][1])
    calib_y0, calib_y1 = (
        int(t_cfg["oof_calibration_buffer_years"][0]),
        int(t_cfg["oof_calibration_buffer_years"][1]),
    )
    test_y0, test_y1 = (
        int(t_cfg["test_walk_forward_years"][0]),
        int(t_cfg["test_walk_forward_years"][1]),
    )

    initial_train = [d for d in sorted_dates if train_y0 <= d.year <= train_y1]
    oof_calib = [d for d in sorted_dates if calib_y0 <= d.year <= calib_y1]
    walk_test = [d for d in sorted_dates if test_y0 <= d.year <= test_y1]

    # 1. dev_subset: fraction (15%) of full timeline, strictly inside `year <= max_year (2004)` (M4)
    dev_max_year = int(tiers_cfg["dev"]["max_year"])
    dev_fraction = float(tiers_cfg["dev"]["fraction"])
    eligible_dev = [d for d in sorted_dates if d.year <= dev_max_year]
    n_dev = min(len(eligible_dev), max(12, int(round(dev_fraction * n_total))))

    # Anchor contiguous block inside <= 2004 that includes 1997-1998 Super El Nino + post-1998 years
    preferred_start = pd.Timestamp(f"{min(1997, dev_max_year)}-01-{int(t_cfg['operational_issue_day']):02d}")
    start_candidates = [i for i, d in enumerate(eligible_dev) if d >= preferred_start]
    if start_candidates and (start_candidates[0] + n_dev <= len(eligible_dev)):
        dev_start_idx = start_candidates[0]
    else:
        dev_start_idx = max(0, len(eligible_dev) - n_dev)
    dev_dates = eligible_dev[dev_start_idx : dev_start_idx + n_dev]
    n_dev_train = int(round(0.65 * len(dev_dates)))
    dev_inner_train = dev_dates[:n_dev_train]
    dev_inner_val = dev_dates[n_dev_train:]

    # 2. tiny_sample: fraction (3% -> ~15 issue dates = 225 rows), spanning train/calib/test warm seasons
    tiny_fraction = float(tiers_cfg["tiny"]["fraction"])
    n_tiny = min(n_total, max(6, int(round(tiny_fraction * n_total))))
    warm_months = set(int(m) for m in t_cfg["warm_season_months"])

    def _pick_warm_Dates(pool: List[pd.Timestamp], target_years: Tuple[int, ...], k: int) -> List[pd.Timestamp]:
        preferred = [d for d in pool if d.year in target_years and d.month in warm_months]
        if len(preferred) >= k:
            return preferred[:k]
        fallback = [d for d in pool if d.month in warm_months]
        combined = preferred + [d for d in fallback if d not in preferred]
        if len(combined) >= k:
            return combined[:k]
        rest = combined + [d for d in pool if d not in combined]
        return rest[:k]

    k_each = max(1, n_tiny // 3)
    tiny_train = _pick_warm_Dates(initial_train, (1998, 1997), k_each)
    tiny_calib = _pick_warm_Dates([d for d in oof_calib if d.year > train_y1] or oof_calib, (2005, 2006), k_each)
    tiny_test = _pick_warm_Dates(walk_test, (2016, 2010), n_tiny - len(tiny_train) - len(tiny_calib))
    tiny_dates = sorted({*tiny_train, *tiny_calib, *tiny_test})
    if len(tiny_dates) < n_tiny:
        for d in sorted_dates:
            if d not in tiny_dates:
                tiny_dates.append(d)
                if len(tiny_dates) == n_tiny:
                    break
        tiny_dates = sorted(tiny_dates)

    fmt = lambda seq: [d.strftime("%Y-%m-%d") for d in seq]

    return {
        "metadata": {
            "project": cfg["project"]["name"],
            "seed": int(seed),
            "multi_seeds": [int(s) for s in cfg["project"]["multi_seeds"]],
            "nominal_init_day": int(t_cfg["nominal_init_day"]),
            "operational_issue_day": int(t_cfg["operational_issue_day"]),
            "lead_weeks": [int(h) for h in t_cfg["lead_weeks"]],
            "dhw_window_days": int(t_cfg["dhw_window_days"]),
            "warm_season_months": [int(m) for m in t_cfg["warm_season_months"]],
            "clusters": list(cfg["domain"]["clusters"].keys()),
            "causal_purge_rule": "past_issue_date + 7 * past_lead_weeks < current_issue_date",
            "total_issue_dates": int(n_total),
        },
        "initial_train_issue_dates": fmt(initial_train),
        "oof_calibration_buffer_issue_dates": fmt(oof_calib),
        "walk_forward_test_issue_dates": fmt(walk_test),
        "dev_subset": {
            "max_year_enforced": dev_max_year,
            "issue_dates": fmt(dev_dates),
            "inner_train_issue_dates": fmt(dev_inner_train),
            "inner_val_issue_dates": fmt(dev_inner_val),
        },
        "tiny_sample": {
            "issue_dates": fmt(tiny_dates),
        },
    }


def _compute_causal_seas5_window_features(
    seas5_daily_df: pd.DataFrame,
    mmm_by_cluster: Dict[str, float],
    dhw_known_lookup: Dict[Tuple[str, pd.Timestamp, int], float],
    lead_weeks_list: Sequence[int],
    n_members_expected: int = 25,
    hotspot_threshold_c: float = 1.0,
    bleaching_thresholds: Tuple[float, float] = (4.0, 8.0),
) -> pd.DataFrame:
    """Summarize member-wise raw SEAS5 future-window metrics and strictly causal meteorological anomalies."""
    member_cols = sorted([c for c in seas5_daily_df.columns if c.startswith("sst_m")])
    if len(member_cols) != int(n_members_expected):
        raise ValueError(f"Expected exactly {n_members_expected} harmonized SEAS5 member columns, found {len(member_cols)}")

    df = seas5_daily_df.copy()
    df["nominal_init_date"] = pd.to_datetime(df["nominal_init_date"]).dt.normalize()
    df["issue_date"] = pd.to_datetime(df["issue_date"]).dt.normalize()
    df["valid_date"] = pd.to_datetime(df["valid_date"]).dt.normalize()

    rows: List[Dict[str, Any]] = []
    grouped = df.groupby(["cluster_id", "nominal_init_date", "issue_date"], sort=True)

    for (cid, t0, t_issue), grp in grouped:
        grp_sorted = grp.sort_values("valid_date")
        mmm_val = float(mmm_by_cluster[str(cid)])
        v_dates = grp_sorted["valid_date"].to_numpy()
        sst_mat = grp_sorted[member_cols].to_numpy(dtype=np.float64)  # (n_days, M)
        ssrd_vec = grp_sorted["ssrd_wm2"].to_numpy(dtype=np.float64) if "ssrd_wm2" in grp_sorted.columns else np.full(len(grp_sorted), np.nan)
        wind_vec = grp_sorted["wind10m_ms"].to_numpy(dtype=np.float64) if "wind10m_ms" in grp_sorted.columns else np.full(len(grp_sorted), np.nan)

        # Member-wise daily HotSpot and DHW contribution BEFORE ensemble averaging (Jensen's inequality!)
        hs_mat = np.maximum(0.0, sst_mat - mmm_val)
        contrib_mat = np.where(hs_mat >= float(hotspot_threshold_c), hs_mat / 7.0, 0.0)

        for h in lead_weeks_list:
            h_int = int(h)
            t_start = np.datetime64(t_issue + pd.Timedelta(days=1))
            t_end = np.datetime64(t_issue + pd.Timedelta(days=7 * h_int))
            win_mask = (v_dates >= t_start) & (v_dates <= t_end)

            if not np.any(win_mask):
                continue

            member_delta_dhw = np.sum(contrib_mat[win_mask, :], axis=0)
            known_val = float(dhw_known_lookup.get((str(cid), pd.Timestamp(t_issue), h_int), 0.0))
            member_total_dhw = known_val + member_delta_dhw

            ssrd_win = ssrd_vec[win_mask]
            wind_win = wind_vec[win_mask]
            ssrd_mean = float(np.nanmean(ssrd_win)) if np.any(~np.isnan(ssrd_win)) else np.nan
            wind_mean = float(np.nanmean(wind_win)) if np.any(~np.isnan(wind_win)) else np.nan

            rows.append(
                {
                    "cluster_id": str(cid),
                    "nominal_init_date": pd.Timestamp(t0),
                    "issue_date": pd.Timestamp(t_issue),
                    "lead_weeks": h_int,
                    "raw_seas5_delta_dhw_mean": float(np.mean(member_delta_dhw)),
                    "raw_seas5_delta_dhw_q50": float(np.quantile(member_delta_dhw, 0.50)),
                    "raw_seas5_delta_dhw_q90": float(np.quantile(member_delta_dhw, 0.90)),
                    "raw_seas5_delta_dhw_spread": float(np.std(member_delta_dhw, ddof=1)),
                    "raw_seas5_prob_ge4": float(np.mean(member_total_dhw >= float(bleaching_thresholds[0]))),
                    "raw_seas5_prob_ge8": float(np.mean(member_total_dhw >= float(bleaching_thresholds[1]))),
                    "ssrd_mean_wm2": ssrd_mean,
                    "wind10m_mean_ms": wind_mean,
                }
            )

    feat_df = pd.DataFrame(rows).sort_values(["cluster_id", "lead_weeks", "nominal_init_date"]).reset_index(drop=True)
    feat_df["init_month"] = feat_df["nominal_init_date"].dt.month

    # Strictly causal anomaly standardization (`nominal_init_date < current_nominal_init_date` ONLY, m4)
    # Preserves NaN provenance when Tier-A SST-only runs do not include wind/ssrd streams
    ssrd_anom = np.full(len(feat_df), np.nan, dtype=np.float64)
    wind_anom = np.full(len(feat_df), np.nan, dtype=np.float64)

    for (cid, h_int), sub_idx in feat_df.groupby(["cluster_id", "lead_weeks"]).groups.items():
        idx_arr = np.asarray(list(sub_idx), dtype=np.int64)
        sub = feat_df.loc[idx_arr]
        t0_vals = sub["nominal_init_date"].to_numpy()
        m_vals = sub["init_month"].to_numpy()
        ssrd_vals = sub["ssrd_mean_wm2"].to_numpy(dtype=np.float64)
        wind_vals = sub["wind10m_mean_ms"].to_numpy(dtype=np.float64)

        for pos in range(len(idx_arr)):
            for target_arr, src_vals in ((ssrd_anom, ssrd_vals), (wind_anom, wind_vals)):
                if np.isnan(src_vals[pos]):
                    continue
                prior_valid = (t0_vals < t0_vals[pos]) & (~np.isnan(src_vals))
                prior_same_month = prior_valid & (m_vals == m_vals[pos])
                ref_mask = prior_same_month if int(np.sum(prior_same_month)) >= 2 else prior_valid
                n_ref = int(np.sum(ref_mask))
                if n_ref == 0:
                    target_arr[idx_arr[pos]] = 0.0
                elif n_ref == 1:
                    target_arr[idx_arr[pos]] = float(src_vals[pos] - src_vals[ref_mask][0])
                else:
                    sd = float(np.std(src_vals[ref_mask], ddof=1))
                    target_arr[idx_arr[pos]] = (
                        float((src_vals[pos] - np.mean(src_vals[ref_mask])) / sd) if sd > 1e-9 else 0.0
                    )

    feat_df["ssrd_anom_mean"] = ssrd_anom
    feat_df["wind10m_anom_mean"] = wind_anom
    feat_df = feat_df.drop(columns=["init_month"])
    return feat_df


def build_causal_feature_panel(
    cfg: Dict[str, Any],
    crw_clusters_df: pd.DataFrame,
    enso_df: pd.DataFrame,
    seas5_daily_df: pd.DataFrame,
) -> pd.DataFrame:
    """Assemble the complete `(cluster_id, issue_date, lead_weeks)` causal modeling panel."""
    t_cfg = cfg["temporal_protocol"]
    start_year = int(t_cfg["start_year"])
    end_year = int(t_cfg["end_year"])
    init_day = int(t_cfg["nominal_init_day"])
    issue_day = int(t_cfg["operational_issue_day"])
    lead_weeks_list = [int(h) for h in t_cfg["lead_weeks"]]
    dhw_win = int(t_cfg["dhw_window_days"])
    hs_thresh = float(t_cfg["hotspot_threshold_c"])
    b_thresh = (
        float(t_cfg["bleaching_thresholds_dhw"][0]),
        float(t_cfg["bleaching_thresholds_dhw"][1]),
    )
    warm_months = set(int(m) for m in t_cfg["warm_season_months"])

    cluster_ids = list(cfg["domain"]["clusters"].keys())
    cluster_code_map = {cid: idx for idx, cid in enumerate(cluster_ids)}

    crw = crw_clusters_df.copy()
    crw["date"] = pd.to_datetime(crw["date"]).dt.normalize()

    init_dates = pd.date_range(f"{start_year}-01-{init_day:02d}", f"{end_year}-12-{init_day:02d}", freq="MS")

    base_rows: List[Dict[str, Any]] = []
    mmm_by_cluster: Dict[str, float] = {}
    dhw_known_lookup: Dict[Tuple[str, pd.Timestamp, int], float] = {}

    for cid in cluster_ids:
        sub_c = crw[crw["cluster_id"] == cid].sort_values("date").set_index("date")
        if sub_c.empty:
            raise ValueError(f"Missing CRW daily series for cluster {cid!r}")

        mmm_val = float(sub_c["mmm_mean"].iloc[0])
        mmm_by_cluster[cid] = mmm_val
        contrib_s = sub_c["dhw_daily_contrib_mean"]
        sst_s = sub_c["sst_mean"]
        hs_s = sub_c["hotspot_mean"]
        dhw_s = sub_c["dhw_mean"]

        for t0 in init_dates:
            t_issue = t0.replace(day=issue_day)
            if t_issue not in sub_c.index:
                continue

            # Strictly causal CRW state features on or before t_issue
            dhw_at_issue = float(dhw_s.loc[t_issue])
            hs_at_issue = float(hs_s.loc[t_issue])
            sst_at_issue = float(sst_s.loc[t_issue])
            hs_7d = float(hs_s.loc[t_issue - pd.Timedelta(days=6) : t_issue].mean())
            sst_14d_slice = sst_s.loc[t_issue - pd.Timedelta(days=13) : t_issue].to_numpy(dtype=np.float64)
            sst_slope_14d = compute_causal_ols_slope(sst_14d_slice)

            m_num = int(t0.month)
            sin_m = float(np.sin(2.0 * np.pi * m_num / 12.0))
            cos_m = float(np.cos(2.0 * np.pi * m_num / 12.0))

            for h in lead_weeks_list:
                dhw_target, dhw_known, delta_future = decompose_dhw_at_issue(
                    daily_contrib_series=contrib_s,
                    issue_date=t_issue,
                    lead_weeks=h,
                    dhw_window_days=dhw_win,
                )
                dhw_known_lookup[(cid, t_issue, h)] = 0.0 if np.isnan(dhw_known) else dhw_known
                target_dt = t_issue + pd.Timedelta(days=7 * h)

                base_rows.append(
                    {
                        "cluster_id": cid,
                        "cluster_code": int(cluster_code_map[cid]),
                        "regime": str(cfg["domain"]["clusters"][cid]["regime"]),
                        "nominal_init_date": t0,
                        "issue_date": t_issue,
                        "target_date": target_dt,
                        "lead_weeks": int(h),
                        "lead_days": int(7 * h),
                        "init_year": int(t0.year),
                        "init_month": m_num,
                        "is_warm_season": bool(m_num in warm_months),
                        "sin_month": sin_m,
                        "cos_month": cos_m,
                        "mmm_cluster": mmm_val,
                        "sst_t_issue": sst_at_issue,
                        "hotspot_t_issue": hs_at_issue,
                        "hotspot_7d_mean": hs_7d,
                        "sst_trend_14d": sst_slope_14d,
                        "dhw_t_issue": dhw_at_issue,
                        "dhw_known_future_window": dhw_known,
                        "delta_dhw_future": delta_future,
                        "dhw_target": dhw_target,
                        "bleach_alert_ge4": (
                            int(dhw_target >= b_thresh[0]) if not np.isnan(dhw_target) else np.nan
                        ),
                        "bleach_mortality_ge8": (
                            int(dhw_target >= b_thresh[1]) if not np.isnan(dhw_target) else np.nan
                        ),
                    }
                )

    panel = pd.DataFrame(base_rows)

    # Merge strictly causal ENSO indices (`<= t0 - 1`)
    enso_clean = enso_df.copy()
    enso_clean["nominal_init_date"] = pd.to_datetime(enso_clean["nominal_init_date"]).dt.normalize()
    enso_cols = [
        "nominal_init_date",
        "E_t0",
        "C_t0",
        "nino34_t0_minus_1",
        "nino34_std_t0_minus_1",
        "pc1_t0_minus_1",
        "pc2_t0_minus_1",
        "enso_regime",
    ]
    existing_enso_cols = [c for c in enso_cols if c in enso_clean.columns]
    panel = panel.merge(enso_clean[existing_enso_cols], on="nominal_init_date", how="left")

    # Merge strictly causal SEAS5 member-wise raw summaries & meteorological anomalies
    n_harm_cfg = int(cfg["model_defaults"]["seas5_members_harmonized"])
    seas5_feats = _compute_causal_seas5_window_features(
        seas5_daily_df=seas5_daily_df,
        mmm_by_cluster=mmm_by_cluster,
        dhw_known_lookup=dhw_known_lookup,
        lead_weeks_list=lead_weeks_list,
        n_members_expected=n_harm_cfg,
        hotspot_threshold_c=hs_thresh,
        bleaching_thresholds=b_thresh,
    )
    panel = panel.merge(
        seas5_feats,
        on=["cluster_id", "nominal_init_date", "issue_date", "lead_weeks"],
        how="left",
    )
    missing_seas5_rows = int(panel["raw_seas5_delta_dhw_mean"].isna().sum())
    if missing_seas5_rows > 0:
        LOGGER.warning(
            "SEAS5 coverage gap detected: %d/%d panel rows have missing SEAS5 forecasts.",
            missing_seas5_rows,
            len(panel),
        )

    panel = panel.sort_values(["issue_date", "cluster_code", "lead_weeks"]).reset_index(drop=True)
    return panel


def extract_tiny_sample_panel(panel_df: pd.DataFrame, splits_dict: Dict[str, Any]) -> pd.DataFrame:
    """Filter master causal panel to the locked `tiny_sample` issue dates for Writing Lead & debug checks."""
    tiny_dates = pd.to_datetime(splits_dict["tiny_sample"]["issue_dates"]).normalize()
    mask = pd.to_datetime(panel_df["issue_date"]).dt.normalize().isin(tiny_dates)
    return panel_df.loc[mask].copy().reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build causal SCS coral bleaching feature panel, locked splits.json, and tiny_sample.parquet."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to configs/scs_domain.yaml")
    parser.add_argument("--seed", type=int, default=None, help="Override default_seed (42)")
    parser.add_argument(
        "--synthetic-if-missing",
        action="store_true",
        help="Generate deterministic synthetic raw inputs if data/raw files are not yet downloaded",
    )
    parser.add_argument("--start-year", type=int, default=None, help="Optional start year override")
    parser.add_argument("--end-year", type=int, default=None, help="Optional end year override")
    parser.add_argument("--raw-dir", type=str, default=None, help="Override raw data directory (e.g. Google Drive)")
    parser.add_argument("--processed-dir", type=str, default=None, help="Override processed data directory")
    parser.add_argument("--samples-dir", type=str, default=None, help="Override tiny_sample directory")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    cfg = load_domain_config(args.config)
    if args.start_year is not None:
        cfg["temporal_protocol"]["start_year"] = int(args.start_year)
    if args.end_year is not None:
        cfg["temporal_protocol"]["end_year"] = int(args.end_year)

    seed = int(args.seed if args.seed is not None else cfg["project"]["default_seed"])
    set_all_seeds(seed)

    raw_dir = resolve_project_path(args.raw_dir or cfg["paths"]["raw_dir"])
    proc_dir = resolve_project_path(args.processed_dir or cfg["paths"]["processed_dir"])
    samples_dir = resolve_project_path(args.samples_dir or cfg["paths"]["samples_dir"])
    splits_path = resolve_project_path(cfg["paths"]["splits_file"])

    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)
    splits_path.parent.mkdir(parents=True, exist_ok=True)

    crw_path = raw_dir / "crw_clusters_daily.parquet"
    pixels_path = raw_dir / "crw_reef_pixels.parquet"
    enso_path = raw_dir / "enso_ep_cp_causal.parquet"
    seas5_path = proc_dir / "seas5_clusters_member_daily.parquet"
    gcbd_path = proc_dir / "gcbd_scs_curated.parquet"

    if not crw_path.exists():
        if not args.synthetic_if_missing:
            raise FileNotFoundError(f"Missing {crw_path}; run download_crw.py first or pass --synthetic-if-missing.")
        crw_df, px_df = generate_synthetic_crw_for_clusters(cfg=cfg, seed=seed)
        crw_df.to_parquet(crw_path, compression="snappy", index=False)
        px_df.to_parquet(pixels_path, compression="snappy", index=False)
    else:
        crw_df = pd.read_parquet(crw_path)
        px_df = pd.read_parquet(pixels_path) if pixels_path.exists() else None

    if not enso_path.exists():
        if not args.synthetic_if_missing:
            raise FileNotFoundError(
                f"Missing {enso_path}; run compute_enso_ep_cp.py first or pass --synthetic-if-missing."
            )
        months, grid, lats, lons = generate_synthetic_ersst_v5_grid(
            seed=seed,
            start_hist_year=1950,
            end_year=int(cfg["temporal_protocol"]["end_year"]),
        )
        enso_df = compute_causal_enso_table_from_grid(
            ersst_months=months,
            sst_grid=grid,
            lats=lats,
            lons_360=lons,
            start_year=int(cfg["temporal_protocol"]["start_year"]),
            end_year=int(cfg["temporal_protocol"]["end_year"]),
            operational_issue_day=int(cfg["temporal_protocol"]["operational_issue_day"]),
        )
        enso_df.to_parquet(enso_path, compression="snappy", index=False)
    else:
        enso_df = pd.read_parquet(enso_path)

    if not seas5_path.exists():
        if not args.synthetic_if_missing:
            raise FileNotFoundError(
                f"Missing {seas5_path}; run download_seas5.py first or pass --synthetic-if-missing."
            )
        seas5_df, nodes_df = generate_synthetic_seas5_clusters_daily(cfg=cfg, crw_clusters_df=crw_df, seed=seed)
        seas5_df.to_parquet(seas5_path, compression="snappy", index=False)
        nodes_df.to_parquet(raw_dir / "seas5_ocean_nodes.parquet", compression="snappy", index=False)
    else:
        seas5_df = pd.read_parquet(seas5_path)

    if not gcbd_path.exists() and args.synthetic_if_missing:
        gcbd_raw = generate_synthetic_gcbd_raw(cfg=cfg, crw_pixels_df=px_df, seed=seed)
        gcbd_cur, gcbd_sum = curate_gcbd_records(raw_df=gcbd_raw, cfg=cfg, crw_pixels_df=px_df)
        gcbd_cur.to_parquet(gcbd_path, compression="snappy", index=False)
        (proc_dir / "gcbd_scs_qc_summary.json").write_text(
            json.dumps(gcbd_sum, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    panel_df = build_causal_feature_panel(
        cfg=cfg,
        crw_clusters_df=crw_df,
        enso_df=enso_df,
        seas5_daily_df=seas5_df,
    )

    unique_issues = sorted(pd.to_datetime(panel_df["issue_date"]).dt.normalize().unique())
    splits_dict = build_locked_splits_dict(cfg=cfg, all_issue_dates=unique_issues, seed=seed)
    tiny_df = extract_tiny_sample_panel(panel_df=panel_df, splits_dict=splits_dict)

    panel_out = proc_dir / "causal_panel_scs.parquet"
    tiny_out = samples_dir / "tiny_sample.parquet"

    panel_df.to_parquet(panel_out, compression="snappy", index=False)
    tiny_df.to_parquet(tiny_out, compression="snappy", index=False)
    splits_path.write_text(json.dumps(splits_dict, indent=2, ensure_ascii=False), encoding="utf-8")

    LOGGER.info(
        "Built causal panel (%d rows) -> %s | tiny_sample (%d rows) -> %s | splits -> %s",
        len(panel_df),
        panel_out,
        len(tiny_df),
        tiny_out,
        splits_path,
    )


if __name__ == "__main__":
    main()
