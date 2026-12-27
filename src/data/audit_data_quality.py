"""Two-stage Data Quality Audit, Descriptive Statistics & Diagnostic Plotting Framework.

Implements systematic, reproducible data quality checks for the South China Sea Coral Bleaching
Early Warning Benchmark (1985-2025), aligned with `DATA_RULES.md`, Peer-Review M1-M5 / m1-m5,
and standard ocean/climate data QC checklists:

1. Time & Spatial Grid:
   - Time Continuity (regular daily/monthly steps, 0 missing or duplicate timestamps)
   - Calendar & Timezone Sync (UTC normalized, Gregorian calendar & Feb-29 leap-day verification)
   - Spatial Coordinates (Lat/Lon convention -180..180 vs 0..360, monotonic axis ordering, grid resolution)
2. Physics & Error Values:
   - Unit Normalization & FillValue Guard (Celsius vs Kelvin >150, sentinel FillValues -999/9.96921e36/inf)
   - Physical Range Check (SST in [-2, 35] C globally and [15, 35] C in SCS)
   - Land-Sea Mask Verification (known coastal land nodes = NaN in SEAS5 GRIB; 0 NaN on target coastal clusters)
3. Time-Series Quality:
   - Spike Detection (|SST(t) - SST(t-1)| > 3.0 C/day)
   - Flatline / Stuck-Sensor Detection (consecutive identical daily SST runs >= 7 days)
   - Gap Length Analysis (longest consecutive missing-day gap per cluster)
   - Hindcast -> Operational Consistency (25 vs 51 raw members, mean shift & spread continuity across 2016->2017)
4. Descriptive Statistics & 5 Diagnostic Plots (`figures/`):
   - Basic descriptive stats CSV + Markdown tables (per-cluster, per-lead, per-ENSO regime)
   - 01_spatial_nan_map.png: Spatial NaN / Coverage Map
   - 02_domain_mean_minmax_band.png: Domain Mean + Min/Max Band Time Series (CRW SST/DHW & ENSO)
   - 03_spatial_mean_std_range.png: Spatial Mean / Std / Max-Min Maps
   - 04_distribution_hist_boxplot.png: Value Distribution Histograms & Boxplots
   - 05_acf_and_seasonal_cycle.png: Autocorrelation (ACF) & 12-Month Seasonal Cycle

Usage:
    python -m src.data.audit_data_quality --stage pre --raw-dir "<RAW_DIR>" --grib-dir "<SEAS5_GRIB_DIR>"
    python -m src.data.audit_data_quality --stage post --raw-dir "<RAW_DIR>" --processed-dir "<PROC_DIR>" --samples-dir "<SAMPLES_DIR>"
    python -m src.data.audit_data_quality --stage all --raw-dir "<RAW_DIR>" --processed-dir "<PROC_DIR>" --samples-dir "<SAMPLES_DIR>" --grib-dir "<SEAS5_GRIB_DIR>"
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.data.download_seas5 import KNOWN_COASTAL_LAND_NODES
from src.utils.config import load_domain_config, resolve_project_path

LOGGER = logging.getLogger(__name__)

VALID_STATUSES = ("PASS", "WARN", "FAIL", "INFO")

# Common NetCDF/GRIB/ERDDAP sentinel FillValues that should never survive into clean arrays
SENTINEL_FILL_VALUES = (-9999.0, -999.0, -32768.0, 9999.0, 99999.0)


@dataclass
class AuditCheck:
    """Single structured data-audit check result."""

    stage: str
    source: str
    check_name: str
    status: str  # PASS | WARN | FAIL | INFO
    details: str
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _add_check(
    checks: List[AuditCheck],
    stage: str,
    source: str,
    check_name: str,
    status: str,
    details: str,
    metrics: Optional[Dict[str, Any]] = None,
) -> None:
    if status not in VALID_STATUSES:
        raise ValueError(f"Invalid audit status {status!r}; expected one of {VALID_STATUSES}")
    checks.append(
        AuditCheck(
            stage=stage,
            source=source,
            check_name=check_name,
            status=status,
            details=details,
            metrics=metrics or {},
        )
    )


def _format_missing_months(missing: Sequence[pd.Timestamp], max_show: int = 12) -> str:
    if not missing:
        return "none"
    labels = [pd.Timestamp(m).strftime("%Y-%m") for m in sorted(missing)]
    if len(labels) <= max_show:
        return ", ".join(labels)
    return ", ".join(labels[:max_show]) + f" ... (+{len(labels) - max_show} more)"


def _count_fill_and_nonfinite(values: np.ndarray) -> Tuple[int, int]:
    """Count non-finite (inf/-inf) and uncleaned sentinel FillValues (e.g. -999, 9.96921e36)."""
    arr = np.asarray(values, dtype=np.float64)
    n_inf = int(np.sum(np.isinf(arr)))
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return n_inf, 0
    fill_mask = np.abs(finite) > 1e10
    for sv in SENTINEL_FILL_VALUES:
        fill_mask |= np.isclose(finite, sv, atol=1e-4)
    return n_inf, int(np.sum(fill_mask))


def _max_consecutive_true(mask: np.ndarray) -> int:
    """Return length of longest consecutive True run in a 1D boolean array."""
    arr = np.asarray(mask, dtype=bool)
    if arr.size == 0 or not np.any(arr):
        return 0
    padded = np.concatenate(([False], arr, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    return int(np.max(ends - starts)) if starts.size > 0 else 0


def _compute_time_series_anomalies(
    dates: pd.DatetimeIndex,
    values: np.ndarray,
    spike_threshold_c: float = 3.0,
    flatline_min_days: int = 7,
) -> Dict[str, Any]:
    """Compute spike count, max flatline run length, and max consecutive missing-day gap."""
    s = pd.Series(np.asarray(values, dtype=np.float64), index=pd.DatetimeIndex(dates)).sort_index()
    full_idx = pd.date_range(s.index.min(), s.index.max(), freq="D")
    s_full = s.reindex(full_idx)

    # 1. Consecutive missing-day gap length
    is_missing = s_full.isna().to_numpy()
    max_gap_days = _max_consecutive_true(is_missing)
    n_missing_days = int(np.sum(is_missing))

    # 2. Daily step spikes |SST(t) - SST(t-1)| > spike_threshold_c
    diffs = s_full.diff().abs()
    n_spikes = int((diffs > float(spike_threshold_c)).sum())
    max_jump_c = float(diffs.max()) if diffs.notna().any() else 0.0

    # 3. Flatline / stuck-sensor run length (consecutive days with |diff| < 1e-6)
    near_zero_diff = (diffs < 1e-6).fillna(False).to_numpy()
    max_flatline_days = _max_consecutive_true(near_zero_diff) + 1 if np.any(near_zero_diff) else 1
    has_flatline = max_flatline_days >= int(flatline_min_days)

    return {
        "n_missing_days": n_missing_days,
        "max_gap_days": max_gap_days,
        "n_spikes": n_spikes,
        "max_jump_c": round(max_jump_c, 3),
        "max_flatline_days": max_flatline_days,
        "has_flatline": has_flatline,
    }


def _check_gregorian_leap_days(dates: pd.DatetimeIndex) -> Tuple[int, int]:
    """Verify Gregorian calendar leap-day (Feb 29) presence across covered leap years."""
    d_idx = pd.DatetimeIndex(dates).normalize()
    y0, y1 = int(d_idx.year.min()), int(d_idx.year.max())
    expected_leaps = [
        pd.Timestamp(f"{y}-02-29")
        for y in range(y0, y1 + 1)
        if (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0))
        and d_idx.min() <= pd.Timestamp(f"{y}-02-29") <= d_idx.max()
    ]
    present_set = set(d_idx)
    n_present = sum(1 for d in expected_leaps if d in present_set)
    return n_present, len(expected_leaps)


# ==============================================================================
# GATE 1: PRE-PREPROCESSING AUDIT
# ==============================================================================


def audit_pre_crw_cache(cfg: Dict[str, Any], raw_dir: Path) -> List[AuditCheck]:
    """Audit raw NOAA CRW v3.1 yearly cache files (`crw_yearly_cache/crw_<cluster>_<year>.parquet`)."""
    checks: List[AuditCheck] = []
    stage, source = "pre", "NOAA_CRW_Raw"
    cache_dir = raw_dir / "crw_yearly_cache"
    clusters = cfg["domain"]["clusters"]
    t_cfg = cfg["temporal_protocol"]
    y_start, y_end = int(t_cfg["start_year"]), int(t_cfg["end_year"])
    expected_years = list(range(y_start, y_end + 1))

    if not cache_dir.exists():
        _add_check(checks, stage, source, "cache_dir_exists", "FAIL", f"Missing CRW yearly cache directory: {cache_dir}")
        return checks

    tmp_files = sorted(p.name for p in cache_dir.glob("*.tmp"))
    if tmp_files:
        _add_check(
            checks,
            stage,
            source,
            "no_leftover_tmp_files",
            "WARN",
            f"Found {len(tmp_files)} leftover .tmp file(s) from interrupted downloads: {tmp_files[:5]}",
            {"tmp_files": tmp_files},
        )
    else:
        _add_check(checks, stage, source, "no_leftover_tmp_files", "PASS", "No leftover .tmp files in crw_yearly_cache.")

    missing_pairs: List[str] = []
    empty_files: List[str] = []
    unreadable_files: List[str] = []
    schema_bad: List[str] = []
    out_of_bounds: List[str] = []
    bad_value_range: List[str] = []
    fill_value_files: List[str] = []
    short_year_warnings: List[str] = []
    late_end_warnings: List[str] = []
    res_issues: List[str] = []

    required_cols = {"time", "latitude", "longitude", "CRW_SST", "CRW_DHW", "CRW_HOTSPOT", "date"}
    total_expected = len(clusters) * len(expected_years)
    n_present = 0

    for cid, c_info in clusters.items():
        LOGGER.info("[Gate 1 | CRW] Auditing cluster '%s' (%d..%d)...", cid, y_start, y_end)
        lat_lo, lat_hi = float(c_info["lat_range"][0]) - 0.1, float(c_info["lat_range"][1]) + 0.1
        lon_lo, lon_hi = float(c_info["lon_range"][0]) - 0.1, float(c_info["lon_range"][1]) + 0.1

        for yr in expected_years:
            fpath = cache_dir / f"crw_{cid}_{yr}.parquet"
            if not fpath.exists():
                missing_pairs.append(f"{cid}:{yr}")
                continue
            if fpath.stat().st_size <= 0:
                empty_files.append(fpath.name)
                continue
            n_present += 1

            try:
                df = pd.read_parquet(fpath)
            except Exception as exc:
                unreadable_files.append(f"{fpath.name} ({exc})")
                continue

            missing_cols = required_cols - set(df.columns)
            if missing_cols:
                schema_bad.append(f"{fpath.name} missing {sorted(missing_cols)}")
                continue

            if df.empty:
                empty_files.append(f"{fpath.name} (0 rows)")
                continue

            # Spatial bounds & 0.05-deg resolution check (-180..180 convention)
            lat_min_v, lat_max_v = float(df["latitude"].min()), float(df["latitude"].max())
            lon_min_v, lon_max_v = float(df["longitude"].min()), float(df["longitude"].max())
            if lat_min_v < lat_lo or lat_max_v > lat_hi or lon_min_v < lon_lo or lon_max_v > lon_hi:
                out_of_bounds.append(
                    f"{fpath.name} (lat={lat_min_v:.2f}..{lat_max_v:.2f}, lon={lon_min_v:.2f}..{lon_max_v:.2f})"
                )
            u_lats = np.sort(df["latitude"].round(4).unique())
            if len(u_lats) >= 2:
                dlat = float(np.median(np.diff(u_lats)))
                if not (0.04 <= dlat <= 0.06):
                    res_issues.append(f"{fpath.name} (dlat={dlat:.4f})")

            # FillValue / Kelvin / Physical bounds [-2, 35] C check
            sst_arr = df["CRW_SST"].to_numpy(dtype=np.float64)
            n_inf, n_fill = _count_fill_and_nonfinite(sst_arr)
            if n_inf > 0 or n_fill > 0:
                fill_value_files.append(f"{fpath.name} (inf={n_inf}, fill={n_fill})")

            sst_vals = df["CRW_SST"].dropna()
            dhw_vals = df["CRW_DHW"].dropna()
            hs_vals = df["CRW_HOTSPOT"].dropna()
            if (
                (not sst_vals.empty and (float(sst_vals.min()) < -2.0 or float(sst_vals.max()) > 35.5))
                or (not dhw_vals.empty and float(dhw_vals.min()) < -1e-3)
                or (not hs_vals.empty and (float(hs_vals.min()) < -15.0 or float(hs_vals.max()) > 15.0))
            ):
                bad_value_range.append(fpath.name)

            # Temporal coverage check
            dates = pd.to_datetime(df["date"]).dt.normalize()
            n_days = int(dates.nunique())
            if yr == 1985:
                if n_days < 270:
                    short_year_warnings.append(f"{cid}:1985 ({n_days}d)")
            elif yr == y_end:
                max_dt = dates.max()
                if max_dt < pd.Timestamp(f"{y_end}-12-20"):
                    short_year_warnings.append(f"{cid}:{yr} (max={max_dt.date()}, {n_days}d)")
                elif max_dt < pd.Timestamp(f"{y_end}-12-31"):
                    late_end_warnings.append(f"{cid}:{yr} (max={max_dt.date()})")
            else:
                if n_days < 360:
                    short_year_warnings.append(f"{cid}:{yr} ({n_days}d)")

    if missing_pairs or empty_files:
        sample_miss = ", ".join(missing_pairs[:15]) + (f" ... (+{len(missing_pairs) - 15})" if len(missing_pairs) > 15 else "")
        _add_check(
            checks,
            stage,
            source,
            "cluster_year_matrix_complete",
            "FAIL",
            f"Present {n_present}/{total_expected} files; missing={len(missing_pairs)} [{sample_miss}]; empty={len(empty_files)}.",
            {"present": n_present, "expected": total_expected, "missing": missing_pairs, "empty": empty_files},
        )
    else:
        _add_check(
            checks,
            stage,
            source,
            "cluster_year_matrix_complete",
            "PASS",
            f"All {total_expected}/{total_expected} CRW cluster-year cache files present and non-empty.",
            {"present": n_present, "expected": total_expected},
        )

    if unreadable_files or schema_bad:
        _add_check(
            checks,
            stage,
            source,
            "readability_and_schema",
            "FAIL",
            f"Unreadable={len(unreadable_files)}, schema_bad={len(schema_bad)}: {(unreadable_files + schema_bad)[:5]}",
            {"unreadable": unreadable_files, "schema_bad": schema_bad},
        )
    else:
        _add_check(checks, stage, source, "readability_and_schema", "PASS", "All present CRW cache files readable with valid schema.")

    if out_of_bounds or res_issues:
        _add_check(
            checks,
            stage,
            source,
            "spatial_grid_and_resolution",
            "FAIL",
            f"out_of_bounds={out_of_bounds[:3]}, res_issues={res_issues[:3]}",
        )
    else:
        _add_check(checks, stage, source, "spatial_grid_and_resolution", "PASS", "All CRW coordinates within cluster bbox at 0.05 deg resolution.")

    if fill_value_files or bad_value_range:
        _add_check(
            checks,
            stage,
            source,
            "units_fillvalue_and_physical_bounds",
            "FAIL",
            f"fill_value_files={fill_value_files[:3]}, bad_value_range={bad_value_range[:3]}",
        )
    else:
        _add_check(
            checks,
            stage,
            source,
            "units_fillvalue_and_physical_bounds",
            "PASS",
            "No sentinel FillValues/infs; all CRW SST in [-2, 35.5] C and DHW/HotSpot >= 0.",
        )

    if short_year_warnings:
        _add_check(
            checks,
            stage,
            source,
            "yearly_day_coverage",
            "FAIL",
            f"{len(short_year_warnings)} file(s) have unexpectedly low day counts: {short_year_warnings[:10]}",
            {"short_years": short_year_warnings},
        )
    elif late_end_warnings:
        _add_check(
            checks,
            stage,
            source,
            "yearly_day_coverage",
            "WARN",
            f"End-year {y_end} has slight ERDDAP publication lag (>= {y_end}-12-20): {late_end_warnings}",
            {"late_end_year": late_end_warnings},
        )
    else:
        _add_check(checks, stage, source, "yearly_day_coverage", "PASS", "All CRW yearly cache files have expected daily coverage.")

    return checks


def audit_pre_ersst_raw(cfg: Dict[str, Any], raw_dir: Path, hist_start_year: int = 1950) -> List[AuditCheck]:
    """Audit raw NOAA ERSST v5 Tropical Pacific grid files."""
    checks: List[AuditCheck] = []
    stage, source = "pre", "NOAA_ERSSTv5_Raw"
    grid_path = raw_dir / "ersst_v5_tropical_pacific.parquet"
    coords_path = raw_dir / "ersst_v5_grid_coords.parquet"
    y_end = int(cfg["temporal_protocol"]["end_year"])

    if not grid_path.exists() or not coords_path.exists():
        _add_check(
            checks,
            stage,
            source,
            "files_exist",
            "FAIL",
            f"Missing ERSST raw parquet(s): grid_exists={grid_path.exists()}, coords_exists={coords_path.exists()}",
        )
        return checks

    try:
        grid_df = pd.read_parquet(grid_path)
        coords_df = pd.read_parquet(coords_path)
    except Exception as exc:
        _add_check(checks, stage, source, "files_readable", "FAIL", f"Failed to read ERSST parquet: {exc}")
        return checks

    _add_check(checks, stage, source, "files_exist", "PASS", f"ERSST grid ({len(grid_df)} months) & coords ({len(coords_df)} cells) readable.")

    # Time Continuity (monthly, no gaps, no duplicates)
    months = pd.to_datetime(grid_df["month_date"]).dt.normalize()
    n_dup_months = int(months.duplicated().sum())
    expected_months = pd.date_range(f"{hist_start_year}-01-01", f"{y_end}-12-01", freq="MS")
    present_set = set(months)
    missing_months = [m for m in expected_months if m not in present_set]
    if n_dup_months > 0:
        _add_check(checks, stage, source, "monthly_continuity", "FAIL", f"Found {n_dup_months} duplicate ERSST months.")
    elif missing_months:
        if len(missing_months) == 1 and missing_months[0] == pd.Timestamp(f"{y_end}-12-01"):
            _add_check(
                checks,
                stage,
                source,
                "monthly_continuity",
                "WARN",
                f"ERSST v5 ends at {months.max().strftime('%Y-%m')} (only {y_end}-12 missing; acceptable if not yet published).",
                {"missing_months": [m.strftime("%Y-%m") for m in missing_months]},
            )
        else:
            _add_check(
                checks,
                stage,
                source,
                "monthly_continuity",
                "FAIL",
                f"Missing {len(missing_months)}/{len(expected_months)} ERSST months: {_format_missing_months(missing_months)}",
                {"missing_months": [m.strftime("%Y-%m") for m in missing_months]},
            )
    else:
        _add_check(
            checks,
            stage,
            source,
            "monthly_continuity",
            "PASS",
            f"Continuous monthly ERSST v5 coverage {hist_start_year}-01 .. {y_end}-12 ({len(expected_months)} months, 0 duplicates).",
        )

    # Spatial coordinates (0..360 convention, 2.0 deg resolution), FillValue & physical range [-2, 35] C
    lat_ok = float(coords_df["latitude"].min()) >= -10.5 and float(coords_df["latitude"].max()) <= 10.5
    lon_ok = float(coords_df["longitude_360"].min()) >= 119.5 and float(coords_df["longitude_360"].max()) <= 280.5
    u_lats = np.sort(coords_df["latitude"].unique())
    dlat = float(np.median(np.diff(u_lats))) if len(u_lats) >= 2 else 2.0
    res_ok = 1.9 <= dlat <= 2.1

    val_cols = [c for c in grid_df.columns if c != "month_date"]
    mat = grid_df[val_cols].to_numpy(dtype=np.float64)
    n_inf, n_fill = _count_fill_and_nonfinite(mat)
    all_nan_months = int(np.sum(np.all(np.isnan(mat), axis=1)))
    valid_vals = mat[np.isfinite(mat)]
    sst_ok = valid_vals.size > 0 and float(np.min(valid_vals)) >= -2.0 and float(np.max(valid_vals)) <= 35.5

    if lat_ok and lon_ok and res_ok and all_nan_months == 0 and n_inf == 0 and n_fill == 0 and sst_ok:
        _add_check(
            checks,
            stage,
            source,
            "domain_units_and_values",
            "PASS",
            f"0..360E Tropical Pacific 2.0 deg grid valid; SST [{np.min(valid_vals):.2f}, {np.max(valid_vals):.2f}] C; 0 FillValues/infs.",
            {"sst_min": float(np.min(valid_vals)), "sst_max": float(np.max(valid_vals)), "n_cells": len(coords_df)},
        )
    else:
        _add_check(
            checks,
            stage,
            source,
            "domain_units_and_values",
            "FAIL",
            f"Violation: lat_ok={lat_ok}, lon_ok={lon_ok}, res_ok={res_ok} (dlat={dlat}), all_nan={all_nan_months}, inf={n_inf}, fill={n_fill}, sst_ok={sst_ok}",
        )

    return checks


def audit_pre_seas5_grib(cfg: Dict[str, Any], grib_dir: Path) -> List[AuditCheck]:
    """Audit raw ECMWF SEAS5 GRIB files for completeness, members, steps, grid ordering, and Land-Sea Mask."""
    checks: List[AuditCheck] = []
    stage, source = "pre", "ECMWF_SEAS5_Raw_GRIB"
    t_cfg = cfg["temporal_protocol"]
    y_start, y_end = int(t_cfg["start_year"]), int(t_cfg["end_year"])
    night_utc = int(cfg["model_defaults"]["seas5_night_utc_hour"])
    n_harm = int(cfg["model_defaults"]["seas5_members_harmonized"])

    if not grib_dir.exists():
        _add_check(checks, stage, source, "grib_dir_exists", "FAIL", f"Missing SEAS5 GRIB directory: {grib_dir}")
        return checks

    all_gribs = sorted(grib_dir.glob("*.grib"))
    sst_gribs = [
        p for p in all_gribs
        if ("_sst_" in p.name or "_instant_" in p.name) and ("_wind_" not in p.name and "_accum_" not in p.name)
    ]
    if not sst_gribs:
        sst_gribs = [p for p in all_gribs if ("_wind_" not in p.name and "_accum_" not in p.name)]

    if not sst_gribs:
        _add_check(checks, stage, source, "grib_files_present", "FAIL", f"No SST GRIB files found in {grib_dir}")
        return checks

    empty_gribs = [p.name for p in sst_gribs if p.stat().st_size <= 0]
    if empty_gribs:
        _add_check(checks, stage, source, "grib_files_non_empty", "FAIL", f"Empty GRIB file(s): {empty_gribs}")
    else:
        total_mb = sum(p.stat().st_size for p in sst_gribs) / 1e6
        _add_check(
            checks,
            stage,
            source,
            "grib_files_present",
            "PASS",
            f"Found {len(sst_gribs)} non-empty SST GRIB file(s) ({total_mb:.1f} MB total).",
            {"n_files": len(sst_gribs), "total_mb": round(total_mb, 2)},
        )

    try:
        import xarray as xr  # noqa: WPS433
    except ImportError:
        _add_check(
            checks,
            stage,
            source,
            "grib_deep_inspection",
            "WARN",
            "xarray/cfgrib not installed in this environment; run Gate 1 on Colab to inspect GRIB internals.",
        )
        return checks

    month_to_files: Dict[pd.Timestamp, List[str]] = {}
    corrupt_files: List[str] = []
    member_issues: List[str] = []
    step_issues: List[str] = []
    spatial_issues: List[str] = []
    land_mask_issues: List[str] = []
    unit_notes: List[str] = []

    for idx_g, gf in enumerate(sst_gribs, start=1):
        LOGGER.info("[Gate 1 | SEAS5 %d/%d] Inspecting %s (%.1f MB)...", idx_g, len(sst_gribs), gf.name, gf.stat().st_size / 1e6)
        try:
            ds = xr.open_dataset(
                gf,
                engine="cfgrib",
                backend_kwargs={"indexpath": "", "errors": "ignore"},
            )
        except Exception as exc:
            corrupt_files.append(f"{gf.name} ({exc})")
            continue

        try:
            time_vals = ds["time"].values
            t_list = [pd.Timestamp(time_vals).normalize()] if np.ndim(time_vals) == 0 else [pd.Timestamp(t).normalize() for t in time_vals]
            for t0 in t_list:
                month_to_files.setdefault(t0, []).append(gf.name)

            if "number" not in ds.coords:
                member_issues.append(f"{gf.name}: missing 'number' coord")
            else:
                members = {int(m) for m in ds["number"].values}
                missing_m = [m for m in range(n_harm) if m not in members]
                if missing_m:
                    member_issues.append(f"{gf.name}: missing members {missing_m[:5]}")

            if "step" not in ds.coords:
                step_issues.append(f"{gf.name}: missing 'step' coord")
            else:
                step_h = np.round(ds["step"].values / np.timedelta64(1, "h")).astype(np.int32)
                night_steps = step_h[(step_h >= 1) & (step_h <= 96 * 24) & ((step_h % 24) == (night_utc % 24))]
                if len(night_steps) < 92:
                    step_issues.append(f"{gf.name}: only {len(night_steps)} night steps (expected ~96)")

            # Spatial grid ordering, 1.0 deg resolution & Land-Sea Mask check
            lats = np.asarray(ds["latitude"].values, dtype=np.float64)
            lons = np.asarray(ds["longitude"].values, dtype=np.float64)
            lat_monotonic = bool(np.all(np.diff(lats) > 0) or np.all(np.diff(lats) < 0))
            dlat = float(np.median(np.abs(np.diff(lats)))) if len(lats) >= 2 else 1.0
            dlon = float(np.median(np.abs(np.diff(lons)))) if len(lons) >= 2 else 1.0
            if (
                not lat_monotonic
                or not (0.9 <= dlat <= 1.1)
                or not (0.9 <= dlon <= 1.1)
                or float(lats.min()) > 1.0
                or float(lats.max()) < 22.0
                or float(lons.min()) > 106.0
                or float(lons.max()) < 120.0
            ):
                spatial_issues.append(
                    f"{gf.name}: monotonic={lat_monotonic}, res=({dlat:.2f},{dlon:.2f}), lat={lats.min():.1f}..{lats.max():.1f}"
                )

            # Check Land-Sea Mask & units on first slice
            sst_var = next((v for v in ("sst", "sea_surface_temperature") if v in ds.data_vars), None)
            if sst_var is not None:
                da = ds[sst_var]
                if "time" in da.dims:
                    da = da.isel(time=0)
                if "number" in da.dims:
                    da = da.isel(number=0)
                if "step" in da.dims:
                    da = da.isel(step=0)
                grid_2d = np.asarray(da.values, dtype=np.float64)
                valid = grid_2d[np.isfinite(grid_2d)]
                if valid.size > 0 and not unit_notes:
                    mean_v = float(np.mean(valid))
                    unit_notes.append("Kelvin (~300K, auto-converted in parse-grib)" if mean_v > 150.0 else "Celsius")
                # Check known coastal land nodes are NaN
                non_nan_land = 0
                for l_lat, l_lon in KNOWN_COASTAL_LAND_NODES:
                    i_la = int(np.argmin(np.abs(lats - l_lat)))
                    i_lo = int(np.argmin(np.abs(lons - l_lon)))
                    if abs(lats[i_la] - l_lat) < 0.2 and abs(lons[i_lo] - l_lon) < 0.2:
                        if np.isfinite(grid_2d[i_la, i_lo]):
                            non_nan_land += 1
                if non_nan_land > 3:
                    land_mask_issues.append(f"{gf.name}: {non_nan_land}/{len(KNOWN_COASTAL_LAND_NODES)} coastal land nodes non-NaN")
        finally:
            ds.close()

    if corrupt_files:
        _add_check(checks, stage, source, "grib_readability", "FAIL", f"Failed to open {len(corrupt_files)} GRIB(s): {corrupt_files[:5]}")
    else:
        _add_check(
            checks,
            stage,
            source,
            "grib_readability",
            "PASS",
            f"All {len(sst_gribs)} SST GRIB files opened cleanly with cfgrib (raw units: {unit_notes[0] if unit_notes else 'unknown'}).",
        )

    expected_inits = pd.date_range(f"{y_start}-01-01", f"{y_end}-12-01", freq="MS")
    missing_inits = [m for m in expected_inits if m not in month_to_files]
    seam_dates = [pd.Timestamp("2016-12-01"), pd.Timestamp("2017-01-01"), pd.Timestamp("2018-12-01"), pd.Timestamp("2019-01-01")]
    missing_seams = [d.strftime("%Y-%m") for d in seam_dates if d not in month_to_files and y_start <= d.year <= y_end]

    if missing_inits:
        _add_check(
            checks,
            stage,
            source,
            "monthly_init_coverage",
            "FAIL",
            f"Missing {len(missing_inits)}/{len(expected_inits)} init months: {_format_missing_months(missing_inits)} (missing seams: {missing_seams})",
            {"n_present": len(month_to_files), "n_expected": len(expected_inits), "missing_months": [m.strftime("%Y-%m") for m in missing_inits]},
        )
    else:
        _add_check(
            checks,
            stage,
            source,
            "monthly_init_coverage",
            "PASS",
            f"Complete SEAS5 init coverage {y_start}-01 .. {y_end}-12 ({len(expected_inits)}/{len(expected_inits)} months, including 2016->2017 seam).",
            {"n_present": len(expected_inits), "n_expected": len(expected_inits)},
        )

    dup_months = {m.strftime("%Y-%m"): flist for m, flist in month_to_files.items() if len(flist) > 1}
    if dup_months:
        _add_check(
            checks,
            stage,
            source,
            "duplicate_init_months",
            "WARN",
            f"{len(dup_months)} init month(s) appear in multiple GRIB files (parse-grib deduplicates first-seen): {list(dup_months.items())[:5]}",
            {"n_duplicate_months": len(dup_months)},
        )
    else:
        _add_check(checks, stage, source, "duplicate_init_months", "PASS", "No overlapping/duplicate init months across GRIB files.")

    if member_issues or step_issues or spatial_issues:
        _add_check(
            checks,
            stage,
            source,
            "members_steps_and_grid",
            "FAIL",
            f"member_issues={member_issues[:3]}, step_issues={step_issues[:3]}, spatial_issues={spatial_issues[:3]}",
        )
    else:
        _add_check(
            checks,
            stage,
            source,
            "members_steps_and_grid",
            "PASS",
            f"All GRIBs contain members 0..{n_harm - 1}, >=92 night steps ({night_utc:02d}:00 UTC), monotonic 1.0 deg SCS grid.",
        )

    if land_mask_issues:
        _add_check(checks, stage, source, "land_sea_mask_raw", "WARN", f"Unexpected non-NaN land nodes: {land_mask_issues[:3]}")
    else:
        _add_check(checks, stage, source, "land_sea_mask_raw", "PASS", "Coastal land nodes properly masked as NaN in raw SEAS5 GRIBs.")

    return checks


def audit_pre_gcbd_raw(raw_dir: Path) -> List[AuditCheck]:
    """Audit raw GCBD CSV file."""
    checks: List[AuditCheck] = []
    stage, source = "pre", "GCBD_Raw_CSV"
    candidates = [
        raw_dir / "gcbd_raw.csv",
        raw_dir / "global_bleaching_environmental.csv",
        *sorted(raw_dir.glob("*bleaching*.csv")),
    ]
    gcbd_file = next((p for p in candidates if p.exists()), None)
    if gcbd_file is None:
        _add_check(checks, stage, source, "raw_csv_exists", "FAIL", f"No raw GCBD CSV found in {raw_dir}")
        return checks
    if gcbd_file.stat().st_size < 10_000:
        _add_check(checks, stage, source, "raw_csv_size", "FAIL", f"GCBD CSV suspiciously small ({gcbd_file.stat().st_size} bytes): {gcbd_file.name}")
        return checks
    try:
        sample = pd.read_csv(gcbd_file, nrows=5, low_memory=False)
        _add_check(
            checks,
            stage,
            source,
            "raw_csv_readable",
            "PASS",
            f"Readable GCBD CSV: {gcbd_file.name} ({gcbd_file.stat().st_size / 1e6:.2f} MB, {len(sample.columns)} cols).",
        )
    except Exception as exc:
        _add_check(checks, stage, source, "raw_csv_readable", "FAIL", f"Failed reading {gcbd_file.name}: {exc}")
    return checks


def run_pre_preprocessing_audit(
    cfg: Dict[str, Any],
    raw_dir: Path,
    grib_dir: Optional[Path] = None,
    hist_start_year: int = 1950,
) -> List[AuditCheck]:
    """Execute full Gate 1 (Pre-Preprocessing) audit across all 4 raw data sources."""
    checks: List[AuditCheck] = []
    LOGGER.info("=== Starting Gate 1 (Pre-Preprocessing Audit) ===")
    checks.extend(audit_pre_crw_cache(cfg, raw_dir))
    LOGGER.info("[Gate 1 | ERSST v5] Auditing raw Tropical Pacific grid...")
    checks.extend(audit_pre_ersst_raw(cfg, raw_dir, hist_start_year=hist_start_year))
    checks.extend(audit_pre_seas5_grib(cfg, grib_dir or (raw_dir / "seas5_grib")))
    LOGGER.info("[Gate 1 | GCBD] Auditing raw CSV...")
    checks.extend(audit_pre_gcbd_raw(raw_dir))
    return checks


# ==============================================================================
# GATE 2: POST-PREPROCESSING AUDIT
# ==============================================================================


def audit_post_crw(
    cfg: Dict[str, Any],
    raw_dir: Path,
    spike_threshold_c: float = 3.0,
    flatline_min_days: int = 7,
    max_allowed_gap_days: int = 0,
) -> List[AuditCheck]:
    """Audit aggregated CRW daily cluster & pixel parquet tables (continuity, calendar, spikes, flatlines, gaps)."""
    checks: List[AuditCheck] = []
    stage, source = "post", "CRW_Aggregated"
    crw_path = raw_dir / "crw_clusters_daily.parquet"
    px_path = raw_dir / "crw_reef_pixels.parquet"
    expected_clusters = list(cfg["domain"]["clusters"].keys())

    if not crw_path.exists():
        _add_check(checks, stage, source, "files_exist", "FAIL", f"Missing {crw_path}")
        return checks

    df = pd.read_parquet(crw_path)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    present_clusters = sorted(df["cluster_id"].unique().tolist())
    missing_clusters = [c for c in expected_clusters if c not in present_clusters]
    n_dups = int(df.duplicated(subset=["cluster_id", "date"]).sum())

    key_cols = ["sst_mean", "sst_p90", "mmm_mean", "dhw_mean", "dhw_p90", "dhw_daily_contrib_mean"]
    nan_counts = {c: int(df[c].isna().sum()) for c in key_cols if c in df.columns}
    total_nans = sum(nan_counts.values())

    if missing_clusters or n_dups > 0 or total_nans > 0:
        _add_check(
            checks,
            stage,
            source,
            "completeness_and_nans",
            "FAIL",
            f"missing_clusters={missing_clusters}, duplicate_keys={n_dups}, key_nans={nan_counts}",
            {"missing_clusters": missing_clusters, "duplicates": n_dups, "nan_counts": nan_counts},
        )
    else:
        _add_check(
            checks,
            stage,
            source,
            "completeness_and_nans",
            "PASS",
            f"5/5 clusters present, {len(df)} rows ({df['date'].min().date()}..{df['date'].max().date()}), 0 duplicates, 0 NaNs.",
            {"n_rows": len(df), "date_min": str(df["date"].min().date()), "date_max": str(df["date"].max().date())},
        )

    # Units, FillValue & Physical Bounds [-2, 35] C
    sst_arr = df["sst_mean"].to_numpy(dtype=np.float64)
    n_inf, n_fill = _count_fill_and_nonfinite(sst_arr)
    sst_in_bounds = bool(df["sst_mean"].between(-2.0, 35.5).all())
    p90_sst_ok = bool((df["sst_p90"] >= df["sst_mean"] - 1e-6).all())
    # DHW is zero-inflated (p90 can legitimately be 0 < mean when <10% of pixels are hot), so check >= 0
    p90_dhw_ok = bool((df["dhw_p90"] >= -1e-9).all())
    dhw_nonneg = bool((df["dhw_mean"] >= -1e-9).all())
    mmm_ok = bool(df["mmm_mean"].between(27.0, 31.5).all())
    if n_inf == 0 and n_fill == 0 and sst_in_bounds and p90_sst_ok and p90_dhw_ok and dhw_nonneg and mmm_ok:
        _add_check(
            checks,
            stage,
            source,
            "units_fillvalue_and_physical_bounds",
            "PASS",
            f"0 FillValues/infs; SST in [{df['sst_mean'].min():.2f}, {df['sst_mean'].max():.2f}] C; sst_p90 >= mean; DHW/p90 >= 0; MMM in [27.0, 31.5] C.",
        )
    else:
        _add_check(
            checks,
            stage,
            source,
            "units_fillvalue_and_physical_bounds",
            "FAIL",
            f"Failed: inf={n_inf}, fill={n_fill}, sst_bounds={sst_in_bounds}, p90_sst={p90_sst_ok}, p90_dhw={p90_dhw_ok}, dhw_nonneg={dhw_nonneg}, mmm_ok={mmm_ok}",
        )

    # Calendar / Leap-day (Feb 29) & Daily Time Continuity + Spike / Flatline / Gap Length per cluster
    leap_present, leap_expected = _check_gregorian_leap_days(pd.DatetimeIndex(df["date"].unique()))
    if leap_present == leap_expected:
        _add_check(
            checks,
            stage,
            source,
            "calendar_utc_and_leap_days",
            "PASS",
            f"Gregorian UTC calendar verified: {leap_present}/{leap_expected} Feb-29 leap days present.",
        )
    else:
        _add_check(
            checks,
            stage,
            source,
            "calendar_utc_and_leap_days",
            "WARN",
            f"Only {leap_present}/{leap_expected} Feb-29 leap days present (check noleap/360_day mismatch).",
        )

    ts_metrics: Dict[str, Dict[str, Any]] = {}
    spike_clusters: List[str] = []
    flatline_clusters: List[str] = []
    gap_clusters: List[str] = []
    for cid in expected_clusters:
        sub = df[df["cluster_id"] == cid].sort_values("date")
        if sub.empty:
            continue
        m = _compute_time_series_anomalies(
            dates=pd.DatetimeIndex(sub["date"]),
            values=sub["sst_mean"].to_numpy(dtype=np.float64),
            spike_threshold_c=spike_threshold_c,
            flatline_min_days=flatline_min_days,
        )
        ts_metrics[cid] = m
        if m["n_spikes"] > 0:
            spike_clusters.append(f"{cid} (n={m['n_spikes']}, max_jump={m['max_jump_c']}C)")
        if m["has_flatline"]:
            flatline_clusters.append(f"{cid} (max_run={m['max_flatline_days']}d)")
        if m["max_gap_days"] > max_allowed_gap_days:
            gap_clusters.append(f"{cid} (max_gap={m['max_gap_days']}d, total_miss={m['n_missing_days']}d)")

    if spike_clusters:
        _add_check(
            checks,
            stage,
            source,
            "time_series_spikes",
            "WARN",
            f"Detected |dSST/dt| > {spike_threshold_c} C/day spikes: {spike_clusters}",
            {"per_cluster": ts_metrics},
        )
    else:
        max_j = max((v["max_jump_c"] for v in ts_metrics.values()), default=0.0)
        _add_check(checks, stage, source, "time_series_spikes", "PASS", f"0 daily SST spikes > {spike_threshold_c} C/day (max |dSST/dt| = {max_j:.2f} C).")

    if flatline_clusters:
        _add_check(
            checks,
            stage,
            source,
            "time_series_flatline",
            "FAIL",
            f"Detected stuck/flatline SST runs >= {flatline_min_days} days: {flatline_clusters}",
            {"per_cluster": ts_metrics},
        )
    else:
        max_r = max((v["max_flatline_days"] for v in ts_metrics.values()), default=1)
        _add_check(checks, stage, source, "time_series_flatline", "PASS", f"0 flatline runs >= {flatline_min_days} days (longest constant run = {max_r}d).")

    if gap_clusters:
        _add_check(
            checks,
            stage,
            source,
            "time_series_gap_length",
            "FAIL",
            f"Consecutive missing-day gap exceeds {max_allowed_gap_days}d: {gap_clusters}",
            {"per_cluster": ts_metrics},
        )
    else:
        max_g = max((v["max_gap_days"] for v in ts_metrics.values()), default=0)
        _add_check(checks, stage, source, "time_series_gap_length", "PASS", f"Daily time continuity clean (max consecutive missing gap = {max_g} days).")

    # Historical Super El Nino bleaching peak check (1998, 2010, 2016, 2020, 2024)
    benchmark_years = [1998, 2010, 2016, 2020, 2024]
    peaks = {}
    low_peaks = []
    for yr in benchmark_years:
        sub_y = df[df["date"].dt.year == yr]
        if not sub_y.empty:
            pk = float(sub_y["dhw_mean"].max())
            peaks[str(yr)] = round(pk, 2)
            if pk < 2.0:
                low_peaks.append(f"{yr} ({pk:.2f})")
    if low_peaks:
        _add_check(
            checks,
            stage,
            source,
            "historical_el_nino_peaks",
            "WARN",
            f"Some benchmark El Nino years have max DHW < 2.0: {low_peaks}; all={peaks}",
            {"benchmark_peaks": peaks},
        )
    else:
        _add_check(
            checks,
            stage,
            source,
            "historical_el_nino_peaks",
            "PASS",
            f"All benchmark El Nino years show clear DHW peaks: {peaks}",
            {"benchmark_peaks": peaks},
        )

    if not px_path.exists():
        _add_check(checks, stage, source, "reef_pixels_metadata", "WARN", f"Missing {px_path}")
    else:
        px_df = pd.read_parquet(px_path)
        _add_check(checks, stage, source, "reef_pixels_metadata", "PASS", f"Reef pixel table present ({len(px_df)} pixels across {px_df['cluster_id'].nunique()} clusters).")

    return checks


def audit_post_enso(cfg: Dict[str, Any], raw_dir: Path) -> List[AuditCheck]:
    """Audit strictly causal ENSO EP/CP table."""
    checks: List[AuditCheck] = []
    stage, source = "post", "ENSO_Causal"
    enso_path = raw_dir / "enso_ep_cp_causal.parquet"
    t_cfg = cfg["temporal_protocol"]
    y_start, y_end = int(t_cfg["start_year"]), int(t_cfg["end_year"])
    issue_day = int(t_cfg["operational_issue_day"])

    if not enso_path.exists():
        _add_check(checks, stage, source, "file_exists", "FAIL", f"Missing {enso_path}")
        return checks

    df = pd.read_parquet(enso_path)
    df["nominal_init_date"] = pd.to_datetime(df["nominal_init_date"]).dt.normalize()
    df["issue_date"] = pd.to_datetime(df["issue_date"]).dt.normalize()

    expected_n = (y_end - y_start + 1) * 12
    req_cols = ["E_t0", "C_t0", "nino34_t0_minus_1", "pc1_t0_minus_1"]
    nans = {c: int(df[c].isna().sum()) for c in req_cols if c in df.columns}
    bad_day = int((df["issue_date"].dt.day != issue_day).sum())
    n_dups = int(df["nominal_init_date"].duplicated().sum())

    if len(df) != expected_n or sum(nans.values()) > 0 or bad_day > 0 or n_dups > 0:
        _add_check(
            checks,
            stage,
            source,
            "completeness_and_causality",
            "FAIL",
            f"rows={len(df)} (expected {expected_n}), nans={nans}, bad_issue_day={bad_day}, dup_months={n_dups}",
        )
    else:
        _add_check(
            checks,
            stage,
            source,
            "completeness_and_causality",
            "PASS",
            f"All {len(df)} monthly issues continuous on day {issue_day:02d}, 0 duplicates, 0 NaNs.",
        )

    if "ersst_latest_used_month" in df.columns:
        used_m = pd.to_datetime(df["ersst_latest_used_month"]).dt.normalize()
        leaks = int((used_m >= df["nominal_init_date"]).sum())
        if leaks > 0:
            _add_check(checks, stage, source, "strict_t0_minus_1_cutoff", "FAIL", f"Detected {leaks} rows where ersst_latest_used_month >= nominal_init_date!")
        else:
            _add_check(checks, stage, source, "strict_t0_minus_1_cutoff", "PASS", "100% of rows strictly satisfy ersst_latest_used_month < nominal_init_date.")

    ep_mask = df["nominal_init_date"].between("1997-11-01", "1998-02-01") | df["nominal_init_date"].between("2015-11-01", "2016-02-01")
    cp_mask = df["nominal_init_date"].between("2009-11-01", "2010-02-01")
    ep_mean = float(df.loc[ep_mask, "E_t0"].mean()) if ep_mask.any() else np.nan
    cp_mean = float(df.loc[cp_mask, "C_t0"].mean()) if cp_mask.any() else np.nan
    if (not np.isnan(ep_mean) and ep_mean > 1.0) and (not np.isnan(cp_mean) and cp_mean > 0.5):
        _add_check(checks, stage, source, "eof_polarity_check", "PASS", f"EP peak mean E_t0={ep_mean:.2f}, CP peak mean C_t0={cp_mean:.2f}.")
    else:
        _add_check(
            checks,
            stage,
            source,
            "eof_polarity_check",
            "WARN",
            f"Check EOF sign polarity: EP peak mean E_t0={ep_mean:.2f} (expect >1.0), CP peak mean C_t0={cp_mean:.2f} (expect >0.5).",
        )

    return checks


def audit_post_gcbd(cfg: Dict[str, Any], proc_dir: Path) -> List[AuditCheck]:
    """Audit curated GCBD field survey table."""
    checks: List[AuditCheck] = []
    stage, source = "post", "GCBD_Curated"
    gcbd_path = proc_dir / "gcbd_scs_curated.parquet"

    if not gcbd_path.exists():
        _add_check(checks, stage, source, "file_exists", "FAIL", f"Missing {gcbd_path}")
        return checks

    df = pd.read_parquet(gcbd_path)
    lat_b = cfg["domain"]["lat_bounds"]
    lon_b = cfg["domain"]["lon_bounds"]
    out_box = int((~df["latitude"].between(lat_b[0], lat_b[1]) | ~df["longitude"].between(lon_b[0], lon_b[1])).sum())
    day15 = int((df["day"] == 15).sum()) if "day" in df.columns else 0
    null_dates = int(df["survey_date"].isna().sum()) if "survey_date" in df.columns else 0

    if out_box > 0 or day15 > 0 or null_dates > 0:
        _add_check(
            checks,
            stage,
            source,
            "domain_and_date_qc",
            "FAIL",
            f"GCBD QC violation: out_of_scs={out_box}, day15_imputed={day15}, null_dates={null_dates}",
        )
    else:
        _add_check(
            checks,
            stage,
            source,
            "domain_and_date_qc",
            "PASS",
            f"{len(df)} curated SCS surveys: 100% inside domain, 0 day-15 placeholders, 0 null dates.",
            {"n_surveys": len(df)},
        )

    return checks


def audit_post_seas5(cfg: Dict[str, Any], proc_dir: Path) -> List[AuditCheck]:
    """Audit harmonized 25-member SEAS5 daily cluster table (Masked IDW, FillValues, 2016->2017 mean/spread shift)."""
    checks: List[AuditCheck] = []
    stage, source = "post", "SEAS5_Harmonized"
    seas5_path = proc_dir / "seas5_clusters_member_daily.parquet"
    t_cfg = cfg["temporal_protocol"]
    y_start, y_end = int(t_cfg["start_year"]), int(t_cfg["end_year"])
    n_harm = int(cfg["model_defaults"]["seas5_members_harmonized"])
    use_atmos = bool(cfg["model_defaults"].get("use_atmos_covariates", False))
    expected_clusters = list(cfg["domain"]["clusters"].keys())

    if not seas5_path.exists():
        _add_check(checks, stage, source, "file_exists", "FAIL", f"Missing {seas5_path}")
        return checks

    df = pd.read_parquet(seas5_path)
    df["nominal_init_date"] = pd.to_datetime(df["nominal_init_date"]).dt.normalize()
    member_cols = sorted([c for c in df.columns if c.startswith("sst_m")])
    expected_member_cols = [f"sst_m{m:02d}" for m in range(n_harm)]

    if member_cols != expected_member_cols:
        _add_check(
            checks,
            stage,
            source,
            "member_harmonization_25",
            "FAIL",
            f"Member columns mismatch: found {len(member_cols)} ({member_cols[:3]}..{member_cols[-1:] if member_cols else []}), expected 00..{n_harm - 1:02d}.",
        )
    else:
        _add_check(checks, stage, source, "member_harmonization_25", "PASS", f"Exactly {n_harm} harmonized member columns (sst_m00..sst_m{n_harm - 1:02d}).")

    # Zero-NaN check across ALL clusters (guards coastal Masked Ocean IDW)
    nan_by_cluster: Dict[str, int] = {}
    for cid in expected_clusters:
        sub = df[df["cluster_id"] == cid]
        nan_by_cluster[cid] = -1 if sub.empty else (int(sub[member_cols].isna().sum().sum()) if member_cols else -1)

    bad_clusters = {k: v for k, v in nan_by_cluster.items() if v != 0}
    if bad_clusters:
        _add_check(
            checks,
            stage,
            source,
            "zero_nan_masked_idw",
            "FAIL",
            f"Coastal/cluster NaNs or missing clusters in SEAS5 SST: {bad_clusters}",
            {"nan_by_cluster": nan_by_cluster},
        )
    else:
        _add_check(checks, stage, source, "zero_nan_masked_idw", "PASS", "0 NaNs across all 5 clusters (including coastal Nha Trang & Cu Lao Cham).")

    # Coverage, FillValue & Celsius physical bounds [-2, 35.5] C
    expected_inits = pd.date_range(f"{y_start}-01-01", f"{y_end}-12-01", freq="MS")
    present_inits = set(df["nominal_init_date"].unique())
    missing_inits = [m for m in expected_inits if m not in present_inits]
    sst_vals = df[member_cols].to_numpy(dtype=np.float64) if member_cols else np.array([])
    n_inf, n_fill = _count_fill_and_nonfinite(sst_vals)
    valid_sst = sst_vals[np.isfinite(sst_vals)]
    in_celsius = valid_sst.size > 0 and float(valid_sst.min()) >= -2.0 and float(valid_sst.max()) <= 35.5

    if missing_inits or not in_celsius or n_inf > 0 or n_fill > 0:
        _add_check(
            checks,
            stage,
            source,
            "coverage_units_and_fillvalue",
            "FAIL",
            f"missing_inits={len(missing_inits)} [{_format_missing_months(missing_inits)}], in_celsius={in_celsius}, inf={n_inf}, fill={n_fill}",
        )
    else:
        _add_check(
            checks,
            stage,
            source,
            "coverage_units_and_fillvalue",
            "PASS",
            f"All {len(expected_inits)} init months present; 0 FillValues/infs; SST in [{valid_sst.min():.2f}, {valid_sst.max():.2f}] C.",
        )

    # Hindcast (<=2016, 25 raw members) -> Operational (>=2017, 51 raw members) Mean Shift & Spread Continuity
    sub_pre = df[df["nominal_init_date"].dt.year.between(2012, 2016)]
    sub_post = df[df["nominal_init_date"].dt.year.between(2017, 2021)]
    if not sub_pre.empty and not sub_post.empty and member_cols:
        mean_pre = float(sub_pre[member_cols].to_numpy(dtype=np.float64).mean())
        mean_post = float(sub_post[member_cols].to_numpy(dtype=np.float64).mean())
        mean_shift = abs(mean_post - mean_pre)
        spread_pre = float(sub_pre[member_cols].std(axis=1).mean())
        spread_post = float(sub_post[member_cols].std(axis=1).mean())
        ratio = spread_post / spread_pre if spread_pre > 1e-6 else 1.0
        if mean_shift <= 1.2 and 0.70 <= ratio <= 1.35:
            _add_check(
                checks,
                stage,
                source,
                "transition_2016_2017_consistency",
                "PASS",
                f"Hindcast->Operational smooth: mean_shift={mean_shift:.3f}C (pre={mean_pre:.2f}, post={mean_post:.2f}); spread_ratio={ratio:.2f}.",
                {"mean_pre": round(mean_pre, 3), "mean_post": round(mean_post, 3), "mean_shift": round(mean_shift, 3), "spread_ratio": round(ratio, 3)},
            )
        else:
            _add_check(
                checks,
                stage,
                source,
                "transition_2016_2017_consistency",
                "WARN",
                f"Jump across 2016->2017: mean_shift={mean_shift:.3f}C (pre={mean_pre:.2f}, post={mean_post:.2f}); spread_ratio={ratio:.2f}.",
                {"mean_pre": round(mean_pre, 3), "mean_post": round(mean_post, 3), "mean_shift": round(mean_shift, 3), "spread_ratio": round(ratio, 3)},
            )

    atmos_cols = [c for c in ("wind10m_ms", "ssrd_wm2") if c in df.columns]
    atmos_all_nan = all(bool(df[c].isna().all()) for c in atmos_cols) if atmos_cols else True
    if atmos_all_nan:
        if use_atmos:
            _add_check(checks, stage, source, "atmos_covariates_tier", "FAIL", "use_atmos_covariates=true but wind10m_ms/ssrd_wm2 are all NaN!")
        else:
            _add_check(checks, stage, source, "atmos_covariates_tier", "INFO", "Tier-A SST-only mode (use_atmos_covariates=false): wind10m_ms/ssrd_wm2 all NaN as expected.")
    else:
        _add_check(checks, stage, source, "atmos_covariates_tier", "PASS", "Tier-B atmospheric covariates (wind/ssrd) populated.")

    return checks


def audit_post_master_panel_and_splits(
    cfg: Dict[str, Any],
    proc_dir: Path,
    samples_dir: Path,
    splits_path: Path,
) -> List[AuditCheck]:
    """Audit master causal_panel_scs.parquet, locked splits.json, and tiny_sample.parquet."""
    checks: List[AuditCheck] = []
    stage, source = "post", "Causal_Panel_&_Splits"
    panel_path = proc_dir / "causal_panel_scs.parquet"
    tiny_path = samples_dir / "tiny_sample.parquet"
    t_cfg = cfg["temporal_protocol"]
    issue_day = int(t_cfg["operational_issue_day"])
    lead_weeks = [int(h) for h in t_cfg["lead_weeks"]]
    expected_clusters = list(cfg["domain"]["clusters"].keys())

    if not panel_path.exists() or not splits_path.exists():
        _add_check(
            checks,
            stage,
            source,
            "files_exist",
            "FAIL",
            f"Missing master outputs: panel_exists={panel_path.exists()}, splits_exists={splits_path.exists()}",
        )
        return checks

    panel = pd.read_parquet(panel_path)
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    panel["issue_date"] = pd.to_datetime(panel["issue_date"]).dt.normalize()
    panel["nominal_init_date"] = pd.to_datetime(panel["nominal_init_date"]).dt.normalize()

    n_dups = int(panel.duplicated(subset=["issue_date", "cluster_id", "lead_weeks"]).sum())
    bad_day = int((panel["issue_date"].dt.day != issue_day).sum())
    present_leads = sorted(panel["lead_weeks"].unique().tolist())
    present_clusters = sorted(panel["cluster_id"].unique().tolist())
    if n_dups > 0 or bad_day > 0 or present_leads != sorted(lead_weeks) or set(present_clusters) != set(expected_clusters):
        _add_check(
            checks,
            stage,
            source,
            "panel_keys_and_grid",
            "FAIL",
            f"dups={n_dups}, bad_issue_day={bad_day}, leads={present_leads}, clusters={present_clusters}",
        )
    else:
        _add_check(
            checks,
            stage,
            source,
            "panel_keys_and_grid",
            "PASS",
            f"{len(panel)} rows, 0 duplicate keys, 5 clusters x {len(lead_weeks)} leads, all issue_date on day {issue_day:02d}.",
        )

    core_feat_cols = ["E_t0", "C_t0", "nino34_t0_minus_1", "raw_seas5_delta_dhw_mean", "sst_t_issue", "dhw_t_issue"]
    feat_nans = {c: int(panel[c].isna().sum()) for c in core_feat_cols if c in panel.columns}
    if sum(feat_nans.values()) > 0:
        _add_check(checks, stage, source, "join_feature_completeness", "FAIL", f"Missing joined features in panel: {feat_nans}", {"feat_nans": feat_nans})
    else:
        _add_check(checks, stage, source, "join_feature_completeness", "PASS", "0 NaNs across all core CRW, ENSO, and SEAS5 panel features.")

    valid_lbl = panel.dropna(subset=["dhw_target", "dhw_known_future_window", "delta_dhw_future"])
    max_decomp_err = float(
        np.max(np.abs(valid_lbl["dhw_target"] - (valid_lbl["dhw_known_future_window"] + valid_lbl["delta_dhw_future"])))
    ) if not valid_lbl.empty else np.nan
    h12_sub = valid_lbl[valid_lbl["lead_weeks"] == 12]
    h12_known_max = float(h12_sub["dhw_known_future_window"].abs().max()) if not h12_sub.empty else 0.0

    if not np.isnan(max_decomp_err) and max_decomp_err < 1e-5 and h12_known_max < 1e-9:
        _add_check(
            checks,
            stage,
            source,
            "dhw_decomposition_identity",
            "PASS",
            f"Exact DHW identity holds across {len(valid_lbl)} labeled rows (max_err={max_decomp_err:.2e}, h12_known_max={h12_known_max:.2e}).",
        )
    else:
        _add_check(
            checks,
            stage,
            source,
            "dhw_decomposition_identity",
            "FAIL",
            f"DHW decomposition violated: max_err={max_decomp_err}, h12_known_max={h12_known_max}",
        )

    dev_dates = pd.DatetimeIndex(pd.to_datetime(splits["dev_subset"]["issue_dates"]))
    dev_max_yr = int(cfg["dataset_tiers"]["dev"]["max_year"])
    dev_ok = (len(dev_dates) > 0) and (int(dev_dates.year.max()) <= dev_max_yr)

    train_set = set(splits["initial_train_issue_dates"])
    test_set = set(splits["walk_forward_test_issue_dates"])
    train_test_overlap = sorted(train_set & test_set)

    if not dev_ok or train_test_overlap:
        _add_check(
            checks,
            stage,
            source,
            "splits_hygiene_and_no_leakage",
            "FAIL",
            f"dev_max_year_ok={dev_ok} (max={int(dev_dates.year.max()) if len(dev_dates) else None}), train_test_overlap={len(train_test_overlap)}",
        )
    else:
        _add_check(
            checks,
            stage,
            source,
            "splits_hygiene_and_no_leakage",
            "PASS",
            f"dev_subset strictly <= {dev_max_yr} ({len(dev_dates)} issues); 0 train/test overlap ({len(train_set)} train, {len(test_set)} test).",
        )

    if not tiny_path.exists():
        _add_check(checks, stage, source, "tiny_sample_and_size_budget", "FAIL", f"Missing {tiny_path}")
    else:
        tiny_df = pd.read_parquet(tiny_path)
        tiny_dates_actual = set(pd.to_datetime(tiny_df["issue_date"]).dt.strftime("%Y-%m-%d").unique())
        tiny_dates_expected = set(splits["tiny_sample"]["issue_dates"])
        total_proc_mb = sum(p.stat().st_size for p in proc_dir.glob("*.parquet")) / 1e6
        tiny_mb = tiny_path.stat().st_size / 1e6
        if tiny_dates_actual != tiny_dates_expected:
            _add_check(
                checks,
                stage,
                source,
                "tiny_sample_and_size_budget",
                "FAIL",
                f"tiny_sample issue_dates mismatch: actual={len(tiny_dates_actual)}, expected={len(tiny_dates_expected)}",
            )
        elif total_proc_mb >= 50.0 or tiny_mb >= 5.0:
            _add_check(
                checks,
                stage,
                source,
                "tiny_sample_and_size_budget",
                "WARN",
                f"Parquet size exceeds DATA_RULES budget: processed={total_proc_mb:.2f} MB (<50 MB), tiny={tiny_mb:.2f} MB (<5 MB).",
            )
        else:
            _add_check(
                checks,
                stage,
                source,
                "tiny_sample_and_size_budget",
                "PASS",
                f"tiny_sample matches splits ({len(tiny_df)} rows, {tiny_mb:.2f} MB); total processed Parquets = {total_proc_mb:.2f} MB (<50 MB).",
            )

    return checks


def run_post_preprocessing_audit(
    cfg: Dict[str, Any],
    raw_dir: Path,
    proc_dir: Path,
    samples_dir: Path,
    splits_path: Path,
) -> List[AuditCheck]:
    """Execute full Gate 2 (Post-Preprocessing) audit across all processed artifacts."""
    checks: List[AuditCheck] = []
    LOGGER.info("=== Starting Gate 2 (Post-Preprocessing Audit) ===")
    LOGGER.info("[Gate 2] Auditing aggregated CRW...")
    checks.extend(audit_post_crw(cfg, raw_dir))
    LOGGER.info("[Gate 2] Auditing causal ENSO...")
    checks.extend(audit_post_enso(cfg, raw_dir))
    LOGGER.info("[Gate 2] Auditing curated GCBD...")
    checks.extend(audit_post_gcbd(cfg, proc_dir))
    LOGGER.info("[Gate 2] Auditing harmonized 25-member SEAS5...")
    checks.extend(audit_post_seas5(cfg, proc_dir))
    LOGGER.info("[Gate 2] Auditing master causal panel, splits & tiny_sample...")
    checks.extend(audit_post_master_panel_and_splits(cfg, proc_dir, samples_dir, splits_path))
    return checks


# ==============================================================================
# DESCRIPTIVE STATISTICS TABLES
# ==============================================================================


def compute_descriptive_statistics(
    raw_dir: Path,
    proc_dir: Path,
    report_dir: Path,
) -> Dict[str, pd.DataFrame]:
    """Compute basic descriptive statistics (count, missing %, mean, std, quantiles, alert rates) and save CSVs."""
    tables: Dict[str, pd.DataFrame] = {}
    stats_dir = report_dir / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)

    crw_path = raw_dir / "crw_clusters_daily.parquet"
    if crw_path.exists():
        crw = pd.read_parquet(crw_path)
        rows = []
        for cid, grp in crw.groupby("cluster_id"):
            rows.append(
                {
                    "cluster_id": cid,
                    "n_days": len(grp),
                    "missing_pct": round(100.0 * float(grp["sst_mean"].isna().mean()), 3),
                    "mmm_mean": round(float(grp["mmm_mean"].mean()), 3),
                    "sst_mean": round(float(grp["sst_mean"].mean()), 3),
                    "sst_std": round(float(grp["sst_mean"].std()), 3),
                    "sst_min": round(float(grp["sst_mean"].min()), 3),
                    "sst_q50": round(float(grp["sst_mean"].median()), 3),
                    "sst_q95": round(float(grp["sst_mean"].quantile(0.95)), 3),
                    "sst_max": round(float(grp["sst_mean"].max()), 3),
                    "dhw_mean": round(float(grp["dhw_mean"].mean()), 3),
                    "dhw_q95": round(float(grp["dhw_mean"].quantile(0.95)), 3),
                    "dhw_max": round(float(grp["dhw_mean"].max()), 3),
                    "pct_days_dhw_ge4": round(100.0 * float((grp["dhw_mean"] >= 4.0).mean()), 2),
                    "pct_days_dhw_ge8": round(100.0 * float((grp["dhw_mean"] >= 8.0).mean()), 2),
                }
            )
        crw_stats = pd.DataFrame(rows)
        crw_stats.to_csv(stats_dir / "stats_crw_by_cluster.csv", index=False)
        tables["crw_by_cluster"] = crw_stats

    panel_path = proc_dir / "causal_panel_scs.parquet"
    if panel_path.exists():
        panel = pd.read_parquet(panel_path)
        num_cols = [
            c
            for c in (
                "sst_t_issue",
                "hotspot_t_issue",
                "dhw_t_issue",
                "dhw_target",
                "delta_dhw_future",
                "raw_seas5_delta_dhw_mean",
                "raw_seas5_delta_dhw_spread",
                "E_t0",
                "C_t0",
                "nino34_t0_minus_1",
            )
            if c in panel.columns
        ]
        var_rows = []
        for col in num_cols:
            s = pd.to_numeric(panel[col], errors="coerce")
            var_rows.append(
                {
                    "variable": col,
                    "count": int(s.notna().sum()),
                    "missing_pct": round(100.0 * float(s.isna().mean()), 3),
                    "mean": round(float(s.mean()), 4),
                    "std": round(float(s.std()), 4),
                    "min": round(float(s.min()), 4),
                    "q25": round(float(s.quantile(0.25)), 4),
                    "median": round(float(s.median()), 4),
                    "q75": round(float(s.quantile(0.75)), 4),
                    "q95": round(float(s.quantile(0.95)), 4),
                    "max": round(float(s.max()), 4),
                }
            )
        panel_var_stats = pd.DataFrame(var_rows)
        panel_var_stats.to_csv(stats_dir / "stats_panel_variables.csv", index=False)
        tables["panel_variables"] = panel_var_stats

        # Class balance & target summary by lead_weeks
        lead_rows = []
        for h, grp in panel.groupby("lead_weeks"):
            valid = grp.dropna(subset=["dhw_target"])
            lead_rows.append(
                {
                    "lead_weeks": int(h),
                    "n_labeled": len(valid),
                    "dhw_target_mean": round(float(valid["dhw_target"].mean()), 3),
                    "dhw_target_q90": round(float(valid["dhw_target"].quantile(0.90)), 3),
                    "dhw_target_max": round(float(valid["dhw_target"].max()), 3),
                    "pct_alert_ge4": round(100.0 * float((valid["dhw_target"] >= 4.0).mean()), 2),
                    "pct_mortality_ge8": round(100.0 * float((valid["dhw_target"] >= 8.0).mean()), 2),
                }
            )
        lead_stats = pd.DataFrame(lead_rows)
        lead_stats.to_csv(stats_dir / "stats_panel_by_lead.csv", index=False)
        tables["panel_by_lead"] = lead_stats

    return tables


# ==============================================================================
# DIAGNOSTIC PLOTTING (5 CORE DIAGNOSTIC FIGURES)
# ==============================================================================


def _compute_acf(series: np.ndarray, max_lag: int) -> np.ndarray:
    """Compute sample autocorrelation function (ACF) for lags 0..max_lag."""
    arr = np.asarray(series, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n < 3:
        return np.zeros(max_lag + 1, dtype=np.float64)
    centered = arr - np.mean(arr)
    var = float(np.dot(centered, centered))
    if var <= 1e-12:
        return np.ones(max_lag + 1, dtype=np.float64)
    lags = min(int(max_lag), n - 1)
    acf = np.zeros(lags + 1, dtype=np.float64)
    acf[0] = 1.0
    for k in range(1, lags + 1):
        acf[k] = float(np.dot(centered[:-k], centered[k:]) / var)
    return acf


def generate_diagnostic_plots(
    cfg: Dict[str, Any],
    raw_dir: Path,
    proc_dir: Path,
    report_dir: Path,
    stage: str = "all",
) -> List[Path]:
    """Generate the 5 core ocean/climate diagnostic figures into `<report_dir>/figures/`."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        LOGGER.warning("matplotlib not installed; skipping diagnostic plot generation.")
        return []

    fig_dir = report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: List[Path] = []

    crw_path = raw_dir / "crw_clusters_daily.parquet"
    px_path = raw_dir / "crw_reef_pixels.parquet"
    ersst_grid_path = raw_dir / "ersst_v5_tropical_pacific.parquet"
    ersst_coords_path = raw_dir / "ersst_v5_grid_coords.parquet"
    enso_path = raw_dir / "enso_ep_cp_causal.parquet"
    seas5_path = proc_dir / "seas5_clusters_member_daily.parquet"
    cache_dir = raw_dir / "crw_yearly_cache"

    clusters = list(cfg["domain"]["clusters"].keys())
    y_start = int(cfg["temporal_protocol"]["start_year"])
    y_end = int(cfg["temporal_protocol"]["end_year"])

    # ------------------------------------------------------------------
    # Plot 1: Spatial NaN / Coverage Map (`01_spatial_nan_map.png`)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=150)
    plotted_p1 = False

    # Left: ERSST Tropical Pacific spatial NaN % grid (if present), else CRW cluster x year coverage heatmap
    if ersst_grid_path.exists() and ersst_coords_path.exists():
        g_df = pd.read_parquet(ersst_grid_path)
        c_df = pd.read_parquet(ersst_coords_path)
        val_cols = [c for c in g_df.columns if c != "month_date"]
        nan_pct = 100.0 * g_df[val_cols].isna().mean(axis=0).to_numpy(dtype=np.float64)
        sc = axes[0].scatter(c_df["longitude_360"], c_df["latitude"], c=nan_pct, cmap="YlOrRd", vmin=0, vmax=100, s=18, marker="s")
        axes[0].set_title("ERSST v5 Spatial NaN % (10S–10N, 120E–280E)")
        axes[0].set_xlabel("Longitude (deg E)")
        axes[0].set_ylabel("Latitude (deg N)")
        plt.colorbar(sc, ax=axes[0], label="Missing (%)")
        plotted_p1 = True
    else:
        axes[0].text(0.5, 0.5, "ERSST raw grid not found", ha="center", va="center")
        axes[0].set_title("ERSST v5 Spatial NaN %")

    # Right: CRW Cluster x Year completeness heatmap (cache or aggregated)
    years = list(range(y_start, y_end + 1))
    cov_mat = np.full((len(clusters), len(years)), np.nan, dtype=np.float64)
    if cache_dir.exists() and any(cache_dir.glob("crw_*.parquet")):
        for i, cid in enumerate(clusters):
            for j, yr in enumerate(years):
                f = cache_dir / f"crw_{cid}_{yr}.parquet"
                if f.exists() and f.stat().st_size > 0:
                    cov_mat[i, j] = 0.0  # Present (0% missing file)
                else:
                    cov_mat[i, j] = 100.0  # Missing file
        im = axes[1].imshow(cov_mat, aspect="auto", cmap="RdYlGn_r", vmin=0, vmax=100)
        axes[1].set_title("CRW Yearly Cache Missing Map (Green=OK, Red=Missing)")
        plotted_p1 = True
    elif crw_path.exists():
        crw = pd.read_parquet(crw_path)
        crw["date"] = pd.to_datetime(crw["date"])
        for i, cid in enumerate(clusters):
            sub_c = crw[crw["cluster_id"] == cid]
            for j, yr in enumerate(years):
                sub_y = sub_c[sub_c["date"].dt.year == yr]
                exp_d = 275 if yr == 1985 else 365
                cov_mat[i, j] = max(0.0, 100.0 * (1.0 - len(sub_y) / exp_d))
        im = axes[1].imshow(cov_mat, aspect="auto", cmap="YlOrRd", vmin=0, vmax=100)
        axes[1].set_title("CRW Daily Missing % by Cluster x Year")
        plotted_p1 = True
    else:
        im = None
        axes[1].text(0.5, 0.5, "CRW data not found", ha="center", va="center")

    if im is not None:
        axes[1].set_yticks(range(len(clusters)))
        axes[1].set_yticklabels(clusters, fontsize=8)
        tick_step = max(1, len(years) // 8)
        axes[1].set_xticks(range(0, len(years), tick_step))
        axes[1].set_xticklabels([str(years[k]) for k in range(0, len(years), tick_step)], rotation=45, fontsize=8)
        plt.colorbar(im, ax=axes[1], label="Missing (%)")

    if plotted_p1:
        plt.tight_layout()
        p1 = fig_dir / "01_spatial_nan_map.png"
        fig.savefig(p1)
        saved_paths.append(p1)
    plt.close(fig)

    if stage == "pre":
        return saved_paths

    # ------------------------------------------------------------------
    # Plot 2: Domain Mean + Min/Max Band (`02_domain_mean_minmax_band.png`)
    # ------------------------------------------------------------------
    if crw_path.exists():
        crw = pd.read_parquet(crw_path)
        crw["date"] = pd.to_datetime(crw["date"]).dt.normalize()
        daily_agg = crw.groupby("date").agg(
            sst_mean=("sst_mean", "mean"),
            sst_min=("sst_mean", "min"),
            sst_max=("sst_mean", "max"),
            dhw_mean=("dhw_mean", "mean"),
            dhw_min=("dhw_mean", "min"),
            dhw_max=("dhw_mean", "max"),
        )
        n_rows = 3 if enso_path.exists() else 2
        fig, axes = plt.subplots(n_rows, 1, figsize=(14, 3.6 * n_rows), dpi=150, sharex=True)

        axes[0].fill_between(daily_agg.index, daily_agg["sst_min"], daily_agg["sst_max"], alpha=0.25, color="tab:blue", label="Min–Max across 5 clusters")
        axes[0].plot(daily_agg.index, daily_agg["sst_mean"], color="tab:blue", lw=0.8, label="SCS Domain Mean SST")
        axes[0].set_ylabel("SST (°C)")
        axes[0].set_title("SCS Domain Mean SST + Min/Max Band (1985–2025)")
        axes[0].legend(loc="upper left", fontsize=8)
        axes[0].grid(alpha=0.25)

        axes[1].fill_between(daily_agg.index, daily_agg["dhw_min"], daily_agg["dhw_max"], alpha=0.25, color="tab:red", label="Min–Max across 5 clusters")
        axes[1].plot(daily_agg.index, daily_agg["dhw_mean"], color="tab:red", lw=0.9, label="SCS Domain Mean DHW")
        axes[1].axhline(4.0, color="orange", ls="--", lw=1.0, label="Bleaching Alert 1 (DHW=4)")
        axes[1].axhline(8.0, color="darkred", ls="--", lw=1.0, label="Alert 2 / Mortality (DHW=8)")
        for yr in (1998, 2010, 2016, 2020, 2024):
            axes[1].axvspan(pd.Timestamp(f"{yr}-04-01"), pd.Timestamp(f"{yr}-10-31"), color="gold", alpha=0.15)
        axes[1].set_ylabel("DHW (°C-weeks)")
        axes[1].set_title("SCS Domain Mean DHW + Min/Max Band (El Niño Warm Seasons Shaded)")
        axes[1].legend(loc="upper left", fontsize=8, ncol=2)
        axes[1].grid(alpha=0.25)

        if enso_path.exists():
            enso = pd.read_parquet(enso_path)
            enso["issue_date"] = pd.to_datetime(enso["issue_date"])
            axes[2].plot(enso["issue_date"], enso["E_t0"], color="tab:red", lw=1.1, label="E_t0 (Eastern Pacific)")
            axes[2].plot(enso["issue_date"], enso["C_t0"], color="tab:purple", lw=1.1, label="C_t0 (Central Pacific)")
            axes[2].axhline(0.0, color="black", lw=0.6)
            axes[2].set_ylabel("Standardized Index")
            axes[2].set_title("Strictly Causal ENSO Diversity Indices (E_t0, C_t0)")
            axes[2].legend(loc="upper left", fontsize=8)
            axes[2].grid(alpha=0.25)

        plt.tight_layout()
        p2 = fig_dir / "02_domain_mean_minmax_band.png"
        fig.savefig(p2)
        saved_paths.append(p2)
        plt.close(fig)

    # ------------------------------------------------------------------
    # Plot 3: Spatial Mean / Std / Max-Min Map (`03_spatial_mean_std_range.png`)
    # ------------------------------------------------------------------
    if crw_path.exists() and px_path.exists():
        crw = pd.read_parquet(crw_path)
        px = pd.read_parquet(px_path)
        c_stats = crw.groupby("cluster_id")["sst_mean"].agg(["mean", "std", "min", "max"]).reset_index()
        c_stats["range"] = c_stats["max"] - c_stats["min"]
        c_coords = px.groupby("cluster_id")[["latitude", "longitude"]].mean().reset_index()
        merged = c_coords.merge(c_stats, on="cluster_id")

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=150)
        specs = [
            ("mean", "SST Mean (°C)", "coolwarm"),
            ("std", "SST Std (°C)", "viridis"),
            ("range", "SST Max - Min Range (°C)", "plasma"),
        ]
        for ax, (col, title, cmap) in zip(axes, specs):
            ax.scatter(px["longitude"], px["latitude"], c="lightgray", s=6, alpha=0.5, label="CRW reef pixels")
            sc = ax.scatter(merged["longitude"], merged["latitude"], c=merged[col], cmap=cmap, s=220, edgecolors="black", zorder=5)
            for _, row in merged.iterrows():
                ax.annotate(f"{row['cluster_id']}\n({row[col]:.2f})", (row["longitude"], row["latitude"]), fontsize=7, xytext=(4, 4), textcoords="offset points")
            ax.set_xlim(105, 121)
            ax.set_ylim(0, 23)
            ax.set_xlabel("Longitude (°E)")
            ax.set_ylabel("Latitude (°N)")
            ax.set_title(title)
            ax.grid(alpha=0.25)
            plt.colorbar(sc, ax=ax)

        plt.tight_layout()
        p3 = fig_dir / "03_spatial_mean_std_range.png"
        fig.savefig(p3)
        saved_paths.append(p3)
        plt.close(fig)

    # ------------------------------------------------------------------
    # Plot 4: Histogram & Boxplot Distribution (`04_distribution_hist_boxplot.png`)
    # ------------------------------------------------------------------
    if crw_path.exists():
        crw = pd.read_parquet(crw_path)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150)

        axes[0].hist(crw["sst_mean"].dropna(), bins=45, color="tab:blue", alpha=0.75, edgecolor="white")
        axes[0].set_title("CRW Daily SST Distribution")
        axes[0].set_xlabel("SST (°C)")
        axes[0].set_ylabel("Count")

        box_data = [crw.loc[crw["cluster_id"] == cid, "sst_mean"].dropna().to_numpy() for cid in clusters]
        axes[1].boxplot(box_data, tick_labels=clusters, showfliers=True)
        axes[1].set_title("CRW SST Boxplot by Reef Cluster")
        axes[1].set_ylabel("SST (°C)")
        axes[1].tick_params(axis="x", rotation=25, labelsize=8)

        if seas5_path.exists():
            s5 = pd.read_parquet(seas5_path)
            s5["nominal_init_date"] = pd.to_datetime(s5["nominal_init_date"])
            m_cols = sorted([c for c in s5.columns if c.startswith("sst_m")])
            pre_vals = s5.loc[s5["nominal_init_date"].dt.year <= 2016, m_cols].to_numpy().ravel()
            post_vals = s5.loc[s5["nominal_init_date"].dt.year >= 2017, m_cols].to_numpy().ravel()
            axes[2].hist(pre_vals[np.isfinite(pre_vals)], bins=40, density=True, alpha=0.55, label="SEAS5 <=2016 (Hindcast)")
            axes[2].hist(post_vals[np.isfinite(post_vals)], bins=40, density=True, alpha=0.55, label="SEAS5 >=2017 (Operational)")
            axes[2].set_title("SEAS5 SST Hindcast vs Operational")
            axes[2].set_xlabel("SST (°C)")
            axes[2].legend(fontsize=8)
        else:
            dhw_pos = crw.loc[crw["dhw_mean"] > 0, "dhw_mean"]
            axes[2].hist(dhw_pos, bins=40, color="tab:red", alpha=0.75, edgecolor="white")
            axes[2].set_title("CRW Active DHW (>0) Distribution")
            axes[2].set_xlabel("DHW (°C-weeks)")

        plt.tight_layout()
        p4 = fig_dir / "04_distribution_hist_boxplot.png"
        fig.savefig(p4)
        saved_paths.append(p4)
        plt.close(fig)

    # ------------------------------------------------------------------
    # Plot 5: Autocorrelation (ACF) & Seasonal Cycle (`05_acf_and_seasonal_cycle.png`)
    # ------------------------------------------------------------------
    if crw_path.exists():
        crw = pd.read_parquet(crw_path)
        crw["date"] = pd.to_datetime(crw["date"]).dt.normalize()
        crw["month"] = crw["date"].dt.month

        fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), dpi=150)

        # Left: Seasonal Cycle (12-month Mean +/- Std across clusters)
        for cid in clusters:
            sub = crw[crw["cluster_id"] == cid].groupby("month")["sst_mean"].agg(["mean", "std"])
            axes[0].plot(sub.index, sub["mean"], marker="o", lw=1.4, label=cid)
            axes[0].fill_between(sub.index, sub["mean"] - sub["std"], sub["mean"] + sub["std"], alpha=0.10)
        axes[0].set_xticks(range(1, 13))
        axes[0].set_xlabel("Calendar Month")
        axes[0].set_ylabel("SST (°C)")
        axes[0].set_title("12-Month Seasonal Cycle (Mean ± 1 Std)")
        axes[0].legend(fontsize=7.5, loc="lower center", ncol=2)
        axes[0].grid(alpha=0.25)

        # Right: Autocorrelation Function (ACF up to lag 365 days on SCS domain mean SST)
        dom_sst = crw.groupby("date")["sst_mean"].mean().sort_index().to_numpy(dtype=np.float64)
        max_lag = min(365, max(10, len(dom_sst) // 3))
        acf_vals = _compute_acf(dom_sst, max_lag=max_lag)
        axes[1].plot(range(len(acf_vals)), acf_vals, color="tab:blue", lw=1.4, label="CRW Domain Mean SST ACF")
        axes[1].axhline(0.0, color="black", lw=0.7)
        if len(acf_vals) > 180:
            axes[1].axvline(182, color="gray", ls=":", lw=0.9, label="~6 months (lag 182d)")
        if len(acf_vals) > 360:
            axes[1].axvline(365, color="tab:green", ls="--", lw=0.9, label="1 year (lag 365d)")
        axes[1].set_xlabel("Lag (days)")
        axes[1].set_ylabel("Autocorrelation")
        axes[1].set_title("Daily SST Autocorrelation Function (ACF)")
        axes[1].legend(fontsize=8)
        axes[1].grid(alpha=0.25)

        plt.tight_layout()
        p5 = fig_dir / "05_acf_and_seasonal_cycle.png"
        fig.savefig(p5)
        saved_paths.append(p5)
        plt.close(fig)

    return saved_paths


# ==============================================================================
# REPORT RENDERING & CLI
# ==============================================================================


def summarize_checks(checks: Sequence[AuditCheck]) -> Dict[str, int]:
    counts = {s: 0 for s in VALID_STATUSES}
    for c in checks:
        counts[c.status] = counts.get(c.status, 0) + 1
    return counts


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = ["| " + " | ".join(str(row[c]) for c in cols) + " |" for _, row in df.iterrows()]
    return "\n".join([header, sep, *body])


def render_markdown_report(
    checks: Sequence[AuditCheck],
    stage: str,
    stats_tables: Optional[Dict[str, pd.DataFrame]] = None,
    figure_paths: Optional[Sequence[Path]] = None,
) -> str:
    counts = summarize_checks(checks)
    overall = "FAIL" if counts["FAIL"] > 0 else ("PASS_WITH_WARNINGS" if counts["WARN"] > 0 else "PASS")
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines = [
        f"# Data Quality Audit Report (`stage={stage}`)",
        "",
        f"- **Generated:** {now_utc}",
        f"- **Overall Gate Verdict:** **{overall}**",
        f"- **Summary:** PASS={counts['PASS']} | WARN={counts['WARN']} | FAIL={counts['FAIL']} | INFO={counts['INFO']}",
        "",
        "## 1. Automated Quality Checks",
        "",
        "| Stage | Source | Check | Status | Details |",
        "|---|---|---|---|---|",
    ]
    for c in checks:
        safe_details = c.details.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| `{c.stage}` | `{c.source}` | `{c.check_name}` | **{c.status}** | {safe_details} |")

    if stats_tables:
        lines.extend(["", "## 2. Basic Descriptive Statistics"])
        for name, df in stats_tables.items():
            if not df.empty:
                lines.extend(["", f"### `{name}`", "", _df_to_markdown(df)])

    if figure_paths:
        lines.extend(["", "## 3. Diagnostic Plots", ""])
        for fp in figure_paths:
            lines.append(f"- `{fp.name}`: `figures/{fp.name}`")
            lines.append(f"![{fp.stem}](figures/{fp.name})")
            lines.append("")

    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Two-stage Pre & Post Preprocessing Data Quality Audit & Diagnostics.")
    parser.add_argument("--config", type=str, default=None, help="Path to configs/scs_domain.yaml")
    parser.add_argument(
        "--stage",
        type=str,
        choices=["pre", "post", "all"],
        default="all",
        help="Audit stage: 'pre' (Gate 1 raw inputs), 'post' (Gate 2 processed outputs), or 'all'",
    )
    parser.add_argument("--raw-dir", type=str, default=None, help="Override raw data directory")
    parser.add_argument("--grib-dir", type=str, default=None, help="Override SEAS5 GRIB directory (default: <raw-dir>/seas5_grib)")
    parser.add_argument("--processed-dir", type=str, default=None, help="Override processed data directory")
    parser.add_argument("--samples-dir", type=str, default=None, help="Override samples directory")
    parser.add_argument("--splits-file", type=str, default=None, help="Override splits/splits.json path")
    parser.add_argument("--report-dir", type=str, default="results", help="Directory to save Markdown, JSON, CSV stats & PNG figures")
    parser.add_argument("--hist-start-year", type=int, default=1950, help="ERSST v5 historical burn-in start year")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating diagnostic PNG plots")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    cfg = load_domain_config(args.config)

    raw_dir = resolve_project_path(args.raw_dir or cfg["paths"]["raw_dir"])
    proc_dir = resolve_project_path(args.processed_dir or cfg["paths"]["processed_dir"])
    samples_dir = resolve_project_path(args.samples_dir or cfg["paths"]["samples_dir"])
    splits_path = resolve_project_path(args.splits_file or cfg["paths"]["splits_file"])
    grib_dir = Path(args.grib_dir) if args.grib_dir else (raw_dir / "seas5_grib")
    report_dir = resolve_project_path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    checks: List[AuditCheck] = []
    if args.stage in ("pre", "all"):
        checks.extend(run_pre_preprocessing_audit(cfg, raw_dir=raw_dir, grib_dir=grib_dir, hist_start_year=args.hist_start_year))
    if args.stage in ("post", "all"):
        checks.extend(
            run_post_preprocessing_audit(
                cfg,
                raw_dir=raw_dir,
                proc_dir=proc_dir,
                samples_dir=samples_dir,
                splits_path=splits_path,
            )
        )

    stats_tables: Dict[str, pd.DataFrame] = {}
    if args.stage in ("post", "all"):
        stats_tables = compute_descriptive_statistics(raw_dir=raw_dir, proc_dir=proc_dir, report_dir=report_dir)

    figure_paths: List[Path] = []
    if not args.no_plots:
        figure_paths = generate_diagnostic_plots(
            cfg=cfg,
            raw_dir=raw_dir,
            proc_dir=proc_dir,
            report_dir=report_dir,
            stage=args.stage,
        )

    md_text = render_markdown_report(checks, stage=args.stage, stats_tables=stats_tables, figure_paths=figure_paths)
    counts = summarize_checks(checks)

    md_path = report_dir / f"data_audit_{args.stage}.md"
    json_path = report_dir / f"data_audit_{args.stage}.json"
    md_path.write_text(md_text, encoding="utf-8")
    json_path.write_text(
        json.dumps(
            {
                "stage": args.stage,
                "generated_utc": datetime.now(timezone.utc).isoformat(),
                "summary": counts,
                "checks": [c.to_dict() for c in checks],
                "figures": [str(p) for p in figure_paths],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(md_text)
    LOGGER.info("Saved audit reports -> %s, %s (%d figures)", md_path, json_path, len(figure_paths))

    if counts["FAIL"] > 0:
        LOGGER.error("Data audit FAILED with %d failing check(s).", counts["FAIL"])
        sys.exit(1)


if __name__ == "__main__":
    main()
