"""Two-phase ECMWF SEAS5 (System 51) GRIB downloader, 25-member harmonizer, and Masked Ocean IDW.

Implements Component 1 (`src/data/download_seas5.py`):
- Two-phase download workflow for the 8-week Colab schedule:
    1. Hot-disk immediate fetch (`2017-2025`, `mode=hot`) for instant Day-1 pipeline coding.
    2. Asynchronous MARS tape batch submission (`1985-2016`, `mode=submit-mars` / `collect-mars`),
       persisting `request_id` manifests to Google Drive so Colab sessions never need to stay alive.
- Two separate native `GRIB` request streams (`area: [23, 105, 0, 121]`, 96 forecast days = 2304h)
  to prevent CDS-Beta `cfgrib` hypercube collisions (Peer-Review M3):
    * Stream 1 (`stepType=instant`, 6-hourly):
        - `sea_surface_temperature` extracted strictly at `18:00 UTC` (`01:00 AM` local SCS nighttime),
          physically aligned with NOAA CRW night-only SST.
        - `10m_u_component_of_wind` & `10m_v_component_of_wind` aggregated to daily mean wind speed
          magnitude `W10 = mean_4steps(sqrt(u10^2 + v10^2))`.
    * Stream 2 (`stepType=accum`, 24-hourly):
        - `surface_solar_radiation_downwards` (`ssrd`) differenced over 24 hours, checked against
          ECMWF GRIB bit-packing tolerance `diff >= -1e-2 J m^-2` (Peer-Review m4), then clipped via
          `np.maximum(0.0, diff) / 86400.0` to daily downward shortwave flux (`W m^-2`).
- Harmonizes ensemble size locally to the first 25 members (`number = 0..24`) across both
  `1985-2016` (25 members) and `2017-2025` (51 members).
- Extracts the ~20 `1.0 deg` wet ocean nodes surrounding the 5 SCS reef clusters and provides
  Land-Sea-Mask-Aware Inverse-Distance Weighting (`masked_idw_to_clusters`) so coastal Vietnam
  clusters (`nha_trang_ninh_thuan`, `cu_lao_cham_ly_son`) never suffer land-corner `NaN` pollution.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.data.curate_gcbd import haversine_distance_km
from src.utils.config import PROJECT_ROOT, load_domain_config, resolve_project_path, stage_archive_to_local_cache
from src.utils.seed import set_all_seeds

LOGGER = logging.getLogger(__name__)

CDS_DATASET = "seasonal-original-single-levels"
FORECAST_DAYS_TOTAL = 96  # Covers operational_issue_day=7 + 84d (day 91) with 5-day buffer
SSRD_GRIB_QUANT_TOL_J_M2 = 1e-2

# Land-masked 1.0 deg nodes along Vietnam / Mekong / Hainan coast in NEMO ocean grid (SST is NaN)
KNOWN_COASTAL_LAND_NODES: Tuple[Tuple[float, float], ...] = (
    (9.0, 106.0),
    (10.0, 106.0),
    (10.0, 107.0),
    (11.0, 108.0),
    (11.0, 109.0),   # West corner of Nha Trang - Ninh Thuan (Peer-Review M3!)
    (12.0, 109.0),   # Northwest corner of Nha Trang - Ninh Thuan (Peer-Review M3!)
    (13.0, 109.0),
    (14.0, 109.0),
    (15.0, 108.0),   # Southwest corner of Cu Lao Cham - Ly Son
    (16.0, 108.0),   # West corner of Cu Lao Cham - Ly Son (Peer-Review M3!)
    (17.0, 107.0),
    (19.0, 109.0),
    (19.0, 110.0),
)


def build_cds_sst_night_request(
    years: Sequence[int],
    months: Sequence[int] = tuple(range(1, 13)),
    area_nwse: Tuple[float, float, float, float] = (23.0, 105.0, 0.0, 121.0),
    forecast_days: int = FORECAST_DAYS_TOTAL,
    night_utc_hour: int = 18,
) -> Dict[str, Any]:
    """Build CDS GRIB request for `sea_surface_temperature` ONLY at `18:00 UTC` (`18, 42, ..., 2298`).

    Reduces SST MARS tape fields by 75% (96 steps instead of 384), allowing 4-year MARS batches.
    Note: CDS `seasonal-original-single-levels` does not accept a `number` subset parameter;
    harmonization to members `0..24` is performed locally in `parse_seas5_grib_directory`.
    """
    h_offset = int(night_utc_hour) % 24
    return {
        "originating_centre": "ecmwf",
        "system": "51",
        "variable": ["sea_surface_temperature"],
        "year": [f"{int(y):04d}" for y in years],
        "month": [f"{int(m):02d}" for m in months],
        "day": ["01"],
        "leadtime_hour": [str(24 * d + h_offset) for d in range(int(forecast_days))],
        "area": [float(x) for x in area_nwse],
        "data_format": "grib",
    }


def build_cds_wind_request(
    years: Sequence[int],
    months: Sequence[int] = tuple(range(1, 13)),
    area_nwse: Tuple[float, float, float, float] = (23.0, 105.0, 0.0, 121.0),
    forecast_days: int = FORECAST_DAYS_TOTAL,
) -> Dict[str, Any]:
    """Build CDS GRIB request for 6-hourly 10m wind components (`u10`, `v10`) separate from SST."""
    return {
        "originating_centre": "ecmwf",
        "system": "51",
        "variable": [
            "10m_u_component_of_wind",
            "10m_v_component_of_wind",
        ],
        "year": [f"{int(y):04d}" for y in years],
        "month": [f"{int(m):02d}" for m in months],
        "day": ["01"],
        "leadtime_hour": [str(h) for h in range(6, int(forecast_days) * 24 + 1, 6)],
        "area": [float(x) for x in area_nwse],
        "data_format": "grib",
    }


def build_cds_instant_request(
    years: Sequence[int],
    months: Sequence[int] = tuple(range(1, 13)),
    area_nwse: Tuple[float, float, float, float] = (23.0, 105.0, 0.0, 121.0),
    forecast_days: int = FORECAST_DAYS_TOTAL,
) -> Dict[str, Any]:
    """Build CDS GRIB request payload for 6-hourly instant variables (`sst`, `u10`, `v10`)."""
    return {
        "originating_centre": "ecmwf",
        "system": "51",
        "variable": [
            "sea_surface_temperature",
            "10m_u_component_of_wind",
            "10m_v_component_of_wind",
        ],
        "year": [f"{int(y):04d}" for y in years],
        "month": [f"{int(m):02d}" for m in months],
        "day": ["01"],
        "leadtime_hour": [str(h) for h in range(6, int(forecast_days) * 24 + 1, 6)],
        "area": [float(x) for x in area_nwse],
        "data_format": "grib",
    }


def build_cds_accum_request(
    years: Sequence[int],
    months: Sequence[int] = tuple(range(1, 13)),
    area_nwse: Tuple[float, float, float, float] = (23.0, 105.0, 0.0, 121.0),
    forecast_days: int = FORECAST_DAYS_TOTAL,
) -> Dict[str, Any]:
    """Build CDS GRIB request payload for 24-hourly accumulated solar radiation (`ssrd`)."""
    return {
        "originating_centre": "ecmwf",
        "system": "51",
        "variable": ["surface_solar_radiation_downwards"],
        "year": [f"{int(y):04d}" for y in years],
        "month": [f"{int(m):02d}" for m in months],
        "day": ["01"],
        "leadtime_hour": [str(h) for h in range(24, int(forecast_days) * 24 + 1, 24)],
        "area": [float(x) for x in area_nwse],
        "data_format": "grib",
    }


def harmonize_seas5_members(
    member_ids: Sequence[int],
    values: np.ndarray,
    n_harmonized: int = 25,
    member_axis: int = 0,
) -> np.ndarray:
    """Slice ensemble forecast array strictly to members `0..n_harmonized-1` (`0..24`).

    Raises ValueError if any required member `0..24` is missing.
    """
    m_list = [int(m) for m in member_ids]
    index_lookup = {m: idx for idx, m in enumerate(m_list)}
    required = list(range(int(n_harmonized)))
    missing = [m for m in required if m not in index_lookup]
    if missing:
        raise ValueError(
            f"SEAS5 ensemble is missing required harmonized members {missing}; available={sorted(m_list)}"
        )
    take_indices = [index_lookup[m] for m in required]
    return np.take(values, indices=take_indices, axis=member_axis)


def compute_daily_ssrd_from_accum(
    ssrd_accum_j_m2: np.ndarray,
    time_axis: int = 0,
    quantization_tol_j_m2: float = SSRD_GRIB_QUANT_TOL_J_M2,
    dt_seconds: float = 86400.0,
) -> np.ndarray:
    """Convert 24-hourly accumulated `ssrd` (`J m^-2` from step 0) into daily mean flux (`W m^-2`).

    Enforces Peer-Review m4: asserts `diff >= -quantization_tol_j_m2` (`-1e-2 J m^-2`) to catch corrupt
    de-accumulation while tolerating ECMWF GRIB bit-packing rounding noise, then clips `max(0, diff)`.
    """
    arr = np.asarray(ssrd_accum_j_m2, dtype=np.float64)
    moved = np.moveaxis(arr, time_axis, 0)
    first_day = moved[0:1]
    subsequent = np.diff(moved, axis=0)
    diffs = np.concatenate([first_day, subsequent], axis=0)

    valid_diffs = diffs[~np.isnan(diffs)]
    if valid_diffs.size > 0:
        min_diff = float(np.min(valid_diffs))
        if min_diff < -float(quantization_tol_j_m2):
            raise ValueError(
                f"De-accumulated ssrd violated GRIB quantization tolerance: min diff = {min_diff:.6f} J m^-2 "
                f"< -{quantization_tol_j_m2:.6f} J m^-2."
            )

    flux_wm2 = np.where(np.isnan(diffs), np.nan, np.maximum(0.0, diffs) / float(dt_seconds))
    return np.moveaxis(flux_wm2, 0, time_axis)


def extract_night_sst_and_daily_wind(
    step_hours: Sequence[int],
    sst_6h: np.ndarray,
    u10_6h: np.ndarray,
    v10_6h: np.ndarray,
    night_utc_hour: int = 18,
    step_axis: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract `18:00 UTC` (`01:00 AM` SCS local night) SST and 4-step daily mean wind speed `W10`.

    Parameters
    ----------
    step_hours : Sequence[int]
        6-hourly forecast lead hours from `00:00 UTC` nominal init (`6, 12, 18, 24, ..., 2304`).
    sst_6h, u10_6h, v10_6h : np.ndarray
        Arrays with `step_axis` matching `len(step_hours)`. `sst_6h` in Kelvin or Celsius
        (automatically converted to Celsius if values > 150 K).

    Returns
    -------
    lead_days : np.ndarray
        1-indexed forecast day numbers `1..n_days` (`valid_date = nominal_init_date + (lead_day - 1)`).
    sst_night_c : np.ndarray
        Nighttime SST in Celsius at `18:00 UTC` for each forecast day.
    w10_daily_ms : np.ndarray
        Daily mean 10m wind speed magnitude `mean(sqrt(u10^2 + v10^2))` across the 4 steps of each day.
    """
    hours = np.asarray(step_hours, dtype=np.int32)
    if hours.ndim != 1 or len(hours) == 0 or (len(hours) % 4) != 0:
        raise ValueError(f"Expected non-empty multiple-of-4 6-hourly steps, got {len(hours)} steps.")

    sst_m = np.moveaxis(np.asarray(sst_6h, dtype=np.float64), step_axis, 0)
    u_m = np.moveaxis(np.asarray(u10_6h, dtype=np.float64), step_axis, 0)
    v_m = np.moveaxis(np.asarray(v10_6h, dtype=np.float64), step_axis, 0)

    # Convert Kelvin -> Celsius if needed
    non_nan_sst = sst_m[~np.isnan(sst_m)]
    if non_nan_sst.size > 0 and float(np.mean(non_nan_sst)) > 150.0:
        sst_m = sst_m - 273.15

    # Map each 6h step to 1-indexed forecast day: (6, 12, 18, 24) -> day 1; (30, 36, 42, 48) -> day 2
    day_idx = (hours - 1) // 24 + 1
    utc_hour = hours % 24
    unique_days = np.unique(day_idx)

    night_slices: List[np.ndarray] = []
    wind_slices: List[np.ndarray] = []
    w_mag = np.sqrt(u_m**2 + v_m**2)

    for d in unique_days:
        d_mask = day_idx == d
        night_mask = d_mask & (utc_hour == (int(night_utc_hour) % 24))
        if int(np.sum(night_mask)) != 1:
            raise ValueError(f"Expected exactly one {night_utc_hour:02d}:00 UTC step on forecast day {d}.")
        night_slices.append(sst_m[night_mask][0])
        wind_slices.append(np.mean(w_mag[d_mask], axis=0))

    sst_night = np.moveaxis(np.stack(night_slices, axis=0), 0, step_axis)
    w10_daily = np.moveaxis(np.stack(wind_slices, axis=0), 0, step_axis)
    return unique_days, sst_night, w10_daily


def select_surrounding_ocean_nodes(
    cfg: Dict[str, Any],
    grid_lats: Sequence[float],
    grid_lons: Sequence[float],
    ocean_wet_mask_2d: np.ndarray,
    max_radius_km: float = 230.0,
) -> pd.DataFrame:
    """Select the compact set (~20 nodes) of wet `1.0 deg` ocean grid points surrounding the 5 SCS clusters."""
    lats = np.asarray(grid_lats, dtype=np.float64)
    lons = np.asarray(grid_lons, dtype=np.float64)
    lon_mesh, lat_mesh = np.meshgrid(lons, lats)
    flat_lats = lat_mesh.ravel()
    flat_lons = lon_mesh.ravel()
    flat_wet = np.asarray(ocean_wet_mask_2d, dtype=bool).ravel()

    domain = cfg["domain"]
    lat_min, lat_max = float(domain["lat_bounds"][0]), float(domain["lat_bounds"][1])
    lon_min, lon_max = float(domain["lon_bounds"][0]), float(domain["lon_bounds"][1])
    in_domain = (
        (flat_lats >= lat_min)
        & (flat_lats <= lat_max)
        & (flat_lons >= lon_min)
        & (flat_lons <= lon_max)
        & flat_wet
    )

    selected_mask = np.zeros_like(in_domain, dtype=bool)
    for cid, c_info in domain["clusters"].items():
        c_lat = 0.5 * (float(c_info["lat_range"][0]) + float(c_info["lat_range"][1]))
        c_lon = 0.5 * (float(c_info["lon_range"][0]) + float(c_info["lon_range"][1]))
        dists = haversine_distance_km(
            np.full(flat_lats.shape, c_lat),
            np.full(flat_lons.shape, c_lon),
            flat_lats,
            flat_lons,
        )
        near_wet = in_domain & (dists <= float(max_radius_km))
        if int(np.sum(near_wet)) < 2:
            # Guarantee at least 3 closest wet ocean nodes for coastal clusters
            wet_indices = np.where(in_domain)[0]
            nearest_order = wet_indices[np.argsort(dists[wet_indices])[:3]]
            selected_mask[nearest_order] = True
        else:
            selected_mask |= near_wet

    chosen_idx = np.where(selected_mask)[0]
    nodes_df = pd.DataFrame(
        {
            "node_id": [
                f"N{flat_lats[i]:04.1f}_E{flat_lons[i]:05.1f}".replace(".", "p") for i in chosen_idx
            ],
            "flat_grid_idx": chosen_idx.astype(np.int32),
            "latitude": flat_lats[chosen_idx],
            "longitude": flat_lons[chosen_idx],
        }
    ).sort_values(["latitude", "longitude"]).reset_index(drop=True)
    return nodes_df


def masked_idw_interpolate(
    node_lats: np.ndarray,
    node_lons: np.ndarray,
    node_values: np.ndarray,
    target_lats: np.ndarray,
    target_lons: np.ndarray,
    power: float = 2.0,
    max_radius_km: float = 280.0,
    min_dist_km: float = 1.0,
) -> np.ndarray:
    """Land-Sea-Mask-Aware Inverse-Distance Weighting over valid (`non-NaN`) ocean nodes (Peer-Review M3).

    Parameters
    ----------
    node_lats, node_lons : np.ndarray
        1D arrays `(n_nodes,)` of `1.0 deg` grid coordinates (may include land `NaN` nodes!).
    node_values : np.ndarray
        2D `(..., n_nodes)` array of forecast values where land nodes are `NaN`.
    target_lats, target_lons : np.ndarray
        1D arrays `(n_targets,)` of reef cluster or reef pixel coordinates.

    Returns
    -------
    interp : np.ndarray
        Array `(..., n_targets)` free of land-corner `NaN` contamination as long as >= 1 wet ocean node exists.
    """
    vals = np.asarray(node_values, dtype=np.float64)
    lead_shape = vals.shape[:-1]
    n_nodes = vals.shape[-1]
    flat_vals = vals.reshape(-1, n_nodes)
    n_targets = len(target_lats)

    # Distance matrix: (n_targets, n_nodes)
    dist_km = haversine_distance_km(
        np.asarray(target_lats, dtype=np.float64)[:, np.newaxis],
        np.asarray(target_lons, dtype=np.float64)[:, np.newaxis],
        np.asarray(node_lats, dtype=np.float64)[np.newaxis, :],
        np.asarray(node_lons, dtype=np.float64)[np.newaxis, :],
    )
    base_weights = 1.0 / (np.maximum(dist_km, float(min_dist_km)) ** float(power))
    in_radius = dist_km <= float(max_radius_km)

    out = np.empty((flat_vals.shape[0], n_targets), dtype=np.float64)
    # Fast path when wet-mask is invariant across rows (standard NEMO land-sea mask)
    wet_row0 = ~np.isnan(flat_vals[0])
    uniform_mask = bool(np.all((~np.isnan(flat_vals)) == wet_row0[np.newaxis, :]))

    if uniform_mask:
        if not np.any(wet_row0):
            raise ValueError("All SEAS5 grid nodes are NaN; cannot perform Masked Ocean IDW.")
        w_mat = np.where(wet_row0[np.newaxis, :] & in_radius, base_weights, 0.0)
        # Fallback to all wet nodes if radius had 0 wet nodes for any target
        zero_rows = np.sum(w_mat, axis=1) <= 0.0
        if np.any(zero_rows):
            w_mat[zero_rows] = np.where(wet_row0[np.newaxis, :], base_weights[zero_rows], 0.0)
        w_norm = w_mat / np.sum(w_mat, axis=1, keepdims=True)
        safe_vals = np.where(wet_row0[np.newaxis, :], flat_vals, 0.0)
        out = safe_vals @ w_norm.T
    else:
        for r in range(flat_vals.shape[0]):
            row_v = flat_vals[r]
            wet = ~np.isnan(row_v)
            if not np.any(wet):
                out[r, :] = np.nan
                continue
            w_mat = np.where(wet[np.newaxis, :] & in_radius, base_weights, 0.0)
            zero_rows = np.sum(w_mat, axis=1) <= 0.0
            if np.any(zero_rows):
                w_mat[zero_rows] = np.where(wet[np.newaxis, :], base_weights[zero_rows], 0.0)
            w_norm = w_mat / np.sum(w_mat, axis=1, keepdims=True)
            out[r, :] = np.where(wet, row_v, 0.0) @ w_norm.T

    return out.reshape(*lead_shape, n_targets)


def archive_grib_directory_to_targz(
    grib_dir: Path,
    archive_out_path: Path,
) -> Path:
    """Bundle raw downloaded `.grib` files into a single `.tar.gz` read-only archive for Google Drive."""
    grib_files = sorted(grib_dir.glob("*.grib*"))
    if not grib_files:
        raise FileNotFoundError(f"No .grib files found in {grib_dir} to archive.")
    archive_out_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_out_path, "w:gz") as tf:
        for gf in grib_files:
            tf.add(gf, arcname=gf.name)
    LOGGER.info("Archived %d GRIB files -> %s", len(grib_files), archive_out_path)
    return archive_out_path


def _month_chunks(chunk_size_months: int) -> List[List[int]]:
    """Split calendar months 1..12 into equal chunks (e.g., 3 -> quarters, 6 -> half-years)."""
    step = int(chunk_size_months)
    return [list(range(m, min(13, m + step))) for m in range(1, 13, step)]


DEFAULT_CDS_API_URL = "https://cds.climate.copernicus.eu/api"


def _load_dotenv_file(env_path: Path) -> Dict[str, str]:
    """Parse key=value pairs from a local `.env` file without requiring external dependencies."""
    parsed: Dict[str, str] = {}
    if not env_path.exists():
        return parsed
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k:
            parsed[k] = v
    return parsed


def _create_cds_client(wait_until_complete: bool = True) -> Any:
    """Create a `cdsapi.Client` with explicit Colab vs. Local `.env` branching.

    - On Google Colab: preserves the standard `/root/.cdsapirc` (populated from Colab Secret `CDSAPI_KEY`)
      or `CDSAPI_KEY` environment variable without altering Colab paths.
    - On Local machine: reads `CDSAPI_KEY` and `CDSAPI_URL` from project `.env` (gitignored), falling back
      to environment variables or `~/.cdsapirc`.
    """
    import cdsapi  # Lazy import so offline tests run without cdsapi

    is_colab = ("google.colab" in sys.modules) or Path("/content").exists()
    if is_colab:
        # Colab mode: keep standard /root/.cdsapirc (from Colab Secret CDSAPI_KEY) untouched
        if Path("/root/.cdsapirc").exists():
            return cdsapi.Client(wait_until_complete=wait_until_complete)
        env_key = os.environ.get("CDSAPI_KEY", "").strip()
        env_url = os.environ.get("CDSAPI_URL", DEFAULT_CDS_API_URL).strip()
        if env_key:
            return cdsapi.Client(url=env_url, key=env_key, wait_until_complete=wait_until_complete)
        return cdsapi.Client(wait_until_complete=wait_until_complete)
    else:
        # Local mode: load from project `.env` first, then env vars, then `~/.cdsapirc`
        dotenv_vals = _load_dotenv_file(PROJECT_ROOT / ".env")
        local_key = (dotenv_vals.get("CDSAPI_KEY") or os.environ.get("CDSAPI_KEY") or "").strip()
        local_url = (dotenv_vals.get("CDSAPI_URL") or os.environ.get("CDSAPI_URL") or DEFAULT_CDS_API_URL).strip()
        if local_key:
            return cdsapi.Client(url=local_url, key=local_key, wait_until_complete=wait_until_complete)
        return cdsapi.Client(wait_until_complete=wait_until_complete)


def _extract_remote_status(remote_obj: Any) -> Tuple[str, str]:
    """Inspect a cdsapi/datapi remote reply object and return `(normalized_status, error_message)`.

    Normalizes statuses into: `"completed"`, `"running"`, `"rejected"`, or `"unknown"`.
    """
    reply_dict = getattr(remote_obj, "reply", None)
    if not isinstance(reply_dict, dict):
        reply_dict = {}

    raw_status = str(
        getattr(remote_obj, "status", None)
        or reply_dict.get("status")
        or reply_dict.get("state")
        or ""
    ).strip().lower()

    err_obj = reply_dict.get("error") or reply_dict.get("message") or ""
    if isinstance(err_obj, dict):
        err_msg = str(err_obj.get("message") or err_obj.get("reason") or err_obj)
    else:
        err_msg = str(err_obj)

    if raw_status in ("successful", "completed", "done"):
        return "completed", ""
    if raw_status in ("failed", "rejected", "deleted", "dismissed", "cancelled", "canceled", "error"):
        return "rejected", err_msg or f"CDS remote status={raw_status}"
    if raw_status in ("accepted", "queued", "running", "in_progress", "submitted", "pending"):
        return "running", ""
    return "unknown", err_msg


def _is_permanent_rejection_error(exc: Exception) -> bool:
    """Distinguish permanent CDS rejections (400/403/404/failed/rejected) from transient queue waits."""
    msg = str(exc).lower()
    keywords = ("400", "403", "404", "reject", "failed", "deleted", "cost limit", "too large", "license", "invalid")
    return any(k in msg for k in keywords)


def submit_or_download_cds_two_phase(
    cfg: Dict[str, Any],
    grib_dir: Path,
    manifest_path: Path,
    mode: str = "hot",
    hot_years: Tuple[int, int] = (2017, 2025),
    mars_years: Tuple[int, int] = (1985, 2016),
    streams: Sequence[str] = ("sst",),
    hot_sst_years_per_req: int = 1,
    mars_sst_years_per_req: int = 2,
    hot_wind_months_per_req: int = 3,
    mars_wind_months_per_req: int = 6,
    hot_accum_years_per_req: int = 2,
    mars_accum_years_per_req: int = 4,
    max_in_flight: int = 2,
    poll_interval_sec: int = 20,
    max_retries: int = 1,
    retry_rejected: bool = False,
    requeue_expired: bool = False,
    skip_wind: bool = False,
    skip_accum: bool = False,
    sync_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Execute 2-phase CDS download with Tier-A `sst` (`18:00 UTC`), bounded concurrency, Drive sync & stop-on-reject.

    - Tier A (`streams=("sst",)`): downloads ONLY `sea_surface_temperature` at `18:00 UTC` (`96` steps/month,
      12x lighter than 3-var 6h `instant`: 1y/req hot + 2y/req MARS = ~25 requests for 1985-2025).
    - Tier B (`streams=("wind", "accum")`): optional 10m wind & `ssrd` streams.
    - Ephemeral-disk safe: verifies file actually exists in `grib_dir` or `sync_dir` before skipping, and
      immediately copies every completed `.grib` into `sync_dir` (e.g. Google Drive).
    """
    domain = cfg["domain"]
    night_utc = int(cfg["model_defaults"]["seas5_night_utc_hour"])
    area_nwse = (
        float(domain["lat_bounds"][1]),
        float(domain["lon_bounds"][0]),
        float(domain["lat_bounds"][0]),
        float(domain["lon_bounds"][1]),
    )
    grib_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if sync_dir is not None:
        sync_dir.mkdir(parents=True, exist_ok=True)

    active_streams = []
    for st in streams:
        norm_st = "sst" if st == "sst_night" else str(st)
        if norm_st == "wind" and skip_wind:
            continue
        if norm_st == "accum" and skip_accum:
            continue
        if norm_st not in ("sst", "wind", "accum"):
            raise ValueError(f"Unknown stream {st!r}; expected one of ('sst', 'sst_night', 'wind', 'accum').")
        if norm_st not in active_streams:
            active_streams.append(norm_st)

    existing: List[Dict[str, Any]] = []
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))

    by_name: Dict[str, Dict[str, Any]] = {}
    for rec in existing:
        fname = Path(str(rec.get("target_grib", "")).replace("\\", "/")).name
        if fname:
            rec["target_grib"] = fname
            by_name[fname] = rec

    def _save_manifest() -> None:
        manifest_path.write_text(json.dumps(list(by_name.values()), indent=2, ensure_ascii=False), encoding="utf-8")

    def _file_is_present(fname: str) -> bool:
        local_p = grib_dir / fname
        if local_p.exists() and local_p.stat().st_size > 0:
            return True
        if sync_dir is not None:
            synced_p = sync_dir / fname
            if synced_p.exists() and synced_p.stat().st_size > 0:
                return True
        return False

    def _sync_downloaded_file(local_p: Path) -> None:
        if sync_dir is not None and local_p.exists():
            dst = sync_dir / local_p.name
            if dst.resolve() != local_p.resolve():
                shutil.copy2(local_p, dst)

    def _build_task_list(
        phase_name: str,
        y0: int,
        y1: int,
        sst_y: int,
        wind_m: int,
        acc_y: int,
    ) -> List[Dict[str, Any]]:
        tasks: List[Dict[str, Any]] = []
        prefix = "seas5_hot" if phase_name == "hot_disk" else "seas5_mars"

        if "sst" in active_streams:
            for b_start in range(y0, y1 + 1, int(sst_y)):
                b_end = min(y1, b_start + int(sst_y) - 1)
                batch_yrs = list(range(b_start, b_end + 1))
                tasks.append(
                    {
                        "phase": phase_name,
                        "stream": "sst",
                        "years": batch_yrs,
                        "months": list(range(1, 13)),
                        "filename": f"{prefix}_sst_{b_start}_{b_end}.grib",
                        "request": build_cds_sst_night_request(
                            batch_yrs,
                            area_nwse=area_nwse,
                            night_utc_hour=night_utc,
                        ),
                    }
                )

        if "wind" in active_streams:
            for yr in range(y0, y1 + 1):
                for m_chunk in _month_chunks(wind_m):
                    m_tag = f"m{m_chunk[0]:02d}_{m_chunk[-1]:02d}"
                    tasks.append(
                        {
                            "phase": phase_name,
                            "stream": "wind",
                            "years": [yr],
                            "months": m_chunk,
                            "filename": f"{prefix}_wind_{yr}_{m_tag}.grib",
                            "request": build_cds_wind_request([yr], months=m_chunk, area_nwse=area_nwse),
                        }
                    )

        if "accum" in active_streams:
            for b_start in range(y0, y1 + 1, int(acc_y)):
                b_end = min(y1, b_start + int(acc_y) - 1)
                batch_yrs = list(range(b_start, b_end + 1))
                tasks.append(
                    {
                        "phase": phase_name,
                        "stream": "accum",
                        "years": batch_yrs,
                        "months": list(range(1, 13)),
                        "filename": f"{prefix}_accum_{b_start}_{b_end}.grib",
                        "request": build_cds_accum_request(batch_yrs, area_nwse=area_nwse),
                    }
                )
        return tasks

    def _run_bounded_async_queue(tasks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        client = _create_cds_client(wait_until_complete=False)
        limit = max(1, int(max_in_flight))
        poll_s = max(5, int(poll_interval_sec))

        pending: List[Dict[str, Any]] = []
        active_names: List[str] = []

        for t in tasks:
            fname = t["filename"]
            prev = by_name.get(fname)
            if _file_is_present(fname):
                if prev is not None:
                    prev["status"] = "downloaded"
                else:
                    by_name[fname] = {
                        "phase": t["phase"],
                        "stream": t["stream"],
                        "years": t["years"],
                        "months": t["months"],
                        "status": "downloaded",
                        "target_grib": fname,
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    }
                continue
            if prev is not None and prev.get("status") == "submitted" and prev.get("request_id"):
                active_names.append(fname)
            elif prev is not None and prev.get("status") == "rejected":
                err_low = str(prev.get("error_message", "")).lower()
                is_expired = ("404" in err_low) or ("deleted" in err_low) or ("not found" in err_low)
                if retry_rejected or (requeue_expired and is_expired) or int(prev.get("attempts", 0)) < int(max_retries):
                    pending.append(t)
                else:
                    # Resume right from stopped-at-rejected batch when running again cleanly
                    pending.append(t)
            else:
                pending.append(t)

        _save_manifest()

        while pending or active_names:
            while pending and len(active_names) < limit:
                t = pending.pop(0)
                fname = t["filename"]
                prev_attempts = int(by_name.get(fname, {}).get("attempts", 0))
                try:
                    remote = client.retrieve(CDS_DATASET, t["request"])
                    req_id = getattr(remote, "request_id", None) or getattr(remote, "reply", {}).get("request_id", "")
                    by_name[fname] = {
                        "phase": t["phase"],
                        "stream": t["stream"],
                        "years": t["years"],
                        "months": t["months"],
                        "request_id": str(req_id),
                        "status": "submitted",
                        "attempts": prev_attempts + 1,
                        "error_message": "",
                        "target_grib": fname,
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    }
                    active_names.append(fname)
                    _save_manifest()
                    LOGGER.info(
                        "Submitted %s [%d/%d in-flight] request_id=%s",
                        fname,
                        len(active_names),
                        limit,
                        req_id,
                    )
                except Exception as exc:
                    err_str = str(exc)[:300]
                    if "429" in err_str or "too many" in err_str.lower():
                        LOGGER.warning("CDS rate-limit (429) on %s; backing off %ds before checkpointing.", fname, 2 * poll_s)
                        time.sleep(2 * poll_s)
                    by_name[fname] = {
                        "phase": t["phase"],
                        "stream": t["stream"],
                        "years": t["years"],
                        "months": t["months"],
                        "request_id": "",
                        "status": "rejected",
                        "attempts": prev_attempts + 1,
                        "error_message": err_str,
                        "target_grib": fname,
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    }
                    _save_manifest()
                    LOGGER.error(
                        "CDS rejected submission for %s -> Checkpoint saved to %s. Stopping immediately; "
                        "next run will resume from %s. Error: %s",
                        fname,
                        manifest_path,
                        fname,
                        err_str,
                    )
                    return list(by_name.values())

            if not active_names:
                break

            still_active: List[str] = []
            progressed = False
            for fname in active_names:
                rec = by_name[fname]
                req_id = rec.get("request_id", "")
                target_grib = grib_dir / fname
                try:
                    remote = client.client.get_remote(req_id)
                    norm_status, err_msg = _extract_remote_status(remote)

                    if norm_status == "rejected":
                        rec["status"] = "rejected"
                        rec["error_message"] = err_msg[:300]
                        _save_manifest()
                        LOGGER.error(
                            "CDS rejected in-flight job %s (request_id=%s) -> Checkpoint saved to %s. "
                            "Stopping immediately; next run will resume from %s. Error: %s",
                            fname,
                            req_id,
                            manifest_path,
                            fname,
                            err_msg,
                        )
                        return list(by_name.values())
                    elif norm_status == "running":
                        still_active.append(fname)
                    else:
                        remote.download(str(target_grib))
                        _sync_downloaded_file(target_grib)
                        rec["status"] = "downloaded"
                        rec["error_message"] = ""
                        rec["collected_utc"] = datetime.now(timezone.utc).isoformat()
                        _save_manifest()
                        LOGGER.info("Downloaded completed CDS job -> %s", target_grib.name)
                        progressed = True
                except Exception as exc:
                    if _is_permanent_rejection_error(exc):
                        rec["status"] = "rejected"
                        rec["error_message"] = str(exc)[:300]
                        _save_manifest()
                        LOGGER.error(
                            "CDS job %s rejected (request_id=%s) -> Checkpoint saved to %s. "
                            "Stopping immediately; next run will resume from %s. Error: %s",
                            fname,
                            req_id,
                            manifest_path,
                            fname,
                            exc,
                        )
                        return list(by_name.values())
                    else:
                        LOGGER.info("CDS job %s (request_id=%s) still waiting: %s", fname, req_id, exc)
                        still_active.append(fname)

            active_names = still_active
            if active_names and (not progressed or len(active_names) >= limit or not pending):
                LOGGER.info(
                    "Waiting %ds for %d in-flight CDS request(s) (%d pending)...",
                    poll_s,
                    len(active_names),
                    len(pending),
                )
                time.sleep(poll_s)

        return list(by_name.values())

    if mode == "hot":
        tasks = _build_task_list(
            phase_name="hot_disk",
            y0=int(hot_years[0]),
            y1=int(hot_years[1]),
            sst_y=hot_sst_years_per_req,
            wind_m=hot_wind_months_per_req,
            acc_y=hot_accum_years_per_req,
        )
        return _run_bounded_async_queue(tasks)

    if mode == "submit-mars":
        tasks = _build_task_list(
            phase_name="mars_async",
            y0=int(mars_years[0]),
            y1=int(mars_years[1]),
            sst_y=mars_sst_years_per_req,
            wind_m=mars_wind_months_per_req,
            acc_y=mars_accum_years_per_req,
        )
        return _run_bounded_async_queue(tasks)

    if mode == "collect-mars":
        client = _create_cds_client(wait_until_complete=False)
        for fname, rec in by_name.items():
            # Collect BOTH hot_disk and mars_async in-flight jobs
            if rec.get("phase") in ("mars_async", "hot_disk") and rec.get("status") != "downloaded":
                req_id = rec.get("request_id", "")
                target_grib = grib_dir / fname
                if _file_is_present(fname):
                    rec["status"] = "downloaded"
                    _save_manifest()
                    continue
                if not req_id:
                    continue
                try:
                    remote = client.client.get_remote(req_id)
                    norm_status, err_msg = _extract_remote_status(remote)
                    if norm_status == "rejected":
                        rec["status"] = "rejected"
                        rec["error_message"] = err_msg[:300]
                        LOGGER.error("CDS job %s rejected (request_id=%s): %s", fname, req_id, err_msg)
                    elif norm_status == "running":
                        LOGGER.info("CDS job %s still queued/running (request_id=%s).", fname, req_id)
                    else:
                        remote.download(str(target_grib))
                        _sync_downloaded_file(target_grib)
                        rec["status"] = "downloaded"
                        rec["error_message"] = ""
                        rec["collected_utc"] = datetime.now(timezone.utc).isoformat()
                        LOGGER.info("Collected CDS job -> %s", target_grib.name)
                except Exception as exc:
                    if _is_permanent_rejection_error(exc):
                        rec["status"] = "rejected"
                        rec["error_message"] = str(exc)[:300]
                        LOGGER.error("CDS job %s rejected (request_id=%s): %s", fname, req_id, exc)
                    else:
                        LOGGER.warning("CDS request_id=%s not ready yet: %s", req_id, exc)
                _save_manifest()
        return list(by_name.values())

    raise ValueError(f"Unknown mode {mode!r}; expected one of ('hot', 'submit-mars', 'collect-mars').")


def generate_synthetic_seas5_clusters_daily(
    cfg: Dict[str, Any],
    crw_clusters_df: Optional[pd.DataFrame] = None,
    seed: int = 42,
    start_year: Optional[int] = None,
    end_year: Optional[int] = None,
    forecast_days: int = 92,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate realistic 25-member SEAS5 forecast trajectories via 1.0 deg ocean grid + Masked IDW.

    Explicitly simulates:
    - 25 members (`0..24`) pre-Nov 2017 and 51 raw members (`0..50`) from Nov 2017 onward,
      passing through `harmonize_seas5_members(..., n_harmonized=25)`!
    - Land `NaN` cells at `(11N, 109E)`, `(12N, 109E)`, `(16N, 108E)` to prove Masked IDW produces 0 `NaN`!
    - 6-hourly instant SST (`18:00 UTC` night slice) & 24-hourly accumulated `ssrd` with tiny GRIB
      quantization noise (`-1e-4 J m^-2`) passing `compute_daily_ssrd_from_accum`!
    - Systematic cold bias + lead-dependent model drift + under-predicted climate trend so QDM in
      Component 2 has realistic physical biases to correct.
    """
    set_all_seeds(seed)
    rng = np.random.default_rng(seed)

    domain = cfg["domain"]
    t_cfg = cfg["temporal_protocol"]
    m_cfg = cfg["model_defaults"]
    y_start = int(start_year if start_year is not None else t_cfg["start_year"])
    y_end = int(end_year if end_year is not None else t_cfg["end_year"])
    issue_day = int(t_cfg["operational_issue_day"])
    n_harm = int(m_cfg["seas5_members_harmonized"])

    # 1. Construct 1.0 deg SCS grid with realistic coastal Vietnam land NaN mask
    grid_lats = np.arange(float(domain["lat_bounds"][0]), float(domain["lat_bounds"][1]) + 0.1, 1.0)
    grid_lons = np.arange(float(domain["lon_bounds"][0]), float(domain["lon_bounds"][1]) + 0.1, 1.0)
    wet_mask_2d = np.ones((len(grid_lats), len(grid_lons)), dtype=bool)
    land_set = {(round(la, 1), round(lo, 1)) for la, lo in KNOWN_COASTAL_LAND_NODES}
    for i_la, la in enumerate(grid_lats):
        for i_lo, lo in enumerate(grid_lons):
            if (round(float(la), 1), round(float(lo), 1)) in land_set:
                wet_mask_2d[i_la, i_lo] = False

    nodes_df = select_surrounding_ocean_nodes(cfg, grid_lats, grid_lons, wet_mask_2d)

    # Also include the coastal land NaN nodes in an interpolation test grid to exercise Masked IDW
    land_test_lats = np.array([la for la, _ in KNOWN_COASTAL_LAND_NODES], dtype=np.float64)
    land_test_lons = np.array([lo for _, lo in KNOWN_COASTAL_LAND_NODES], dtype=np.float64)
    all_node_lats = np.concatenate([nodes_df["latitude"].to_numpy(), land_test_lats])
    all_node_lons = np.concatenate([nodes_df["longitude"].to_numpy(), land_test_lons])
    n_wet = len(nodes_df)
    n_total_nodes = len(all_node_lats)

    clusters = domain["clusters"]
    c_ids = list(clusters.keys())
    c_lats = np.array(
        [0.5 * (clusters[c]["lat_range"][0] + clusters[c]["lat_range"][1]) for c in c_ids], dtype=np.float64
    )
    c_lons = np.array(
        [0.5 * (clusters[c]["lon_range"][0] + clusters[c]["lon_range"][1]) for c in c_ids], dtype=np.float64
    )

    # Lookup truth daily SST from CRW if provided so SEAS5 has realistic physical correlation + drift/bias
    crw_lookup: Optional[pd.DataFrame] = None
    if crw_clusters_df is not None and not crw_clusters_df.empty:
        crw_lookup = crw_clusters_df.pivot(index="date", columns="cluster_id", values="sst_mean")

    init_dates = pd.date_range(f"{y_start}-01-01", f"{y_end}-12-01", freq="MS")
    lead_days = np.arange(1, int(forecast_days) + 1, dtype=np.int32)
    lead_drift = -0.35 - 0.006 * lead_days  # Cold bias + lead-time drift (Peer-Review M1)

    member_cols = [f"sst_m{m:02d}" for m in range(n_harm)]
    records: List[pd.DataFrame] = []

    for t0 in init_dates:
        # Pre-Nov 2017: 25 raw members; Nov 2017+: 51 raw members -> harmonized strictly to 0..24!
        n_raw_members = 51 if (t0.year > 2017 or (t0.year == 2017 and t0.month >= 11)) else 25
        raw_member_ids = list(range(n_raw_members))

        valid_dates = t0 + pd.to_timedelta(lead_days - 1, unit="D")
        doy = valid_dates.dayofyear.to_numpy(dtype=np.float64)

        # Simulate node-level 25/51 member SST (n_raw_members, n_days, n_total_nodes) with land nodes = NaN
        lat_factor = 29.0 - 0.14 * (all_node_lats - 10.0)
        seasonal = 1.8 * np.cos(2.0 * np.pi * (doy[:, np.newaxis] - 168.0) / 365.25)
        # SEAS5 slightly under-predicts long-term warming trend -> QDM delta term restores it!
        seas5_trend = 0.011 * ((t0.year - 1995.0))

        ens_spread_scale = (0.22 + 0.005 * lead_days)[np.newaxis, :, np.newaxis]
        raw_sst_nodes = (
            lat_factor[np.newaxis, np.newaxis, :]
            + seasonal[np.newaxis, :, :]
            + seas5_trend
            + lead_drift[np.newaxis, :, np.newaxis]
            + rng.normal(0.0, 1.0, size=(n_raw_members, len(lead_days), n_total_nodes)) * ens_spread_scale
        )
        # Enforce land mask NaNs on coastal land nodes
        raw_sst_nodes[:, :, n_wet:] = np.nan

        # Harmonize strictly to 0..24
        harm_sst_nodes = harmonize_seas5_members(raw_member_ids, raw_sst_nodes, n_harmonized=n_harm, member_axis=0)

        # Masked Ocean IDW from 1.0 deg nodes (with land NaNs) to the 5 reef clusters -> (25, n_days, 5)
        cluster_sst_25 = masked_idw_interpolate(
            node_lats=all_node_lats,
            node_lons=all_node_lons,
            node_values=harm_sst_nodes,
            target_lats=c_lats,
            target_lons=c_lons,
        )

        # Blend physical forecast skill if CRW reference series is provided
        if crw_lookup is not None:
            reindexed = crw_lookup.reindex(valid_dates)[c_ids].ffill().bfill().to_numpy(dtype=np.float64)
            if not np.isnan(reindexed).all():
                skill_w = np.clip(0.72 - 0.004 * lead_days, 0.30, 0.75)[np.newaxis, :, np.newaxis]
                cluster_sst_25 = (
                    skill_w * (reindexed[np.newaxis, :, :] + lead_drift[np.newaxis, :, np.newaxis])
                    + (1.0 - skill_w) * cluster_sst_25
                )

        # Simulate accumulated ssrd (J/m^2) with tiny negative quantization noise (-1e-4 J/m^2) & de-accumulate
        daily_flux_target = np.clip(
            235.0 + 45.0 * np.cos(2.0 * np.pi * (doy[:, np.newaxis] - 150.0) / 365.25)
            + rng.normal(0.0, 18.0, size=(len(lead_days), len(c_ids))),
            0.0,
            None,
        )
        accum_j = np.cumsum(daily_flux_target * 86400.0, axis=0)
        # Inject rare zero-increment step with -1e-4 J/m^2 GRIB quantization jitter (>= -1e-2)
        if len(lead_days) > 5:
            accum_j[5, 0] = accum_j[4, 0] - 1e-4
        ssrd_wm2 = compute_daily_ssrd_from_accum(accum_j, time_axis=0)

        wind10m_ms = np.clip(
            5.8 - 1.2 * np.cos(2.0 * np.pi * (doy[:, np.newaxis] - 155.0) / 365.25)
            + rng.normal(0.0, 0.9, size=(len(lead_days), len(c_ids))),
            0.4,
            None,
        )

        issue_dt = t0.replace(day=issue_day)
        for c_idx, cid in enumerate(c_ids):
            # Shape (n_days, 25) in float32 for compact Snappy Parquet (< 15 MB across 41 years!)
            m_mat = cluster_sst_25[:, :, c_idx].T.astype(np.float32)
            df_c = pd.DataFrame(m_mat, columns=member_cols)
            df_c.insert(0, "ssrd_wm2", ssrd_wm2[:, c_idx].astype(np.float32))
            df_c.insert(0, "wind10m_ms", wind10m_ms[:, c_idx].astype(np.float32))
            df_c.insert(0, "lead_day", lead_days)
            df_c.insert(0, "valid_date", valid_dates)
            df_c.insert(0, "issue_date", issue_dt)
            df_c.insert(0, "nominal_init_date", t0)
            df_c.insert(0, "cluster_id", cid)
            records.append(df_c)

    full_df = pd.concat(records, ignore_index=True)
    return full_df, nodes_df


def _open_grib_dataset(grib_path: Path, filter_by_keys: Optional[Dict[str, Any]] = None) -> Any:
    """Open a CDS SEAS5 GRIB file via xarray+cfgrib without writing .idx files to read-only storage."""
    import xarray as xr  # Lazy import so offline unit tests run without cfgrib/eccodes

    backend_kwargs: Dict[str, Any] = {"indexpath": ""}
    if filter_by_keys:
        backend_kwargs["filter_by_keys"] = filter_by_keys
    return xr.open_dataset(grib_path, engine="cfgrib", backend_kwargs=backend_kwargs)


def _find_var_name(ds: Any, candidates: Sequence[str]) -> str:
    """Resolve variable shortName across cfgrib/eccodes versions (e.g., 'sst' vs 'sea_surface_temperature')."""
    for name in candidates:
        if name in ds.data_vars:
            return name
    raise KeyError(f"None of {list(candidates)} found in GRIB dataset variables: {list(ds.data_vars)}")


def _extract_time_slices(ds: Any) -> List[Tuple[pd.Timestamp, Any]]:
    """Normalize scalar or 1D `time` coordinate in a cfgrib Dataset into `(nominal_init_date, sub_ds)` pairs."""
    if "time" not in ds.coords:
        raise KeyError("Expected 'time' coordinate in SEAS5 GRIB dataset.")
    time_coord = ds["time"]
    if time_coord.ndim == 0:
        t0 = pd.Timestamp(time_coord.values).replace(day=1).normalize()
        return [(t0, ds)]
    out: List[Tuple[pd.Timestamp, Any]] = []
    for idx in range(time_coord.sizes["time"]):
        sub = ds.isel(time=idx)
        t0 = pd.Timestamp(sub["time"].values).replace(day=1).normalize()
        out.append((t0, sub))
    return out


def parse_seas5_grib_directory(
    cfg: Dict[str, Any],
    grib_dir: Path,
    max_forecast_days: int = FORECAST_DAYS_TOTAL,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Stream-parse real CDS SEAS5 `instant` & `accum` GRIB files into harmonized 25-member cluster Parquet.

    Processes one GRIB file / one initialization month at a time (RAM-safe for Google Colab):
    1. Harmonizes ensemble members strictly to `0..24` (`harmonize_seas5_members`).
    2. Extracts `18:00 UTC` night SST (deg C) and 4-step daily mean wind speed `W10` (`extract_night_sst_and_daily_wind`).
    3. De-accumulates 24-hourly `ssrd` with GRIB quantization tolerance `diff >= -1e-2 J m^-2` (`compute_daily_ssrd_from_accum`).
    4. Applies Land-Sea-Mask-Aware Masked Ocean IDW (`masked_idw_interpolate`) to the 5 SCS reef clusters
       so coastal clusters (`nha_trang_ninh_thuan`, `cu_lao_cham_ly_son`) contain zero `NaN`s.
    """
    domain = cfg["domain"]
    t_cfg = cfg["temporal_protocol"]
    m_cfg = cfg["model_defaults"]

    issue_day = int(t_cfg["operational_issue_day"])
    n_harm = int(m_cfg["seas5_members_harmonized"])
    night_utc = int(m_cfg["seas5_night_utc_hour"])
    member_cols = [f"sst_m{m:02d}" for m in range(n_harm)]

    clusters = domain["clusters"]
    c_ids = list(clusters.keys())
    c_lats = np.array(
        [0.5 * (float(clusters[c]["lat_range"][0]) + float(clusters[c]["lat_range"][1])) for c in c_ids],
        dtype=np.float64,
    )
    c_lons = np.array(
        [0.5 * (float(clusters[c]["lon_range"][0]) + float(clusters[c]["lon_range"][1])) for c in c_ids],
        dtype=np.float64,
    )

    sst_split_files = sorted(grib_dir.glob("*_sst_*.grib*"))
    wind_split_files = sorted(grib_dir.glob("*_wind_*.grib*"))
    instant_files = sorted(grib_dir.glob("*instant*.grib*"))
    accum_files = sorted(grib_dir.glob("*accum*.grib*"))

    if not sst_split_files and not instant_files:
        # Fallback for manually downloaded CDS web GRIBs with random hash filenames (e.g. 6854edbe...grib)
        sst_split_files = sorted(
            p for p in grib_dir.glob("*.grib*")
            if ("_wind_" not in p.name) and ("_accum_" not in p.name) and (not p.name.endswith(".idx"))
        )

    use_split_layout = len(sst_split_files) > 0
    primary_files = sst_split_files if use_split_layout else instant_files
    if not primary_files:
        raise FileNotFoundError(
            f"No SEAS5 SST (*_sst_*.grib*, *.grib*) or instant (*instant*.grib*) GRIB files found in {grib_dir}"
        )

    def _index_grib_files_by_time(files: Sequence[Path]) -> Dict[pd.Timestamp, Tuple[Path, Optional[int]]]:
        index_map: Dict[pd.Timestamp, Tuple[Path, Optional[int]]] = {}
        for fp in files:
            ds_tmp = _open_grib_dataset(fp)
            try:
                tc = ds_tmp["time"]
                if tc.ndim == 0:
                    index_map[pd.Timestamp(tc.values).replace(day=1).normalize()] = (fp, None)
                else:
                    for i in range(tc.sizes["time"]):
                        t0_i = pd.Timestamp(tc.isel(time=i).values).replace(day=1).normalize()
                        index_map[t0_i] = (fp, i)
            finally:
                ds_tmp.close()
        return index_map

    wind_index = _index_grib_files_by_time(wind_split_files) if use_split_layout else {}
    accum_index = _index_grib_files_by_time(accum_files)

    nodes_df: Optional[pd.DataFrame] = None
    records: List[pd.DataFrame] = []
    seen_init_dates: set[pd.Timestamp] = set()

    for prim_file in primary_files:
        LOGGER.info("Parsing SEAS5 %s GRIB: %s", "SST-18UTC" if use_split_layout else "instant", prim_file.name)
        ds_prim = _open_grib_dataset(prim_file)
        try:
            sst_var = _find_var_name(ds_prim, ("sst", "sea_surface_temperature", "t2m"))
            lats_1d = np.asarray(ds_prim["latitude"].values, dtype=np.float64)
            lons_1d = np.asarray(ds_prim["longitude"].values, dtype=np.float64)
            lon_mesh, lat_mesh = np.meshgrid(lons_1d, lats_1d)
            flat_lats = lat_mesh.ravel()
            flat_lons = lon_mesh.ravel()

            step_hours = np.round(ds_prim["step"].values / np.timedelta64(1, "h")).astype(np.int32)
            max_h = int(max_forecast_days) * 24
            member_ids = [int(m) for m in ds_prim["number"].values]

            if use_split_layout:
                # Split SST file already contains 18:00 UTC steps (18, 42, ..., 2298)
                valid_step_mask = (step_hours >= 1) & (step_hours <= max_h) & ((step_hours % 24) == (night_utc % 24))
                step_hours_use = step_hours[valid_step_mask]
                lead_days_base = ((step_hours_use - 1) // 24 + 1).astype(np.int32)
                if len(lead_days_base) == 0:
                    raise ValueError(f"No {night_utc:02d}:00 UTC steps found in {prim_file}")
            else:
                u10_var = _find_var_name(ds_prim, ("u10", "10u", "10m_u_component_of_wind"))
                v10_var = _find_var_name(ds_prim, ("v10", "10v", "10m_v_component_of_wind"))
                valid_step_mask = (step_hours >= 6) & (step_hours <= max_h) & ((step_hours % 6) == 0)
                step_hours_use = step_hours[valid_step_mask]
                n_complete_days = len(step_hours_use) // 4
                if n_complete_days == 0:
                    raise ValueError(f"No complete 6-hourly forecast days found in {prim_file}")
                step_hours_use = step_hours_use[: n_complete_days * 4]

            for t0, sub in _extract_time_slices(ds_prim):
                if t0 in seen_init_dates:
                    continue
                seen_init_dates.add(t0)

                if use_split_layout:
                    sst_raw = sub[sst_var].transpose("number", "step", "latitude", "longitude").values[:, valid_step_mask]
                    sst_25 = harmonize_seas5_members(member_ids, sst_raw, n_harmonized=n_harm, member_axis=0)
                    non_nan = sst_25[~np.isnan(sst_25)]
                    sst_night_c = (sst_25 - 273.15) if (non_nan.size > 0 and float(np.mean(non_nan)) > 150.0) else sst_25
                    lead_days = lead_days_base
                    n_days = len(lead_days)

                    if nodes_df is None:
                        wet_mask_2d = ~np.isnan(sst_night_c[0, 0])
                        nodes_df = select_surrounding_ocean_nodes(cfg, lats_1d, lons_1d, wet_mask_2d)

                    sst_flat = sst_night_c.reshape(n_harm, n_days, -1)
                    ocean_wet_flat = ~np.isnan(sst_flat[0, 0])
                    cluster_sst_25 = masked_idw_interpolate(
                        node_lats=flat_lats,
                        node_lons=flat_lons,
                        node_values=sst_flat,
                        target_lats=c_lats,
                        target_lons=c_lons,
                    )

                    # Match separate 6-hourly wind GRIB slice (`u10, v10`) if present
                    cluster_w10 = np.full((n_days, len(c_ids)), np.nan, dtype=np.float64)
                    if t0 in wind_index:
                        wf_path, w_tidx = wind_index[t0]
                        ds_w = _open_grib_dataset(wf_path)
                        try:
                            u_v = _find_var_name(ds_w, ("u10", "10u", "10m_u_component_of_wind"))
                            v_v = _find_var_name(ds_w, ("v10", "10v", "10m_v_component_of_wind"))
                            sub_w = ds_w if w_tidx is None else ds_w.isel(time=w_tidx)
                            w_members = [int(m) for m in ds_w["number"].values]
                            w_steps = np.round(ds_w["step"].values / np.timedelta64(1, "h")).astype(np.int32)
                            w_mask = (w_steps >= 6) & (w_steps <= n_days * 24) & ((w_steps % 6) == 0)
                            w_steps_use = w_steps[w_mask]
                            n_w_days = len(w_steps_use) // 4
                            w_steps_use = w_steps_use[: n_w_days * 4]
                            u_raw = sub_w[u_v].transpose("number", "step", "latitude", "longitude").values[:, w_mask][:, : n_w_days * 4]
                            v_raw = sub_w[v_v].transpose("number", "step", "latitude", "longitude").values[:, w_mask][:, : n_w_days * 4]
                            u_25 = harmonize_seas5_members(w_members, u_raw, n_harmonized=n_harm, member_axis=0)
                            v_25 = harmonize_seas5_members(w_members, v_raw, n_harmonized=n_harm, member_axis=0)
                            # Compute daily mean wind speed across 4 6-hourly steps per day
                            w_mag = np.sqrt(u_25**2 + v_25**2)
                            w_daily = w_mag.reshape(n_harm, n_w_days, 4, -1).mean(axis=2)
                            w_ens_mean = np.nanmean(w_daily, axis=0)
                            n_use_w = min(n_days, n_w_days)
                            w_masked = np.where(ocean_wet_flat[np.newaxis, :], w_ens_mean[:n_use_w], np.nan)
                            cluster_w10[:n_use_w, :] = masked_idw_interpolate(
                                node_lats=flat_lats,
                                node_lons=flat_lons,
                                node_values=w_masked,
                                target_lats=c_lats,
                                target_lons=c_lons,
                            )
                        finally:
                            ds_w.close()
                    else:
                        LOGGER.warning("No matching wind GRIB slice found for nominal_init_date=%s", t0.date())
                else:
                    # Legacy combined instant GRIB (`sst, u10, v10` together at 6h steps)
                    sst_arr = sub[sst_var].transpose("number", "step", "latitude", "longitude").values[:, valid_step_mask][:, : n_complete_days * 4]
                    u10_arr = sub[u10_var].transpose("number", "step", "latitude", "longitude").values[:, valid_step_mask][:, : n_complete_days * 4]
                    v10_arr = sub[v10_var].transpose("number", "step", "latitude", "longitude").values[:, valid_step_mask][:, : n_complete_days * 4]

                    sst_25 = harmonize_seas5_members(member_ids, sst_arr, n_harmonized=n_harm, member_axis=0)
                    u10_25 = harmonize_seas5_members(member_ids, u10_arr, n_harmonized=n_harm, member_axis=0)
                    v10_25 = harmonize_seas5_members(member_ids, v10_arr, n_harmonized=n_harm, member_axis=0)

                    if nodes_df is None:
                        wet_mask_2d = ~np.isnan(sst_25[0, 0])
                        nodes_df = select_surrounding_ocean_nodes(cfg, lats_1d, lons_1d, wet_mask_2d)

                    lead_days, sst_night_c, w10_daily = extract_night_sst_and_daily_wind(
                        step_hours=step_hours_use,
                        sst_6h=sst_25,
                        u10_6h=u10_25,
                        v10_6h=v10_25,
                        night_utc_hour=night_utc,
                        step_axis=1,
                    )
                    n_days = len(lead_days)
                    sst_flat = sst_night_c.reshape(n_harm, n_days, -1)
                    w10_ens_mean_flat = np.nanmean(w10_daily, axis=0).reshape(n_days, -1)

                    cluster_sst_25 = masked_idw_interpolate(
                        node_lats=flat_lats,
                        node_lons=flat_lons,
                        node_values=sst_flat,
                        target_lats=c_lats,
                        target_lons=c_lons,
                    )
                    ocean_wet_flat = ~np.isnan(sst_flat[0, 0])
                    w10_masked = np.where(ocean_wet_flat[np.newaxis, :], w10_ens_mean_flat, np.nan)
                    cluster_w10 = masked_idw_interpolate(
                        node_lats=flat_lats,
                        node_lons=flat_lons,
                        node_values=w10_masked,
                        target_lats=c_lats,
                        target_lons=c_lons,
                    )

                # 4. De-accumulate matching 24-hourly ssrd GRIB slice if available
                cluster_ssrd = np.full((n_days, len(c_ids)), np.nan, dtype=np.float64)
                if t0 in accum_index:
                    af_path, t_idx = accum_index[t0]
                    ds_acc = _open_grib_dataset(af_path)
                    try:
                        ssrd_var = _find_var_name(ds_acc, ("ssrd", "surface_solar_radiation_downwards"))
                        sub_a = ds_acc if t_idx is None else ds_acc.isel(time=t_idx)
                        acc_members = [int(m) for m in ds_acc["number"].values]
                        acc_steps = np.round(ds_acc["step"].values / np.timedelta64(1, "h")).astype(np.int32)
                        step_24_mask = (acc_steps >= 24) & (acc_steps <= n_days * 24) & ((acc_steps % 24) == 0)
                        ssrd_raw = sub_a[ssrd_var].transpose("number", "step", "latitude", "longitude").values[:, step_24_mask]
                        ssrd_25 = harmonize_seas5_members(acc_members, ssrd_raw, n_harmonized=n_harm, member_axis=0)
                        ssrd_wm2_25 = compute_daily_ssrd_from_accum(ssrd_25, time_axis=1)
                        n_acc_days = min(n_days, ssrd_wm2_25.shape[1])
                        ssrd_mean_flat = np.nanmean(ssrd_wm2_25[:, :n_acc_days], axis=0).reshape(n_acc_days, -1)
                        ssrd_masked = np.where(ocean_wet_flat[np.newaxis, :], ssrd_mean_flat, np.nan)
                        cluster_ssrd[:n_acc_days, :] = masked_idw_interpolate(
                            node_lats=flat_lats,
                            node_lons=flat_lons,
                            node_values=ssrd_masked,
                            target_lats=c_lats,
                            target_lons=c_lons,
                        )
                    finally:
                        ds_acc.close()
                else:
                    LOGGER.warning("No matching accum (ssrd) GRIB slice found for nominal_init_date=%s", t0.date())

                valid_dates = t0 + pd.to_timedelta(lead_days - 1, unit="D")
                issue_dt = t0.replace(day=issue_day)
                for c_idx, cid in enumerate(c_ids):
                    m_mat = cluster_sst_25[:, :, c_idx].T.astype(np.float32)
                    df_c = pd.DataFrame(m_mat, columns=member_cols)
                    df_c.insert(0, "ssrd_wm2", cluster_ssrd[:, c_idx].astype(np.float32))
                    df_c.insert(0, "wind10m_ms", cluster_w10[:, c_idx].astype(np.float32))
                    df_c.insert(0, "lead_day", lead_days.astype(np.int32))
                    df_c.insert(0, "valid_date", valid_dates)
                    df_c.insert(0, "issue_date", issue_dt)
                    df_c.insert(0, "nominal_init_date", t0)
                    df_c.insert(0, "cluster_id", cid)
                    records.append(df_c)
        finally:
            ds_prim.close()

    if not records:
        raise RuntimeError(f"Parsed 0 forecast trajectories from GRIB directory {grib_dir}")

    full_df = (
        pd.concat(records, ignore_index=True)
        .sort_values(["nominal_init_date", "cluster_id", "lead_day"])
        .reset_index(drop=True)
    )
    if nodes_df is None:
        nodes_df = pd.DataFrame(columns=["node_id", "flat_grid_idx", "latitude", "longitude"])
    return full_df, nodes_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Two-phase ECMWF SEAS5 downloader & 25-member Masked-IDW processor.")
    parser.add_argument("--config", type=str, default=None, help="Path to configs/scs_domain.yaml")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["hot", "submit-mars", "collect-mars", "parse-grib", "synthetic"],
        default="synthetic",
        help="Execution mode: hot (2017-2025), submit-mars (1985-2016 async), collect-mars, parse-grib, or synthetic",
    )
    parser.add_argument("--grib-dir", type=str, default=None, help="Directory containing downloaded SEAS5 .grib files")
    parser.add_argument(
        "--manifest-path",
        type=str,
        default=None,
        help="Persistent path (e.g. on Google Drive) for seas5_mars_requests_manifest.json",
    )
    parser.add_argument(
        "--archive-path",
        type=str,
        default=None,
        help="Optional .tar.gz/.zip GRIB archive on Google Drive to stage to /content/local_cache before parsing",
    )
    parser.add_argument(
        "--archive-out",
        type=str,
        default=None,
        help="Optional output .tar.gz path (e.g. on Google Drive) to bundle raw GRIBs after parsing",
    )
    parser.add_argument(
        "--streams",
        type=str,
        nargs="+",
        choices=["sst", "sst_night", "wind", "accum"],
        default=["sst"],
        help="CDS streams to download (default: ['sst'] = Tier A 18:00 UTC night SST only; add 'wind' 'accum' for Tier B)",
    )
    parser.add_argument(
        "--sync-dir",
        type=str,
        default=None,
        help="Optional persistent directory (e.g. Google Drive) to copy each completed .grib immediately",
    )
    parser.add_argument(
        "--max-in-flight",
        type=int,
        default=2,
        help="Maximum concurrent in-flight CDS requests; waits for responses before submitting more (default 2)",
    )
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=20,
        help="Seconds between status polls for in-flight CDS requests (default 20)",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=1,
        help="Maximum submission attempts per CDS batch (default 1 = request strictly once, no auto-retry)",
    )
    parser.add_argument(
        "--retry-rejected",
        action="store_true",
        help="Explicitly re-submit batches previously marked as 'rejected' in manifest",
    )
    parser.add_argument(
        "--requeue-expired",
        action="store_true",
        help="Re-submit batches previously marked rejected due to 404/deleted CDS job expiration",
    )
    parser.add_argument(
        "--skip-wind",
        action="store_true",
        help="Skip downloading optional 6-hourly wind (u10, v10) stream",
    )
    parser.add_argument(
        "--skip-accum",
        action="store_true",
        help="Skip downloading optional 24-hourly accum (ssrd) stream",
    )
    parser.add_argument("--start-year", type=int, default=None, help="Override start year (for hot, submit-mars, or synthetic)")
    parser.add_argument("--end-year", type=int, default=None, help="Override end year (for hot, submit-mars, or synthetic)")
    parser.add_argument("--raw-dir", type=str, default=None, help="Override raw output directory")
    parser.add_argument("--processed-dir", type=str, default=None, help="Override processed output directory")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    cfg = load_domain_config(args.config)
    seed = int(args.seed if args.seed is not None else cfg["project"]["default_seed"])
    set_all_seeds(seed)

    raw_dir = resolve_project_path(args.raw_dir or cfg["paths"]["raw_dir"])
    proc_dir = resolve_project_path(args.processed_dir or cfg["paths"]["processed_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "synthetic":
        crw_path = raw_dir / "crw_clusters_daily.parquet"
        crw_df = pd.read_parquet(crw_path) if crw_path.exists() else None
        seas5_df, nodes_df = generate_synthetic_seas5_clusters_daily(
            cfg=cfg,
            crw_clusters_df=crw_df,
            seed=seed,
            start_year=args.start_year,
            end_year=args.end_year,
        )
        out_seas5 = proc_dir / "seas5_clusters_member_daily.parquet"
        out_nodes = raw_dir / "seas5_ocean_nodes.parquet"
        seas5_df.to_parquet(out_seas5, compression="snappy", index=False)
        nodes_df.to_parquet(out_nodes, compression="snappy", index=False)
        LOGGER.info(
            "Saved harmonized 25-member SEAS5 daily table (%d rows) -> %s and %d wet ocean nodes -> %s",
            len(seas5_df),
            out_seas5,
            len(nodes_df),
            out_nodes,
        )
    elif args.mode == "parse-grib":
        if args.archive_path:
            grib_dir = stage_archive_to_local_cache(args.archive_path, extract=True)
        else:
            grib_dir = Path(args.grib_dir) if args.grib_dir else (raw_dir / "seas5_grib")
        seas5_df, nodes_df = parse_seas5_grib_directory(cfg=cfg, grib_dir=grib_dir)
        out_seas5 = proc_dir / "seas5_clusters_member_daily.parquet"
        out_nodes = raw_dir / "seas5_ocean_nodes.parquet"
        seas5_df.to_parquet(out_seas5, compression="snappy", index=False)
        nodes_df.to_parquet(out_nodes, compression="snappy", index=False)
        if args.archive_out:
            archive_grib_directory_to_targz(grib_dir=grib_dir, archive_out_path=Path(args.archive_out))
        LOGGER.info(
            "Parsed real SEAS5 GRIBs -> %d rows (%s) and %d wet ocean nodes (%s)",
            len(seas5_df),
            out_seas5,
            len(nodes_df),
            out_nodes,
        )
    else:
        grib_dir = Path(args.grib_dir) if args.grib_dir else (raw_dir / "seas5_grib")
        manifest_path = (
            Path(args.manifest_path) if args.manifest_path else (raw_dir / "seas5_mars_requests_manifest.json")
        )
        sync_dir = Path(args.sync_dir) if args.sync_dir else None
        hot_yrs = (
            int(args.start_year) if (args.mode == "hot" and args.start_year is not None) else 2017,
            int(args.end_year) if (args.mode == "hot" and args.end_year is not None) else 2025,
        )
        mars_yrs = (
            int(args.start_year) if (args.mode == "submit-mars" and args.start_year is not None) else 1985,
            int(args.end_year) if (args.mode == "submit-mars" and args.end_year is not None) else 2016,
        )
        records = submit_or_download_cds_two_phase(
            cfg=cfg,
            grib_dir=grib_dir,
            manifest_path=manifest_path,
            mode=args.mode,
            hot_years=hot_yrs,
            mars_years=mars_yrs,
            streams=args.streams,
            max_in_flight=int(args.max_in_flight),
            poll_interval_sec=int(args.poll_interval),
            max_retries=int(args.max_retries),
            retry_rejected=bool(args.retry_rejected),
            requeue_expired=bool(args.requeue_expired),
            skip_wind=bool(args.skip_wind),
            skip_accum=bool(args.skip_accum),
            sync_dir=sync_dir,
        )
        n_dl = sum(1 for r in records if r.get("status") == "downloaded")
        n_rej = sum(1 for r in records if r.get("status") == "rejected")
        LOGGER.info(
            "Completed SEAS5 CDS mode=%s (total=%d, downloaded=%d, rejected=%d -> %s)",
            args.mode,
            len(records),
            n_dl,
            n_rej,
            manifest_path,
        )


if __name__ == "__main__":
    main()
