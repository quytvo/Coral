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
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.data.curate_gcbd import haversine_distance_km
from src.utils.config import load_domain_config, resolve_project_path, stage_archive_to_local_cache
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


def submit_or_download_cds_two_phase(
    cfg: Dict[str, Any],
    grib_dir: Path,
    manifest_path: Path,
    mode: str = "hot",
    hot_years: Tuple[int, int] = (2017, 2025),
    mars_years: Tuple[int, int] = (1985, 2016),
    hot_instant_months_per_req: int = 3,
    mars_instant_months_per_req: int = 6,
    hot_accum_years_per_req: int = 1,
    mars_accum_years_per_req: int = 2,
) -> List[Dict[str, Any]]:
    """Execute 2-phase CDS download with CDS-safe field-limit batching & resume-safe manifest.

    Safe batch sizes for new Copernicus CDS (`cds.climate.copernicus.eu`):
    - Hot disk (`2017-2025`, 51 raw members): `instant` = 3 months/request, `accum` = 1 year/request.
    - MARS tape (`1985-2016`, 25 raw members): `instant` = 6 months/request, `accum` = 2 years/request.
    """
    import cdsapi  # Lazy import so offline tests run without ~/.cdsapirc

    domain = cfg["domain"]
    area_nwse = (
        float(domain["lat_bounds"][1]),
        float(domain["lon_bounds"][0]),
        float(domain["lat_bounds"][0]),
        float(domain["lon_bounds"][1]),
    )
    grib_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    existing: List[Dict[str, Any]] = []
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    existing_targets = {str(r.get("target_grib", "")) for r in existing if r.get("status") in ("submitted", "downloaded")}

    if mode == "hot":
        client = cdsapi.Client()
        y0, y1 = int(hot_years[0]), int(hot_years[1])

        # Stream 1 (instant, 6h): 3 months/request (quarters) to stay safely below CDS field limits
        for yr in range(y0, y1 + 1):
            for m_chunk in _month_chunks(hot_instant_months_per_req):
                m_tag = f"m{m_chunk[0]:02d}_{m_chunk[-1]:02d}"
                target_grib = grib_dir / f"seas5_hot_instant_{yr}_{m_tag}.grib"
                if target_grib.exists() and target_grib.stat().st_size > 0:
                    LOGGER.info("Skipping existing hot-disk instant GRIB: %s", target_grib.name)
                    continue
                req = build_cds_instant_request([yr], months=m_chunk, area_nwse=area_nwse)
                LOGGER.info("Downloading SEAS5 hot-disk instant %d (%s) -> %s", yr, m_tag, target_grib.name)
                client.retrieve(CDS_DATASET, req, str(target_grib))
                existing.append(
                    {
                        "phase": "hot_disk",
                        "stream": "instant",
                        "years": [yr],
                        "months": m_chunk,
                        "status": "downloaded",
                        "target_grib": str(target_grib),
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    }
                )
                manifest_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")

        # Stream 2 (accum, 24h): 1 year/request
        for b_start in range(y0, y1 + 1, int(hot_accum_years_per_req)):
            b_end = min(y1, b_start + int(hot_accum_years_per_req) - 1)
            batch_yrs = list(range(b_start, b_end + 1))
            target_grib = grib_dir / f"seas5_hot_accum_{b_start}_{b_end}.grib"
            if target_grib.exists() and target_grib.stat().st_size > 0:
                LOGGER.info("Skipping existing hot-disk accum GRIB: %s", target_grib.name)
                continue
            req = build_cds_accum_request(batch_yrs, area_nwse=area_nwse)
            LOGGER.info("Downloading SEAS5 hot-disk accum %d-%d -> %s", b_start, b_end, target_grib.name)
            client.retrieve(CDS_DATASET, req, str(target_grib))
            existing.append(
                {
                    "phase": "hot_disk",
                    "stream": "accum",
                    "years": batch_yrs,
                    "months": list(range(1, 13)),
                    "status": "downloaded",
                    "target_grib": str(target_grib),
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                }
            )
            manifest_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")

        return existing

    if mode == "submit-mars":
        client = cdsapi.Client(wait_until_complete=False)
        y0, y1 = int(mars_years[0]), int(mars_years[1])

        # Stream 1 (instant, 6h): 6 months/request (half-years) for 25-member MARS archive
        for yr in range(y0, y1 + 1):
            for m_chunk in _month_chunks(mars_instant_months_per_req):
                m_tag = f"m{m_chunk[0]:02d}_{m_chunk[-1]:02d}"
                target_grib = grib_dir / f"seas5_mars_instant_{yr}_{m_tag}.grib"
                if str(target_grib) in existing_targets or (target_grib.exists() and target_grib.stat().st_size > 0):
                    continue
                req = build_cds_instant_request([yr], months=m_chunk, area_nwse=area_nwse)
                remote = client.retrieve(CDS_DATASET, req)
                req_id = getattr(remote, "request_id", None) or getattr(remote, "reply", {}).get("request_id", "")
                existing.append(
                    {
                        "phase": "mars_async",
                        "stream": "instant",
                        "years": [yr],
                        "months": m_chunk,
                        "request_id": str(req_id),
                        "status": "submitted",
                        "target_grib": str(target_grib),
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    }
                )
                manifest_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
                LOGGER.info("Submitted MARS instant %d (%s) request_id=%s", yr, m_tag, req_id)

        # Stream 2 (accum, 24h): 2 years/request for 25-member MARS archive
        for b_start in range(y0, y1 + 1, int(mars_accum_years_per_req)):
            b_end = min(y1, b_start + int(mars_accum_years_per_req) - 1)
            batch_yrs = list(range(b_start, b_end + 1))
            target_grib = grib_dir / f"seas5_mars_accum_{b_start}_{b_end}.grib"
            if str(target_grib) in existing_targets or (target_grib.exists() and target_grib.stat().st_size > 0):
                continue
            req = build_cds_accum_request(batch_yrs, area_nwse=area_nwse)
            remote = client.retrieve(CDS_DATASET, req)
            req_id = getattr(remote, "request_id", None) or getattr(remote, "reply", {}).get("request_id", "")
            existing.append(
                {
                    "phase": "mars_async",
                    "stream": "accum",
                    "years": batch_yrs,
                    "months": list(range(1, 13)),
                    "request_id": str(req_id),
                    "status": "submitted",
                    "target_grib": str(target_grib),
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                }
            )
            manifest_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
            LOGGER.info("Submitted MARS accum %d-%d request_id=%s", b_start, b_end, req_id)

        return existing

    if mode == "collect-mars":
        client = cdsapi.Client(wait_until_complete=False)
        for rec in existing:
            if rec.get("phase") == "mars_async" and rec.get("status") != "downloaded":
                req_id = rec.get("request_id", "")
                target_grib = Path(rec["target_grib"])
                if target_grib.exists() and target_grib.stat().st_size > 0:
                    rec["status"] = "downloaded"
                    continue
                if not req_id:
                    continue
                try:
                    LOGGER.info("Checking/collecting MARS request_id=%s -> %s", req_id, target_grib.name)
                    reply = client.client.get_remote(req_id)
                    reply.download(str(target_grib))
                    rec["status"] = "downloaded"
                    rec["collected_utc"] = datetime.now(timezone.utc).isoformat()
                    manifest_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
                except Exception as exc:
                    LOGGER.warning("MARS request_id=%s not ready yet or error: %s", req_id, exc)
        return existing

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

    instant_files = sorted(grib_dir.glob("*instant*.grib*"))
    accum_files = sorted(grib_dir.glob("*accum*.grib*"))
    if not instant_files:
        raise FileNotFoundError(f"No SEAS5 instant GRIB files (*instant*.grib*) found in {grib_dir}")

    # Index accum GRIB files by nominal_init_date (lazy lightweight pass, storing file path + time index)
    accum_index: Dict[pd.Timestamp, Tuple[Path, Optional[int]]] = {}
    for af in accum_files:
        ds_a = _open_grib_dataset(af)
        try:
            tc = ds_a["time"]
            if tc.ndim == 0:
                accum_index[pd.Timestamp(tc.values).replace(day=1).normalize()] = (af, None)
            else:
                for i in range(tc.sizes["time"]):
                    t0_a = pd.Timestamp(tc.isel(time=i).values).replace(day=1).normalize()
                    accum_index[t0_a] = (af, i)
        finally:
            ds_a.close()

    nodes_df: Optional[pd.DataFrame] = None
    records: List[pd.DataFrame] = []
    seen_init_dates: set[pd.Timestamp] = set()

    for inst_file in instant_files:
        LOGGER.info("Parsing SEAS5 instant GRIB: %s", inst_file.name)
        ds_inst = _open_grib_dataset(inst_file)
        try:
            sst_var = _find_var_name(ds_inst, ("sst", "sea_surface_temperature", "t2m"))
            u10_var = _find_var_name(ds_inst, ("u10", "10u", "10m_u_component_of_wind"))
            v10_var = _find_var_name(ds_inst, ("v10", "10v", "10m_v_component_of_wind"))

            lats_1d = np.asarray(ds_inst["latitude"].values, dtype=np.float64)
            lons_1d = np.asarray(ds_inst["longitude"].values, dtype=np.float64)
            lon_mesh, lat_mesh = np.meshgrid(lons_1d, lats_1d)
            flat_lats = lat_mesh.ravel()
            flat_lons = lon_mesh.ravel()

            step_hours = np.round(
                ds_inst["step"].values / np.timedelta64(1, "h")
            ).astype(np.int32)
            # Keep complete 6-hourly multiples up to max_forecast_days * 24h
            max_h = int(max_forecast_days) * 24
            valid_step_mask = (step_hours >= 6) & (step_hours <= max_h) & ((step_hours % 6) == 0)
            step_hours_use = step_hours[valid_step_mask]
            n_complete_days = len(step_hours_use) // 4
            if n_complete_days == 0:
                raise ValueError(f"No complete 6-hourly forecast days found in {inst_file}")
            step_hours_use = step_hours_use[: n_complete_days * 4]
            member_ids = [int(m) for m in ds_inst["number"].values]

            for t0, sub in _extract_time_slices(ds_inst):
                if t0 in seen_init_dates:
                    continue
                seen_init_dates.add(t0)

                # Transpose explicitly to (number, step, latitude, longitude)
                sst_arr = sub[sst_var].transpose("number", "step", "latitude", "longitude").values[:, valid_step_mask][:, : n_complete_days * 4]
                u10_arr = sub[u10_var].transpose("number", "step", "latitude", "longitude").values[:, valid_step_mask][:, : n_complete_days * 4]
                v10_arr = sub[v10_var].transpose("number", "step", "latitude", "longitude").values[:, valid_step_mask][:, : n_complete_days * 4]

                # 1. Harmonize strictly to 25 members (0..24)
                sst_25 = harmonize_seas5_members(member_ids, sst_arr, n_harmonized=n_harm, member_axis=0)
                u10_25 = harmonize_seas5_members(member_ids, u10_arr, n_harmonized=n_harm, member_axis=0)
                v10_25 = harmonize_seas5_members(member_ids, v10_arr, n_harmonized=n_harm, member_axis=0)

                # Record surrounding wet 1.0 deg ocean nodes once from actual NEMO land-sea mask
                if nodes_df is None:
                    wet_mask_2d = ~np.isnan(sst_25[0, 0])
                    nodes_df = select_surrounding_ocean_nodes(cfg, lats_1d, lons_1d, wet_mask_2d)

                # 2. Extract 18:00 UTC night SST (deg C) and 4-step daily mean wind speed -> (25, n_days, n_lat, n_lon)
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

                # 3. Masked Ocean IDW -> sst: (25, n_days, 5), wind: (n_days, 5)
                cluster_sst_25 = masked_idw_interpolate(
                    node_lats=flat_lats,
                    node_lons=flat_lons,
                    node_values=sst_flat,
                    target_lats=c_lats,
                    target_lons=c_lons,
                )
                # Mask wind using SST ocean wet mask so land wind cells do not contaminate coastal reef winds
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
            ds_inst.close()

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
    parser.add_argument("--start-year", type=int, default=None, help="Override start year for synthetic mode")
    parser.add_argument("--end-year", type=int, default=None, help="Override end year for synthetic mode")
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
        records = submit_or_download_cds_two_phase(
            cfg=cfg,
            grib_dir=grib_dir,
            manifest_path=manifest_path,
            mode=args.mode,
        )
        LOGGER.info("Completed SEAS5 CDS mode=%s (%d manifest entries -> %s)", args.mode, len(records), manifest_path)


if __name__ == "__main__":
    main()
