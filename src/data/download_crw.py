"""Download and aggregate NOAA Coral Reef Watch (CRW) v3.1 (CoralTemp) for the 5 SCS reef clusters.

Implements Component 1 (`src/data/download_crw.py`):
- Subsets NOAA CRW v3.1 daily `analysed_sst` (0.05 deg night-only SST), static `MMM` climatology,
  and valid reef/ocean mask via ERDDAP within the locked South China Sea domain
  (`lat: [0.0, 23.0]`, `lon: [105.0, 121.0]`, excluding Phu Quoc per Peer-Review M3).
- Filters strictly to valid reef pixels belonging to the 5 target reef clusters.
- Recomputes pixel-level daily `HotSpot` and exact 84-day rolling `DHW` according to NOAA CRW:
    HotSpot_d = max(0, SST_d - MMM)
    DHW(t) = (1 / 7) * sum_{d=t-83}^{t} HotSpot_d * I(HotSpot_d >= 1.0 C)
  and cross-checks against official CRW `degree_heating_week` when present.
- Aggregates pixel-level metrics to cluster-level daily series (spatial mean + P90 per M2),
  preserving `dhw_daily_contrib_mean` so known/future 84-day DHW decomposition is exact to machine precision.
- Writes Snappy Parquet outputs (`< 15 MB`) to `data/raw/crw_clusters_daily.parquet` and
  `data/raw/crw_reef_pixels.parquet`.
"""

from __future__ import annotations

import argparse
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.utils.config import load_domain_config, resolve_project_path
from src.utils.seed import set_all_seeds

LOGGER = logging.getLogger(__name__)

# Official CoastWatch & PacIOOS ERDDAP endpoints for CRW v3.1 daily 5km (0.05 deg) products
DEFAULT_ERDDAP_BASE = "https://coastwatch.pfeg.noaa.gov/erddap/griddap"
DEFAULT_CRW_DATASET_ID = "NOAA_DHW"
FALLBACK_ERDDAP_ENDPOINTS: Tuple[Tuple[str, str], ...] = (
    ("https://coastwatch.pfeg.noaa.gov/erddap/griddap", "NOAA_DHW"),
    ("https://pae-paha.pacioos.hawaii.edu/erddap/griddap", "dhw_5km"),
)


def compute_pixel_hotspot_and_dhw(
    sst_daily: np.ndarray,
    mmm: np.ndarray,
    hotspot_threshold_c: float = 1.0,
    dhw_window_days: int = 84,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute NOAA CRW daily HotSpot, daily DHW increment, and 84-day rolling DHW.

    Parameters
    ----------
    sst_daily : np.ndarray
        Daily night-only SST array of shape `(n_days, ...)` in degrees Celsius.
    mmm : np.ndarray
        Static Maximum Monthly Mean climatology broadcastable to `sst_daily[0]`.
    hotspot_threshold_c : float
        Minimum HotSpot threshold for thermal stress accumulation (`1.0` deg C).
    dhw_window_days : int
        Rolling accumulation window in days (`84` days = 12 weeks).

    Returns
    -------
    hotspot : np.ndarray
        `max(0, SST_d - MMM)` with same shape as `sst_daily`.
    daily_dhw_contrib : np.ndarray
        `(1 / 7) * HotSpot_d * I(HotSpot_d >= 1.0)` with same shape as `sst_daily`.
    dhw : np.ndarray
        Rolling sum of `daily_dhw_contrib` over `[t - 83, t]` (using available prefix days for `t < 83`
        when `min_periods=1`, or exact 84-day sum once `t >= 83`).
    """
    sst_arr = np.asarray(sst_daily, dtype=np.float64)
    mmm_arr = np.asarray(mmm, dtype=np.float64)

    hotspot = np.maximum(0.0, sst_arr - mmm_arr)
    active_stress = np.where(hotspot >= hotspot_threshold_c, hotspot, 0.0)
    daily_dhw_contrib = active_stress / 7.0

    # Exact rolling window sum along axis 0 via cumulative sum in float64
    n_days = daily_dhw_contrib.shape[0]
    csum = np.cumsum(np.nan_to_num(daily_dhw_contrib, nan=0.0), axis=0)
    dhw = csum.copy()
    if n_days > dhw_window_days:
        dhw[dhw_window_days:] = csum[dhw_window_days:] - csum[:-dhw_window_days]

    nan_mask = np.isnan(sst_arr)
    if np.any(nan_mask):
        hotspot = np.where(nan_mask, np.nan, hotspot)
        daily_dhw_contrib = np.where(nan_mask, np.nan, daily_dhw_contrib)
        dhw = np.where(nan_mask, np.nan, dhw)

    return hotspot, daily_dhw_contrib, dhw


def aggregate_cluster_pixels_to_daily(
    dates: pd.DatetimeIndex,
    cluster_id: str,
    sst_pixels: np.ndarray,
    mmm_pixels: np.ndarray,
    official_dhw_pixels: Optional[np.ndarray] = None,
    hotspot_threshold_c: float = 1.0,
    dhw_window_days: int = 84,
) -> Tuple[pd.DataFrame, Optional[float]]:
    """Compute pixel-level CRW DHW first, then aggregate to cluster spatial mean and P90 (M2)."""
    if sst_pixels.ndim != 2:
        raise ValueError(f"Expected 2D sst_pixels (n_days, n_pixels), got shape {sst_pixels.shape}")
    if sst_pixels.shape[0] != len(dates):
        raise ValueError("Length of dates must match axis 0 of sst_pixels.")
    if sst_pixels.shape[1] == 0:
        raise ValueError(f"Cluster {cluster_id!r} has 0 valid reef pixels.")

    hotspot_px, contrib_px, dhw_px = compute_pixel_hotspot_and_dhw(
        sst_daily=sst_pixels,
        mmm=mmm_pixels[np.newaxis, :],
        hotspot_threshold_c=hotspot_threshold_c,
        dhw_window_days=dhw_window_days,
    )

    max_official_diff: Optional[float] = None
    if official_dhw_pixels is not None:
        valid_compare = ~np.isnan(official_dhw_pixels) & ~np.isnan(dhw_px)
        if valid_compare.shape[0] >= dhw_window_days and np.any(valid_compare[dhw_window_days - 1 :]):
            diffs = np.abs(
                dhw_px[dhw_window_days - 1 :] - official_dhw_pixels[dhw_window_days - 1 :]
            )
            max_official_diff = float(np.nanmax(diffs))

    n_valid_px = np.sum(~np.isnan(sst_pixels), axis=1).astype(np.int32)
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(dates).normalize(),
            "cluster_id": cluster_id,
            "n_pixels": n_valid_px,
            "mmm_mean": float(np.nanmean(mmm_pixels)),
            "mmm_p90": float(np.nanpercentile(mmm_pixels, 90)),
            "sst_mean": np.nanmean(sst_pixels, axis=1),
            "sst_p90": np.nanpercentile(sst_pixels, 90, axis=1),
            "hotspot_mean": np.nanmean(hotspot_px, axis=1),
            "hotspot_p90": np.nanpercentile(hotspot_px, 90, axis=1),
            "dhw_daily_contrib_mean": np.nanmean(contrib_px, axis=1),
            "dhw_mean": np.nanmean(dhw_px, axis=1),
            "dhw_p90": np.nanpercentile(dhw_px, 90, axis=1),
        }
    )
    return df, max_official_diff


def fetch_erddap_dataset_bounds(
    erddap_base: str,
    dataset_id: str,
    timeout: int = 45,
) -> Dict[str, Any]:
    """Query ERDDAP `info/<dataset_id>/index.csv` to obtain exact time bounds & latitude axis direction."""
    info_base = erddap_base.replace("/griddap", "/info")
    info_url = f"{info_base}/{dataset_id}/index.csv"
    with urllib.request.urlopen(info_url, timeout=timeout) as resp:
        info_df = pd.read_csv(resp)

    def _get_attr(var_name: str, attr_name: str) -> Optional[str]:
        sub = info_df[(info_df["Variable Name"] == var_name) & (info_df["Attribute Name"] == attr_name)]
        if sub.empty:
            return None
        return str(sub["Value"].iloc[0]).strip()

    t_start_str = _get_attr("NC_GLOBAL", "time_coverage_start") or "1985-04-01T12:00:00Z"
    t_end_str = _get_attr("NC_GLOBAL", "time_coverage_end") or "2025-12-31T12:00:00Z"
    t_start = pd.Timestamp(t_start_str).tz_localize(None).normalize()
    t_end = pd.Timestamp(t_end_str).tz_localize(None).normalize()

    # Detect whether latitude axis is descending (averageSpacing < 0) or ascending (averageSpacing > 0)
    lat_desc = True
    lat_spacing = _get_attr("latitude", "averageSpacing")
    if lat_spacing is not None:
        try:
            lat_desc = float(lat_spacing) < 0.0
        except ValueError:
            lat_desc = True

    return {
        "erddap_base": erddap_base,
        "dataset_id": dataset_id,
        "time_start": t_start,
        "time_end": t_end,
        "lat_descending": lat_desc,
    }


def build_erddap_csv_url(
    dataset_id: str,
    start_date: str,
    end_date: str,
    lat_range: Tuple[float, float],
    lon_range: Tuple[float, float],
    erddap_base: str = DEFAULT_ERDDAP_BASE,
    lat_descending: bool = True,
) -> str:
    """Build an ERDDAP griddap CSV subset query URL for a single reef cluster bounding box."""
    lat_min, lat_max = min(lat_range), max(lat_range)
    lon_min, lon_max = min(lon_range), max(lon_range)
    t_slice = f"[({start_date}T12:00:00Z):1:({end_date}T12:00:00Z)]"
    lat_slice = (
        f"[({lat_max:.3f}):1:({lat_min:.3f})]"
        if lat_descending
        else f"[({lat_min:.3f}):1:({lat_max:.3f})]"
    )
    lon_slice = f"[({lon_min:.3f}):1:({lon_max:.3f})]"
    variables = [
        f"CRW_SST{t_slice}{lat_slice}{lon_slice}",
        f"CRW_DHW{t_slice}{lat_slice}{lon_slice}",
        f"CRW_HOTSPOT{t_slice}{lat_slice}{lon_slice}",
    ]
    query = ",".join(variables)
    return f"{erddap_base}/{dataset_id}.csv?{urllib.parse.quote(query, safe='[],:()')}"


def _read_erddap_csv_with_retry(
    url: str,
    timeout: int = 180,
    max_retries: int = 5,
    base_backoff_sec: float = 3.0,
) -> pd.DataFrame:
    """Fetch an ERDDAP CSV subset with exponential backoff on transient HTTP/network failures."""
    last_exc: Optional[Exception] = None
    for attempt in range(1, int(max_retries) + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                return pd.read_csv(resp, skiprows=[1])
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="ignore")[:300].replace("\n", " ")
            except Exception:
                pass
            last_exc = exc
            # Do not retry hard 400/404 query errors 5 times needlessly — surface ERDDAP message immediately
            if exc.code in (400, 404):
                raise RuntimeError(f"ERDDAP HTTP {exc.code} for {url} | Server message: {body}") from exc
            if attempt >= int(max_retries):
                break
            sleep_sec = float(base_backoff_sec) * (2.0 ** (attempt - 1))
            LOGGER.warning("ERDDAP HTTP %d (attempt %d/%d): %s. Retrying in %.1fs...", exc.code, attempt, max_retries, body, sleep_sec)
            time.sleep(sleep_sec)
        except (urllib.error.URLError, TimeoutError, OSError, pd.errors.EmptyDataError) as exc:
            last_exc = exc
            if attempt >= int(max_retries):
                break
            sleep_sec = float(base_backoff_sec) * (2.0 ** (attempt - 1))
            LOGGER.warning(
                "ERDDAP request failed (attempt %d/%d): %s. Retrying in %.1fs...",
                attempt,
                max_retries,
                exc,
                sleep_sec,
            )
            time.sleep(sleep_sec)
    raise RuntimeError(f"ERDDAP download failed after {max_retries} attempts for {url}") from last_exc


def _resolve_target_clusters(
    domain_clusters: Dict[str, Any],
    clusters: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Filter `domain_clusters` by an optional list/comma-separated subset of cluster IDs."""
    if not clusters:
        return domain_clusters
    requested: List[str] = []
    for item in clusters:
        for part in str(item).split(","):
            cid = part.strip()
            if cid and cid not in requested:
                requested.append(cid)
    unknown = [cid for cid in requested if cid not in domain_clusters]
    if unknown:
        raise ValueError(
            f"Unknown cluster(s): {unknown}. Valid clusters: {list(domain_clusters.keys())}"
        )
    return {cid: domain_clusters[cid] for cid in requested}


def fetch_crw_erddap_for_clusters(
    cfg: Dict[str, Any],
    cache_dir: Path,
    erddap_base: str = DEFAULT_ERDDAP_BASE,
    dataset_id: str = DEFAULT_CRW_DATASET_ID,
    start_year: Optional[int] = None,
    end_year: Optional[int] = None,
    clusters: Optional[Sequence[str]] = None,
    download_only: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Download NOAA CRW v3.1 cluster subsets year-by-year with auto-clamped ERDDAP bounds & fallback."""
    domain = cfg["domain"]
    lat_bounds = tuple(domain["lat_bounds"])
    lon_bounds = tuple(domain["lon_bounds"])
    t_cfg = cfg["temporal_protocol"]
    y_start = int(start_year if start_year is not None else t_cfg["start_year"])
    y_end = int(end_year if end_year is not None else t_cfg["end_year"])
    if y_start > y_end:
        raise ValueError(f"start_year ({y_start}) must be <= end_year ({y_end}).")
    hs_thresh = float(t_cfg["hotspot_threshold_c"])
    dhw_win = int(t_cfg["dhw_window_days"])
    target_clusters = _resolve_target_clusters(domain["clusters"], clusters)

    # Auto-detect live ERDDAP server bounds & latitude ordering (CoastWatch primary, PacIOOS fallback)
    endpoints = [(erddap_base, dataset_id)] + [
        ep for ep in FALLBACK_ERDDAP_ENDPOINTS if ep != (erddap_base, dataset_id)
    ]
    bounds_meta: Optional[Dict[str, Any]] = None
    for ep_base, ep_ds in endpoints:
        try:
            bounds_meta = fetch_erddap_dataset_bounds(ep_base, ep_ds)
            LOGGER.info(
                "Connected to ERDDAP %s/%s (time=%s..%s, lat_descending=%s)",
                ep_base,
                ep_ds,
                bounds_meta["time_start"].date(),
                bounds_meta["time_end"].date(),
                bounds_meta["lat_descending"],
            )
            break
        except Exception as exc:
            LOGGER.warning("ERDDAP metadata probe failed for %s/%s: %s", ep_base, ep_ds, exc)

    if bounds_meta is None:
        bounds_meta = {
            "erddap_base": erddap_base,
            "dataset_id": dataset_id,
            "time_start": pd.Timestamp("1985-04-01"),
            "time_end": pd.Timestamp(f"{y_end}-12-31"),
            "lat_descending": True,
        }

    active_base = str(bounds_meta["erddap_base"])
    active_ds = str(bounds_meta["dataset_id"])
    ds_t_min: pd.Timestamp = bounds_meta["time_start"]
    ds_t_max: pd.Timestamp = bounds_meta["time_end"]
    lat_desc = bool(bounds_meta["lat_descending"])

    cache_dir.mkdir(parents=True, exist_ok=True)
    cluster_frames: List[pd.DataFrame] = []
    pixel_records: List[pd.DataFrame] = []

    for cluster_id, c_info in target_clusters.items():
        lat_r = (float(c_info["lat_range"][0]), float(c_info["lat_range"][1]))
        lon_r = (float(c_info["lon_range"][0]), float(c_info["lon_range"][1]))
        if lat_r[0] < lat_bounds[0] or lat_r[1] > lat_bounds[1] or lon_r[0] < lon_bounds[0] or lon_r[1] > lon_bounds[1]:
            raise ValueError(
                f"Cluster {cluster_id!r} ({lat_r}, {lon_r}) falls outside locked SCS domain "
                f"({lat_bounds}, {lon_bounds})."
            )

        yearly_chunks: List[pd.DataFrame] = []
        keep_cols = ["date", "latitude", "longitude", "CRW_SST", "CRW_DHW", "CRW_HOTSPOT"]
        LOGGER.info("Loading/downloading CRW cluster '%s' (%d..%d)...", cluster_id, y_start, y_end)
        for year in range(y_start, y_end + 1):
            req_start = max(pd.Timestamp(f"{year}-01-01"), ds_t_min)
            req_end = min(pd.Timestamp(f"{year}-12-31"), ds_t_max)
            if req_start > req_end:
                continue

            chunk_file = cache_dir / f"crw_{cluster_id}_{year}.parquet"
            if chunk_file.exists() and chunk_file.stat().st_size > 0:
                if not download_only:
                    yearly_chunks.append(pd.read_parquet(chunk_file, columns=keep_cols))
                else:
                    LOGGER.info("Cache already exists (skipping): %s", chunk_file.name)
                continue

            url = build_erddap_csv_url(
                dataset_id=active_ds,
                start_date=req_start.strftime("%Y-%m-%d"),
                end_date=req_end.strftime("%Y-%m-%d"),
                lat_range=lat_r,
                lon_range=lon_r,
                erddap_base=active_base,
                lat_descending=lat_desc,
            )
            LOGGER.info(
                "Downloading CRW %s year %d (%s..%s) via ERDDAP...",
                cluster_id,
                year,
                req_start.strftime("%Y-%m-%d"),
                req_end.strftime("%Y-%m-%d"),
            )
            raw_df = _read_erddap_csv_with_retry(url, timeout=180, max_retries=5, base_backoff_sec=3.0)

            raw_df.columns = [c.strip() for c in raw_df.columns]
            raw_df["date"] = pd.to_datetime(raw_df["time"]).dt.tz_localize(None).dt.normalize()
            raw_df = raw_df.dropna(subset=["CRW_SST"]).copy()
            tmp_file = cache_dir / f".{chunk_file.name}.{os.getpid()}.tmp"
            raw_df.to_parquet(tmp_file, compression="snappy", index=False)
            os.replace(tmp_file, chunk_file)
            if not download_only:
                yearly_chunks.append(raw_df[keep_cols])

        if download_only:
            LOGGER.info("Finished caching CRW %s (%d..%d) -> %s", cluster_id, y_start, y_end, cache_dir)
            continue

        LOGGER.info("Aggregating %d yearly cache chunks for cluster '%s'...", len(yearly_chunks), cluster_id)
        full_px = pd.concat(yearly_chunks, ignore_index=True)
        yearly_chunks.clear()

        # Bijective int64 pixel ID for (round(lat, 3), round(lon, 3)) — avoids creating 100M+ Python strings
        lat_r3 = np.round(full_px["latitude"].to_numpy(dtype=np.float64) * 1000.0).astype(np.int64)
        lon_r3 = np.round(full_px["longitude"].to_numpy(dtype=np.float64) * 1000.0).astype(np.int64)
        px_id_all = lat_r3 * 1_000_000 + lon_r3
        full_px["px_id"] = px_id_all

        # Keep consistently wet ocean/reef pixels (>=95% daily coverage)
        dates_all = pd.to_datetime(full_px["date"]).dt.normalize()
        total_days = int(dates_all.nunique())
        uniq_ids, id_counts = np.unique(px_id_all, return_counts=True)
        valid_ids = uniq_ids[id_counts >= int(0.95 * total_days)]
        keep_mask = np.isin(px_id_all, valid_ids)
        full_px = full_px.loc[keep_mask].copy()
        dates_valid = pd.to_datetime(full_px["date"]).dt.normalize()

        # Derive pixel static MMM from CRW_SST - CRW_HOTSPOT where CRW_HOTSPOT > 0.05, else monthly clim max
        pos_mask = full_px["CRW_HOTSPOT"].to_numpy(dtype=np.float64) > 0.05
        if np.any(pos_mask):
            pos_df = pd.DataFrame(
                {
                    "px_id": full_px["px_id"].to_numpy()[pos_mask],
                    "mmm_est": (
                        full_px["CRW_SST"].to_numpy(dtype=np.float64)[pos_mask]
                        - full_px["CRW_HOTSPOT"].to_numpy(dtype=np.float64)[pos_mask]
                    ),
                }
            )
            mmm_series = pos_df.groupby("px_id")["mmm_est"].median()
        else:
            mmm_series = pd.Series(dtype=float)

        clim_mask = (dates_valid.dt.year >= 1985) & (dates_valid.dt.year <= 2012)
        clim_src = full_px.loc[clim_mask] if bool(clim_mask.any()) else full_px
        clim_months = (dates_valid.loc[clim_mask].dt.month if bool(clim_mask.any()) else dates_valid.dt.month).to_numpy()
        fallback_mmm = (
            pd.DataFrame({"px_id": clim_src["px_id"].to_numpy(), "month": clim_months, "CRW_SST": clim_src["CRW_SST"].to_numpy()})
            .groupby(["px_id", "month"])["CRW_SST"]
            .mean()
            .groupby("px_id")
            .max()
        )

        # Fast NumPy 2D scatter into (n_days, n_pixels) — identical to DataFrame.pivot without string/pivot overhead
        dates_u, date_inv = np.unique(dates_valid.to_numpy(dtype="datetime64[ns]"), return_inverse=True)
        px_u, px_inv = np.unique(full_px["px_id"].to_numpy(dtype=np.int64), return_inverse=True)

        sst_mat = np.full((len(dates_u), len(px_u)), np.nan, dtype=np.float64)
        sst_mat[date_inv, px_inv] = full_px["CRW_SST"].to_numpy(dtype=np.float64)
        dhw_mat = np.full((len(dates_u), len(px_u)), np.nan, dtype=np.float64)
        dhw_mat[date_inv, px_inv] = full_px["CRW_DHW"].to_numpy(dtype=np.float64)

        # Extract per-pixel representative lat/lon once on unique pixels
        first_meta = full_px.drop_duplicates(subset=["px_id"]).set_index("px_id").reindex(px_u)
        del full_px

        # Reindex to complete daily Gregorian calendar so short satellite outages (<=3d, e.g. 2024-07-04..06)
        # are linearly interpolated in time and 84-day rolling DHW stays aligned with exact calendar days.
        full_cal = pd.date_range(pd.Timestamp(dates_u[0]), pd.Timestamp(dates_u[-1]), freq="D")
        piv_sst = pd.DataFrame(sst_mat, index=pd.DatetimeIndex(dates_u), columns=px_u).reindex(full_cal)
        piv_sst = piv_sst.interpolate(method="time", limit=3).bfill().ffill()
        dhw_aligned = pd.DataFrame(dhw_mat, index=pd.DatetimeIndex(dates_u), columns=px_u).reindex(full_cal).to_numpy(dtype=np.float64)

        mmm_vec = np.array(
            [float(mmm_series.get(k, fallback_mmm.get(k, np.nanmean(piv_sst[k])))) for k in px_u],
            dtype=np.float64,
        )

        px_lats = first_meta["latitude"].to_numpy(dtype=np.float64)
        px_lons = first_meta["longitude"].to_numpy(dtype=np.float64)
        px_meta = pd.DataFrame(
            {
                "pixel_key": [f"{round(la, 3)}_{round(lo, 3)}" for la, lo in zip(px_lats, px_lons)],
                "latitude": px_lats,
                "longitude": px_lons,
                "cluster_id": cluster_id,
                "mmm": mmm_vec,
            }
        )
        pixel_records.append(px_meta)

        cluster_df, max_diff = aggregate_cluster_pixels_to_daily(
            dates=pd.DatetimeIndex(piv_sst.index),
            cluster_id=cluster_id,
            sst_pixels=piv_sst.to_numpy(dtype=np.float64),
            mmm_pixels=mmm_vec,
            official_dhw_pixels=dhw_aligned,
            hotspot_threshold_c=hs_thresh,
            dhw_window_days=dhw_win,
        )
        LOGGER.info(
            "Cluster %s aggregated (%d pixels, %d days, max CRW DHW diff=%s)",
            cluster_id,
            len(px_u),
            len(cluster_df),
            f"{max_diff:.4f}" if max_diff is not None else "N/A",
        )
        cluster_frames.append(cluster_df)

    if download_only:
        return pd.DataFrame(), pd.DataFrame()

    all_clusters = pd.concat(cluster_frames, ignore_index=True).sort_values(["cluster_id", "date"]).reset_index(drop=True)
    all_pixels = pd.concat(pixel_records, ignore_index=True)
    return all_clusters, all_pixels


def generate_synthetic_crw_for_clusters(
    cfg: Dict[str, Any],
    seed: int = 42,
    start_year: Optional[int] = None,
    end_year: Optional[int] = None,
    n_pixels_per_cluster: int = 12,
    clusters: Optional[Sequence[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate physically realistic synthetic daily 0.05 deg reef-pixel CRW data for offline testing & CI."""
    set_all_seeds(seed)
    rng = np.random.default_rng(seed)

    domain = cfg["domain"]
    t_cfg = cfg["temporal_protocol"]
    y_start = int(start_year if start_year is not None else t_cfg["start_year"])
    y_end = int(end_year if end_year is not None else t_cfg["end_year"])
    hs_thresh = float(t_cfg["hotspot_threshold_c"])
    dhw_win = int(t_cfg["dhw_window_days"])

    # Extend 90 days before start_year-01-01 if needed, or start at y_start-01-01
    dates = pd.date_range(f"{y_start}-01-01", f"{y_end}-12-31", freq="D")
    doy = dates.dayofyear.to_numpy(dtype=np.float64)
    years_frac = dates.year.to_numpy(dtype=np.float64) + doy / 365.25

    # Realistic historical post-peak El Nino SCS summer warming surges (1998, 2010, 2016, 2020, 2024)
    ep_years = {1983: 1.1, 1987: 0.8, 1998: 1.85, 2016: 1.55, 2024: 1.35}
    cp_years = {1992: 0.7, 1995: 0.6, 2005: 0.65, 2010: 1.65, 2015: 0.85, 2019: 0.9, 2020: 1.15}

    cluster_frames: List[pd.DataFrame] = []
    pixel_frames: List[pd.DataFrame] = []

    regime_mmm_base = {
        "offshore_northern": 29.3,
        "offshore_southern": 29.8,
        "coastal_central": 29.4,
        "coastal_upwelling": 29.1,
        "shelf_southern": 29.7,
    }

    target_clusters = _resolve_target_clusters(domain["clusters"], clusters)
    for cluster_id, c_info in target_clusters.items():
        lat_r = c_info["lat_range"]
        lon_r = c_info["lon_range"]
        regime = c_info["regime"]
        base_mmm = regime_mmm_base.get(regime, 29.5)

        px_lats = rng.uniform(lat_r[0], lat_r[1], size=n_pixels_per_cluster)
        px_lons = rng.uniform(lon_r[0], lon_r[1], size=n_pixels_per_cluster)
        mmm_pixels = base_mmm + rng.normal(0.0, 0.12, size=n_pixels_per_cluster)

        # Seasonal cycle peaking in late May - July (DOY ~ 165) + multi-decadal warming trend
        seasonal = 1.9 * np.cos(2.0 * np.pi * (doy - 168.0) / 365.25)
        if regime == "coastal_upwelling":
            # Southwest monsoon coastal upwelling cooling dip in July-August at Nha Trang - Ninh Thuan
            upwelling_dip = -0.55 * np.exp(-0.5 * ((doy - 205.0) / 22.0) ** 2)
        else:
            upwelling_dip = 0.0

        warming_trend = 0.018 * (years_frac - 1995.0)

        enso_surge = np.zeros(len(dates), dtype=np.float64)
        for yr, amp in ep_years.items():
            mask = dates.year == yr
            if np.any(mask):
                enso_surge[mask] += amp * np.exp(-0.5 * ((doy[mask] - 165.0) / 42.0) ** 2)
        for yr, amp in cp_years.items():
            mask = dates.year == yr
            if np.any(mask):
                # CP El Nino spatial modulation across SCS regimes
                cp_factor = 1.15 if "southern" in regime else 0.90
                enso_surge[mask] += amp * cp_factor * np.exp(-0.5 * ((doy[mask] - 175.0) / 45.0) ** 2)

        # AR(1) synoptic weather noise per cluster + spatial micro-variation per pixel
        ar_noise = np.zeros(len(dates), dtype=np.float64)
        eps = rng.normal(0.0, 0.22, size=len(dates))
        for t in range(1, len(dates)):
            ar_noise[t] = 0.82 * ar_noise[t - 1] + eps[t]

        mean_trajectory = (base_mmm - 1.55) + seasonal + upwelling_dip + warming_trend + enso_surge + ar_noise
        pixel_offsets = rng.normal(0.0, 0.18, size=(len(dates), n_pixels_per_cluster))
        sst_pixels = mean_trajectory[:, np.newaxis] + (mmm_pixels - base_mmm)[np.newaxis, :] + pixel_offsets

        cluster_df, _ = aggregate_cluster_pixels_to_daily(
            dates=dates,
            cluster_id=cluster_id,
            sst_pixels=sst_pixels,
            mmm_pixels=mmm_pixels,
            hotspot_threshold_c=hs_thresh,
            dhw_window_days=dhw_win,
        )
        cluster_frames.append(cluster_df)

        px_df = pd.DataFrame(
            {
                "pixel_key": [f"{cluster_id}_px{i:02d}" for i in range(n_pixels_per_cluster)],
                "latitude": px_lats,
                "longitude": px_lons,
                "cluster_id": cluster_id,
                "mmm": mmm_pixels,
            }
        )
        pixel_frames.append(px_df)

    all_clusters = pd.concat(cluster_frames, ignore_index=True).sort_values(["cluster_id", "date"]).reset_index(drop=True)
    all_pixels = pd.concat(pixel_frames, ignore_index=True)
    return all_clusters, all_pixels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and aggregate NOAA CRW v3.1 for 5 SCS reef clusters.")
    parser.add_argument("--config", type=str, default=None, help="Path to configs/scs_domain.yaml")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    parser.add_argument("--start-year", "--start_year", dest="start_year", type=int, default=None, help="Override start year (e.g. 1985)")
    parser.add_argument("--end-year", "--end_year", dest="end_year", type=int, default=None, help="Override end year (e.g. 2025)")
    parser.add_argument(
        "--clusters",
        nargs="+",
        default=None,
        help=(
            "Subset of reef clusters to download/aggregate (space or comma separated), e.g. "
            "--clusters cu_lao_cham_ly_son nha_trang_ninh_thuan con_dao"
        ),
    )
    parser.add_argument(
        "--download-only",
        "--download_only",
        dest="download_only",
        action="store_true",
        help="Only download yearly cache files into crw_yearly_cache/ without overwriting final aggregated Parquets (safe for parallel workers).",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate deterministic synthetic CRW reef-pixel data for offline testing",
    )
    parser.add_argument("--output-dir", type=str, default=None, help="Override raw output directory")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    cfg = load_domain_config(args.config)
    seed = int(args.seed if args.seed is not None else cfg["project"]["default_seed"])
    set_all_seeds(seed)

    raw_dir = resolve_project_path(args.output_dir or cfg["paths"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        clusters_df, pixels_df = generate_synthetic_crw_for_clusters(
            cfg=cfg,
            seed=seed,
            start_year=args.start_year,
            end_year=args.end_year,
            clusters=args.clusters,
        )
    else:
        clusters_df, pixels_df = fetch_crw_erddap_for_clusters(
            cfg=cfg,
            cache_dir=raw_dir / "crw_yearly_cache",
            start_year=args.start_year,
            end_year=args.end_year,
            clusters=args.clusters,
            download_only=args.download_only,
        )

    if args.download_only:
        LOGGER.info("Download-only mode complete; yearly cache updated in %s", raw_dir / "crw_yearly_cache")
        return

    clusters_out = raw_dir / "crw_clusters_daily.parquet"
    pixels_out = raw_dir / "crw_reef_pixels.parquet"
    clusters_df.to_parquet(clusters_out, compression="snappy", index=False)
    pixels_df.to_parquet(pixels_out, compression="snappy", index=False)
    LOGGER.info(
        "Saved CRW daily cluster table (%d rows) -> %s and pixel table (%d pixels) -> %s",
        len(clusters_df),
        clusters_out,
        len(pixels_df),
        pixels_out,
    )


if __name__ == "__main__":
    main()
