"""Curate Global Coral Bleaching Database (GCBD) field surveys for South China Sea case-studies.

Implements Component 1 (`src/data/curate_gcbd.py`):
- Filters GCBD records strictly inside the locked South China Sea domain
  (`lat: [0.0, 23.0]`, `lon: [105.0, 121.0]`, Peer-Review M3).
- Enforces strict survey date quality control:
    * Rejects records missing explicit `year`, `month`, or `day`.
    * Rejects placeholder mid-month imputed dates (`day == 15` when flagged or by strict default rule
      per IMPLEMENTATION_PLAN.md: "Loại bỏ mọi bản ghi thiếu tháng/ngày khảo sát thật (các bản ghi gán
      mặc định ngày 15 hoặc chỉ có năm)").
- Computes Haversine distance (`km`) to the nearest valid CRW `0.05 deg` reef pixel (`<= 10 km` match flag)
  and defines the ecological lag matching window `[survey_date - 42 days, survey_date + 14 days]` (Peer-Review m5).
- Reports surviving sample counts across major El Nino bleaching episodes (`1998`, `2010`, `2015-2016`, `2019-2020`).
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.utils.config import load_domain_config, resolve_project_path
from src.utils.seed import set_all_seeds

LOGGER = logging.getLogger(__name__)

EARTH_RADIUS_KM = 6371.0088

# Official van Woesik & Kratochwill (2022) Global Coral Bleaching Database (BCO-DMO Dataset 773466)
GCBD_BCODMO_LANDING_URL = "https://www.bco-dmo.org/dataset/773466"
GCBD_CANDIDATE_URLS: Tuple[str, ...] = (
    "https://erddap.bco-dmo.org/erddap/tabledap/bcodmo_dataset_773466.csv",
    "https://erddap.bco-dmo.org/erddap/tabledap/bcodmo_dataset_773466_v1.csv",
    "https://datadocs.bco-dmo.org/file/global_bleaching_environmental.csv",
)


def download_gcbd_official_csv(
    dest_path: Path,
    custom_url: Optional[str] = None,
    max_retries: int = 4,
    base_backoff_sec: float = 3.0,
) -> Path:
    """Automatically download the official GCBD CSV (`global_bleaching_environmental.csv`) from BCO-DMO 773466."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 10_000:
        LOGGER.info("Using existing local GCBD raw file: %s", dest_path)
        return dest_path

    candidate_urls: List[str] = []
    if custom_url:
        candidate_urls.append(custom_url)
    candidate_urls.extend(GCBD_CANDIDATE_URLS)

    # Also attempt to discover current direct CSV link from BCO-DMO dataset 773466 landing page
    try:
        req = urllib.request.Request(GCBD_BCODMO_LANDING_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=45) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
        discovered = re.findall(r'https?://[^\s"\'<>]+global_bleaching_environmental[^\s"\'<>]*\.csv', html)
        for u in discovered:
            if u not in candidate_urls:
                candidate_urls.insert(1 if custom_url else 0, u)
    except Exception as exc:
        LOGGER.debug("Could not inspect BCO-DMO landing page for dynamic CSV link: %s", exc)

    last_exc: Optional[Exception] = None
    for url in candidate_urls:
        for attempt in range(1, int(max_retries) + 1):
            try:
                LOGGER.info("Downloading official GCBD CSV (attempt %d/%d) from %s ...", attempt, max_retries, url)
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=180) as resp:
                    payload = resp.read()
                if len(payload) < 5_000:
                    raise ValueError(f"Downloaded payload too small ({len(payload)} bytes) from {url}")
                dest_path.write_bytes(payload)
                LOGGER.info("Saved official GCBD raw CSV (%.2f MB) -> %s", len(payload) / 1e6, dest_path)
                return dest_path
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                last_exc = exc
                if attempt < int(max_retries):
                    sleep_s = float(base_backoff_sec) * (2.0 ** (attempt - 1))
                    LOGGER.warning("GCBD download failed from %s: %s. Retrying in %.1fs...", url, exc, sleep_s)
                    time.sleep(sleep_s)

    raise RuntimeError(
        "Failed to auto-download GCBD CSV from BCO-DMO 773466. "
        f"Download `global_bleaching_environmental.csv` manually from {GCBD_BCODMO_LANDING_URL} "
        f"and pass `--input-csv <path>`."
    ) from last_exc


def haversine_distance_km(
    lat1: np.ndarray,
    lon1: np.ndarray,
    lat2: np.ndarray,
    lon2: np.ndarray,
) -> np.ndarray:
    """Compute vectorized Haversine distance in kilometers."""
    phi1 = np.deg2rad(lat1)
    phi2 = np.deg2rad(lat2)
    dphi = np.deg2rad(lat2 - lat1)
    dlon = np.deg2rad(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _standardize_gcbd_columns(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Map standard GCBD column variants (van Woesik & Kratochwill 2022) to canonical snake_case."""
    col_map = {
        "Latitude_Degrees": "latitude",
        "Longitude_Degrees": "longitude",
        "Date_Year": "year",
        "Date_Month": "month",
        "Date_Day": "day",
        "Percent_Bleaching": "percent_bleaching",
        "Site_Name": "site_name",
        "Country_Name": "country_name",
        "Depth_m": "depth_m",
        "Sample_ID": "sample_id",
    }
    df = raw_df.copy()
    for src_col, dst_col in col_map.items():
        if src_col in df.columns and dst_col not in df.columns:
            df[dst_col] = df[src_col]

    # Case-insensitive fallback lookup
    lower_lookup = {c.lower(): c for c in df.columns}
    for req in ("latitude", "longitude", "year", "month", "day", "percent_bleaching"):
        if req not in df.columns and req in lower_lookup:
            df[req] = df[lower_lookup[req]]

    for num_col in ("latitude", "longitude", "year", "month", "day", "percent_bleaching"):
        if num_col in df.columns:
            df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

    return df


def assign_el_nino_episode(survey_date: pd.Timestamp) -> str:
    """Classify a survey date into historical SCS El Nino bleaching episodes."""
    yr = int(survey_date.year)
    if yr in (1997, 1998):
        return "1997_1998_Super_EP"
    if yr == 2010:
        return "2010_CP_PostPeak"
    if yr in (2015, 2016):
        return "2015_2016_Extreme_EP"
    if yr in (2019, 2020):
        return "2019_2020_CP_Modoki"
    if yr in (2023, 2024):
        return "2023_2024_Recent_ElNino"
    return "Other_Years"


def curate_gcbd_records(
    raw_df: pd.DataFrame,
    cfg: Dict[str, Any],
    crw_pixels_df: Optional[pd.DataFrame] = None,
    drop_default_day15: bool = True,
    max_match_radius_km: float = 10.0,
    lag_window_days: Tuple[int, int] = (-42, 14),
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Filter GCBD to SCS domain, apply strict survey-date QC, and match nearest 0.05 deg CRW pixel."""
    df = _standardize_gcbd_columns(raw_df)
    n_initial = len(df)

    domain = cfg["domain"]
    lat_min, lat_max = float(domain["lat_bounds"][0]), float(domain["lat_bounds"][1])
    lon_min, lon_max = float(domain["lon_bounds"][0]), float(domain["lon_bounds"][1])

    df = df[
        df["latitude"].between(lat_min, lat_max, inclusive="both")
        & df["longitude"].between(lon_min, lon_max, inclusive="both")
    ].copy()
    n_in_scs = len(df)

    # Strict Date QC: must have real non-null year, month, day and percent_bleaching
    df = df.dropna(subset=["year", "month", "day", "percent_bleaching"]).copy()
    df["year"] = df["year"].astype(int)
    df["month"] = df["month"].astype(int)
    df["day"] = df["day"].astype(int)
    df = df[
        df["year"].between(int(cfg["temporal_protocol"]["start_year"]), int(cfg["temporal_protocol"]["end_year"]))
        & df["month"].between(1, 12)
        & df["day"].between(1, 31)
    ].copy()

    n_after_nonnull_date = len(df)

    # Drop imputed placeholder day=15 records (either explicit date_imputed flag or day == 15 rule)
    if "date_imputed" in df.columns:
        df = df[~df["date_imputed"].fillna(False).astype(bool)].copy()
    if drop_default_day15:
        df = df[df["day"] != 15].copy()

    # Construct valid calendar dates (invalid dates like Feb 30 become NaT and are dropped)
    survey_dates = pd.to_datetime(
        dict(year=df["year"], month=df["month"], day=df["day"]),
        errors="coerce",
    )
    valid_date_mask = survey_dates.notna()
    df = df.loc[valid_date_mask].copy()
    df["survey_date"] = survey_dates.loc[valid_date_mask].dt.normalize()
    n_after_strict_date = len(df)

    # Deduplicate multi-transect surveys at the exact same (latitude, longitude, survey_date)
    # by averaging percent_bleaching so one reef site is never double-counted.
    if len(df) > 0:
        agg_spec: Dict[str, Any] = {
            c: ("mean" if c == "percent_bleaching" else "first")
            for c in df.columns
            if c not in ("latitude", "longitude", "survey_date")
        }
        transect_counts = df.groupby(["latitude", "longitude", "survey_date"], sort=False).size().rename("n_transects_merged")
        df = df.groupby(["latitude", "longitude", "survey_date"], as_index=False, sort=False).agg(agg_spec)
        df["n_transects_merged"] = transect_counts.to_numpy(dtype=np.int32)
    else:
        df["n_transects_merged"] = pd.Series(dtype=np.int32)
    n_after_dedup = len(df)

    # Biological lag matching window [survey_date - 42d, survey_date + 14d] (Peer-Review m5)
    df["lag_window_start"] = df["survey_date"] + pd.Timedelta(days=int(lag_window_days[0]))
    df["lag_window_end"] = df["survey_date"] + pd.Timedelta(days=int(lag_window_days[1]))
    df["el_nino_episode"] = df["survey_date"].apply(assign_el_nino_episode)

    # Assign nearest SCS reef cluster & nearest CRW 0.05 deg pixel within <= 10 km
    clusters = domain["clusters"]
    cluster_centers = {
        cid: (
            0.5 * (float(info["lat_range"][0]) + float(info["lat_range"][1])),
            0.5 * (float(info["lon_range"][0]) + float(info["lon_range"][1])),
        )
        for cid, info in clusters.items()
    }

    if len(df) > 0:
        s_lats = df["latitude"].to_numpy(dtype=np.float64)
        s_lons = df["longitude"].to_numpy(dtype=np.float64)

        if crw_pixels_df is not None and not crw_pixels_df.empty:
            px_lats = crw_pixels_df["latitude"].to_numpy(dtype=np.float64)
            px_lons = crw_pixels_df["longitude"].to_numpy(dtype=np.float64)
            dist_mat = haversine_distance_km(
                s_lats[:, np.newaxis],
                s_lons[:, np.newaxis],
                px_lats[np.newaxis, :],
                px_lons[np.newaxis, :],
            )
            min_idx = np.argmin(dist_mat, axis=1)
            min_dist = dist_mat[np.arange(len(df)), min_idx]
            df["nearest_crw_pixel_key"] = crw_pixels_df["pixel_key"].iloc[min_idx].to_numpy()
            df["nearest_cluster_id"] = crw_pixels_df["cluster_id"].iloc[min_idx].to_numpy()
            df["nearest_reef_pixel_km"] = min_dist
            df["within_10km_reef_pixel"] = min_dist <= float(max_match_radius_km)
        else:
            c_ids = list(cluster_centers.keys())
            c_lats = np.array([cluster_centers[c][0] for c in c_ids], dtype=np.float64)
            c_lons = np.array([cluster_centers[c][1] for c in c_ids], dtype=np.float64)
            dist_mat = haversine_distance_km(
                s_lats[:, np.newaxis],
                s_lons[:, np.newaxis],
                c_lats[np.newaxis, :],
                c_lons[np.newaxis, :],
            )
            min_idx = np.argmin(dist_mat, axis=1)
            min_dist = dist_mat[np.arange(len(df)), min_idx]
            df["nearest_crw_pixel_key"] = ""
            df["nearest_cluster_id"] = [c_ids[i] for i in min_idx]
            df["nearest_reef_pixel_km"] = min_dist
            df["within_10km_reef_pixel"] = min_dist <= float(max_match_radius_km)
    else:
        df["nearest_crw_pixel_key"] = pd.Series(dtype=str)
        df["nearest_cluster_id"] = pd.Series(dtype=str)
        df["nearest_reef_pixel_km"] = pd.Series(dtype=float)
        df["within_10km_reef_pixel"] = pd.Series(dtype=bool)

    df = df.sort_values("survey_date").reset_index(drop=True)
    episode_counts = df["el_nino_episode"].value_counts().to_dict()
    matched_episode_counts = (
        df[df["within_10km_reef_pixel"]]["el_nino_episode"].value_counts().to_dict()
        if len(df) > 0
        else {}
    )

    summary: Dict[str, Any] = {
        "n_initial_records": int(n_initial),
        "n_in_scs_domain": int(n_in_scs),
        "n_after_nonnull_ymd": int(n_after_nonnull_date),
        "n_after_strict_date_qc": int(n_after_strict_date),
        "n_after_site_date_dedup": int(n_after_dedup),
        "n_within_10km_reef_pixel": int(df["within_10km_reef_pixel"].sum()) if len(df) > 0 else 0,
        "n_within_50km_reef_pixel": int((df["nearest_reef_pixel_km"] <= 50.0).sum()) if len(df) > 0 else 0,
        "max_match_radius_km": float(max_match_radius_km),
        "biological_lag_window_days": list(lag_window_days),
        "episode_counts_all_scs": {str(k): int(v) for k, v in episode_counts.items()},
        "episode_counts_within_10km": {str(k): int(v) for k, v in matched_episode_counts.items()},
    }
    return df, summary


def generate_synthetic_gcbd_raw(
    cfg: Dict[str, Any],
    crw_pixels_df: Optional[pd.DataFrame] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate realistic raw GCBD records (including out-of-bounds Phu Quoc & imputed day=15 traps to test QC)."""
    set_all_seeds(seed)
    rng = np.random.default_rng(seed)

    clusters = cfg["domain"]["clusters"]
    episodes = [
        (1998, [5, 6, 7, 8], (35.0, 85.0), 16),
        (2007, [6, 7], (0.0, 8.0), 8),
        (2010, [5, 6, 7, 8], (30.0, 75.0), 18),
        (2014, [5, 7], (0.0, 10.0), 6),
        (2016, [5, 6, 7, 8], (25.0, 80.0), 18),
        (2019, [6, 7, 8], (15.0, 45.0), 10),
        (2020, [6, 7, 8], (20.0, 55.0), 12),
    ]

    records: List[Dict[str, Any]] = []
    sample_idx = 1
    valid_days = [3, 6, 9, 12, 18, 21, 24, 27]

    for yr, months, bleach_range, n_rec in episodes:
        c_keys = list(clusters.keys())
        for _ in range(n_rec):
            cid = c_keys[int(rng.integers(0, len(c_keys)))]
            if crw_pixels_df is not None and not crw_pixels_df.empty:
                sub_px = crw_pixels_df[crw_pixels_df["cluster_id"] == cid]
                chosen = sub_px.iloc[int(rng.integers(0, len(sub_px)))]
                lat = float(chosen["latitude"] + rng.normal(0.0, 0.02))
                lon = float(chosen["longitude"] + rng.normal(0.0, 0.02))
            else:
                c_info = clusters[cid]
                lat = float(rng.uniform(c_info["lat_range"][0], c_info["lat_range"][1]))
                lon = float(rng.uniform(c_info["lon_range"][0], c_info["lon_range"][1]))

            records.append(
                {
                    "Sample_ID": f"GCBD_SCS_{sample_idx:04d}",
                    "Site_Name": f"{cid}_site",
                    "Latitude_Degrees": lat,
                    "Longitude_Degrees": lon,
                    "Date_Year": yr,
                    "Date_Month": int(rng.choice(months)),
                    "Date_Day": int(rng.choice(valid_days)),
                    "Percent_Bleaching": float(rng.uniform(bleach_range[0], bleach_range[1])),
                }
            )
            sample_idx += 1

    # Deliberately inject QC traps:
    # 1. Phu Quoc out-of-domain (~103.95E, must be excluded per M3)
    records.append(
        {
            "Sample_ID": "TRAP_PHU_QUOC",
            "Site_Name": "An_Thoi_Phu_Quoc",
            "Latitude_Degrees": 10.01,
            "Longitude_Degrees": 103.95,
            "Date_Year": 2010,
            "Date_Month": 6,
            "Date_Day": 10,
            "Percent_Bleaching": 48.0,
        }
    )
    # 2. Placeholder day=15 record & missing-month record (must be rejected by Date QC)
    records.append(
        {
            "Sample_ID": "TRAP_DAY15",
            "Site_Name": "Nha_Trang_Imputed",
            "Latitude_Degrees": 12.15,
            "Longitude_Degrees": 109.25,
            "Date_Year": 2016,
            "Date_Month": 6,
            "Date_Day": 15,
            "Percent_Bleaching": 55.0,
        }
    )
    records.append(
        {
            "Sample_ID": "TRAP_NO_MONTH",
            "Site_Name": "Truong_Sa_YearOnly",
            "Latitude_Degrees": 9.5,
            "Longitude_Degrees": 114.2,
            "Date_Year": 1998,
            "Date_Month": np.nan,
            "Date_Day": np.nan,
            "Percent_Bleaching": 70.0,
        }
    )

    return pd.DataFrame(records)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Curate GCBD coral bleaching surveys for SCS case-studies.")
    parser.add_argument("--config", type=str, default=None, help="Path to configs/scs_domain.yaml")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    parser.add_argument("--input-csv", type=str, default=None, help="Path to local raw GCBD CSV/Parquet file")
    parser.add_argument(
        "--gcbd-url",
        type=str,
        default=None,
        help="Optional direct CSV URL override for auto-downloading official GCBD (default: BCO-DMO 773466)",
    )
    parser.add_argument("--synthetic", action="store_true", help="Generate synthetic GCBD records with QC traps")
    parser.add_argument("--raw-dir", type=str, default=None, help="Override raw directory")
    parser.add_argument("--processed-dir", type=str, default=None, help="Override processed directory")
    return parser.parse_args()


def _read_gcbd_csv_clean(csv_path: Path) -> pd.DataFrame:
    """Read raw GCBD CSV, automatically dropping ERDDAP units row if present on line 2."""
    df = pd.read_csv(csv_path, low_memory=False)
    if len(df) > 0:
        first_lat = str(df.iloc[0].get("Latitude_Degrees", df.iloc[0].get("latitude", ""))).lower()
        if "degree" in first_lat or "units" in first_lat:
            df = df.iloc[1:].reset_index(drop=True)
    return df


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

    pixels_path = raw_dir / "crw_reef_pixels.parquet"
    crw_pixels_df = pd.read_parquet(pixels_path) if pixels_path.exists() else None

    if args.synthetic:
        raw_df = generate_synthetic_gcbd_raw(cfg=cfg, crw_pixels_df=crw_pixels_df, seed=seed)
    elif args.input_csv:
        in_path = Path(args.input_csv)
        raw_df = pd.read_parquet(in_path) if in_path.suffix == ".parquet" else _read_gcbd_csv_clean(in_path)
    else:
        default_csv = raw_dir / "gcbd_raw.csv"
        if not default_csv.exists():
            download_gcbd_official_csv(dest_path=default_csv, custom_url=args.gcbd_url)
        raw_df = _read_gcbd_csv_clean(default_csv)

    curated_df, summary = curate_gcbd_records(
        raw_df=raw_df,
        cfg=cfg,
        crw_pixels_df=crw_pixels_df,
        drop_default_day15=True,
        max_match_radius_km=10.0,
        lag_window_days=(-42, 14),
    )

    out_parquet = proc_dir / "gcbd_scs_curated.parquet"
    out_summary = proc_dir / "gcbd_scs_qc_summary.json"
    curated_df.to_parquet(out_parquet, compression="snappy", index=False)
    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("Saved curated SCS GCBD (%d records) -> %s | Summary: %s", len(curated_df), out_parquet, summary)


if __name__ == "__main__":
    main()
