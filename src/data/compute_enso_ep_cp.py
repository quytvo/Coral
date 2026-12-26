"""Strictly causal computation of ENSO diversity indices (E_t0, C_t0) and Nino3.4 from NOAA ERSST v5.

Implements Component 1 (`src/data/compute_enso_ep_cp.py`):
- Downloads or loads monthly NOAA ERSST v5 over the tropical Pacific (`10S-10N, 120E-80W`,
  i.e., `lat: [-10, 10]`, `lon: [120, 280]` in 0..360 deg E coordinates).
- Enforces absolute operational causality prior to `operational_issue_day = 7` of month `t0`:
    * Uses ONLY monthly ERSST v5 fields up to month `t0 - 1` (already published on days 03-06).
    * NEVER uses 3-month running ONI (which leaks `t0` and `t0 + 1`).
    * Removes monthly seasonal climatology and per-gridpoint linear trend strictly inside `<= t0 - 1`.
    * Applies latitude-area weighting `sqrt(cos(lat))` before SVD/EOF extraction on `<= t0 - 1`.
    * Fixes EOF1 & EOF2 spatial polarity deterministically from physical Pacific loading boxes
      so Takahashi et al. (2011) 45-degree rotation is sign-consistent across every walk-forward step:
          E_{t0} = (PC1 - PC2) / sqrt(2)
          C_{t0} = (PC1 + PC2) / sqrt(2)
    * Extracts single-index canonical baselines (`nino34_t0_minus_1`, `pc1_t0_minus_1`) for the
      3-tier H1 ablation (`No-ENSO` vs `Canonical-Nino3.4` vs `EP/CP-Aware`, Peer-Review M5).
"""

from __future__ import annotations

import argparse
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils.config import load_domain_config, resolve_project_path
from src.utils.seed import set_all_seeds

LOGGER = logging.getLogger(__name__)

DEFAULT_ERSST_ERDDAP_BASE = "https://coastwatch.pfeg.noaa.gov/erddap/griddap"
DEFAULT_ERSST_DATASET_ID = "nceiErsstv5"

# Tropical Pacific domain for Takahashi et al. (2011): 10S-10N, 120E-80W (120..280 deg E)
TROPICAL_PACIFIC_LAT = (-10.0, 10.0)
TROPICAL_PACIFIC_LON = (120.0, 280.0)

# Standard Nino3.4 box: 5S-5N, 170W-120W (190..240 deg E)
NINO34_LAT = (-5.0, 5.0)
NINO34_LON = (190.0, 240.0)


def _detrend_linear_causal(matrix: np.ndarray) -> np.ndarray:
    """Remove linear trend along axis 0 (time) from a 2D `(n_months, n_cells)` array using OLS."""
    n_t = matrix.shape[0]
    if n_t < 3:
        return matrix - np.nanmean(matrix, axis=0, keepdims=True)
    t = np.arange(n_t, dtype=np.float64)
    t_centered = t - t.mean()
    denom = float(np.dot(t_centered, t_centered))
    if denom <= 0.0:
        return matrix - np.nanmean(matrix, axis=0, keepdims=True)
    y_mean = np.mean(matrix, axis=0, keepdims=True)
    y_centered = matrix - y_mean
    slope = (t_centered[:, np.newaxis] * y_centered).sum(axis=0, keepdims=True) / denom
    trend = y_mean + slope * t_centered[:, np.newaxis]
    return matrix - trend


def compute_causal_enso_step(
    ersst_months: pd.DatetimeIndex,
    sst_grid: np.ndarray,
    lats: np.ndarray,
    lons_360: np.ndarray,
    nominal_init_date: pd.Timestamp,
) -> Dict[str, Any]:
    """Compute `(E_t0, C_t0, Nino3.4, PC1, PC2)` for issue month `t0` using ONLY months `<= t0 - 1`.

    Parameters
    ----------
    ersst_months : pd.DatetimeIndex
        First-of-month timestamps (`YYYY-MM-01`) for each row in `sst_grid`.
    sst_grid : np.ndarray
        2D array `(n_months, n_wet_cells)` of monthly SST in degrees Celsius over `10S-10N, 120E-80W`.
    lats : np.ndarray
        1D latitude array `(n_wet_cells,)` in degrees North.
    lons_360 : np.ndarray
        1D longitude array `(n_wet_cells,)` in `[0, 360]` degrees East.
    nominal_init_date : pd.Timestamp
        Nominal forecast initialization date `YYYY-MM-01` of month `t0` (issued operationally on `YYYY-MM-07`).
    """
    t0 = pd.Timestamp(nominal_init_date).replace(day=1).normalize()
    cutoff_month = (t0 - pd.DateOffset(months=1)).replace(day=1).normalize()

    hist_mask = ersst_months <= cutoff_month
    n_hist = int(np.sum(hist_mask))
    if n_hist < 24:
        raise ValueError(
            f"Insufficient causal ERSST v5 history (<= {cutoff_month.date()}): got {n_hist} months, need >= 24."
        )

    months_sub = ersst_months[hist_mask]
    sst_sub = np.asarray(sst_grid[hist_mask], dtype=np.float64)

    # Verify latest available month is indeed t0 - 1
    if months_sub[-1] != cutoff_month:
        raise ValueError(
            f"Expected latest causal ERSST month to be {cutoff_month.date()}, got {months_sub[-1].date()}"
        )

    # 1. Remove monthly seasonal cycle strictly on <= t0 - 1
    cal_months = months_sub.month.to_numpy()
    anom = np.empty_like(sst_sub)
    for m in range(1, 13):
        idx = cal_months == m
        if np.any(idx):
            anom[idx] = sst_sub[idx] - np.mean(sst_sub[idx], axis=0, keepdims=True)
        else:
            anom[idx] = 0.0

    # 2. Remove linear warming trend strictly on <= t0 - 1
    anom_detrended = _detrend_linear_causal(anom)

    # 3. Extract causal Nino3.4_{t0-1} (area-weighted over 5S-5N, 190E-240E)
    cos_weights = np.cos(np.deg2rad(lats))
    nino34_mask = (
        (lats >= NINO34_LAT[0])
        & (lats <= NINO34_LAT[1])
        & (lons_360 >= NINO34_LON[0])
        & (lons_360 <= NINO34_LON[1])
    )
    if not np.any(nino34_mask):
        raise ValueError("No valid ocean cells found inside Nino3.4 box [5S-5N, 190E-240E].")

    w_n34 = cos_weights[nino34_mask]
    nino34_series = (anom_detrended[:, nino34_mask] * w_n34[np.newaxis, :]).sum(axis=1) / np.sum(w_n34)
    nino34_std_denom = float(np.std(nino34_series, ddof=1))
    nino34_last_c = float(nino34_series[-1])
    nino34_last_std = float(nino34_last_c / nino34_std_denom) if nino34_std_denom > 1e-12 else 0.0

    # 4. Area-weighted SVD for EOF1 and EOF2 on <= t0 - 1
    sqrt_w = np.sqrt(np.clip(cos_weights, 0.0, None))
    weighted_anom = anom_detrended * sqrt_w[np.newaxis, :]
    _, s_vals, vt = np.linalg.svd(weighted_anom, full_matrices=False)

    eof1 = vt[0].copy()
    eof2 = vt[1].copy()

    # Deterministic physical polarity anchoring (Takahashi et al., 2011):
    # - EOF1 > 0 in canonical central-eastern equatorial Pacific (5S-5N, 190E-270E)
    eq_mask = (lats >= -5.0) & (lats <= 5.0)
    canon_mask = eq_mask & (lons_360 >= 190.0) & (lons_360 <= 270.0)
    if np.mean(eof1[canon_mask]) < 0.0:
        eof1 = -eof1

    # - EOF2 > 0 in Central Pacific (160E-210E) minus Far Eastern Pacific (245E-280E)
    #   so E = (PC1 - PC2)/sqrt(2) peaks in Eastern Pacific and C = (PC1 + PC2)/sqrt(2) peaks in Central Pacific
    cp_box = eq_mask & (lons_360 >= 160.0) & (lons_360 <= 210.0)
    ep_box = eq_mask & (lons_360 >= 245.0) & (lons_360 <= 280.0)
    if (np.mean(eof2[cp_box]) - np.mean(eof2[ep_box])) < 0.0:
        eof2 = -eof2

    pc1_raw = weighted_anom @ eof1
    pc2_raw = weighted_anom @ eof2

    pc1_sd = float(np.std(pc1_raw, ddof=1))
    pc2_sd = float(np.std(pc2_raw, ddof=1))
    pc1_norm = pc1_raw / pc1_sd if pc1_sd > 1e-12 else np.zeros_like(pc1_raw)
    pc2_norm = pc2_raw / pc2_sd if pc2_sd > 1e-12 else np.zeros_like(pc2_raw)

    pc1_last = float(pc1_norm[-1])
    pc2_last = float(pc2_norm[-1])

    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    e_t0 = float((pc1_last - pc2_last) * inv_sqrt2)
    c_t0 = float((pc1_last + pc2_last) * inv_sqrt2)

    total_var = float(np.sum(s_vals**2))
    var_exp_1 = float((s_vals[0] ** 2) / total_var) if total_var > 0 else 0.0
    var_exp_2 = float((s_vals[1] ** 2) / total_var) if total_var > 0 else 0.0

    # Regime label for stratified SHAP / Error Analysis
    if e_t0 >= 0.8 and e_t0 > c_t0:
        enso_regime = "EP_El_Nino"
    elif c_t0 >= 0.8 and c_t0 >= e_t0:
        enso_regime = "CP_El_Nino"
    elif nino34_last_std <= -0.8:
        enso_regime = "La_Nina"
    else:
        enso_regime = "Neutral_or_Moderate"

    issue_day = 7
    issue_date = t0.replace(day=issue_day)

    return {
        "nominal_init_date": t0,
        "issue_date": issue_date,
        "ersst_latest_used_month": cutoff_month,
        "n_causal_hist_months": n_hist,
        "E_t0": e_t0,
        "C_t0": c_t0,
        "nino34_t0_minus_1": nino34_last_c,
        "nino34_std_t0_minus_1": nino34_last_std,
        "pc1_t0_minus_1": pc1_last,
        "pc2_t0_minus_1": pc2_last,
        "eof1_var_explained": var_exp_1,
        "eof2_var_explained": var_exp_2,
        "enso_regime": enso_regime,
    }


def compute_causal_enso_table_from_grid(
    ersst_months: pd.DatetimeIndex,
    sst_grid: np.ndarray,
    lats: np.ndarray,
    lons_360: np.ndarray,
    start_year: int = 1985,
    end_year: int = 2025,
    operational_issue_day: int = 7,
) -> pd.DataFrame:
    """Compute strictly causal monthly ENSO indices across `start_year..end_year`."""
    init_dates = pd.date_range(f"{start_year}-01-01", f"{end_year}-12-01", freq="MS")
    rows: List[Dict[str, Any]] = []
    for t0 in init_dates:
        rec = compute_causal_enso_step(
            ersst_months=ersst_months,
            sst_grid=sst_grid,
            lats=lats,
            lons_360=lons_360,
            nominal_init_date=t0,
        )
        rec["issue_date"] = t0.replace(day=operational_issue_day)
        rows.append(rec)
    return pd.DataFrame(rows)


def fetch_ersst_v5_erddap(
    start_hist_year: int = 1950,
    end_year: int = 2025,
    erddap_base: str = DEFAULT_ERSST_ERDDAP_BASE,
    dataset_id: str = DEFAULT_ERSST_DATASET_ID,
) -> Tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray]:
    """Download monthly NOAA ERSST v5 tropical Pacific subset (`10S-10N, 120E-280E`) with auto-clamped bounds."""
    # Query ERDDAP info metadata to clamp end date safely to latest published ERSST v5 month
    t_end_ts = pd.Timestamp(f"{end_year}-12-01")
    try:
        info_url = f"{erddap_base.replace('/griddap', '/info')}/{dataset_id}/index.csv"
        with urllib.request.urlopen(info_url, timeout=45) as resp:
            info_df = pd.read_csv(resp)
        sub_end = info_df[(info_df["Variable Name"] == "NC_GLOBAL") & (info_df["Attribute Name"] == "time_coverage_end")]
        if not sub_end.empty:
            ds_end = pd.Timestamp(str(sub_end["Value"].iloc[0]).strip()).tz_localize(None).replace(day=1).normalize()
            t_end_ts = min(t_end_ts, ds_end)
    except Exception as exc:
        LOGGER.warning("Could not query ERSST v5 metadata bounds (using default end=%s): %s", t_end_ts.date(), exc)

    t_slice = f"[({start_hist_year}-01-01T00:00:00Z):1:({t_end_ts.strftime('%Y-%m-%d')}T00:00:00Z)]"
    depth_slice = "[(0.0):1:(0.0)]"
    lat_slice = f"[({TROPICAL_PACIFIC_LAT[0]:.1f}):1:({TROPICAL_PACIFIC_LAT[1]:.1f})]"
    lon_slice = f"[({TROPICAL_PACIFIC_LON[0]:.1f}):1:({TROPICAL_PACIFIC_LON[1]:.1f})]"
    query = f"sst{t_slice}{depth_slice}{lat_slice}{lon_slice}"
    url = f"{erddap_base}/{dataset_id}.csv?{urllib.parse.quote(query, safe='[],:()')}"

    LOGGER.info("Downloading NOAA ERSST v5 (%d..%s) from ERDDAP...", start_hist_year, t_end_ts.strftime("%Y-%m"))
    df: Optional[pd.DataFrame] = None
    last_exc: Optional[Exception] = None
    for attempt in range(1, 6):
        try:
            with urllib.request.urlopen(url, timeout=180) as resp:
                df = pd.read_csv(resp, skiprows=[1])
            break
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="ignore")[:300].replace("\n", " ")
            except Exception:
                pass
            if exc.code in (400, 404):
                raise RuntimeError(f"ERSST v5 ERDDAP HTTP {exc.code} for {url} | Server message: {body}") from exc
            last_exc = exc
            if attempt >= 5:
                break
            sleep_sec = 3.0 * (2.0 ** (attempt - 1))
            LOGGER.warning("ERSST v5 ERDDAP HTTP %d (attempt %d/5): %s. Retrying in %.1fs...", exc.code, attempt, body, sleep_sec)
            time.sleep(sleep_sec)
        except (urllib.error.URLError, TimeoutError, OSError, pd.errors.EmptyDataError) as exc:
            last_exc = exc
            if attempt >= 5:
                break
            sleep_sec = 3.0 * (2.0 ** (attempt - 1))
            LOGGER.warning("ERSST v5 ERDDAP failed (attempt %d/5): %s. Retrying in %.1fs...", attempt, exc, sleep_sec)
            time.sleep(sleep_sec)
    if df is None:
        raise RuntimeError(f"ERSST v5 ERDDAP download failed after 5 attempts: {url}") from last_exc

    df.columns = [c.strip() for c in df.columns]
    df["month_date"] = pd.to_datetime(df["time"]).dt.tz_localize(None).dt.to_period("M").dt.to_timestamp()
    df["cell_id"] = df["latitude"].round(1).astype(str) + "_" + df["longitude"].round(1).astype(str)

    piv = df.pivot(index="month_date", columns="cell_id", values="sst").sort_index()
    valid_cols = piv.columns[piv.notna().all(axis=0)]
    piv = piv[valid_cols]

    meta = df.groupby("cell_id")[["latitude", "longitude"]].first().reindex(valid_cols)
    lats = meta["latitude"].to_numpy(dtype=np.float64)
    lons_360 = np.mod(meta["longitude"].to_numpy(dtype=np.float64), 360.0)
    return pd.DatetimeIndex(piv.index), piv.to_numpy(dtype=np.float64), lats, lons_360


def generate_synthetic_ersst_v5_grid(
    seed: int = 42,
    start_hist_year: int = 1950,
    end_year: int = 2025,
) -> Tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray]:
    """Generate deterministic tropical Pacific 2 deg ERSST v5 field reproducing EP & CP El Nino peaks."""
    set_all_seeds(seed)
    rng = np.random.default_rng(seed)

    lat_vals = np.arange(-10.0, 10.1, 2.0)
    lon_vals = np.arange(120.0, 280.1, 2.0)
    lon_mesh, lat_mesh = np.meshgrid(lon_vals, lat_vals)
    lats = lat_mesh.ravel()
    lons_360 = lon_mesh.ravel()

    months = pd.date_range(f"{start_hist_year}-01-01", f"{end_year}-12-01", freq="MS")
    n_m = len(months)
    m_num = months.month.to_numpy(dtype=np.float64)
    yr_frac = months.year.to_numpy(dtype=np.float64) + (m_num - 0.5) / 12.0

    # Spatial warm-pool to cold-tongue background + seasonal cycle
    base_spatial = (
        28.5
        - 3.2 * (np.maximum(0.0, (lons_360 - 120.0) / 160.0)) ** 1.4
        - 0.015 * (lats**2)
    )
    seasonal = (
        0.9
        * np.cos(2.0 * np.pi * (m_num[:, np.newaxis] - 3.5) / 12.0)
        * ((lons_360[np.newaxis, :] - 120.0) / 160.0)
    )
    trend = 0.012 * (yr_frac[:, np.newaxis] - 1985.0)

    # Spatial pattern for Eastern Pacific (EP) warming vs Central Pacific (CP) Modoki warming
    eq_gauss = np.exp(-0.5 * (lats / 4.5) ** 2)
    ep_pattern = eq_gauss * np.exp(-0.5 * ((lons_360 - 255.0) / 24.0) ** 2)
    cp_pattern = eq_gauss * (
        np.exp(-0.5 * ((lons_360 - 195.0) / 22.0) ** 2)
        - 0.35 * np.exp(-0.5 * ((lons_360 - 265.0) / 16.0) ** 2)
    )

    e_amp = np.zeros(n_m, dtype=np.float64)
    c_amp = np.zeros(n_m, dtype=np.float64)

    # Canonical EP peaks (1982-83, 1997-98, 2015-16, 2023-24) & CP peaks (1994-95, 2004-05, 2009-10, 2018-19)
    ep_events = [(1983.0, 2.8), (1987.5, 1.3), (1998.0, 3.2), (2016.0, 2.9), (2023.9, 2.1)]
    cp_events = [(1991.9, 1.5), (1994.9, 1.6), (2002.9, 1.5), (2004.9, 1.7), (2010.0, 2.2), (2019.1, 1.5)]
    lanina_events = [(1989.0, -1.8), (1999.5, -1.7), (2008.0, -1.6), (2011.0, -1.8), (2021.5, -1.5)]

    for center, amp in ep_events:
        e_amp += amp * np.exp(-0.5 * ((yr_frac - center) / 0.45) ** 2)
    for center, amp in cp_events:
        c_amp += amp * np.exp(-0.5 * ((yr_frac - center) / 0.45) ** 2)
    for center, amp in lanina_events:
        e_amp += 0.55 * amp * np.exp(-0.5 * ((yr_frac - center) / 0.55) ** 2)
        c_amp += 0.65 * amp * np.exp(-0.5 * ((yr_frac - center) / 0.55) ** 2)

    # Add realistic red-noise background variability to both modes + grid noise
    for idx in range(1, n_m):
        e_amp[idx] += 0.35 * rng.normal()
        c_amp[idx] += 0.35 * rng.normal()

    sst_grid = (
        base_spatial[np.newaxis, :]
        + seasonal
        + trend
        + e_amp[:, np.newaxis] * ep_pattern[np.newaxis, :]
        + c_amp[:, np.newaxis] * cp_pattern[np.newaxis, :]
        + rng.normal(0.0, 0.12, size=(n_m, len(lats)))
    )
    return months, sst_grid, lats, lons_360


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute strictly causal (E_t0, C_t0) & Nino3.4 from NOAA ERSST v5.")
    parser.add_argument("--config", type=str, default=None, help="Path to configs/scs_domain.yaml")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    parser.add_argument("--start-year", type=int, default=None, help="Override start year (default 1985)")
    parser.add_argument("--end-year", type=int, default=None, help="Override end year (default 2025)")
    parser.add_argument("--hist-start-year", type=int, default=1950, help="Historical burn-in year for ERSST v5")
    parser.add_argument("--synthetic", action="store_true", help="Use deterministic synthetic ERSST v5 field")
    parser.add_argument("--output-dir", type=str, default=None, help="Override raw output directory")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    cfg = load_domain_config(args.config)
    seed = int(args.seed if args.seed is not None else cfg["project"]["default_seed"])
    set_all_seeds(seed)

    t_cfg = cfg["temporal_protocol"]
    start_year = int(args.start_year if args.start_year is not None else t_cfg["start_year"])
    end_year = int(args.end_year if args.end_year is not None else t_cfg["end_year"])
    issue_day = int(t_cfg["operational_issue_day"])

    raw_dir = resolve_project_path(args.output_dir or cfg["paths"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        months, sst_grid, lats, lons_360 = generate_synthetic_ersst_v5_grid(
            seed=seed,
            start_hist_year=args.hist_start_year,
            end_year=end_year,
        )
    else:
        months, sst_grid, lats, lons_360 = fetch_ersst_v5_erddap(
            start_hist_year=args.hist_start_year,
            end_year=end_year,
        )

    grid_df = pd.DataFrame(sst_grid, index=months)
    grid_df.index.name = "month_date"
    raw_grid_out = raw_dir / "ersst_v5_tropical_pacific.parquet"
    meta_out = raw_dir / "ersst_v5_grid_coords.parquet"
    grid_df.reset_index().to_parquet(raw_grid_out, compression="snappy", index=False)
    pd.DataFrame({"cell_idx": np.arange(len(lats)), "latitude": lats, "longitude_360": lons_360}).to_parquet(
        meta_out, compression="snappy", index=False
    )

    enso_df = compute_causal_enso_table_from_grid(
        ersst_months=months,
        sst_grid=sst_grid,
        lats=lats,
        lons_360=lons_360,
        start_year=start_year,
        end_year=end_year,
        operational_issue_day=issue_day,
    )
    out_path = raw_dir / "enso_ep_cp_causal.parquet"
    enso_df.to_parquet(out_path, compression="snappy", index=False)
    LOGGER.info("Saved strictly causal ENSO EP/CP table (%d monthly issues) -> %s", len(enso_df), out_path)


if __name__ == "__main__":
    main()
