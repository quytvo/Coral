"""Pillar 1: Land-Sea-Mask-Aware IDW & Member-wise Causal Online Quantile Delta Mapping (QDM).

Implements Component 2 (`src/calibration_qdm/memberwise_qdm.py`):
- Land-Sea-Mask-Aware Ocean Interpolation (`masked_idw_nodes_to_clusters`, Peer-Review M3):
  Interpolates strictly over valid (`non-NaN`) wet `1.0 deg` ocean grid points so coastal Vietnam
  reef clusters (`nha_trang_ninh_thuan`, `cu_lao_cham_ly_son`) never inherit `NaN` from land corners.
- Stratified Causal Online QDM by `(cluster_id, init_month, lead_window +-15 days)` (Cannon et al., 2015;
  Peer-Review M1 & M4):
    x_hat_{m, QDM}(t) = F_{o, hist}^{-1}(F_{s, proj}^{(t0)}(x_m(t)))
                      + [x_m(t) - F_{s, hist}^{-1}(F_{s, proj}^{(t0)}(x_m(t)))]
    1. Reference distributions `F_{o, hist}` (CRW) and `F_{s, hist}` (SEAS5) are anchored on the
       historical baseline `1985-2004` (`20 years * 25 members = 500` year-member trajectories per
       month and `+-15` day lead window), strictly filtered by `nominal_init_date < t0` and
       `valid_date <= t_issue` so OOF calibration steps inside `<= 2004` remain 100% causal.
    2. Current forecast CDF `F_{s, proj}^{(t0)}` is estimated on a purely past/current trailing
       12-year window `[t0 - 11y, t0]` (`12 seasons * 25 members = 300` year-member trajectories,
       with `valid_date <= t_issue` on all prior runs) plus smooth semi-parametric exponential
       tail extrapolation beyond `[0.05, 0.95]` so record marine heatwaves never clip or saturate.
    3. Directly supports `Stationary-QM` (`method="stationary_qm"`, where `F_{s, proj} == F_{s, hist}`
       and trend delta `Delta == 0`) to benchmark the empirical value of QDM's warming-trend term `Delta`.
- Computes daily `HotSpot` and `Delta_DHW_{QDM, m}(t_issue, h)` on EACH individual member `m in 0..24`
  BEFORE ensemble aggregation (preventing Jensen's inequality smoothing), outputting:
  `qdm_dhw_mean`, `qdm_dhw_q50`, `qdm_dhw_q90`, `qdm_dhw_spread`, `qdm_prob_ge4_raw`, `qdm_prob_ge8_raw`
  (alongside pure future-increment summaries `qdm_delta_dhw_*`).
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.data.build_causal_dataset import extract_tiny_sample_panel
from src.data.download_seas5 import masked_idw_interpolate
from src.utils.config import load_domain_config, resolve_project_path
from src.utils.seed import set_all_seeds

LOGGER = logging.getLogger(__name__)

# Lead-day bin centers (days from nominal_init_date) with +-15 day historical pooling support (M1)
LEAD_BIN_CENTERS: Tuple[int, ...] = (10, 20, 30, 40, 50, 60, 70, 80, 90)
LEAD_HALF_WINDOW_DAYS: int = 15


def masked_idw_nodes_to_clusters(
    cfg: Dict[str, Any],
    node_lats: np.ndarray,
    node_lons: np.ndarray,
    node_values: np.ndarray,
    power: float = 2.0,
    max_radius_km: float = 280.0,
) -> Tuple[List[str], np.ndarray]:
    """Interpolate `1.0 deg` ocean grid arrays (`(..., n_nodes)`) to the 5 SCS reef clusters via Masked IDW."""
    clusters = cfg["domain"]["clusters"]
    cluster_ids = list(clusters.keys())
    target_lats = np.array(
        [0.5 * (float(clusters[c]["lat_range"][0]) + float(clusters[c]["lat_range"][1])) for c in cluster_ids],
        dtype=np.float64,
    )
    target_lons = np.array(
        [0.5 * (float(clusters[c]["lon_range"][0]) + float(clusters[c]["lon_range"][1])) for c in cluster_ids],
        dtype=np.float64,
    )
    interp = masked_idw_interpolate(
        node_lats=node_lats,
        node_lons=node_lons,
        node_values=node_values,
        target_lats=target_lats,
        target_lons=target_lons,
        power=power,
        max_radius_km=max_radius_km,
    )
    return cluster_ids, interp


@dataclass(frozen=True)
class SemiParametricEmpiricalDistribution:
    """Monotone empirical distribution on `[0.05, 0.95]` with continuous exponential tails outside `[0.05, 0.95]`.

    Guarantees exact invertibility `icdf(cdf(x)) == x` across `(-inf, +inf)` and prevents saturation/clamping
    when extreme El Nino SST anomalies exceed historical or 12-year trailing maxima (Peer-Review M1).
    """

    tau_knots: np.ndarray
    val_knots: np.ndarray
    q05: float
    q95: float
    sigma_low: float
    sigma_high: float

    @classmethod
    def fit(cls, samples: np.ndarray, n_interior_knots: int = 181, min_tail_scale: float = 0.05) -> "SemiParametricEmpiricalDistribution":
        arr = np.asarray(samples, dtype=np.float64).ravel()
        arr = arr[~np.isnan(arr)]
        if arr.size == 0:
            raise ValueError("Cannot fit SemiParametricEmpiricalDistribution on empty/all-NaN sample.")

        if arr.size == 1:
            v = float(arr[0])
            knots_t = np.linspace(0.05, 0.95, 11)
            knots_v = v + (knots_t - 0.50) * 1e-3
            return cls(
                tau_knots=knots_t,
                val_knots=knots_v,
                q05=float(knots_v[0]),
                q95=float(knots_v[-1]),
                sigma_low=float(min_tail_scale),
                sigma_high=float(min_tail_scale),
            )

        tau_grid = np.linspace(0.05, 0.95, int(n_interior_knots))
        val_grid = np.quantile(arr, tau_grid)
        # Ensure strict tiny monotonicity in flat tie regions so cdf/icdf are strictly invertible
        eps_slope = 1e-9 * np.arange(len(val_grid), dtype=np.float64)
        val_grid = np.maximum.accumulate(val_grid) + eps_slope

        q01 = float(np.quantile(arr, 0.01))
        q05 = float(val_grid[0])
        q95 = float(val_grid[-1])
        q99 = float(np.quantile(arr, 0.99))

        denom_ln = -float(np.log(0.01 / 0.05))  # ln(5) ~= 1.6094379
        sigma_low = max((q05 - q01) / denom_ln, float(min_tail_scale))
        sigma_high = max((q99 - q95) / denom_ln, float(min_tail_scale))

        return cls(
            tau_knots=tau_grid,
            val_knots=val_grid,
            q05=q05,
            q95=q95,
            sigma_low=float(sigma_low),
            sigma_high=float(sigma_high),
        )

    def cdf(self, x: np.ndarray) -> np.ndarray:
        """Evaluate continuous CDF `F(x) in (0, 1)` with exponential tails outside `[q05, q95]`."""
        x_arr = np.asarray(x, dtype=np.float64)
        tau_mid = np.interp(x_arr, self.val_knots, self.tau_knots)

        # Lower exponential tail: x < q05 -> tau in (0, 0.05)
        low_mask = x_arr < self.q05
        # Upper exponential tail: x > q95 -> tau in (0.95, 1)
        high_mask = x_arr > self.q95

        out = tau_mid.copy()
        if np.any(low_mask):
            z_low = np.clip((self.q05 - x_arr[low_mask]) / self.sigma_low, 0.0, 60.0)
            out[low_mask] = 0.05 * np.exp(-z_low)
        if np.any(high_mask):
            z_high = np.clip((x_arr[high_mask] - self.q95) / self.sigma_high, 0.0, 60.0)
            out[high_mask] = 1.0 - 0.05 * np.exp(-z_high)

        return np.clip(out, 1e-12, 1.0 - 1e-12)

    def icdf(self, tau: np.ndarray) -> np.ndarray:
        """Evaluate inverse CDF `F^{-1}(tau)` matching `cdf` analytically across `(0, 1)`."""
        t_arr = np.clip(np.asarray(tau, dtype=np.float64), 1e-12, 1.0 - 1e-12)
        val_mid = np.interp(t_arr, self.tau_knots, self.val_knots)

        low_mask = t_arr < 0.05
        high_mask = t_arr > 0.95

        out = val_mid.copy()
        if np.any(low_mask):
            out[low_mask] = self.q05 + self.sigma_low * np.log(t_arr[low_mask] / 0.05)
        if np.any(high_mask):
            out[high_mask] = self.q95 - self.sigma_high * np.log((1.0 - t_arr[high_mask]) / 0.05)

        return out


def assign_nearest_lead_center(lead_days: np.ndarray, centers: Sequence[int] = LEAD_BIN_CENTERS) -> np.ndarray:
    """Assign each forecast `lead_day` (`1..96`) to its nearest stratification center (`10, 20, ..., 90`)."""
    ld = np.asarray(lead_days, dtype=np.int32)
    c_arr = np.asarray(centers, dtype=np.int32)
    idx = np.argmin(np.abs(ld[:, np.newaxis] - c_arr[np.newaxis, :]), axis=1)
    return c_arr[idx]


class CausalOnlineQDM:
    """Stratified Member-wise Causal Online Quantile Delta Mapping (`12-year` trailing projection window).

    Supports both `"causal_qdm"` (trend-preserving) and `"stationary_qm"` (stationary benchmark) modes.
    """

    def __init__(
        self,
        ref_years: Tuple[int, int] = (1985, 2004),
        trailing_window_years: int = 12,
        lead_centers: Sequence[int] = LEAD_BIN_CENTERS,
        lead_half_window_days: int = LEAD_HALF_WINDOW_DAYS,
        use_tail_extrapolation: bool = True,
    ) -> None:
        self.ref_years = (int(ref_years[0]), int(ref_years[1]))
        self.trailing_window_years = int(trailing_window_years)
        self.lead_centers = tuple(int(c) for c in lead_centers)
        self.lead_half_window_days = int(lead_half_window_days)
        self.use_tail_extrapolation = bool(use_tail_extrapolation)

    @staticmethod
    def _empirical_clamped_cdf(samples: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Standard empirical CDF with Hazen plotting positions clamped to empirical [min, max]."""
        s = np.sort(np.asarray(samples, dtype=np.float64).ravel())
        s = s[~np.isnan(s)]
        if s.size == 0:
            return np.full_like(x, 0.5, dtype=np.float64)
        p = (np.arange(1, s.size + 1, dtype=np.float64) - 0.5) / s.size
        return np.interp(np.asarray(x, dtype=np.float64), s, p, left=float(p[0]), right=float(p[-1]))

    @staticmethod
    def _empirical_clamped_icdf(samples: np.ndarray, tau: np.ndarray) -> np.ndarray:
        """Standard empirical inverse CDF clamped to empirical [min, max] (no parametric tail extrapolation)."""
        s = np.sort(np.asarray(samples, dtype=np.float64).ravel())
        s = s[~np.isnan(s)]
        if s.size == 0:
            return np.zeros_like(tau, dtype=np.float64)
        p = (np.arange(1, s.size + 1, dtype=np.float64) - 0.5) / s.size
        return np.interp(np.asarray(tau, dtype=np.float64), p, s, left=float(s[0]), right=float(s[-1]))

    @staticmethod
    def _adjacent_months(month: int) -> Tuple[int, int, int]:
        prev_m = 12 if month == 1 else month - 1
        next_m = 1 if month == 12 else month + 1
        return (prev_m, month, next_m)

    def calibrate_single_issue(
        self,
        cluster_seas5_df: pd.DataFrame,
        cluster_crw_sst_series: pd.Series,
        nominal_init_date: pd.Timestamp,
        issue_date: pd.Timestamp,
        member_cols: Sequence[str],
        method: str = "causal_qdm",
    ) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """Calibrate all 25 member trajectories for a single `(cluster_id, issue_date)` forecast run.

        Enforces strict operational causality at `issue_date`:
        - Never accesses CRW observations with `date > issue_date`.
        - Never accesses SEAS5 runs with `issue_date > current_issue_date` (`nominal_init_date > t0`),
          nor any prior-run step with `valid_date > current_issue_date`.

        Returns
        -------
        curr_run_df : pd.DataFrame
            Sorted forecast run slice (`lead_day` ascending) for `(cluster_id, nominal_init_date)`.
        calibrated_sst : np.ndarray
            Calibrated member SST array of shape `(n_forecast_days, 25)` in degrees Celsius.
        delta_term : np.ndarray
            Trend-preserving QDM delta term `x_m(t) - F_{s, hist}^{-1}(F_{s, proj}(x_m(t)))` of shape `(n_forecast_days, 25)`
            (identically `0.0` when `method == "stationary_qm"`).
        """
        if method not in ("causal_qdm", "stationary_qm", "mva", "standard_qdm"):
            raise ValueError(
                f"method must be one of ('causal_qdm', 'stationary_qm', 'mva', 'standard_qdm'), got {method!r}"
            )

        t0 = pd.Timestamp(nominal_init_date).normalize()
        t_issue = pd.Timestamp(issue_date).normalize()
        target_month = int(t0.month)

        curr_mask = cluster_seas5_df["nominal_init_date"] == t0
        curr_run = cluster_seas5_df.loc[curr_mask].sort_values("lead_day").reset_index(drop=True)
        if curr_run.empty:
            raise ValueError(f"No SEAS5 forecast trajectory found for nominal_init_date={t0.date()}.")

        raw_curr_sst = curr_run[list(member_cols)].to_numpy(dtype=np.float64)  # (n_days, 25)
        curr_leads = curr_run["lead_day"].to_numpy(dtype=np.int32)
        assigned_centers = assign_nearest_lead_center(curr_leads, self.lead_centers)

        # Standard offline QDM (Cannon et al., 2015): centered symmetric window, no lead-time stratification,
        # clamped empirical CDF/iCDF (explicitly non-causal reference benchmark for Pillar 1 ablation).
        if method == "standard_qdm":
            ref_y0, ref_y1 = self.ref_years
            ref_pool_std = cluster_seas5_df[
                (cluster_seas5_df["init_year"] >= ref_y0)
                & (cluster_seas5_df["init_year"] <= ref_y1)
                & (cluster_seas5_df["init_month"] == target_month)
            ]
            if ref_pool_std.empty:
                ref_pool_std = cluster_seas5_df[cluster_seas5_df["init_month"] == target_month]

            half_w = self.trailing_window_years // 2
            proj_pool_std = cluster_seas5_df[
                (cluster_seas5_df["init_year"] >= int(t0.year) - half_w)
                & (cluster_seas5_df["init_year"] <= int(t0.year) + half_w)
                & (cluster_seas5_df["init_month"] == target_month)
            ]
            if proj_pool_std.empty:
                proj_pool_std = curr_run

            obs_dates_std = pd.DatetimeIndex(ref_pool_std["valid_date"].unique())
            obs_vals_std = cluster_crw_sst_series.reindex(obs_dates_std).dropna().to_numpy(dtype=np.float64)
            s_hist_std = ref_pool_std[list(member_cols)].to_numpy(dtype=np.float64).ravel()
            s_proj_std = proj_pool_std[list(member_cols)].to_numpy(dtype=np.float64).ravel()

            if obs_vals_std.size == 0 or s_hist_std.size == 0:
                return curr_run, raw_curr_sst.copy(), np.zeros_like(raw_curr_sst, dtype=np.float64)

            tau_proj_std = self._empirical_clamped_cdf(s_proj_std, raw_curr_sst)
            delta_std = raw_curr_sst - self._empirical_clamped_icdf(s_hist_std, tau_proj_std)
            cal_std = self._empirical_clamped_icdf(obs_vals_std, tau_proj_std) + delta_std
            return curr_run, cal_std, delta_std

        # Strictly causal prior SEAS5 pool: nominal_init_date < t0 AND valid_date <= t_issue
        prior_pool = cluster_seas5_df[
            (cluster_seas5_df["nominal_init_date"] < t0) & (cluster_seas5_df["valid_date"] <= t_issue)
        ]

        # Reference historical pool: ref_start <= init_year <= ref_end within strictly settled prior_pool
        ref_y0, ref_y1 = self.ref_years
        ref_same_month = prior_pool[
            (prior_pool["init_year"] >= ref_y0)
            & (prior_pool["init_year"] <= ref_y1)
            & (prior_pool["init_month"] == target_month)
        ]
        if ref_same_month["init_year"].nunique() >= 2:
            ref_pool = ref_same_month
        else:
            # Early burn-in fallback (e.g. 1985-1986 before 2 prior same-month years exist): adjacent seasonal months < t0
            adj_months = self._adjacent_months(target_month)
            ref_adj = prior_pool[prior_pool["init_month"].isin(adj_months)]
            ref_pool = ref_adj if not ref_adj.empty else prior_pool

        # Trailing 12-year projection pool `[t0.year - 11, t0.year]` (12 runs * 25 members = 300 trajectories)
        proj_y0 = int(t0.year) - self.trailing_window_years + 1
        prior_proj_same_month = prior_pool[
            (prior_pool["init_year"] >= proj_y0) & (prior_pool["init_month"] == target_month)
        ]
        # Current run `t0` is already published on `t_issue`, so combine prior trailing runs + current run `t0`
        proj_pool = pd.concat([prior_proj_same_month, curr_run], ignore_index=True)

        # Strictly causal observed CRW lookup (`date <= t_issue` ONLY)
        causal_crw = cluster_crw_sst_series.loc[cluster_crw_sst_series.index <= t_issue]

        calibrated = np.empty_like(raw_curr_sst, dtype=np.float64)
        deltas = np.zeros_like(raw_curr_sst, dtype=np.float64)

        # If at the very first issue date (1985-01-07) there are zero prior SEAS5 runs, return raw SST safely
        if ref_pool.empty or causal_crw.empty:
            return curr_run, raw_curr_sst.copy(), deltas

        for center in np.unique(assigned_centers):
            c_int = int(center)
            lead_low = c_int - self.lead_half_window_days
            lead_high = c_int + self.lead_half_window_days
            target_row_mask = assigned_centers == c_int

            ref_win = ref_pool[(ref_pool["lead_day"] >= lead_low) & (ref_pool["lead_day"] <= lead_high)]
            if ref_win.empty:
                ref_win = ref_pool

            # Pair historical SEAS5 reference window dates with observed CRW SST (all valid_date <= t_issue!)
            obs_dates = pd.DatetimeIndex(ref_win["valid_date"].unique())
            obs_vals = causal_crw.reindex(obs_dates).dropna().to_numpy(dtype=np.float64)
            if obs_vals.size == 0:
                obs_vals = causal_crw.to_numpy(dtype=np.float64)

            s_hist_vals = ref_win[list(member_cols)].to_numpy(dtype=np.float64).ravel()
            x_curr = raw_curr_sst[target_row_mask, :]

            if method == "mva":
                # Simple causal Mean-Variance Adjustment (linear location-scale shift only)
                mu_o = float(np.nanmean(obs_vals))
                sd_o = float(np.nanstd(obs_vals, ddof=1)) if obs_vals.size > 1 else 1.0
                mu_s = float(np.nanmean(s_hist_vals))
                sd_s = float(np.nanstd(s_hist_vals, ddof=1)) if s_hist_vals.size > 1 else 1.0
                scale = (sd_o / sd_s) if sd_s > 1e-6 else 1.0
                calibrated[target_row_mask, :] = mu_o + scale * (x_curr - mu_s)
                deltas[target_row_mask, :] = 0.0
                continue

            if method == "stationary_qm":
                if self.use_tail_extrapolation:
                    f_o_hist = SemiParametricEmpiricalDistribution.fit(obs_vals)
                    f_s_hist = SemiParametricEmpiricalDistribution.fit(s_hist_vals)
                    tau_hist = f_s_hist.cdf(x_curr)
                    calibrated[target_row_mask, :] = f_o_hist.icdf(tau_hist)
                else:
                    tau_hist = self._empirical_clamped_cdf(s_hist_vals, x_curr)
                    calibrated[target_row_mask, :] = self._empirical_clamped_icdf(obs_vals, tau_hist)
                deltas[target_row_mask, :] = 0.0
            else:
                proj_win = proj_pool[(proj_pool["lead_day"] >= lead_low) & (proj_pool["lead_day"] <= lead_high)]
                if proj_win.empty:
                    proj_win = proj_pool
                s_proj_vals = proj_win[list(member_cols)].to_numpy(dtype=np.float64).ravel()

                if self.use_tail_extrapolation:
                    f_o_hist = SemiParametricEmpiricalDistribution.fit(obs_vals)
                    f_s_hist = SemiParametricEmpiricalDistribution.fit(s_hist_vals)
                    f_s_proj = SemiParametricEmpiricalDistribution.fit(s_proj_vals)
                    tau_proj = f_s_proj.cdf(x_curr)
                    delta_val = x_curr - f_s_hist.icdf(tau_proj)
                    calibrated[target_row_mask, :] = f_o_hist.icdf(tau_proj) + delta_val
                else:
                    tau_proj = self._empirical_clamped_cdf(s_proj_vals, x_curr)
                    delta_val = x_curr - self._empirical_clamped_icdf(s_hist_vals, tau_proj)
                    calibrated[target_row_mask, :] = self._empirical_clamped_icdf(obs_vals, tau_proj) + delta_val
                deltas[target_row_mask, :] = delta_val

        return curr_run, calibrated, deltas


def summarize_memberwise_future_dhw(
    valid_dates: np.ndarray,
    member_sst_c: np.ndarray,
    mmm_cluster: float,
    issue_date: pd.Timestamp,
    lead_weeks: int,
    dhw_known: float,
    hotspot_threshold_c: float = 1.0,
    bleaching_thresholds: Tuple[float, float] = (4.0, 8.0),
    prefix: str = "qdm",
) -> Dict[str, float]:
    """Compute member-wise HotSpot and future DHW increment BEFORE summarizing across the 25 members."""
    t_issue = pd.Timestamp(issue_date).normalize()
    t_start = np.datetime64(t_issue + pd.Timedelta(days=1))
    t_end = np.datetime64(t_issue + pd.Timedelta(days=7 * int(lead_weeks)))

    win_mask = (valid_dates >= t_start) & (valid_dates <= t_end)
    if not np.any(win_mask):
        raise ValueError(
            f"SEAS5 trajectory does not cover future window ({t_start}, {t_end}] for issue_date={t_issue.date()} h={lead_weeks}w"
        )

    sst_win = np.asarray(member_sst_c[win_mask, :], dtype=np.float64)  # (7*h, 25)
    hs_win = np.maximum(0.0, sst_win - float(mmm_cluster))
    contrib_win = np.where(hs_win >= float(hotspot_threshold_c), hs_win / 7.0, 0.0)

    # Member-wise integration over future window -> shape (25,)
    member_delta_dhw = np.sum(contrib_win, axis=0)
    known_safe = 0.0 if np.isnan(dhw_known) else float(dhw_known)
    member_total_dhw = known_safe + member_delta_dhw

    return {
        f"{prefix}_delta_dhw_mean": float(np.mean(member_delta_dhw)),
        f"{prefix}_delta_dhw_q50": float(np.quantile(member_delta_dhw, 0.50)),
        f"{prefix}_delta_dhw_q90": float(np.quantile(member_delta_dhw, 0.90)),
        f"{prefix}_delta_dhw_spread": float(np.std(member_delta_dhw, ddof=1)),
        f"{prefix}_dhw_mean": float(np.mean(member_total_dhw)),
        f"{prefix}_dhw_q50": float(np.quantile(member_total_dhw, 0.50)),
        f"{prefix}_dhw_q90": float(np.quantile(member_total_dhw, 0.90)),
        f"{prefix}_dhw_spread": float(np.std(member_total_dhw, ddof=1)),
        f"{prefix}_prob_ge4_raw": float(np.mean(member_total_dhw >= float(bleaching_thresholds[0]))),
        f"{prefix}_prob_ge8_raw": float(np.mean(member_total_dhw >= float(bleaching_thresholds[1]))),
    }


def compute_qdm_panel_features(
    cfg: Dict[str, Any],
    crw_clusters_df: pd.DataFrame,
    seas5_daily_df: pd.DataFrame,
    panel_df: pd.DataFrame,
    target_issue_dates: Optional[Iterable[pd.Timestamp]] = None,
    method: str = "causal_qdm",
    include_stationary_qm_benchmark: bool = False,
    trailing_window_years: Optional[int] = None,
    lead_half_window_days: int = LEAD_HALF_WINDOW_DAYS,
    use_tail_extrapolation: bool = True,
) -> pd.DataFrame:
    """Run member-wise Pillar 1 bias correction (`mva`, `stationary_qm`, `standard_qdm`, or `causal_qdm`)."""
    t_cfg = cfg["temporal_protocol"]
    m_cfg = cfg["model_defaults"]

    ref_years = (int(t_cfg["initial_train_years"][0]), int(t_cfg["initial_train_years"][1]))
    trailing_years = int(
        trailing_window_years if trailing_window_years is not None else m_cfg["qdm_trailing_window_years"]
    )
    lead_weeks_list = [int(h) for h in t_cfg["lead_weeks"]]
    hs_thresh = float(t_cfg["hotspot_threshold_c"])
    b_thresh = (
        float(t_cfg["bleaching_thresholds_dhw"][0]),
        float(t_cfg["bleaching_thresholds_dhw"][1]),
    )

    member_cols = sorted([c for c in seas5_daily_df.columns if c.startswith("sst_m")])
    if len(member_cols) != int(m_cfg["seas5_members_harmonized"]):
        raise ValueError(
            f"Expected {m_cfg['seas5_members_harmonized']} SEAS5 member columns, got {len(member_cols)}"
        )

    qdm_engine = CausalOnlineQDM(
        ref_years=ref_years,
        trailing_window_years=trailing_years,
        lead_half_window_days=lead_half_window_days,
        use_tail_extrapolation=use_tail_extrapolation,
    )

    s5 = seas5_daily_df.copy()
    s5["nominal_init_date"] = pd.to_datetime(s5["nominal_init_date"]).dt.normalize()
    s5["issue_date"] = pd.to_datetime(s5["issue_date"]).dt.normalize()
    s5["valid_date"] = pd.to_datetime(s5["valid_date"]).dt.normalize()
    s5["init_year"] = s5["nominal_init_date"].dt.year
    s5["init_month"] = s5["nominal_init_date"].dt.month

    crw = crw_clusters_df.copy()
    crw["date"] = pd.to_datetime(crw["date"]).dt.normalize()

    pnl = panel_df.copy()
    pnl["issue_date"] = pd.to_datetime(pnl["issue_date"]).dt.normalize()
    pnl["nominal_init_date"] = pd.to_datetime(pnl["nominal_init_date"]).dt.normalize()

    known_lookup: Dict[Tuple[str, pd.Timestamp, int], float] = {
        (str(r.cluster_id), pd.Timestamp(r.issue_date), int(r.lead_weeks)): float(r.dhw_known_future_window)
        for r in pnl[["cluster_id", "issue_date", "lead_weeks", "dhw_known_future_window"]].itertuples(index=False)
    }

    target_set = (
        {pd.Timestamp(d).normalize() for d in target_issue_dates}
        if target_issue_dates is not None
        else set(pnl["issue_date"].unique())
    )

    prefix_map = {
        "causal_qdm": "qdm",
        "stationary_qm": "qm",
        "mva": "mva",
        "standard_qdm": "std_qdm",
    }
    prefix_main = prefix_map[method]
    rows: List[Dict[str, Any]] = []

    for cid in cfg["domain"]["clusters"]:
        sub_crw = crw[crw["cluster_id"] == cid].sort_values("date").set_index("date")
        mmm_val = float(sub_crw["mmm_mean"].iloc[0])
        crw_sst_s = sub_crw["sst_mean"]

        sub_s5 = s5[s5["cluster_id"] == cid].sort_values(["nominal_init_date", "lead_day"]).reset_index(drop=True)
        run_pairs = (
            sub_s5[["nominal_init_date", "issue_date"]]
            .drop_duplicates()
            .sort_values("issue_date")
            .itertuples(index=False)
        )

        for pair in run_pairs:
            t0 = pd.Timestamp(pair.nominal_init_date)
            t_issue = pd.Timestamp(pair.issue_date)
            if t_issue not in target_set:
                continue

            curr_run, cal_sst, delta_mat = qdm_engine.calibrate_single_issue(
                cluster_seas5_df=sub_s5,
                cluster_crw_sst_series=crw_sst_s,
                nominal_init_date=t0,
                issue_date=t_issue,
                member_cols=member_cols,
                method=method,
            )
            v_dates = curr_run["valid_date"].to_numpy()

            qm_sst: Optional[np.ndarray] = None
            if include_stationary_qm_benchmark and method == "causal_qdm":
                _, qm_sst, _ = qdm_engine.calibrate_single_issue(
                    cluster_seas5_df=sub_s5,
                    cluster_crw_sst_series=crw_sst_s,
                    nominal_init_date=t0,
                    issue_date=t_issue,
                    member_cols=member_cols,
                    method="stationary_qm",
                )

            for h in lead_weeks_list:
                dhw_kn = known_lookup.get((cid, t_issue, h), 0.0)
                t_start = np.datetime64(t_issue + pd.Timedelta(days=1))
                t_end = np.datetime64(t_issue + pd.Timedelta(days=7 * h))
                win_mask = (v_dates >= t_start) & (v_dates <= t_end)

                rec: Dict[str, Any] = {
                    "cluster_id": cid,
                    "nominal_init_date": t0,
                    "issue_date": t_issue,
                    "lead_weeks": int(h),
                    "qdm_sst_delta_mean": float(np.mean(delta_mat[win_mask, :])) if np.any(win_mask) else 0.0,
                }
                rec.update(
                    summarize_memberwise_future_dhw(
                        valid_dates=v_dates,
                        member_sst_c=cal_sst,
                        mmm_cluster=mmm_val,
                        issue_date=t_issue,
                        lead_weeks=h,
                        dhw_known=dhw_kn,
                        hotspot_threshold_c=hs_thresh,
                        bleaching_thresholds=b_thresh,
                        prefix=prefix_main,
                    )
                )
                if qm_sst is not None:
                    rec.update(
                        summarize_memberwise_future_dhw(
                            valid_dates=v_dates,
                            member_sst_c=qm_sst,
                            mmm_cluster=mmm_val,
                            issue_date=t_issue,
                            lead_weeks=h,
                            dhw_known=dhw_kn,
                            hotspot_threshold_c=hs_thresh,
                            bleaching_thresholds=b_thresh,
                            prefix="qm",
                        )
                    )
                rows.append(rec)

    return pd.DataFrame(rows)


def attach_qdm_features_to_panel(
    panel_df: pd.DataFrame,
    qdm_features_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge Pillar 1 QDM member-wise features cleanly onto the master causal panel."""
    key_cols = ["cluster_id", "nominal_init_date", "issue_date", "lead_weeks"]
    overlap_cols = [c for c in qdm_features_df.columns if c in panel_df.columns and c not in key_cols]
    base = panel_df.drop(columns=overlap_cols) if overlap_cols else panel_df.copy()
    base["nominal_init_date"] = pd.to_datetime(base["nominal_init_date"]).dt.normalize()
    base["issue_date"] = pd.to_datetime(base["issue_date"]).dt.normalize()

    rhs = qdm_features_df.copy()
    rhs["nominal_init_date"] = pd.to_datetime(rhs["nominal_init_date"]).dt.normalize()
    rhs["issue_date"] = pd.to_datetime(rhs["issue_date"]).dt.normalize()

    merged = base.merge(rhs, on=key_cols, how="left")
    return merged.sort_values(["issue_date", "cluster_code", "lead_weeks"]).reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Pillar 1 Member-wise Causal Online QDM (12y) and enrich causal_panel_scs.parquet."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to configs/scs_domain.yaml")
    parser.add_argument("--seed", type=int, default=None, help="Deterministic random seed")
    parser.add_argument("--raw-dir", type=str, default=None, help="Override raw data directory (e.g. Google Drive)")
    parser.add_argument("--processed-dir", type=str, default=None, help="Override processed data directory")
    parser.add_argument("--samples-dir", type=str, default=None, help="Override tiny_sample directory")
    parser.add_argument("--splits-file", type=str, default=None, help="Override splits/splits.json path")
    parser.add_argument(
        "--include-stationary-qm",
        action="store_true",
        default=True,
        help="Also compute Stationary-QM benchmark columns (`qm_*`) to verify QDM warming-delta gain",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    cfg = load_domain_config(args.config)
    seed = int(args.seed if args.seed is not None else cfg["project"]["default_seed"])
    set_all_seeds(seed)

    raw_dir = resolve_project_path(args.raw_dir or cfg["paths"]["raw_dir"])
    proc_dir = resolve_project_path(args.processed_dir or cfg["paths"]["processed_dir"])
    samples_dir = resolve_project_path(args.samples_dir or cfg["paths"]["samples_dir"])
    splits_path = resolve_project_path(args.splits_file or cfg["paths"]["splits_file"])

    crw_df = pd.read_parquet(raw_dir / "crw_clusters_daily.parquet")
    seas5_df = pd.read_parquet(proc_dir / "seas5_clusters_member_daily.parquet")
    panel_path = proc_dir / "causal_panel_scs.parquet"
    panel_df = pd.read_parquet(panel_path)

    qdm_feats = compute_qdm_panel_features(
        cfg=cfg,
        crw_clusters_df=crw_df,
        seas5_daily_df=seas5_df,
        panel_df=panel_df,
        method="causal_qdm",
        include_stationary_qm_benchmark=bool(args.include_stationary_qm),
    )
    enriched_panel = attach_qdm_features_to_panel(panel_df=panel_df, qdm_features_df=qdm_feats)
    enriched_panel.to_parquet(panel_path, compression="snappy", index=False)

    if splits_path.exists():
        splits_dict = json.loads(splits_path.read_text(encoding="utf-8"))
        tiny_df = extract_tiny_sample_panel(panel_df=enriched_panel, splits_dict=splits_dict)
        tiny_df.to_parquet(samples_dir / "tiny_sample.parquet", compression="snappy", index=False)

    LOGGER.info(
        "Attached Pillar 1 Causal Online QDM features (%d rows, mean warming delta=%.4f C) -> %s",
        len(enriched_panel),
        float(enriched_panel["qdm_sst_delta_mean"].mean()),
        panel_path,
    )


if __name__ == "__main__":
    main()
