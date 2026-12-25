"""Pillar 3a: Warm-Season Mondrian Non-Exchangeable Conformal Prediction (NexCP / EnCQR).

Implements Component 4 (`src/uncertainty/nexcp_intervals.py`) per IMPLEMENTATION_PLAN.md,
Barber et al. (2023, Annals of Statistics), Jensen et al. (2024), and Peer-Review M2, M4, M6:
- Solves Winter-Zero Conformal Inflation (`M2`) via Mondrian seasonal conditioning:
  calibrates the 90% prediction interval strictly on warm-season risk months (`months 4..10`),
  preventing trivial winter zeros (`DHW = 0`) from deflating summer bleaching-season quantile margins.
- Uses Conformalized Quantile Regression (CQR) nonconformity scores on strictly settled historical
  OOF forecasts (`past_issue_date + 7 * past_lead_weeks < current_issue_date`, exact Julian purge, `M4`):
      s_i = max(q_hat_{alpha/2}(X_i) - Y_i, Y_i - q_hat_{1 - alpha/2}(X_i))
  initialized from the `1995-2009` OOF calibration buffer (explicitly capturing the `1997-1998` Super El Nino).
- Fixes the exponential decay factor `rho` a priori from physical climate half-life (`5` warm seasons /
  `60` months -> `rho = 0.5 ** (1/60) ~= 0.988514`) with transparent sensitivity grid
  `rho in {0.98, 0.99, 1.00}` (`rho = 1.00` recovers Static Split Conformal for Hypothesis H2),
  avoiding post-hoc tuning snooping on the calibration buffer (`M4`).
- Reports mandatory **Warm-Season Conditional Coverage**, absolute coverage error `|Coverage_warm - 0.90|`,
  90% **Winkler Score** (Primary Estimand for H2, `M6`), mean width, and effective sample size `N_eff`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.data.build_causal_dataset import is_causally_settled_mask
from src.utils.seed import set_all_seeds


def default_a_priori_rho(half_life_warm_seasons: float = 5.0) -> float:
    """Compute a priori monthly exponential decay factor `rho` for a given climate half-life in years."""
    months = 12.0 * float(half_life_warm_seasons)
    if months <= 0.0:
        raise ValueError(f"half_life_warm_seasons must be positive, got {half_life_warm_seasons}")
    return float(0.5 ** (1.0 / months))


def compute_cqr_nonconformity_scores(
    y_true: np.ndarray,
    q_low: np.ndarray,
    q_high: np.ndarray,
) -> np.ndarray:
    """Compute Conformalized Quantile Regression (CQR) scores `max(q_low - y, y - q_high)`."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    ql = np.asarray(q_low, dtype=np.float64).ravel()
    qh = np.asarray(q_high, dtype=np.float64).ravel()
    return np.maximum(ql - y, y - qh)


def compute_weighted_conformal_quantile(
    scores: np.ndarray,
    weights: np.ndarray,
    alpha: float = 0.10,
) -> Tuple[float, float, bool]:
    """Compute Barber et al. (2023) non-exchangeable weighted conformal quantile `Q_{1-alpha}`.

    Places unnormalized weight `1.0` at `+inf` for the test point (`w_{n+1} = 1.0`).
    Returns `(q_margin, n_eff, finite_cap_triggered)`.
    """
    s = np.asarray(scores, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    valid = (~np.isnan(s)) & (~np.isnan(w)) & (w > 0.0)
    s = s[valid]
    w = w[valid]

    if s.size == 0:
        return 0.0, 0.0, True

    w_sum = float(np.sum(w))
    w_sq_sum = float(np.sum(w**2))
    n_eff = float((w_sum**2) / w_sq_sum) if w_sq_sum > 0.0 else 0.0

    # Normalized weights including test point weight 1.0 at +infinity (Barber et al., 2023 Eq. 7)
    denom = w_sum + 1.0
    w_tilde = w / denom

    order = np.argsort(s)
    s_sorted = s[order]
    cum_w = np.cumsum(w_tilde[order])

    target_level = 1.0 - float(alpha)
    idx = int(np.searchsorted(cum_w, target_level, side="left"))
    if idx >= len(s_sorted):
        # Test weight w_{n+1} > alpha (very small N_eff): cap safely at max observed nonconformity score & flag
        return float(s_sorted[-1]), n_eff, True
    return float(s_sorted[idx]), n_eff, False


def compute_winkler_score(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.10,
) -> np.ndarray:
    """Compute per-sample Winkler Interval Score at nominal coverage `1 - alpha` (lower is better)."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    lo = np.asarray(lower, dtype=np.float64).ravel()
    hi = np.asarray(upper, dtype=np.float64).ravel()
    width = hi - lo
    below_pen = (2.0 / float(alpha)) * np.maximum(0.0, lo - y)
    above_pen = (2.0 / float(alpha)) * np.maximum(0.0, y - hi)
    return width + below_pen + above_pen


@dataclass(frozen=True)
class NexCPIntervalResult:
    """Container for Warm-Season Mondrian NexCP interval predictions and diagnostics."""

    lower_delta: np.ndarray
    upper_delta: np.ndarray
    lower_dhw: np.ndarray
    upper_dhw: np.ndarray
    q_margin: np.ndarray
    n_eff: np.ndarray
    finite_cap_triggered: np.ndarray


class WarmSeasonMondrianNexCP:
    """Warm-Season Mondrian Non-Exchangeable Conformal Prediction (NexCP) for multi-horizon DHW.

    Calibrates separately per `(lead_weeks, is_warm_season)` stratum (and optionally per `cluster_id`
    if `pool_clusters=False`; default `pool_clusters=True` preserves healthy `N_eff` per Peer-Review M2).
    """

    def __init__(
        self,
        target_coverage: float = 0.90,
        rho: Optional[float] = None,
        half_life_warm_seasons: float = 5.0,
        pool_clusters: bool = True,
        min_stratum_samples: int = 10,
        seed: int = 42,
    ) -> None:
        if not (0.50 < float(target_coverage) < 1.0):
            raise ValueError(f"target_coverage must be in (0.5, 1.0), got {target_coverage}")
        self.target_coverage = float(target_coverage)
        self.alpha = 1.0 - self.target_coverage
        self.half_life_warm_seasons = float(half_life_warm_seasons)
        self.rho = (
            float(rho)
            if rho is not None
            else default_a_priori_rho(half_life_warm_seasons=self.half_life_warm_seasons)
        )
        if not (0.0 < self.rho <= 1.0):
            raise ValueError(f"Decay weight rho must be in (0, 1], got {self.rho}")
        self.pool_clusters = bool(pool_clusters)
        self.min_stratum_samples = int(min_stratum_samples)
        self.seed = int(seed)

    @staticmethod
    def _month_distance(past_dates: pd.Series, current_date: pd.Timestamp) -> np.ndarray:
        """Compute non-negative elapsed time in calendar months between past issues and `current_date`."""
        t_curr = pd.Timestamp(current_date).normalize()
        p_dt = pd.to_datetime(past_dates).dt.normalize()
        delta_days = (t_curr - p_dt).dt.days.to_numpy(dtype=np.float64)
        return np.maximum(0.0, delta_days / 30.4375)

    def predict_intervals_at_issue(
        self,
        calib_history_df: pd.DataFrame,
        eval_slice_df: pd.DataFrame,
        current_issue_date: pd.Timestamp,
        q_low_col: str = "pred_delta_q05",
        q_high_col: str = "pred_delta_q95",
        target_col: str = "delta_dhw_future",
    ) -> NexCPIntervalResult:
        """Compute causally calibrated 90% NexCP intervals for `eval_slice_df` at `current_issue_date`.

        Strictly filters `calib_history_df` via exact Julian purge `past_issue_date + 7*h < current_issue_date`
        before computing CQR nonconformity scores and exponential decay weights `w_i = rho ** delta_months_i`.
        """
        set_all_seeds(self.seed)
        t_curr = pd.Timestamp(current_issue_date).normalize()

        req_cols = {"issue_date", "lead_weeks", "is_warm_season", q_low_col, q_high_col, target_col}
        missing = req_cols - set(calib_history_df.columns)
        if missing:
            raise KeyError(f"calib_history_df missing required columns: {sorted(missing)}")

        # Hard causal purge guard: only settled past forecasts whose target_date < current_issue_date
        settled_mask = is_causally_settled_mask(
            past_issue_dates=calib_history_df["issue_date"],
            past_lead_weeks=calib_history_df["lead_weeks"],
            current_issue_date=t_curr,
        )
        hist = calib_history_df.loc[settled_mask].dropna(subset=[q_low_col, q_high_col, target_col]).copy()

        n_eval = len(eval_slice_df)
        q_lo_eval = np.maximum(0.0, eval_slice_df[q_low_col].to_numpy(dtype=np.float64))
        q_hi_eval = np.maximum(q_lo_eval, eval_slice_df[q_high_col].to_numpy(dtype=np.float64))
        dhw_known = np.maximum(
            0.0,
            np.nan_to_num(eval_slice_df["dhw_known_future_window"].to_numpy(dtype=np.float64), nan=0.0),
        )

        margins = np.zeros(n_eval, dtype=np.float64)
        n_eff_arr = np.zeros(n_eval, dtype=np.float64)
        cap_flags = np.zeros(n_eval, dtype=bool)

        for idx in range(n_eval):
            row = eval_slice_df.iloc[idx]
            h_int = int(row["lead_weeks"])
            warm_flag = bool(row["is_warm_season"])
            cid = str(row["cluster_id"])

            # Mondrian stratum: exact match on (lead_weeks, is_warm_season)
            strat_mask = (hist["lead_weeks"].astype(int) == h_int) & (hist["is_warm_season"].astype(bool) == warm_flag)
            if not self.pool_clusters and "cluster_id" in hist.columns:
                cluster_mask = strat_mask & (hist["cluster_id"].astype(str) == cid)
                sub_hist = hist.loc[cluster_mask] if int(cluster_mask.sum()) >= self.min_stratum_samples else hist.loc[strat_mask]
            else:
                sub_hist = hist.loc[strat_mask]

            # Fallback within same lead_weeks only if warm/cool stratum is severely under-populated (tiny tier)
            if len(sub_hist) < 3:
                sub_hist = hist.loc[hist["lead_weeks"].astype(int) == h_int]

            if sub_hist.empty:
                margins[idx] = 0.0
                n_eff_arr[idx] = 0.0
                cap_flags[idx] = True
                continue

            scores = compute_cqr_nonconformity_scores(
                y_true=sub_hist[target_col].to_numpy(dtype=np.float64),
                q_low=sub_hist[q_low_col].to_numpy(dtype=np.float64),
                q_high=sub_hist[q_high_col].to_numpy(dtype=np.float64),
            )
            if np.isclose(self.rho, 1.0, atol=1e-12):
                weights = np.ones(len(scores), dtype=np.float64)
            else:
                delta_m = self._month_distance(sub_hist["issue_date"], t_curr)
                weights = np.power(self.rho, delta_m)

            q_val, n_eff, capped = compute_weighted_conformal_quantile(
                scores=scores,
                weights=weights,
                alpha=self.alpha,
            )
            margins[idx] = q_val
            n_eff_arr[idx] = n_eff
            cap_flags[idx] = capped

        # Apply conformal margin to Delta_DHW_future with physical non-negativity, then add DHW_known
        lower_delta = np.maximum(0.0, q_lo_eval - margins)
        upper_delta = np.maximum(lower_delta, q_hi_eval + margins)
        lower_dhw = dhw_known + lower_delta
        upper_dhw = dhw_known + upper_delta

        return NexCPIntervalResult(
            lower_delta=lower_delta,
            upper_delta=upper_delta,
            lower_dhw=lower_dhw,
            upper_dhw=upper_dhw,
            q_margin=margins,
            n_eff=n_eff_arr,
            finite_cap_triggered=cap_flags,
        )


def evaluate_nexcp_intervals(
    y_true_dhw: np.ndarray,
    lower_dhw: np.ndarray,
    upper_dhw: np.ndarray,
    is_warm_season: np.ndarray,
    target_coverage: float = 0.90,
) -> Dict[str, float]:
    """Compute H2 Primary Estimands: Warm-Season Winkler Score & `|Coverage_warm - 0.90|` + diagnostics."""
    y = np.asarray(y_true_dhw, dtype=np.float64).ravel()
    lo = np.asarray(lower_dhw, dtype=np.float64).ravel()
    hi = np.asarray(upper_dhw, dtype=np.float64).ravel()
    warm = np.asarray(is_warm_season, dtype=bool).ravel()

    valid = (~np.isnan(y)) & (~np.isnan(lo)) & (~np.isnan(hi))
    y, lo, hi, warm = y[valid], lo[valid], hi[valid], warm[valid]
    alpha = 1.0 - float(target_coverage)

    covered = (y >= lo) & (y <= hi)
    winkler = compute_winkler_score(y, lo, hi, alpha=alpha)
    width = hi - lo

    warm_present = bool(np.any(warm))
    cov_warm = float(np.mean(covered[warm])) if warm_present else float("nan")
    wink_warm = float(np.mean(winkler[warm])) if warm_present else float("nan")
    width_warm = float(np.mean(width[warm])) if warm_present else float("nan")

    return {
        "n_all": int(len(y)),
        "n_warm": int(np.sum(warm)),
        "coverage_warm": cov_warm,
        "abs_coverage_error_warm": float(abs(cov_warm - target_coverage)) if warm_present else float("nan"),
        "winkler_score_warm": wink_warm,
        "mean_width_warm": width_warm,
        "coverage_marginal_all": float(np.mean(covered)) if len(y) > 0 else float("nan"),
        "winkler_score_all": float(np.mean(winkler)) if len(y) > 0 else float("nan"),
    }


def run_nexcp_rho_sensitivity(
    calib_and_test_df: pd.DataFrame,
    test_issue_dates: Sequence[pd.Timestamp],
    sensitivity_rhos: Sequence[float] = (0.98, 0.99, 1.00),
    target_coverage: float = 0.90,
    q_low_col: str = "pred_delta_q05",
    q_high_col: str = "pred_delta_q95",
) -> Tuple[pd.DataFrame, Dict[float, pd.DataFrame]]:
    """Run transparent H2 walk-forward sensitivity across fixed a priori `rho in {0.98, 0.99, 1.00}` (M4)."""
    df = calib_and_test_df.copy()
    df["issue_date"] = pd.to_datetime(df["issue_date"]).dt.normalize()
    sorted_test_dates = sorted({pd.Timestamp(d).normalize() for d in test_issue_dates})

    summary_rows: List[Dict[str, Any]] = []
    per_rho_preds: Dict[float, pd.DataFrame] = {}

    for rho in sensitivity_rhos:
        rho_f = float(rho)
        engine = WarmSeasonMondrianNexCP(target_coverage=target_coverage, rho=rho_f)
        pred_parts: List[pd.DataFrame] = []

        for t_issue in sorted_test_dates:
            eval_slice = df[df["issue_date"] == t_issue].copy()
            if eval_slice.empty:
                continue
            res = engine.predict_intervals_at_issue(
                calib_history_df=df,
                eval_slice_df=eval_slice,
                current_issue_date=t_issue,
                q_low_col=q_low_col,
                q_high_col=q_high_col,
            )
            eval_slice["nexcp_lower_delta"] = res.lower_delta
            eval_slice["nexcp_upper_delta"] = res.upper_delta
            eval_slice["nexcp_lower_dhw"] = res.lower_dhw
            eval_slice["nexcp_upper_dhw"] = res.upper_dhw
            eval_slice["nexcp_margin"] = res.q_margin
            eval_slice["nexcp_n_eff"] = res.n_eff
            eval_slice["nexcp_capped"] = res.finite_cap_triggered
            pred_parts.append(eval_slice)

        if not pred_parts:
            continue

        rho_df = pd.concat(pred_parts, ignore_index=True)
        per_rho_preds[rho_f] = rho_df
        metrics = evaluate_nexcp_intervals(
            y_true_dhw=rho_df["dhw_target"].to_numpy(dtype=np.float64),
            lower_dhw=rho_df["nexcp_lower_dhw"].to_numpy(dtype=np.float64),
            upper_dhw=rho_df["nexcp_upper_dhw"].to_numpy(dtype=np.float64),
            is_warm_season=rho_df["is_warm_season"].to_numpy(dtype=bool),
            target_coverage=target_coverage,
        )
        summary_rows.append(
            {
                "rho": rho_f,
                "method_label": "Static_Split_Conformal" if np.isclose(rho_f, 1.0) else f"WarmSeason_NexCP_rho_{rho_f:.3f}",
                "mean_n_eff_warm": float(rho_df.loc[rho_df["is_warm_season"].astype(bool), "nexcp_n_eff"].mean()),
                **metrics,
            }
        )

    return pd.DataFrame(summary_rows), per_rho_preds
