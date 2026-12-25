"""Prespecified Statistical Evaluation, Primary/Secondary Estimands, Holm-Bonferroni & Year-Block Bootstrap.

Implements Component 5 (`src/evaluation/metrics_and_tests.py`) per IMPLEMENTATION_PLAN.md & Peer-Review M6:
- **Primary Estimand for H1:** Warm-season (`months 4..10`) `Delta_CRPS` on pure future increment
  `Delta_DHW_future(t_issue, h)` comparing `EP/CP-Aware` vs. `Canonical-Nino3.4` and `No-ENSO`,
  with family-wise multiplicity control across `h in {4, 8, 12}` weeks via **Holm-Bonferroni**.
- **Primary Estimand for H2:** Warm-season 90% **Winkler Score** and absolute coverage error
  `|Coverage_warm - 0.90|` over `2010-2025` comparing `Warm-Season Mondrian NexCP` vs. `Static Split Conformal`.
- **Secondary / Exploratory Outcomes:** Total `DHW` CRPS/MAE/RMSE, **PR-AUC**, **Brier Skill Score (BSS)**,
  and **ECE / Reliability Diagram** bins for thresholds `DHW >= 4.0` and `DHW >= 8.0`.
- **Spatio-Temporal Correlation-Preserving Inference:** Resamples full climate years (`12-month / year blocks`,
  keeping all 5 reef clusters together inside each sampled year) to preserve both spatial correlation across
  reefs and seasonal/ENSO autocorrelation (`Peer-Review M6`).
- **Multi-Seed Stability (`DATA_RULES.md` Section 6):** Aggregates independent seeds (`[42, 100, 2026, 777, 999]`)
  into `Mean +- Std` (prohibiting single-seed cherry-picking).
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.models.baselines import DEFAULT_QUANTILE_GRID
from src.uncertainty.nexcp_intervals import compute_winkler_score
from src.utils.seed import set_all_seeds


def compute_sample_quantile_crps(
    y_true: np.ndarray,
    q_preds: np.ndarray,
    quantiles: Sequence[float] = DEFAULT_QUANTILE_GRID,
) -> np.ndarray:
    """Compute per-sample CRPS via trapezoidal integration of 2 * pinball_loss(tau) over [0, 1]."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    q_mat = np.asarray(q_preds, dtype=np.float64)
    taus = np.asarray(quantiles, dtype=np.float64)

    diff = y[:, np.newaxis] - q_mat
    pinball = np.maximum(taus[np.newaxis, :] * diff, (taus[np.newaxis, :] - 1.0) * diff)
    padded_taus = np.concatenate([[0.0], taus, [1.0]])
    padded_loss = np.column_stack([np.zeros(len(y)), 2.0 * pinball, np.zeros(len(y))])
    return np.trapz(padded_loss, x=padded_taus, axis=1)


def holm_bonferroni_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Apply Holm-Bonferroni step-down multiplicity correction across a family of `m` hypotheses."""
    p = np.asarray(p_values, dtype=np.float64).ravel()
    m = len(p)
    if m == 0:
        return np.array([], dtype=np.float64)

    order = np.argsort(p)
    adjusted_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        scaled = min(1.0, float(p[idx]) * (m - rank))
        running_max = max(running_max, scaled)
        adjusted_sorted[rank] = running_max

    adjusted = np.empty(m, dtype=np.float64)
    adjusted[order] = adjusted_sorted
    return adjusted


def year_block_bootstrap_paired_diff(
    years: np.ndarray,
    loss_model_a: np.ndarray,
    loss_model_b: np.ndarray,
    n_bootstrap: int = 2000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Year-block bootstrap for paired loss difference `Delta = mean(loss_A - loss_B)` (negative = A better).

    Resamples complete calendar years (simultaneously preserving the joint 5-cluster spatial vector and
    12-month seasonal/ENSO autocorrelation within each year per Peer-Review M6).
    """
    set_all_seeds(seed)
    rng = np.random.default_rng(seed)

    yr_arr = np.asarray(years, dtype=np.int32).ravel()
    diff_vec = np.asarray(loss_model_a, dtype=np.float64).ravel() - np.asarray(loss_model_b, dtype=np.float64).ravel()
    valid = ~np.isnan(diff_vec)
    yr_arr = yr_arr[valid]
    diff_vec = diff_vec[valid]

    unique_years = np.unique(yr_arr)
    n_years = len(unique_years)
    if n_years == 0:
        return {
            "mean_diff": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_value_two_sided": 1.0,
            "n_year_blocks": 0,
        }

    # Pre-aggregate per-year sum and count so block resampling is exact and vectorized
    yr_sums = np.array([float(np.sum(diff_vec[yr_arr == y])) for y in unique_years], dtype=np.float64)
    yr_counts = np.array([int(np.sum(yr_arr == y)) for y in unique_years], dtype=np.float64)
    observed_diff = float(np.sum(yr_sums) / np.sum(yr_counts))

    if n_years < 2:
        return {
            "mean_diff": observed_diff,
            "ci_low": observed_diff,
            "ci_high": observed_diff,
            "p_value_two_sided": 1.0,
            "n_year_blocks": int(n_years),
        }

    draw_idx = rng.integers(0, n_years, size=(int(n_bootstrap), n_years))
    boot_sums = np.sum(yr_sums[draw_idx], axis=1)
    boot_counts = np.sum(yr_counts[draw_idx], axis=1)
    boot_means = boot_sums / np.maximum(boot_counts, 1.0)

    alpha = 1.0 - float(ci_level)
    ci_low = float(np.quantile(boot_means, alpha / 2.0))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))

    # Two-sided bootstrap p-value testing H0: mean_diff == 0
    p_le = float(np.mean(boot_means <= 0.0))
    p_ge = float(np.mean(boot_means >= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_le, p_ge)))

    return {
        "mean_diff": observed_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value_two_sided": p_two,
        "n_year_blocks": int(n_years),
    }


def compute_brier_skill_score(
    y_binary: np.ndarray,
    prob_pred: np.ndarray,
    climatology_rate: Optional[float] = None,
) -> Tuple[float, float]:
    """Return `(brier_score, brier_skill_score)` against climatological base rate."""
    y = np.asarray(y_binary, dtype=np.float64).ravel()
    p = np.clip(np.asarray(prob_pred, dtype=np.float64).ravel(), 0.0, 1.0)
    valid = (~np.isnan(y)) & (~np.isnan(p))
    y, p = y[valid], p[valid]
    if y.size == 0:
        return float("nan"), float("nan")

    bs = float(np.mean((p - y) ** 2))
    base_p = float(climatology_rate) if climatology_rate is not None else float(np.mean(y))
    bs_ref = float(np.mean((base_p - y) ** 2))
    bss = float(1.0 - bs / bs_ref) if bs_ref > 1e-12 else 0.0
    return bs, bss


def compute_ece_and_reliability_bins(
    y_binary: np.ndarray,
    prob_pred: np.ndarray,
    n_bins: int = 10,
) -> Tuple[float, pd.DataFrame]:
    """Compute Expected Calibration Error (ECE) and Reliability Diagram bin statistics."""
    y = np.asarray(y_binary, dtype=np.float64).ravel()
    p = np.clip(np.asarray(prob_pred, dtype=np.float64).ravel(), 0.0, 1.0)
    valid = (~np.isnan(y)) & (~np.isnan(p))
    y, p = y[valid], p[valid]

    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    rows: List[Dict[str, Any]] = []
    ece = 0.0
    n_total = len(y)

    for b in range(int(n_bins)):
        lo, hi = float(edges[b]), float(edges[b + 1])
        mask = (p >= lo) & (p <= hi if b == int(n_bins) - 1 else p < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            rows.append(
                {
                    "bin_idx": b,
                    "bin_low": lo,
                    "bin_high": hi,
                    "count": 0,
                    "mean_pred_prob": np.nan,
                    "empirical_freq": np.nan,
                    "abs_gap": np.nan,
                }
            )
            continue
        mp = float(np.mean(p[mask]))
        ef = float(np.mean(y[mask]))
        gap = abs(mp - ef)
        ece += (cnt / max(n_total, 1)) * gap
        rows.append(
            {
                "bin_idx": b,
                "bin_low": lo,
                "bin_high": hi,
                "count": cnt,
                "mean_pred_prob": mp,
                "empirical_freq": ef,
                "abs_gap": gap,
            }
        )

    return float(ece), pd.DataFrame(rows)


def evaluate_h1_primary_estimand(
    df_model_ep_cp: pd.DataFrame,
    df_comparator: pd.DataFrame,
    comparator_name: str,
    quantiles: Sequence[float] = DEFAULT_QUANTILE_GRID,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """Test H1 Primary Estimand: Warm-Season `Delta_CRPS` on `Delta_DHW_future` with Holm-Bonferroni over leads."""
    q_cols = [
        f"pred_delta_{f'{tau:.3f}'.rstrip('0').rstrip('.').replace('0.', 'q')}"
        for tau in quantiles
    ]
    key_cols = ["cluster_id", "issue_date", "lead_weeks"]
    a = df_model_ep_cp.copy()
    b = df_comparator.copy()
    a["issue_date"] = pd.to_datetime(a["issue_date"]).dt.normalize()
    b["issue_date"] = pd.to_datetime(b["issue_date"]).dt.normalize()

    merged = a[key_cols + ["is_warm_season", "delta_dhw_future", *q_cols]].merge(
        b[key_cols + q_cols],
        on=key_cols,
        suffixes=("_epcp", "_comp"),
    )
    warm = merged[merged["is_warm_season"].astype(bool)].dropna(subset=["delta_dhw_future"]).copy()
    warm["year"] = warm["issue_date"].dt.year

    q_a_cols = [f"{c}_epcp" for c in q_cols]
    q_b_cols = [f"{c}_comp" for c in q_cols]

    records: List[Dict[str, Any]] = []
    for h, grp in warm.groupby("lead_weeks"):
        y = grp["delta_dhw_future"].to_numpy(dtype=np.float64)
        crps_a = compute_sample_quantile_crps(y, grp[q_a_cols].to_numpy(dtype=np.float64), quantiles=quantiles)
        crps_b = compute_sample_quantile_crps(y, grp[q_b_cols].to_numpy(dtype=np.float64), quantiles=quantiles)
        boot = year_block_bootstrap_paired_diff(
            years=grp["year"].to_numpy(),
            loss_model_a=crps_a,
            loss_model_b=crps_b,
            n_bootstrap=n_bootstrap,
            seed=seed + int(h),
        )
        records.append(
            {
                "hypothesis": "H1_Primary_Warm_DeltaCRPS",
                "comparator": comparator_name,
                "lead_weeks": int(h),
                "n_warm_samples": int(len(grp)),
                "crps_ep_cp": float(np.mean(crps_a)),
                "crps_comparator": float(np.mean(crps_b)),
                "delta_crps": boot["mean_diff"],
                "ci95_low": boot["ci_low"],
                "ci95_high": boot["ci_high"],
                "p_raw": boot["p_value_two_sided"],
                "n_year_blocks": boot["n_year_blocks"],
            }
        )

    res_df = pd.DataFrame(records).sort_values("lead_weeks").reset_index(drop=True)
    if not res_df.empty:
        res_df["p_holm_bonferroni"] = holm_bonferroni_adjust(res_df["p_raw"].to_numpy())
        res_df["significant_alpha_0_05"] = res_df["p_holm_bonferroni"] < 0.05
    return res_df


def evaluate_h2_primary_estimand(
    df_nexcp: pd.DataFrame,
    df_static_cp: pd.DataFrame,
    target_coverage: float = 0.90,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """Test H2 Primary Estimand: Warm-Season 90% Winkler Score & `|Coverage_warm - 0.90|` (NexCP vs Static CP)."""
    alpha = 1.0 - float(target_coverage)
    key_cols = ["cluster_id", "issue_date", "lead_weeks"]
    a = df_nexcp.copy()
    b = df_static_cp.copy()
    a["issue_date"] = pd.to_datetime(a["issue_date"]).dt.normalize()
    b["issue_date"] = pd.to_datetime(b["issue_date"]).dt.normalize()

    merged = a[key_cols + ["is_warm_season", "dhw_target", "nexcp_lower_dhw", "nexcp_upper_dhw"]].merge(
        b[key_cols + ["nexcp_lower_dhw", "nexcp_upper_dhw"]],
        on=key_cols,
        suffixes=("_nexcp", "_static"),
    )
    warm = merged[merged["is_warm_season"].astype(bool)].dropna(subset=["dhw_target"]).copy()
    warm["year"] = warm["issue_date"].dt.year

    records: List[Dict[str, Any]] = []
    for h, grp in warm.groupby("lead_weeks"):
        y = grp["dhw_target"].to_numpy(dtype=np.float64)
        lo_a = grp["nexcp_lower_dhw_nexcp"].to_numpy(dtype=np.float64)
        hi_a = grp["nexcp_upper_dhw_nexcp"].to_numpy(dtype=np.float64)
        lo_b = grp["nexcp_lower_dhw_static"].to_numpy(dtype=np.float64)
        hi_b = grp["nexcp_upper_dhw_static"].to_numpy(dtype=np.float64)

        w_a = compute_winkler_score(y, lo_a, hi_a, alpha=alpha)
        w_b = compute_winkler_score(y, lo_b, hi_b, alpha=alpha)
        cov_a = float(np.mean((y >= lo_a) & (y <= hi_a)))
        cov_b = float(np.mean((y >= lo_b) & (y <= hi_b)))

        boot = year_block_bootstrap_paired_diff(
            years=grp["year"].to_numpy(),
            loss_model_a=w_a,
            loss_model_b=w_b,
            n_bootstrap=n_bootstrap,
            seed=seed + 100 + int(h),
        )
        records.append(
            {
                "hypothesis": "H2_Primary_Warm_Winkler90",
                "lead_weeks": int(h),
                "n_warm_samples": int(len(grp)),
                "winkler_nexcp": float(np.mean(w_a)),
                "winkler_static_cp": float(np.mean(w_b)),
                "delta_winkler": boot["mean_diff"],
                "ci95_low": boot["ci_low"],
                "ci95_high": boot["ci_high"],
                "p_raw": boot["p_value_two_sided"],
                "coverage_warm_nexcp": cov_a,
                "abs_cov_err_nexcp": abs(cov_a - target_coverage),
                "coverage_warm_static_cp": cov_b,
                "abs_cov_err_static_cp": abs(cov_b - target_coverage),
                "n_year_blocks": boot["n_year_blocks"],
            }
        )

    res_df = pd.DataFrame(records).sort_values("lead_weeks").reset_index(drop=True)
    if not res_df.empty:
        res_df["p_holm_bonferroni"] = holm_bonferroni_adjust(res_df["p_raw"].to_numpy())
        res_df["significant_alpha_0_05"] = res_df["p_holm_bonferroni"] < 0.05
    return res_df


def evaluate_secondary_outcomes(
    pred_df: pd.DataFrame,
    quantiles: Sequence[float] = DEFAULT_QUANTILE_GRID,
    thresholds: Tuple[float, float] = (4.0, 8.0),
) -> Dict[str, Any]:
    """Compute Secondary / Exploratory metrics: Total DHW CRPS/MAE/RMSE, PR-AUC, BSS, and ECE."""
    df = pred_df.dropna(subset=["delta_dhw_future", "dhw_target"]).copy()
    warm = df[df["is_warm_season"].astype(bool)]
    sub = warm if not warm.empty else df

    q_delta_cols = [
        f"pred_delta_{f'{tau:.3f}'.rstrip('0').rstrip('.').replace('0.', 'q')}" for tau in quantiles
    ]
    q_total_cols = [
        f"pred_dhw_{f'{tau:.3f}'.rstrip('0').rstrip('.').replace('0.', 'q')}" for tau in quantiles
    ]

    y_delta = sub["delta_dhw_future"].to_numpy(dtype=np.float64)
    y_total = sub["dhw_target"].to_numpy(dtype=np.float64)

    crps_delta = float(np.mean(compute_sample_quantile_crps(y_delta, sub[q_delta_cols].to_numpy(), quantiles)))
    crps_total = float(np.mean(compute_sample_quantile_crps(y_total, sub[q_total_cols].to_numpy(), quantiles)))

    med_col = "pred_dhw_q5" if "pred_dhw_q5" in sub.columns else q_total_cols[len(q_total_cols) // 2]
    y_med = sub[med_col].to_numpy(dtype=np.float64)
    mae_total = float(np.mean(np.abs(y_med - y_total)))
    rmse_total = float(np.sqrt(np.mean((y_med - y_total) ** 2)))

    out: Dict[str, Any] = {
        "n_warm_samples": int(len(sub)),
        "warm_crps_delta_dhw": crps_delta,
        "warm_crps_total_dhw": crps_total,
        "warm_mae_total_dhw": mae_total,
        "warm_rmse_total_dhw": rmse_total,
    }

    for thr, p_col in ((thresholds[0], "prob_cal_ge4"), (thresholds[1], "prob_cal_ge8")):
        tag = f"ge{int(thr)}"
        if p_col in sub.columns:
            y_bin = (y_total >= float(thr)).astype(int)
            p_hat = sub[p_col].to_numpy(dtype=np.float64)
            n_pos = int(np.sum(y_bin == 1))
            pr_auc = float(average_precision_score(y_bin, p_hat)) if 0 < n_pos < len(y_bin) else float("nan")
            bs, bss = compute_brier_skill_score(y_bin, p_hat)
            ece, _ = compute_ece_and_reliability_bins(y_bin, p_hat, n_bins=10)
            out[f"n_pos_{tag}"] = n_pos
            out[f"pr_auc_{tag}"] = pr_auc
            out[f"brier_{tag}"] = bs
            out[f"bss_{tag}"] = bss
            out[f"ece_{tag}"] = ece

    return out


def aggregate_multiseed_mean_std(
    per_seed_df: pd.DataFrame,
    group_cols: Sequence[str],
    metric_cols: Sequence[str],
) -> pd.DataFrame:
    """Aggregate multi-seed evaluation tables into `Mean +- Std` (DATA_RULES.md Section 6)."""
    if per_seed_df.empty:
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    for keys, grp in per_seed_df.groupby(list(group_cols), dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec: Dict[str, Any] = {col: val for col, val in zip(group_cols, keys)}
        rec["n_seeds"] = int(grp["seed"].nunique()) if "seed" in grp.columns else int(len(grp))
        for m in metric_cols:
            vals = pd.to_numeric(grp[m], errors="coerce").dropna().to_numpy(dtype=np.float64)
            if vals.size == 0:
                rec[f"{m}_mean"] = np.nan
                rec[f"{m}_std"] = np.nan
                rec[f"{m}_fmt"] = "N/A"
            else:
                mu = float(np.mean(vals))
                sd = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
                rec[f"{m}_mean"] = mu
                rec[f"{m}_std"] = sd
                rec[f"{m}_fmt"] = f"{mu:.4f} ± {sd:.4f}"
        rows.append(rec)
    return pd.DataFrame(rows)
