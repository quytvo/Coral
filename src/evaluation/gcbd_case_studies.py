"""GCBD Ecological Plausibility Case-Studies & Coastal Upwelling Error Analysis (`src/evaluation/gcbd_case_studies.py`).

Implements Component 5 (`gcbd_case_studies.py`) per IMPLEMENTATION_PLAN.md & Peer-Review m2, m5:
- Pairs strictly date-QC'd South China Sea `GCBD` field dive surveys (`<= 10 km` to nearest valid CRW `0.05 deg`
  reef pixel) with:
    1. Monthly operational seasonal forecast bulletins issued `4, 8, 12` weeks ahead of the survey,
    2. Weekly CRW observed thermal stress tracking (`m2`), and
    3. Peak observed/forecast DHW inside the biological lag window `[survey_date - 42 days, survey_date + 14 days]` (`m5`).
- Explicitly frames all GCBD evaluations as **ecological plausibility case-studies** (never computing
  ROC-AUC / PR-AUC on opportunistic presence-heavy dive samples per Peer-Review m5).
- Exports structured error analysis tables isolating **Nha Trang - Ninh Thuan (`coastal_upwelling`)**
  vs. offshore archipelagos (`hoang_sa`, `truong_sa`) for Writing Lead (Người B).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def match_gcbd_surveys_to_forecasts(
    gcbd_curated_df: pd.DataFrame,
    crw_clusters_daily_df: pd.DataFrame,
    forecast_preds_df: pd.DataFrame,
    require_within_10km: bool = True,
    lag_window_days: Tuple[int, int] = (-42, 14),
    lead_weeks_list: Sequence[int] = (4, 8, 12),
) -> pd.DataFrame:
    """Match curated SCS GCBD dive surveys to observed CRW peak DHW and 4/8/12-week operational bulletins."""
    gcbd = gcbd_curated_df.copy()
    gcbd["survey_date"] = pd.to_datetime(gcbd["survey_date"]).dt.normalize()
    if require_within_10km and "within_10km_reef_pixel" in gcbd.columns:
        gcbd = gcbd[gcbd["within_10km_reef_pixel"].astype(bool)].copy()

    if gcbd.empty:
        return pd.DataFrame()

    crw = crw_clusters_daily_df.copy()
    crw["date"] = pd.to_datetime(crw["date"]).dt.normalize()
    crw_by_cluster = {
        str(cid): grp.sort_values("date").set_index("date")["dhw_mean"]
        for cid, grp in crw.groupby("cluster_id")
    }

    preds = forecast_preds_df.copy()
    preds["issue_date"] = pd.to_datetime(preds["issue_date"]).dt.normalize()
    preds["target_date"] = pd.to_datetime(preds["target_date"]).dt.normalize()

    rows: List[Dict[str, Any]] = []
    lag_lo, lag_hi = int(lag_window_days[0]), int(lag_window_days[1])

    for rec in gcbd.itertuples(index=False):
        s_date = pd.Timestamp(rec.survey_date)
        cid = str(rec.nearest_cluster_id)
        win_start = s_date + pd.Timedelta(days=lag_lo)
        win_end = s_date + pd.Timedelta(days=lag_hi)

        # Weekly / daily CRW observed DHW tracking inside biological lag window [-42d, +14d]
        crw_s = crw_by_cluster.get(cid)
        if crw_s is not None:
            crw_win = crw_s.loc[win_start:win_end]
            obs_dhw_peak = float(crw_win.max()) if not crw_win.empty else np.nan
            obs_dhw_at_survey = float(crw_s.loc[s_date]) if s_date in crw_s.index else np.nan
        else:
            obs_dhw_peak = np.nan
            obs_dhw_at_survey = np.nan

        out_row: Dict[str, Any] = {
            "evaluation_role": "ecological_plausibility_case_study",
            "sample_id": str(getattr(rec, "sample_id", "")),
            "site_name": str(getattr(rec, "site_name", "")),
            "cluster_id": cid,
            "survey_date": s_date,
            "el_nino_episode": str(getattr(rec, "el_nino_episode", "")),
            "percent_bleaching": float(rec.percent_bleaching),
            "nearest_reef_pixel_km": float(getattr(rec, "nearest_reef_pixel_km", np.nan)),
            "obs_crw_dhw_at_survey": obs_dhw_at_survey,
            "obs_crw_dhw_peak_lag_win": obs_dhw_peak,
        }

        # Match operational seasonal forecasts whose target_date lands inside [survey - 42d, survey + 14d]
        for h in lead_weeks_list:
            h_int = int(h)
            sub_p = preds[
                (preds["cluster_id"].astype(str) == cid)
                & (preds["lead_weeks"].astype(int) == h_int)
                & (preds["target_date"] >= win_start)
                & (preds["target_date"] <= win_end)
            ]
            if sub_p.empty:
                out_row[f"pred_dhw_q50_{h_int}w"] = np.nan
                out_row[f"prob_cal_ge4_{h_int}w"] = np.nan
                out_row[f"prob_cal_ge8_{h_int}w"] = np.nan
                out_row[f"nexcp_upper_dhw_{h_int}w"] = np.nan
                out_row[f"matched_issue_date_{h_int}w"] = pd.NaT
            else:
                # Pick forecast with peak predicted median DHW inside the ecological lag window
                med_col = "pred_dhw_q5" if "pred_dhw_q5" in sub_p.columns else "pred_dhw_q50"
                best_idx = sub_p[med_col].idxmax() if med_col in sub_p.columns else sub_p.index[0]
                best = sub_p.loc[best_idx]
                out_row[f"pred_dhw_q50_{h_int}w"] = float(best.get(med_col, np.nan))
                out_row[f"prob_cal_ge4_{h_int}w"] = float(best.get("prob_cal_ge4", np.nan))
                out_row[f"prob_cal_ge8_{h_int}w"] = float(best.get("prob_cal_ge8", np.nan))
                out_row[f"nexcp_upper_dhw_{h_int}w"] = float(best.get("nexcp_upper_dhw", np.nan))
                out_row[f"matched_issue_date_{h_int}w"] = pd.Timestamp(best["issue_date"])

        rows.append(out_row)

    return pd.DataFrame(rows).sort_values(["el_nino_episode", "survey_date"]).reset_index(drop=True)


def summarize_gcbd_episodes(matched_gcbd_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize ecological case-study concordance across major SCS El Nino bleaching episodes."""
    if matched_gcbd_df.empty:
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    for episode, grp in matched_gcbd_df.groupby("el_nino_episode"):
        rows.append(
            {
                "el_nino_episode": str(episode),
                "n_surveys_within_10km": int(len(grp)),
                "mean_percent_bleaching": float(grp["percent_bleaching"].mean()),
                "max_percent_bleaching": float(grp["percent_bleaching"].max()),
                "mean_obs_peak_dhw": float(grp["obs_crw_dhw_peak_lag_win"].mean()),
                "mean_pred_dhw_4w": float(grp["pred_dhw_q50_4w"].mean()) if "pred_dhw_q50_4w" in grp else np.nan,
                "mean_pred_dhw_8w": float(grp["pred_dhw_q50_8w"].mean()) if "pred_dhw_q50_8w" in grp else np.nan,
                "mean_prob_ge4_8w": float(grp["prob_cal_ge4_8w"].mean()) if "prob_cal_ge4_8w" in grp else np.nan,
                "mean_prob_ge8_8w": float(grp["prob_cal_ge8_8w"].mean()) if "prob_cal_ge8_8w" in grp else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values("el_nino_episode").reset_index(drop=True)


def analyze_coastal_upwelling_errors(
    eval_preds_df: pd.DataFrame,
    upwelling_cluster_id: str = "nha_trang_ninh_thuan",
) -> pd.DataFrame:
    """Error analysis isolating Nha Trang - Ninh Thuan coastal upwelling vs. offshore SCS archipelagos."""
    df = eval_preds_df.dropna(subset=["dhw_target"]).copy()
    warm = df[df["is_warm_season"].astype(bool)].copy()
    if warm.empty:
        warm = df

    med_col = "pred_dhw_q5" if "pred_dhw_q5" in warm.columns else "pred_dhw_q50"
    if med_col not in warm.columns:
        raise KeyError("Expected median DHW prediction column (`pred_dhw_q5` or `pred_dhw_q50`) in eval_preds_df.")

    warm["residual_dhw"] = warm[med_col] - warm["dhw_target"]
    warm["abs_error_dhw"] = np.abs(warm["residual_dhw"])
    warm["is_sw_monsoon_upwelling_peak"] = warm["init_month"].isin([6, 7, 8])

    rows: List[Dict[str, Any]] = []
    for (cid, h, upw_peak), grp in warm.groupby(["cluster_id", "lead_weeks", "is_sw_monsoon_upwelling_peak"]):
        covered = (
            (grp["dhw_target"] >= grp["nexcp_lower_dhw"]) & (grp["dhw_target"] <= grp["nexcp_upper_dhw"])
            if {"nexcp_lower_dhw", "nexcp_upper_dhw"}.issubset(grp.columns)
            else pd.Series(dtype=float)
        )
        rows.append(
            {
                "cluster_id": str(cid),
                "is_target_upwelling_zone": str(cid) == upwelling_cluster_id,
                "lead_weeks": int(h),
                "sw_monsoon_jun_aug": bool(upw_peak),
                "n_samples": int(len(grp)),
                "mean_obs_dhw": float(grp["dhw_target"].mean()),
                "mean_bias_pred_minus_obs": float(grp["residual_dhw"].mean()),
                "mae_dhw": float(grp["abs_error_dhw"].mean()),
                "rmse_dhw": float(np.sqrt(np.mean(grp["residual_dhw"] ** 2))),
                "nexcp_coverage": float(covered.mean()) if not covered.empty else np.nan,
            }
        )

    return pd.DataFrame(rows).sort_values(
        ["is_target_upwelling_zone", "cluster_id", "lead_weeks", "sw_monsoon_jun_aug"],
        ascending=[False, True, True, False],
    ).reset_index(drop=True)
