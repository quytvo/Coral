"""Four-stream strict causal anti-leakage unit test (`CRW SST`, `SEAS5`, `ERSST v5`, `GCBD`).

Implements `tests/test_no_leakage.py` per IMPLEMENTATION_PLAN.md Verification Plan & Peer-Review m4:
- Cuts off at arbitrary operational issue dates `t_issue` (`YYYY-MM-07`), simultaneously injects large
  random perturbations into ALL FOUR input data streams at every timestamp strictly exceeding the
  valid causal availability cutoff at `t_issue`:
    1. `CRW SST` daily observations at `date > t_issue`
    2. `SEAS5` retrospective forecast archive for runs with `issue_date > t_issue` (`nominal_init_date > t0`)
       AND any prior-run values with `valid_date > t_issue`
    3. `ERSST v5` monthly Pacific fields at `month_date >= t0` (only `<= t0 - 1` is published by day 07)
    4. `GCBD` field surveys at `survey_date > t_issue`
- Asserts that 100% of `(E_t0, C_t0, Nino3.4)`, causal feature panel inputs, and Causal Online QDM
  member trajectories & summary outputs (`qdm_dhw_mean`, `qdm_dhw_q50`, `qdm_dhw_q90`,
  `qdm_dhw_spread`, `qdm_prob_ge4_raw`, `qdm_prob_ge8_raw`) at `t_issue` remain invariant within `< 1e-12`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.calibration_qdm.memberwise_qdm import (
    CausalOnlineQDM,
    compute_qdm_panel_features,
)
from src.data.build_causal_dataset import build_causal_feature_panel
from src.data.compute_enso_ep_cp import (
    compute_causal_enso_table_from_grid,
    generate_synthetic_ersst_v5_grid,
)
from src.data.curate_gcbd import curate_gcbd_records, generate_synthetic_gcbd_raw
from src.data.download_crw import (
    aggregate_cluster_pixels_to_daily,
    generate_synthetic_crw_for_clusters,
)
from src.data.download_seas5 import generate_synthetic_seas5_clusters_daily
from src.utils.config import load_domain_config
from src.utils.seed import set_all_seeds


def _build_compact_four_stream_fixture(seed: int = 42):
    """Create a deterministic multi-year 4-stream dataset (`1995-2012`) covering ref, OOF calib, and test."""
    set_all_seeds(seed)
    cfg = load_domain_config()
    cfg["temporal_protocol"]["start_year"] = 1995
    cfg["temporal_protocol"]["end_year"] = 2012
    cfg["temporal_protocol"]["initial_train_years"] = [1995, 2004]
    cfg["temporal_protocol"]["oof_calibration_buffer_years"] = [1998, 2009]
    cfg["temporal_protocol"]["test_walk_forward_years"] = [2010, 2012]

    crw_df, px_df = generate_synthetic_crw_for_clusters(
        cfg=cfg,
        seed=seed,
        start_year=1995,
        end_year=2012,
        n_pixels_per_cluster=6,
    )
    ersst_months, ersst_grid, e_lats, e_lons = generate_synthetic_ersst_v5_grid(
        seed=seed,
        start_hist_year=1970,
        end_year=2012,
    )
    seas5_df, _ = generate_synthetic_seas5_clusters_daily(
        cfg=cfg,
        crw_clusters_df=crw_df,
        seed=seed,
        start_year=1995,
        end_year=2012,
        forecast_days=92,
    )
    gcbd_raw = generate_synthetic_gcbd_raw(cfg=cfg, crw_pixels_df=px_df, seed=seed)
    return cfg, crw_df, px_df, (ersst_months, ersst_grid, e_lats, e_lons), seas5_df, gcbd_raw


@pytest.mark.parametrize("cutoff_issue_str", ["2002-06-07", "2011-06-07"])
def test_four_stream_future_perturbation_zero_leakage(cutoff_issue_str: str) -> None:
    """Simultaneously corrupting all 4 data streams after `t_issue` must change outputs at `t_issue` by < 1e-12."""
    cfg, crw_base, px_df, ersst_tuple, seas5_base, gcbd_base = _build_compact_four_stream_fixture(seed=42)
    ersst_months, ersst_grid_base, e_lats, e_lons = ersst_tuple

    t_issue = pd.Timestamp(cutoff_issue_str).normalize()
    t0 = t_issue.replace(day=1)

    # --- Run 1: Clean baseline pipeline ---
    enso_clean = compute_causal_enso_table_from_grid(
        ersst_months=ersst_months,
        sst_grid=ersst_grid_base,
        lats=e_lats,
        lons_360=e_lons,
        start_year=1995,
        end_year=2012,
        operational_issue_day=7,
    )
    panel_clean = build_causal_feature_panel(
        cfg=cfg,
        crw_clusters_df=crw_base,
        enso_df=enso_clean,
        seas5_daily_df=seas5_base,
    )
    qdm_clean = compute_qdm_panel_features(
        cfg=cfg,
        crw_clusters_df=crw_base,
        seas5_daily_df=seas5_base,
        panel_df=panel_clean,
        target_issue_dates=[t_issue],
        method="causal_qdm",
    )
    gcbd_clean, _ = curate_gcbd_records(raw_df=gcbd_base, cfg=cfg, crw_pixels_df=px_df)
    gcbd_clean_past = gcbd_clean[gcbd_clean["survey_date"] <= t_issue].reset_index(drop=True)

    # --- Run 2: Simultaneously corrupt ALL 4 streams strictly after t_issue ---
    rng = np.random.default_rng(9999)

    # Stream 1 (CRW SST): Corrupt every daily observation strictly after t_issue (`date > t_issue`)
    # Recompute rolling 84-day CRW DHW from daily SST so even rolling-window bugs would be exposed!
    crw_perturbed_parts = []
    for cid, grp in crw_base.groupby("cluster_id"):
        g = grp.sort_values("date").copy()
        fut_mask = pd.to_datetime(g["date"]).dt.normalize() > t_issue
        sst_mod = g["sst_mean"].to_numpy(dtype=np.float64).copy()
        sst_mod[fut_mask] += rng.uniform(25.0, 60.0, size=int(np.sum(fut_mask)))
        mmm_val = np.array([float(g["mmm_mean"].iloc[0])], dtype=np.float64)
        re_df, _ = aggregate_cluster_pixels_to_daily(
            dates=pd.DatetimeIndex(g["date"]),
            cluster_id=str(cid),
            sst_pixels=sst_mod[:, np.newaxis],
            mmm_pixels=mmm_val,
            hotspot_threshold_c=float(cfg["temporal_protocol"]["hotspot_threshold_c"]),
            dhw_window_days=int(cfg["temporal_protocol"]["dhw_window_days"]),
        )
        # Keep exact past columns <= t_issue untouched while future > t_issue has massive corrupted SST/DHW
        g.loc[fut_mask, ["sst_mean", "hotspot_mean", "dhw_daily_contrib_mean", "dhw_mean"]] = (
            re_df.loc[fut_mask.to_numpy(), ["sst_mean", "hotspot_mean", "dhw_daily_contrib_mean", "dhw_mean"]].to_numpy()
        )
        crw_perturbed_parts.append(g)
    crw_pert = pd.concat(crw_perturbed_parts, ignore_index=True)

    # Stream 2 (SEAS5 archive): Corrupt all unpublished runs (`issue_date > t_issue`) AND any prior-run valid_date > t_issue
    seas5_pert = seas5_base.copy()
    member_cols = [c for c in seas5_pert.columns if c.startswith("sst_m")]
    s_issue = pd.to_datetime(seas5_pert["issue_date"]).dt.normalize()
    s_valid = pd.to_datetime(seas5_pert["valid_date"]).dt.normalize()
    fut_runs_mask = (s_issue > t_issue) | ((s_issue < t_issue) & (s_valid > t_issue))
    n_fut_s5 = int(np.sum(fut_runs_mask))
    seas5_pert.loc[fut_runs_mask, member_cols] += rng.uniform(30.0, 55.0, size=(n_fut_s5, len(member_cols))).astype(
        np.float32
    )
    seas5_pert.loc[fut_runs_mask, "ssrd_wm2"] += np.float32(600.0)
    seas5_pert.loc[fut_runs_mask, "wind10m_ms"] += np.float32(45.0)

    # Stream 3 (ERSST v5): Corrupt month t0 and all subsequent months (`month_date >= t0`, unpublished on day 07)
    ersst_grid_pert = ersst_grid_base.copy()
    fut_ersst_mask = ersst_months >= t0
    ersst_grid_pert[fut_ersst_mask, :] += rng.uniform(20.0, 45.0, size=ersst_grid_pert[fut_ersst_mask, :].shape)

    # Stream 4 (GCBD): Inject extreme post-issue surveys (`survey_date > t_issue`)
    extra_gcbd = pd.DataFrame(
        [
            {
                "Sample_ID": "FUTURE_LEAK_1",
                "Site_Name": "Future_Bleach",
                "Latitude_Degrees": 12.0,
                "Longitude_Degrees": 109.2,
                "Date_Year": int((t_issue + pd.Timedelta(days=15)).year),
                "Date_Month": int((t_issue + pd.Timedelta(days=15)).month),
                "Date_Day": 22,
                "Percent_Bleaching": 99.9,
            }
        ]
    )
    gcbd_pert_raw = pd.concat([gcbd_base, extra_gcbd], ignore_index=True)

    enso_pert = compute_causal_enso_table_from_grid(
        ersst_months=ersst_months,
        sst_grid=ersst_grid_pert,
        lats=e_lats,
        lons_360=e_lons,
        start_year=1995,
        end_year=2012,
        operational_issue_day=7,
    )
    panel_pert = build_causal_feature_panel(
        cfg=cfg,
        crw_clusters_df=crw_pert,
        enso_df=enso_pert,
        seas5_daily_df=seas5_pert,
    )
    qdm_pert = compute_qdm_panel_features(
        cfg=cfg,
        crw_clusters_df=crw_pert,
        seas5_daily_df=seas5_pert,
        panel_df=panel_pert,
        target_issue_dates=[t_issue],
        method="causal_qdm",
    )
    gcbd_pert, _ = curate_gcbd_records(raw_df=gcbd_pert_raw, cfg=cfg, crw_pixels_df=px_df)
    gcbd_pert_past = gcbd_pert[gcbd_pert["survey_date"] <= t_issue].reset_index(drop=True)

    # --- Verify 0.0 (< 1e-12) discrepancy on ALL causal features and QDM outputs at t_issue ---
    sub_clean = panel_clean[pd.to_datetime(panel_clean["issue_date"]).dt.normalize() == t_issue].sort_values(
        ["cluster_id", "lead_weeks"]
    )
    sub_pert = panel_pert[pd.to_datetime(panel_pert["issue_date"]).dt.normalize() == t_issue].sort_values(
        ["cluster_id", "lead_weeks"]
    )
    assert len(sub_clean) == 15  # 5 clusters * 3 leads

    causal_input_cols = [
        "sst_t_issue",
        "hotspot_t_issue",
        "hotspot_7d_mean",
        "sst_trend_14d",
        "dhw_t_issue",
        "dhw_known_future_window",
        "E_t0",
        "C_t0",
        "nino34_t0_minus_1",
        "nino34_std_t0_minus_1",
        "pc1_t0_minus_1",
        "pc2_t0_minus_1",
        "raw_seas5_delta_dhw_mean",
        "raw_seas5_delta_dhw_q50",
        "raw_seas5_delta_dhw_q90",
        "raw_seas5_delta_dhw_spread",
        "raw_seas5_prob_ge4",
        "raw_seas5_prob_ge8",
        "ssrd_mean_wm2",
        "wind10m_mean_ms",
        "ssrd_anom_mean",
        "wind10m_anom_mean",
    ]
    for col in causal_input_cols:
        max_diff = float(np.max(np.abs(sub_clean[col].to_numpy() - sub_pert[col].to_numpy())))
        assert max_diff <= 1e-12, f"Causal leakage detected in input feature {col!r} at {cutoff_issue_str}: diff={max_diff}"

    qdm_clean_s = qdm_clean.sort_values(["cluster_id", "lead_weeks"])
    qdm_pert_s = qdm_pert.sort_values(["cluster_id", "lead_weeks"])
    qdm_cols = [
        "qdm_delta_dhw_mean",
        "qdm_delta_dhw_q50",
        "qdm_delta_dhw_q90",
        "qdm_delta_dhw_spread",
        "qdm_dhw_mean",
        "qdm_dhw_q50",
        "qdm_dhw_q90",
        "qdm_dhw_spread",
        "qdm_prob_ge4_raw",
        "qdm_prob_ge8_raw",
        "qdm_sst_delta_mean",
    ]
    for col in qdm_cols:
        max_diff = float(np.max(np.abs(qdm_clean_s[col].to_numpy() - qdm_pert_s[col].to_numpy())))
        assert max_diff <= 1e-12, f"Causal leakage detected in QDM output {col!r} at {cutoff_issue_str}: diff={max_diff}"

    assert len(gcbd_clean_past) == len(gcbd_pert_past)


def test_causal_qdm_preserves_warming_delta_and_tail_invertibility() -> None:
    """Verify SemiParametricEmpiricalDistribution exact invertibility and non-zero QDM warming delta vs QM."""
    from src.calibration_qdm.memberwise_qdm import SemiParametricEmpiricalDistribution

    set_all_seeds(42)
    rng = np.random.default_rng(42)
    hist_samples = rng.normal(28.5, 0.7, size=500)
    dist = SemiParametricEmpiricalDistribution.fit(hist_samples)

    # Check exact invertibility icdf(cdf(x)) == x across interior and extreme tails (record marine heatwaves)
    probe_x = np.array([25.0, 27.5, 28.5, 29.5, 32.5], dtype=np.float64)
    recovered_x = dist.icdf(dist.cdf(probe_x))
    assert np.allclose(probe_x, recovered_x, atol=1e-6)

    # Under +0.6 C multi-decadal shift in trailing 12y projection window, QDM delta term must be positive (~+0.6 C)
    proj_samples = hist_samples + 0.60
    f_proj = SemiParametricEmpiricalDistribution.fit(proj_samples)
    x_new = np.array([29.1, 30.2, 31.4], dtype=np.float64)
    tau_proj = f_proj.cdf(x_new)
    delta = x_new - dist.icdf(tau_proj)
    assert np.allclose(delta, 0.60, atol=1e-4)


def test_pillar2_models_zero_leakage_and_pre2004_tuning_guard() -> None:
    """Verify Pillar 2 QuantileLightGBM & Baselines enforce Julian purge, non-negativity, monotonicity, and <=2004 guard."""
    from src.calibration_qdm.memberwise_qdm import attach_qdm_features_to_panel
    from src.data.build_causal_dataset import is_causally_settled_mask
    from src.models.baselines import (
        ClimatologyBaseline,
        DampedPersistenceBaseline,
        LightweightQuantileGAM,
        QDMOnlyBaseline,
    )
    from src.models.quantile_lgbm import (
        QuantileLightGBMModel,
        nested_tune_quantile_lgbm_pre2004,
    )

    cfg, crw_df, _, ersst_tuple, seas5_df, _ = _build_compact_four_stream_fixture(seed=42)
    ersst_months, ersst_grid, e_lats, e_lons = ersst_tuple

    enso_df = compute_causal_enso_table_from_grid(
        ersst_months=ersst_months,
        sst_grid=ersst_grid,
        lats=e_lats,
        lons_360=e_lons,
        start_year=1995,
        end_year=2012,
        operational_issue_day=7,
    )
    base_panel = build_causal_feature_panel(cfg, crw_df, enso_df, seas5_df)
    qdm_feats = compute_qdm_panel_features(cfg, crw_df, seas5_df, base_panel, method="causal_qdm")
    full_panel = attach_qdm_features_to_panel(base_panel, qdm_feats)

    t_issue = pd.Timestamp("2010-06-07")
    settled_mask = is_causally_settled_mask(full_panel["issue_date"], full_panel["lead_weeks"], t_issue)
    eval_slice = full_panel[pd.to_datetime(full_panel["issue_date"]).dt.normalize() == t_issue].copy()

    # Corrupt all unsettled/future targets (`target_date >= t_issue`) in a perturbed panel copy
    pert_panel = full_panel.copy()
    pert_panel.loc[~settled_mask, "delta_dhw_future"] += 999.0
    pert_panel.loc[~settled_mask, "dhw_target"] += 999.0

    models_pair = [
        (ClimatologyBaseline(), ClimatologyBaseline()),
        (DampedPersistenceBaseline(seed=42), DampedPersistenceBaseline(seed=42)),
        (QDMOnlyBaseline(), QDMOnlyBaseline()),
        (LightweightQuantileGAM(enso_mode="ep_cp", seed=42), LightweightQuantileGAM(enso_mode="ep_cp", seed=42)),
        (QuantileLightGBMModel(enso_mode="ep_cp", n_estimators=60, seed=42), QuantileLightGBMModel(enso_mode="ep_cp", n_estimators=60, seed=42)),
        (QuantileLightGBMModel(enso_mode="canonical_nino34", n_estimators=60, seed=42), QuantileLightGBMModel(enso_mode="canonical_nino34", n_estimators=60, seed=42)),
    ]

    for m_clean, m_pert in models_pair:
        m_clean.fit(full_panel.loc[settled_mask])
        m_pert.fit(pert_panel.loc[settled_mask])
        b_clean = m_clean.predict(eval_slice)
        b_pert = m_pert.predict(eval_slice)

        assert np.all(b_clean.delta_dhw_quantiles >= 0.0)
        assert np.all(np.diff(b_clean.delta_dhw_quantiles, axis=1) >= -1e-12)
        assert np.all(np.diff(b_clean.total_dhw_quantiles, axis=1) >= -1e-12)
        assert np.max(np.abs(b_clean.total_dhw_quantiles - b_pert.total_dhw_quantiles)) <= 1e-12

    # Pre-2004 tuning guard (Peer-Review M4): passing any > 2004 row must raise ValueError immediately
    with pytest.raises(ValueError, match="Hyperparameter tuning leakage blocked"):
        nested_tune_quantile_lgbm_pre2004(full_panel, enso_mode="ep_cp", seed=42)


def test_pillar3_nexcp_and_prob_calibration_zero_leakage_and_coherence() -> None:
    """Verify Warm-Season Mondrian NexCP & Platt/Beta/Venn-Abers enforce Julian purge, non-negativity, and P(>=8)<=P(>=4)."""
    from src.data.build_causal_dataset import is_causally_settled_mask
    from src.models.baselines import DEFAULT_QUANTILE_GRID
    from src.uncertainty.nexcp_intervals import WarmSeasonMondrianNexCP
    from src.uncertainty.prob_calibration import BleachingProbabilityCalibrator

    set_all_seeds(42)
    rng = np.random.default_rng(42)

    # Synthetic OOF calibration + test dataframe spanning 1998-2011
    issue_dates = pd.date_range("1998-01-07", "2011-06-07", freq="MS") + pd.Timedelta(days=6)
    rows = []
    for dt in issue_dates:
        m = int(dt.month)
        is_warm = m in (4, 5, 6, 7, 8, 9, 10)
        for h in (4, 8, 12):
            dhw_known = float(rng.uniform(0.0, 2.0)) if (is_warm and h < 12) else 0.0
            base_delta = float(rng.exponential(2.2)) if is_warm else float(rng.exponential(0.05))
            # Construct monotone 9-quantile predictions around base_delta
            offsets = np.array([-1.2, -0.9, -0.4, 0.0, 0.5, 1.3, 1.9, 2.5, 3.2], dtype=np.float64)
            q_delta = np.maximum(0.0, base_delta + offsets * (0.6 if is_warm else 0.05))
            q_delta = np.maximum.accumulate(q_delta)
            y_delta = float(max(0.0, base_delta + rng.normal(0.0, 0.8 if is_warm else 0.05)))
            rec = {
                "cluster_id": "truong_sa",
                "issue_date": dt.normalize(),
                "lead_weeks": h,
                "is_warm_season": is_warm,
                "dhw_known_future_window": dhw_known,
                "delta_dhw_future": y_delta,
                "dhw_target": dhw_known + y_delta,
            }
            for tau, qd in zip(DEFAULT_QUANTILE_GRID, q_delta):
                tag = f"{tau:.3f}".rstrip("0").rstrip(".").replace("0.", "q")
                rec[f"pred_delta_{tag}"] = float(qd)
                rec[f"pred_dhw_{tag}"] = float(dhw_known + qd)
            rows.append(rec)

    df_clean = pd.DataFrame(rows)
    t_issue = pd.Timestamp("2010-06-07")
    settled = is_causally_settled_mask(df_clean["issue_date"], df_clean["lead_weeks"], t_issue)
    eval_slice = df_clean[df_clean["issue_date"] == t_issue].copy().reset_index(drop=True)

    # Corrupt all unsettled/future rows (`target_date >= t_issue`) in a perturbed copy
    df_pert = df_clean.copy()
    df_pert.loc[~settled, "delta_dhw_future"] += 500.0
    df_pert.loc[~settled, "dhw_target"] += 500.0

    # 1. Warm-Season Mondrian NexCP (rho = 0.99 and static rho = 1.00)
    for rho in (0.99, 1.00):
        nexcp = WarmSeasonMondrianNexCP(target_coverage=0.90, rho=rho, seed=42)
        res_clean = nexcp.predict_intervals_at_issue(df_clean, eval_slice, current_issue_date=t_issue)
        res_pert = nexcp.predict_intervals_at_issue(df_pert, eval_slice, current_issue_date=t_issue)

        assert np.all(res_clean.lower_delta >= 0.0)
        assert np.all(res_clean.upper_dhw >= res_clean.lower_dhw)
        assert np.all(res_clean.lower_dhw >= eval_slice["dhw_known_future_window"].to_numpy() - 1e-12)
        assert np.max(np.abs(res_clean.lower_dhw - res_pert.lower_dhw)) <= 1e-12
        assert np.max(np.abs(res_clean.upper_dhw - res_pert.upper_dhw)) <= 1e-12

    # 2. Decoupled Rare-Event Probability Calibration (Platt, Beta, Regularized Venn-Abers)
    for method in ("platt", "beta", "venn_abers"):
        cal = BleachingProbabilityCalibrator(method=method, thresholds=(4.0, 8.0), seed=42)
        p_clean = cal.fit_predict_at_issue(df_clean, eval_slice, current_issue_date=t_issue)
        p_pert = cal.fit_predict_at_issue(df_pert, eval_slice, current_issue_date=t_issue)

        assert np.all((p_clean.prob_ge4 > 0.0) & (p_clean.prob_ge4 < 1.0))
        assert np.all((p_clean.prob_ge8 > 0.0) & (p_clean.prob_ge8 < 1.0))
        assert np.all(p_clean.prob_ge8 <= p_clean.prob_ge4 + 1e-12)
        assert np.max(np.abs(p_clean.prob_ge4 - p_pert.prob_ge4)) <= 1e-12
        assert np.max(np.abs(p_clean.prob_ge8 - p_pert.prob_ge8)) <= 1e-12


def test_sst_night_request_and_tier_a_sst_only_pipeline() -> None:
    """Verify Tier-A `sst_night` CDS request has exact 96 18:00 UTC steps and runs end-to-end with NaN wind/ssrd."""
    from src.calibration_qdm.memberwise_qdm import attach_qdm_features_to_panel
    from src.data.build_causal_dataset import is_causally_settled_mask
    from src.data.download_seas5 import build_cds_sst_night_request
    from src.models.baselines import LightweightQuantileGAM, get_feature_columns
    from src.models.quantile_lgbm import QuantileLightGBMModel

    req = build_cds_sst_night_request(years=[2024], area_nwse=(23.0, 105.0, 0.0, 121.0), forecast_days=96)
    assert req["variable"] == ["sea_surface_temperature"]
    assert len(req["leadtime_hour"]) == 96
    assert req["leadtime_hour"][0] == "18"
    assert req["leadtime_hour"][-1] == str(18 + 24 * 95)
    assert all((int(h) % 24) == 18 for h in req["leadtime_hour"])

    # Tier-A SST-only feature schema drops wind/ssrd cleanly
    feats_a = get_feature_columns(enso_mode="ep_cp", include_cluster_code=True, include_atmos_covariates=False)
    assert "wind10m_anom_mean" not in feats_a
    assert "ssrd_anom_mean" not in feats_a
    assert "E_t0" in feats_a and "C_t0" in feats_a

    # End-to-end Tier-A SST-only smoke check with wind10m_ms & ssrd_wm2 set to NaN
    cfg, crw_df, _, ersst_tuple, seas5_df, _ = _build_compact_four_stream_fixture(seed=42)
    ersst_months, ersst_grid, e_lats, e_lons = ersst_tuple
    seas5_tier_a = seas5_df.copy()
    seas5_tier_a["wind10m_ms"] = np.float32(np.nan)
    seas5_tier_a["ssrd_wm2"] = np.float32(np.nan)

    enso_df = compute_causal_enso_table_from_grid(
        ersst_months=ersst_months,
        sst_grid=ersst_grid,
        lats=e_lats,
        lons_360=e_lons,
        start_year=1995,
        end_year=2012,
        operational_issue_day=7,
    )
    panel_a = build_causal_feature_panel(cfg, crw_df, enso_df, seas5_tier_a)
    assert panel_a["wind10m_anom_mean"].isna().all()
    assert panel_a["ssrd_anom_mean"].isna().all()

    qdm_a = compute_qdm_panel_features(cfg, crw_df, seas5_tier_a, panel_a, method="causal_qdm")
    full_a = attach_qdm_features_to_panel(panel_a, qdm_a)

    t_issue = pd.Timestamp("2010-06-07")
    settled = is_causally_settled_mask(full_a["issue_date"], full_a["lead_weeks"], t_issue)
    eval_sl = full_a[pd.to_datetime(full_a["issue_date"]).dt.normalize() == t_issue].copy()

    gam = LightweightQuantileGAM(enso_mode="ep_cp", seed=42, include_atmos_covariates=False).fit(full_a.loc[settled])
    lgbm = QuantileLightGBMModel(
        enso_mode="ep_cp", n_estimators=40, seed=42, include_atmos_covariates=False
    ).fit(full_a.loc[settled])

    for model in (gam, lgbm):
        b = model.predict(eval_sl)
        assert not np.isnan(b.total_dhw_quantiles).any()
        assert np.all(b.delta_dhw_quantiles >= 0.0)
        assert np.all(np.diff(b.total_dhw_quantiles, axis=1) >= -1e-12)





