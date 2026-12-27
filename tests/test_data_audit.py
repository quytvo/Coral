"""Unit tests for the 2-stage Data Quality Audit framework (`src/data/audit_data_quality.py`)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.audit_data_quality import (
    audit_post_crw,
    audit_pre_crw_cache,
    compute_descriptive_statistics,
    generate_diagnostic_plots,
    render_markdown_report,
    run_post_preprocessing_audit,
    summarize_checks,
)
from src.data.build_causal_dataset import (
    build_causal_feature_panel,
    build_locked_splits_dict,
    extract_tiny_sample_panel,
)
from src.data.compute_enso_ep_cp import (
    compute_causal_enso_table_from_grid,
    generate_synthetic_ersst_v5_grid,
)
from src.data.curate_gcbd import curate_gcbd_records, generate_synthetic_gcbd_raw
from src.data.download_crw import generate_synthetic_crw_for_clusters
from src.data.download_seas5 import generate_synthetic_seas5_clusters_daily
from src.utils.config import load_domain_config


def _build_synthetic_workspace(tmp_path: Path, start_year: int = 1995, end_year: int = 2018):
    """Build a complete synthetic processed workspace for deterministic audit testing."""
    cfg = copy.deepcopy(load_domain_config())
    cfg["temporal_protocol"]["start_year"] = start_year
    cfg["temporal_protocol"]["end_year"] = end_year
    cfg["temporal_protocol"]["initial_train_years"] = [start_year, 2004]
    cfg["temporal_protocol"]["oof_calibration_buffer_years"] = [start_year, 2009]
    cfg["temporal_protocol"]["test_walk_forward_years"] = [2010, end_year]

    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    samples_dir = tmp_path / "samples"
    splits_path = tmp_path / "splits" / "splits.json"
    for p in (raw_dir, proc_dir, samples_dir, splits_path.parent):
        p.mkdir(parents=True, exist_ok=True)

    crw_df, px_df = generate_synthetic_crw_for_clusters(cfg=cfg, seed=42, start_year=start_year, end_year=end_year)
    crw_df.to_parquet(raw_dir / "crw_clusters_daily.parquet", index=False)
    px_df.to_parquet(raw_dir / "crw_reef_pixels.parquet", index=False)

    months, grid, lats, lons = generate_synthetic_ersst_v5_grid(seed=42, start_hist_year=1950, end_year=end_year)
    enso_df = compute_causal_enso_table_from_grid(
        ersst_months=months,
        sst_grid=grid,
        lats=lats,
        lons_360=lons,
        start_year=start_year,
        end_year=end_year,
        operational_issue_day=int(cfg["temporal_protocol"]["operational_issue_day"]),
    )
    enso_df.to_parquet(raw_dir / "enso_ep_cp_causal.parquet", index=False)

    seas5_df, nodes_df = generate_synthetic_seas5_clusters_daily(
        cfg=cfg,
        crw_clusters_df=crw_df,
        seed=42,
        start_year=start_year,
        end_year=end_year,
    )
    seas5_df.to_parquet(proc_dir / "seas5_clusters_member_daily.parquet", index=False)
    nodes_df.to_parquet(raw_dir / "seas5_ocean_nodes.parquet", index=False)

    gcbd_raw = generate_synthetic_gcbd_raw(cfg=cfg, crw_pixels_df=px_df, seed=42)
    gcbd_cur, _ = curate_gcbd_records(raw_df=gcbd_raw, cfg=cfg, crw_pixels_df=px_df)
    gcbd_cur.to_parquet(proc_dir / "gcbd_scs_curated.parquet", index=False)

    panel_df = build_causal_feature_panel(cfg=cfg, crw_clusters_df=crw_df, enso_df=enso_df, seas5_daily_df=seas5_df)
    unique_issues = sorted(pd.to_datetime(panel_df["issue_date"]).dt.normalize().unique())
    splits_dict = build_locked_splits_dict(cfg=cfg, all_issue_dates=unique_issues, seed=42)
    tiny_df = extract_tiny_sample_panel(panel_df=panel_df, splits_dict=splits_dict)

    panel_df.to_parquet(proc_dir / "causal_panel_scs.parquet", index=False)
    tiny_df.to_parquet(samples_dir / "tiny_sample.parquet", index=False)
    splits_path.write_text(json.dumps(splits_dict, indent=2), encoding="utf-8")

    return cfg, raw_dir, proc_dir, samples_dir, splits_path


def test_post_audit_passes_clean_synthetic_pipeline(tmp_path: Path) -> None:
    """Gate 2 must produce zero FAILs on a clean synthetic workspace."""
    cfg, raw_dir, proc_dir, samples_dir, splits_path = _build_synthetic_workspace(tmp_path)
    checks = run_post_preprocessing_audit(cfg, raw_dir, proc_dir, samples_dir, splits_path)
    counts = summarize_checks(checks)
    assert counts["FAIL"] == 0, f"Unexpected failures: {[c for c in checks if c.status == 'FAIL']}"
    md = render_markdown_report(checks, stage="post")
    assert "Overall Gate Verdict" in md


def test_post_audit_catches_coastal_nan_in_seas5(tmp_path: Path) -> None:
    """Injecting NaN into coastal Nha Trang SEAS5 member must trigger FAIL."""
    cfg, raw_dir, proc_dir, samples_dir, splits_path = _build_synthetic_workspace(tmp_path)
    seas5_path = proc_dir / "seas5_clusters_member_daily.parquet"
    df = pd.read_parquet(seas5_path)
    mask = df["cluster_id"] == "nha_trang_ninh_thuan"
    df.loc[df.index[mask][0], "sst_m00"] = np.nan
    df.to_parquet(seas5_path, index=False)

    checks = run_post_preprocessing_audit(cfg, raw_dir, proc_dir, samples_dir, splits_path)
    failed = {c.check_name for c in checks if c.status == "FAIL"}
    assert "zero_nan_masked_idw" in failed


def test_post_audit_catches_dhw_decomposition_mismatch(tmp_path: Path) -> None:
    """Corrupting dhw_target must trigger dhw_decomposition_identity FAIL."""
    cfg, raw_dir, proc_dir, samples_dir, splits_path = _build_synthetic_workspace(tmp_path)
    panel_path = proc_dir / "causal_panel_scs.parquet"
    panel = pd.read_parquet(panel_path)
    valid_idx = panel["dhw_target"].first_valid_index()
    panel.loc[valid_idx, "dhw_target"] = float(panel.loc[valid_idx, "dhw_target"]) + 0.5
    panel.to_parquet(panel_path, index=False)

    checks = run_post_preprocessing_audit(cfg, raw_dir, proc_dir, samples_dir, splits_path)
    failed = {c.check_name for c in checks if c.status == "FAIL"}
    assert "dhw_decomposition_identity" in failed


def test_post_audit_catches_dev_subset_leakage_after_2004(tmp_path: Path) -> None:
    """Injecting a 2005 date into dev_subset must trigger splits_hygiene_and_no_leakage FAIL."""
    cfg, raw_dir, proc_dir, samples_dir, splits_path = _build_synthetic_workspace(tmp_path)
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    splits["dev_subset"]["issue_dates"].append("2005-06-07")
    splits_path.write_text(json.dumps(splits, indent=2), encoding="utf-8")

    checks = run_post_preprocessing_audit(cfg, raw_dir, proc_dir, samples_dir, splits_path)
    failed = {c.check_name for c in checks if c.status == "FAIL"}
    assert "splits_hygiene_and_no_leakage" in failed


def test_post_audit_tier_a_all_nan_atmos_is_info_not_fail(tmp_path: Path) -> None:
    """Under Tier-A (use_atmos_covariates=false), all-NaN wind/ssrd must report INFO, not FAIL."""
    cfg, raw_dir, proc_dir, samples_dir, splits_path = _build_synthetic_workspace(tmp_path)
    cfg["model_defaults"]["use_atmos_covariates"] = False
    seas5_path = proc_dir / "seas5_clusters_member_daily.parquet"
    df = pd.read_parquet(seas5_path)
    df["wind10m_ms"] = np.nan
    df["ssrd_wm2"] = np.nan
    df.to_parquet(seas5_path, index=False)

    checks = run_post_preprocessing_audit(cfg, raw_dir, proc_dir, samples_dir, splits_path)
    tier_checks = [c for c in checks if c.check_name == "atmos_covariates_tier"]
    assert len(tier_checks) == 1
    assert tier_checks[0].status == "INFO"


def test_pre_audit_crw_cache_detects_missing_cluster_year(tmp_path: Path) -> None:
    """Missing one cluster-year file in crw_yearly_cache must trigger FAIL with exact missing key."""
    cfg = copy.deepcopy(load_domain_config())
    cfg["temporal_protocol"]["start_year"] = 2020
    cfg["temporal_protocol"]["end_year"] = 2021
    raw_dir = tmp_path / "raw"
    cache_dir = raw_dir / "crw_yearly_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    for cid, c_info in cfg["domain"]["clusters"].items():
        lat_mid = 0.5 * (c_info["lat_range"][0] + c_info["lat_range"][1])
        lon_mid = 0.5 * (c_info["lon_range"][0] + c_info["lon_range"][1])
        for yr in (2020, 2021):
            if cid == "con_dao" and yr == 2021:
                continue  # Deliberately omit one file
            dates = pd.date_range(f"{yr}-01-01", f"{yr}-12-31", freq="D")
            df = pd.DataFrame(
                {
                    "time": dates.strftime("%Y-%m-%dT12:00:00Z"),
                    "latitude": lat_mid,
                    "longitude": lon_mid,
                    "CRW_SST": 29.0,
                    "CRW_DHW": 0.5,
                    "CRW_HOTSPOT": 0.2,
                    "date": dates,
                }
            )
            df.to_parquet(cache_dir / f"crw_{cid}_{yr}.parquet", index=False)

    checks = audit_pre_crw_cache(cfg, raw_dir)
    mat_check = [c for c in checks if c.check_name == "cluster_year_matrix_complete"][0]
    assert mat_check.status == "FAIL"
    assert "con_dao:2021" in mat_check.metrics["missing"]


def test_post_crw_detects_spike_flatline_gap_and_fillvalue(tmp_path: Path) -> None:
    """Injecting FillValue, spike, flatline, and multi-day gap into CRW must be caught."""
    cfg, raw_dir, _, _, _ = _build_synthetic_workspace(tmp_path, start_year=2020, end_year=2021)
    crw_path = raw_dir / "crw_clusters_daily.parquet"
    df = pd.read_parquet(crw_path)

    # 1. Inject flatline (10 identical consecutive days) on hoang_sa
    hs_idx = df[df["cluster_id"] == "hoang_sa"].sort_values("date").index
    df.loc[hs_idx[10:20], "sst_mean"] = 28.123456

    # 2. Inject single-day spike (+5 C) on truong_sa
    ts_idx = df[df["cluster_id"] == "truong_sa"].sort_values("date").index
    df.loc[ts_idx[30], "sst_mean"] = float(df.loc[ts_idx[29], "sst_mean"]) + 5.0

    # 3. Drop 10 consecutive days (gap > 5 days) on con_dao
    cd_idx = df[df["cluster_id"] == "con_dao"].sort_values("date").index
    df = df.drop(index=cd_idx[40:50]).reset_index(drop=True)

    # 4. Inject sentinel FillValue (-999.0) on nha_trang_ninh_thuan
    nt_idx = df[df["cluster_id"] == "nha_trang_ninh_thuan"].index[0]
    df.loc[nt_idx, "sst_mean"] = -999.0

    df.to_parquet(crw_path, index=False)

    checks = {c.check_name: c.status for c in audit_post_crw(cfg, raw_dir)}
    assert checks["units_fillvalue_and_physical_bounds"] == "FAIL"
    assert checks["time_series_spikes"] == "WARN"
    assert checks["time_series_flatline"] == "FAIL"
    assert checks["time_series_gap_length"] == "FAIL"


def test_descriptive_stats_and_five_diagnostic_plots(tmp_path: Path) -> None:
    """Descriptive statistics CSVs and all 5 diagnostic PNG plots must be generated cleanly."""
    cfg, raw_dir, proc_dir, _, _ = _build_synthetic_workspace(tmp_path, start_year=2015, end_year=2018)
    report_dir = tmp_path / "audit_out"
    tables = compute_descriptive_statistics(raw_dir=raw_dir, proc_dir=proc_dir, report_dir=report_dir)
    assert "crw_by_cluster" in tables
    assert "panel_variables" in tables
    assert "panel_by_lead" in tables
    assert (report_dir / "stats" / "stats_crw_by_cluster.csv").exists()

    figs = generate_diagnostic_plots(cfg=cfg, raw_dir=raw_dir, proc_dir=proc_dir, report_dir=report_dir, stage="post")
    fig_names = {p.name for p in figs}
    expected = {
        "01_spatial_nan_map.png",
        "02_domain_mean_minmax_band.png",
        "03_spatial_mean_std_range.png",
        "04_distribution_hist_boxplot.png",
        "05_acf_and_seasonal_cycle.png",
    }
    assert expected.issubset(fig_names)

