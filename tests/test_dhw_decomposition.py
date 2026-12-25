"""Unit tests for NOAA CRW 84-day DHW computation and exact known/future decomposition.

Implements `tests/test_dhw_decomposition.py` per IMPLEMENTATION_PLAN.md Verification Plan:
- Verifies exact daily identity:
    DHW(t_issue + 7*h) == DHW_known(t_issue, h) + Delta_DHW_future(t_issue, h)
  within 1e-12 across all 5 South China Sea reef clusters and leads h in {4, 8, 12} weeks.
- Verifies NOAA CRW HotSpot >= 1.0 deg C threshold gating and boundary behavior at h = 12 weeks (84 days).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.build_causal_dataset import decompose_dhw_at_issue
from src.data.download_crw import (
    aggregate_cluster_pixels_to_daily,
    compute_pixel_hotspot_and_dhw,
    generate_synthetic_crw_for_clusters,
)
from src.utils.config import load_domain_config
from src.utils.seed import set_all_seeds


def test_pixel_hotspot_threshold_gating_and_84d_window() -> None:
    """Sub-1.0 C HotSpots must contribute zero DHW; >= 1.0 C accumulates (HotSpot / 7) over 84 days."""
    set_all_seeds(42)
    mmm = np.array([29.0, 29.5], dtype=np.float64)
    # 100 days: pixel 0 has +0.99 C anomaly (below 1.0 C threshold -> 0 DHW);
    # pixel 1 has +1.40 C anomaly every day -> 0.20 C-weeks/day -> 84 * 0.20 = 16.8 C-weeks after day 84.
    sst = np.zeros((100, 2), dtype=np.float64)
    sst[:, 0] = 29.99
    sst[:, 1] = 30.90

    hotspot, contrib, dhw = compute_pixel_hotspot_and_dhw(
        sst_daily=sst,
        mmm=mmm[np.newaxis, :],
        hotspot_threshold_c=1.0,
        dhw_window_days=84,
    )

    assert np.allclose(hotspot[:, 0], 0.99, atol=1e-12)
    assert np.allclose(contrib[:, 0], 0.0, atol=1e-15)
    assert np.allclose(dhw[:, 0], 0.0, atol=1e-15)

    assert np.allclose(hotspot[:, 1], 1.40, atol=1e-12)
    assert np.allclose(contrib[:, 1], 0.20, atol=1e-12)
    # On day index 83 (84th day) through 99, rolling 84-day window must stabilize at exactly 84 * 0.20 = 16.8
    assert np.allclose(dhw[83:, 1], 16.8, atol=1e-12)


@pytest.mark.parametrize("lead_weeks", [4, 8, 12])
def test_exact_dhw_known_plus_future_identity_across_clusters(lead_weeks: int) -> None:
    """DHW(t_issue + 7*h) must identically equal DHW_known(t_issue, h) + Delta_DHW_future(t_issue, h)."""
    set_all_seeds(42)
    cfg = load_domain_config()
    clusters_df, _ = generate_synthetic_crw_for_clusters(
        cfg=cfg,
        seed=42,
        start_year=1997,
        end_year=1999,
        n_pixels_per_cluster=8,
    )

    test_issue_dates = [
        pd.Timestamp("1997-06-07"),
        pd.Timestamp("1998-01-07"),
        pd.Timestamp("1998-05-07"),
        pd.Timestamp("1998-07-07"),
        pd.Timestamp("1999-04-07"),
    ]

    for cid, grp in clusters_df.groupby("cluster_id"):
        sub = grp.sort_values("date").set_index("date")
        contrib_s = sub["dhw_daily_contrib_mean"]
        dhw_s = sub["dhw_mean"]

        for t_issue in test_issue_dates:
            target_dt = t_issue + pd.Timedelta(days=7 * lead_weeks)
            dhw_target, dhw_known, delta_future = decompose_dhw_at_issue(
                daily_contrib_series=contrib_s,
                issue_date=t_issue,
                lead_weeks=lead_weeks,
                dhw_window_days=84,
            )

            official_cluster_dhw = float(dhw_s.loc[target_dt])
            assert dhw_known >= 0.0
            assert delta_future >= 0.0
            assert abs((dhw_known + delta_future) - dhw_target) <= 1e-12, (
                f"Decomposition mismatch for {cid} at {t_issue.date()} h={lead_weeks}w"
            )
            assert abs(dhw_target - official_cluster_dhw) <= 1e-12, (
                f"Target DHW mismatch vs daily rolling CRW series for {cid} at {target_dt.date()}"
            )

            if lead_weeks == 12:
                # At h = 12 weeks (84 days), 0 days overlap <= t_issue
                assert abs(dhw_known) <= 1e-15
                assert abs(delta_future - dhw_target) <= 1e-12


def test_pixel_first_spatial_aggregation_matches_cluster_decomposition() -> None:
    """Verify pixel-level DHW averaged across cluster pixels matches cluster daily contribution sum."""
    set_all_seeds(100)
    rng = np.random.default_rng(100)
    dates = pd.date_range("2015-01-01", "2016-12-31", freq="D")
    mmm_px = np.array([29.1, 29.3, 29.5, 29.7, 29.9], dtype=np.float64)
    sst_px = 29.4 + 1.5 * np.sin(2.0 * np.pi * np.arange(len(dates))[:, None] / 365.25) + rng.normal(
        0.0, 0.35, size=(len(dates), 5)
    )

    cluster_df, max_diff = aggregate_cluster_pixels_to_daily(
        dates=dates,
        cluster_id="truong_sa",
        sst_pixels=sst_px,
        mmm_pixels=mmm_px,
        hotspot_threshold_c=1.0,
        dhw_window_days=84,
    )
    assert max_diff is None
    sub = cluster_df.set_index("date")

    for h in (4, 8, 12):
        dhw_tot, dhw_kn, dhw_fut = decompose_dhw_at_issue(
            sub["dhw_daily_contrib_mean"], pd.Timestamp("2016-05-07"), lead_weeks=h
        )
        assert abs((dhw_kn + dhw_fut) - dhw_tot) <= 1e-12
        assert abs(dhw_tot - float(sub.loc[pd.Timestamp("2016-05-07") + pd.Timedelta(days=7 * h), "dhw_mean"])) <= 1e-12
