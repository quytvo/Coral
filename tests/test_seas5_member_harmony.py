"""Unit tests for ECMWF SEAS5 25-member harmonization, Masked Ocean IDW, and `ssrd` tolerance.

Implements `tests/test_seas5_member_harmony.py` per IMPLEMENTATION_PLAN.md Verification Plan:
- Verifies ensemble member count is strictly fixed at 25 (`0..24`) both before Nov 2017 (25 raw members)
  and after Nov 2017 (51 raw members).
- Verifies zero `NaN` values across all 5 SCS reef clusters after Land-Sea-Mask-Aware IDW even when
  coastal Vietnam 1.0 deg nodes `(11N, 109E)`, `(12N, 109E)`, `(16N, 108E)` are `NaN` (Peer-Review M3).
- Verifies `18:00 UTC` (`01:00 AM` SCS nighttime) SST extraction and Kelvin-to-Celsius conversion.
- Verifies 24h `ssrd` finite differences enforce `diff >= -1e-2 J m^-2` before `max(0, diff)` clipping (Peer-Review m4).
"""

from __future__ import annotations

import numpy as np
import pytest

from src.data.download_seas5 import (
    KNOWN_COASTAL_LAND_NODES,
    compute_daily_ssrd_from_accum,
    extract_night_sst_and_daily_wind,
    harmonize_seas5_members,
    masked_idw_interpolate,
)
from src.utils.config import load_domain_config
from src.utils.seed import set_all_seeds


def test_member_harmonization_pre_and_post_nov_2017() -> None:
    """Both 25-member (pre-Nov 2017) and 51-member (Nov 2017+) inputs must harmonize to members 0..24."""
    set_all_seeds(42)
    rng = np.random.default_rng(42)

    pre_2017_vals = rng.normal(28.5, 0.5, size=(25, 10, 5))
    post_2017_vals = np.concatenate([pre_2017_vals, rng.normal(29.0, 0.5, size=(26, 10, 5))], axis=0)

    harm_pre = harmonize_seas5_members(list(range(25)), pre_2017_vals, n_harmonized=25, member_axis=0)
    harm_post = harmonize_seas5_members(list(range(51)), post_2017_vals, n_harmonized=25, member_axis=0)

    assert harm_pre.shape == (25, 10, 5)
    assert harm_post.shape == (25, 10, 5)
    assert np.allclose(harm_pre, harm_post, atol=1e-15)

    # Missing member 13 must raise ValueError
    incomplete_ids = [m for m in range(25) if m != 13]
    with pytest.raises(ValueError, match="missing required harmonized members"):
        harmonize_seas5_members(incomplete_ids, pre_2017_vals[:24], n_harmonized=25, member_axis=0)


def test_masked_ocean_idw_eliminates_coastal_land_nans() -> None:
    """Coastal clusters (Nha Trang - Ninh Thuan, Cu Lao Cham - Ly Son) must get 0 NaNs despite land corners."""
    set_all_seeds(42)
    cfg = load_domain_config()
    clusters = cfg["domain"]["clusters"]

    grid_lats = np.arange(0.0, 23.1, 1.0)
    grid_lons = np.arange(105.0, 121.1, 1.0)
    lon_mesh, lat_mesh = np.meshgrid(grid_lons, grid_lats)
    flat_lats = lat_mesh.ravel()
    flat_lons = lon_mesh.ravel()

    # Construct 25-member SST field on 1.0 deg grid with land nodes set to NaN
    sst_field = np.broadcast_to(29.5 - 0.1 * (flat_lats - 10.0), (25, 14, len(flat_lats))).copy()
    land_set = {(round(la, 1), round(lo, 1)) for la, lo in KNOWN_COASTAL_LAND_NODES}
    for idx, (la, lo) in enumerate(zip(flat_lats, flat_lons)):
        if (round(float(la), 1), round(float(lo), 1)) in land_set:
            sst_field[:, :, idx] = np.nan

    target_lats = np.array(
        [0.5 * (clusters[c]["lat_range"][0] + clusters[c]["lat_range"][1]) for c in clusters], dtype=np.float64
    )
    target_lons = np.array(
        [0.5 * (clusters[c]["lon_range"][0] + clusters[c]["lon_range"][1]) for c in clusters], dtype=np.float64
    )

    interp = masked_idw_interpolate(
        node_lats=flat_lats,
        node_lons=flat_lons,
        node_values=sst_field,
        target_lats=target_lats,
        target_lons=target_lons,
    )

    assert interp.shape == (25, 14, 5)
    assert not np.isnan(interp).any(), "Masked IDW produced unexpected NaN at one or more SCS reef clusters!"
    assert np.all((interp > 25.0) & (interp < 33.0))


def test_night_18utc_sst_and_daily_wind_extraction() -> None:
    """Only 18:00 UTC (01:00 AM local SCS) SST must be extracted; wind speed averages all 4 6-hourly steps."""
    step_hours = [6, 12, 18, 24, 30, 36, 42, 48]  # 2 forecast days
    # Put distinct marker temperatures (in Kelvin) at each 6h slot so we verify 18h & 42h are picked
    sst_k = np.array([300.15, 302.15, 301.15, 299.15, 300.65, 303.15, 301.65, 299.65], dtype=np.float64)[:, None]
    u10 = np.array([3.0, 3.0, 3.0, 3.0, 0.0, 6.0, 0.0, 6.0], dtype=np.float64)[:, None]
    v10 = np.array([4.0, 4.0, 4.0, 4.0, 8.0, 0.0, 8.0, 0.0], dtype=np.float64)[:, None]

    days, sst_night_c, w10_ms = extract_night_sst_and_daily_wind(
        step_hours=step_hours,
        sst_6h=sst_k,
        u10_6h=u10,
        v10_6h=v10,
        night_utc_hour=18,
        step_axis=0,
    )

    assert list(days) == [1, 2]
    # 301.15 K - 273.15 = 28.0 C on day 1; 301.65 K - 273.15 = 28.5 C on day 2
    assert np.allclose(sst_night_c[:, 0], [28.0, 28.5], atol=1e-12)
    # Day 1: sqrt(3^2 + 4^2) = 5.0 m/s; Day 2: mean(8, 6, 8, 6) = 7.0 m/s
    assert np.allclose(w10_ms[:, 0], [5.0, 7.0], atol=1e-12)


def test_ssrd_grib_quantization_tolerance_and_clipping() -> None:
    """Small GRIB bit-packing noise (>= -1e-2 J/m^2) is clipped to 0; larger negative drop raises ValueError."""
    # Day 1: 17.28 MJ/m^2 (= 200 W/m^2); Day 2: tiny -5e-3 J/m^2 quantization jitter; Day 3: +8.64 MJ/m^2 (= 100 W/m^2)
    accum_valid = np.array([17_280_000.0, 17_280_000.0 - 5e-3, 25_920_000.0 - 5e-3], dtype=np.float64)
    flux = compute_daily_ssrd_from_accum(accum_valid, time_axis=0, quantization_tol_j_m2=1e-2)

    assert np.all(flux >= 0.0)
    assert np.allclose(flux, [200.0, 0.0, 100.0], atol=1e-6)

    # Corrupt negative jump (-0.05 J/m^2 < -1e-2 J/m^2) must fail loudly
    accum_corrupt = np.array([17_280_000.0, 17_280_000.0 - 0.05, 25_920_000.0], dtype=np.float64)
    with pytest.raises(ValueError, match="violated GRIB quantization tolerance"):
        compute_daily_ssrd_from_accum(accum_corrupt, time_axis=0, quantization_tol_j_m2=1e-2)
