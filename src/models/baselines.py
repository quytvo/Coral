"""Pillar 2 Baseline & Overfitting-Control Quantile Estimators (`src/models/baselines.py`).

Implements Component 3 (`baselines.py`) per IMPLEMENTATION_PLAN.md & Peer-Review M1, M5, m1:
1. `ClimatologyBaseline`: Historical empirical quantile distribution of `Delta_DHW_future`
   stratified by `(cluster_id, init_month, lead_weeks)` strictly on settled past samples (`t_i + 7*h < t_issue`).
2. `DampedPersistenceBaseline`: Exact known thermal accumulation `DHW_known(t_issue, h)` combined with
   regularized pinball quantile regression on current thermal inertia (`hotspot_t_issue`, `hotspot_7d_mean`,
   `sst_trend_14d`, seasonal harmonics).
3. `RawSEAS5Baseline` & `QDMOnlyBaseline` (plus `StationaryQMOnlyBaseline`): Pure physical ensemble
   forecasts before and after Pillar 1 QDM (without ML residual learning).
4. `LightweightQuantileGAM`: Low-degree-of-freedom additive B-spline quantile regression across the
   expanded extreme-tail quantile grid `tau in {0.05..0.99}`, supporting all 3 H1 ENSO ablation tiers
   (`No-ENSO`, `Canonical-Nino3.4` / `PC1`, `EP/CP-Aware`) as a strict overfitting control against LightGBM.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import QuantileRegressor
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from src.utils.seed import set_all_seeds

DEFAULT_QUANTILE_GRID: Tuple[float, ...] = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975, 0.99)
VALID_ENSO_MODES = ("none", "canonical_nino34", "canonical_pc1", "ep_cp")


def get_feature_columns(
    enso_mode: str = "ep_cp",
    include_cluster_code: bool = True,
    include_atmos_covariates: bool = True,
) -> List[str]:
    """Return the locked input feature names for a given 3-tier H1 ENSO ablation mode (Peer-Review M5).

    When `include_atmos_covariates=False` (Tier-A SST-only mode), omits `ssrd_anom_mean` and
    `wind10m_anom_mean` cleanly instead of feeding fabricated zeros into LightGBM/GAM/TreeSHAP.
    """
    if enso_mode not in VALID_ENSO_MODES:
        raise ValueError(f"enso_mode must be one of {VALID_ENSO_MODES}, got {enso_mode!r}")

    cols: List[str] = [
        # Pillar 1 SEAS5 post-QDM summaries (3)
        "qdm_dhw_mean",
        "qdm_dhw_q90",
        "qdm_dhw_spread",
    ]
    if include_atmos_covariates:
        # Optional Tier-B strictly causal meteorological anomalies (2)
        cols.extend(["ssrd_anom_mean", "wind10m_anom_mean"])

    cols.extend(
        [
            # Observed CRW state on or before t_issue (4)
            "dhw_t_issue",
            "dhw_known_future_window",
            "hotspot_7d_mean",
            "sst_trend_14d",
            # Seasonal cycle (2)
            "sin_month",
            "cos_month",
        ]
    )

    if enso_mode == "canonical_nino34":
        cols.append("nino34_t0_minus_1")
    elif enso_mode == "canonical_pc1":
        cols.append("pc1_t0_minus_1")
    elif enso_mode == "ep_cp":
        cols.extend(["E_t0", "C_t0"])

    if include_cluster_code:
        cols.append("cluster_code")

    return cols


def isotonic_rearrange_quantiles(raw_quantiles: np.ndarray, quantiles: Sequence[float]) -> np.ndarray:
    """Enforce non-decreasing monotonicity across quantile levels `tau_1 < ... < tau_K` (Peer-Review m1).

    Applies exact Pool-Adjacent-Violators (isotonic regression) row-wise across `tau`, eliminating any
    quantile crossing while preserving L2 optimality and marginal ordering.
    """
    arr = np.asarray(raw_quantiles, dtype=np.float64)
    q_grid = np.asarray(quantiles, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
        squeeze = True
    else:
        squeeze = False

    if arr.shape[1] != len(q_grid):
        raise ValueError(f"Quantile matrix width {arr.shape[1]} != len(quantiles) {len(q_grid)}")

    out = np.empty_like(arr, dtype=np.float64)
    iso = IsotonicRegression(increasing=True, out_of_bounds="clip")
    for i in range(arr.shape[0]):
        row = arr[i]
        # Fast path when already monotone non-decreasing (common case)
        if np.all(np.diff(row) >= 0.0):
            out[i] = row
        else:
            out[i] = iso.fit_transform(q_grid, row)

    return out[0] if squeeze else out


@dataclass(frozen=True)
class QuantilePredictionBundle:
    """Container holding both future increment `Delta_DHW_future` and reconstructed total `DHW` quantiles."""

    quantiles: Tuple[float, ...]
    delta_dhw_quantiles: np.ndarray  # shape (n_samples, n_quantiles), >= 0 and monotone in tau
    total_dhw_quantiles: np.ndarray  # shape (n_samples, n_quantiles), >= dhw_known and monotone in tau

    def get_quantile(self, tau: float, total: bool = True) -> np.ndarray:
        """Return 1D prediction vector at target quantile `tau` (interpolating if needed)."""
        q_arr = np.asarray(self.quantiles, dtype=np.float64)
        mat = self.total_dhw_quantiles if total else self.delta_dhw_quantiles
        matches = np.where(np.isclose(q_arr, float(tau), atol=1e-6))[0]
        if matches.size > 0:
            return mat[:, int(matches[0])]
        return np.array([np.interp(float(tau), q_arr, row) for row in mat], dtype=np.float64)

    def to_dataframe(self, prefix: str = "pred") -> pd.DataFrame:
        """Export delta and total quantile predictions into named DataFrame columns."""
        data: Dict[str, np.ndarray] = {}
        for j, tau in enumerate(self.quantiles):
            tag = f"{tau:.3f}".rstrip("0").rstrip(".").replace("0.", "q")
            data[f"{prefix}_delta_{tag}"] = self.delta_dhw_quantiles[:, j]
            data[f"{prefix}_dhw_{tag}"] = self.total_dhw_quantiles[:, j]
        return pd.DataFrame(data)


def postprocess_delta_and_reconstruct_total(
    raw_delta_quantiles: np.ndarray,
    dhw_known: np.ndarray,
    quantiles: Sequence[float] = DEFAULT_QUANTILE_GRID,
) -> QuantilePredictionBundle:
    """Enforce `Delta_DHW_future >= 0`, isotonic monotonicity, and add `DHW_known` (Peer-Review m1)."""
    q_tuple = tuple(float(q) for q in quantiles)
    non_neg_delta = np.maximum(0.0, np.asarray(raw_delta_quantiles, dtype=np.float64))
    if non_neg_delta.ndim == 1:
        non_neg_delta = non_neg_delta[:, np.newaxis]
    mono_delta = isotonic_rearrange_quantiles(non_neg_delta, q_tuple)
    mono_delta = np.maximum(0.0, mono_delta)

    known_vec = np.maximum(0.0, np.nan_to_num(np.asarray(dhw_known, dtype=np.float64).ravel(), nan=0.0))
    if len(known_vec) != mono_delta.shape[0]:
        raise ValueError(
            f"Length of dhw_known ({len(known_vec)}) must match rows of raw_delta_quantiles ({mono_delta.shape[0]})"
        )
    total_q = known_vec[:, np.newaxis] + mono_delta
    return QuantilePredictionBundle(
        quantiles=q_tuple,
        delta_dhw_quantiles=mono_delta,
        total_dhw_quantiles=total_q,
    )


class ClimatologyBaseline:
    """Historical seasonal climatology of `Delta_DHW_future` per `(cluster_id, init_month, lead_weeks)`."""

    def __init__(self, quantiles: Sequence[float] = DEFAULT_QUANTILE_GRID, min_bucket_samples: int = 3) -> None:
        self.quantiles = tuple(float(q) for q in quantiles)
        self.min_bucket_samples = int(min_bucket_samples)
        self._table_cmh: Dict[Tuple[str, int, int], np.ndarray] = {}
        self._table_ch: Dict[Tuple[str, int], np.ndarray] = {}
        self._table_h: Dict[int, np.ndarray] = {}
        self._global_q: np.ndarray = np.zeros(len(self.quantiles), dtype=np.float64)

    def fit(self, train_df: pd.DataFrame) -> "ClimatologyBaseline":
        df = train_df.dropna(subset=["delta_dhw_future"]).copy()
        if df.empty:
            raise ValueError("ClimatologyBaseline cannot fit on empty training DataFrame.")

        q_arr = np.asarray(self.quantiles, dtype=np.float64)
        all_y = np.maximum(0.0, df["delta_dhw_future"].to_numpy(dtype=np.float64))
        self._global_q = np.quantile(all_y, q_arr)

        self._table_h.clear()
        for h, grp in df.groupby("lead_weeks"):
            vals = np.maximum(0.0, grp["delta_dhw_future"].to_numpy(dtype=np.float64))
            self._table_h[int(h)] = np.quantile(vals, q_arr)

        self._table_ch.clear()
        for (cid, h), grp in df.groupby(["cluster_id", "lead_weeks"]):
            vals = np.maximum(0.0, grp["delta_dhw_future"].to_numpy(dtype=np.float64))
            if len(vals) >= self.min_bucket_samples:
                self._table_ch[(str(cid), int(h))] = np.quantile(vals, q_arr)

        self._table_cmh.clear()
        for (cid, m, h), grp in df.groupby(["cluster_id", "init_month", "lead_weeks"]):
            vals = np.maximum(0.0, grp["delta_dhw_future"].to_numpy(dtype=np.float64))
            if len(vals) >= self.min_bucket_samples:
                self._table_cmh[(str(cid), int(m), int(h))] = np.quantile(vals, q_arr)

        return self

    def predict(self, eval_df: pd.DataFrame) -> QuantilePredictionBundle:
        rows = np.empty((len(eval_df), len(self.quantiles)), dtype=np.float64)
        for idx, r in enumerate(eval_df[["cluster_id", "init_month", "lead_weeks"]].itertuples(index=False)):
            key_cmh = (str(r.cluster_id), int(r.init_month), int(r.lead_weeks))
            key_ch = (str(r.cluster_id), int(r.lead_weeks))
            key_h = int(r.lead_weeks)
            if key_cmh in self._table_cmh:
                rows[idx] = self._table_cmh[key_cmh]
            elif key_ch in self._table_ch:
                rows[idx] = self._table_ch[key_ch]
            elif key_h in self._table_h:
                rows[idx] = self._table_h[key_h]
            else:
                rows[idx] = self._global_q

        return postprocess_delta_and_reconstruct_total(
            raw_delta_quantiles=rows,
            dhw_known=eval_df["dhw_known_future_window"].to_numpy(dtype=np.float64),
            quantiles=self.quantiles,
        )


class DampedPersistenceBaseline:
    """Damped thermal inertia baseline combining exact `DHW_known` with L2-regularized quantile persistence."""

    PERSISTENCE_COLS: Tuple[str, ...] = (
        "hotspot_t_issue",
        "hotspot_7d_mean",
        "sst_trend_14d",
        "dhw_t_issue",
        "sin_month",
        "cos_month",
    )

    def __init__(
        self,
        quantiles: Sequence[float] = DEFAULT_QUANTILE_GRID,
        alpha: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.quantiles = tuple(float(q) for q in quantiles)
        self.alpha = float(alpha)
        self.seed = int(seed)
        self._scalers: Dict[int, StandardScaler] = {}
        self._models: Dict[Tuple[int, float], QuantileRegressor] = {}
        self._fallback_const: Dict[Tuple[int, float], float] = {}

    def fit(self, train_df: pd.DataFrame) -> "DampedPersistenceBaseline":
        set_all_seeds(self.seed)
        df = train_df.dropna(subset=["delta_dhw_future", *self.PERSISTENCE_COLS]).copy()
        if df.empty:
            raise ValueError("DampedPersistenceBaseline cannot fit on empty DataFrame.")

        self._scalers.clear()
        self._models.clear()
        self._fallback_const.clear()

        for h, grp in df.groupby("lead_weeks"):
            h_int = int(h)
            x_raw = grp[list(self.PERSISTENCE_COLS)].to_numpy(dtype=np.float64)
            y = np.maximum(0.0, grp["delta_dhw_future"].to_numpy(dtype=np.float64))

            scaler = StandardScaler()
            x_scaled = scaler.fit_transform(x_raw)
            self._scalers[h_int] = scaler

            for tau in self.quantiles:
                if len(y) < 10 or np.allclose(y, y[0]):
                    self._fallback_const[(h_int, tau)] = float(np.quantile(y, tau))
                    continue
                reg = QuantileRegressor(quantile=float(tau), alpha=self.alpha, solver="highs")
                reg.fit(x_scaled, y)
                self._models[(h_int, tau)] = reg

        return self

    def predict(self, eval_df: pd.DataFrame) -> QuantilePredictionBundle:
        eval_reset = eval_df.reset_index(drop=True)
        n_rows = len(eval_reset)
        raw_preds = np.zeros((n_rows, len(self.quantiles)), dtype=np.float64)

        for h, idx_grp in eval_reset.groupby("lead_weeks").groups.items():
            h_int = int(h)
            row_idx = np.asarray(list(idx_grp), dtype=np.int64)
            sub = eval_reset.iloc[row_idx]
            x_raw = np.nan_to_num(sub[list(self.PERSISTENCE_COLS)].to_numpy(dtype=np.float64), nan=0.0)
            scaler = self._scalers.get(h_int)
            x_scaled = scaler.transform(x_raw) if scaler is not None else x_raw

            for j, tau in enumerate(self.quantiles):
                model = self._models.get((h_int, tau))
                if model is not None:
                    raw_preds[row_idx, j] = model.predict(x_scaled)
                else:
                    raw_preds[row_idx, j] = self._fallback_const.get((h_int, tau), 0.0)

        return postprocess_delta_and_reconstruct_total(
            raw_delta_quantiles=raw_preds,
            dhw_known=eval_df["dhw_known_future_window"].to_numpy(dtype=np.float64),
            quantiles=self.quantiles,
        )


def _ensemble_moments_to_quantiles(
    mean_vec: np.ndarray,
    q50_vec: np.ndarray,
    q90_vec: np.ndarray,
    spread_vec: np.ndarray,
    quantiles: Sequence[float],
) -> np.ndarray:
    """Reconstruct smooth non-negative ensemble quantiles from `(mean, q50, q90, spread)` summaries.

    Anchors exactly at `tau = 0.50 -> q50` and `tau = 0.90 -> q90` with skew-aware normal/exponential
    tail scaling governed by `spread` and `(q90 - q50)`.
    """
    q_arr = np.asarray(quantiles, dtype=np.float64)
    q50 = np.maximum(0.0, np.nan_to_num(np.asarray(q50_vec, dtype=np.float64), nan=0.0))
    q90 = np.maximum(q50, np.nan_to_num(np.asarray(q90_vec, dtype=np.float64), nan=0.0))
    mean = np.maximum(0.0, np.nan_to_num(np.asarray(mean_vec, dtype=np.float64), nan=0.0))
    spread = np.maximum(0.0, np.nan_to_num(np.asarray(spread_vec, dtype=np.float64), nan=0.0))

    z90 = float(norm.ppf(0.90))  # ~1.28155
    sigma_upper = np.maximum((q90 - q50) / z90, 0.75 * spread)
    sigma_lower = np.maximum(0.85 * spread, 1e-6)

    z_grid = norm.ppf(np.clip(q_arr, 1e-4, 1.0 - 1e-4))
    out = np.empty((len(q50), len(q_arr)), dtype=np.float64)
    for j, (tau, z_val) in enumerate(zip(q_arr, z_grid)):
        if np.isclose(tau, 0.50, atol=1e-6):
            out[:, j] = q50
        elif np.isclose(tau, 0.90, atol=1e-6):
            out[:, j] = q90
        elif tau < 0.50:
            # When q50 == 0 but mean > 0 (zero-inflated ensemble), stay at 0 below median
            out[:, j] = np.maximum(0.0, q50 + z_val * sigma_lower)
        else:
            # Upper tail incorporates right-skew when ensemble mean > 0 even if median == 0
            base_center = np.where((q50 <= 1e-9) & (mean > 0.0), 0.35 * mean, q50)
            eff_sigma = np.maximum((q90 - base_center) / z90, sigma_upper)
            out[:, j] = np.maximum(0.0, base_center + z_val * eff_sigma)

    return out


class PhysicalEnsembleBaseline:
    """Pure 25-member SEAS5 physical baseline (`raw_seas5`, `qdm`, or `stationary_qm`) without ML."""

    def __init__(
        self,
        source: str = "qdm",
        quantiles: Sequence[float] = DEFAULT_QUANTILE_GRID,
    ) -> None:
        if source not in ("raw_seas5", "qdm", "qm"):
            raise ValueError(f"source must be 'raw_seas5', 'qdm', or 'qm', got {source!r}")
        self.source = source
        self.quantiles = tuple(float(q) for q in quantiles)

    def fit(self, train_df: Optional[pd.DataFrame] = None) -> "PhysicalEnsembleBaseline":
        """No-op fit for pure physical ensemble baselines (API compatibility)."""
        return self

    def predict(
        self,
        eval_df: pd.DataFrame,
        member_delta_dhw_matrix: Optional[np.ndarray] = None,
    ) -> QuantilePredictionBundle:
        """Predict quantiles directly from 25-member `Delta_DHW` matrix if given, else from panel summaries."""
        if member_delta_dhw_matrix is not None:
            m_arr = np.maximum(0.0, np.asarray(member_delta_dhw_matrix, dtype=np.float64))
            raw_q = np.quantile(m_arr, self.quantiles, axis=1).T
        else:
            p = self.source
            raw_q = _ensemble_moments_to_quantiles(
                mean_vec=eval_df[f"{p}_delta_dhw_mean"].to_numpy(dtype=np.float64),
                q50_vec=eval_df[f"{p}_delta_dhw_q50"].to_numpy(dtype=np.float64),
                q90_vec=eval_df[f"{p}_delta_dhw_q90"].to_numpy(dtype=np.float64),
                spread_vec=eval_df[f"{p}_delta_dhw_spread"].to_numpy(dtype=np.float64),
                quantiles=self.quantiles,
            )

        return postprocess_delta_and_reconstruct_total(
            raw_delta_quantiles=raw_q,
            dhw_known=eval_df["dhw_known_future_window"].to_numpy(dtype=np.float64),
            quantiles=self.quantiles,
        )


class RawSEAS5Baseline(PhysicalEnsembleBaseline):
    """Uncalibrated 25-member physical SEAS5 ensemble baseline."""

    def __init__(self, quantiles: Sequence[float] = DEFAULT_QUANTILE_GRID) -> None:
        super().__init__(source="raw_seas5", quantiles=quantiles)


class DeterministicRawSEAS5Baseline:
    """Strict 'no post-processing' deterministic SEAS5 baseline with direct global threshold alerts.

    Uses the uncalibrated SEAS5 ensemble mean `raw_seas5_delta_dhw_mean` + `dhw_known_future_window`
    as a deterministic point forecast (degenerate quantile distribution where CRPS reduces to MAE)
    and converts it directly into hard binary alerts using global NOAA CRW thresholds (`4.0`, `8.0`).
    """

    def __init__(
        self,
        quantiles: Sequence[float] = DEFAULT_QUANTILE_GRID,
        thresholds: Tuple[float, float] = (4.0, 8.0),
    ) -> None:
        self.quantiles = tuple(float(q) for q in quantiles)
        self.thresholds = (float(thresholds[0]), float(thresholds[1]))

    def fit(self, train_df: Optional[pd.DataFrame] = None) -> "DeterministicRawSEAS5Baseline":
        """No-op fit for uncalibrated deterministic physical baseline."""
        return self

    def predict(
        self,
        eval_df: pd.DataFrame,
        member_delta_dhw_matrix: Optional[np.ndarray] = None,
    ) -> QuantilePredictionBundle:
        if member_delta_dhw_matrix is not None:
            m_arr = np.maximum(0.0, np.asarray(member_delta_dhw_matrix, dtype=np.float64))
            det_delta = np.mean(m_arr, axis=1)
        else:
            det_delta = np.maximum(
                0.0,
                np.nan_to_num(eval_df["raw_seas5_delta_dhw_mean"].to_numpy(dtype=np.float64), nan=0.0),
            )
        raw_q = np.repeat(det_delta[:, np.newaxis], len(self.quantiles), axis=1)
        return postprocess_delta_and_reconstruct_total(
            raw_delta_quantiles=raw_q,
            dhw_known=eval_df["dhw_known_future_window"].to_numpy(dtype=np.float64),
            quantiles=self.quantiles,
        )

    def predict_global_threshold_alerts(
        self,
        eval_df: pd.DataFrame,
        member_delta_dhw_matrix: Optional[np.ndarray] = None,
    ) -> pd.DataFrame:
        """Convert deterministic raw SEAS5 total DHW directly into binary alerts at global thresholds."""
        bundle = self.predict(eval_df, member_delta_dhw_matrix=member_delta_dhw_matrix)
        dhw_pred = bundle.total_dhw_quantiles[:, 0]
        return pd.DataFrame(
            {
                "det_raw_seas5_dhw_pred": dhw_pred,
                "det_raw_seas5_alert_ge4": (dhw_pred >= self.thresholds[0]).astype(np.float64),
                "det_raw_seas5_alert_ge8": (dhw_pred >= self.thresholds[1]).astype(np.float64),
            },
            index=eval_df.index,
        )


class NaivePersistenceBaseline:
    """Zero-parameter naive persistence floor: assumes current `DHW(t_issue)` persists to `t_issue + 7*h`.

    Because `DHW_known(t_issue, h) <= DHW(t_issue)`, setting `Delta_DHW_future = max(0, DHW(t_issue) - DHW_known)`
    reconstructs `DHW_hat(t_issue + 7*h) == DHW(t_issue)` identically without fitting any parameters.
    """

    def __init__(
        self,
        quantiles: Sequence[float] = DEFAULT_QUANTILE_GRID,
        thresholds: Tuple[float, float] = (4.0, 8.0),
    ) -> None:
        self.quantiles = tuple(float(q) for q in quantiles)
        self.thresholds = (float(thresholds[0]), float(thresholds[1]))

    def fit(self, train_df: Optional[pd.DataFrame] = None) -> "NaivePersistenceBaseline":
        """No-op fit for parameter-free naive persistence baseline."""
        return self

    def predict(self, eval_df: pd.DataFrame) -> QuantilePredictionBundle:
        dhw_now = np.maximum(
            0.0,
            np.nan_to_num(eval_df["dhw_t_issue"].to_numpy(dtype=np.float64), nan=0.0),
        )
        dhw_known = np.maximum(
            0.0,
            np.nan_to_num(eval_df["dhw_known_future_window"].to_numpy(dtype=np.float64), nan=0.0),
        )
        naive_delta = np.maximum(0.0, dhw_now - dhw_known)
        raw_q = np.repeat(naive_delta[:, np.newaxis], len(self.quantiles), axis=1)
        return postprocess_delta_and_reconstruct_total(
            raw_delta_quantiles=raw_q,
            dhw_known=dhw_known,
            quantiles=self.quantiles,
        )

    def predict_global_threshold_alerts(self, eval_df: pd.DataFrame) -> pd.DataFrame:
        """Convert naive persistence DHW directly into binary alerts at global thresholds."""
        bundle = self.predict(eval_df)
        dhw_pred = bundle.total_dhw_quantiles[:, 0]
        return pd.DataFrame(
            {
                "naive_persistence_dhw_pred": dhw_pred,
                "naive_persistence_alert_ge4": (dhw_pred >= self.thresholds[0]).astype(np.float64),
                "naive_persistence_alert_ge8": (dhw_pred >= self.thresholds[1]).astype(np.float64),
            },
            index=eval_df.index,
        )


class QDMOnlyBaseline(PhysicalEnsembleBaseline):
    """Pillar 1 Member-wise Causal Online QDM ensemble baseline (prior to Pillar 2 ML)."""

    def __init__(self, quantiles: Sequence[float] = DEFAULT_QUANTILE_GRID) -> None:
        super().__init__(source="qdm", quantiles=quantiles)


class LightweightQuantileGAM:
    """Low-DoF Additive B-Spline Quantile GAM (`SplineTransformer + QuantileRegressor`) overfitting control.

    Supports all 3 H1 ENSO ablation tiers (`enso_mode in {'none', 'canonical_nino34', 'canonical_pc1', 'ep_cp'}`)
    to confirm whether low-DoF smooth additive models reproduce the same direction of `(E_t0, C_t0)` skill
    gain as tree-based `QuantileLightGBM` (Peer-Review M5).
    """

    def __init__(
        self,
        enso_mode: str = "ep_cp",
        quantiles: Sequence[float] = DEFAULT_QUANTILE_GRID,
        n_knots: int = 4,
        degree: int = 2,
        alpha: float = 0.03,
        seed: int = 42,
        include_atmos_covariates: bool = True,
    ) -> None:
        if enso_mode not in VALID_ENSO_MODES:
            raise ValueError(f"Invalid enso_mode {enso_mode!r}; expected one of {VALID_ENSO_MODES}")
        self.enso_mode = enso_mode
        self.quantiles = tuple(float(q) for q in quantiles)
        self.n_knots = int(n_knots)
        self.degree = int(degree)
        self.alpha = float(alpha)
        self.seed = int(seed)
        self.include_atmos_covariates = bool(include_atmos_covariates)

        self.continuous_cols = get_feature_columns(
            enso_mode=enso_mode,
            include_cluster_code=False,
            include_atmos_covariates=self.include_atmos_covariates,
        )
        self._scalers: Dict[int, StandardScaler] = {}
        self._splines: Dict[int, SplineTransformer] = {}
        self._encoders: Dict[int, OneHotEncoder] = {}
        self._models: Dict[Tuple[int, float], QuantileRegressor] = {}
        self._const_fallback: Dict[Tuple[int, float], float] = {}

    def _transform_design_matrix(self, df: pd.DataFrame, h_int: int, fit: bool = False) -> np.ndarray:
        x_cont = np.nan_to_num(df[self.continuous_cols].to_numpy(dtype=np.float64), nan=0.0)
        x_cat = df[["cluster_code"]].to_numpy(dtype=np.int32)

        if fit:
            scaler = StandardScaler()
            x_scaled = scaler.fit_transform(x_cont)
            spline = SplineTransformer(
                n_knots=self.n_knots,
                degree=self.degree,
                include_bias=False,
                extrapolation="linear",
            )
            x_sp = spline.fit_transform(x_scaled)
            enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
            x_oh = enc.fit_transform(x_cat)
            self._scalers[h_int] = scaler
            self._splines[h_int] = spline
            self._encoders[h_int] = enc
        else:
            x_scaled = self._scalers[h_int].transform(x_cont)
            x_sp = self._splines[h_int].transform(x_scaled)
            x_oh = self._encoders[h_int].transform(x_cat)

        return np.hstack([x_sp, x_oh])

    def fit(self, train_df: pd.DataFrame) -> "LightweightQuantileGAM":
        set_all_seeds(self.seed)
        df = train_df.dropna(subset=["delta_dhw_future"]).copy()
        if df.empty:
            raise ValueError("LightweightQuantileGAM cannot fit on empty DataFrame.")

        self._scalers.clear()
        self._splines.clear()
        self._encoders.clear()
        self._models.clear()
        self._const_fallback.clear()

        for h, grp in df.groupby("lead_weeks"):
            h_int = int(h)
            y = np.maximum(0.0, grp["delta_dhw_future"].to_numpy(dtype=np.float64))
            if len(y) < 12 or np.allclose(y, y[0]):
                for tau in self.quantiles:
                    self._const_fallback[(h_int, tau)] = float(np.quantile(y, tau))
                continue

            design_x = self._transform_design_matrix(grp, h_int=h_int, fit=True)
            for tau in self.quantiles:
                reg = QuantileRegressor(quantile=float(tau), alpha=self.alpha, solver="highs")
                reg.fit(design_x, y)
                self._models[(h_int, tau)] = reg

        return self

    def predict(self, eval_df: pd.DataFrame) -> QuantilePredictionBundle:
        eval_reset = eval_df.reset_index(drop=True)
        raw_preds = np.zeros((len(eval_reset), len(self.quantiles)), dtype=np.float64)
        for h, idx_grp in eval_reset.groupby("lead_weeks").groups.items():
            h_int = int(h)
            row_idx = np.asarray(list(idx_grp), dtype=np.int64)
            sub = eval_reset.iloc[row_idx]

            if h_int in self._splines:
                design_x = self._transform_design_matrix(sub, h_int=h_int, fit=False)
                for j, tau in enumerate(self.quantiles):
                    model = self._models.get((h_int, tau))
                    raw_preds[row_idx, j] = (
                        model.predict(design_x) if model is not None else self._const_fallback.get((h_int, tau), 0.0)
                    )
            else:
                for j, tau in enumerate(self.quantiles):
                    raw_preds[row_idx, j] = self._const_fallback.get((h_int, tau), 0.0)

        return postprocess_delta_and_reconstruct_total(
            raw_delta_quantiles=raw_preds,
            dhw_known=eval_df["dhw_known_future_window"].to_numpy(dtype=np.float64),
            quantiles=self.quantiles,
        )
