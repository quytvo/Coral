"""Pillar 2: Complexity-Controlled Quantile LightGBM & 3-Tier H1 ENSO Diversity Ablation.

Implements Component 3 (`src/models/quantile_lgbm.py`) per IMPLEMENTATION_PLAN.md & Peer-Review M4, M5, m1:
- Strict complexity ceiling to prevent overfitting on ~5-6 historical El Nino episodes:
    * `max_depth <= 4`
    * `num_leaves <= 15`
    * `min_child_samples >= 30`
    * `colsample_bytree = 0.8`, `subsample = 0.8`, deterministic multi-seed locking (`lgbm_seed_params`)
- Expanded extreme-tail quantile grid `tau in {0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975, 0.99}`
  trained on pure future increment `Delta_DHW_future(t_issue, h) >= 0`, followed by physical non-negativity
  clipping and isotonic rearrangement before adding back `DHW_known(t_issue, h)` (Peer-Review m1).
- Three-tier H1 ablation modes (`enso_mode`, Peer-Review M5):
    1. `"none"`: 0 ENSO variables (`No-ENSO`)
    2. `"canonical_nino34"` or `"canonical_pc1"`: 1-DoF unrotated single ENSO index (`Single-Index Canonical ENSO`)
    3. `"ep_cp"`: 2-DoF rotated Eastern vs. Central Pacific pair `(E_t0, C_t0)` (`EP/CP-Aware`)
- Nested causal walk-forward hyperparameter tuning strictly restricted to `issue_date.year <= 2004` (Peer-Review M4).
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.data.build_causal_dataset import is_causally_settled_mask
from src.models.baselines import (
    DEFAULT_QUANTILE_GRID,
    VALID_ENSO_MODES,
    QuantilePredictionBundle,
    get_feature_columns,
    postprocess_delta_and_reconstruct_total,
)
from src.utils.seed import lgbm_seed_params, set_all_seeds


def compute_quantile_pinball_crps(
    y_true: np.ndarray,
    q_preds: np.ndarray,
    quantiles: Sequence[float] = DEFAULT_QUANTILE_GRID,
) -> float:
    """Approximate Continuous Ranked Probability Score (CRPS) via trapezoidal quantile pinball integration.

    Recall `CRPS(F, y) = 2 * integral_0^1 rho_tau(y - F^{-1}(tau)) d_tau`, where `rho_tau(u) = u * (tau - I(u < 0))`.
    """
    y = np.asarray(y_true, dtype=np.float64).ravel()
    q_mat = np.asarray(q_preds, dtype=np.float64)
    taus = np.asarray(quantiles, dtype=np.float64)

    if q_mat.shape != (len(y), len(taus)):
        raise ValueError(f"Shape mismatch: y_true={y.shape}, q_preds={q_mat.shape}, quantiles={taus.shape}")

    diff = y[:, np.newaxis] - q_mat
    pinball = np.maximum(taus[np.newaxis, :] * diff, (taus[np.newaxis, :] - 1.0) * diff)  # (N, K)
    # Integrate 2 * pinball(tau) across [0, 1] with boundary zero-pinball endpoints at tau=0 and tau=1
    padded_taus = np.concatenate([[0.0], taus, [1.0]])
    padded_loss = np.column_stack([np.zeros(len(y)), 2.0 * pinball, np.zeros(len(y))])
    sample_crps = np.trapz(padded_loss, x=padded_taus, axis=1)
    return float(np.mean(sample_crps))


class QuantileLightGBMModel:
    """Multi-horizon complexity-constrained Quantile LightGBM with 3-tier ENSO ablation support."""

    def __init__(
        self,
        enso_mode: str = "ep_cp",
        quantiles: Sequence[float] = DEFAULT_QUANTILE_GRID,
        max_depth: int = 4,
        num_leaves: int = 15,
        min_child_samples: int = 30,
        colsample_bytree: float = 0.8,
        subsample: float = 0.8,
        learning_rate: float = 0.05,
        n_estimators: int = 250,
        reg_alpha: float = 0.0,
        reg_lambda: float = 0.1,
        seed: int = 42,
        allow_tiny_tier_relaxation: bool = True,
        include_atmos_covariates: bool = True,
    ) -> None:
        if enso_mode not in VALID_ENSO_MODES:
            raise ValueError(f"enso_mode must be one of {VALID_ENSO_MODES}, got {enso_mode!r}")
        if not (1 <= int(max_depth) <= 4):
            raise ValueError(f"Complexity policy violated: max_depth must be in [1, 4], got {max_depth}")
        if not (2 <= int(num_leaves) <= 15):
            raise ValueError(f"Complexity policy violated: num_leaves must be in [2, 15], got {num_leaves}")
        if int(min_child_samples) < 30:
            raise ValueError(
                f"Complexity policy violated: nominal min_child_samples must be >= 30, got {min_child_samples}"
            )

        self.enso_mode = enso_mode
        self.quantiles = tuple(float(q) for q in quantiles)
        self.max_depth = int(max_depth)
        self.num_leaves = int(num_leaves)
        self.min_child_samples = int(min_child_samples)
        self.colsample_bytree = float(colsample_bytree)
        self.subsample = float(subsample)
        self.learning_rate = float(learning_rate)
        self.n_estimators = int(n_estimators)
        self.reg_alpha = float(reg_alpha)
        self.reg_lambda = float(reg_lambda)
        self.seed = int(seed)
        self.allow_tiny_tier_relaxation = bool(allow_tiny_tier_relaxation)
        self.include_atmos_covariates = bool(include_atmos_covariates)

        self.feature_cols: List[str] = get_feature_columns(
            enso_mode=enso_mode,
            include_cluster_code=True,
            include_atmos_covariates=self.include_atmos_covariates,
        )
        self._estimators: Dict[Tuple[int, float], lgb.LGBMRegressor] = {}
        self._const_fallback: Dict[Tuple[int, float], float] = {}

    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare deterministic typed feature DataFrame (`cluster_code` as int32 categorical)."""
        missing = [c for c in self.feature_cols if c not in df.columns]
        if missing:
            raise KeyError(f"Missing required QuantileLightGBM features: {missing}")

        x_df = df[self.feature_cols].copy()
        for col in self.feature_cols:
            if col == "cluster_code":
                x_df[col] = pd.to_numeric(x_df[col], errors="coerce").fillna(0).astype(np.int32)
            else:
                series_num = pd.to_numeric(x_df[col], errors="coerce").astype(np.float64)
                if len(series_num) > 0 and series_num.isna().all():
                    raise ValueError(
                        f"Active feature column {col!r} is 100% NaN. If running Tier-A SST-only mode, "
                        "set `use_atmos_covariates: false` (include_atmos_covariates=False)."
                    )
                x_df[col] = series_num.fillna(0.0)
        return x_df

    def fit(self, train_df: pd.DataFrame) -> "QuantileLightGBMModel":
        """Fit per-horizon quantile LightGBM ensembles strictly on `delta_dhw_future >= 0`."""
        set_all_seeds(self.seed)
        df = train_df.dropna(subset=["delta_dhw_future"]).copy()
        if df.empty:
            raise ValueError("QuantileLightGBMModel cannot fit on empty training DataFrame.")

        self._estimators.clear()
        self._const_fallback.clear()

        for h, grp in df.groupby("lead_weeks"):
            h_int = int(h)
            x_h = self.prepare_features(grp)
            y_h = np.maximum(0.0, grp["delta_dhw_future"].to_numpy(dtype=np.float64))
            n_h = len(y_h)

            if self.allow_tiny_tier_relaxation and n_h < 90:
                eff_min_child = min(self.min_child_samples, max(5, n_h // 4))
            else:
                eff_min_child = self.min_child_samples

            if n_h < max(10, 2 * eff_min_child) or np.allclose(y_h, y_h[0]):
                for tau in self.quantiles:
                    self._const_fallback[(h_int, tau)] = float(np.quantile(y_h, tau))
                continue

            for q_idx, tau in enumerate(self.quantiles):
                # Offset seed slightly per (horizon, quantile) while staying 100% deterministic from self.seed
                sub_seed = self.seed + 1000 * h_int + 17 * q_idx
                params: Dict[str, Any] = {
                    "objective": "quantile",
                    "alpha": float(tau),
                    "max_depth": self.max_depth,
                    "num_leaves": self.num_leaves,
                    "min_child_samples": int(eff_min_child),
                    "colsample_bytree": self.colsample_bytree,
                    "subsample": self.subsample,
                    "subsample_freq": 1,
                    "learning_rate": self.learning_rate,
                    "n_estimators": self.n_estimators,
                    "reg_alpha": self.reg_alpha,
                    "reg_lambda": self.reg_lambda,
                    "n_jobs": 1,
                    "verbose": -1,
                    **lgbm_seed_params(sub_seed),
                }
                est = lgb.LGBMRegressor(**params)
                est.fit(x_h, y_h, categorical_feature=["cluster_code"])
                self._estimators[(h_int, tau)] = est

        return self

    def predict(self, eval_df: pd.DataFrame) -> QuantilePredictionBundle:
        """Predict non-negative, isotonic-rearranged `Delta_DHW_future` and total `DHW` quantiles."""
        eval_reset = eval_df.reset_index(drop=True)
        raw_preds = np.zeros((len(eval_reset), len(self.quantiles)), dtype=np.float64)

        for h, idx_grp in eval_reset.groupby("lead_weeks").groups.items():
            h_int = int(h)
            row_idx = np.asarray(list(idx_grp), dtype=np.int64)
            sub = eval_reset.iloc[row_idx]
            x_h = self.prepare_features(sub)

            for j, tau in enumerate(self.quantiles):
                est = self._estimators.get((h_int, tau))
                if est is not None:
                    raw_preds[row_idx, j] = est.predict(x_h)
                else:
                    raw_preds[row_idx, j] = self._const_fallback.get((h_int, tau), 0.0)

        return postprocess_delta_and_reconstruct_total(
            raw_delta_quantiles=raw_preds,
            dhw_known=eval_df["dhw_known_future_window"].to_numpy(dtype=np.float64),
            quantiles=self.quantiles,
        )

    def get_estimator(self, lead_weeks: int, quantile: float = 0.50) -> Optional[lgb.LGBMRegressor]:
        """Retrieve fitted `LGBMRegressor` for `(lead_weeks, quantile)` (used by `TreeSHAP`)."""
        q_arr = np.asarray(self.quantiles, dtype=np.float64)
        idx = int(np.argmin(np.abs(q_arr - float(quantile))))
        matched_tau = float(self.quantiles[idx])
        return self._estimators.get((int(lead_weeks), matched_tau))


DEFAULT_COARSE_TUNING_CANDIDATES: Tuple[Dict[str, Any], ...] = (
    {"max_depth": 3, "num_leaves": 7, "min_child_samples": 40, "learning_rate": 0.05, "n_estimators": 200, "reg_lambda": 0.5},
    {"max_depth": 4, "num_leaves": 15, "min_child_samples": 30, "learning_rate": 0.05, "n_estimators": 250, "reg_lambda": 0.1},
    {"max_depth": 4, "num_leaves": 11, "min_child_samples": 35, "learning_rate": 0.04, "n_estimators": 250, "reg_lambda": 1.0},
    {"max_depth": 3, "num_leaves": 11, "min_child_samples": 30, "learning_rate": 0.03, "n_estimators": 300, "reg_lambda": 0.5},
)


def nested_tune_quantile_lgbm_pre2004(
    dev_or_train_df: pd.DataFrame,
    enso_mode: str = "ep_cp",
    quantiles: Sequence[float] = DEFAULT_QUANTILE_GRID,
    candidate_grid: Sequence[Dict[str, Any]] = DEFAULT_COARSE_TUNING_CANDIDATES,
    val_fold_years: Sequence[int] = (1998, 2001, 2004),
    max_allowed_year: int = 2004,
    seed: int = 42,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Coarse nested expanding-window hyperparameter tuning strictly inside `<= 2004` (Peer-Review M4).

    Raises ValueError immediately if any row in `dev_or_train_df` has `issue_date.year > max_allowed_year`,
    preventing any snooping on the `2005-2009` calibration buffer or `2010-2025` test period.
    """
    set_all_seeds(seed)
    df = dev_or_train_df.copy()
    df["issue_date"] = pd.to_datetime(df["issue_date"]).dt.normalize()
    observed_max_year = int(df["issue_date"].dt.year.max())
    if observed_max_year > int(max_allowed_year):
        raise ValueError(
            f"Hyperparameter tuning leakage blocked (Peer-Review M4): found issue_date year {observed_max_year} "
            f"> max_allowed_year={max_allowed_year}."
        )

    available_years = sorted(df["issue_date"].dt.year.unique())
    active_val_years = [int(y) for y in val_fold_years if int(y) in available_years and int(y) > min(available_years)]
    if not active_val_years:
        if len(available_years) < 2:
            raise ValueError("Need at least 2 distinct years <= 2004 for nested causal walk-forward tuning.")
        active_val_years = [available_years[-1]]

    records: List[Dict[str, Any]] = []
    best_score = float("inf")
    best_params: Dict[str, Any] = dict(candidate_grid[0])

    for cand_idx, cand in enumerate(candidate_grid):
        fold_crps: List[float] = []
        for val_yr in active_val_years:
            val_start = pd.Timestamp(f"{val_yr}-01-01")
            val_mask = df["issue_date"].dt.year == val_yr
            # Enforce exact Julian purge `past_issue_date + 7 * past_lead_weeks < val_start`
            settled_train_mask = is_causally_settled_mask(
                past_issue_dates=df["issue_date"],
                past_lead_weeks=df["lead_weeks"],
                current_issue_date=val_start,
            )
            tr_sub = df.loc[settled_train_mask]
            va_sub = df.loc[val_mask]
            if len(tr_sub) < 30 or va_sub.empty:
                continue

            model = QuantileLightGBMModel(
                enso_mode=enso_mode,
                quantiles=quantiles,
                seed=seed,
                **cand,
            )
            model.fit(tr_sub)
            preds = model.predict(va_sub)

            # Evaluate primary tuning criterion: warm-season CRPS on pure future increment Delta_DHW_future
            warm_va = va_sub["is_warm_season"].to_numpy(dtype=bool)
            eval_mask = warm_va if np.any(warm_va) else np.ones(len(va_sub), dtype=bool)
            score = compute_quantile_pinball_crps(
                y_true=va_sub["delta_dhw_future"].to_numpy(dtype=np.float64)[eval_mask],
                q_preds=preds.delta_dhw_quantiles[eval_mask],
                quantiles=quantiles,
            )
            fold_crps.append(score)

        mean_crps = float(np.mean(fold_crps)) if fold_crps else float("inf")
        rec = {"candidate_idx": cand_idx, "mean_warm_delta_crps": mean_crps, **cand}
        records.append(rec)
        if mean_crps < best_score:
            best_score = mean_crps
            best_params = dict(cand)

    results_df = pd.DataFrame(records).sort_values("mean_warm_delta_crps").reset_index(drop=True)
    return best_params, results_df
