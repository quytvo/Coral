"""Pillar 3b: Decoupled Rare-Event Exceedance Probability Calibration (`Platt`, `Beta`, `Regularized Venn-Abers`).

Implements Component 4 (`src/uncertainty/prob_calibration.py`) per IMPLEMENTATION_PLAN.md & Peer-Review M2, m1:
- Completely decoupled from `WarmSeasonMondrianNexCP` (coverage of 90% continuous intervals != exceedance
  probability of binary bleaching thresholds `DHW >= 4.0` and `DHW >= 8.0`).
- Extracts continuous tail-aware raw exceedance scores `r_{>= T}(X)` from the expanded 9-quantile grid
  `tau in {0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975, 0.99}` using smooth exponential tail decay
  above `q_0.99` so extreme rare events (`DHW >= 8.0`) never suffer flat zero-clamping that destroys PR-AUC (`m1`).
- Benchmarks 3 regularized monotone probability calibrators initialized on the `1995-2009` OOF buffer
  (containing the `1997-1998` Super El Nino so `DHW >= 8` positives are non-zero, preventing 2010 collapse, `M2`):
    1. `PlattCalibrator` (L2-regularized logistic calibration on logit raw scores)
    2. `BetaCalibrator` (Kull et al., 2017: 3-parameter ridge-regularized non-negative Beta calibration)
    3. `RegularizedVennAbersCalibrator` (Vovk & Petej, 2014 multiprobability Venn-Abers with Laplace/prior
       shrinkage so `P(DHW >= 8)` never collapses to exact 0.0 on rare positives)
- Enforces strict logical coherence `P(DHW >= 8.0) <= P(DHW >= 4.0)` on every forecast.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from src.data.build_causal_dataset import is_causally_settled_mask
from src.models.baselines import DEFAULT_QUANTILE_GRID
from src.utils.seed import set_all_seeds


def extract_exceedance_score_from_quantiles(
    total_dhw_quantiles: np.ndarray,
    threshold: float,
    quantiles: Sequence[float] = DEFAULT_QUANTILE_GRID,
    min_tail_scale: float = 0.15,
) -> np.ndarray:
    """Interpolate raw exceedance score `P_raw(DHW >= threshold)` from the expanded quantile grid (`m1`).

    Uses smooth exponential tail decay beyond `q_max` (`tau = 0.99`) so rare events like `DHW >= 8.0`
    preserve strict ranking even when `q_0.99 < 8.0`.
    """
    q_mat = np.asarray(total_dhw_quantiles, dtype=np.float64)
    if q_mat.ndim == 1:
        q_mat = q_mat[np.newaxis, :]
    taus = np.asarray(quantiles, dtype=np.float64)
    thr = float(threshold)

    n_rows, n_q = q_mat.shape
    if n_q != len(taus):
        raise ValueError(f"Expected {len(taus)} quantile columns, got {n_q}")

    scores = np.empty(n_rows, dtype=np.float64)
    tau_min, tau_max = float(taus[0]), float(taus[-1])
    # Anchor index near 0.95 for estimating smooth upper-tail scale
    idx_95 = int(np.argmin(np.abs(taus - 0.95)))
    if idx_95 == n_q - 1 and n_q >= 2:
        idx_95 = n_q - 2
    denom_ln_hi = max(-float(np.log((1.0 - tau_max) / max(1.0 - taus[idx_95], 1e-6))), 0.2)

    idx_10 = int(np.argmin(np.abs(taus - 0.10)))
    if idx_10 == 0 and n_q >= 2:
        idx_10 = 1
    denom_ln_lo = max(-float(np.log(tau_min / max(taus[idx_10], 1e-6))), 0.2)

    for i in range(n_rows):
        row = q_mat[i]
        q_lo = float(row[0])
        q_hi = float(row[-1])

        if thr > q_hi:
            sigma_hi = max((q_hi - float(row[idx_95])) / denom_ln_hi, float(min_tail_scale))
            z = np.clip((thr - q_hi) / sigma_hi, 0.0, 40.0)
            scores[i] = (1.0 - tau_max) * float(np.exp(-z))
        elif thr < q_lo:
            sigma_lo = max((float(row[idx_10]) - q_lo) / denom_ln_lo, float(min_tail_scale))
            z = np.clip((q_lo - thr) / sigma_lo, 0.0, 40.0)
            scores[i] = 1.0 - tau_min * float(np.exp(-z))
        else:
            # Handle flat tie steps cleanly via monotone upper-crossing interpolation
            tau_star = float(np.interp(thr, row, taus))
            scores[i] = 1.0 - tau_star

    return np.clip(scores, 1e-6, 1.0 - 1e-6)


class PlattCalibrator:
    """L2-regularized Platt (logistic) calibration on logit raw exceedance scores."""

    def __init__(self, reg_c: float = 1.0, prior_pseudo_count: float = 1.0, seed: int = 42) -> None:
        self.reg_c = float(reg_c)
        self.prior_pseudo_count = float(prior_pseudo_count)
        self.seed = int(seed)
        self._model: Optional[LogisticRegression] = None
        self._fallback_base_rate: float = 0.01

    def fit(self, raw_scores: np.ndarray, y_binary: np.ndarray) -> "PlattCalibrator":
        set_all_seeds(self.seed)
        r = np.clip(np.asarray(raw_scores, dtype=np.float64).ravel(), 1e-6, 1.0 - 1e-6)
        y = np.asarray(y_binary, dtype=np.int32).ravel()
        valid = (~np.isnan(r)) & (~np.isnan(y))
        r, y = r[valid], y[valid]

        n_pos = int(np.sum(y == 1))
        n_neg = int(np.sum(y == 0))
        self._fallback_base_rate = float(
            (n_pos + 0.5 * self.prior_pseudo_count) / max(len(y) + self.prior_pseudo_count, 1.0)
        )

        if n_pos < 2 or n_neg < 2:
            self._model = None
            return self

        x_logit = logit(r)[:, np.newaxis]
        clf = LogisticRegression(C=self.reg_c, solver="lbfgs", random_state=self.seed, max_iter=500)
        clf.fit(x_logit, y)
        # Ensure non-negative monotone slope (fallback to identity blend if noisy tiny sample flips sign)
        if float(clf.coef_[0, 0]) < 0.0:
            self._model = None
        else:
            self._model = clf
        return self

    def predict_proba(self, raw_scores: np.ndarray) -> np.ndarray:
        r = np.clip(np.asarray(raw_scores, dtype=np.float64).ravel(), 1e-6, 1.0 - 1e-6)
        if self._model is None:
            # Smooth shrinkage toward regularized base rate without collapsing to 0
            return np.clip(0.5 * r + 0.5 * self._fallback_base_rate, 1e-6, 1.0 - 1e-6)
        return np.clip(self._model.predict_proba(logit(r)[:, np.newaxis])[:, 1], 1e-6, 1.0 - 1e-6)


class BetaCalibrator:
    """Monotone L2-regularized Beta Calibration (Kull et al., 2017, AISTATS).

    Models `logit(p) = a * ln(r) - b * ln(1 - r) + c` with non-negativity constraints `a >= 0, b >= 0`
    and ridge penalty toward identity `(a=1, b=1, c=0)` to prevent overfitting on rare `DHW >= 8` events.
    """

    def __init__(self, ridge_lambda: float = 0.25, seed: int = 42) -> None:
        self.ridge_lambda = float(ridge_lambda)
        self.seed = int(seed)
        self.params_: Tuple[float, float, float] = (1.0, 1.0, 0.0)
        self._fitted: bool = False
        self._fallback_base_rate: float = 0.01

    def fit(self, raw_scores: np.ndarray, y_binary: np.ndarray) -> "BetaCalibrator":
        set_all_seeds(self.seed)
        r = np.clip(np.asarray(raw_scores, dtype=np.float64).ravel(), 1e-6, 1.0 - 1e-6)
        y = np.asarray(y_binary, dtype=np.float64).ravel()
        valid = (~np.isnan(r)) & (~np.isnan(y))
        r, y = r[valid], y[valid]

        n_pos = int(np.sum(y >= 0.5))
        n_neg = int(np.sum(y < 0.5))
        self._fallback_base_rate = float((n_pos + 0.5) / max(len(y) + 1.0, 1.0))

        if n_pos < 2 or n_neg < 2:
            self._fitted = False
            return self

        log_r = np.log(r)
        neg_log_1mr = -np.log(1.0 - r)
        lam = self.ridge_lambda

        def _loss(theta: np.ndarray) -> float:
            a, b, c = theta
            z = a * log_r + b * neg_log_1mr + c
            p = np.clip(expit(z), 1e-12, 1.0 - 1e-12)
            nll = -float(np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
            # Ridge shrinkage toward identity calibration (a=1, b=1, c=0)
            reg = 0.5 * lam * ((a - 1.0) ** 2 + (b - 1.0) ** 2 + (c**2)) / max(len(y) / 50.0, 1.0)
            return nll + reg

        res = minimize(
            _loss,
            x0=np.array([1.0, 1.0, 0.0], dtype=np.float64),
            method="L-BFGS-B",
            bounds=[(0.0, 10.0), (0.0, 10.0), (-10.0, 10.0)],
        )
        if res.success and np.all(np.isfinite(res.x)):
            self.params_ = (float(res.x[0]), float(res.x[1]), float(res.x[2]))
            self._fitted = True
        else:
            self._fitted = False
        return self

    def predict_proba(self, raw_scores: np.ndarray) -> np.ndarray:
        r = np.clip(np.asarray(raw_scores, dtype=np.float64).ravel(), 1e-6, 1.0 - 1e-6)
        if not self._fitted:
            return np.clip(0.5 * r + 0.5 * self._fallback_base_rate, 1e-6, 1.0 - 1e-6)
        a, b, c = self.params_
        z = a * np.log(r) - b * np.log(1.0 - r) + c
        return np.clip(expit(z), 1e-6, 1.0 - 1e-6)


class RegularizedVennAbersCalibrator:
    """Inductive Venn-Abers Predictor (Vovk & Petej, 2014) with Laplace prior regularization (`M2`).

    Uses `venn_abers.VennAbers` when installed (with exact isotonic multiprobability fallback otherwise)
    and mixes with a lightweight Laplace/Beta prior shrinkage (`prior_weight`) so rare-event probabilities
    (`DHW >= 8`) never collapse to exact `0.0` when calibration positives are sparse.
    """

    def __init__(self, prior_weight: float = 0.05, seed: int = 42) -> None:
        self.prior_weight = float(np.clip(prior_weight, 0.0, 0.5))
        self.seed = int(seed)
        self._r_cal: np.ndarray = np.array([], dtype=np.float64)
        self._y_cal: np.ndarray = np.array([], dtype=np.int32)
        self._base_rate: float = 0.01

    def fit(self, raw_scores: np.ndarray, y_binary: np.ndarray) -> "RegularizedVennAbersCalibrator":
        set_all_seeds(self.seed)
        r = np.clip(np.asarray(raw_scores, dtype=np.float64).ravel(), 1e-6, 1.0 - 1e-6)
        y = np.asarray(y_binary, dtype=np.int32).ravel()
        valid = (~np.isnan(r)) & (~np.isnan(y))
        self._r_cal = r[valid]
        self._y_cal = y[valid]
        n_pos = int(np.sum(self._y_cal == 1))
        self._base_rate = float((n_pos + 0.5) / max(len(self._y_cal) + 1.0, 1.0))
        return self

    def predict_proba_with_bounds(self, raw_scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(p_calibrated, p0_lower, p1_upper)` Venn-Abers multiprobability predictions."""
        r_test = np.clip(np.asarray(raw_scores, dtype=np.float64).ravel(), 1e-6, 1.0 - 1e-6)
        n_test = len(r_test)

        if self._r_cal.size < 4 or int(np.sum(self._y_cal == 1)) == 0:
            # Rare-event safeguard (M2): blend raw score with regularized base rate instead of zero collapse
            p_fb = np.clip(0.5 * r_test + 0.5 * self._base_rate, 1e-6, 1.0 - 1e-6)
            return p_fb, np.clip(p_fb * 0.5, 1e-6, 1.0 - 1e-6), np.clip(np.minimum(1.0, p_fb * 1.5), 1e-6, 1.0 - 1e-6)

        try:
            from venn_abers import VennAbers  # type: ignore

            va = VennAbers()
            p_cal_2col = np.column_stack([1.0 - self._r_cal, self._r_cal])
            p_test_2col = np.column_stack([1.0 - r_test, r_test])
            va.fit(p_cal_2col, self._y_cal)
            probs, p0p1 = va.predict_proba(p_test_2col)
            p_va = np.asarray(probs[:, 1], dtype=np.float64)
            p0 = np.asarray(p0p1[:, 0], dtype=np.float64)
            p1 = np.asarray(p0p1[:, 1], dtype=np.float64)
        except Exception:
            # Exact inductive Venn-Abers fallback using Pool-Adjacent-Violators isotonic regression
            p0 = np.empty(n_test, dtype=np.float64)
            p1 = np.empty(n_test, dtype=np.float64)
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            for i, rt in enumerate(r_test):
                r_aug = np.append(self._r_cal, rt)
                y0_aug = np.append(self._y_cal, 0)
                y1_aug = np.append(self._y_cal, 1)
                iso.fit(r_aug, y0_aug)
                p0[i] = float(iso.predict([rt])[0])
                iso.fit(r_aug, y1_aug)
                p1[i] = float(iso.predict([rt])[0])
            denom = np.maximum(1.0 - p0 + p1, 1e-12)
            p_va = p1 / denom

        # Mild Laplace/raw-score regularization preventing exact 0/1 collapse on extreme rare events
        w = self.prior_weight
        prior_anchor = 0.5 * r_test + 0.5 * self._base_rate
        p_reg = np.clip((1.0 - w) * p_va + w * prior_anchor, 1e-6, 1.0 - 1e-6)
        p0_reg = np.clip((1.0 - w) * p0 + w * prior_anchor, 1e-6, p_reg)
        p1_reg = np.clip((1.0 - w) * p1 + w * prior_anchor, p_reg, 1.0 - 1e-6)
        return p_reg, p0_reg, p1_reg

    def predict_proba(self, raw_scores: np.ndarray) -> np.ndarray:
        p_cal, _, _ = self.predict_proba_with_bounds(raw_scores)
        return p_cal


@dataclass(frozen=True)
class CalibratedProbabilitiesResult:
    """Coherent calibrated probabilities for both bleaching alert (`>= 4`) and mortality (`>= 8`)."""

    prob_ge4: np.ndarray
    prob_ge8: np.ndarray
    raw_score_ge4: np.ndarray
    raw_score_ge8: np.ndarray
    p0_ge4: Optional[np.ndarray] = None
    p1_ge4: Optional[np.ndarray] = None
    p0_ge8: Optional[np.ndarray] = None
    p1_ge8: Optional[np.ndarray] = None


class BleachingProbabilityCalibrator:
    """Multi-horizon, multi-threshold (`DHW >= 4`, `DHW >= 8`) causal probability calibrator."""

    VALID_METHODS = ("platt", "beta", "venn_abers")

    def __init__(
        self,
        method: str = "beta",
        thresholds: Tuple[float, float] = (4.0, 8.0),
        quantiles: Sequence[float] = DEFAULT_QUANTILE_GRID,
        seed: int = 42,
    ) -> None:
        if method not in self.VALID_METHODS:
            raise ValueError(f"method must be one of {self.VALID_METHODS}, got {method!r}")
        self.method = method
        self.thresholds = (float(thresholds[0]), float(thresholds[1]))
        self.quantiles = tuple(float(q) for q in quantiles)
        self.seed = int(seed)

    def _make_calibrator(self) -> Any:
        if self.method == "platt":
            return PlattCalibrator(seed=self.seed)
        if self.method == "beta":
            return BetaCalibrator(seed=self.seed)
        return RegularizedVennAbersCalibrator(seed=self.seed)

    def fit_predict_at_issue(
        self,
        calib_history_df: pd.DataFrame,
        eval_slice_df: pd.DataFrame,
        current_issue_date: pd.Timestamp,
        quantile_col_prefix: str = "pred_dhw_",
    ) -> CalibratedProbabilitiesResult:
        """Fit per-horizon calibrators strictly on settled history (`t_i + 7*h < t_issue`) and predict."""
        set_all_seeds(self.seed)
        t_curr = pd.Timestamp(current_issue_date).normalize()

        q_cols = [
            f"{quantile_col_prefix}{f'{tau:.3f}'.rstrip('0').rstrip('.').replace('0.', 'q')}"
            for tau in self.quantiles
        ]
        missing = [c for c in q_cols if c not in calib_history_df.columns or c not in eval_slice_df.columns]
        if missing:
            raise KeyError(f"Missing total DHW quantile columns for probability calibration: {missing}")

        settled_mask = is_causally_settled_mask(
            past_issue_dates=calib_history_df["issue_date"],
            past_lead_weeks=calib_history_df["lead_weeks"],
            current_issue_date=t_curr,
        )
        hist = calib_history_df.loc[settled_mask].dropna(subset=["dhw_target", *q_cols]).copy()

        n_eval = len(eval_slice_df)
        eval_q_mat = eval_slice_df[q_cols].to_numpy(dtype=np.float64)
        raw_ge4_eval = extract_exceedance_score_from_quantiles(eval_q_mat, self.thresholds[0], self.quantiles)
        raw_ge8_eval = extract_exceedance_score_from_quantiles(eval_q_mat, self.thresholds[1], self.quantiles)

        prob_ge4 = np.empty(n_eval, dtype=np.float64)
        prob_ge8 = np.empty(n_eval, dtype=np.float64)
        p0_4 = np.empty(n_eval, dtype=np.float64) if self.method == "venn_abers" else None
        p1_4 = np.empty(n_eval, dtype=np.float64) if self.method == "venn_abers" else None
        p0_8 = np.empty(n_eval, dtype=np.float64) if self.method == "venn_abers" else None
        p1_8 = np.empty(n_eval, dtype=np.float64) if self.method == "venn_abers" else None

        eval_reset = eval_slice_df.reset_index(drop=True)
        for h, idx_grp in eval_reset.groupby("lead_weeks").groups.items():
            h_int = int(h)
            row_idx = np.asarray(list(idx_grp), dtype=np.int64)
            sub_h = hist[hist["lead_weeks"].astype(int) == h_int]

            if sub_h.empty:
                prob_ge4[row_idx] = raw_ge4_eval[row_idx]
                prob_ge8[row_idx] = np.minimum(raw_ge8_eval[row_idx], prob_ge4[row_idx])
                if p0_4 is not None and p1_4 is not None and p0_8 is not None and p1_8 is not None:
                    p0_4[row_idx] = prob_ge4[row_idx]
                    p1_4[row_idx] = prob_ge4[row_idx]
                    p0_8[row_idx] = prob_ge8[row_idx]
                    p1_8[row_idx] = prob_ge8[row_idx]
                continue

            hist_q_mat = sub_h[q_cols].to_numpy(dtype=np.float64)
            y_hist_dhw = sub_h["dhw_target"].to_numpy(dtype=np.float64)
            raw_hist_4 = extract_exceedance_score_from_quantiles(hist_q_mat, self.thresholds[0], self.quantiles)
            raw_hist_8 = extract_exceedance_score_from_quantiles(hist_q_mat, self.thresholds[1], self.quantiles)

            cal_4 = self._make_calibrator().fit(raw_hist_4, (y_hist_dhw >= self.thresholds[0]).astype(int))
            cal_8 = self._make_calibrator().fit(raw_hist_8, (y_hist_dhw >= self.thresholds[1]).astype(int))

            if self.method == "venn_abers":
                p4, lo4, hi4 = cal_4.predict_proba_with_bounds(raw_ge4_eval[row_idx])
                p8, lo8, hi8 = cal_8.predict_proba_with_bounds(raw_ge8_eval[row_idx])
                p8 = np.minimum(p8, p4)
                lo8 = np.minimum(lo8, lo4)
                hi8 = np.minimum(hi8, hi4)
                prob_ge4[row_idx] = p4
                prob_ge8[row_idx] = p8
                assert p0_4 is not None and p1_4 is not None and p0_8 is not None and p1_8 is not None
                p0_4[row_idx], p1_4[row_idx] = lo4, hi4
                p0_8[row_idx], p1_8[row_idx] = lo8, hi8
            else:
                p4 = cal_4.predict_proba(raw_ge4_eval[row_idx])
                p8 = np.minimum(cal_8.predict_proba(raw_ge8_eval[row_idx]), p4)
                prob_ge4[row_idx] = p4
                prob_ge8[row_idx] = p8

        return CalibratedProbabilitiesResult(
            prob_ge4=prob_ge4,
            prob_ge8=prob_ge8,
            raw_score_ge4=raw_ge4_eval,
            raw_score_ge8=raw_ge8_eval,
            p0_ge4=p0_4,
            p1_ge4=p1_4,
            p0_ge8=p0_8,
            p1_ge8=p1_8,
        )
