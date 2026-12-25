"""Pillar 2 Feature-Contribution Diagnostics via TreeSHAP (`src/models/explain_shap.py`).

Implements Component 3 (`explain_shap.py`) per IMPLEMENTATION_PLAN.md & Peer-Review m5:
- Computes out-of-sample `TreeSHAP` feature attributions (`shap.TreeExplainer`) for `QuantileLightGBMModel`
  across the `2010-2025` walk-forward test horizon.
- Stratifies SHAP diagnostics across the 3 mandatory physical/ecological dimensions:
    1. ENSO Diversity Regime: Eastern Pacific (`EP_El_Nino`) vs. Central Pacific (`CP_El_Nino`)
       vs. Neutral / La Nina (`Neutral_or_La_Nina`).
    2. SCS Monsoon Transition Phase: Early-summer heat accumulation (`Apr-Jun`) vs.
       Peak-summer southwest monsoon (`Jul-Sep`) vs. Cool/Transition months (`Oct-Mar`).
    3. Marine Sub-region: Offshore archipelagos (`hoang_sa`, `truong_sa`) vs. Central coastal upwelling
       (`nha_trang_ninh_thuan`) vs. Coastal & southern shelf (`cu_lao_cham_ly_son`, `con_dao`).
- Evaluates multi-seed SHAP rank stability (`Mean +- Std` & pairwise Spearman rank correlation across the
  5 locked seeds `[42, 100, 2026, 777, 999]`), framing SHAP strictly as predictive model contribution
  diagnostics under meteorological collinearity rather than independent causal effects (Peer-Review m5).
- Provides natural-language top-3 driver extraction for `bulletin_generator.py`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.models.quantile_lgbm import QuantileLightGBMModel
from src.utils.seed import set_all_seeds

FEATURE_LABELS_VI: Dict[str, str] = {
    "qdm_dhw_mean": "Dự báo tích nhiệt SEAS5 sau hiệu chuẩn QDM (trung bình tổ hợp)",
    "qdm_dhw_q90": "Biên cực trị P90 tích nhiệt SEAS5 sau hiệu chuẩn QDM",
    "qdm_dhw_spread": "Độ phân tán bất định giữa 25 thành viên SEAS5-QDM",
    "ssrd_anom_mean": "Dị thường bức xạ mặt trời xuống bề mặt biển (SEAS5)",
    "wind10m_anom_mean": "Dị thường tốc độ gió tầng 10m làm mát/trộn nước (SEAS5)",
    "dhw_t_issue": "Mức tích lũy nhiệt DHW hiện hữu tại ngày phát hành",
    "dhw_known_future_window": "Phần nhiệt tích lũy đã khóa sẵn trong cửa sổ 84 ngày",
    "hotspot_7d_mean": "Cường độ điểm nóng HotSpot trung bình 7 ngày gần nhất (CRW)",
    "sst_trend_14d": "Xu thế tăng/giảm SST thực đo 14 ngày trước phát hành (CRW)",
    "E_t0": "Tín hiệu El Niño Đông Thái Bình Dương (chỉ số E nhân quả)",
    "C_t0": "Tín hiệu El Niño Trung tâm Thái Bình Dương (chỉ số C nhân quả)",
    "nino34_t0_minus_1": "Dị thường nhiệt độ vùng Niño3.4 tháng liền trước",
    "pc1_t0_minus_1": "Thành phần chính ENSO chuẩn hóa PC1 tháng liền trước",
    "sin_month": "Pha chu kỳ mùa vụ (thành phần sin tháng)",
    "cos_month": "Pha chu kỳ mùa vụ (thành phần cos tháng)",
    "cluster_code": "Đặc trưng tiểu vùng sinh thái - hải dương của cụm rạn",
}


def classify_enso_stratum(regime_val: Any) -> str:
    """Map causal `enso_regime` column into the 3 primary ENSO stratification groups."""
    s = str(regime_val)
    if s == "EP_El_Nino":
        return "EP_El_Nino"
    if s == "CP_El_Nino":
        return "CP_El_Nino"
    return "Neutral_or_La_Nina"


def classify_monsoon_stratum(init_month: int) -> str:
    """Map `init_month` into SCS monsoon transition vs. peak summer phases."""
    m = int(init_month)
    if m in (4, 5, 6):
        return "Early_Summer_Apr_Jun"
    if m in (7, 8, 9):
        return "Peak_Summer_Jul_Sep"
    return "Transition_or_Cool_Oct_Mar"


def classify_subregion_stratum(cluster_id: str) -> str:
    """Map `cluster_id` into offshore archipelagos vs. central upwelling vs. coastal/shelf."""
    cid = str(cluster_id)
    if cid in ("hoang_sa", "truong_sa"):
        return "Offshore_Archipelagos"
    if cid == "nha_trang_ninh_thuan":
        return "Central_Coastal_Upwelling"
    return "Coastal_and_Southern_Shelf"


def compute_treeshap_for_slice(
    model: QuantileLightGBMModel,
    eval_df: pd.DataFrame,
    target_quantile: float = 0.50,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute exact `TreeSHAP` feature attributions on `eval_df` at `target_quantile`.

    Returns a tidy DataFrame aligned row-for-row with `eval_df` containing metadata columns,
    the 3 stratification labels, `shap_base_value`, and `shap__<feature>` columns.
    """
    import shap

    set_all_seeds(seed)
    if eval_df.empty:
        return pd.DataFrame()

    feat_cols = model.feature_cols
    shap_cols = [f"shap__{c}" for c in feat_cols]
    out_frames: List[pd.DataFrame] = []

    for h, grp in eval_df.groupby("lead_weeks", sort=False):
        h_int = int(h)
        est = model.get_estimator(lead_weeks=h_int, quantile=target_quantile)
        x_h = model.prepare_features(grp)

        if est is None:
            shap_mat = np.zeros((len(grp), len(feat_cols)), dtype=np.float64)
            base_vals = np.zeros(len(grp), dtype=np.float64)
        else:
            explainer = shap.TreeExplainer(est)
            vals = np.asarray(explainer.shap_values(x_h), dtype=np.float64)
            expected = explainer.expected_value
            base_scalar = float(np.asarray(expected).ravel()[0])
            shap_mat = vals
            base_vals = np.full(len(grp), base_scalar, dtype=np.float64)

        meta = pd.DataFrame(
            {
                "cluster_id": grp["cluster_id"].astype(str).to_numpy(),
                "issue_date": pd.to_datetime(grp["issue_date"]).dt.normalize().to_numpy(),
                "lead_weeks": grp["lead_weeks"].astype(int).to_numpy(),
                "init_month": grp["init_month"].astype(int).to_numpy(),
                "enso_stratum": [classify_enso_stratum(v) for v in grp.get("enso_regime", pd.Series(["Neutral"] * len(grp)))],
                "monsoon_stratum": [classify_monsoon_stratum(m) for m in grp["init_month"]],
                "subregion_stratum": [classify_subregion_stratum(c) for c in grp["cluster_id"]],
                "target_quantile": float(target_quantile),
                "shap_base_value": base_vals,
            },
            index=grp.index,
        )
        shap_part = pd.DataFrame(shap_mat, columns=shap_cols, index=grp.index)
        out_frames.append(pd.concat([meta, shap_part], axis=1))

    return pd.concat(out_frames, axis=0).loc[eval_df.index].reset_index(drop=True)


def summarize_stratified_shap(shap_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Aggregate mean `|SHAP|` and mean signed `SHAP` across the 3 mandatory stratification axes."""
    shap_cols = [c for c in shap_df.columns if c.startswith("shap__")]
    if not shap_cols or shap_df.empty:
        return {}

    summaries: Dict[str, pd.DataFrame] = {}
    axes = ("enso_stratum", "monsoon_stratum", "subregion_stratum")

    for axis in axes:
        records: List[Dict[str, Any]] = []
        for (stratum_val, h_int), grp in shap_df.groupby([axis, "lead_weeks"]):
            mat = grp[shap_cols].to_numpy(dtype=np.float64)
            mean_abs = np.mean(np.abs(mat), axis=0)
            mean_signed = np.mean(mat, axis=0)
            total_abs = float(np.sum(mean_abs))
            for col_name, ma, ms in zip(shap_cols, mean_abs, mean_signed):
                feat_name = col_name.replace("shap__", "")
                records.append(
                    {
                        "axis": axis,
                        "stratum": str(stratum_val),
                        "lead_weeks": int(h_int),
                        "n_samples": int(len(grp)),
                        "feature": feat_name,
                        "mean_abs_shap": float(ma),
                        "normalized_share": float(ma / total_abs) if total_abs > 1e-12 else 0.0,
                        "mean_signed_shap": float(ms),
                    }
                )
        summaries[axis] = (
            pd.DataFrame(records)
            .sort_values(["stratum", "lead_weeks", "mean_abs_shap"], ascending=[True, True, False])
            .reset_index(drop=True)
        )

    return summaries


def compute_multiseed_shap_stability(
    seed_to_shap_df: Dict[int, pd.DataFrame],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Quantify multi-seed feature-contribution rank stability (`Mean +- Std` & Spearman rho, Peer-Review m5).

    Parameters
    ----------
    seed_to_shap_df : Dict[int, pd.DataFrame]
        Mapping from random seed (e.g., `42, 100, 2026, 777, 999`) to out-of-sample `shap_df` returned
        by `compute_treeshap_for_slice`.

    Returns
    -------
    feature_stability_df : pd.DataFrame
        Per-`(lead_weeks, feature)` summary of `mean_abs_shap_mean`, `mean_abs_shap_std`, `rank_mean`, `rank_std`.
    spearman_summary_df : pd.DataFrame
        Pairwise Spearman rank correlation summary across seeds for each `lead_weeks`.
    """
    seeds = sorted(seed_to_shap_df.keys())
    if not seeds:
        return pd.DataFrame(), pd.DataFrame()

    first_df = seed_to_shap_df[seeds[0]]
    shap_cols = [c for c in first_df.columns if c.startswith("shap__")]
    feat_names = [c.replace("shap__", "") for c in shap_cols]
    horizons = sorted(first_df["lead_weeks"].unique())

    feat_records: List[Dict[str, Any]] = []
    rho_records: List[Dict[str, Any]] = []

    for h in horizons:
        h_int = int(h)
        seed_vectors: Dict[int, np.ndarray] = {}
        seed_ranks: Dict[int, np.ndarray] = {}

        for s in seeds:
            sub = seed_to_shap_df[s]
            sub_h = sub[sub["lead_weeks"] == h_int]
            vec = np.mean(np.abs(sub_h[shap_cols].to_numpy(dtype=np.float64)), axis=0)
            seed_vectors[s] = vec
            # 1 = highest mean |SHAP|
            order = np.argsort(-vec)
            ranks = np.empty_like(order, dtype=np.float64)
            ranks[order] = np.arange(1, len(vec) + 1, dtype=np.float64)
            seed_ranks[s] = ranks

        mat_vals = np.vstack([seed_vectors[s] for s in seeds])  # (n_seeds, n_features)
        mat_ranks = np.vstack([seed_ranks[s] for s in seeds])

        for f_idx, f_name in enumerate(feat_names):
            feat_records.append(
                {
                    "lead_weeks": h_int,
                    "feature": f_name,
                    "n_seeds": len(seeds),
                    "mean_abs_shap_mean": float(np.mean(mat_vals[:, f_idx])),
                    "mean_abs_shap_std": float(np.std(mat_vals[:, f_idx], ddof=1)) if len(seeds) > 1 else 0.0,
                    "rank_mean": float(np.mean(mat_ranks[:, f_idx])),
                    "rank_std": float(np.std(mat_ranks[:, f_idx], ddof=1)) if len(seeds) > 1 else 0.0,
                }
            )

        pairwise_rhos: List[float] = []
        for i in range(len(seeds)):
            for j in range(i + 1, len(seeds)):
                rho, _ = spearmanr(seed_vectors[seeds[i]], seed_vectors[seeds[j]])
                if not np.isnan(rho):
                    pairwise_rhos.append(float(rho))

        rho_records.append(
            {
                "lead_weeks": h_int,
                "n_seed_pairs": len(pairwise_rhos),
                "spearman_rho_mean": float(np.mean(pairwise_rhos)) if pairwise_rhos else 1.0,
                "spearman_rho_min": float(np.min(pairwise_rhos)) if pairwise_rhos else 1.0,
                "spearman_rho_std": float(np.std(pairwise_rhos, ddof=1)) if len(pairwise_rhos) > 1 else 0.0,
            }
        )

    feat_stab_df = (
        pd.DataFrame(feat_records)
        .sort_values(["lead_weeks", "mean_abs_shap_mean"], ascending=[True, False])
        .reset_index(drop=True)
    )
    rho_df = pd.DataFrame(rho_records)
    return feat_stab_df, rho_df


def format_top_shap_drivers_vi(
    shap_row: pd.Series,
    top_k: int = 3,
) -> List[str]:
    """Convert the top-k `|SHAP|` feature attributions of a single forecast into concise Vietnamese explanations."""
    shap_items: List[Tuple[str, float]] = []
    for col, val in shap_row.items():
        if str(col).startswith("shap__"):
            feat = str(col).replace("shap__", "")
            shap_items.append((feat, float(val)))

    shap_items.sort(key=lambda pair: abs(pair[1]), reverse=True)
    chosen = shap_items[: int(top_k)]

    explanations: List[str] = []
    for feat, contrib in chosen:
        label = FEATURE_LABELS_VI.get(feat, feat)
        direction = "làm tăng" if contrib >= 0.0 else "làm giảm"
        explanations.append(f"{label} ({direction} {abs(contrib):.2f} °C-tuần)")
    return explanations
