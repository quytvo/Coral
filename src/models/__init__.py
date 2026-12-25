"""Pillar 2: Baseline estimators, Complexity-Controlled Quantile LightGBM, and TreeSHAP diagnostics."""

from src.models.baselines import (
    DEFAULT_QUANTILE_GRID,
    VALID_ENSO_MODES,
    ClimatologyBaseline,
    DampedPersistenceBaseline,
    DeterministicRawSEAS5Baseline,
    LightweightQuantileGAM,
    NaivePersistenceBaseline,
    PhysicalEnsembleBaseline,
    QDMOnlyBaseline,
    QuantilePredictionBundle,
    RawSEAS5Baseline,
    get_feature_columns,
    isotonic_rearrange_quantiles,
    postprocess_delta_and_reconstruct_total,
)
from src.models.explain_shap import (
    FEATURE_LABELS_VI,
    compute_multiseed_shap_stability,
    compute_treeshap_for_slice,
    format_top_shap_drivers_vi,
    summarize_stratified_shap,
)
from src.models.quantile_lgbm import (
    QuantileLightGBMModel,
    compute_quantile_pinball_crps,
    nested_tune_quantile_lgbm_pre2004,
)

__all__ = [
    "ClimatologyBaseline",
    "DEFAULT_QUANTILE_GRID",
    "DampedPersistenceBaseline",
    "DeterministicRawSEAS5Baseline",
    "FEATURE_LABELS_VI",
    "LightweightQuantileGAM",
    "NaivePersistenceBaseline",
    "PhysicalEnsembleBaseline",
    "QDMOnlyBaseline",
    "QuantileLightGBMModel",
    "QuantilePredictionBundle",
    "RawSEAS5Baseline",
    "VALID_ENSO_MODES",
    "compute_multiseed_shap_stability",
    "compute_quantile_pinball_crps",
    "compute_treeshap_for_slice",
    "format_top_shap_drivers_vi",
    "get_feature_columns",
    "isotonic_rearrange_quantiles",
    "nested_tune_quantile_lgbm_pre2004",
    "postprocess_delta_and_reconstruct_total",
    "summarize_stratified_shap",
]
