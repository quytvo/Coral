"""Component 5: Expanding-Window Walk-Forward, Statistical Hypothesis Tests & GCBD Case-Studies."""

from src.evaluation.gcbd_case_studies import (
    analyze_coastal_upwelling_errors,
    match_gcbd_surveys_to_forecasts,
    summarize_gcbd_episodes,
)
from src.evaluation.metrics_and_tests import (
    aggregate_multiseed_mean_std,
    compute_brier_skill_score,
    compute_ece_and_reliability_bins,
    compute_sample_quantile_crps,
    evaluate_h1_primary_estimand,
    evaluate_h2_primary_estimand,
    evaluate_secondary_outcomes,
    holm_bonferroni_adjust,
    year_block_bootstrap_paired_diff,
)
from src.evaluation.walk_forward import (
    VALID_MODEL_NAMES,
    build_model_instance,
    run_walk_forward_single_seed,
)

__all__ = [
    "VALID_MODEL_NAMES",
    "aggregate_multiseed_mean_std",
    "analyze_coastal_upwelling_errors",
    "build_model_instance",
    "compute_brier_skill_score",
    "compute_ece_and_reliability_bins",
    "compute_sample_quantile_crps",
    "evaluate_h1_primary_estimand",
    "evaluate_h2_primary_estimand",
    "evaluate_secondary_outcomes",
    "holm_bonferroni_adjust",
    "match_gcbd_surveys_to_forecasts",
    "run_walk_forward_single_seed",
    "summarize_gcbd_episodes",
    "year_block_bootstrap_paired_diff",
]
