"""Expanding-Window Walk-Forward Pipeline with 3-Tier Execution, Resume-Safe Checkpoints & 5-Seed Reporting.

Implements Component 5 (`src/evaluation/walk_forward.py`) per DATA_RULES.md & IMPLEMENTATION_PLAN.md:
- Single locked evaluation protocol: **Expanding-Window Walk-Forward** (`1985-2004` initial train,
  `1995-2009` strictly causal OOF calibration buffer capturing 1997-1998 Super El Nino,
  `2010-2025` 192-month out-of-sample test) enforcing exact Julian-day purge `t_i + 7*h < t_issue`.
- Supports 3-tier Sample-First execution (`--tier {tiny, dev, full}`) reading `splits/splits.json`.
- Locks deterministic seed via `set_all_seeds(seed)` at entry; supports 5-seed multi-seed runs
  (`[42, 100, 2026, 777, 999]`) reporting `Mean +- Std` into `results/ablation.csv`.
- Saves resume-safe per-year checkpoints + YAML config snapshot (`snapshot_config_with_checkpoint`)
  so Colab disconnects never lose progress (`--resume`), and appends every run to `results/results_summary.csv`.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.data.build_causal_dataset import is_causally_settled_mask
from src.evaluation.metrics_and_tests import (
    aggregate_multiseed_mean_std,
    evaluate_secondary_outcomes,
)
from src.models.baselines import (
    DEFAULT_QUANTILE_GRID,
    ClimatologyBaseline,
    DampedPersistenceBaseline,
    DeterministicRawSEAS5Baseline,
    LightweightQuantileGAM,
    NaivePersistenceBaseline,
    QDMOnlyBaseline,
    RawSEAS5Baseline,
)
from src.models.quantile_lgbm import QuantileLightGBMModel
from src.uncertainty.nexcp_intervals import (
    WarmSeasonMondrianNexCP,
    default_a_priori_rho,
    evaluate_nexcp_intervals,
)
from src.uncertainty.prob_calibration import BleachingProbabilityCalibrator
from src.utils.config import DEFAULT_CONFIG_PATH, load_domain_config, resolve_project_path
from src.utils.experiment_logger import log_experiment_run, snapshot_config_with_checkpoint
from src.utils.seed import set_all_seeds

LOGGER = logging.getLogger(__name__)

VALID_MODEL_NAMES = (
    "climatology",
    "naive_persistence",
    "damped_persistence",
    "det_raw_seas5",
    "raw_seas5",
    "qdm_only",
    "gam_no_enso",
    "gam_nino34",
    "gam_pc1",
    "gam_ep_cp",
    "lgbm_no_enso",
    "lgbm_nino34",
    "lgbm_pc1",
    "lgbm_ep_cp",
)


def build_model_instance(
    model_name: str,
    cfg: Dict[str, Any],
    seed: int = 42,
    tier: str = "full",
) -> Any:
    """Factory creating any baseline, GAM, or Quantile LightGBM model variant deterministically."""
    quantiles = tuple(float(q) for q in cfg["model_defaults"]["quantile_grid"])
    lgbm_cfg = cfg["model_defaults"]["lgbm"]
    use_atmos = bool(cfg["model_defaults"].get("use_atmos_covariates", True))
    allow_tiny_relax = tier == "tiny"

    if model_name == "climatology":
        return ClimatologyBaseline(quantiles=quantiles)
    if model_name == "naive_persistence":
        return NaivePersistenceBaseline(quantiles=quantiles)
    if model_name == "damped_persistence":
        return DampedPersistenceBaseline(quantiles=quantiles, seed=seed)
    if model_name == "det_raw_seas5":
        return DeterministicRawSEAS5Baseline(quantiles=quantiles)
    if model_name == "raw_seas5":
        return RawSEAS5Baseline(quantiles=quantiles)
    if model_name == "qdm_only":
        return QDMOnlyBaseline(quantiles=quantiles)
    if model_name == "gam_no_enso":
        return LightweightQuantileGAM(enso_mode="none", quantiles=quantiles, seed=seed, include_atmos_covariates=use_atmos)
    if model_name == "gam_nino34":
        return LightweightQuantileGAM(enso_mode="canonical_nino34", quantiles=quantiles, seed=seed, include_atmos_covariates=use_atmos)
    if model_name == "gam_pc1":
        return LightweightQuantileGAM(enso_mode="canonical_pc1", quantiles=quantiles, seed=seed, include_atmos_covariates=use_atmos)
    if model_name == "gam_ep_cp":
        return LightweightQuantileGAM(enso_mode="ep_cp", quantiles=quantiles, seed=seed, include_atmos_covariates=use_atmos)

    lgbm_modes = {
        "lgbm_no_enso": "none",
        "lgbm_nino34": "canonical_nino34",
        "lgbm_pc1": "canonical_pc1",
        "lgbm_ep_cp": "ep_cp",
    }
    if model_name in lgbm_modes:
        return QuantileLightGBMModel(
            enso_mode=lgbm_modes[model_name],
            quantiles=quantiles,
            max_depth=int(lgbm_cfg["max_depth"]),
            num_leaves=int(lgbm_cfg["num_leaves"]),
            min_child_samples=int(lgbm_cfg["min_child_samples"]),
            colsample_bytree=float(lgbm_cfg["colsample_bytree"]),
            subsample=float(lgbm_cfg["subsample"]),
            learning_rate=float(lgbm_cfg["learning_rate"]),
            n_estimators=int(lgbm_cfg["n_estimators"]),
            seed=seed,
            allow_tiny_tier_relaxation=allow_tiny_relax,
            include_atmos_covariates=use_atmos,
        )

    raise ValueError(f"Unknown model_name {model_name!r}; expected one of {VALID_MODEL_NAMES}")


def _generate_causal_walk_forward_quantiles(
    panel_df: pd.DataFrame,
    target_issue_dates: Sequence[pd.Timestamp],
    model_name: str,
    cfg: Dict[str, Any],
    seed: int,
    tier: str,
    refit_freq: str = "yearly",
    checkpoint_dir: Optional[Path] = None,
    resume: bool = True,
) -> pd.DataFrame:
    """Run expanding-window causal walk-forward quantile predictions with optional resume-safe checkpoints."""
    set_all_seeds(seed)
    df = panel_df.copy()
    df["issue_date"] = pd.to_datetime(df["issue_date"]).dt.normalize()
    sorted_dates = sorted({pd.Timestamp(d).normalize() for d in target_issue_dates})

    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Group target issue dates by refit block (yearly = fast Colab <10min; monthly = strictest per-month refit)
    blocks: List[Tuple[str, List[pd.Timestamp]]] = []
    if refit_freq == "monthly":
        for d in sorted_dates:
            blocks.append((d.strftime("%Y_%m"), [d]))
    else:
        by_year: Dict[int, List[pd.Timestamp]] = {}
        for d in sorted_dates:
            by_year.setdefault(int(d.year), []).append(d)
        for yr in sorted(by_year.keys()):
            blocks.append((f"year_{yr}", by_year[yr]))

    pred_frames: List[pd.DataFrame] = []
    for block_key, block_dates in blocks:
        ckpt_file = checkpoint_dir / f"wf_{block_key}.parquet" if checkpoint_dir is not None else None
        if resume and ckpt_file is not None and ckpt_file.exists():
            pred_frames.append(pd.read_parquet(ckpt_file))
            continue

        # Enforce exact Julian purge strictly before the EARLIEST issue date in this block (`t_i + 7*h < block_start`)
        block_start = block_dates[0]
        settled_mask = is_causally_settled_mask(
            past_issue_dates=df["issue_date"],
            past_lead_weeks=df["lead_weeks"],
            current_issue_date=block_start,
        )
        train_sub = df.loc[settled_mask].dropna(subset=["delta_dhw_future"])
        eval_sub = df[df["issue_date"].isin(block_dates)].copy().reset_index(drop=True)
        if eval_sub.empty:
            continue

        if train_sub.empty:
            # Earliest cold-start fallback for non-ML or tiny burn-in
            model = build_model_instance(model_name, cfg=cfg, seed=seed, tier=tier)
            if model_name in ("det_raw_seas5", "raw_seas5", "qdm_only", "naive_persistence"):
                bundle = model.predict(eval_sub)
            else:
                continue
        else:
            model = build_model_instance(model_name, cfg=cfg, seed=seed, tier=tier)
            model.fit(train_sub)
            bundle = model.predict(eval_sub)

        q_df = bundle.to_dataframe(prefix="pred")
        block_out = pd.concat([eval_sub, q_df], axis=1)
        if ckpt_file is not None:
            block_out.to_parquet(ckpt_file, compression="snappy", index=False)
        pred_frames.append(block_out)

    if not pred_frames:
        return pd.DataFrame()
    return pd.concat(pred_frames, ignore_index=True).sort_values(["issue_date", "cluster_code", "lead_weeks"]).reset_index(drop=True)


def run_walk_forward_single_seed(
    cfg: Dict[str, Any],
    config_path: Path,
    model_name: str,
    tier: str,
    seed: int,
    prob_calibrator_method: str = "beta",
    nexcp_rho: Optional[float] = None,
    refit_freq: str = "yearly",
    resume: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run complete Expanding-Window Walk-Forward (Pillar 2 + Pillar 3a NexCP + Pillar 3b Prob Calibration)."""
    set_all_seeds(seed)
    proc_dir = resolve_project_path(cfg["paths"]["processed_dir"])
    splits_path = resolve_project_path(cfg["paths"]["splits_file"])
    ckpt_root = resolve_project_path(cfg["paths"]["checkpoints_dir"])
    summary_csv = resolve_project_path(cfg["paths"]["results_summary_csv"])

    panel_df = pd.read_parquet(proc_dir / "causal_panel_scs.parquet")
    panel_df["issue_date"] = pd.to_datetime(panel_df["issue_date"]).dt.normalize()
    splits_dict = json.loads(splits_path.read_text(encoding="utf-8"))

    nexcp_cfg = cfg["model_defaults"]["nexcp"]
    target_cov = float(nexcp_cfg["target_coverage"])
    rho_val = (
        float(nexcp_rho)
        if nexcp_rho is not None
        else default_a_priori_rho(float(nexcp_cfg["half_life_warm_seasons"]))
    )
    quantiles = tuple(float(q) for q in cfg["model_defaults"]["quantile_grid"])
    b_thresh = (
        float(cfg["temporal_protocol"]["bleaching_thresholds_dhw"][0]),
        float(cfg["temporal_protocol"]["bleaching_thresholds_dhw"][1]),
    )

    run_id = f"wf_{model_name}_{tier}_pcal-{prob_calibrator_method}_rho-{rho_val:.4f}_s{seed}"
    run_ckpt_dir = ckpt_root / run_id
    run_ckpt_dir.mkdir(parents=True, exist_ok=True)
    snapshot_config_with_checkpoint(config_path=config_path, checkpoint_dir=run_ckpt_dir, run_id=run_id)

    # Select OOF calibration buffer dates & evaluation target dates per tier (DATA_RULES.md Section 2)
    if tier == "tiny":
        all_tiny = [pd.Timestamp(d).normalize() for d in splits_dict["tiny_sample"]["issue_dates"]]
        mid = max(3, len(all_tiny) // 2)
        oof_dates = all_tiny[:mid]
        eval_dates = all_tiny[mid:]
        tier_panel = panel_df[panel_df["issue_date"].isin(all_tiny)].copy()
    elif tier == "dev":
        # Strictly inside <= 2004 (Peer-Review M4)
        dev_max_yr = int(splits_dict["dev_subset"]["max_year_enforced"])
        tier_panel = panel_df[panel_df["issue_date"].dt.year <= dev_max_yr].copy()
        oof_dates = [pd.Timestamp(d).normalize() for d in splits_dict["dev_subset"]["inner_train_issue_dates"]]
        eval_dates = [pd.Timestamp(d).normalize() for d in splits_dict["dev_subset"]["inner_val_issue_dates"]]
    else:
        tier_panel = panel_df.copy()
        oof_dates = [pd.Timestamp(d).normalize() for d in splits_dict["oof_calibration_buffer_issue_dates"]]
        eval_dates = [pd.Timestamp(d).normalize() for d in splits_dict["walk_forward_test_issue_dates"]]

    # 1. Generate strictly causal OOF calibration buffer + out-of-sample walk-forward quantile predictions
    combined_target_dates = sorted({*oof_dates, *eval_dates})
    all_q_preds = _generate_causal_walk_forward_quantiles(
        panel_df=tier_panel,
        target_issue_dates=combined_target_dates,
        model_name=model_name,
        cfg=cfg,
        seed=seed,
        tier=tier,
        refit_freq=refit_freq,
        checkpoint_dir=run_ckpt_dir,
        resume=resume,
    )
    if all_q_preds.empty:
        raise RuntimeError(f"Walk-forward produced 0 prediction rows for {run_id}.")

    # 2. Apply Pillar 3a (Warm-Season Mondrian NexCP) & Pillar 3b (BleachingProbabilityCalibrator) step-by-step
    nexcp_engine = WarmSeasonMondrianNexCP(target_coverage=target_cov, rho=rho_val, seed=seed)
    static_cp_engine = WarmSeasonMondrianNexCP(target_coverage=target_cov, rho=1.0, seed=seed)
    prob_cal_engine = BleachingProbabilityCalibrator(
        method=prob_calibrator_method,
        thresholds=b_thresh,
        quantiles=quantiles,
        seed=seed,
    )

    eval_parts: List[pd.DataFrame] = []
    for t_issue in sorted(eval_dates):
        eval_slice = all_q_preds[all_q_preds["issue_date"] == t_issue].copy().reset_index(drop=True)
        if eval_slice.empty:
            continue

        nexcp_res = nexcp_engine.predict_intervals_at_issue(all_q_preds, eval_slice, current_issue_date=t_issue)
        static_res = static_cp_engine.predict_intervals_at_issue(all_q_preds, eval_slice, current_issue_date=t_issue)
        prob_res = prob_cal_engine.fit_predict_at_issue(all_q_preds, eval_slice, current_issue_date=t_issue)

        eval_slice["nexcp_lower_delta"] = nexcp_res.lower_delta
        eval_slice["nexcp_upper_delta"] = nexcp_res.upper_delta
        eval_slice["nexcp_lower_dhw"] = nexcp_res.lower_dhw
        eval_slice["nexcp_upper_dhw"] = nexcp_res.upper_dhw
        eval_slice["nexcp_margin"] = nexcp_res.q_margin
        eval_slice["nexcp_n_eff"] = nexcp_res.n_eff

        eval_slice["static_cp_lower_dhw"] = static_res.lower_dhw
        eval_slice["static_cp_upper_dhw"] = static_res.upper_dhw

        eval_slice["prob_raw_ge4"] = prob_res.raw_score_ge4
        eval_slice["prob_raw_ge8"] = prob_res.raw_score_ge8
        eval_slice["prob_cal_ge4"] = prob_res.prob_ge4
        eval_slice["prob_cal_ge8"] = prob_res.prob_ge8
        eval_parts.append(eval_slice)

    eval_out = pd.concat(eval_parts, ignore_index=True)
    eval_out_path = run_ckpt_dir / f"{run_id}_predictions.parquet"
    eval_out.to_parquet(eval_out_path, compression="snappy", index=False)

    # 3. Compute Primary & Secondary evaluation metrics
    sec_metrics = evaluate_secondary_outcomes(eval_out, quantiles=quantiles, thresholds=b_thresh)
    nexcp_metrics = evaluate_nexcp_intervals(
        y_true_dhw=eval_out["dhw_target"].to_numpy(dtype=np.float64),
        lower_dhw=eval_out["nexcp_lower_dhw"].to_numpy(dtype=np.float64),
        upper_dhw=eval_out["nexcp_upper_dhw"].to_numpy(dtype=np.float64),
        is_warm_season=eval_out["is_warm_season"].to_numpy(dtype=bool),
        target_coverage=target_cov,
    )
    static_metrics = evaluate_nexcp_intervals(
        y_true_dhw=eval_out["dhw_target"].to_numpy(dtype=np.float64),
        lower_dhw=eval_out["static_cp_lower_dhw"].to_numpy(dtype=np.float64),
        upper_dhw=eval_out["static_cp_upper_dhw"].to_numpy(dtype=np.float64),
        is_warm_season=eval_out["is_warm_season"].to_numpy(dtype=bool),
        target_coverage=target_cov,
    )

    summary_record: Dict[str, Any] = {
        "run_id": run_id,
        "model_name": model_name,
        "tier": tier,
        "seed": int(seed),
        "prob_calibrator": prob_calibrator_method,
        "nexcp_rho": rho_val,
        "predictions_path": str(eval_out_path),
        **sec_metrics,
        "nexcp_coverage_warm": nexcp_metrics["coverage_warm"],
        "nexcp_abs_cov_err_warm": nexcp_metrics["abs_coverage_error_warm"],
        "nexcp_winkler_warm": nexcp_metrics["winkler_score_warm"],
        "static_cp_coverage_warm": static_metrics["coverage_warm"],
        "static_cp_winkler_warm": static_metrics["winkler_score_warm"],
    }

    val_m = sec_metrics["warm_crps_delta_dhw"] if tier in ("tiny", "dev") else ""
    test_m = sec_metrics["warm_crps_delta_dhw"] if tier == "full" else ""
    log_experiment_run(
        csv_path=summary_csv,
        run_id=run_id,
        dataset_tier=tier,
        seed=seed,
        config_or_changes=f"model={model_name}; pcal={prob_calibrator_method}; rho={rho_val:.4f}; refit={refit_freq}",
        val_metric=val_m,
        test_metric=test_m,
        checkpoint_path=str(eval_out_path),
        notes=(
            f"Winkler90={nexcp_metrics['winkler_score_warm']:.4f}; "
            f"CovWarm={nexcp_metrics['coverage_warm']:.3f}; "
            f"PR_AUC_ge4={sec_metrics.get('pr_auc_ge4', np.nan):.3f}; "
            f"BSS_ge4={sec_metrics.get('bss_ge4', np.nan):.3f}"
        ),
    )
    return eval_out, summary_record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Expanding-Window Walk-Forward across tiny/dev/full tiers.")
    parser.add_argument("--config", type=str, default=None, help="Path to configs/scs_domain.yaml")
    parser.add_argument("--model", type=str, choices=list(VALID_MODEL_NAMES), default="lgbm_ep_cp")
    parser.add_argument("--tier", type=str, choices=["tiny", "dev", "full"], default="dev")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Explicit list of seeds")
    parser.add_argument(
        "--all-seeds",
        action="store_true",
        help="Run all 5 locked seeds [42, 100, 2026, 777, 999] and append Mean +- Std to results/ablation.csv",
    )
    parser.add_argument("--prob-calibrator", type=str, choices=["platt", "beta", "venn_abers"], default="beta")
    parser.add_argument("--nexcp-rho", type=float, default=None, help="Override a priori NexCP decay rho")
    parser.add_argument("--refit-freq", type=str, choices=["yearly", "monthly"], default="yearly")
    parser.add_argument("--no-resume", action="store_true", help="Recompute folds even if checkpoint exists")
    parser.add_argument("--processed-dir", type=str, default=None, help="Override processed data directory (e.g. Drive)")
    parser.add_argument("--splits-file", type=str, default=None, help="Override splits/splits.json path")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Override checkpoints directory (e.g. Drive)")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    cfg_path = Path(args.config) if args.config else DEFAULT_CONFIG_PATH
    cfg = load_domain_config(cfg_path)
    if args.processed_dir:
        cfg["paths"]["processed_dir"] = args.processed_dir
    if args.splits_file:
        cfg["paths"]["splits_file"] = args.splits_file
    if args.checkpoint_dir:
        cfg["paths"]["checkpoints_dir"] = args.checkpoint_dir

    if args.all_seeds:
        seeds = [int(s) for s in cfg["project"]["multi_seeds"]]
    elif args.seeds:
        seeds = [int(s) for s in args.seeds]
    else:
        seeds = [int(cfg["project"]["default_seed"])]

    seed_records: List[Dict[str, Any]] = []
    for s in seeds:
        _, rec = run_walk_forward_single_seed(
            cfg=cfg,
            config_path=cfg_path,
            model_name=args.model,
            tier=args.tier,
            seed=s,
            prob_calibrator_method=args.prob_calibrator,
            nexcp_rho=args.nexcp_rho,
            refit_freq=args.refit_freq,
            resume=not bool(args.no_resume),
        )
        seed_records.append(rec)

    per_seed_df = pd.DataFrame(seed_records)
    agg_metrics = [
        "warm_crps_delta_dhw",
        "warm_crps_total_dhw",
        "nexcp_winkler_warm",
        "nexcp_coverage_warm",
        "nexcp_abs_cov_err_warm",
        "pr_auc_ge4",
        "bss_ge4",
        "ece_ge4",
        "pr_auc_ge8",
        "bss_ge8",
    ]
    available_agg = [m for m in agg_metrics if m in per_seed_df.columns]
    agg_df = aggregate_multiseed_mean_std(
        per_seed_df=per_seed_df,
        group_cols=["model_name", "tier", "prob_calibrator"],
        metric_cols=available_agg,
    )

    ablation_csv = resolve_project_path(cfg["paths"]["ablation_csv"])
    ablation_csv.parent.mkdir(parents=True, exist_ok=True)
    if ablation_csv.exists() and ablation_csv.stat().st_size > 0:
        prev = pd.read_csv(ablation_csv)
        combined = pd.concat([prev, agg_df], ignore_index=True)
    else:
        combined = agg_df
    combined.to_csv(ablation_csv, index=False)
    LOGGER.info("Saved %d-seed Mean +- Std summary -> %s", len(seeds), ablation_csv)
    print(agg_df.to_string(index=False))


if __name__ == "__main__":
    main()
