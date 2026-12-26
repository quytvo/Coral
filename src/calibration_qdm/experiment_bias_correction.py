"""Step-by-step CLI Experiment Runner for Pillar 1 Bias-Correction Ablation.

Compares bias-correction methods one run at a time via CLI flags so Technical Lead (Người A)
can inspect, tune, and track every individual run cleanly:
    1. `raw`           : Uncalibrated 25-member SEAS5 baseline (no bias correction)
    2. `mva`           : Simple Mean-Variance Adjustment (linear location-scale shift only)
    3. `stationary_qm` : Stationary Quantile Mapping (`Delta = 0`, no trend preservation)
    4. `standard_qdm`  : Standard Offline QDM (Cannon et al., 2015: symmetric window, no lead-window
                         stratification, clamped empirical tails — non-causal reference benchmark)
    5. `causal_qdm`    : Proposed Member-wise Causal Online QDM (12-year trailing causal window,
                         `+-15d` lead stratification, invertible exponential tail extrapolation)

Each single run:
- Locks deterministic seed via `set_all_seeds(seed)` (DATA_RULES.md Section 6).
- Enforces 3-tier Sample-First selection (`--tier {tiny, dev, full}`) using locked `splits/splits.json`.
- Saves its own forecast parquet + JSON metrics report under `data/processed/pillar1_runs/` without
  overwriting other methods.
- Logs automatically to `results/results_summary.csv` via `log_experiment_run`.
- Supports `--compare-only` to print and export a unified comparison table across all completed runs
  into `results/pillar1_bias_correction_comparison.csv`.

Example usage (one method per command):
    python -m src.calibration_qdm.experiment_bias_correction --method raw --tier dev --seed 42
    python -m src.calibration_qdm.experiment_bias_correction --method mva --tier dev --seed 42
    python -m src.calibration_qdm.experiment_bias_correction --method stationary_qm --tier dev --seed 42
    python -m src.calibration_qdm.experiment_bias_correction --method standard_qdm --tier dev --seed 42
    python -m src.calibration_qdm.experiment_bias_correction --method causal_qdm --trailing-years 12 --lead-half-window 15 --tier dev --seed 42
    python -m src.calibration_qdm.experiment_bias_correction --compare-only --tier dev
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.calibration_qdm.memberwise_qdm import (
    LEAD_HALF_WINDOW_DAYS,
    compute_qdm_panel_features,
)
from src.models.baselines import (
    DEFAULT_QUANTILE_GRID,
    _ensemble_moments_to_quantiles,
    postprocess_delta_and_reconstruct_total,
)
from src.models.quantile_lgbm import compute_quantile_pinball_crps
from src.utils.config import DEFAULT_CONFIG_PATH, load_domain_config, resolve_project_path
from src.utils.experiment_logger import log_experiment_run, snapshot_config_with_checkpoint
from src.utils.seed import set_all_seeds

LOGGER = logging.getLogger(__name__)

VALID_METHODS = ("raw", "mva", "stationary_qm", "standard_qdm", "causal_qdm")
METHOD_PREFIX = {
    "raw": "raw_seas5",
    "mva": "mva",
    "stationary_qm": "qm",
    "standard_qdm": "std_qdm",
    "causal_qdm": "qdm",
}
METHOD_CAUSALITY_TAG = {
    "raw": "causal_uncalibrated",
    "mva": "causal_linear",
    "stationary_qm": "causal_stationary",
    "standard_qdm": "non_causal_offline_reference",
    "causal_qdm": "causal_online_proposed",
}


def resolve_tier_issue_dates(splits_dict: Dict[str, Any], tier: str) -> Tuple[List[pd.Timestamp], str]:
    """Select evaluation issue dates strictly according to locked `splits/splits.json`."""
    if tier == "tiny":
        dates = [pd.Timestamp(d).normalize() for d in splits_dict["tiny_sample"]["issue_dates"]]
        return dates, "tiny_sample (3% debug)"
    if tier == "dev":
        dates = [pd.Timestamp(d).normalize() for d in splits_dict["dev_subset"]["issue_dates"]]
        return dates, "dev_subset (<= 2004 screening)"
    if tier == "full":
        dates = [pd.Timestamp(d).normalize() for d in splits_dict["walk_forward_test_issue_dates"]]
        return dates, "walk_forward_test (2010-2025 full)"
    raise ValueError(f"Unknown tier {tier!r}; expected one of ('tiny', 'dev', 'full').")


def evaluate_bias_correction_predictions(
    merged_df: pd.DataFrame,
    prefix: str,
    quantiles: Tuple[float, ...] = DEFAULT_QUANTILE_GRID,
) -> Dict[str, Any]:
    """Compute warm-season CRPS, MAE, RMSE, Bias on `Delta_DHW_future` & total `DHW` per horizon."""
    valid = merged_df.dropna(subset=["delta_dhw_future", "dhw_target", f"{prefix}_delta_dhw_mean"]).copy()
    if valid.empty:
        raise ValueError(f"No valid matched rows found for prefix {prefix!r}.")

    warm = valid[valid["is_warm_season"].astype(bool)]
    eval_df = warm if not warm.empty else valid

    def _score_subset(sub: pd.DataFrame) -> Dict[str, float]:
        y_delta = sub["delta_dhw_future"].to_numpy(dtype=np.float64)
        y_total = sub["dhw_target"].to_numpy(dtype=np.float64)
        pred_delta_mean = sub[f"{prefix}_delta_dhw_mean"].to_numpy(dtype=np.float64)
        pred_total_mean = sub["dhw_known_future_window"].to_numpy(dtype=np.float64) + pred_delta_mean

        raw_q = _ensemble_moments_to_quantiles(
            mean_vec=pred_delta_mean,
            q50_vec=sub[f"{prefix}_delta_dhw_q50"].to_numpy(dtype=np.float64),
            q90_vec=sub[f"{prefix}_delta_dhw_q90"].to_numpy(dtype=np.float64),
            spread_vec=sub[f"{prefix}_delta_dhw_spread"].to_numpy(dtype=np.float64),
            quantiles=quantiles,
        )
        bundle = postprocess_delta_and_reconstruct_total(
            raw_delta_quantiles=raw_q,
            dhw_known=sub["dhw_known_future_window"].to_numpy(dtype=np.float64),
            quantiles=quantiles,
        )

        crps_delta = compute_quantile_pinball_crps(y_delta, bundle.delta_dhw_quantiles, quantiles=quantiles)
        crps_total = compute_quantile_pinball_crps(y_total, bundle.total_dhw_quantiles, quantiles=quantiles)
        mae_delta = float(np.mean(np.abs(pred_delta_mean - y_delta)))
        rmse_delta = float(np.sqrt(np.mean((pred_delta_mean - y_delta) ** 2)))
        bias_delta = float(np.mean(pred_delta_mean - y_delta))
        sst_delta_mean = (
            float(sub["qdm_sst_delta_mean"].mean()) if "qdm_sst_delta_mean" in sub.columns else 0.0
        )

        return {
            "n_samples": int(len(sub)),
            "warm_crps_delta_dhw": crps_delta,
            "warm_crps_total_dhw": crps_total,
            "warm_mae_delta_dhw": mae_delta,
            "warm_rmse_delta_dhw": rmse_delta,
            "warm_bias_delta_dhw": bias_delta,
            "mean_sst_trend_delta_c": sst_delta_mean,
        }

    overall = _score_subset(eval_df)
    per_lead: Dict[str, Dict[str, float]] = {}
    for h, grp in eval_df.groupby("lead_weeks"):
        per_lead[f"{int(h)}w"] = _score_subset(grp)

    return {"overall_warm": overall, "per_lead_warm": per_lead}


def run_single_method_experiment(
    cfg: Dict[str, Any],
    config_path: Path,
    method: str,
    tier: str,
    seed: int,
    trailing_years: int,
    lead_half_window: int,
    use_tail_extrapolation: bool,
    tag: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute exactly ONE Pillar 1 bias-correction method, save artifacts, and append to results_summary.csv."""
    if method not in VALID_METHODS:
        raise ValueError(f"method must be one of {VALID_METHODS}, got {method!r}")

    set_all_seeds(seed)
    raw_dir = resolve_project_path(cfg["paths"]["raw_dir"])
    proc_dir = resolve_project_path(cfg["paths"]["processed_dir"])
    splits_path = resolve_project_path(cfg["paths"]["splits_file"])
    summary_csv = resolve_project_path(cfg["paths"]["results_summary_csv"])
    runs_dir = proc_dir / "pillar1_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    panel_df = pd.read_parquet(proc_dir / "causal_panel_scs.parquet")
    panel_df["issue_date"] = pd.to_datetime(panel_df["issue_date"]).dt.normalize()
    panel_df["nominal_init_date"] = pd.to_datetime(panel_df["nominal_init_date"]).dt.normalize()

    splits_dict = json.loads(splits_path.read_text(encoding="utf-8"))
    target_dates, tier_desc = resolve_tier_issue_dates(splits_dict, tier=tier)
    eval_panel = panel_df[panel_df["issue_date"].isin(target_dates)].copy()

    prefix = METHOD_PREFIX[method]
    if method == "raw":
        merged_eval = eval_panel.copy()
        merged_eval["qdm_sst_delta_mean"] = 0.0
    else:
        crw_df = pd.read_parquet(raw_dir / "crw_clusters_daily.parquet")
        seas5_df = pd.read_parquet(proc_dir / "seas5_clusters_member_daily.parquet")
        cal_df = compute_qdm_panel_features(
            cfg=cfg,
            crw_clusters_df=crw_df,
            seas5_daily_df=seas5_df,
            panel_df=panel_df,
            target_issue_dates=target_dates,
            method=method,
            include_stationary_qm_benchmark=False,
            trailing_window_years=trailing_years,
            lead_half_window_days=lead_half_window,
            use_tail_extrapolation=use_tail_extrapolation,
        )
        key_cols = ["cluster_id", "nominal_init_date", "issue_date", "lead_weeks"]
        overlap = [c for c in cal_df.columns if c in eval_panel.columns and c not in key_cols]
        merged_eval = eval_panel.drop(columns=overlap).merge(cal_df, on=key_cols, how="left")

    metrics = evaluate_bias_correction_predictions(merged_eval, prefix=prefix)
    overall = metrics["overall_warm"]

    suffix = f"_{tag}" if tag else ""
    run_id = (
        f"p1_{method}_{tier}_w{trailing_years}_lh{lead_half_window}"
        f"{'_notail' if not use_tail_extrapolation else ''}_s{seed}{suffix}"
    )
    out_parquet = runs_dir / f"{run_id}.parquet"
    out_json = runs_dir / f"{run_id}.json"

    merged_eval.to_parquet(out_parquet, compression="snappy", index=False)
    snapshot_config_with_checkpoint(config_path=config_path, checkpoint_dir=runs_dir, run_id=run_id)

    report: Dict[str, Any] = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "method": method,
        "causality_class": METHOD_CAUSALITY_TAG[method],
        "tier": tier,
        "tier_description": tier_desc,
        "seed": int(seed),
        "trailing_window_years": int(trailing_years),
        "lead_half_window_days": int(lead_half_window),
        "use_tail_extrapolation": bool(use_tail_extrapolation),
        "output_parquet": str(out_parquet),
        "metrics": metrics,
    }
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Automatically append to results/results_summary.csv (DATA_RULES.md Section 5)
    val_crps = overall["warm_crps_delta_dhw"] if tier in ("tiny", "dev") else ""
    test_crps = overall["warm_crps_delta_dhw"] if tier == "full" else ""
    cfg_desc = (
        f"pillar1_method={method}; trailing_y={trailing_years}; "
        f"lead_hw={lead_half_window}; tail_extrap={use_tail_extrapolation}"
    )
    notes = (
        f"causality={METHOD_CAUSALITY_TAG[method]}; "
        f"MAE={overall['warm_mae_delta_dhw']:.4f}; "
        f"RMSE={overall['warm_rmse_delta_dhw']:.4f}; "
        f"Bias={overall['warm_bias_delta_dhw']:+.4f}; "
        f"DeltaSST={overall['mean_sst_trend_delta_c']:+.4f}C"
    )
    log_experiment_run(
        csv_path=summary_csv,
        run_id=run_id,
        dataset_tier=tier,
        seed=seed,
        config_or_changes=cfg_desc,
        val_metric=val_crps,
        test_metric=test_crps,
        checkpoint_path=str(out_parquet),
        notes=notes,
    )
    return report


def build_comparison_table(
    cfg: Dict[str, Any],
    tier_filter: Optional[str] = None,
) -> pd.DataFrame:
    """Aggregate all completed single-method Pillar 1 JSON reports into one comparison CSV."""
    proc_dir = resolve_project_path(cfg["paths"]["processed_dir"])
    runs_dir = proc_dir / "pillar1_runs"
    results_dir = resolve_project_path(cfg["paths"]["results_summary_csv"]).parent
    out_csv = results_dir / "pillar1_bias_correction_comparison.csv"

    rows: List[Dict[str, Any]] = []
    if runs_dir.exists():
        for jf in sorted(runs_dir.glob("p1_*.json")):
            rep = json.loads(jf.read_text(encoding="utf-8"))
            if tier_filter and rep.get("tier") != tier_filter:
                continue
            ov = rep["metrics"]["overall_warm"]
            pl = rep["metrics"]["per_lead_warm"]
            rows.append(
                {
                    "run_id": rep["run_id"],
                    "method": rep["method"],
                    "causality_class": rep["causality_class"],
                    "tier": rep["tier"],
                    "seed": rep["seed"],
                    "trailing_y": rep["trailing_window_years"],
                    "lead_hw": rep["lead_half_window_days"],
                    "tail_extrap": rep["use_tail_extrapolation"],
                    "n_warm": ov["n_samples"],
                    "crps_delta_all": ov["warm_crps_delta_dhw"],
                    "crps_delta_4w": pl.get("4w", {}).get("warm_crps_delta_dhw", np.nan),
                    "crps_delta_8w": pl.get("8w", {}).get("warm_crps_delta_dhw", np.nan),
                    "crps_delta_12w": pl.get("12w", {}).get("warm_crps_delta_dhw", np.nan),
                    "mae_delta": ov["warm_mae_delta_dhw"],
                    "rmse_delta": ov["warm_rmse_delta_dhw"],
                    "bias_delta": ov["warm_bias_delta_dhw"],
                    "mean_sst_delta_c": ov["mean_sst_trend_delta_c"],
                }
            )

    comp_df = pd.DataFrame(rows)
    if not comp_df.empty:
        comp_df = comp_df.sort_values(["tier", "crps_delta_all"]).reset_index(drop=True)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        comp_df.to_csv(out_csv, index=False)
    return comp_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ONE Pillar 1 bias-correction method at a time (MVA / Stationary-QM / Standard-QDM / Causal-Online-QDM)."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to configs/scs_domain.yaml")
    parser.add_argument(
        "--method",
        type=str,
        choices=list(VALID_METHODS),
        default=None,
        help="Single bias-correction method to execute in this command",
    )
    parser.add_argument(
        "--tier",
        type=str,
        choices=["tiny", "dev", "full"],
        default="dev",
        help="Dataset tier from splits/splits.json (Sample-First: tiny -> dev -> full)",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed (default 42 from config)")
    parser.add_argument(
        "--trailing-years",
        type=int,
        default=None,
        help="Trailing projection window W in years (default 12 for Causal Online QDM)",
    )
    parser.add_argument(
        "--lead-half-window",
        type=int,
        default=LEAD_HALF_WINDOW_DAYS,
        help="Lead-time stratification half-window in days (default +-15 days)",
    )
    parser.add_argument(
        "--no-tail-extrap",
        action="store_true",
        help="Disable semi-parametric exponential tail extrapolation for ablation",
    )
    parser.add_argument("--tag", type=str, default=None, help="Optional custom suffix for run_id")
    parser.add_argument("--raw-dir", type=str, default=None, help="Override raw data directory (e.g. Google Drive)")
    parser.add_argument("--processed-dir", type=str, default=None, help="Override processed data directory")
    parser.add_argument("--splits-file", type=str, default=None, help="Override splits/splits.json path")
    parser.add_argument(
        "--compare-only",
        action="store_true",
        help="Do not run a new model; summarize and export comparison table of completed runs",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    cfg_path = Path(args.config) if args.config else DEFAULT_CONFIG_PATH
    cfg = load_domain_config(cfg_path)
    if args.raw_dir:
        cfg["paths"]["raw_dir"] = args.raw_dir
    if args.processed_dir:
        cfg["paths"]["processed_dir"] = args.processed_dir
    if args.splits_file:
        cfg["paths"]["splits_file"] = args.splits_file

    if args.compare_only:
        comp_df = build_comparison_table(cfg=cfg, tier_filter=args.tier)
        if comp_df.empty:
            LOGGER.info("No completed Pillar 1 runs found for tier=%s yet.", args.tier)
        else:
            print(comp_df.to_string(index=False))
        return

    if not args.method:
        raise ValueError("Please specify --method {raw,mva,stationary_qm,standard_qdm,causal_qdm} or --compare-only.")

    seed = int(args.seed if args.seed is not None else cfg["project"]["default_seed"])
    trailing_y = int(
        args.trailing_years if args.trailing_years is not None else cfg["model_defaults"]["qdm_trailing_window_years"]
    )
    report = run_single_method_experiment(
        cfg=cfg,
        config_path=cfg_path,
        method=args.method,
        tier=args.tier,
        seed=seed,
        trailing_years=trailing_y,
        lead_half_window=int(args.lead_half_window),
        use_tail_extrapolation=not bool(args.no_tail_extrap),
        tag=args.tag,
    )
    ov = report["metrics"]["overall_warm"]
    pl = report["metrics"]["per_lead_warm"]
    print(f"\n=== Pillar 1 Run Completed: {report['run_id']} ({report['causality_class']}) ===")
    print(
        f"Warm-Season Delta_DHW -> CRPS: {ov['warm_crps_delta_dhw']:.4f} | "
        f"MAE: {ov['warm_mae_delta_dhw']:.4f} | RMSE: {ov['warm_rmse_delta_dhw']:.4f} | "
        f"Bias: {ov['warm_bias_delta_dhw']:+.4f} | Mean SST Delta: {ov['mean_sst_trend_delta_c']:+.4f} C"
    )
    for lead_key in ("4w", "8w", "12w"):
        if lead_key in pl:
            print(
                f"  Lead {lead_key}: CRPS={pl[lead_key]['warm_crps_delta_dhw']:.4f}, "
                f"MAE={pl[lead_key]['warm_mae_delta_dhw']:.4f}, "
                f"Bias={pl[lead_key]['warm_bias_delta_dhw']:+.4f}"
            )


if __name__ == "__main__":
    main()
