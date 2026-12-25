"""Experiment logging and resume-safe checkpoint config snapshotting (DATA_RULES.md Sections 4-6)."""

from __future__ import annotations

import csv
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Union

SUMMARY_COLUMNS = [
    "run_id",
    "date",
    "dataset_tier",
    "seed",
    "config_or_changes",
    "val_metric",
    "test_metric",
    "checkpoint_path",
    "notes",
]

VALID_TIERS = {"tiny", "dev", "full"}


def log_experiment_run(
    csv_path: Union[str, Path],
    run_id: str,
    dataset_tier: str,
    seed: int,
    config_or_changes: str,
    val_metric: Union[str, float],
    test_metric: Union[str, float] = "",
    checkpoint_path: str = "",
    notes: str = "",
) -> None:
    """Append a structured run record to results/results_summary.csv."""
    if dataset_tier not in VALID_TIERS:
        raise ValueError(f"dataset_tier must be one of {sorted(VALID_TIERS)}, got {dataset_tier!r}")

    target = Path(csv_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    write_header = not target.exists() or target.stat().st_size == 0

    row = {
        "run_id": run_id,
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_tier": dataset_tier,
        "seed": int(seed),
        "config_or_changes": config_or_changes,
        "val_metric": f"{val_metric:.6f}" if isinstance(val_metric, float) else str(val_metric),
        "test_metric": f"{test_metric:.6f}" if isinstance(test_metric, float) else str(test_metric),
        "checkpoint_path": checkpoint_path,
        "notes": notes,
    }

    with target.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def snapshot_config_with_checkpoint(
    config_path: Union[str, Path],
    checkpoint_dir: Union[str, Path],
    run_id: Optional[str] = None,
) -> Path:
    """Copy the exact YAML/JSON config alongside a saved checkpoint (DATA_RULES.md Section 6)."""
    src = Path(config_path)
    dst_dir = Path(checkpoint_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{run_id}_" if run_id else ""
    dst = dst_dir / f"{prefix}{src.name}"
    shutil.copy2(src, dst)
    return dst
