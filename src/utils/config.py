"""Configuration loader, project root resolution, and Colab archive staging helpers."""

from __future__ import annotations

import shutil
import tarfile
import zipfile
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "scs_domain.yaml"


def load_domain_config(config_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Load the locked SCS domain configuration YAML."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected mapping in config {path}, got {type(cfg).__name__}")
    return cfg


def resolve_project_path(rel_or_abs: Union[str, Path], base_dir: Optional[Path] = None) -> Path:
    """Resolve a relative config path against the coral_bleaching_scs root."""
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    root = base_dir if base_dir is not None else PROJECT_ROOT
    return (root / p).resolve()


def stage_archive_to_local_cache(
    archive_path: Union[str, Path],
    local_cache_dir: Union[str, Path] = "/content/local_cache",
    extract: bool = True,
) -> Path:
    """Copy a .tar.gz or .zip archive from Google Drive to local scratch before extracting.

    Follows DATA_RULES.md Section 1 to avoid Google Drive small-file I/O bottlenecks on Colab.
    """
    src = Path(archive_path)
    if not src.exists():
        raise FileNotFoundError(f"Archive not found: {src}")

    cache_dir = Path(local_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    staged_archive = cache_dir / src.name
    if src.resolve() != staged_archive.resolve():
        shutil.copy2(src, staged_archive)

    if not extract:
        return staged_archive

    stem = src.name
    for suffix in (".tar.gz", ".tgz", ".zip", ".tar"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    extract_dir = cache_dir / stem
    extract_dir.mkdir(parents=True, exist_ok=True)

    if tarfile.is_tarfile(staged_archive):
        with tarfile.open(staged_archive, "r:*") as tf:
            tf.extractall(path=extract_dir)
    elif zipfile.is_zipfile(staged_archive):
        with zipfile.ZipFile(staged_archive, "r") as zf:
            zf.extractall(path=extract_dir)
    else:
        raise ValueError(f"Unsupported archive format: {staged_archive}")

    return extract_dir
