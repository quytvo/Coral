"""Deterministic seed locking across random, numpy, lightgbm, and optional torch (CPU & CUDA).

Import and call `set_all_seeds(seed)` at the very top of every runnable script
in accordance with DATA_RULES.md Section 6.
"""

from __future__ import annotations

import os
import random
from typing import Any, Dict

import numpy as np


def set_all_seeds(seed: int = 42, deterministic_cuda: bool = True) -> Dict[str, Any]:
    """Fix all random seeds for reproducible runs across CPU and GPU."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    status: Dict[str, Any] = {
        "seed": int(seed),
        "torch_available": False,
        "cuda_available": False,
    }

    try:
        import torch  # type: ignore

        status["torch_available"] = True
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            status["cuda_available"] = True
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if deterministic_cuda:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

    return status


def lgbm_seed_params(seed: int = 42) -> Dict[str, Any]:
    """Return deterministic seed parameters for LightGBM estimators."""
    return {
        "random_state": int(seed),
        "feature_fraction_seed": int(seed) + 1,
        "bagging_seed": int(seed) + 2,
        "data_random_seed": int(seed) + 3,
        "deterministic": True,
    }
