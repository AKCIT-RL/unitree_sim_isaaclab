"""Resolve caminhos relativos à raiz do repositório."""

from __future__ import annotations

import os
from pathlib import Path


def default_repo_root() -> Path:
    env = os.environ.get("UNITREE_SIM_REPO_ROOT")
    if env:
        return Path(env).resolve()
    # src/bc_policy_analysis/paths.py -> repo root
    return Path(__file__).resolve().parents[4]


def default_checkpoint(repo: Path) -> Path:
    return repo / "bc_policy(2).pth"


def default_dataset_dir(repo: Path) -> Path:
    return repo / "pick_cylinder_manipulation"
