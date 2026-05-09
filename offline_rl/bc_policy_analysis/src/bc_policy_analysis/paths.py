"""Resolve caminhos relativos à raiz do repositório (dataset LeRobot v2.1)."""

from __future__ import annotations

import os
from pathlib import Path

# Nome canônico da pasta do dataset (LeRobot v2.1).
DATASET_DIRNAME = "pick_cylinder_manipulation_psi"


def default_repo_root() -> Path:
    env = os.environ.get("UNITREE_SIM_REPO_ROOT")
    if env:
        return Path(env).resolve()
    # offline_rl/bc_policy_analysis/src/bc_policy_analysis/paths.py -> repo root
    return Path(__file__).resolve().parents[5]


def default_checkpoint(repo: Path) -> Path:
    return repo / "offline_rl" / "bc_policy(2).pth"


def default_dataset_dir(repo: Path) -> Path:
    """Pasta raiz do dataset LeRobot (contém `data/`, `meta/`, `videos/`)."""
    env = os.environ.get("UNITREE_SIM_DATASET_DIR")
    if env:
        return Path(env).resolve()
    return repo / DATASET_DIRNAME


def meta_dir(dataset_dir: Path) -> Path:
    return dataset_dir / "meta"


def data_dir(dataset_dir: Path) -> Path:
    return dataset_dir / "data"


def videos_dir(dataset_dir: Path) -> Path:
    return dataset_dir / "videos"

