"""Dimens\u00f5es proprioceptivas a partir do dataset LeRobot v2.1."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from bc_policy_analysis.lerobot_dataset import (
    DatasetInfo,
    feature_dim,
    load_info,
    load_stats,
    read_first_frame,
)

# Chaves esperadas no parquet (LeRobot)
STATE_KEY = "states"
ACTION_KEY = "action"


def state_dim_from_frame(frame: dict[str, Any]) -> int:
    v = frame.get(STATE_KEY)
    return len(v) if hasattr(v, "__len__") else 0


def action_dim_from_frame(frame: dict[str, Any]) -> int:
    v = frame.get(ACTION_KEY)
    return len(v) if hasattr(v, "__len__") else 0


def dataset_dims(dataset_dir: Path) -> dict[str, int | None]:
    """Retorna dims de `states`/`action` priorizando `meta/stats.json`."""
    stats = load_stats(dataset_dir)
    info: DatasetInfo = load_info(dataset_dir)
    s = feature_dim(stats, STATE_KEY)
    a = feature_dim(stats, ACTION_KEY)
    if s is None or a is None:
        frame = read_first_frame(dataset_dir, info)
        if frame is not None:
            s = s if s is not None else state_dim_from_frame(frame)
            a = a if a is not None else action_dim_from_frame(frame)
    return {
        "state_dim": s,
        "action_dim": a,
        "fps": info.fps,
        "total_frames": info.total_frames,
        "total_episodes": info.total_episodes,
    }
