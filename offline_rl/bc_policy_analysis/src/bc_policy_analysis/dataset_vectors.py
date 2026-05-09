"""Dimensões de vetores proprioceptivos a partir de um frame do data.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ORDER_KEYS = ("left_arm", "right_arm", "left_ee", "right_ee", "body")


def qpos_len(block: Any) -> int:
    if not isinstance(block, dict):
        return 0
    q = block.get("qpos")
    if isinstance(q, list):
        return len(q)
    return 0


def concat_state_lengths(fr: dict[str, Any]) -> dict[str, int]:
    st = fr.get("states") or {}
    out: dict[str, int] = {}
    for k in ORDER_KEYS:
        out[k] = qpos_len(st.get(k)) if isinstance(st, dict) else 0
    out["total_state_qpos"] = sum(out[k] for k in ORDER_KEYS)
    return out


def concat_action_lengths(fr: dict[str, Any]) -> dict[str, int]:
    ac = fr.get("actions") or {}
    out: dict[str, int] = {}
    for k in ORDER_KEYS:
        out[k] = qpos_len(ac.get(k)) if isinstance(ac, dict) else 0
    out["total_action_qpos"] = sum(out[k] for k in ORDER_KEYS)
    return out


def first_frame_from_episode(data_json: Path) -> dict[str, Any] | None:
    with data_json.open(encoding="utf-8") as f:
        data = json.load(f)
    frames = data.get("data") or []
    if not frames:
        return None
    return frames[0]
