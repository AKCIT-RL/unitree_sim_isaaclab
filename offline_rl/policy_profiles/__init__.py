# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
"""Perfis obs/ação para políticas BC por task Isaac."""

from __future__ import annotations

from typing import TYPE_CHECKING

from offline_rl.policy_profiles.pickplace_cylinder_dex1_joint import (
    TASK_ID as PICKPLACE_CYLINDER_DEX1_JOINT_TASK_ID,
    PickPlaceCylinderDex1JointProfile,
)
from offline_rl.policy_profiles.pickplace_cylinder_psi_vision import (
    PickPlaceCylinderPsiVisionProfile,
)

if TYPE_CHECKING:
    from offline_rl.policy_profiles.profile_base import PolicyProfile

_REGISTRY: dict[str, type] = {
    PICKPLACE_CYLINDER_DEX1_JOINT_TASK_ID: PickPlaceCylinderDex1JointProfile,
    "pickplace_cylinder_dex1_joint": PickPlaceCylinderDex1JointProfile,
    "pickplace_cylinder_psi_vision": PickPlaceCylinderPsiVisionProfile,
}


def resolve_profile(
    task_id: str,
    profile_key: str | None,
) -> PolicyProfile:
    """Resolve perfil por nome explícito ou pelo task_id."""
    if profile_key:
        key = profile_key.strip()
        if key in _REGISTRY:
            return _REGISTRY[key]()
        raise KeyError(
            f"policy profile {profile_key!r} unknown. Known: {list(_REGISTRY.keys())}"
        )
    if task_id in _REGISTRY:
        return _REGISTRY[task_id]()
    raise KeyError(
        f"No default policy profile for task {task_id!r}. "
        f"Pass --policy_profile with one of: {list(_REGISTRY.keys())}"
    )


__all__ = [
    "resolve_profile",
    "PICKPLACE_CYLINDER_DEX1_JOINT_TASK_ID",
    "PickPlaceCylinderDex1JointProfile",
    "PickPlaceCylinderPsiVisionProfile",
]
