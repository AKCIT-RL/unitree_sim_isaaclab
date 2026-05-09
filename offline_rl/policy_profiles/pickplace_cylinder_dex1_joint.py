# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
"""
Perfil alinhado ao dataset pick_cylinder_manipulation / BC 51->19.

Obs (51): left_arm(7) + right_arm(7) + left_ee(1) + right_ee(1) + body(35)
body(35): legs(12) + waist(3) + left_arm(7) + right_arm(7) + zeros(6)

Ação (19): left_arm(7) + right_arm(7) + left_ee(1) + right_ee(1) + waist(3)
"""

from __future__ import annotations

import torch

from offline_rl.policy_profiles.profile_base import PolicyProfile
from tasks.common_observations.g1_29dof_state import get_robot_boy_joint_names
from tasks.common_observations.g1_29dof_state import get_robot_arm_joint_names

TASK_ID = "Isaac-PickPlace-Cylinder-G129-Dex1-Joint"

_LEFT_ARM = get_robot_arm_joint_names()[:7]
_RIGHT_ARM = get_robot_arm_joint_names()[7:]
_BOY = get_robot_boy_joint_names()
_LEG12 = _BOY[:12]
_WAIST3 = _BOY[12:15]

# Uma escalar por punho no dataset; usamos Joint1_1 como leitura e aplicamos o mesmo alvo nas duas juntas da mão.
_LEFT_EE_JOINTS = ("left_hand_Joint1_1", "left_hand_Joint2_1")
_RIGHT_EE_JOINTS = ("right_hand_Joint1_1", "right_hand_Joint2_1")
_WAIST_ACTION = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")


def _gather_by_names(joint_pos_row: torch.Tensor, joint_names: list[str], name_to_idx: dict[str, int]) -> torch.Tensor:
    return torch.stack([joint_pos_row[name_to_idx[n]] for n in joint_names])


class PickPlaceCylinderDex1JointProfile(PolicyProfile):
    task_id = TASK_ID
    obs_dim = 51
    action_dim = 19

    def build_observation(self, env) -> torch.Tensor:
        jp = env.scene["robot"].data.joint_pos[0]
        names = env.scene["robot"].data.joint_names
        m = {n: i for i, n in enumerate(names)}

        la = _gather_by_names(jp, _LEFT_ARM, m)
        ra = _gather_by_names(jp, _RIGHT_ARM, m)
        le = jp[m[_LEFT_EE_JOINTS[0]]].unsqueeze(0)
        re = jp[m[_RIGHT_EE_JOINTS[0]]].unsqueeze(0)

        legs = _gather_by_names(jp, _LEG12, m)
        waist = _gather_by_names(jp, _WAIST3, m)
        body35 = torch.cat(
            [
                legs,
                waist,
                la,
                ra,
                torch.zeros(6, device=jp.device, dtype=jp.dtype),
            ]
        )
        return torch.cat([la, ra, le, re, body35])

    def scatter_action_offset(
        self,
        env,
        policy_action_abs: torch.Tensor,
    ) -> torch.Tensor:
        """policy_action_abs: [19] absolutos como no dataset; saída: offset completo p/ env.step."""
        device = env.device
        default = env.scene["robot"].data.default_joint_pos[0].clone()
        names = env.scene["robot"].data.joint_names
        m = {n: i for i, n in enumerate(names)}

        a = policy_action_abs.view(-1)
        if a.shape[0] != self.action_dim:
            raise ValueError(f"expected {self.action_dim} action dims, got {a.shape[0]}")

        off = torch.zeros_like(default)

        def set_abs(joint_name: str, val: torch.Tensor) -> None:
            idx = m[joint_name]
            off[idx] = val - default[idx]

        for i, n in enumerate(_LEFT_ARM):
            set_abs(n, a[i])
        for i, n in enumerate(_RIGHT_ARM):
            set_abs(n, a[7 + i])
        le = a[14]
        for n in _LEFT_EE_JOINTS:
            set_abs(n, le)
        re = a[15]
        for n in _RIGHT_EE_JOINTS:
            set_abs(n, re)
        for i, n in enumerate(_WAIST_ACTION):
            set_abs(n, a[16 + i])

        return off
