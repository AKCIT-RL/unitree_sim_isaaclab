# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
"""Perfil de visão para a política BC `bc_vision_psi_policy.pth`.

Dataset: `pick_cylinder_manipulation_psi` (LeRobot v2.1).
Checkpoint: ResNet18 (frozen) + state(32) -> MLP -> action(36).

Layout inferido de `meta/stats.json` (índices com std=0 são "slots reservados"
preenchidos com zero no treino e mantidos para preservar o schema):

| idx (state) | conteúdo                          |
|-------------|-----------------------------------|
| [0]         | left  hand opening (Dex1)         |
| [1..6]      | reserved (zeros)                  |
| [7]         | right hand opening (Dex1)         |
| [8..13]     | reserved (zeros)                  |
| [14..20]    | left arm 7 joints                 |
| [21..27]    | right arm 7 joints                |
| [28..30]    | waist 3 joints (zeros no treino)  |
| [31]        | constante 0.75 (feature flag)     |

Action segue a mesma ordem nos primeiros 32 dims; [32..35] são zeros reservados.
A política aprende offsets/alvos absolutos para braços e mãos.
"""

from __future__ import annotations

import torch

from offline_rl.policy_profiles.profile_base import PolicyProfile
from tasks.common_observations.g1_29dof_state import (
    get_robot_arm_joint_names,
    get_robot_boy_joint_names,
)

TASK_ID = "Isaac-PickPlace-Cylinder-G129-Dex1-Joint"

_LEFT_ARM = get_robot_arm_joint_names()[:7]
_RIGHT_ARM = get_robot_arm_joint_names()[7:]
_BOY = get_robot_boy_joint_names()
_WAIST3 = _BOY[12:15]

_LEFT_EE_JOINTS = ("left_hand_Joint1_1", "left_hand_Joint2_1")
_RIGHT_EE_JOINTS = ("right_hand_Joint1_1", "right_hand_Joint2_1")

_STATE_FLAG_VALUE = 0.75
_RESERVED_HAND_BLOCK = 7  # 1 valor útil + 6 zeros por mão


def _gather(jp, names, m):
    return torch.stack([jp[m[n]] for n in names])


class PickPlaceCylinderPsiVisionProfile(PolicyProfile):
    task_id = TASK_ID
    obs_dim = 32
    action_dim = 36
    uses_vision = True
    # Câmera egocêntrica usada na coleta dos vídeos `videos/chunk-*/egocentric/*.mp4`.
    camera_key = "front_camera"
    image_size = (224, 224)

    def build_observation(self, env) -> torch.Tensor:
        jp = env.scene["robot"].data.joint_pos[0]
        names = env.scene["robot"].data.joint_names
        m = {n: i for i, n in enumerate(names)}

        device = jp.device
        dtype = jp.dtype

        out = torch.zeros(self.obs_dim, device=device, dtype=dtype)
        out[0] = jp[m[_LEFT_EE_JOINTS[0]]]
        out[7] = jp[m[_RIGHT_EE_JOINTS[0]]]
        out[14:21] = _gather(jp, _LEFT_ARM, m)
        out[21:28] = _gather(jp, _RIGHT_ARM, m)
        out[28:31] = _gather(jp, _WAIST3, m)
        out[31] = _STATE_FLAG_VALUE
        return out

    def scatter_action_offset(
        self,
        env,
        policy_action_abs: torch.Tensor,
    ) -> torch.Tensor:
        device = env.device  # noqa: F841 — kept for API symmetry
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

        # left/right hand (single value broadcast aos 2 joints da mão Dex1)
        le = a[0]
        for n in _LEFT_EE_JOINTS:
            set_abs(n, le)
        re = a[7]
        for n in _RIGHT_EE_JOINTS:
            set_abs(n, re)
        # arms
        for i, n in enumerate(_LEFT_ARM):
            set_abs(n, a[14 + i])
        for i, n in enumerate(_RIGHT_ARM):
            set_abs(n, a[21 + i])
        # waist (no treino é sempre zero, mas respeita o que a rede prever)
        for i, n in enumerate(("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")):
            set_abs(n, a[28 + i])
        # a[31] feature flag e a[32..35] reservados são ignorados
        return off
