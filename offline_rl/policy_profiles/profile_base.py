# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
"""Interface para mapear env Isaac <-> vetor BC."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    pass


class PolicyProfile(ABC):
    """Define dimensões e mapeamento obs/ação para um task."""

    task_id: str
    obs_dim: int
    action_dim: int

    @abstractmethod
    def build_observation(self, env) -> torch.Tensor:
        """Retorna [obs_dim] no device do env (float32)."""

    @abstractmethod
    def scatter_action_offset(
        self,
        env,
        policy_action_abs: torch.Tensor,
    ) -> torch.Tensor:
        """Converte predição absoluta [action_dim] em tensor de ação completo (offset p/ JointPosition default)."""

