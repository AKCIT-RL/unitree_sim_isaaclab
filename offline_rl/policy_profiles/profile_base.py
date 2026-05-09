# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
"""Interface para mapear env Isaac <-> vetor BC (com suporte opcional a visão)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    pass


class PolicyProfile(ABC):
    """Define dimensões e mapeamento obs/ação para um task.

    Atributos opcionais de visão:
        uses_vision: bool — política depende de imagem RGB.
        camera_key:  str  — nome da câmera no `env.scene` (default `front_camera`).
        image_size:  tuple[int, int] — (H, W) que a política espera (resize aplicado).
    """

    task_id: str
    obs_dim: int
    action_dim: int
    uses_vision: bool = False
    camera_key: str = "front_camera"
    image_size: tuple[int, int] = (224, 224)

    @abstractmethod
    def build_observation(self, env) -> torch.Tensor:
        """Retorna [obs_dim] no device do env (float32)."""

    @abstractmethod
    def scatter_action_offset(
        self,
        env,
        policy_action_abs: torch.Tensor,
    ) -> torch.Tensor:
        """Converte predição absoluta [action_dim] em tensor de ação completo (offset p/ JointPositionAction default)."""

    def build_image(self, env) -> torch.Tensor | None:
        """Retorna imagem RGB [3, H, W] no device do env, normalizada em [0,1].

        Default: lê `env.scene[camera_key].data.output['rgb']` (HWC uint8/float),
        permuta para CHW float32 e faz resize bilinear se `image_size` não bater.
        Subclasses podem sobrescrever para multi-câmera, normalização ImageNet, etc.
        """
        if not self.uses_vision:
            return None
        try:
            cam = env.scene[self.camera_key]
        except KeyError:
            return None
        rgb = cam.data.output["rgb"][0]  # [H, W, 3]
        img = rgb.float()
        if img.max() > 1.5:
            img = img / 255.0
        img = img.permute(2, 0, 1).contiguous()  # [3, H, W]
        target_h, target_w = self.image_size
        if img.shape[-2] != target_h or img.shape[-1] != target_w:
            img = torch.nn.functional.interpolate(
                img.unsqueeze(0),
                size=(target_h, target_w),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
        return img
