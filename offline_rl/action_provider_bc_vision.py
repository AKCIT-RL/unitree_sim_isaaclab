# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
"""Provedor de ações para política BC com visão (ResNet18 + state MLP).

Compatível com checkpoints `.pth` no formato:

```
{
  'model_state_dict': {
      'vision_encoder.*': ResNet18 (sem fc),  # backbone congelado no treino
      'mlp.0/2/4/6.weight/bias': MLP estilo Sequential (Linear/ReLU)
  },
  'norm_stats': {state_mean,state_std,action_mean,action_std},
  'architecture': 'early_fusion',
  'backbone': 'resnet18_frozen',
  'image_feature_dim': 512,
  'state_dim': 32,
  'action_dim': 36,
  'input_dim': 544,
  'hidden_dim': 512,
  ...
}
```

Arquitetura: imagem -> ResNet18 (avgpool, 512) ; state(state_dim) ;
concat([img_feat, state]) -> MLP -> action.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn

from action_provider.action_base import ActionProvider
from offline_rl.policy_profiles import resolve_profile
from offline_rl.policy_profiles.profile_base import PolicyProfile

# ImageNet stats (ResNet pré-treinado padrão).
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _build_resnet18_no_fc() -> nn.Module:
    """ResNet18 truncado: features [B, 512, 1, 1] após avgpool."""
    try:
        from torchvision.models import resnet18  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - dependência extra
        raise ImportError(
            "torchvision é necessário para a política de visão. Instale com `pip install torchvision`."
        ) from exc

    net = resnet18(weights=None)
    net.fc = nn.Identity()
    return net


def _build_mlp_from_state_dict(sd: dict[str, torch.Tensor], prefix: str) -> nn.Sequential:
    weight_keys = sorted(
        [k for k in sd if k.startswith(f"{prefix}.") and k.endswith(".weight")],
        key=lambda s: int(s.split(".")[1]),
    )
    if not weight_keys:
        raise ValueError(f"no {prefix}.*.weight tensors in state_dict")
    layers: list[nn.Module] = []
    for i, wkey in enumerate(weight_keys):
        out_f, in_f = sd[wkey].shape
        layers.append(nn.Linear(in_f, out_f))
        if i < len(weight_keys) - 1:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class _VisionBCModel(nn.Module):
    def __init__(self, mlp: nn.Sequential, image_feature_dim: int, state_dim: int):
        super().__init__()
        self.vision_encoder = _build_resnet18_no_fc()
        self.mlp = mlp
        self.image_feature_dim = image_feature_dim
        self.state_dim = state_dim

    def forward(self, image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        feats = self.vision_encoder(image)  # [B, 512]
        if feats.dim() > 2:
            feats = feats.flatten(1)
        x = torch.cat([feats, state], dim=-1)
        return self.mlp(x)


def _load_vision_checkpoint(path: Path) -> tuple[_VisionBCModel, dict[str, Any]]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError(f"unexpected checkpoint format in {path}")
    sd = ckpt["model_state_dict"]
    if not any(k.startswith("vision_encoder.") for k in sd):
        raise ValueError(
            f"{path} does not look like a vision checkpoint (no vision_encoder.* keys)."
        )
    image_feature_dim = int(ckpt.get("image_feature_dim", 512))
    state_dim = int(ckpt.get("state_dim", 0))
    mlp = _build_mlp_from_state_dict(sd, "mlp")
    model = _VisionBCModel(mlp=mlp, image_feature_dim=image_feature_dim, state_dim=state_dim)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected:
        raise ValueError(f"unexpected tensors in checkpoint: {unexpected[:5]}...")
    if missing:
        # Aceitamos chaves opcionais (ex.: bn num_batches_tracked) mas avisamos para visibilidade.
        print(f"[TorchVisionBCActionProvider] missing keys (defaults kept): {missing[:5]}...")
    return model, ckpt


def is_vision_checkpoint(path: Path) -> bool:
    """Sniff rápido: True se houver tensores `vision_encoder.*`."""
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return False
    if not isinstance(ckpt, dict):
        return False
    sd = ckpt.get("model_state_dict")
    if not isinstance(sd, dict):
        return False
    return any(k.startswith("vision_encoder.") for k in sd)


class TorchVisionBCActionProvider(ActionProvider):
    """ActionProvider para política BC ResNet18 + state -> MLP -> action."""

    def __init__(self, env, args_cli):
        super().__init__("TorchVisionBCActionProvider")
        self.env = env

        policy_path = getattr(args_cli, "policy", None) or getattr(
            args_cli, "policy_checkpoint", None
        )
        if policy_path is not None and not str(policy_path).strip():
            policy_path = None
        if not policy_path:
            raise ValueError("TorchVisionBCActionProvider requires --policy / policy_checkpoint")
        self.policy_path = Path(policy_path).expanduser().resolve()
        if not self.policy_path.is_file():
            raise FileNotFoundError(f"policy checkpoint not found: {self.policy_path}")

        task_id = getattr(args_cli, "task", "")
        profile_key = getattr(args_cli, "policy_profile", None)
        self.profile: PolicyProfile = resolve_profile(task_id, profile_key)
        if not getattr(self.profile, "uses_vision", False):
            raise ValueError(
                f"profile {type(self.profile).__name__} does not declare uses_vision=True; "
                "use --policy_profile pointing to a vision profile."
            )

        device_arg = getattr(args_cli, "policy_device", None)
        if device_arg is None or device_arg == "env":
            self.torch_device = torch.device(env.device if isinstance(env.device, str) else str(env.device))
        else:
            self.torch_device = torch.device(device_arg)

        self.model, self.ckpt = _load_vision_checkpoint(self.policy_path)
        self.model.to(self.torch_device).eval()

        ns = self.ckpt.get("norm_stats") or {}
        self.state_mean = ns.get("state_mean")
        self.state_std = ns.get("state_std")
        self.action_mean = ns.get("action_mean")
        self.action_std = ns.get("action_std")
        if any(x is None for x in (self.state_mean, self.state_std, self.action_mean, self.action_std)):
            raise ValueError(
                "checkpoint must contain norm_stats: state_mean, state_std, action_mean, action_std"
            )
        self.state_mean = self.state_mean.to(self.torch_device).float()
        self.state_std = self.state_std.to(self.torch_device).float().clamp_min(1e-6)
        self.action_mean = self.action_mean.to(self.torch_device).float()
        self.action_std = self.action_std.to(self.torch_device).float().clamp_min(1e-6)

        # Validações cruzadas profile <-> checkpoint
        ckpt_state_dim = int(self.ckpt.get("state_dim", self.profile.obs_dim))
        ckpt_action_dim = int(self.ckpt.get("action_dim", self.profile.action_dim))
        if ckpt_state_dim != self.profile.obs_dim:
            raise ValueError(
                f"checkpoint state_dim={ckpt_state_dim} but profile obs_dim={self.profile.obs_dim}"
            )
        if ckpt_action_dim != self.profile.action_dim:
            raise ValueError(
                f"checkpoint action_dim={ckpt_action_dim} but profile action_dim={self.profile.action_dim}"
            )

        self._img_mean = torch.tensor(_IMAGENET_MEAN, device=self.torch_device).view(3, 1, 1)
        self._img_std = torch.tensor(_IMAGENET_STD, device=self.torch_device).view(3, 1, 1)
        self._zero_image = torch.zeros(
            (3, *self.profile.image_size), device=self.torch_device, dtype=torch.float32
        )
        self._warned_no_image = False

    def _preprocess_image(self, img: Optional[torch.Tensor]) -> torch.Tensor:
        if img is None:
            if not self._warned_no_image:
                print(
                    f"[{self.name}] WARNING: camera '{self.profile.camera_key}' not available; "
                    "feeding zero image. Run with --enable_cameras and ensure the task spawns the camera."
                )
                self._warned_no_image = True
            img = self._zero_image
        img = img.to(self.torch_device).float()
        if img.dim() == 4:
            img = img.squeeze(0)
        img = (img - self._img_mean) / self._img_std
        return img.unsqueeze(0)  # [1, 3, H, W]

    def get_action(self, env) -> Optional[torch.Tensor]:
        try:
            obs = self.profile.build_observation(env).to(self.torch_device).float()
            obs_n = (obs - self.state_mean) / self.state_std
            img = self._preprocess_image(self.profile.build_image(env))
            with torch.inference_mode():
                pred_n = self.model(img, obs_n.unsqueeze(0)).squeeze(0)
            action_abs = pred_n * self.action_std + self.action_mean
            offset = self.profile.scatter_action_offset(env, action_abs)
            if offset.dim() == 1:
                offset = offset.unsqueeze(0)
            return offset
        except Exception as e:
            print(f"[{self.name}] get_action failed: {e}")
            return None

    def cleanup(self):
        pass
