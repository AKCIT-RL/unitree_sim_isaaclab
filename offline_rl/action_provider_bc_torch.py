# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
"""Provedor de ações a partir de política BC (MLP PyTorch + norm_stats)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn

from action_provider.action_base import ActionProvider
from offline_rl.policy_profiles import resolve_profile
from offline_rl.policy_profiles.profile_base import PolicyProfile


def _build_sequential_from_state_dict(sd: dict[str, torch.Tensor]) -> nn.Sequential:
    weight_keys = sorted(
        [k for k in sd if k.startswith("net.") and k.endswith(".weight")],
        key=lambda s: int(s.split(".")[1]),
    )
    if not weight_keys:
        raise ValueError("no net.*.weight tensors in state_dict")
    layers: list[nn.Module] = []
    for i, wkey in enumerate(weight_keys):
        w = sd[wkey]
        out_f, in_f = w.shape
        lin = nn.Linear(in_f, out_f)
        layers.append(lin)
        if i < len(weight_keys) - 1:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def _remap_net_state_dict_for_sequential(
    sd: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Converte chaves net.X.* -> X.* para nn.Sequential."""
    mapped: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.startswith("net."):
            mapped[k[len("net.") :]] = v
        else:
            mapped[k] = v
    return mapped


def _infer_io_dims_from_state_dict(sd: dict[str, torch.Tensor]) -> tuple[int, int]:
    weight_keys = sorted(
        [k for k in sd if k.startswith("net.") and k.endswith(".weight")],
        key=lambda s: int(s.split(".")[1]),
    )
    if not weight_keys:
        raise ValueError("no net.*.weight tensors in state_dict")
    first_w = sd[weight_keys[0]]
    last_w = sd[weight_keys[-1]]
    return int(first_w.shape[1]), int(last_w.shape[0])


def _load_bc_checkpoint(path: Path) -> tuple[nn.Sequential, dict[str, Any]]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError(f"unexpected checkpoint format in {path}")
    sd = ckpt["model_state_dict"]
    model = _build_sequential_from_state_dict(sd)
    model.load_state_dict(_remap_net_state_dict_for_sequential(sd))
    return model, ckpt


class TorchBCActionProvider(ActionProvider):
    def __init__(self, env, args_cli):
        super().__init__("TorchBCActionProvider")
        self.env = env
        policy_path = getattr(args_cli, "policy", None) or getattr(
            args_cli, "policy_checkpoint", None
        )
        if policy_path is not None and not str(policy_path).strip():
            policy_path = None
        if not policy_path:
            raise ValueError("TorchBCActionProvider requires --policy / policy_checkpoint")
        self.policy_path = Path(policy_path).expanduser().resolve()
        if not self.policy_path.is_file():
            raise FileNotFoundError(f"policy checkpoint not found: {self.policy_path}")

        task_id = getattr(args_cli, "task", "")
        profile_key = getattr(args_cli, "policy_profile", None)
        self.profile: PolicyProfile = resolve_profile(task_id, profile_key)

        self.device = getattr(args_cli, "policy_device", None)
        if self.device is None or self.device == "env":
            self.torch_device = torch.device(env.device if isinstance(env.device, str) else str(env.device))
        else:
            self.torch_device = torch.device(self.device)

        self.model, self.ckpt = _load_bc_checkpoint(self.policy_path)
        self.model.to(self.torch_device)
        self.model.eval()

        ns = self.ckpt.get("norm_stats") or {}
        self.state_mean = ns.get("state_mean")
        self.state_std = ns.get("state_std")
        self.action_mean = ns.get("action_mean")
        self.action_std = ns.get("action_std")
        if any(x is None for x in (self.state_mean, self.state_std, self.action_mean, self.action_std)):
            raise ValueError("checkpoint must contain norm_stats: state_mean, state_std, action_mean, action_std")

        self.state_mean = self.state_mean.to(self.torch_device).float()
        self.state_std = self.state_std.to(self.torch_device).float().clamp_min(1e-6)
        self.action_mean = self.action_mean.to(self.torch_device).float()
        self.action_std = self.action_std.to(self.torch_device).float().clamp_min(1e-6)

        infer_in, infer_out = _infer_io_dims_from_state_dict(
            self.ckpt["model_state_dict"]
        )
        if infer_in != self.profile.obs_dim or infer_out != self.profile.action_dim:
            raise ValueError(
                f"checkpoint dims ({infer_in}->{infer_out}) do not match profile "
                f"{self.profile.task_id} ({self.profile.obs_dim}->{self.profile.action_dim})"
            )

    def get_action(self, env) -> Optional[torch.Tensor]:
        try:
            obs = self.profile.build_observation(env).to(self.torch_device).float()
            obs_n = (obs - self.state_mean) / self.state_std
            with torch.inference_mode():
                pred_n = self.model(obs_n.unsqueeze(0)).squeeze(0)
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
