# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
# License: Apache License, Version 2.0

"""Reward functions for custom map G1 manipulation task

Currently provides a neutral reward function for data collection mode.
Can be extended with task-specific reward shaping when manipulation objectives are defined.
"""

import torch
from isaaclab.envs import ManagerBasedRLEnv


def compute_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Compute neutral reward for environment step
    
    During the data collection and exploration phase, a zero reward is provided.
    This allows free manipulation without task-specific reward guidance.
    
    Can be extended later with:
    - Reach distance reward
    - Grasp success reward
    - Manipulation success reward
    - Trajectory smoothness penalty
    
    Args:
        env: The environment instance
        
    Returns:
        Tensor of shape (num_envs,) with scalar zero rewards
    """
    return torch.zeros(env.num_envs, device=env.device)


__all__ = ["compute_reward"]
