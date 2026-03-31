# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
# License: Apache License, Version 2.0

import gymnasium as gym

from . import custom_map_g1_env_cfg


gym.register(
    id="Isaac-CustomMap-G1-29DoF-Dex1-Wholebody",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": custom_map_g1_env_cfg.CustomMapG129Dex1WholebodyEnvCfg,
    },
    disable_env_checker=True,
)
