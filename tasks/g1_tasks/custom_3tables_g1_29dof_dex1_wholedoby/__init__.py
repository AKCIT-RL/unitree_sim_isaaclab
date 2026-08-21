# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
# License: Apache License, Version 2.0

import gymnasium as gym

from . import custom_3table_g1_env_cfg


gym.register(
    id="Isaac-Custom-3Tables-G129-Dex1-Wholebody",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={"env_cfg_entry_point": custom_3table_g1_env_cfg.Custom3TableG129Dex1WholebodyEnvCfg},
    disable_env_checker=True,
)