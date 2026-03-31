# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
# License: Apache License, Version 2.0
"""
Custom Map Scene Configuration Module
Loads a complete warehouse environment (IH_ppw_v0) with all manipulation objects.
Provides reusable scene configuration for G1 robot tasks in custom environments.
"""
import os
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from tasks.common_config import CameraBaseCfg

project_root = os.environ.get("PROJECT_ROOT")

@configclass
class CustomMapSceneCfg(InteractiveSceneCfg):
    """Custom warehouse scene configuration class
    
    Loads the complete warehouse environment (IH_ppw_v0) containing:
    - Shelving units
    - Conveyor belts
    - Mobile carts
    - Objects for manipulation (cardboard boxes, avocados, etc.)
    - Lighting and materials
    
    Inherits from InteractiveSceneCfg to define a complete scene.
    """

    # Main warehouse environment
    warehouse = AssetBaseCfg(
        prim_path="/World/envs/env_.*/Warehouse",
        spawn=UsdFileCfg(
            usd_path=f"{project_root}/custom_map/IH_pw_v0.usd",
            # Set as kinematic to avoid unwanted physics interactions
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
        ),
    )

    # Lighting configuration (dome light for even illumination)
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(
            color=(0.75, 0.75, 0.75),
            intensity=3000.0,
        ),
    )

    # World camera for monitoring (optional, can be used for debugging)
    world_camera = CameraBaseCfg.get_camera_config(
        prim_path="/World/PerspectiveCamera",
        pos_offset=(-2.0, -3.0, 2.5),
        rot_offset=(-0.3, 0.7, 0.4, -0.2),
    )
