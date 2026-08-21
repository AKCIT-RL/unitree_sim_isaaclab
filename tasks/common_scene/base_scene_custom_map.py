# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
# License: Apache License, Version 2.0
"""
Custom Map Scene Configuration Module
Loads a complete warehouse environment (IH_ppw_v0) with all manipulation objects.
Provides reusable scene configuration for G1 robot tasks in custom environments.
"""
import os
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.utils import configclass
from tasks.common_config import CameraBaseCfg

project_root = os.environ.get("PROJECT_ROOT")

@configclass
class CustomMapSceneCfg(InteractiveSceneCfg):
    """Configuração da cena para o mapa industrial IH_basic."""

    # 1. MAPA
    # AQUI ESTAVA O ERRO: Adicionamos '/Warehouse' ao final da macro para criar o Prim corretamente.
    warehouse = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Warehouse", 
        spawn=UsdFileCfg(
            usd_path=f"{project_root}/custom_map/IH_fnk2.usd",
        ),
    )

    # 2. OBJETOS DINÂMICOS
    # Todos os objetos agora procuram dentro da pasta '/Warehouse' que acabamos de criar acima
    # bins = RigidObjectCfg(
    #     prim_path="/World/envs/env_0/Warehouse/bin_.*",
    #     spawn=None, # spawn=None permite o uso do '.*' porque não cria nada novo, apenas pesquisa
    #     init_state=RigidObjectCfg.InitialStateCfg(),
    # )

    # screws = RigidObjectCfg(
    #     prim_path="/World/envs/env_0/Warehouse/screw_95_physics.*",
    #     spawn=None,
    #     init_state=RigidObjectCfg.InitialStateCfg(),
    # )

    # t_connectors = RigidObjectCfg(
    #     prim_path="/World/envs/env_0/Warehouse/t_connector_physics.*",
    #     spawn=None,
    #     init_state=RigidObjectCfg.InitialStateCfg(),
    # )

    # 3. LUZ E CÂMERA MUNDIAL
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )
    
    world_camera = CameraBaseCfg.get_camera_config(
        prim_path="/World/PerspectiveCamera",
        pos_offset=(-2.0, -3.0, 2.5),
        rot_offset=(-0.3, 0.7, 0.4, -0.2),
    )