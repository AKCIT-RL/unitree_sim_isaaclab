# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
# License: Apache License, Version 2.0
"""
Base scene: 3-Table Stack (Wholebody)

Warehouse limpo (Nucleus) + 4 mesas PackingTable (sem caixa amarela embutida)
em ARCO ao redor do robo:
  - table_center : destino (o operador volta aqui pra empilhar)
  - table_left / table_front / table_right : origem (1 bloco cada)

As mesas sao kinematic (nao caem nem sao empurradas). O robo entra no env cfg.

Layout PARAMETRICO: ajuste so' ROBOT_XY / FRONT_VEC / raios / angulos abaixo;
as posicoes se recalculam ao redor do robo automaticamente.
"""
import math
import os

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from tasks.common_config import CameraBaseCfg

project_root = os.environ.get("PROJECT_ROOT")

# =====================================================================
# LAYOUT — mexa AQUI (nada abaixo precisa mudar)
# =====================================================================
ROBOT_XY  = (-3.9, -2.82)     # MESMA (x,y) do robo no env cfg
FRONT_VEC = (0.0, -1.0)       # "frente" do robo. -Y por padrao; gire se sair errado.

R_CENTER  = 0.9               # raio da mesa de destino (perto: ele volta sempre)
R_SOURCE  = 1.9               # raio das 3 mesas de origem (alguns passos ate' elas)
ANG_SIDE  = 55                # abertura lateral em graus (+esquerda / -direita)

TABLE_USD = f"{project_root}/assets/objects/PackingTable/PackingTable.usd"
TABLE_Z   = -0.2              # z da mesa (mesmo do arquivo original)
#BLOCK_Z   = 0.84             # topo do tampo (onde o bloco assenta)
BLOCK_Z = 0.89
BLOCK     = 0.15


def _arc_xy(theta_deg, radius):
    """XY a 'radius' do robo, 'theta_deg' da frente (0=frente, +=esq, -=dir)."""
    fx, fy = FRONT_VEC
    lx, ly = -fy, fx                       # esquerda = frente girada +90
    t = math.radians(theta_deg)
    dx = math.cos(t) * fx + math.sin(t) * lx
    dy = math.cos(t) * fy + math.sin(t) * ly
    return (ROBOT_XY[0] + radius * dx, ROBOT_XY[1] + radius * dy)


# posicoes resolvidas
XY_CENTER = (-1.244, -1.55)
XY_LEFT   = _arc_xy(-3.5,  R_SOURCE)
XY_FRONT  = (-6.84, -1.52)
XY_RIGHT  = _arc_xy(3.5,   -5.0)
ROT_Z90 = [0.70710678, 0.0, 0.0, 0.70710678]


def _table(suffix, xy, rot=[1.0, 0.0, 0.0, 0.0]):
    return AssetBaseCfg(
        prim_path=f"/World/envs/env_.*/PackingTable_{suffix}",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=[xy[0], xy[1], TABLE_Z],
            rot=rot,
        ),
        spawn=UsdFileCfg(
            usd_path=TABLE_USD,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True
            ),
        ),
    )


REACH_OFFSET = 0.22

def _toward_robot(table_xy, offset=REACH_OFFSET):
    """Move um ponto do centro da mesa para a beirada voltada ao robo
    (a que o braco alcanca). Independe da rotacao da mesa."""
    dx, dy = ROBOT_XY[0] - table_xy[0], ROBOT_XY[1] - table_xy[1]
    d = math.hypot(dx, dy)
    if d < 1e-6:
        return table_xy
    return (table_xy[0] + offset * dx / d, table_xy[1] + offset * dy / d)

def _block(name, xy, color):
    return RigidObjectCfg(
        prim_path=f"/World/envs/env_.*/{name}",
        init_state=RigidObjectCfg.InitialStateCfg(pos=[xy[0], xy[1], BLOCK_Z], rot=[1.0, 0.0, 0.0, 0.0]),
        spawn=sim_utils.CuboidCfg(
            size=(BLOCK, BLOCK, BLOCK),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, retain_accelerations=False),
            mass_props=sim_utils.MassPropertiesCfg(mass=1),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True, contact_offset=0.01, rest_offset=0.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color, metallic=0),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="max", restitution_combine_mode="min",
                static_friction=10, dynamic_friction=0.5, restitution=0.0),
        ),
    )


@configclass
class ThreeTableStackSceneCfg(InteractiveSceneCfg):
    """Warehouse limpo + 4 mesas em arco + 3 blocos. Robo entra no env cfg."""

    # warehouse limpo do Nucleus (sem o rack vermelho do small_warehouse_digital_twin)
    room_walls = AssetBaseCfg(
        prim_path="/World/envs/env_.*/Room",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0.0, 0.0, 0.0], rot=[1.0, 0.0, 0.0, 0.0]),
        spawn=UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Environments/Simple_Warehouse/warehouse.usd",
        ),
    )

    # 4 mesas em arco ao redor do robo
    table_center = _table("Center", XY_CENTER, ROT_Z90)   # destino (empilha aqui)
    table_left   = _table("Left",   XY_LEFT)
    table_front  = _table("Front",  XY_FRONT, ROT_Z90)
    table_right  = _table("Right",  XY_RIGHT)

    # 3 blocos, cada um na sua mesa de origem
    red_block    = _block("Red_block",    _toward_robot(XY_LEFT),  (1.0, 0.0, 0.0))
    green_block  = _block("Green_block",  _toward_robot(XY_FRONT), (0.0, 1.0, 0.0))
    yellow_block = _block("Yellow_block", _toward_robot(XY_RIGHT), (1.0, 1.0, 0.0))

    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )

    # camera geral olhando o conjunto (ajuste fino no viewport se precisar)
    world_camera = CameraBaseCfg.get_camera_config(
        prim_path="/World/PerspectiveCamera",
        pos_offset=(ROBOT_XY[0], ROBOT_XY[1] + 3.2, 2.2),
        rot_offset=(-0.00617, 0.00617, 0.70708, -0.70708),
        focal_length=16.5,
    )
