# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
# License: Apache License, Version 2.0
"""
Custom 3-Table Stack (Wholebody) — G1 29-DoF Dex1

Cena-container para experimento de teleoperacao via VR:
  - Robo G1 29-DoF WHOLEBODY (pernas por policy RL + bracos/maos por IK no
    controller de teleop; nada disso vive aqui, isto e' so' o mundo).
  - 4 mesas: 1 central (destino) + 3 de origem, cada uma com 1 bloco
    (vermelho / verde / amarelo).
  - Sem termination/reward reais: a task apenas carrega a cena. O operador
    faz andar + pegar + empilhar via VR.

IMPORTANTE (3 nomes que TEM que bater com outros arquivos):
  1. "Wholebody" PRECISA estar no id do gym.register (no __init__.py).
     E' o substring que o sim_main usa pra ligar o modo RL das pernas
     (action_source="dds_wholebody"). Sem ele, o robo NAO anda.
  2. A classe abaixo (Custom3TableG129Dex1WholebodyEnvCfg) tem que ser
     exatamente o que o __init__.py referencia em env_cfg_entry_point.
  3. reset_object_self: e' o nome que o loop do sim_main dispara no reset
     do operador (reset_category '1' e '2' em modo wholebody). Se faltar,
     o botao de reset estoura no meio do experimento.
"""

import torch

import isaaclab.envs.mdp as base_mdp
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass
from isaaclab.assets import ArticulationCfg
from isaaclab.sensors import ContactSensorCfg
from . import mdp

# cena base com armazem + 4 mesas + 3 blocos (arquivo que montamos antes)
from tasks.common_scene.base_scene_stack_3tables_wholebody import ThreeTableStackSceneCfg
from tasks.common_config import G1RobotPresets, CameraPresets
from tasks.common_event.event_manager import SimpleEvent, SimpleEventManager


##
# Scene definition
##
@configclass
class ObjectTableSceneCfg(ThreeTableStackSceneCfg):
    """Cena das 3 mesas + robo wholebody + cameras.

    Herda o mundo (armazem, 4 mesas, 3 blocos, luz, world_camera) de
    ThreeTableStackSceneCfg e adiciona o robo, o sensor de contato e as
    cameras de teleop.
    """

    # Robo G1 29-DoF wholebody + maos dex1. init_pos/init_rot iguais ao teu
    # MoveCylinder validado (assumindo "frente" = -Y). Ajuste se a cena pedir.
    robot: ArticulationCfg = G1RobotPresets.g1_29dof_fixedhand_wholebody(
        init_pos=(-3.9, -2.82, 0.8),
        init_rot=(1.0, 0.0, 0.0, 0.0),
    )

    # Sensor de contato no corpo todo — a policy de locomocao depende disso
    # (contato dos pes). O update_period e' sincronizado no __post_init__.
    contact_forces = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*",
        history_length=10,
        track_air_time=True,
        debug_vis=False,
    )

    # Cameras nos nomes PADRAO do --camera_include do sim_main
    # (front_camera,left_wrist_camera,right_wrist_camera). Se renomear,
    # ajuste o --camera_include ou elas nao transmitem.
    #front_camera = CameraPresets.g1_front_camera()
    head_camera_left  = CameraPresets.g1_head_camera_left()
    head_camera_right = CameraPresets.g1_head_camera_right()
    
    #left_wrist_camera = CameraPresets.left_gripper_wrist_camera()
    #right_wrist_camera = CameraPresets.right_gripper_wrist_camera()
    # robot_camera fica fora da allowlist por padrao (nao transmite) — serve
    # so' pra visualizacao no viewport. Mantida por paridade com o wholebody.
    robot_camera = CameraPresets.g1_world_camera()


##
# MDP settings
##
@configclass
class ActionsCfg:
    """Controle direto por posicao de junta, em todas as juntas."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale=1.0,
        use_default_offset=True,
    )


@configclass
class ObservationsCfg:
    """Observacoes: estado das juntas do corpo, estado do gripper (dex1) e imagens."""

    @configclass
    class PolicyCfg(ObsGroup):
        # estado das juntas do corpo
        robot_joint_state = ObsTerm(func=mdp.get_robot_boy_joint_states)
        # estado do gripper dex1 (nome "gipper" e' o do repo, mantido de proposito)
        #robot_gipper_state = ObsTerm(func=mdp.get_robot_gipper_joint_states)
        # imagens de camera
        camera_image = ObsTerm(func=mdp.get_camera_image)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()


@configclass
class TerminationsCfg:
    """Vazio de proposito: a task e' so' container de cena pra teleop.
    Nenhum criterio de sucesso/empilhamento e' avaliado aqui."""
    pass


@configclass
class RewardsCfg:
    """Reward neutro (dummy). Nao ha' RL rodando nesta task.

    ATENCAO: confira que o mdp.compute_reward importado NAO referencia um
    asset que nao existe nesta cena (ex.: 'object'/'cylinder'). Reward
    apontando pra asset fantasma quebra igual reset fantasma.
    """
    reward = RewTerm(func=mdp.compute_reward, weight=1.0)


@configclass
class EventCfg:
    """Vazio: os eventos sao registrados no __post_init__ via SimpleEventManager."""
    pass


@configclass
class Custom3TableG129Dex1WholebodyEnvCfg(ManagerBasedRLEnvCfg):
    """Config completa do ambiente das 3 mesas (wholebody, dex1)."""

    # 1. cena
    scene: ObjectTableSceneCfg = ObjectTableSceneCfg(
        num_envs=1,
        env_spacing=2.5,
        replicate_physics=True,
    )

    # 2. basico
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()

    # 3. MDP
    terminations: TerminationsCfg = TerminationsCfg()
    events = EventCfg()
    commands = None
    rewards: RewardsCfg = RewardsCfg()
    curriculum = None

    def __post_init__(self):
        """Fisica/sim espelhando o MoveCylinder...Wholebody validado (o que anda)."""

        # geral
        self.decimation = 4
        self.episode_length_s = 120.0  # 2 min: andar ate' 3 mesas + empilhar num episodio
        self.sim.dt = 0.005

        # sincroniza o sensor de contato com o passo de fisica (evita travar)
        self.scene.contact_forces.update_period = self.sim.dt

        self.sim.render_interval = self.decimation
        self.sim.physx.bounce_threshold_velocity = 0.01
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 1024 * 1024 * 4
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 16 * 1024
        self.sim.physx.friction_correlation_distance = 0.00625

        # material de fisica ATIVO — e' o que evita o pe' escorregar ao andar.
        # (o custom map do colega deixou isto comentado; nao comente aqui.)
        self.sim.physics_material.static_friction = 1.0
        self.sim.physics_material.dynamic_friction = 1.0
        self.sim.physics_material.friction_combine_mode = "max"
        self.sim.physics_material.restitution_combine_mode = "max"

        # event manager (mesmo padrao dos teus arquivos)
        self.event_manager = SimpleEventManager()

        # reset_object_self: volta os 3 blocos pras mesas de origem entre trials.
        # E' ESTE o nome que o loop do sim_main dispara no reset do operador.
        self.event_manager.register_multi_object_reset(
            name="reset_object_self",
            object_names=["red_block", "yellow_block", "green_block"],
            pose_ranges={"x": [-0.05, 0.05], "y": [-0.05, 0.05]},
            velocity_ranges={},
        )

        # reset_all_self: reseta a cena inteira ao default.
        self.event_manager.register(
            "reset_all_self",
            SimpleEvent(
                func=lambda env: base_mdp.reset_scene_to_default(
                    env, torch.arange(env.num_envs, device=env.device)
                )
            ),
        )
