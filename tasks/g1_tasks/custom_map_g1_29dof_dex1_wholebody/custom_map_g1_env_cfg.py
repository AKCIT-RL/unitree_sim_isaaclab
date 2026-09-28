# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
# License: Apache License, Version 2.0
"""
Custom Map G1 29-DoF Dex1 Wholebody Environment Configuration

This configuration enables the G1 robot with full-body dexterous manipulation
capabilities (dex1 hands) in a complete warehouse environment with stereo vision.

The environment is designed for manipulation tasks in a complex industrial setting
without specific RL task structure (can be adapted for teleoperation or data collection).
"""

import torch
from dataclasses import MISSING

import isaaclab.envs.mdp as base_mdp
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass
from isaaclab.assets import ArticulationCfg
from isaaclab.sensors import ContactSensorCfg
from . import mdp

from tasks.common_scene.base_scene_custom_map import CustomMapSceneCfg
from tasks.common_config import G1RobotPresets, CameraPresets
from tasks.common_event.event_manager import SimpleEvent, SimpleEventManager


##
# Scene definition
##
@configclass
class ObjectTableSceneCfg(CustomMapSceneCfg):
    """Custom map scene configuration with G1 robot and stereo vision
    
    Inherits from CustomMapSceneCfg to get the complete warehouse environment.
    Adds:
    - G1 robot with 29 DoF (wholebody) and dexterous hands (dex1)
    - Stereo camera pair (left and right) for vision-based manipulation
    - Contact forces sensor for collision detection
    """

    # G1 29-DoF wholebody robot with dex1 hands
    robot: ArticulationCfg = G1RobotPresets.g1_29dof_dex3_wholebody(
        init_pos=(0.0, -3.0, 0.8), # Ajustado para nascer perto dos carrinhos [cite: 12]
        init_rot=(1.0, 0.0, 0.0, 0.0),
    )

    # Contact sensor for detecting collisions and interactions
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        update_period=0.0, # Sincronizado com o passo da física
        history_length=10,
    )

    # Stereo vision: left camera
    head_camera_left = CameraPresets.g1_head_camera_left()

    # Stereo vision: right camera
    head_camera_right = CameraPresets.g1_head_camera_right()

    front_camera = CameraPresets.g1_front_camera()


##
# MDP settings
##
@configclass
class ActionsCfg:
    """Action configuration for robot control
    
    Uses direct joint angle control for all joints.
    The robot can be controlled via joint position commands.
    """
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale=1.0,
        use_default_offset=True,
    )


@configclass
class ObservationsCfg:
    """Observation configuration for robot state and vision
    
    Defines all available observations:
    - Robot joint states (position, velocity)
    - Gripper joint states
    - Stereo camera images (left + right)
    """

    @configclass
    class PolicyCfg(ObsGroup):
        """Policy observation group
        
        Combines robot state and visual observations for decision making.
        """

        # Robot joint state (position, velocity)
        robot_joint_state = ObsTerm(func=mdp.get_robot_boy_joint_states)

        # Gripper/hand joint state
        robot_gripper_state = ObsTerm(func=mdp.get_robot_dex3_joint_states)

        # Camera images from stereo pair    
        camera_image = ObsTerm(func=mdp.get_camera_image)

        def __post_init__(self):
            """Post initialization configuration"""
            self.enable_corruption = False  # No observation noise
            self.concatenate_terms = False  # Keep observations separate

    # Create policy observation group instance
    policy: PolicyCfg = PolicyCfg()


@configclass
class TerminationsCfg:
    """Termination conditions for the episode
    
    Currently empty as this environment is used for manipulation tasks
    without specific episode termination criteria (teleoperation/data collection mode).
    """
    pass


@configclass
class RewardsCfg:
    """Reward configuration
    
    Currently minimal (neutral reward) as this environment is not set up for RL training yet.
    Can be extended when specific manipulation tasks are defined.
    """
    # Neutral reward (zero) - no reward signal during data collection phase
    reward = RewTerm(
        func=mdp.compute_reward,
        weight=1.0,
    )


@configclass
class EventCfg:
    """Event configuration for environment resets and state changes
    
    Currently empty; events are registered in the EnvCfg's __post_init__ method
    using SimpleEventManager for custom reset logic.
    """
    pass


@configclass
class CustomMapG129Dex3WholebodyEnvCfg(ManagerBasedRLEnvCfg):
    """Complete environment configuration for G1 robot in custom warehouse map
    
    This configuration combines:
    - Custom warehouse scene (IH_ppw_v0)
    - G1 29-DoF robot with dex1 hands
    - Stereo vision system
    - Joint control interface
    - Minimal reward/termination (no RL yet)
    
    Suitable for teleoperation, imitation learning data collection, or manipulation research.
    """

    # 1. Scene settings
    scene: ObjectTableSceneCfg = ObjectTableSceneCfg(
        num_envs=1, # Pode aumentar para treinamento paralelo
        env_spacing=5.0,
        replicate_physics=True,
    )

    # 2. Basic settings
    observations: ObservationsCfg = ObservationsCfg()  # Observation configuration
    actions: ActionsCfg = ActionsCfg()  # Action configuration

    # 3. MDP settings
    terminations: TerminationsCfg = TerminationsCfg()  # Episode termination conditions
    events = EventCfg()  # Environment events (resets, etc.)
    commands = None  # No command interface for this task
    rewards: RewardsCfg = RewardsCfg()  # Reward signal (neutral for now)
    curriculum = None  # No curriculum learning

    def __post_init__(self):
        """Post initialization configuration for simulation and physics"""

        # Simulation settings
        self.decimation = 4  # Control frequency: 50 Hz (200 Hz / 4)
        self.episode_length_s = 120.0  # Episode duration: 2 minutes for data collection
        self.sim.dt = 0.005  # Simulation timestep: 5 ms

        # Contact forces sensor synchronization (CRITICAL for avoiding hangs)
        self.scene.contact_forces.update_period = self.sim.dt

        # Render and physics configuration
        self.sim.render_interval = self.decimation
        # self.sim.physx.bounce_threshold_velocity = 0.01
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 2**22
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 2**14
        self.sim.physx.enable_ccd = True
        # self.sim.physx.friction_correlation_distance = 0.00625

        # Physics material properties
        # self.sim.physics_material.static_friction = 1.0
        # self.sim.physics_material.dynamic_friction = 1.0
        # self.sim.physics_material.friction_combine_mode = "max"
        # self.sim.physics_material.restitution_combine_mode = "max"

        # Event manager for custom reset logic
        self.event_manager = SimpleEventManager()

        # Register reset event: reset robot to default pose
        self.event_manager.register(
            "reset_robot_self",
            SimpleEvent(
                func=lambda env: mdp.reset_scene_to_default(
                    env,
                    torch.arange(env.num_envs, device=env.device),
                )
            ),
        )
