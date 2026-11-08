# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import copy
import torch

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.envs import DirectMARLEnv, DirectMARLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.math import (
    quat_apply,
    quat_from_angle_axis,
    quat_from_euler_xyz,
    quat_rotate_inverse,
)

##
# Pre-defined configs
##
from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG  # isort: skip

from .three_team_bar import MeshHalfRoundLogCfg

# 杆沿世界 +x；机身绕 z 转 90°，机头朝 +y，与杆轴垂直（与原 ANYmal 双机布局一致）
_GO2_BAR_CARRY_YAW_QUAT_WXYZ = (0.70710678, 0.0, 0.0, 0.70710678)

# Unitree Go2：4 腿 × (hip, thigh, calf) = 12 个驱动关节，与 ANYmal 12-DoF 腿同维。
# 观测/动作按 ``robot.data.joint_pos`` 全关节维数拼接，不依赖关节命名顺序。
GO2_NUM_JOINTS = 12

# reset 日志：内部 reward 键 → 中文 TensorBoard / 控制台名
_SPEED_EPISODE_REWARD_LABELS_CN: dict[str, str] = {
    "fall_penalty": "摔倒惩罚",
    "track_lin_vel_xy_exp": "法向速度跟踪",
    "v_forward_wrong_sign_penalty": "法向符号惩罚",
    "v_forward_magnitude_penalty": "前进法向幅值跟踪惩罚",
    "track_lin_vel_y_exp": "沿轴速度跟踪",
    "track_ang_vel_z_exp": "偏航角速度跟踪",
    "ang_vel_yaw_wrong_sign_penalty": "偏航符号惩罚",
    "ang_vel_yaw_magnitude_penalty": "偏航幅值跟踪惩罚",
    "v_along_only_wrong_sign_penalty": "沿轴符号惩罚",
    "v_along_magnitude_penalty": "侧移沿轴幅值跟踪惩罚",
    "straight_cross_v_along_leak_penalty": "直行沿轴泄漏惩罚",
    "straight_cross_yaw_leak_penalty": "直行偏航泄漏惩罚",
    "along_cross_v_forward_leak_penalty": "侧移法向泄漏惩罚",
    "along_cross_yaw_leak_penalty": "侧移偏航泄漏惩罚",
    "bar_com_robot_mid_offset_penalty": "杆质心双机连线中点偏差惩罚",
    "still_cross_v_forward_leak_penalty": "静止法向泄漏惩罚",
    "still_cross_v_along_leak_penalty": "静止沿轴泄漏惩罚",
    "still_cross_yaw_leak_penalty": "静止偏航泄漏惩罚",
    "track_bar_pos_z": "杆高度跟踪",
}


def _speed_cn_reward_label(key: str) -> str:
    return _SPEED_EPISODE_REWARD_LABELS_CN.get(key, key)


def _multi_agent_go2_obs_dim(num_joints: int) -> int:
    """单 agent 观测维：本体 13 + 关节/上步动作 3×num_joints + 任务 11。

    本体 13 = 线速度(3) + 角速度(3) + 重力(3) + 指令(4)；
    指令为杆任务：v_forward（垂直当前原木轴的法向线速度）、ω_yaw、v_along（沿原木轴方向线速度）、z 目标高度。
    """
    proprio = 13 + 3 * num_joints
    task = 4 + 3 + 3 + 1  # teammate_rel, log_com_b, log_axis_b, bar_roll
    return proprio + task


# configclass 类体内 dict 推导不能引用同类字段，须在模块级先算好
GO2_OBS_DIM = _multi_agent_go2_obs_dim(GO2_NUM_JOINTS)


def _sync_robot_action_obs_spaces(cfg: Go2MultiAgentSpeedFlatEnvCfg, num_joints: int = GO2_NUM_JOINTS) -> None:
    """由 Go2 关节数写回 action / observation space（与 ``_get_observations`` 拼接一致）。"""
    obs_dim = _multi_agent_go2_obs_dim(num_joints)
    cfg.action_space = num_joints
    cfg.action_spaces = {f"robot_{i}": num_joints for i in range(len(cfg.possible_agents))}
    cfg.observation_space = obs_dim
    cfg.observation_spaces = {agent: obs_dim for agent in cfg.possible_agents}


def _sync_half_round_log_spawn_flat(cfg: Go2MultiAgentSpeedFlatEnvCfg) -> None:
    """与三队任务一致：按 ``bar_length`` / ``log_cross_section_radius`` 写回单根原木 spawn 尺寸。"""
    hl = 0.5 * float(cfg.bar_length)
    r_opt = getattr(cfg, "log_cross_section_radius", None)
    R = float(r_opt) if r_opt is not None else hl
    sp = cfg.cfg_rec_prism.spawn
    if isinstance(sp, MeshHalfRoundLogCfg):
        sp.half_length = hl
        sp.cross_section_radius = R


@configclass
class EventCfg:
    """Configuration for randomization."""

    physics_material_0 = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot_0", body_names=".*"),
            "static_friction_range": (0.8, 0.8),
            "dynamic_friction_range": (0.6, 0.6),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )

    physics_material_1 = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot_1", body_names=".*"),
            "static_friction_range": (0.8, 0.8),
            "dynamic_friction_range": (0.6, 0.6),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )

    # 双机负载需对称：关闭各机独立基座增重，避免一侧容量/动力学不一致
    add_base_mass_0 = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot_0", body_names="base"),
            "mass_distribution_params": (0.0, 0.0),
            "operation": "add",
        },
    )

    add_base_mass_1 = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot_1", body_names="base"),
            "mass_distribution_params": (0.0, 0.0),
            "operation": "add",
        },
    )


def define_markers() -> VisualizationMarkers:
    marker_cfg = VisualizationMarkersCfg(
        prim_path="/Visuals/myMarkers",
        markers={
            "sphere1": sim_utils.SphereCfg(
                radius=0.1,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.0, 0.0)),
            ),
            "sphere2": sim_utils.SphereCfg(
                radius=0.1,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 1.0)),
            ),
            "arrow1": sim_utils.UsdFileCfg(
                usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/UIElements/arrow_x.usd",
                scale=(1.0, 0.35, 0.35),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.0, 0.0)),
            ),
            "arrow2": sim_utils.UsdFileCfg(
                usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/UIElements/arrow_x.usd",
                scale=(1.0, 0.35, 0.35),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 1.0)),
            ),
        },
    )
    return VisualizationMarkers(marker_cfg)


@configclass
class Go2MultiAgentSpeedFlatEnvCfg(DirectMARLEnvCfg):
    # env
    episode_length_s = 30.0
    decimation = 4
    action_scale = 0.25
    # 由 ``_sync_robot_action_obs_spaces`` 在 ``__post_init__`` 中按 Go2 关节数写入（12 / 60）
    action_space = GO2_NUM_JOINTS
    action_spaces = {f"robot_{i}": GO2_NUM_JOINTS for i in range(2)}
    observation_space = GO2_OBS_DIM
    observation_spaces = {f"robot_{i}": GO2_OBS_DIM for i in range(2)}
    # MAPPO 等中心化 critic：state = 各 agent 观测按 possible_agents 顺序拼接（见 DirectMARLEnv.state）
    state_space = -1
    state_spaces = {f"robot_{i}": -1 for i in range(2)}
    possible_agents = ["robot_0", "robot_1"]

    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 200,
        render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )

    # scene
    # 双机+杆；间距过小邻 env 易互撞/干扰（filter_collisions 已开，仍需足够 env_spacing）
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=1, env_spacing=10.0, replicate_physics=True)

    # events
    events: EventCfg = EventCfg()

    # robot (Unitree Go2)
    # init_state.pos 为基座原点（局部 env）；z 需与默认站立关节角匹配，使足端贴地（0.4 常略悬空）
    robot_0: ArticulationCfg = UNITREE_GO2_CFG.replace(prim_path="/World/envs/env_.*/Robot_0")
    robot_0.init_state.rot = _GO2_BAR_CARRY_YAW_QUAT_WXYZ
    robot_0.init_state.pos = (-0.55, 0.0, 0.32)
    # 后腿大腿（髋俯仰）：增大 → 大腿向下压、后足更易贴地（默认 1.0；勿改 *_calf_joint）
    robot_0.init_state.joint_pos["R[L,R]_thigh_joint"] = 0.98

    robot_1: ArticulationCfg = UNITREE_GO2_CFG.replace(prim_path="/World/envs/env_.*/Robot_1")
    robot_1.init_state.rot = _GO2_BAR_CARRY_YAW_QUAT_WXYZ
    robot_1.init_state.pos = (0.55, 0.0, 0.32)
    robot_1.init_state.joint_pos["R[L,R]_thigh_joint"] = 0.98

    # 半圆截面原木：尺寸按 Go2 体长缩放（原 5 m 杆对 Go2 过大）
    bar_length: float = 2
    log_cross_section_radius: float | None = 0.10

    cfg_rec_prism = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Object",
        spawn=MeshHalfRoundLogCfg(
            half_length=0.5 * bar_length,
            cross_section_radius=(
                float(log_cross_section_radius) if log_cross_section_radius is not None else (0.1 * bar_length)
            ),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=8),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.5,
                dynamic_friction=1.5,
                restitution=0.0,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.52, 0.32, 0.14)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.39), rot=(1.0, 0.0, 0.0, 0.0)),
    )

    # 杆法向线速度 v_forward / 沿轴 v_along / 偏航角速度 ω_yaw：``scale * exp(-error / sigma) * step_dt``
    lin_vel_xy_reward_scale = 1.0
    lin_vel_y_reward_scale = 2.0
    ang_vel_z_reward_scale = 1.0
    # v_forward 指令非 0 且实际法向速度与指令反向则每步固定惩罚（指令为 0 时不惩罚）
    v_forward_wrong_sign_penalty: float = 0.0
    # 前进模式：法向速度幅值 L2 跟踪，-scale * (v_forward - cmd)^2 * step_dt，精确到离散档 0.5/1.0
    v_forward_magnitude_scale: float = 20.0
    # ω_yaw 指令非零且实际角速度与指令反向则每步固定惩罚（指令为 0 时不惩罚）
    ang_vel_yaw_wrong_sign_penalty: float = 0.0
    # 前进且 ω_yaw≠0：幅值 L2 跟踪，-scale * (ω_yaw - cmd)^2 * step_dt，精确约束到 ±command_yaw_rate_max
    ang_vel_yaw_magnitude_scale: float = 20
    # 纯侧移指令时 v_along 符号与指令相反则每步固定惩罚（非纯侧移不罚）
    v_along_only_wrong_sign_penalty: float = 0.0
    # 纯侧移模式：沿轴速度幅值 L2 跟踪，-scale * (v_along - cmd)^2 * step_dt，精确到 ±command_v_along_max
    v_along_magnitude_scale: float = 20.0
    # 纯法向直行/倒车（v_along=0 且 ω_yaw=0）：惩罚沿轴泄漏与偏航泄漏，-scale * v^2 * step_dt
    straight_cross_v_along_leak_scale: float = 50.0
    straight_cross_yaw_leak_scale: float = 50.0
    # 纯沿轴（v_forward=0 且 ω_yaw=0）：惩罚法向泄漏与偏航泄漏
    along_cross_v_forward_leak_scale: float = 50.0
    along_cross_yaw_leak_scale: float = 50.0
    # 杆质心应在双机连线中点：水平面 ||log_com_xy - mid_xy||^2，-scale * step_dt（全程）
    bar_com_robot_mid_offset_scale: float = 30.0
    # 静止（v_forward=0 且 v_along=0 且 ω_yaw=0）：惩罚三轴泄漏
    still_cross_v_forward_leak_scale: float = 20.0
    still_cross_v_along_leak_scale: float = 20.0
    still_cross_yaw_leak_scale: float = 20.0
    lin_vel_tracking_sigma = 0.25
    lin_vel_y_tracking_sigma = 0.25
    ang_vel_tracking_sigma = 0.25
    # 杆 z：位置跟踪 -bar_z_pos_scale * (z_cmd - z_real)^2 * step_dt
    bar_z_pos_scale = 300.0
    # 机器人/杆摔倒且非 timeout 时，在 episode 终止步一次性施加（见 ``_get_rewards``）
    fall_penalty: float = -15.0

    # 速度指令采样模式（互斥，见 ``_sample_velocity_commands`` / ``_command_reward_masks``）：
    # 前进(v_forward∈{low,high}，ω_yaw∈{-ω_max,0,+ω_max}) | 纯轴向 | 倒车(连续) | 禁止(静止)
    command_forward_prob: float = 0.5
    # 法向前进离散两档（m/s，再乘课程 ``cmd_mag``）；高速/低速等概率
    command_v_forward_low: float = 0.5
    command_v_forward_high: float = 1.0
    # 法向前进时 ω_yaw=0（纯直行）的概率；其余左转/右转等分，角速度固定为 ±command_yaw_rate_max（不随课程缩放）
    command_forward_yaw_zero_prob: float = 0.5
    # 纯轴向：v_along∈{-command_v_along_max,+command_v_along_max} 等概率，v_forward=0，ω_yaw=0
    command_v_along_only_prob: float = 0.3
    command_v_along_max: float = 0.5
    # 倒车：v_forward<0 连续采样 uniform[0.5,1]×max×cmd_mag，ω_yaw=0，v_along=0
    command_reverse_prob: float = 0.1
    # 禁止(静止)：v_forward=0，ω_yaw=0，v_along=0
    command_stand_still_prob: float = 0.1
    # 周期重采样：各 env 独立；每次采指令时 50% 1s / 50% 3s
    command_resample_period_s_short: float = 1.0
    command_resample_period_s_long: float = 3.0
    command_resample_period_short_prob: float = 0.5
    command_schedule_min = 0.2
    command_schedule_steps = 0
    command_v_forward_max: float = 1
    command_yaw_rate_max: float = 0.5
    command_target_log_com_z: float = 0.375
    # play --debug / 有 GUI 时绘制速度箭头；headless 训练默认关闭
    command_debug_vis: bool = False

    bar_z_min_pos = 0.32
    robot_min_z_pos = 0.2
    max_bar_roll_angle_rad = 1.12

    def __post_init__(self) -> None:
        _sync_half_round_log_spawn_flat(self)
        self.command_target_log_com_z = float(self.cfg_rec_prism.init_state.pos[2])
        _sync_robot_action_obs_spaces(self)


class Go2MultiAgentSpeedBar(DirectMARLEnv):
    cfg: Go2MultiAgentSpeedFlatEnvCfg

    # 箭头沿 +x：实例 scale.x *= |v_xy| * _ARROW_SPEED_SCALE（v_forward 为 m/s，ω_yaw 为 rad/s）
    _ARROW_SPEED_SCALE = 3.0
    _ARROW_MIN_LEN_SCALE = 0.35
    _ARROW_Z_OFFSET_CMD = 0.28
    _ARROW_Z_OFFSET_COM = 0.38
    # ω_yaw：杆轴 + 侧；v_along：杆轴 - 侧；红=指令，青=实际
    _ARROW_AXIS_OFFSET_YAW = 0.35
    _ARROW_AXIS_OFFSET_ALONG = 0.35
    _ARROW_Z_OFFSET_YAW_CMD = 0.30
    _ARROW_Z_OFFSET_YAW_COM = 0.44
    _ARROW_Z_OFFSET_ALONG_CMD = 0.32
    _ARROW_Z_OFFSET_ALONG_COM = 0.42

    def __init__(self, cfg: Go2MultiAgentSpeedFlatEnvCfg, render_mode: str | None = None, **kwargs):
        _sync_half_round_log_spawn_flat(cfg)
        self._command_vis_from_play = bool(kwargs.get("debug", False))
        self.my_visualizer = None
        super().__init__(cfg, render_mode, **kwargs)
        # Joint position command (deviation from default joint positions)

        self.actions = {
            agent: torch.zeros(self.num_envs, action_space, device=self.device)
            for agent, action_space in self.cfg.action_spaces.items()
        }
        self.previous_actions = {
            agent: torch.zeros(self.num_envs, action_space, device=self.device)
            for agent, action_space in self.cfg.action_spaces.items()
        }
        # 杆任务指令 (v_forward, ω_yaw, v_along, z_target)；v_forward 垂直当前原木轴，v_along 沿原木轴
        self._commands = torch.zeros(self.num_envs, 4, device=self.device)
        self._cmd_stand_still = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._cmd_v_along_only = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._cmd_reverse = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._command_resample_period_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._command_step_counter = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._sample_command_resample_period_steps(
            torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        )

        # Logging
        self._episode_sums = {
            key: torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
            for key in [
                "fall_penalty",
                "track_lin_vel_xy_exp",
                "track_lin_vel_y_exp",
                "track_ang_vel_z_exp",
                "v_forward_wrong_sign_penalty",
                "v_forward_magnitude_penalty",
                "ang_vel_yaw_wrong_sign_penalty",
                "ang_vel_yaw_magnitude_penalty",
                "v_along_only_wrong_sign_penalty",
                "v_along_magnitude_penalty",
                "straight_cross_v_along_leak_penalty",
                "straight_cross_yaw_leak_penalty",
                "along_cross_v_forward_leak_penalty",
                "along_cross_yaw_leak_penalty",
                "bar_com_robot_mid_offset_penalty",
                "still_cross_v_forward_leak_penalty",
                "still_cross_v_along_leak_penalty",
                "still_cross_yaw_leak_penalty",
                "track_bar_pos_z",
            ]
        }

    def step(self, actions):
        # 避免 HARL 在非 reset 步重复读取上一帧 extras["log"]
        self.extras["log"] = {}
        return super().step(actions)

    def _setup_scene(self):
        # 勿用 ``"robot_" in key`` 在 cfg 键上筛机器人：会误匹配其他含 ``robot_`` 的字段。
        self.robots = {}
        self.height_scanners = {}
        self.object = RigidObject(self.cfg.cfg_rec_prism)
        self.scene.rigid_objects["object"] = self.object

        for agent_id in self.cfg.possible_agents:
            self.robots[agent_id] = Articulation(self.cfg.__dict__[agent_id])
            self.scene.articulations[agent_id] = self.robots[agent_id]

        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        # clone, filter, and replicate
        self.scene.clone_environments(copy_from_source=False)
        self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])
        if self._command_vis_from_play or bool(self.cfg.command_debug_vis) or self.sim.has_gui():
            self.my_visualizer = define_markers()
            self.my_visualizer.set_visibility(True)
        # add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor):
        self._maybe_resample_velocity_commands()
        # We need to process the actions for each scene independently
        self.processed_actions = copy.deepcopy(actions)
        for robot_id, robot in self.robots.items():
            self.actions[robot_id] = actions[robot_id].clone()
            self.processed_actions[robot_id] = (
                self.cfg.action_scale * self.actions[robot_id] + robot.data.default_joint_pos
            )

    def _apply_action(self):
        for robot_id, robot in self.robots.items():
            robot.set_joint_position_target(self.processed_actions[robot_id])

    def _get_observations(self) -> dict:
        self.previous_actions = copy.deepcopy(self.actions)

        log_pos_w = self.object.data.root_com_pos_w
        log_q_w = self.object.data.root_com_quat_w
        ex = torch.zeros(self.num_envs, 3, device=self.device, dtype=log_pos_w.dtype)
        ex[:, 0] = 1.0
        log_axis_w = quat_apply(log_q_w, ex)
        log_axis_w = log_axis_w / (torch.linalg.norm(log_axis_w, dim=-1, keepdim=True) + 1e-8)

        # 观测：v_forward, ω_yaw 为速度指令；z 目标减去 env_origins 的 z
        commands_obs = self._commands.clone()
        commands_obs[:, 3] = self._commands[:, 3] - self.scene.env_origins[:, 2]

        obs = {}
        for robot_id, robot in self.robots.items():
            mate_id = "robot_1" if robot_id == "robot_0" else "robot_0"
            teammate = self.robots[mate_id]
            rel_tm_w = teammate.data.root_com_pos_w - robot.data.root_com_pos_w
            tm_dist_xy = torch.linalg.norm(rel_tm_w[:, :2], dim=-1, keepdim=True)
            teammate_rel = torch.cat([rel_tm_w, tm_dist_xy], dim=-1)

            r_q = robot.data.root_com_quat_w
            log_com_b = quat_rotate_inverse(r_q, log_pos_w - robot.data.root_com_pos_w)
            log_axis_b = quat_rotate_inverse(r_q, log_axis_w)
            log_axis_b = log_axis_b / (torch.linalg.norm(log_axis_b, dim=-1, keepdim=True) + 1e-8)
            bar_roll = torch.abs(self.get_y_euler_from_quat(log_q_w)).unsqueeze(-1)

            obs[robot_id] = torch.cat(
                [
                    tensor
                    for tensor in (
                        robot.data.root_com_lin_vel_b,
                        robot.data.root_com_ang_vel_b,
                        robot.data.projected_gravity_b,
                        commands_obs,
                        robot.data.joint_pos - robot.data.default_joint_pos,
                        robot.data.joint_vel,
                        self.actions[robot_id],
                        teammate_rel,
                        log_com_b,
                        log_axis_b,
                        bar_roll,
                    )
                    if tensor is not None
                ],
                dim=-1,
            )
        return obs

    def get_y_euler_from_quat(self, quaternion):
        w, x, y, z = quaternion[:, 0], quaternion[:, 1], quaternion[:, 2], quaternion[:, 3]
        y_euler_angle = torch.arcsin(2 * (w * y - z * x))
        return y_euler_angle

    def _log_axis_xy_w(self) -> torch.Tensor:
        """原木轴向在水平面的单位向量（世界系）。"""
        ex = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float32)
        ex[:, 0] = 1.0
        axis_w = quat_apply(self.object.data.root_com_quat_w, ex)
        axis_xy = axis_w[:, :2]
        return axis_xy / (torch.linalg.norm(axis_xy, dim=-1, keepdim=True) + 1e-8)

    def _perp_xy_from_axis(self, axis_xy: torch.Tensor) -> torch.Tensor:
        """轴的法向（水平面，绕 z 左手转 90°）。"""
        return torch.stack([-axis_xy[:, 1], axis_xy[:, 0]], dim=-1)

    def _log_com_robots_midpoint_offset_xy(self) -> torch.Tensor:
        """杆质心相对双机质心连线中点在水平面的偏移；理想抬杆时为零向量。"""
        r0_xy = self.robots["robot_0"].data.root_com_pos_w[:, :2]
        r1_xy = self.robots["robot_1"].data.root_com_pos_w[:, :2]
        mid_xy = 0.5 * (r0_xy + r1_xy)
        log_xy = self.object.data.root_com_pos_w[:, :2]
        return log_xy - mid_xy

    def _v_forward_scalar(self, vel_xy: torch.Tensor, perp_xy: torch.Tensor) -> torch.Tensor:
        """速度在原木法向上的标量分量 v_forward。"""
        return torch.sum(vel_xy * perp_xy, dim=-1)

    def _v_along_axis_scalar(self, vel_xy: torch.Tensor, axis_xy: torch.Tensor) -> torch.Tensor:
        """速度沿原木轴方向的标量分量 v_along。"""
        return torch.sum(vel_xy * axis_xy, dim=-1)

    def _xy_from_v_forward(self, v_forward: torch.Tensor, perp_xy: torch.Tensor) -> torch.Tensor:
        return v_forward.unsqueeze(-1) * perp_xy

    def _xy_from_v_along(self, v_along: torch.Tensor, axis_xy: torch.Tensor) -> torch.Tensor:
        """沿原木轴 v_along 的 xy 示意向量。"""
        return v_along.unsqueeze(-1) * axis_xy

    def _xy_from_omega_yaw(self, omega_yaw: torch.Tensor, perp_xy: torch.Tensor) -> torch.Tensor:
        """绕 z 的 ω_yaw 切向示意向量（+ω 沿 perp_xy，与 root_ang_vel_w[:, 2] 一致）。"""
        return omega_yaw.unsqueeze(-1) * perp_xy

    def _resolve_xy_velocity_arrow(
        self, xy_velocity: torch.Tensor, default_scale: tuple[float, float, float]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """将 xy 速度转为箭头朝向（绕 z 偏航）与沿 +x 的缩放（长度 ∝ 速度大小）。"""
        n = xy_velocity.shape[0]
        scale = torch.tensor(default_scale, device=self.device, dtype=xy_velocity.dtype).repeat(n, 1)
        speed = torch.linalg.norm(xy_velocity, dim=1)
        scale[:, 0] *= torch.clamp(speed * self._ARROW_SPEED_SCALE, min=self._ARROW_MIN_LEN_SCALE)

        heading = torch.atan2(xy_velocity[:, 1], xy_velocity[:, 0])
        # 速度近零时默认朝 +y，避免与沿 +x 放置的原木重合而不可见
        heading = torch.where(
            speed > 1e-6,
            heading,
            torch.full_like(heading, 0.5 * torch.pi),
        )
        zeros = torch.zeros_like(heading)
        return scale, quat_from_euler_xyz(zeros, zeros, heading)

    def _draw_markers(self) -> None:
        """可视化：杆质心、z 目标；质心处 v_forward 红/青；杆轴 - 侧 v_along 红/青；杆轴 + 侧 ω_yaw 红/青。"""
        if not self.my_visualizer.is_visible():
            self.my_visualizer.set_visibility(True)

        n = self.num_envs
        bar_pos = self.object.data.root_com_pos_w.clone()
        target_pos = torch.stack(
            [
                bar_pos[:, 0],
                bar_pos[:, 1],
                self._commands[:, 3],
            ],
            dim=-1,
        )
        axis_xy = self._log_axis_xy_w()
        perp_xy = self._perp_xy_from_axis(axis_xy)
        cmd_vf_xy = self._xy_from_v_forward(self._commands[:, 0], perp_xy)
        com_v_forward = self._v_forward_scalar(self.object.data.root_com_lin_vel_w[:, :2], perp_xy)
        com_vf_xy = self._xy_from_v_forward(com_v_forward, perp_xy)

        com_v_along = self._v_along_axis_scalar(self.object.data.root_com_lin_vel_w[:, :2], axis_xy)
        cmd_va_xy = self._xy_from_v_along(self._commands[:, 2], axis_xy)
        com_va_xy = self._xy_from_v_along(com_v_along, axis_xy)

        com_omega_yaw = self.object.data.root_ang_vel_w[:, 2]
        cmd_yaw_xy = self._xy_from_omega_yaw(self._commands[:, 1], perp_xy)
        com_yaw_xy = self._xy_from_omega_yaw(com_omega_yaw, perp_xy)

        default_arrow_scale = self.my_visualizer.cfg.markers["arrow1"].scale
        cmd_vf_scale, cmd_vf_quat = self._resolve_xy_velocity_arrow(cmd_vf_xy, default_arrow_scale)
        com_vf_scale, com_vf_quat = self._resolve_xy_velocity_arrow(com_vf_xy, default_arrow_scale)
        cmd_va_scale, cmd_va_quat = self._resolve_xy_velocity_arrow(cmd_va_xy, default_arrow_scale)
        com_va_scale, com_va_quat = self._resolve_xy_velocity_arrow(com_va_xy, default_arrow_scale)
        cmd_yaw_scale, cmd_yaw_quat = self._resolve_xy_velocity_arrow(cmd_yaw_xy, default_arrow_scale)
        com_yaw_scale, com_yaw_quat = self._resolve_xy_velocity_arrow(com_yaw_xy, default_arrow_scale)

        # play / 调试：env_0 法向 / 沿轴 / 偏航
        self.extras["bar_vel_vis"] = {
            "cmd_v_forward_mps_env0": float(self._commands[0, 0].item()),
            "com_v_forward_mps_env0": float(com_v_forward[0].item()),
            "cmd_v_along_mps_env0": float(self._commands[0, 2].item()),
            "com_v_along_mps_env0": float(com_v_along[0].item()),
            "cmd_omega_yaw_rads_env0": float(self._commands[0, 1].item()),
            "com_omega_yaw_rads_env0": float(com_omega_yaw[0].item()),
        }

        cmd_vf_anchor = bar_pos.clone()
        cmd_vf_anchor[:, 2] += self._ARROW_Z_OFFSET_CMD
        com_vf_anchor = bar_pos.clone()
        com_vf_anchor[:, 2] += self._ARROW_Z_OFFSET_COM

        yaw_xy = bar_pos[:, :2] + axis_xy * float(self._ARROW_AXIS_OFFSET_YAW)
        cmd_yaw_anchor = bar_pos.clone()
        cmd_yaw_anchor[:, :2] = yaw_xy
        cmd_yaw_anchor[:, 2] += self._ARROW_Z_OFFSET_YAW_CMD
        com_yaw_anchor = bar_pos.clone()
        com_yaw_anchor[:, :2] = yaw_xy
        com_yaw_anchor[:, 2] += self._ARROW_Z_OFFSET_YAW_COM

        along_xy = bar_pos[:, :2] - axis_xy * float(self._ARROW_AXIS_OFFSET_ALONG)
        cmd_va_anchor = bar_pos.clone()
        cmd_va_anchor[:, :2] = along_xy
        cmd_va_anchor[:, 2] += self._ARROW_Z_OFFSET_ALONG_CMD
        com_va_anchor = bar_pos.clone()
        com_va_anchor[:, :2] = along_xy
        com_va_anchor[:, 2] += self._ARROW_Z_OFFSET_ALONG_COM

        # 0/1 球；2/3 质心 v_forward；4/5 杆轴 - 侧 v_along；6/7 杆轴 + 侧 ω_yaw（红指令、青实际）
        marker_ids = torch.concat(
            [
                torch.zeros(n, dtype=torch.long, device=self.device),
                torch.ones(n, dtype=torch.long, device=self.device),
                torch.full((n,), 2, dtype=torch.long, device=self.device),
                torch.full((n,), 3, dtype=torch.long, device=self.device),
                torch.full((n,), 2, dtype=torch.long, device=self.device),
                torch.full((n,), 3, dtype=torch.long, device=self.device),
                torch.full((n,), 2, dtype=torch.long, device=self.device),
                torch.full((n,), 3, dtype=torch.long, device=self.device),
            ],
            dim=0,
        )
        marker_locations = torch.concat(
            [
                bar_pos,
                target_pos,
                cmd_vf_anchor,
                com_vf_anchor,
                cmd_va_anchor,
                com_va_anchor,
                cmd_yaw_anchor,
                com_yaw_anchor,
            ],
            dim=0,
        )
        marker_scales = torch.concat(
            [
                torch.ones((2 * n, 3), device=self.device),
                cmd_vf_scale,
                com_vf_scale,
                cmd_va_scale,
                com_va_scale,
                cmd_yaw_scale,
                com_yaw_scale,
            ],
            dim=0,
        )
        marker_orientations = torch.concat(
            [
                quat_from_angle_axis(
                    torch.zeros(2 * n, device=self.device),
                    torch.tensor([0.0, 0.0, 1.0], device=self.device),
                ),
                cmd_vf_quat,
                com_vf_quat,
                cmd_va_quat,
                com_va_quat,
                cmd_yaw_quat,
                com_yaw_quat,
            ],
            dim=0,
        )
        self.my_visualizer.visualize(
            marker_locations, marker_orientations, scales=marker_scales, marker_indices=marker_ids
        )

    _CMD_ACTIVE_EPS = 1e-6

    def _command_reward_masks(
        self,
        cmd_v_forward: torch.Tensor,
        cmd_yaw: torch.Tensor,
        cmd_v_along: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """与 ``_sample_velocity_commands`` 四种模式对齐的奖励/惩罚激活掩码。

        三轴跟踪奖励始终开启：未采样的分量指令为 0，仍 shaping 到 0（纯侧移约束 v_forward/ω_yaw，
        零偏航前进约束 ω_yaw，前进/倒车/静止约束 v_along 等）。符号惩罚仍仅在非零指令时生效。

        交叉轴泄漏（L2）：纯法向直行/倒车（``v_along≈0`` 且 ``ω_yaw≈0``）罚 ``v_along``/``ω_yaw``；
        纯沿轴（``v_forward≈0`` 且 ``ω_yaw≈0``）罚 ``v_forward``/``ω_yaw``；
        静止（三轴指令≈0）罚 ``v_forward``/``v_along``/``ω_yaw``。
        """
        stand = self._cmd_stand_still
        vy_only = self._cmd_v_along_only
        reverse = self._cmd_reverse
        forward = ~(stand | vy_only | reverse)
        all_modes = stand | vy_only | reverse | forward
        cmd_along_idle = torch.abs(cmd_v_along) <= self._CMD_ACTIVE_EPS
        cmd_yaw_idle = torch.abs(cmd_yaw) <= self._CMD_ACTIVE_EPS
        cmd_vf_idle = torch.abs(cmd_v_forward) <= self._CMD_ACTIVE_EPS

        return {
            "track_vf": all_modes,
            "track_va": all_modes,
            "track_yaw": all_modes,
            # 倒车/前进：法向速度符号惩罚；纯侧移/静止不罚
            "vf_wrong_sign": (forward | reverse) & (torch.abs(cmd_v_forward) > self._CMD_ACTIVE_EPS),
            # 前进模式：法向速度幅值 L2 跟踪（精确到离散档 command_v_forward_low/high）
            "vf_magnitude_track": forward & (cmd_v_forward > self._CMD_ACTIVE_EPS),
            # 纯侧移：沿轴符号惩罚
            "va_wrong_sign": vy_only & (torch.abs(cmd_v_along) > self._CMD_ACTIVE_EPS),
            # 纯侧移：沿轴速度幅值 L2 跟踪（精确到 ±command_v_along_max）
            "va_magnitude_track": vy_only & (torch.abs(cmd_v_along) > self._CMD_ACTIVE_EPS),
            # 前进且 ω_yaw≠0：偏航符号惩罚
            "yaw_wrong_sign": forward & (torch.abs(cmd_yaw) > self._CMD_ACTIVE_EPS),
            # 前进且 ω_yaw≠0：幅值 L2 跟踪（精确到 ±command_yaw_rate_max）
            "yaw_magnitude_track": forward & (torch.abs(cmd_yaw) > self._CMD_ACTIVE_EPS),
            # 纯法向直行/倒车：不该有沿轴与偏航运动
            "straight_pure_vf": (forward | reverse) & cmd_along_idle & cmd_yaw_idle,
            # 纯沿轴：不该有法向与偏航运动
            "along_pure_va": vy_only & cmd_vf_idle & cmd_yaw_idle,
            # 静止：三轴均不应有运动
            "stand_still": stand,
        }

    def _get_rewards(self) -> dict:
        if self.my_visualizer is not None:
            self._draw_markers()

        log_pos = self.object.data.root_com_pos_w
        log_vel_w = self.object.data.root_com_lin_vel_w
        log_ang_vel_w = self.object.data.root_ang_vel_w

        axis_xy = self._log_axis_xy_w()
        perp_xy = self._perp_xy_from_axis(axis_xy)
        v_forward = self._v_forward_scalar(log_vel_w[:, :2], perp_xy)
        cmd_v_forward = self._commands[:, 0]
        cmd_yaw = self._commands[:, 1]
        cmd_v_along = self._commands[:, 2]
        masks = self._command_reward_masks(cmd_v_forward, cmd_yaw, cmd_v_along)

        v_forward_error = torch.square(cmd_v_forward - v_forward)
        lin_vel_error_mapped = torch.exp(-v_forward_error / float(self.cfg.lin_vel_tracking_sigma))
        r_lin_vel_xy = (
            lin_vel_error_mapped * float(self.cfg.lin_vel_xy_reward_scale) * self.step_dt * masks["track_vf"].float()
        )

        vf_wrong_sign = ((cmd_v_forward > 0.0) & (v_forward < 0.0)) | (
            (cmd_v_forward < 0.0) & (v_forward > 0.0)
        )
        r_vf_wrong_sign = (
            -vf_wrong_sign.float() * float(self.cfg.v_forward_wrong_sign_penalty) * masks["vf_wrong_sign"].float()
        )
        r_vf_magnitude = (
            -torch.square(v_forward - cmd_v_forward)
            * float(self.cfg.v_forward_magnitude_scale)
            * self.step_dt
            * masks["vf_magnitude_track"].float()
        )

        # 杆沿原木轴方向线速度 v_along
        v_along = self._v_along_axis_scalar(log_vel_w[:, :2], axis_xy)
        v_along_error = torch.square(cmd_v_along - v_along)
        lin_vel_y_error_mapped = torch.exp(-v_along_error / float(self.cfg.lin_vel_y_tracking_sigma))
        r_lin_vel_y = (
            lin_vel_y_error_mapped * float(self.cfg.lin_vel_y_reward_scale) * self.step_dt * masks["track_va"].float()
        )

        # 杆偏航角速度 ω_yaw
        omega_yaw = log_ang_vel_w[:, 2]
        yaw_rate_error = torch.square(cmd_yaw - omega_yaw)
        yaw_rate_error_mapped = torch.exp(-yaw_rate_error / float(self.cfg.ang_vel_tracking_sigma))
        r_ang_vel_z = (
            yaw_rate_error_mapped * float(self.cfg.ang_vel_z_reward_scale) * self.step_dt * masks["track_yaw"].float()
        )

        # ω_yaw 符号惩罚：指令 0 不罚；指令 + 且实际 < 0，或指令 - 且实际 > 0
        wrong_sign = ((cmd_yaw > 0.0) & (omega_yaw < 0.0)) | ((cmd_yaw < 0.0) & (omega_yaw > 0.0))
        r_yaw_wrong_sign = (
            -wrong_sign.float() * float(self.cfg.ang_vel_yaw_wrong_sign_penalty) * masks["yaw_wrong_sign"].float()
        )
        r_yaw_magnitude = (
            -torch.square(omega_yaw - cmd_yaw)
            * float(self.cfg.ang_vel_yaw_magnitude_scale)
            * self.step_dt
            * masks["yaw_magnitude_track"].float()
        )

        # 纯侧移 v_along 符号惩罚
        vy_wrong_sign = ((cmd_v_along > 0.0) & (v_along < 0.0)) | ((cmd_v_along < 0.0) & (v_along > 0.0))
        r_v_along_wrong_sign = (
            -vy_wrong_sign.float() * float(self.cfg.v_along_only_wrong_sign_penalty) * masks["va_wrong_sign"].float()
        )
        r_va_magnitude = (
            -torch.square(v_along - cmd_v_along)
            * float(self.cfg.v_along_magnitude_scale)
            * self.step_dt
            * masks["va_magnitude_track"].float()
        )

        straight_pure = masks["straight_pure_vf"].float()
        along_pure = masks["along_pure_va"].float()
        r_straight_va_leak = (
            -torch.square(v_along)
            * float(self.cfg.straight_cross_v_along_leak_scale)
            * self.step_dt
            * straight_pure
        )
        r_straight_yaw_leak = (
            -torch.square(omega_yaw)
            * float(self.cfg.straight_cross_yaw_leak_scale)
            * self.step_dt
            * straight_pure
        )
        r_along_vf_leak = (
            -torch.square(v_forward)
            * float(self.cfg.along_cross_v_forward_leak_scale)
            * self.step_dt
            * along_pure
        )
        r_along_yaw_leak = (
            -torch.square(omega_yaw)
            * float(self.cfg.along_cross_yaw_leak_scale)
            * self.step_dt
            * along_pure
        )
        offset_xy = self._log_com_robots_midpoint_offset_xy()
        r_bar_mid_offset = (
            -torch.sum(torch.square(offset_xy), dim=-1)
            * float(self.cfg.bar_com_robot_mid_offset_scale)
            * self.step_dt
        )

        still = masks["stand_still"].float()
        r_still_vf_leak = (
            -torch.square(v_forward)
            * float(self.cfg.still_cross_v_forward_leak_scale)
            * self.step_dt
            * still
        )
        r_still_va_leak = (
            -torch.square(v_along)
            * float(self.cfg.still_cross_v_along_leak_scale)
            * self.step_dt
            * still
        )
        r_still_yaw_leak = (
            -torch.square(omega_yaw)
            * float(self.cfg.still_cross_yaw_leak_scale)
            * self.step_dt
            * still
        )

        # 杆 z 位置：-bar_z_pos_scale * (z_cmd - z_real)^2
        dz = self._commands[:, 3] - log_pos[:, 2]
        r_pos_z = -torch.square(dz) * float(self.cfg.bar_z_pos_scale) * self.step_dt

        robot_fallen = self._get_robot_fallen()
        bar_fallen = self._get_bar_fallen()
        time_out = self._get_timeouts()
        fall_terminated = torch.logical_or(robot_fallen, bar_fallen) & ~time_out
        r_fall = torch.zeros(self.num_envs, device=self.device, dtype=log_pos.dtype)
        r_fall[fall_terminated] = float(self.cfg.fall_penalty)

        rewards = {
            "fall_penalty": r_fall,
            "track_lin_vel_xy_exp": r_lin_vel_xy,
            "v_forward_wrong_sign_penalty": r_vf_wrong_sign,
            "v_forward_magnitude_penalty": r_vf_magnitude,
            "track_lin_vel_y_exp": r_lin_vel_y,
            "track_ang_vel_z_exp": r_ang_vel_z,
            "ang_vel_yaw_wrong_sign_penalty": r_yaw_wrong_sign,
            "ang_vel_yaw_magnitude_penalty": r_yaw_magnitude,
            "v_along_only_wrong_sign_penalty": r_v_along_wrong_sign,
            "v_along_magnitude_penalty": r_va_magnitude,
            "straight_cross_v_along_leak_penalty": r_straight_va_leak,
            "straight_cross_yaw_leak_penalty": r_straight_yaw_leak,
            "along_cross_v_forward_leak_penalty": r_along_vf_leak,
            "along_cross_yaw_leak_penalty": r_along_yaw_leak,
            "bar_com_robot_mid_offset_penalty": r_bar_mid_offset,
            "still_cross_v_forward_leak_penalty": r_still_vf_leak,
            "still_cross_v_along_leak_penalty": r_still_va_leak,
            "still_cross_yaw_leak_penalty": r_still_yaw_leak,
            "track_bar_pos_z": r_pos_z,
        }
        reward = torch.sum(torch.stack(list(rewards.values())), dim=0)

        # Logging
        for key, value in rewards.items():
            self._episode_sums[key] += value

        return {"robot_0": reward, "robot_1": reward}

    def _get_robot_fallen(self):
        agent_dones = []

        for _, robot in self.robots.items():
            died = robot.data.root_com_pos_w[:, 2].view(-1) < self.cfg.robot_min_z_pos
            agent_dones.append(died)

        return torch.any(torch.stack(agent_dones), dim=0)

    def _get_bar_fallen(self):
        bar_z_pos = self.object.data.body_com_pos_w[:, :, 2].view(-1)
        bar_roll_angle = torch.abs(self.get_y_euler_from_quat(self.object.data.root_com_quat_w))

        bar_angle_maxes = bar_roll_angle > self.cfg.max_bar_roll_angle_rad
        bar_fallen = bar_z_pos < self.cfg.bar_z_min_pos

        return torch.logical_or(bar_angle_maxes, bar_fallen)

    def _get_timeouts(self):
        return self.episode_length_buf >= self.max_episode_length - 1

    def _get_dones(self) -> tuple[dict, dict]:
        time_out = self._get_timeouts()
        robot_fallen = self._get_robot_fallen()
        bar_fallen = self._get_bar_fallen()

        terminated = torch.logical_or(robot_fallen, bar_fallen)

        return {key: terminated for key in self.robots.keys()}, {key: time_out for key in self.robots.keys()}

    def _maybe_resample_velocity_commands(self) -> None:
        """按各 env 当前周期（1s 或 3s）到期后重新采样杆速指令与下一周期。"""
        due = self._command_step_counter >= self._command_resample_period_steps
        if torch.any(due):
            due_ids = due.nonzero(as_tuple=False).view(-1)
            self._sample_velocity_commands(due_ids)
            self._sample_command_resample_period_steps(due_ids)
            self._command_step_counter[due_ids] = 0
        self._command_step_counter += 1

    def _sample_command_resample_period_steps(self, env_ids: torch.Tensor) -> None:
        """为 ``env_ids`` 采样下一指令保持时长（步数）。"""
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        p_short = float(self.cfg.command_resample_period_short_prob)
        short_s = float(self.cfg.command_resample_period_s_short)
        long_s = float(self.cfg.command_resample_period_s_long)
        use_short = torch.rand(n, device=self.device) < p_short
        period_s = torch.where(
            use_short,
            torch.full((n,), short_s, device=self.device),
            torch.full((n,), long_s, device=self.device),
        )
        period_steps = torch.clamp(torch.round(period_s / float(self.step_dt)).long(), min=1)
        self._command_resample_period_steps[env_ids] = period_steps

    def _sample_velocity_commands(self, env_ids: torch.Tensor) -> None:
        """为 ``env_ids`` 随机采样 ``(v_forward, ω_yaw, v_along, z_target)``。"""
        if len(env_ids) == 0:
            return
        ramp = min(
            1.0,
            float(self.common_step_counter) / max(1, int(self.cfg.command_schedule_steps)),
        )
        cmd_mag = float(self.cfg.command_schedule_min) + (1.0 - float(self.cfg.command_schedule_min)) * ramp
        n_reset = len(env_ids)
        origins = self.scene.env_origins[env_ids]
        v_forward_max = float(self.cfg.command_v_forward_max) * cmd_mag
        p_forward = float(self.cfg.command_forward_prob)
        p_v_along_only = float(self.cfg.command_v_along_only_prob)
        p_reverse = float(self.cfg.command_reverse_prob)
        r = torch.rand(n_reset, device=self.device)
        forward_mask = r < p_forward
        vy_only_mask = (r >= p_forward) & (r < p_forward + p_v_along_only)
        reverse_mask = (r >= p_forward + p_v_along_only) & (r < p_forward + p_v_along_only + p_reverse)
        stand_still_mask = r >= p_forward + p_v_along_only + p_reverse

        vx = torch.zeros(n_reset, device=self.device)
        yaw = torch.zeros(n_reset, device=self.device)
        va = torch.zeros(n_reset, device=self.device)

        vf_low = float(self.cfg.command_v_forward_low) * cmd_mag
        vf_high = min(float(self.cfg.command_v_forward_high) * cmd_mag, v_forward_max)
        vf_low = min(vf_low, vf_high)
        vf_choices = torch.tensor([vf_low, vf_high], device=self.device)
        vf_idx = torch.randint(0, 2, (n_reset,), device=self.device)
        vx_mag = vf_choices[vf_idx]
        reverse_mag = torch.empty(n_reset, device=self.device).uniform_(0.5, 1.0) * v_forward_max
        vx = torch.where(forward_mask, vx_mag, vx)
        vx = torch.where(reverse_mask, -reverse_mag, vx)

        yaw_rate_max = float(self.cfg.command_yaw_rate_max)
        yaw_choices = torch.tensor([0.0, yaw_rate_max, -yaw_rate_max], device=self.device)
        p_yaw_zero = max(0.0, min(1.0, float(self.cfg.command_forward_yaw_zero_prob)))
        p_yaw_side = (1.0 - p_yaw_zero) / 2.0
        yaw_probs = torch.tensor([p_yaw_zero, p_yaw_side, p_yaw_side], device=self.device)
        yaw_idx = torch.multinomial(yaw_probs.unsqueeze(0).expand(n_reset, -1), num_samples=1).squeeze(-1)
        yaw_sample = yaw_choices[yaw_idx]
        yaw = torch.where(forward_mask, yaw_sample, yaw)

        va_mag = float(self.cfg.command_v_along_max)
        va_choices = torch.tensor([-va_mag, va_mag], device=self.device)
        va_idx = torch.randint(0, 2, (n_reset,), device=self.device)
        va_sample = va_choices[va_idx]
        va = torch.where(vy_only_mask, va_sample, va)

        self._commands[env_ids, 0] = vx
        self._commands[env_ids, 1] = yaw
        self._commands[env_ids, 2] = va
        self._cmd_stand_still[env_ids] = stand_still_mask
        self._cmd_v_along_only[env_ids] = vy_only_mask
        self._cmd_reverse[env_ids] = reverse_mask
        self._commands[env_ids, 3] = float(self.cfg.command_target_log_com_z) + origins[:, 2]

    def _reset_idx(self, env_ids: torch.Tensor):
        reset_env_ids = env_ids
        if len(reset_env_ids) == 0:
            return

        # 在 super()._reset_idx 清零 episode_length_buf 之前记录本局时长与终止原因
        episode_steps = self.episode_length_buf[reset_env_ids].to(dtype=torch.float32).clamp(min=1.0)
        episode_dur_s = episode_steps * self.step_dt
        robot_fallen = self._get_robot_fallen()[reset_env_ids]
        bar_fallen = self._get_bar_fallen()[reset_env_ids]
        time_out = self._get_timeouts()[reset_env_ids]
        log_vel = self.object.data.root_com_lin_vel_w[reset_env_ids]
        axis_xy = self._log_axis_xy_w()[reset_env_ids]
        perp_xy = self._perp_xy_from_axis(axis_xy)
        v_forward = self._v_forward_scalar(log_vel[:, :2], perp_xy)
        v_along = self._v_along_axis_scalar(log_vel[:, :2], axis_xy)
        v_forward_err = torch.abs(self._commands[reset_env_ids, 0] - v_forward)
        v_along_err = torch.abs(self._commands[reset_env_ids, 2] - v_along)

        super()._reset_idx(env_ids)

        object_default_state = self.object.data.default_root_state.clone()[reset_env_ids]
        object_default_state[:, 0:3] = object_default_state[:, 0:3] + self.scene.env_origins[reset_env_ids]
        self.object.write_root_state_to_sim(object_default_state, reset_env_ids)
        self.object.reset(reset_env_ids)

        for agent, _ in self.cfg.action_spaces.items():
            self.actions[agent][reset_env_ids] = 0.0
            self.previous_actions[agent][reset_env_ids] = 0.0

        self._sample_velocity_commands(reset_env_ids)
        self._sample_command_resample_period_steps(reset_env_ids)
        self._command_step_counter[reset_env_ids] = 0

        for _, robot in self.robots.items():
            env_ids = reset_env_ids
            if env_ids is None or len(env_ids) == self.num_envs:
                env_ids = robot._ALL_INDICES
            robot.reset(env_ids)
            if len(env_ids) == self.num_envs:
                # Spread out the resets to avoid spikes in training when many environments reset at a similar time
                self.episode_length_buf[:] = torch.randint_like(
                    self.episode_length_buf, high=int(self.max_episode_length)
                )

            # Reset robot state
            joint_pos = robot.data.default_joint_pos[env_ids]
            joint_vel = robot.data.default_joint_vel[env_ids]
            default_root_state = robot.data.default_root_state[env_ids]
            default_root_state[:, :3] += self._terrain.env_origins[env_ids]
            robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
            robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
            robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)
        # Logging（仅本步发生 reset 时写入；由 step() 在每步开头清空 extras["log"]）
        # 回合回报: 本局该项奖励总和（跨终止 env 取均值）
        extras: dict[str, float] = {
            "指标/平均法向速度误差_mps": float(torch.mean(v_forward_err).item()),
            "指标/平均沿轴速度误差_mps": float(torch.mean(v_along_err).item()),
            "指标/平均回合时长_s": float(torch.mean(episode_dur_s).item()),
            "指标/重置环境数": float(len(reset_env_ids)),
            "指标/机器狗摔倒比例": float(torch.mean(robot_fallen.float()).item()),
            "指标/杆摔倒比例": float(torch.mean(bar_fallen.float()).item()),
            "指标/超时比例": float(torch.mean(time_out.float()).item()),
        }
        for key in self._episode_sums.keys():
            label = _speed_cn_reward_label(key)
            episodic_sum = self._episode_sums[key][reset_env_ids]
            extras[f"回合回报/{label}"] = float(torch.mean(episodic_sum).item())
            self._episode_sums[key][reset_env_ids] = 0.0
        self.extras["log"] = extras
