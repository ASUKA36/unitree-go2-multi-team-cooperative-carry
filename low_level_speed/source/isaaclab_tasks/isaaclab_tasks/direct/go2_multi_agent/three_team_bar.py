# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""三队双机抬杠（平地）多智能体环境。

要点摘要：
- 6 个智能体（robot_0..5）、3 队、每队 2 台 ANYmal + 1 段**半圆截面原木**（平底贴背、轴向为局部 +x 的刚体网格）；平地 TerrainImporterCfg。
- 初始队形：等边三角形顶点布置（见 _triangle_team_layout）；原木**质心参考点**在队顶点，**平底**在局部 z=0、**圆弧**朝 +z；轴向沿切向；两机在质心两侧沿切向背负原木；机身绕 z 相对原木转 90° 使头朝内侧。
- 观测：本体 + 基座四元数 + 队友/本队杆相对量 + **本队杆 ±x 端**相对本机质心 (6) + 队间动态拓扑下的近邻特征（固定 k、带 mask）+ 外队原木 ±x 端相对本机质心 (12)；维度见 observation_spaces。
- CTDE：state_space=-1，critic 使用各 agent 观测拼接（DirectMARLEnv.state() 约定）。
- 奖励：队内共享（跟踪杆速、倾角稳定、队内间距、动作平滑）+ **三段闭合成环**：局部 ±x 端（平底上轴线两端）+ 目标邻接表 + 端距/朝向软项 + 队心径向一致性；队间「推开」惩罚默认关闭以免与合环冲突。
- 与 go2_multi_agent.py 的关系：后者是「双机单杆」Go2 基线；本文件是 ANYmal 三队扩展任务，二者独立注册不同 Gym id，无继承关系。
"""

from __future__ import annotations

import copy
import itertools
import math
from collections.abc import Callable

import numpy as np
import torch
import trimesh

import isaacsim.core.utils.prims as prim_utils
import isaaclab.sim as sim_utils
from isaaclab.sim.spawners.meshes.meshes import _spawn_mesh_geom_from_mesh
from isaaclab.sim.spawners.meshes.meshes_cfg import MeshCfg
from isaaclab.sim.utils import clone
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.envs import DirectMARLEnv, DirectMARLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply

from isaaclab_assets.robots.anymal import ANYMAL_C_CFG


def _build_half_round_log_trimesh(
    half_length: float,
    cross_section_radius: float,
    nx: int = 14,
    nphi: int = 22,
) -> trimesh.Trimesh:
    """半圆截面直原木：轴向为 +x，平底在 z=0（y∈[−R,R]），圆弧在 z≥0 的 (y,z) 半平面内。

    网格含：外弧面、平底矩形、两端半圆端盖；封闭水密，便于 USD Mesh 碰撞。
    """
    hl = float(half_length)
    R = float(cross_section_radius)
    if hl <= 0 or R <= 0:
        raise ValueError(f"half_length and cross_section_radius must be positive, got hl={hl}, R={R}")

    verts: list[list[float]] = []
    faces: list[list[int]] = []

    def add_v(x: float, y: float, z: float) -> int:
        verts.append([x, y, z])
        return len(verts) - 1

    # 外弧面：沿 x 与半圆角 phi∈[0,π]（z≥0）
    idx = [[0] * nphi for _ in range(nx)]
    denom_x = max(nx - 1, 1)
    denom_p = max(nphi - 1, 1)
    for i in range(nx):
        x = -hl + (2.0 * hl) * i / denom_x
        for j in range(nphi):
            phi = math.pi * j / denom_p
            y = R * math.cos(phi)
            z = R * math.sin(phi)
            idx[i][j] = add_v(x, y, z)

    for i in range(nx - 1):
        for j in range(nphi - 1):
            a, b, c, d = idx[i][j], idx[i + 1][j], idx[i + 1][j + 1], idx[i][j + 1]
            faces.append([a, b, c])
            faces.append([a, c, d])

    # 平底 z=0（矩形），法向 −z；四角与弧面底边顶点重合
    c00, c10, c11, c01 = idx[0][0], idx[nx - 1][0], idx[nx - 1][nphi - 1], idx[0][nphi - 1]
    faces.append([c00, c01, c11])
    faces.append([c00, c11, c10])

    # 端盖：半圆扇形，法向 ±x；中心取半圆面内一点
    z_hub = max(0.08 * R, 0.02)
    hub_neg = add_v(-hl, 0.0, z_hub)
    for j in range(nphi - 1):
        faces.append([hub_neg, idx[0][j], idx[0][j + 1]])

    hub_pos = add_v(hl, 0.0, z_hub)
    for j in range(nphi - 1):
        faces.append([hub_pos, idx[nx - 1][j + 1], idx[nx - 1][j]])

    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    m = trimesh.Trimesh(vertices=v, faces=f, process=False)
    if hasattr(m, "remove_duplicate_faces"):
        m.remove_duplicate_faces()
    m.remove_unreferenced_vertices()
    m.fix_normals()
    return m


@clone
def spawn_mesh_half_round_log(
    prim_path: str,
    cfg: MeshHalfRoundLogCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
):
    mesh = _build_half_round_log_trimesh(cfg.half_length, cfg.cross_section_radius, cfg.mesh_nx, cfg.mesh_nphi)
    _spawn_mesh_geom_from_mesh(prim_path, cfg, mesh, translation, orientation, None)
    return prim_utils.get_prim_at_path(prim_path)


@configclass
class MeshHalfRoundLogCfg(MeshCfg):
    """半圆截面原木（平底 + 半圆柱面 + 两端半圆盖）网格。"""

    func: Callable = spawn_mesh_half_round_log

    half_length: float = 2.0
    """轴向半长（局部 ±x 端距质心参考点各 half_length）。"""

    cross_section_radius: float = 2.0
    """横截面半圆半径 R；平底直径为 2R（局部 y 方向）。"""

    mesh_nx: int = 14
    """轴向网格分段数。"""
    mesh_nphi: int = 22
    """半圆弧分段数。"""


def _triangle_team_layout(
    team_robot_distance: float,
    circum_radius: float,
) -> list[
    tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float, float],
        tuple[float, float, float, float],
    ]
]:
    """几何：三队中心位于 xy 平面等边三角形顶点（外接圆半径 circum_radius）。

    每队：原木**参考点（局部原点）**在队顶点 (cx,cy)；原木局部 +x 对齐切向 (tx,ty)（**轴向**沿切向），
    平底在局部 z=0、圆弧朝 +z，平底法向经姿态对齐后近似指向竖直上方；两机沿切向分居参考点两侧；
    **机身 yaw 相对原木绕 z 转 90°**，使俯视下机体 +x 指向三角形**内侧**。

    返回 3 个元组：(robot_a_pos, robot_b_pos, log_ref_pos, log_quat_wxyz, robot_quat_wxyz)。
    """
    r = float(circum_radius)
    half = 0.5 * float(team_robot_distance)
    teams: list[
        tuple[
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float, float],
            tuple[float, float, float, float],
        ]
    ] = []
    for k in range(3):
        # 三个顶点：从 +y 方向开始，每隔 120° 一个队心（等边三角形）
        theta = 0.5 * math.pi + k * 2.0 * math.pi / 3.0
        cx = r * math.cos(theta)
        cy = r * math.sin(theta)
        tx = -math.sin(theta)
        ty = math.cos(theta)
        # 与杆共线：两机在切向 ±half（位置与改朝向前一致）
        r0 = (cx - half * tx, cy - half * ty, 0.5)
        r1 = (cx + half * tx, cy + half * ty, 0.5)
        log_pos = (cx, cy, 0.61)
        yaw_bar = math.atan2(ty, tx)
        hz_bar = 0.5 * yaw_bar
        bar_quat = (math.cos(hz_bar), 0.0, 0.0, math.sin(hz_bar))
        # 头朝内侧：前向指向原点 (−cx,−cy) ∝ (−cos θ, −sin θ)，相对杆切向恰为 +90°
        yaw_robot = math.atan2(-math.sin(theta), -math.cos(theta))
        hz_robot = 0.5 * yaw_robot
        robot_quat = (math.cos(hz_robot), 0.0, 0.0, math.sin(hz_robot))
        teams.append((r0, r1, log_pos, bar_quat, robot_quat))
    return teams


def _sync_half_round_log_spawn(cfg: "AnymalCThreeTeamBarEnvCfg") -> None:
    """按 ``cfg.bar_length``（及可选 ``log_cross_section_radius``）写回三块原木 spawn 的尺寸。

    须与 ``AnymalCThreeTeamBarEnvCfg.__post_init__`` 及 ``AnymalCThreeTeamBarEnv.__init__`` 中逻辑一致：
    Hydra 的 ``from_dict`` 会递归合并嵌套字段，可能用旧快照覆盖 ``spawn`` 且不再次调用
    ``__post_init__``；在 ``super().__init__``（内部会 ``_setup_scene``）之前再同步一次，保证 USD 网格尺寸正确。
    """
    hl = 0.5 * float(cfg.bar_length)
    r_opt = getattr(cfg, "log_cross_section_radius", None)
    R = float(r_opt) if r_opt is not None else hl
    for i in range(3):
        ro = getattr(cfg, f"cfg_rec_prism_{i}")
        sp = ro.spawn
        if isinstance(sp, MeshHalfRoundLogCfg):
            sp.half_length = hl
            sp.cross_section_radius = R


@configclass
class AnymalCThreeTeamBarEnvCfg(DirectMARLEnvCfg):
    # --- 环境与 CTDE 空间定义 ---
    # env
    episode_length_s = 20.0
    decimation = 4
    action_scale = 0.5
    action_spaces = {f"robot_{i}": 12 for i in range(6)}
    # 原 94 去掉 intra_edge(2)（队内间距与误差与 teammate_rel 等冗余）= 92
    observation_spaces = {f"robot_{i}": 92 for i in range(6)}
    # state_space=-1：全局状态为所有 agent 观测按 possible_agents 顺序拼接（MAPPO central critic）
    state_space = -1
    state_spaces = {f"robot_{i}": -1 for i in range(6)}
    possible_agents = [f"robot_{i}" for i in range(6)]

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
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=1, env_spacing=10.0, replicate_physics=True)

    # 三队初始布局：原木参考点与两机关系见 _triangle_team_layout
    team_robot_target_distance = 2.0
    triangle_circum_radius = 3.0

    # 半圆截面原木：bar_length 为**轴向全长**；默认横截面半径 = 轴向半长（平底直径 = bar_length）
    log_cross_section_radius: float | None = 0.18


    # 6 台 ANYmal；具体 pos/rot 由下方 _tri_layout 写入（须在类体中晚于 team_robot_target_distance 定义）
    robot_0: ArticulationCfg = ANYMAL_C_CFG.replace(prim_path="/World/envs/env_.*/Robot_0")
    robot_1: ArticulationCfg = ANYMAL_C_CFG.replace(prim_path="/World/envs/env_.*/Robot_1")
    robot_2: ArticulationCfg = ANYMAL_C_CFG.replace(prim_path="/World/envs/env_.*/Robot_2")
    robot_3: ArticulationCfg = ANYMAL_C_CFG.replace(prim_path="/World/envs/env_.*/Robot_3")
    robot_4: ArticulationCfg = ANYMAL_C_CFG.replace(prim_path="/World/envs/env_.*/Robot_4")
    robot_5: ArticulationCfg = ANYMAL_C_CFG.replace(prim_path="/World/envs/env_.*/Robot_5")

    contact_sensor_0: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot_0/.*", history_length=3, update_period=0.005, track_air_time=True
    )
    contact_sensor_1: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot_1/.*", history_length=3, update_period=0.005, track_air_time=True
    )
    contact_sensor_2: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot_2/.*", history_length=3, update_period=0.005, track_air_time=True
    )
    contact_sensor_3: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot_3/.*", history_length=3, update_period=0.005, track_air_time=True
    )
    contact_sensor_4: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot_4/.*", history_length=3, update_period=0.005, track_air_time=True
    )
    contact_sensor_5: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot_5/.*", history_length=3, update_period=0.005, track_air_time=True
    )

    bar_length = 4.0

    # 三段半圆截面原木（网格）；颜色区分队；具体位姿由 _tri_layout 覆盖
    cfg_rec_prism_0 = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Bar_0",
        spawn=MeshHalfRoundLogCfg(
            half_length=0.5 * bar_length,
            cross_section_radius=(
                float(log_cross_section_radius) if log_cross_section_radius is not None else (0.1 * bar_length)
            ),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.01),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.52, 0.32, 0.14)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, -2.0, 0.61), rot=(1.0, 0.0, 0.0, 0.0)),
    )
    cfg_rec_prism_1 = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Bar_1",
        spawn=MeshHalfRoundLogCfg(
            half_length=0.5 * bar_length,
            cross_section_radius=(
                float(log_cross_section_radius) if log_cross_section_radius is not None else (0.1 * bar_length)
            ),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.01),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.42, 0.28, 0.12)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.61), rot=(1.0, 0.0, 0.0, 0.0)),
    )
    cfg_rec_prism_2 = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Bar_2",
        spawn=MeshHalfRoundLogCfg(
            half_length=0.5 * bar_length,
            cross_section_radius=(
                float(log_cross_section_radius) if log_cross_section_radius is not None else (0. * bar_length)
            ),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.01),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.38, 0.24, 0.10)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.61), rot=(1.0, 0.0, 0.0, 0.0)),
    )

    # 用三角形布局覆盖机器人与杆的初始位姿（上面 cfg_rec_prism_* 的 init_state 仅为占位）
    _tri_layout = _triangle_team_layout(team_robot_target_distance, triangle_circum_radius)
    robot_0.init_state.pos = _tri_layout[0][0]
    robot_0.init_state.rot = _tri_layout[0][4]
    robot_1.init_state.pos = _tri_layout[0][1]
    robot_1.init_state.rot = _tri_layout[0][4]
    cfg_rec_prism_0.init_state.pos = _tri_layout[0][2]
    cfg_rec_prism_0.init_state.rot = _tri_layout[0][3]

    robot_2.init_state.pos = _tri_layout[1][0]
    robot_2.init_state.rot = _tri_layout[1][4]
    robot_3.init_state.pos = _tri_layout[1][1]
    robot_3.init_state.rot = _tri_layout[1][4]
    cfg_rec_prism_1.init_state.pos = _tri_layout[1][2]
    cfg_rec_prism_1.init_state.rot = _tri_layout[1][3]

    robot_4.init_state.pos = _tri_layout[2][0]
    robot_4.init_state.rot = _tri_layout[2][4]
    robot_5.init_state.pos = _tri_layout[2][1]
    robot_5.init_state.rot = _tri_layout[2][4]
    cfg_rec_prism_2.init_state.pos = _tri_layout[2][2]
    cfg_rec_prism_2.init_state.rot = _tri_layout[2][3]

    # --- 奖励、终止、拓扑与课程学习参数 ---
    track_reward_scale = 1.0
    bar_stability_reward_scale = 0.4
    geometry_reward_scale = 0.4
    action_rate_penalty_scale = -0.005
    # 与「三杆合环」冲突时保持 0；若需防碰撞可改小负值
    inter_team_penalty_scale = 0.0

    # 有向闭合成环：队 0 的 +x 端 ↔ 队 1 的 −x 端；1+ ↔ 2−；2+ ↔ 0−（原木**平底上轴向两端**，与局部 ±x 一致）
    topology_ring_edges: tuple[tuple[int, int, int, int], ...] = (
        (0, 1, 1, -1),
        (1, 1, 2, -1),
        (2, 1, 0, -1),
    )
    topology_endpoint_distance_sigma = 1.2
    topology_distance_reward_scale = 0.9
    # 等边三角形顶点处两邻边夹角 60°，杆轴（沿边）外角约 120° → cos = −0.5
    topology_alignment_target_dot = -0.5
    topology_alignment_sigma = 0.35
    topology_alignment_reward_scale = 0.35
    # 三队队心到原点 xy 半径方差小 → 更均匀「围圈」
    ring_radial_reward_scale = 0.2

    bar_z_min_pos = 0.52
    anymal_min_z_pos = 0.2
    max_bar_roll_angle_rad = 1.12
    inter_team_min_dist = 2.5  # 队心平面距离小于此值时施加队间软惩罚（scale 默认 0）
    inter_team_graph_radius = 7.0  # 队心距离小于此则认为队间动态图有边（用于邻居观测筛选）
    num_external_neighbors = 2  # 每机器人拼接的外队近邻个数（不足则 mask 为 0）
    # 课程：A 关队间惩罚 -> B 弱惩罚 -> C 强惩罚 + reset 横向抖动 + 更大速度命令
    stage_a_steps = 100_000
    stage_b_steps = 300_000
    stage_b_inter_penalty_scale = 0.0
    stage_c_inter_penalty_scale = 0.0
    stage_a_command_scale = 0.6
    stage_b_command_scale = 0.8
    stage_c_command_scale = 1.0
    stage_c_reset_xy_jitter = 0.4

    def __post_init__(self) -> None:
        """使原木 spawn 尺寸与 ``bar_length`` / ``log_cross_section_radius`` 一致（见 ``_sync_half_round_log_spawn``）。"""
        _sync_half_round_log_spawn(self)


class AnymalCThreeTeamBarEnv(DirectMARLEnv):
    """DirectMARLEnv 实现：三队抬杠、杆端几何与成环邻接表、混合拓扑观测、队内共享奖励与课程。"""

    cfg: AnymalCThreeTeamBarEnvCfg

    def __init__(self, cfg: AnymalCThreeTeamBarEnvCfg, render_mode: str | None = None, **kwargs):
        # 注意：父类 __init__ 会立刻调用 _setup_scene()，故 num_teams 等须在 super() 之前赋值。
        self.num_teams = 3
        self.robot_ids = [f"robot_{i}" for i in range(6)]
        self.team_to_robots = {0: [0, 1], 1: [2, 3], 2: [4, 5]}
        self.robot_to_team = {robot_idx: robot_idx // 2 for robot_idx in range(6)}
        self.team_pairs = list(itertools.combinations(range(self.num_teams), 2))

        # Hydra ``from_dict`` 可能覆盖嵌套的 ``spawn.half_length`` / ``cross_section_radius``；须在创建 RigidObject 前再同步一次。
        _sync_half_round_log_spawn(cfg)

        super().__init__(cfg, render_mode, **kwargs)

        self.actions = {
            agent: torch.zeros(self.num_envs, action_space, device=self.device)
            for agent, action_space in self.cfg.action_spaces.items()
        }
        self.previous_actions = {
            agent: torch.zeros(self.num_envs, action_space, device=self.device)
            for agent, action_space in self.cfg.action_spaces.items()
        }
        self._commands = torch.zeros(self.num_envs, self.num_teams, 3, device=self.device)
        ha = 0.5 * float(cfg.bar_length)
        self._plate_v_minus_local = torch.tensor([[-ha, 0.0, 0.0]], device=self.device, dtype=torch.float32)
        self._plate_v_plus_local = torch.tensor([[ha, 0.0, 0.0]], device=self.device, dtype=torch.float32)
        self._topology_ring_edges = tuple(tuple(int(x) for x in e) for e in cfg.topology_ring_edges)

        self._episode_sums = {
            key: torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
            for key in [
                "team_track",
                "team_stability",
                "team_geometry",
                "inter_penalty",
                "topology_distance",
                "topology_alignment",
                "ring_radial",
            ]
        }

    def _setup_scene(self):
        # 注册 6 个 Articulation、6 个 ContactSensor、3 段原木刚体，再克隆并行环境
        self.robots = {}
        self.contact_sensors = {}
        self.objects = {}

        for i in range(6):
            self.robots[f"robot_{i}"] = Articulation(self.cfg.__dict__[f"robot_{i}"])
            self.scene.articulations[f"robot_{i}"] = self.robots[f"robot_{i}"]

            self.contact_sensors[f"robot_{i}"] = ContactSensor(self.cfg.__dict__[f"contact_sensor_{i}"])
            self.scene.sensors[f"robot_{i}"] = self.contact_sensors[f"robot_{i}"]

        for i in range(self.num_teams):
            self.objects[f"bar_{i}"] = RigidObject(self.cfg.__dict__[f"cfg_rec_prism_{i}"])
            self.scene.rigid_objects[f"bar_{i}"] = self.objects[f"bar_{i}"]

        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)

        self.scene.clone_environments(copy_from_source=False)
        self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])

        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: dict[str, torch.Tensor]):
        # 关节目标 = 默认位姿 + action_scale * 网络输出（与双机任务相同范式）
        self.processed_actions = copy.deepcopy(actions)
        for robot_id, robot in self.robots.items():
            self.actions[robot_id] = actions[robot_id].clone()
            self.processed_actions[robot_id] = self.cfg.action_scale * self.actions[robot_id] + robot.data.default_joint_pos

    def _apply_action(self):
        # 位置控制：写入各机器人关节目标
        for robot_id, robot in self.robots.items():
            robot.set_joint_position_target(self.processed_actions[robot_id])

    def _bar_roll_angle(self, bar_quat_w: torch.Tensor) -> torch.Tensor:
        """杆绕 y 轴倾角近似（与双机任务 go2_multi_agent 中用法一致）。"""
        w, x, y, z = bar_quat_w[:, 0], bar_quat_w[:, 1], bar_quat_w[:, 2], bar_quat_w[:, 3]
        return torch.abs(torch.arcsin(2 * (w * y - z * x)))

    def _bar_axis_world(self, team_idx: int) -> torch.Tensor:
        """原木轴向（actor 局部 +x 旋到世界系），形状 (num_envs, 3)。"""
        bar = self.objects[f"bar_{team_idx}"]
        q = bar.data.root_quat_w
        ex = torch.tensor([1.0, 0.0, 0.0], device=self.device, dtype=torch.float32).expand(self.num_envs, 3)
        axis = quat_apply(q, ex)
        return axis / (torch.linalg.norm(axis, dim=-1, keepdim=True) + 1e-8)

    def _bar_endpoints_world(self, team_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """原木轴向两端世界坐标：参考点 + 局部 (±half_length, 0, 0)（平底中心线上、贴地端），与拓扑 ±1 一致。"""
        bar = self.objects[f"bar_{team_idx}"]
        center = bar.data.root_pos_w
        q = bar.data.root_quat_w
        vm = self._plate_v_minus_local.expand(self.num_envs, 3)
        vp = self._plate_v_plus_local.expand(self.num_envs, 3)
        p_minus = center + quat_apply(q, vm)
        p_plus = center + quat_apply(q, vp)
        return p_minus, p_plus

    def _endpoint_world(self, team_idx: int, end_sign: int) -> torch.Tensor:
        """end_sign=+1 为 +x 端，−1 为 −x 端。"""
        p_minus, p_plus = self._bar_endpoints_world(team_idx)
        if end_sign >= 0:
            return p_plus
        return p_minus

    def _bar_axis_xy_unit(self, team_idx: int) -> torch.Tensor:
        """杆轴投影到 xy 平面并归一化（用于邻边夹角软奖励）。"""
        v = self._bar_axis_world(team_idx)[:, :2]
        return v / (torch.linalg.norm(v, dim=-1, keepdim=True) + 1e-8)

    def _other_teams_endpoint_rel(self, robot_idx: int) -> torch.Tensor:
        """两支外队各原木的 −x / +x 端相对本机质心，形状 (num_envs, 12)，队号升序跳过本队。"""
        self_team = self.robot_to_team[robot_idx]
        robot_pos = self.robots[f"robot_{robot_idx}"].data.root_com_pos_w
        chunks: list[torch.Tensor] = []
        for team_j in range(self.num_teams):
            if team_j == self_team:
                continue
            p_minus, p_plus = self._bar_endpoints_world(team_j)
            chunks.append(p_minus - robot_pos)
            chunks.append(p_plus - robot_pos)
        return torch.cat(chunks, dim=-1)

    def _topology_distance_reward(self) -> torch.Tensor:
        """目标邻接表上成对端点的 xy 距离高斯核，按边平均。"""
        sigma2 = self.cfg.topology_endpoint_distance_sigma**2
        acc = torch.zeros(self.num_envs, device=self.device)
        for ta, sa, tb, sb in self._topology_ring_edges:
            pa = self._endpoint_world(ta, sa)
            pb = self._endpoint_world(tb, sb)
            dxy = torch.linalg.norm(pa[:, :2] - pb[:, :2], dim=-1)
            acc = acc + torch.exp(-(dxy * dxy) / (sigma2 + 1e-8))
        n_edge = float(len(self._topology_ring_edges))
        return self.cfg.topology_distance_reward_scale * (acc / n_edge) * self.step_dt

    def _topology_alignment_reward(self) -> torch.Tensor:
        """相邻两队杆轴在 xy 上点积接近 cos(120°)=−0.5（等边三角「围圈」草图）。"""
        tgt = self.cfg.topology_alignment_target_dot
        sig2 = self.cfg.topology_alignment_sigma**2
        acc = torch.zeros(self.num_envs, device=self.device)
        for ta, _sa, tb, _sb in self._topology_ring_edges:
            ua = self._bar_axis_xy_unit(ta)
            ub = self._bar_axis_xy_unit(tb)
            dot = torch.sum(ua * ub, dim=-1)
            acc = acc + torch.exp(-((dot - tgt) ** 2) / (sig2 + 1e-8))
        n_edge = float(len(self._topology_ring_edges))
        return self.cfg.topology_alignment_reward_scale * (acc / n_edge) * self.step_dt

    def _ring_radial_reward(self) -> torch.Tensor:
        """三队队心到原点的 xy 半径方差小则奖励大。"""
        centers = self._compute_team_centers()[:, :, :2]
        r = torch.linalg.norm(centers, dim=-1)
        var = torch.var(r, dim=-1, unbiased=False)
        return self.cfg.ring_radial_reward_scale * torch.exp(-var) * self.step_dt

    def _compute_team_centers(self) -> torch.Tensor:
        """队心：队内两机器人质心（世界系），形状 (num_envs, 3队, 3)。"""
        centers = torch.zeros(self.num_envs, self.num_teams, 3, device=self.device)
        for team_idx, robot_idxs in self.team_to_robots.items():
            p0 = self.robots[f"robot_{robot_idxs[0]}"].data.root_com_pos_w
            p1 = self.robots[f"robot_{robot_idxs[1]}"].data.root_com_pos_w
            centers[:, team_idx] = 0.5 * (p0 + p1)
        return centers

    def _get_dynamic_team_edges(self, team_centers: torch.Tensor) -> torch.Tensor:
        """队间动态邻接：队心平面距离 < inter_team_graph_radius 则连边（对称矩阵）。"""
        edges = torch.zeros(self.num_envs, self.num_teams, self.num_teams, dtype=torch.bool, device=self.device)
        for t0, t1 in self.team_pairs:
            dist = torch.linalg.norm(team_centers[:, t0, :2] - team_centers[:, t1, :2], dim=-1)
            connected = dist < self.cfg.inter_team_graph_radius
            edges[:, t0, t1] = connected
            edges[:, t1, t0] = connected
        return edges

    def _get_curriculum_stage(self) -> int:
        """0=A 仅队内、1=B 弱队间、2=C 强队间 + reset 扰动（步数用 common_step_counter）。"""
        if self.common_step_counter < self.cfg.stage_a_steps:
            return 0
        if self.common_step_counter < self.cfg.stage_b_steps:
            return 1
        return 2

    def _get_inter_team_penalty_scale(self) -> float:
        stage = self._get_curriculum_stage()
        if stage == 0:
            return 0.0
        if stage == 1:
            return self.cfg.stage_b_inter_penalty_scale
        return self.cfg.stage_c_inter_penalty_scale

    def _get_command_scale(self) -> float:
        stage = self._get_curriculum_stage()
        if stage == 0:
            return self.cfg.stage_a_command_scale
        if stage == 1:
            return self.cfg.stage_b_command_scale
        return self.cfg.stage_c_command_scale

    def _get_inter_team_neighbor_features(
        self,
        robot_idx: int,
        team_edges: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """在「有队间边」的前提下，取与本机最近的外队机器人相对位姿/速度，拼成定长向量 + mask。"""
        k = self.cfg.num_external_neighbors
        neighbor_features = torch.zeros(self.num_envs, k, 6, device=self.device)
        neighbor_mask = torch.zeros(self.num_envs, k, device=self.device)

        robot_id = f"robot_{robot_idx}"
        self_team = self.robot_to_team[robot_idx]
        robot_pos = self.robots[robot_id].data.root_com_pos_w
        robot_vel = self.robots[robot_id].data.root_com_lin_vel_w

        for env_i in range(self.num_envs):
            candidates = []
            for other_robot_idx in range(6):
                if self.robot_to_team[other_robot_idx] == self_team:
                    continue
                other_team = self.robot_to_team[other_robot_idx]
                if not bool(team_edges[env_i, self_team, other_team].item()):
                    continue

                other_id = f"robot_{other_robot_idx}"
                rel_pos = self.robots[other_id].data.root_com_pos_w[env_i] - robot_pos[env_i]
                rel_vel = self.robots[other_id].data.root_com_lin_vel_w[env_i] - robot_vel[env_i]
                dist = torch.linalg.norm(rel_pos[:2])
                candidates.append((dist, rel_pos, rel_vel))

            if not candidates:
                continue

            candidates.sort(key=lambda item: float(item[0].item()))
            top_k = min(k, len(candidates))
            for k_i in range(top_k):
                _, rel_pos, rel_vel = candidates[k_i]
                neighbor_features[env_i, k_i, :3] = rel_pos
                neighbor_features[env_i, k_i, 3:] = rel_vel
                neighbor_mask[env_i, k_i] = 1.0

        return neighbor_features.reshape(self.num_envs, -1), neighbor_mask

    def _get_observations(self) -> dict[str, torch.Tensor]:
        """去中心化观测：本体 + 本队队友/杆 + 外队近邻（拓扑摘要）+ 外队杆 ±x 端；末尾为基座 ``root_quat_w``、本队杆 ±x 端相对本机质心（世界系）。供 actor 与 state_space=-1 拼接。"""
        self.previous_actions = copy.deepcopy(self.actions)
        observations = {}

        team_centers = self._compute_team_centers()
        team_edges = self._get_dynamic_team_edges(team_centers)

        for robot_idx in range(6):
            robot_id = f"robot_{robot_idx}"
            teammate_idx = self.team_to_robots[self.robot_to_team[robot_idx]][0]
            if teammate_idx == robot_idx:
                teammate_idx = self.team_to_robots[self.robot_to_team[robot_idx]][1]

            teammate_id = f"robot_{teammate_idx}"
            bar_id = f"bar_{self.robot_to_team[robot_idx]}"

            robot = self.robots[robot_id]
            teammate = self.robots[teammate_id]
            bar = self.objects[bar_id]

            rel_teammate = teammate.data.root_com_pos_w - robot.data.root_com_pos_w
            teammate_dist = torch.linalg.norm(rel_teammate[:, :2], dim=-1, keepdim=True)
            teammate_rel = torch.cat([rel_teammate, teammate_dist], dim=-1)

            rel_bar = bar.data.root_pos_w - robot.data.root_com_pos_w
            bar_roll = self._bar_roll_angle(bar.data.root_com_quat_w).unsqueeze(-1)
            bar_rel = torch.cat([rel_bar, bar_roll], dim=-1)

            neighbor_features, neighbor_mask = self._get_inter_team_neighbor_features(robot_idx, team_edges)
            other_bar_ends = self._other_teams_endpoint_rel(robot_idx)

            team_i = self.robot_to_team[robot_idx]
            own_p_minus, own_p_plus = self._bar_endpoints_world(team_i)
            robot_com = robot.data.root_com_pos_w
            own_bar_ends = torch.cat([own_p_minus - robot_com, own_p_plus - robot_com], dim=-1)

            team_cmd = self._commands[:, team_i]
            observations[robot_id] = torch.cat(
                [
                    robot.data.root_com_lin_vel_b,
                    robot.data.root_com_ang_vel_b,
                    robot.data.projected_gravity_b,
                    team_cmd,
                    robot.data.joint_pos - robot.data.default_joint_pos,
                    robot.data.joint_vel,
                    self.actions[robot_id],
                    teammate_rel,
                    bar_rel,
                    neighbor_features,
                    neighbor_mask,
                    other_bar_ends,
                    robot.data.root_quat_w,
                    own_bar_ends,
                ],
                dim=-1,
            )

        return observations

    def _get_rewards(self) -> dict[str, torch.Tensor]:
        """每队一条标量 team reward，复制给队内两名 agent（协作信用分配）；含杆端成环与围圈项。"""
        team_centers = self._compute_team_centers()
        team_rewards = torch.zeros(self.num_envs, self.num_teams, device=self.device)

        inter_penalty = torch.zeros(self.num_envs, self.num_teams, device=self.device)
        pen_scale = self._get_inter_team_penalty_scale()
        if pen_scale != 0.0:
            for t0, t1 in self.team_pairs:
                dist = torch.linalg.norm(team_centers[:, t0, :2] - team_centers[:, t1, :2], dim=-1)
                close = (dist < self.cfg.inter_team_min_dist).float()
                pair_penalty = pen_scale * close * self.step_dt
                inter_penalty[:, t0] += pair_penalty
                inter_penalty[:, t1] += pair_penalty

        r_topo_d = self._topology_distance_reward()
        r_topo_a = self._topology_alignment_reward()
        r_ring = self._ring_radial_reward()
        shared_ring = (r_topo_d + r_topo_a + r_ring).unsqueeze(-1).expand(-1, self.num_teams)

        team_track = torch.zeros(self.num_envs, self.num_teams, device=self.device)
        team_stability = torch.zeros(self.num_envs, self.num_teams, device=self.device)
        team_geometry = torch.zeros(self.num_envs, self.num_teams, device=self.device)

        for team_idx, robot_idxs in self.team_to_robots.items():
            bar = self.objects[f"bar_{team_idx}"]
            cmd = self._commands[:, team_idx]
            bar_vel = bar.data.root_com_lin_vel_b

            track_err = torch.sum(torch.square(cmd[:, :2] - bar_vel[:, :2]), dim=-1)
            team_track[:, team_idx] = torch.exp(-track_err) * self.cfg.track_reward_scale * self.step_dt

            bar_roll = self._bar_roll_angle(bar.data.root_com_quat_w)
            team_stability[:, team_idx] = torch.exp(-bar_roll) * self.cfg.bar_stability_reward_scale * self.step_dt

            pos0 = self.robots[f"robot_{robot_idxs[0]}"].data.root_com_pos_w
            pos1 = self.robots[f"robot_{robot_idxs[1]}"].data.root_com_pos_w
            pair_dist = torch.linalg.norm(pos0[:, :2] - pos1[:, :2], dim=-1)
            geom_err = torch.abs(pair_dist - self.cfg.team_robot_target_distance)
            team_geometry[:, team_idx] = torch.exp(-geom_err) * self.cfg.geometry_reward_scale * self.step_dt

            smooth = (
                torch.mean(
                    torch.square(self.actions[f"robot_{robot_idxs[0]}"] - self.previous_actions[f"robot_{robot_idxs[0]}"]),
                    dim=-1,
                )
                + torch.mean(
                    torch.square(self.actions[f"robot_{robot_idxs[1]}"] - self.previous_actions[f"robot_{robot_idxs[1]}"]),
                    dim=-1,
                )
            )
            team_rewards[:, team_idx] = (
                team_track[:, team_idx]
                + team_stability[:, team_idx]
                + team_geometry[:, team_idx]
                + self.cfg.action_rate_penalty_scale * smooth * self.step_dt
                + inter_penalty[:, team_idx]
            )

        team_rewards = team_rewards + shared_ring

        self._episode_sums["team_track"] += torch.mean(team_track, dim=1)
        self._episode_sums["team_stability"] += torch.mean(team_stability, dim=1)
        self._episode_sums["team_geometry"] += torch.mean(team_geometry, dim=1)
        self._episode_sums["inter_penalty"] += torch.mean(inter_penalty, dim=1)
        self._episode_sums["topology_distance"] += r_topo_d
        self._episode_sums["topology_alignment"] += r_topo_a
        self._episode_sums["ring_radial"] += r_ring

        rewards = {}
        for robot_idx in range(6):
            rewards[f"robot_{robot_idx}"] = team_rewards[:, self.robot_to_team[robot_idx]]
        return rewards

    def _get_anymal_fallen(self) -> torch.Tensor:
        """任一机器人 base 过低则本 env 失败。"""
        fallen = []
        for robot_idx in range(6):
            robot = self.robots[f"robot_{robot_idx}"]
            fallen.append(robot.data.body_com_pos_w[:, 0, 2] < self.cfg.anymal_min_z_pos)
        return torch.any(torch.stack(fallen, dim=0), dim=0)

    def _get_bar_fallen(self) -> torch.Tensor:
        """任一杆过低或横滚过大则失败。"""
        bar_fallen = []
        for team_idx in range(self.num_teams):
            bar = self.objects[f"bar_{team_idx}"]
            bar_z = bar.data.body_com_pos_w[:, :, 2].view(-1)
            bar_roll = self._bar_roll_angle(bar.data.root_com_quat_w)
            bar_fallen.append(torch.logical_or(bar_z < self.cfg.bar_z_min_pos, bar_roll > self.cfg.max_bar_roll_angle_rad))
        return torch.any(torch.stack(bar_fallen, dim=0), dim=0)

    def _get_dones(self) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """超时 vs 跌倒/掉杆：与 DirectMARLEnv 约定一致的字典形式。"""
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        terminated = torch.logical_or(self._get_anymal_fallen(), self._get_bar_fallen())
        return {robot_id: terminated for robot_id in self.robot_ids}, {robot_id: time_out for robot_id in self.robot_ids}

    def _reset_idx(self, env_ids: torch.Tensor | None):
        """重置杆、随机每队速度命令、机器人默认位姿（阶段 C 加 xy 抖动）。"""
        if env_ids is None:
            reset_ids = torch.arange(self.num_envs, device=self.device)
        else:
            reset_ids = env_ids
        super()._reset_idx(reset_ids)

        for team_idx in range(self.num_teams):
            bar = self.objects[f"bar_{team_idx}"]
            bar_default_state = bar.data.default_root_state.clone()[reset_ids]
            bar_default_state[:, 0:3] += self.scene.env_origins[reset_ids]
            bar.write_root_state_to_sim(bar_default_state, reset_ids)
            bar.reset(reset_ids)

        command_scale = self._get_command_scale()
        self._commands[reset_ids] = command_scale * torch.zeros_like(self._commands[reset_ids]).uniform_(-1.0, 1.0)
        self._commands[reset_ids, :, 2] *= 0.5

        for robot_idx in range(6):
            robot_id = f"robot_{robot_idx}"
            robot = self.robots[robot_id]

            self.actions[robot_id][reset_ids] = 0.0
            self.previous_actions[robot_id][reset_ids] = 0.0

            robot.reset(reset_ids)
            if len(reset_ids) == self.num_envs:
                self.episode_length_buf[:] = torch.randint_like(self.episode_length_buf, high=int(self.max_episode_length))

            joint_pos = robot.data.default_joint_pos[reset_ids]
            joint_vel = robot.data.default_joint_vel[reset_ids]
            default_root_state = robot.data.default_root_state[reset_ids].clone()
            default_root_state[:, :3] += self._terrain.env_origins[reset_ids]
            if self._get_curriculum_stage() >= 2:
                xy_jitter = self.cfg.stage_c_reset_xy_jitter * torch.zeros_like(default_root_state[:, :2]).uniform_(-1.0, 1.0)
                default_root_state[:, :2] += xy_jitter
            robot.write_root_pose_to_sim(default_root_state[:, :7], reset_ids)
            robot.write_root_velocity_to_sim(default_root_state[:, 7:], reset_ids)
            robot.write_joint_state_to_sim(joint_pos, joint_vel, None, reset_ids)

        extras = {}
        for key in self._episode_sums:
            episodic_sum_avg = torch.mean(self._episode_sums[key][reset_ids])
            extras[f"Episode_Reward_s/{key}"] = episodic_sum_avg / self.max_episode_length_s
            self._episode_sums[key][reset_ids] = 0.0
        self.extras["log"] = extras
