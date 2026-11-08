# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""两队双机抬杆 + 正中隔墙门洞（平地，独立任务模块）。

运行环境在 anaconda 里的 env_isaaclab::

    ./isaaclab.sh -p tools/view_env_initial_static_state.py \\
        --task Isaac-Multi-Agent-Flat-Unitree-Go2-CenterYard-Direct-v0

- 默认 2 队（``num_teams=2``）、每队 2 台 Go2 + 1 根半圆截面原木；资产仍预留至 4 队。
- 场地：``arena_side_length``×``arena_side_length`` 正方形；正中东西向隔墙（``arena_mid_wall_y=0``），
  门洞宽 ``center_pen_door_gap``（默认 2 m）；两队在门洞南侧一字排开（``team_lineup_*``）。
- 预计算障碍物感知测地距离查表（``data/center_yard_pen_distance_lut.npz``；目标点为门对侧外场围墙内侧中点）。
- 杆质心首次穿过正中隔墙北侧：进门队 ``door_passage_reward``，同刻其他 active 队 ``door_passage_reward_other_teams``。
- 过门阶段（杆心在门洞中心 x/y band 内）纯侧移且 Δ 靠近时叠加 ``door_cross_lateral`` 奖励。
- 两队杆测地距离均 < ``task_complete_pen_distance_threshold`` 时任务完成、整局 reset。
- 默认加载 Speed MAPPO 预训练身体控制；杆速指令 ``_commands`` 仅由高层 ``cooperation_skill`` 解码写入。
- 每队一个 HARL 高层 agent ``cooperation_skill_{i}``（策略共享）；1 Hz 输出 3 维动作。
- 训练前若干轮可启用进门分段模仿学习（``--imitation_warmup``；demo 见 ``data/center_yard_curriculum_two_team_door_entry_demo.npz``）。
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import torch

import isaacsim.core.utils.prims as prim_utils
import isaacsim.core.utils.stage as stage_utils
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.envs import DirectMARLEnv, DirectMARLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.utils import bind_physics_material
from isaaclab.utils import configclass
from pxr import Gf, PhysicsSchemaTools
from isaaclab.utils.math import (
    quat_apply,
    quat_rotate_inverse,
)

from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG  # isort: skip

from .go2_center_yard_obstacle_field import (
    CenterYardPenDistanceLUT,
    obstacle_params_from_env_cfg,
    sample_cooperation_skill_lidar_torch,
    wall_rects_tensor_from_obstacle_params,
)
from .center_yard_training_cfg import (
    CENTER_YARD_COOPERATION_SKILL_CONTROL_PERIOD_S,
    CENTER_YARD_DECIMATION,
    CENTER_YARD_DOOR_GAP,
    CENTER_YARD_EPISODE_LENGTH_S,
    CENTER_YARD_HARL_EPISODE_LENGTH,
    CENTER_YARD_SIM_DT,
    center_yard_cooperation_skill_period_steps,
    center_yard_episode_length_steps,
)
from .go2_center_yard_imitation import (
    CenterYardImitationTrajectory,
    imitation_env_use_demo_mask,
    imitation_env_use_mirror_mask,
)
from .go2_center_yard_trajectory_log import save_center_yard_trajectory_png
from .go2_command_vis import define_team_command_markers, draw_team_decoded_commands
from .go2_cooperation_skill import (
    COOPERATION_SKILL_ACTION_DIM,
    COOPERATION_SKILL_LIDAR_NUM_RAYS,
    COOPERATION_SKILL_OBS_DIM,
    bar_normal_xy_w_from_axis_xy,
    cooperation_skill_agent_id,
    cooperation_skill_control_period_steps,
    decode_cooperation_skill_to_bar_commands,
    sync_cooperation_skill_spaces,
)
from .go2_pretrained_body_control import (
    DEFAULT_GO2_BODY_CHECKPOINT_DIR,
    infer_body_actions,
    load_go2_body_policies_for_center_yard,
    resolve_body_checkpoint_dir,
)
from .three_team_bar import MeshHalfRoundLogCfg

_NUM_TEAMS = 2
_NUM_ROBOTS = _NUM_TEAMS * 2
GO2_NUM_JOINTS = 12
_CENTER_PEN_DOOR_SIDES = frozenset({"north", "south", "east", "west"})

# 与 generate_center_yard_curriculum_door_entry_demo.py 默认输出一致（相对 go2_multi_agent/）
_DOOR_ENTRY_DEMO_PATH = "data/center_yard_curriculum_two_team_door_entry_demo.npz"
_DOOR_ENTRY_DEMO_MIRROR_PATH = "data/center_yard_curriculum_two_team_door_entry_demo_mirror.npz"
# 沿门洞横墙方向的归一化站位（乘以 ``team_lineup_spacing_x``）
_DOOR_SIDE_LINEUP_OFFSETS_FOUR = (-1.5, -0.5, 0.5, 1.5)
_DOOR_SIDE_LINEUP_OFFSETS_TWO = (-1.0, 1.0)


def _multi_agent_go2_obs_dim(num_joints: int) -> int:
    proprio = 13 + 3 * num_joints
    task = 4 + 3 + 3 + 1
    return proprio + task


GO2_OBS_DIM = _multi_agent_go2_obs_dim(GO2_NUM_JOINTS)

# TensorBoard / 控制台日志：``_episode_sums`` 内部键 → 中文项名
_CENTER_YARD_EPISODE_SUM_LOG_CN: dict[str, str] = {
    "fall_penalty": "摔倒惩罚",
    "distance_reward": "距离奖励_绝对",
    "distance_delta_reward": "距离奖励_delta",
    "distance_delta_reward_positive": "距离奖励_delta_靠近",
    "distance_delta_reward_negative": "距离奖励_delta_远离",
    "door_passage_reward": "进门奖励",
    "door_cross_lateral_reward": "过门纯侧移靠近奖励",
    "task_complete_reward": "任务完成奖励",
}


def _center_yard_episode_sum_log_cn(num_teams: int) -> dict[str, str]:
    """``_episode_sums`` 键 → 日志中文名（含各队 delta / 过门侧移回报）。"""
    labels = dict(_CENTER_YARD_EPISODE_SUM_LOG_CN)
    for team_idx in range(int(num_teams)):
        labels[f"distance_delta_reward_team_{team_idx}"] = f"距离奖励_delta_team{team_idx}"
        labels[f"door_cross_lateral_reward_team_{team_idx}"] = f"过门纯侧移靠近_team{team_idx}"
    return labels


def _episode_distance_reward_factor(
    distances: torch.Tensor,
    grad_peak_m: float,
    shape_beta: float,
) -> torch.Tensor:
    """距离 shaping 因子 ∈ (0, 1]；d=0 时为 1。``shape_beta``>1 时 |df/dd| 在 d=``grad_peak_m`` 处最大。"""
    peak_m = float(grad_peak_m)
    beta = float(shape_beta)
    if peak_m <= 0.0:
        raise ValueError(f"grad_peak_m must be positive, got {peak_m}")
    if beta <= 1.0:
        return torch.exp(-distances / peak_m)
    inner = (beta - 1.0) / beta
    length_scale = peak_m / (inner ** (1.0 / beta))
    normalized = distances / length_scale
    return torch.exp(-torch.pow(normalized, beta))


def _episode_distance_delta_reward(
    shape_delta: torch.Tensor,
    scale_positive: float,
    scale_negative: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Δ 距离 shaping：靠近 ``shape_delta>0`` 用正系数，远离用负系数；返回 (合计, 靠近项, 远离项)。"""
    scale_pos = float(scale_positive)
    scale_neg = float(scale_negative)
    r_pos = scale_pos * torch.clamp(shape_delta, min=0.0)
    r_neg = scale_neg * torch.clamp(shape_delta, max=0.0)
    return r_pos + r_neg, r_pos, r_neg


def _spawn_center_yard_ground_plane(
    prim_path: str,
    size: tuple[float, float],
    color: tuple[float, float, float],
    physics_material: sim_utils.RigidBodyMaterialCfg,
) -> None:
    """生成场地地面：PhysX 无限平面 + 可见网格，不依赖 Nucleus 远程 USD。"""
    if prim_utils.is_prim_path_valid(prim_path):
        raise ValueError(f"A prim already exists at path: '{prim_path}'.")

    stage = stage_utils.get_current_stage()
    half_size = 0.5 * max(float(size[0]), float(size[1]))
    PhysicsSchemaTools.addGroundPlane(
        stage,
        prim_path,
        "Z",
        half_size,
        Gf.Vec3f(0.0, 0.0, 0.0),
        Gf.Vec3f(*color),
    )

    material_path = f"{prim_path}/physicsMaterial"
    physics_material.func(material_path, physics_material)
    collision_prim = prim_utils.get_first_matching_child_prim(
        prim_path,
        predicate=lambda x: prim_utils.get_prim_type_name(x) == "Plane",
    )
    if collision_prim is None:
        raise RuntimeError(
            f"Failed to create ground plane at '{prim_path}'. "
            "Expected a child Plane prim from PhysicsSchemaTools.addGroundPlane."
        )
    bind_physics_material(prim_utils.get_prim_path(collision_prim), material_path)


def _spawn_arena_yellow_stripe_grid(
    arena_side_length: float,
    *,
    spacing: float = 1.0,
    line_width: float = 0.05,
    line_height: float = 0.008,
    color: tuple[float, float, float] = (0.42, 0.38, 0.22),
    emissive_color: tuple[float, float, float] = (0.04, 0.035, 0.01),
    parent_path: str = "/World/arena_ground_grid",
) -> None:
    """在黑色地面上铺黄色条纹网格（仅视觉，无碰撞），提高俯视对比度。"""
    half = 0.5 * float(arena_side_length)
    spacing = max(0.25, float(spacing))
    line_width = max(0.01, float(line_width))
    line_height = max(0.001, float(line_height))
    # 略超出场地边界，避免贴边缺口
    extent = half + 0.05
    span = 2.0 * extent

    if prim_utils.is_prim_path_valid(parent_path):
        return
    prim_utils.create_prim(parent_path, "Xform")

    mat = sim_utils.PreviewSurfaceCfg(
        diffuse_color=tuple(float(c) for c in color),
        emissive_color=tuple(float(c) for c in emissive_color),
        roughness=0.55,
        metallic=0.0,
    )
    z = 0.5 * line_height + 1.0e-3  # 略抬起，减少与地面 z-fighting

    def _spawn_line(name: str, size: tuple[float, float, float], translation: tuple[float, float, float]) -> None:
        cfg = sim_utils.CuboidCfg(size=size, visual_material=mat)
        cfg.func(f"{parent_path}/{name}", cfg, translation=translation)

    # 平行于 x 轴的黄线（y = const）
    idx = 0
    y0 = math.ceil((-half) / spacing) * spacing
    y = y0
    while y <= half + 1e-9:
        _spawn_line(f"h_{idx:03d}", (span, line_width, line_height), (0.0, float(y), z))
        y += spacing
        idx += 1

    # 平行于 y 轴的黄线（x = const）
    idx = 0
    x0 = math.ceil((-half) / spacing) * spacing
    x = x0
    while x <= half + 1e-9:
        _spawn_line(f"v_{idx:03d}", (line_width, span, line_height), (float(x), 0.0, z))
        x += spacing
        idx += 1

    # 外框加粗一圈，勾勒场地边界
    border_w = max(line_width * 2.5, 0.12)
    _spawn_line("border_n", (span, border_w, line_height), (0.0, half, z))
    _spawn_line("border_s", (span, border_w, line_height), (0.0, -half, z))
    _spawn_line("border_e", (border_w, span, line_height), (half, 0.0, z))
    _spawn_line("border_w", (border_w, span, line_height), (-half, 0.0, z))


def _sync_half_round_log_spawn(cfg: "Go2MultiAgentCenterYardFlatEnvCfg") -> None:
    hl = 0.5 * float(cfg.bar_length)
    r_opt = getattr(cfg, "log_cross_section_radius", None)
    r = float(r_opt) if r_opt is not None else hl
    for i in range(int(getattr(cfg, "num_teams", _NUM_TEAMS))):
        sp = getattr(cfg, f"cfg_rec_prism_{i}").spawn
        if isinstance(sp, MeshHalfRoundLogCfg):
            sp.half_length = hl
            sp.cross_section_radius = r


def _wall_box(
    center: tuple[float, float, float],
    size: tuple[float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    return center, size


def _add_h_bar(
    specs: list,
    x_right: float,
    x_left: float,
    y_center: float,
    t: float,
    zc: float,
    h: float,
) -> None:
    length = x_right - x_left
    specs.append(_wall_box((0.5 * (x_right + x_left), y_center, zc), (length, t, h)))


def _add_h_bar_with_gap(
    specs: list,
    x_right: float,
    x_left: float,
    y_center: float,
    gap_x0: float,
    gap_x1: float,
    t: float,
    zc: float,
    h: float,
) -> None:
    if x_right > gap_x1:
        seg = x_right - gap_x1
        specs.append(_wall_box((gap_x1 + 0.5 * seg, y_center, zc), (seg, t, h)))
    if gap_x0 > x_left:
        seg = gap_x0 - x_left
        specs.append(_wall_box((x_left + 0.5 * seg, y_center, zc), (seg, t, h)))


def _add_v_bar_from_door_wall_to_far_arena_y(
    specs: list,
    x_center: float,
    y_door_wall: float,
    t: float,
    zc: float,
    h: float,
    arena_side_length: float,
    *,
    toward_positive_y: bool,
) -> None:
    """竖墙（沿 y）：从门洞横墙中心向对侧外场墙延伸。"""
    arena_half = 0.5 * float(arena_side_length)
    if toward_positive_y:
        y_min, y_max = float(y_door_wall), arena_half
    else:
        y_min, y_max = -arena_half, float(y_door_wall)
    length = y_max - y_min
    specs.append(_wall_box((x_center, 0.5 * (y_min + y_max), zc), (t, length, h)))


def _add_h_bar_from_door_wall_to_far_arena_x(
    specs: list,
    y_center: float,
    x_door_wall: float,
    t: float,
    zc: float,
    h: float,
    arena_side_length: float,
    *,
    toward_positive_x: bool,
) -> None:
    """横墙（沿 x）：从门洞横墙中心向对侧外场墙延伸。"""
    arena_half = 0.5 * float(arena_side_length)
    if toward_positive_x:
        x_min, x_max = -arena_half, float(x_door_wall)
    else:
        x_min, x_max = float(x_door_wall), arena_half
    length = x_max - x_min
    specs.append(_wall_box((0.5 * (x_min + x_max), y_center, zc), (length, t, h)))


def _team_corner_xy_from_arena(arena_side_length: float, team_corner_inset: float) -> float:
    return 0.5 * float(arena_side_length) - float(team_corner_inset)


def _square_corner_four_team_layout(
    corner_xy: float,
    team_half_sep: float,
    bar_com_z: float,
    robot_z: float,
) -> list[
    tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float, float],
        tuple[float, float, float, float],
    ]
]:
    half = float(team_half_sep)
    z_bar = float(bar_com_z)
    z_robot = float(robot_z)
    c = float(corner_xy)
    teams: list[
        tuple[
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float, float],
            tuple[float, float, float, float],
        ]
    ] = []
    corners = ((1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0))
    for sx, sy in corners:
        cx = sx * c
        cy = sy * c
        inv_len = 1.0 / math.sqrt(2.0)
        radial_x = -sx * inv_len
        radial_y = -sy * inv_len
        tangent_x = -sy * inv_len
        tangent_y = sx * inv_len
        r0 = (cx - half * tangent_x, cy - half * tangent_y, z_robot)
        r1 = (cx + half * tangent_x, cy + half * tangent_y, z_robot)
        bar_pos = (cx, cy, z_bar)
        yaw_bar = math.atan2(tangent_y, tangent_x)
        hz_bar = 0.5 * yaw_bar
        bar_quat = (math.cos(hz_bar), 0.0, 0.0, math.sin(hz_bar))
        yaw_robot = math.atan2(radial_y, radial_x)
        hz_robot = 0.5 * yaw_robot
        robot_quat = (math.cos(hz_robot), 0.0, 0.0, math.sin(hz_robot))
        teams.append((r0, r1, bar_pos, bar_quat, robot_quat))
    return teams


def _door_side_team_lineup_layout(
    door_side: str,
    door_center_xy: tuple[float, float],
    lineup_spacing: float,
    lineup_distance_from_door: float,
    team_half_sep: float,
    bar_com_z: float,
    robot_z: float,
    lineup_offset_scales: tuple[float, ...],
) -> list[
    tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float, float],
        tuple[float, float, float, float],
    ]
]:
    """各队在门洞外侧沿门侧横排：杆轴平行于门洞横墙，双机朝向围栏门洞。"""
    door = str(door_side).lower()
    door_cx, door_cy = float(door_center_xy[0]), float(door_center_xy[1])
    spacing = float(lineup_spacing)
    distance = float(lineup_distance_from_door)
    half = float(team_half_sep)
    z_bar = float(bar_com_z)
    z_robot = float(robot_z)

    teams: list[
        tuple[
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float, float],
            tuple[float, float, float, float],
        ]
    ] = []

    for offset_scale in lineup_offset_scales:
        offset = offset_scale * spacing
        if door == "south":
            cx = door_cx + offset
            cy = door_cy - distance
            tangent = (1.0, 0.0)
            face = (0.0, 1.0)
        elif door == "north":
            cx = door_cx + offset
            cy = door_cy + distance
            tangent = (1.0, 0.0)
            face = (0.0, -1.0)
        elif door == "east":
            cx = door_cx + distance
            cy = door_cy + offset
            tangent = (0.0, 1.0)
            face = (-1.0, 0.0)
        elif door == "west":
            cx = door_cx - distance
            cy = door_cy + offset
            tangent = (0.0, 1.0)
            face = (1.0, 0.0)
        else:
            raise ValueError(f"center_pen_door_side must be one of north/south/east/west, got {door!r}")

        tx, ty = tangent
        r0 = (cx - half * tx, cy - half * ty, z_robot)
        r1 = (cx + half * tx, cy + half * ty, z_robot)
        bar_pos = (cx, cy, z_bar)
        yaw_bar = math.atan2(ty, tx)
        hz_bar = 0.5 * yaw_bar
        bar_quat = (math.cos(hz_bar), 0.0, 0.0, math.sin(hz_bar))
        fx, fy = face
        yaw_robot = math.atan2(fy, fx)
        hz_robot = 0.5 * yaw_robot
        robot_quat = (math.cos(hz_robot), 0.0, 0.0, math.sin(hz_robot))
        teams.append((r0, r1, bar_pos, bar_quat, robot_quat))

    return teams


def _apply_door_side_lineup_layout(cfg: "Go2MultiAgentCenterYardFlatEnvCfg") -> None:
    offsets = _DOOR_SIDE_LINEUP_OFFSETS_TWO if cfg.num_teams == 2 else _DOOR_SIDE_LINEUP_OFFSETS_FOUR
    if len(offsets) != cfg.num_teams:
        raise ValueError(
            f"door-side lineup has {len(offsets)} slots but num_teams={cfg.num_teams}; "
            f"extend lineup_offset_scales or set num_teams accordingly"
        )
    layout = _door_side_team_lineup_layout(
        cfg.center_pen_door_side,
        cfg.center_pen_door_center_xy,
        cfg.team_lineup_spacing_x,
        cfg.team_lineup_distance_from_door,
        cfg.team_robot_half_sep,
        cfg.bar_com_z,
        cfg.robot_com_z,
        offsets,
    )
    for team_idx in range(cfg.num_teams):
        r0, r1, bar_pos, bar_quat, robot_quat = layout[team_idx]
        ri = 2 * team_idx
        rj = ri + 1
        getattr(cfg, f"robot_{ri}").init_state.pos = r0
        getattr(cfg, f"robot_{ri}").init_state.rot = robot_quat
        getattr(cfg, f"robot_{ri}").init_state.joint_pos["R[L,R]_thigh_joint"] = 0.98
        getattr(cfg, f"robot_{rj}").init_state.pos = r1
        getattr(cfg, f"robot_{rj}").init_state.rot = robot_quat
        getattr(cfg, f"robot_{rj}").init_state.joint_pos["R[L,R]_thigh_joint"] = 0.98
        bar_cfg = getattr(cfg, f"cfg_rec_prism_{team_idx}")
        bar_cfg.init_state.pos = bar_pos
        bar_cfg.init_state.rot = bar_quat


def _offset_wall_specs(
    specs: list[tuple[tuple[float, float, float], tuple[float, float, float]]],
    offset_xy: tuple[float, float],
) -> list[tuple[tuple[float, float, float], tuple[float, float, float]]]:
    ox, oy = offset_xy
    if ox == 0.0 and oy == 0.0:
        return specs
    return [((cx + ox, cy + oy, cz), size) for (cx, cy, cz), size in specs]


def _build_center_pen_wall_specs(
    cfg: "Go2MultiAgentCenterYardFlatEnvCfg",
) -> list[tuple[tuple[float, float, float], tuple[float, float, float]]]:
    """场地正中东西向隔墙（y=``arena_mid_wall_y``），门洞沿 x 宽 ``center_pen_door_gap``。"""
    if not cfg.spawn_center_pen:
        return []
    specs: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    t = float(cfg.center_pen_wall_thickness)
    h = float(cfg.center_pen_wall_height)
    zc = 0.5 * h
    gap_half = 0.5 * float(cfg.center_pen_door_gap)
    y_center = float(cfg.arena_mid_wall_y)
    arena_half = 0.5 * float(cfg.arena_side_length)
    _add_h_bar_with_gap(specs, arena_half, -arena_half, y_center, -gap_half, gap_half, t, zc, h)
    return specs


def _make_center_pen_wall_cfg(
    wall_idx: int,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    wall_mat: sim_utils.PreviewSurfaceCfg,
    wall_spawn: sim_utils.RigidBodyPropertiesCfg,
) -> RigidObjectCfg:
    name = f"CenterPenWall_{wall_idx:02d}"
    return RigidObjectCfg(
        prim_path=f"/World/envs/env_.*/{name}",
        spawn=sim_utils.CuboidCfg(
            size=size,
            rigid_props=wall_spawn,
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=wall_mat,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=center, rot=(1.0, 0.0, 0.0, 0.0)),
    )


def _sync_outer_arena_walls(cfg: "Go2MultiAgentCenterYardFlatEnvCfg") -> None:
    cfg.team_corner_xy = _team_corner_xy_from_arena(cfg.arena_side_length, cfg.team_corner_inset)
    half = 0.5 * float(cfg.arena_side_length)
    wt = float(cfg.arena_wall_thickness)
    wh = float(cfg.arena_wall_height)
    zc = 0.5 * wh
    span = float(cfg.arena_side_length) + wt
    edge = half + 0.5 * wt
    if cfg.spawn_arena_walls:
        cfg.cfg_arena_wall_n.init_state.pos = (0.0, edge, zc)
        cfg.cfg_arena_wall_s.init_state.pos = (0.0, -edge, zc)
        cfg.cfg_arena_wall_e.init_state.pos = (edge, 0.0, zc)
        cfg.cfg_arena_wall_w.init_state.pos = (-edge, 0.0, zc)
        for wall_cfg, size in (
            (cfg.cfg_arena_wall_n, (span, wt, wh)),
            (cfg.cfg_arena_wall_s, (span, wt, wh)),
            (cfg.cfg_arena_wall_e, (wt, span, wh)),
            (cfg.cfg_arena_wall_w, (wt, span, wh)),
        ):
            sp = wall_cfg.spawn
            if isinstance(sp, sim_utils.CuboidCfg):
                sp.size = size
                wall_color = tuple(float(c) for c in getattr(cfg, "arena_wall_color", (0.22, 0.45, 0.82)))
                sp.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=wall_color)


def _sync_center_yard_geometry(cfg: "Go2MultiAgentCenterYardFlatEnvCfg") -> None:
    _sync_outer_arena_walls(cfg)
    mid_y = float(cfg.arena_mid_wall_y)
    cfg.center_pen_center_xy = (0.0, mid_y)
    cfg.center_pen_door_center_xy = (0.0, mid_y)
    specs = _build_center_pen_wall_specs(cfg)
    cfg.num_center_pen_walls = len(specs)
    wall_mat = sim_utils.PreviewSurfaceCfg(diffuse_color=cfg.center_pen_wall_color)
    wall_spawn = sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True)
    for i, (center, size) in enumerate(specs):
        setattr(
            cfg,
            f"cfg_center_pen_wall_{i:02d}",
            _make_center_pen_wall_cfg(i, center, size, wall_mat, wall_spawn),
        )


@configclass
class CenterYardEventCfg:
    pass
1
@configclass
class Go2MultiAgentCenterYardFlatEnvCfg(DirectMARLEnvCfg):
    episode_length_s = CENTER_YARD_EPISODE_LENGTH_S
    decimation = CENTER_YARD_DECIMATION
    action_scale = 0.25
    action_space = COOPERATION_SKILL_ACTION_DIM
    action_spaces = {f"cooperation_skill_{i}": COOPERATION_SKILL_ACTION_DIM for i in range(_NUM_TEAMS)}
    observation_space = COOPERATION_SKILL_OBS_DIM
    observation_spaces = {f"cooperation_skill_{i}": COOPERATION_SKILL_OBS_DIM for i in range(_NUM_TEAMS)}
    state_space = -1
    state_spaces = {f"cooperation_skill_{i}": -1 for i in range(_NUM_TEAMS)}
    possible_agents = [f"cooperation_skill_{i}" for i in range(_NUM_TEAMS)]
    num_teams: int = _NUM_TEAMS
    center_pen_center_xy: tuple[float, float] = (0.0, 0.0)
    center_pen_door_center_xy: tuple[float, float] = (0.0, 0.0)

    sim: SimulationCfg = SimulationCfg(
        dt=CENTER_YARD_SIM_DT,
        render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )
    # 15 m 外场 + 外墙略出界；env_spacing 须 ≥ 场地跨度，否则多 env 视觉上叠在一起
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=1, env_spacing=15.5, replicate_physics=True)
    events: CenterYardEventCfg = CenterYardEventCfg()

    arena_side_length: float = 15.0
    team_corner_inset: float = 1.0
    team_corner_xy: float = 6.5
    spawn_arena_walls: bool = True
    arena_wall_thickness: float = 0.2
    arena_wall_height: float = 1.0
    arena_wall_color: tuple[float, float, float] = (0.22, 0.45, 0.82)  # 蓝色外墙，区别于地面黄网格
    arena_ground_color: tuple[float, float, float] = (0.02, 0.02, 0.02)  # 近黑地板，提高俯视对比
    # 黄色条纹网格（仅视觉）；spacing 为网格间距（米）
    spawn_arena_ground_grid: bool = True
    arena_ground_grid_spacing: float = 1.0
    arena_ground_grid_line_width: float = 0.05
    arena_ground_grid_color: tuple[float, float, float] = (0.42, 0.38, 0.22)  # 低饱和暗黄
    arena_ground_grid_emissive: tuple[float, float, float] = (0.04, 0.035, 0.01)  # 几乎不发光

    bar_length: float = 2.0
    log_cross_section_radius: float | None = 0.10
    team_robot_half_sep: float = 0.55
    bar_com_z: float = 0.39
    robot_com_z: float = 0.32

    center_pen_side_length: float = 4.0
    center_pen_wall_thickness: float = 0.15
    center_pen_wall_height: float = 0.8
    center_pen_door_gap: float = CENTER_YARD_DOOR_GAP
    # 场地正中东西向隔墙 y（米）；门洞沿 x 宽 ``center_pen_door_gap``
    arena_mid_wall_y: float = 0.0
    center_pen_side_wall_door_extension: float = 0.0
    center_pen_door_side: str = "south"
    center_pen_shift_toward_arena_center: float = 0.0
    center_pen_wall_color: tuple[float, float, float] = (0.22, 0.45, 0.82)  # 与外墙同色蓝
    spawn_center_pen: bool = True
    num_center_pen_walls: int = 0
    # 到中心小围栏中心的距离查表：训练时直接加载预生成 .npz，不做运行时建表
    distance_lut_cell_size: float = 0.1
    distance_lut_path: str = ""  # 空则使用 data/center_yard_pen_distance_lut.npz
    distance_lut_build_at_runtime: bool = False
    cooperation_skill_lidar_num_rays: int = COOPERATION_SKILL_LIDAR_NUM_RAYS
    cooperation_skill_lidar_max_range: float = 11.0
    cooperation_skill_lidar_robot_radius: float = 0.35

    # Speed MAPPO 预训练身体控制（冻结）；输入为 cooperation_skill 解码后的杆速指令
    pretrained_body_control_dir: str = DEFAULT_GO2_BODY_CHECKPOINT_DIR

    # 高层 cooperation_skill → 杆速指令；底层 Speed 预训练 body 执行关节控制
    cooperation_skill_control_period_s: float = CENTER_YARD_COOPERATION_SKILL_CONTROL_PERIOD_S
    command_v_forward_max: float = 1.0
    command_target_log_com_z: float = 0.38

    # 训练轨迹俯视图：由 ``train.py --trajectory_log`` 写入 ``trajectory_log_dir``；默认关闭
    trajectory_log_enabled: bool = False
    trajectory_log_interval: int = 50
    trajectory_log_subdir: str = "trajectories"
    trajectory_log_dir: str = ""
    trajectory_log_env_index: int = 0
    # 轨迹 PNG 上每隔该秒数绘制杆姿态线段（质心 ± bar_half_length）；<=0 关闭
    trajectory_log_pose_interval_s: float = 2.0
    # play --debug / 非 headless GUI 时在杆上显示解码指令箭头；headless 训练默认关闭
    command_debug_vis: bool = False

    # 模仿学习：训练前若干轮用预制轨迹覆盖杆速指令 ``_commands``（低层 body 输入）；观测/奖励照常
    # 须 train.py --imitation_warmup 才会真正启用；轮数/decay 以本 cfg 为准，除非 CLI 显式覆盖
    imitation_learning_enabled: bool = True
    imitation_learning_warmup_episodes: int = 20
    # warmup 结束后线性衰减 demo 混合比例（1→0）的 HARL 训练轮数；0 表示硬切换
    imitation_learning_decay_episodes: int = 10
    imitation_trajectory_path: str = _DOOR_ENTRY_DEMO_PATH
    imitation_trajectory_mirror_path: str = _DOOR_ENTRY_DEMO_MIRROR_PATH
    imitation_trajectory_dual_mode: str = "even_odd"  # even_odd | random
    # warmup/decay 阶段（demo mix>0）全部 env 步参与 actor PPO，加速拟合 demo
    imitation_warmup_all_steps_actor_train: bool = True
    # 全 demo warmup（episode≤warmup_episodes）专用 HARL 超参；decay 起恢复 yaml 基线
    imitation_warmup_tune_enabled: bool = True
    imitation_warmup_actor_lr: float = 5e-4
    imitation_warmup_critic_lr: float = 3e-4
    imitation_warmup_entropy_coef: float = 0.005
    imitation_warmup_clip_param: float = 0.3
    # 每局前 N 个决策步放大 DiagGaussian std（collect 与 PPO update 同一分布）
    reset_action_std_boost_enabled: bool = True
    reset_action_std_boost_decisions: int = 2
    reset_action_std_scale: float = 2.0
    # 每 hold 周期 counter==period//2 的中间 env 步纳入 actor PPO（约 2× 决策样本；env 仍 1 Hz 更新杆指令）
    cooperation_skill_midpoint_actor_train_enabled: bool = True
    # 过门阶段（与侧移奖励同范围）：该 env 全部 hold 步纳入 actor PPO（控制仍 1 Hz）
    door_cross_lateral_phase_actor_train_enabled: bool = True
    # 过门阶段：纯侧移且 Δf(d)>0 时，额外奖励 = scale × 本队当前绝对距离奖励
    door_cross_lateral_abs_match_reward_enabled: bool = True
    door_cross_lateral_abs_match_scale: float = 90.0
    door_cross_lateral_cmd_eps: float = 0.1
    door_cross_lateral_v_along_min: float = 0.1
    door_cross_lateral_phase_x_band_m: float = 1.0
    door_cross_lateral_phase_y_band_m: float = 2.0
    # 队间距（沿门洞横墙方向）与门洞中心到各队杆心的门外侧距离
    team_lineup_spacing_x: float = 3.0
    team_lineup_distance_from_door: float = 5.0

    robot_0: ArticulationCfg = UNITREE_GO2_CFG.replace(prim_path="/World/envs/env_.*/Robot_0")
    robot_1: ArticulationCfg = UNITREE_GO2_CFG.replace(prim_path="/World/envs/env_.*/Robot_1")
    robot_2: ArticulationCfg = UNITREE_GO2_CFG.replace(prim_path="/World/envs/env_.*/Robot_2")
    robot_3: ArticulationCfg = UNITREE_GO2_CFG.replace(prim_path="/World/envs/env_.*/Robot_3")
    robot_4: ArticulationCfg = UNITREE_GO2_CFG.replace(prim_path="/World/envs/env_.*/Robot_4")
    robot_5: ArticulationCfg = UNITREE_GO2_CFG.replace(prim_path="/World/envs/env_.*/Robot_5")
    robot_6: ArticulationCfg = UNITREE_GO2_CFG.replace(prim_path="/World/envs/env_.*/Robot_6")
    robot_7: ArticulationCfg = UNITREE_GO2_CFG.replace(prim_path="/World/envs/env_.*/Robot_7")

    _wall_mat = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.22, 0.45, 0.82))
    _wall_spawn = sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True)
    cfg_arena_wall_n = RigidObjectCfg(
        prim_path="/World/envs/env_.*/ArenaWall_N",
        spawn=sim_utils.CuboidCfg(
            size=(15.2, 0.2, 1.0),
            rigid_props=_wall_spawn,
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=_wall_mat,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 7.6, 0.5), rot=(1.0, 0.0, 0.0, 0.0)),
    )
    cfg_arena_wall_s = RigidObjectCfg(
        prim_path="/World/envs/env_.*/ArenaWall_S",
        spawn=sim_utils.CuboidCfg(
            size=(15.2, 0.2, 1.0),
            rigid_props=_wall_spawn,
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=_wall_mat,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, -7.6, 0.5), rot=(1.0, 0.0, 0.0, 0.0)),
    )
    cfg_arena_wall_e = RigidObjectCfg(
        prim_path="/World/envs/env_.*/ArenaWall_E",
        spawn=sim_utils.CuboidCfg(
            size=(0.2, 15.2, 1.0),
            rigid_props=_wall_spawn,
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=_wall_mat,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(7.6, 0.0, 0.5), rot=(1.0, 0.0, 0.0, 0.0)),
    )
    cfg_arena_wall_w = RigidObjectCfg(
        prim_path="/World/envs/env_.*/ArenaWall_W",
        spawn=sim_utils.CuboidCfg(
            size=(0.2, 15.2, 1.0),
            rigid_props=_wall_spawn,
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=_wall_mat,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-7.6, 0.0, 0.5), rot=(1.0, 0.0, 0.0, 0.0)),
    )

    _bar_colors = (
        (0.52, 0.32, 0.14),
        (0.42, 0.28, 0.12),
        (0.38, 0.24, 0.10),
        (0.48, 0.30, 0.16),
    )
    _bar_physics_material = sim_utils.RigidBodyMaterialCfg(
        friction_combine_mode="multiply",
        restitution_combine_mode="multiply",
        static_friction=1.2,
        dynamic_friction=1.2,
        restitution=0.0,
    )
    cfg_rec_prism_0 = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Bar_0",
        spawn=MeshHalfRoundLogCfg(
            half_length=0.5 * bar_length,
            cross_section_radius=0.10,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=8),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=_bar_physics_material,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=_bar_colors[0]),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, bar_com_z), rot=(1.0, 0.0, 0.0, 0.0)),
    )
    cfg_rec_prism_1 = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Bar_1",
        spawn=MeshHalfRoundLogCfg(
            half_length=0.5 * bar_length,
            cross_section_radius=0.10,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=8),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=_bar_physics_material,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=_bar_colors[1]),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, bar_com_z), rot=(1.0, 0.0, 0.0, 0.0)),
    )
    cfg_rec_prism_2 = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Bar_2",
        spawn=MeshHalfRoundLogCfg(
            half_length=0.5 * bar_length,
            cross_section_radius=0.10,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=8),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=_bar_physics_material,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=_bar_colors[2]),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, bar_com_z), rot=(1.0, 0.0, 0.0, 0.0)),
    )
    cfg_rec_prism_3 = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Bar_3",
        spawn=MeshHalfRoundLogCfg(
            half_length=0.5 * bar_length,
            cross_section_radius=0.10,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=8),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=_bar_physics_material,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=_bar_colors[3]),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, bar_com_z), rot=(1.0, 0.0, 0.0, 0.0)),
    )

    fall_penalty: float = -20.0  # 仅摔倒队伍在该步获得；机器狗或杆任一判定为 fall 即触发
    # 杆质心首次穿过正中隔墙北侧：进门队一次性奖励；同事件其他 active 队伴生奖励；每队每局仅一次
    door_passage_reward: float = 50.0
    door_passage_reward_other_teams: float = 10.0
    # 进门判定线相对隔墙北侧面 (+y) 再向北偏移（米）；杆心 y > 墙北缘 + 此值 时计入门
    door_passage_north_offset_m: float = 0.5
    # 稠密距离奖励（两项叠加，共用 f(d)=exp(-(d/L)^beta)）：
    #   绝对：每队 ``scale * (f(d_本队) + teammate_scale * sum_{j!=i} f(d_j)) * step_dt``
    #   Δ：``scale_pos * max(Δf,0) + scale_neg * min(Δf,0)``（每队各自 d；靠近/远离可设不同系数）
    episode_distance_reward_scale: float = 6
    episode_distance_reward_teammate_scale: float = 0.2
    episode_distance_delta_reward_scale_positive: float = 70
    episode_distance_delta_reward_scale_negative: float = 25
    episode_distance_reward_grad_peak_m: float = 8.0
    episode_distance_reward_shape_beta: float = 3.0
    # True：单队 fall 仅终止该队采样，另一队可继续探索；全局 reset 需任一队 done 或 timeout（Isaac 整 env reset）
    independent_team_episode: bool = True
    # 各队杆测地距离均 < 阈值时任务完成、整 env reset，每队一次性 ``task_complete_reward``；<=0 关闭
    task_complete_pen_distance_threshold: float = 3.0
    task_complete_reward: float = 50.0
    bar_z_min_pos = 0.32
    robot_min_z_pos = 0.2
    max_bar_roll_angle_rad = 0.7

    def __post_init__(self) -> None:
        _sync_center_yard_geometry(self)
        _apply_door_side_lineup_layout(self)
        _sync_half_round_log_spawn(self)
        self.command_target_log_com_z = float(self.bar_com_z)
        sync_cooperation_skill_spaces(self)


class Go2MultiAgentCenterYardBar(DirectMARLEnv):
    """多队 Go2 抬杆：默认 2 队门侧横排 + 正中隔墙门洞。"""

    cfg: Go2MultiAgentCenterYardFlatEnvCfg

    def __init__(self, cfg: Go2MultiAgentCenterYardFlatEnvCfg, render_mode: str | None = None, **kwargs):
        self.num_teams = int(cfg.num_teams)
        self.num_robots = self.num_teams * 2
        self.robot_to_team = {i: i // 2 for i in range(self.num_robots)}
        self.team_to_robots = {t: [2 * t, 2 * t + 1] for t in range(self.num_teams)}
        self._command_vis_from_play = bool(kwargs.get("debug", False))
        _sync_center_yard_geometry(cfg)
        _sync_half_round_log_spawn(cfg)
        super().__init__(cfg, render_mode, **kwargs)

        if not bool(kwargs.get("headless", False)):
            if self._command_vis_from_play or bool(cfg.command_debug_vis):
                self.set_debug_vis(True)

        self._cooperation_skill_period_steps = cooperation_skill_control_period_steps(
            self.step_dt, float(self.cfg.cooperation_skill_control_period_s)
        )
        self._pen_distance_lut = CenterYardPenDistanceLUT.from_cfg(self.cfg, device=self.device)
        self._cached_team_pen_dists: torch.Tensor | None = None
        self._cached_team_pen_grads_xy: torch.Tensor | None = None
        obstacle_params = obstacle_params_from_env_cfg(self.cfg)
        self._yard_wall_rects = wall_rects_tensor_from_obstacle_params(obstacle_params, device=self.device)

        self.actions = {
            agent: torch.zeros(self.num_envs, action_space, device=self.device)
            for agent, action_space in self.cfg.action_spaces.items()
        }
        self.previous_actions = {
            agent: torch.zeros(self.num_envs, action_space, device=self.device)
            for agent, action_space in self.cfg.action_spaces.items()
        }
        self._robot_body_actions = {
            f"robot_{i}": torch.zeros(self.num_envs, GO2_NUM_JOINTS, device=self.device) for i in range(self.num_robots)
        }
        self._robot_previous_body_actions = {
            f"robot_{i}": torch.zeros(self.num_envs, GO2_NUM_JOINTS, device=self.device) for i in range(self.num_robots)
        }
        self._commands = torch.zeros(self.num_envs, self.num_teams, 4, device=self.device)
        self._held_cooperation_skill_actions = torch.zeros(
            self.num_envs, self.num_teams, COOPERATION_SKILL_ACTION_DIM, device=self.device
        )
        self._cooperation_skill_step_counter = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        # 本局已执行的 cooperation_skill 决策序号（0 起）；勿用 episode_length_buf（reset 时会随机化）
        self._cooperation_skill_decision_index = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._decisions_since_reset = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        self._imitation_warmup_active = False
        self._imitation_demo_mix_ratio = 0.0
        self._imitation_trajectory: CenterYardImitationTrajectory | None = None
        self._imitation_use_mirror = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if bool(self.cfg.imitation_learning_enabled):
            period_steps = center_yard_cooperation_skill_period_steps(
                float(self.cfg.cooperation_skill_control_period_s),
                float(self.cfg.sim.dt),
                int(self.cfg.decimation),
            )
            episode_steps = center_yard_episode_length_steps(
                float(self.cfg.episode_length_s),
                float(self.cfg.sim.dt),
                int(self.cfg.decimation),
            )
            num_decisions = max(1, episode_steps // period_steps)
            self._imitation_trajectory = CenterYardImitationTrajectory.from_cfg(
                num_teams=self.num_teams,
                num_decisions=num_decisions,
                trajectory_path=str(self.cfg.imitation_trajectory_path),
                mirror_trajectory_path=str(self.cfg.imitation_trajectory_mirror_path),
                command_target_log_com_z=float(self.cfg.command_target_log_com_z),
            )
            if getattr(self._imitation_trajectory, "is_dual", False):
                self._imitation_use_mirror = imitation_env_use_mirror_mask(
                    self.num_envs,
                    device=self.device,
                    mode=str(self.cfg.imitation_trajectory_dual_mode),
                )

        self._episode_sums = {
            "fall_penalty": torch.zeros(self.num_envs, dtype=torch.float, device=self.device),
            "distance_reward": torch.zeros(self.num_envs, dtype=torch.float, device=self.device),
            "distance_delta_reward": torch.zeros(self.num_envs, dtype=torch.float, device=self.device),
            "distance_delta_reward_positive": torch.zeros(self.num_envs, dtype=torch.float, device=self.device),
            "distance_delta_reward_negative": torch.zeros(self.num_envs, dtype=torch.float, device=self.device),
            "door_passage_reward": torch.zeros(self.num_envs, dtype=torch.float, device=self.device),
            "door_cross_lateral_reward": torch.zeros(self.num_envs, dtype=torch.float, device=self.device),
            "task_complete_reward": torch.zeros(self.num_envs, dtype=torch.float, device=self.device),
        }
        for team_idx in range(self.num_teams):
            self._episode_sums[f"distance_delta_reward_team_{team_idx}"] = torch.zeros(
                self.num_envs, dtype=torch.float, device=self.device
            )
            self._episode_sums[f"door_cross_lateral_reward_team_{team_idx}"] = torch.zeros(
                self.num_envs, dtype=torch.float, device=self.device
            )
        self._episode_sum_log_cn = _center_yard_episode_sum_log_cn(self.num_teams)
        self._task_completed_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._task_newly_completed_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._episode_door_passage_count = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self._team_door_passage_rewarded = torch.zeros(
            self.num_envs, self.num_teams, dtype=torch.bool, device=self.device
        )
        self._team_done_buf = torch.zeros(self.num_envs, self.num_teams, dtype=torch.bool, device=self.device)
        self._team_newly_fallen_buf = torch.zeros(self.num_envs, self.num_teams, dtype=torch.bool, device=self.device)
        self._prev_team_pen_shape_buf = torch.zeros(
            self.num_envs, self.num_teams, dtype=torch.float, device=self.device
        )

        self._body_policies = load_go2_body_policies_for_center_yard(
            resolve_body_checkpoint_dir(self.cfg.pretrained_body_control_dir),
            GO2_OBS_DIM,
            GO2_NUM_JOINTS,
            self.num_robots,
            self.device,
        )

        self._trajectory_log_env_index = int(self.cfg.trajectory_log_env_index)
        self._trajectory_log_interval = max(1, int(self.cfg.trajectory_log_interval))
        self._trajectory_log_enabled = bool(self.cfg.trajectory_log_enabled) and bool(self.cfg.trajectory_log_dir)
        self._trajectory_log_dir: Path | None = None
        self._trajectory_global_episode = 0
        self._trajectory_buffer: list[np.ndarray] = []
        if self._trajectory_log_enabled:
            self._trajectory_log_dir = Path(str(self.cfg.trajectory_log_dir)).expanduser().resolve()
            self._trajectory_log_dir.mkdir(parents=True, exist_ok=True)
            print(
                f"[CenterYard] 轨迹 PNG 日志 → {self._trajectory_log_dir}，"
                f"每 {self._trajectory_log_interval} 局保存一次（env_{self._trajectory_log_env_index}）"
            )

        self._sync_prev_team_pen_shape_buf(
            torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        )

    def _record_trajectory_sample(self) -> None:
        if not self._trajectory_log_enabled or self._trajectory_log_dir is None:
            return
        env_idx = self._trajectory_log_env_index
        if env_idx < 0 or env_idx >= self.num_envs:
            return
        origins_xy = self.scene.env_origins[env_idx, :2]
        teams_pose: list[np.ndarray] = []
        for team_idx in range(self.num_teams):
            bar_xy = self._team_bar(team_idx).data.root_com_pos_w[env_idx, :2] - origins_xy
            axis_xy = self._log_axis_xy_w(team_idx)[env_idx]
            teams_pose.append(
                torch.cat([bar_xy, axis_xy], dim=-1).detach().cpu().numpy()
            )
        self._trajectory_buffer.append(np.stack(teams_pose, axis=0))

    def _invalidate_team_bar_pose_cache(self) -> None:
        """``write_root_state_to_sim`` 只写 sim，不刷新 ``root_com_state_w`` 时间戳；reset 后需失效缓存。"""
        for team_idx in range(self.num_teams):
            bar_data = self._team_bar(team_idx).data
            bar_data._root_com_state_w.timestamp = -1.0
            bar_data._root_state_w.timestamp = -1.0
            bar_data._root_link_state_w.timestamp = -1.0

    def _maybe_export_trajectory_png(self, reset_env_ids: torch.Tensor) -> None:
        if not self._trajectory_log_enabled or self._trajectory_log_dir is None:
            return
        env_idx = self._trajectory_log_env_index
        if not torch.any(reset_env_ids == env_idx):
            return

        # 终止步的物理状态在 step() 内已更新，但尚未写入 buffer；在 reset 前补录最后一帧。
        self._record_trajectory_sample()

        self._trajectory_global_episode += 1
        should_save = (
            self._trajectory_global_episode % self._trajectory_log_interval == 0
            and len(self._trajectory_buffer) >= 2
        )
        if should_save:
            goal_xy = self._pen_distance_lut.meta.distance_goal_xy
            episode_dur_s = float(self.episode_length_buf[env_idx].item()) * float(self.step_dt)
            out = save_center_yard_trajectory_png(
                self._trajectory_log_dir / f"ep_{self._trajectory_global_episode:06d}.png",
                np.stack(self._trajectory_buffer, axis=0),
                self._yard_wall_rects,
                arena_half=0.5 * float(self.cfg.arena_side_length),
                distance_goal_xy=goal_xy,
                episode_index=self._trajectory_global_episode,
                episode_duration_s=episode_dur_s,
                num_teams=self.num_teams,
                control_step_dt=float(self.step_dt),
                pose_sample_interval_s=float(self.cfg.trajectory_log_pose_interval_s),
                bar_half_length=0.5 * float(self.cfg.bar_length),
            )
            print(f"[CenterYard] 已保存轨迹 PNG: {out}（{episode_dur_s:.2f}s）")
        self._trajectory_buffer.clear()

    def _team_bar(self, team_idx: int) -> RigidObject:
        return self.bars[f"bar_{team_idx}"]

    def _mate_id(self, robot_id: str) -> str:
        idx = int(robot_id.split("_")[1])
        mate_idx = idx + 1 if idx % 2 == 0 else idx - 1
        return f"robot_{mate_idx}"

    def _invalidate_pen_lut_cache(self) -> None:
        self._cached_team_pen_dists = None
        self._cached_team_pen_grads_xy = None

    def _refresh_pen_lut_cache(self) -> None:
        """每 env 步各队杆心一次查表（距离 + 梯度），供 obs / reward / done 共用。"""
        origins_xy = self.scene.env_origins[:, :2]
        dists = torch.zeros(self.num_envs, self.num_teams, device=self.device)
        grads = torch.zeros(self.num_envs, self.num_teams, 2, device=self.device)
        for t in range(self.num_teams):
            bar_xy = self._team_bar(t).data.root_com_pos_w[:, :2] - origins_xy
            dist, grad = self._pen_distance_lut.query_distance_and_gradient_xy(bar_xy)
            dists[:, t] = dist
            grads[:, t] = grad
        self._cached_team_pen_dists = dists
        self._cached_team_pen_grads_xy = grads

    def _pen_center_distance_local_xy(self, xy: torch.Tensor) -> torch.Tensor:
        """env 局部 ``xy`` (..., 2) → 测地距离查表（米）；围栏内部不为 0。"""
        return self._pen_distance_lut.query(xy)

    def _team_bar_pen_distances(self) -> torch.Tensor:
        """各队原木质心到房间中心的测地距离（查表），形状 ``(num_envs, num_teams)``。"""
        if self._cached_team_pen_dists is None:
            self._refresh_pen_lut_cache()
        return self._cached_team_pen_dists

    def _get_task_complete_mask(self) -> torch.Tensor:
        """各队杆测地距离均低于阈值时视为任务完成，形状 ``(num_envs,)``。"""
        threshold = float(self.cfg.task_complete_pen_distance_threshold)
        if threshold <= 0.0:
            return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        team_dists = self._team_bar_pen_distances()
        return torch.all(team_dists < threshold, dim=1)

    def _team_bar_pen_distance_sum(self) -> torch.Tensor:
        """各队原木质心到房间中心的测地距离（查表）之和，形状 ``(num_envs,)``。"""
        return self._team_bar_pen_distances().sum(dim=1)

    def _team_effective_pen_distances(self) -> torch.Tensor:
        """各队测地杆距之和（每队共享同一总距离），形状 ``(num_envs, num_teams)``。"""
        return self._team_bar_pen_distance_sum().unsqueeze(-1).expand(-1, self.num_teams)

    def _sync_prev_team_pen_shape_buf(self, env_ids: torch.Tensor) -> None:
        """reset 后把 ``f(d)`` 基准设为当前测地距离，使新 episode 首步 Δ=0。"""
        if len(env_ids) == 0:
            return
        dists = self._team_bar_pen_distances()[env_ids]
        self._prev_team_pen_shape_buf[env_ids] = _episode_distance_reward_factor(
            dists,
            float(self.cfg.episode_distance_reward_grad_peak_m),
            float(self.cfg.episode_distance_reward_shape_beta),
        )

    def _should_update_cooperation_skill(self) -> torch.Tensor:
        return self._cooperation_skill_step_counter == 0

    def set_imitation_demo_mix_ratio(self, mix_ratio: float) -> None:
        """由 HARL runner 设置 demo 混合比例 ∈ [0, 1]；1=全 demo，0=全策略。"""
        if self._imitation_trajectory is None:
            self._imitation_demo_mix_ratio = 0.0
            self._imitation_warmup_active = False
            return
        mix = float(max(0.0, min(1.0, mix_ratio)))
        self._imitation_demo_mix_ratio = mix
        self._imitation_warmup_active = mix > 0.0

    def set_imitation_warmup_active(self, active: bool) -> None:
        """兼容旧接口：True→mix=1，False→mix=0。"""
        self.set_imitation_demo_mix_ratio(1.0 if active else 0.0)

    def _demo_bar_commands_for_envs(self, env_ids_t: torch.Tensor) -> torch.Tensor:
        decision_idx = self._cooperation_skill_decision_index[env_ids_t]
        traj_kwargs = {}
        if getattr(self._imitation_trajectory, "is_dual", False):
            traj_kwargs["env_use_mirror"] = self._imitation_use_mirror[env_ids_t]
        return self._imitation_trajectory.bar_commands_for_decision(
            decision_idx,
            self.scene.env_origins[env_ids_t, 2],
            self.device,
            **traj_kwargs,
        )

    def _apply_demo_bar_commands(self, env_ids: torch.Tensor) -> None:
        """预制轨迹杆速指令（仅 ``env_ids`` 子集）。"""
        if env_ids.numel() == 0 or self._imitation_trajectory is None:
            return
        self._commands[env_ids] = self._demo_bar_commands_for_envs(env_ids)

    def _apply_per_env_demo_or_policy_bar_commands(
        self,
        actions: dict[str, torch.Tensor],
        env_ids: torch.Tensor,
    ) -> None:
        """``mix_ratio`` 决定 demo 槽位数：demo env 走轨迹，其余 env 走策略 decode。"""
        if env_ids.numel() == 0 or self._imitation_trajectory is None:
            return
        demo_slot = imitation_env_use_demo_mask(
            self.num_envs, self._imitation_demo_mix_ratio, self.device
        )
        demo_ids = env_ids[demo_slot[env_ids]]
        policy_ids = env_ids[~demo_slot[env_ids]]
        if demo_ids.numel() > 0:
            self._apply_demo_bar_commands(demo_ids)
        if policy_ids.numel() > 0:
            self._apply_cooperation_skill_actions(actions, env_ids=policy_ids)

    def _decode_cooperation_skill_actions(
        self,
        team_idx: int,
        raw_action: torch.Tensor,
        env_ids: torch.Tensor | slice | None = None,
    ) -> None:
        """3 维高层动作 (vx, vy, vyaw) → 杆速指令 ``(v_forward, ω_yaw, v_along, z)``。"""
        if env_ids is None:
            env_ids = slice(None)
        v_forward, v_yaw, v_along, z_target = decode_cooperation_skill_to_bar_commands(
            raw_action[env_ids],
            float(self.cfg.command_v_forward_max),
            self.scene.env_origins[env_ids, 2],
            float(self.cfg.command_target_log_com_z),
        )
        self._commands[env_ids, team_idx, 0] = v_forward
        self._commands[env_ids, team_idx, 1] = v_yaw
        self._commands[env_ids, team_idx, 2] = v_along
        self._commands[env_ids, team_idx, 3] = z_target

    def _apply_cooperation_skill_actions(
        self,
        actions: dict[str, torch.Tensor],
        env_ids: torch.Tensor | slice | None = None,
    ) -> None:
        if env_ids is None:
            env_ids = slice(None)
        for team_idx in range(self.num_teams):
            agent_id = cooperation_skill_agent_id(team_idx)
            raw = actions[agent_id].clamp(-1.0, 1.0)
            self._held_cooperation_skill_actions[env_ids, team_idx] = raw[env_ids]
            self._decode_cooperation_skill_actions(team_idx, raw, env_ids=env_ids)

    def _advance_cooperation_skill_clock(self) -> None:
        self._cooperation_skill_step_counter += 1
        wrap = self._cooperation_skill_step_counter >= self._cooperation_skill_period_steps
        self._cooperation_skill_step_counter[wrap] = 0

    def _init_team_velocity_commands(self, env_ids: torch.Tensor) -> None:
        n_reset = len(env_ids)
        if n_reset == 0:
            return
        self._commands[env_ids] = 0.0
        self._held_cooperation_skill_actions[env_ids] = 0.0
        z_base = float(self.cfg.command_target_log_com_z) + self.scene.env_origins[env_ids, 2]
        for team_idx in range(self.num_teams):
            self._commands[env_ids, team_idx, 3] = z_base

    def _zero_commands_for_done_teams(self) -> None:
        """已终止队伍不再接收 cooperation skill 速度指令。"""
        if not self.cfg.independent_team_episode:
            return
        for team_idx in range(self.num_teams):
            done = self._team_done_buf[:, team_idx]
            if not torch.any(done):
                continue
            self._commands[done, team_idx] = 0.0
            z_base = float(self.cfg.command_target_log_com_z) + self.scene.env_origins[done, 2]
            self._commands[done, team_idx, 3] = z_base

    def step(self, actions):
        self.extras["log"] = {}
        actions = {agent: action.to(self.device) for agent, action in actions.items()}

        if self.cfg.action_noise_model:
            for agent, action in actions.items():
                if agent in self._action_noise_model:
                    actions[agent] = self._action_noise_model[agent].apply(action)

        self._pre_physics_step(actions)

        # rgb_array（RecordVideo / 无头录制）也必须在物理环内 render，否则抓到的全是黑帧
        is_rendering = (
            self.sim.has_gui() or self.sim.has_rtx_sensors() or self.render_mode == "rgb_array"
        )
        for _ in range(self.cfg.decimation):
            self._sim_step_counter += 1
            self._apply_action()
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            if self._sim_step_counter % self.cfg.sim.render_interval == 0 and is_rendering:
                self.sim.render()
            self.scene.update(dt=self.physics_dt)

        self.episode_length_buf += 1
        self.common_step_counter += 1

        self._invalidate_pen_lut_cache()
        self.terminated_dict, self.time_out_dict = self._get_dones()
        if self.cfg.independent_team_episode:
            time_out = self.time_out_dict[self.cfg.possible_agents[0]]
            all_teams_done = self._team_done_buf.all(dim=1)
            self.reset_buf[:] = torch.logical_or(all_teams_done, time_out)
        else:
            self.reset_buf[:] = torch.logical_or(
                torch.stack(list(self.terminated_dict.values())),
                torch.stack(list(self.time_out_dict.values())),
            ).any(dim=0)

        self.reward_dict = self._get_rewards()

        reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if len(reset_env_ids) > 0:
            self._reset_idx(reset_env_ids)

        if self.cfg.events:
            if "interval" in self.event_manager.available_modes:
                self.event_manager.apply(mode="interval", dt=self.step_dt)

        self.obs_dict = self._get_observations()
        self.agents = [agent for agent in self.cfg.possible_agents if agent in self.obs_dict]

        if self.cfg.observation_noise_model:
            for agent, obs in self.obs_dict.items():
                if agent in self._observation_noise_model:
                    self.obs_dict[agent] = self._observation_noise_model[agent].apply(obs)

        return self.obs_dict, self.reward_dict, self.terminated_dict, self.time_out_dict, self.extras

    def _setup_scene(self):
        self.robots = {}
        self.bars = {}
        self.arena_walls = {}
        self.center_pen_walls = {}
        _spawn_center_yard_ground_plane(
            prim_path="/World/ground",
            size=(2.0e6, 2.0e6),
            color=self.cfg.arena_ground_color,
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
                restitution=0.0,
            ),
        )
        if bool(getattr(self.cfg, "spawn_arena_ground_grid", True)):
            _spawn_arena_yellow_stripe_grid(
                float(self.cfg.arena_side_length),
                spacing=float(getattr(self.cfg, "arena_ground_grid_spacing", 1.0)),
                line_width=float(getattr(self.cfg, "arena_ground_grid_line_width", 0.05)),
                color=tuple(getattr(self.cfg, "arena_ground_grid_color", (0.42, 0.38, 0.22))),
                emissive_color=tuple(getattr(self.cfg, "arena_ground_grid_emissive", (0.04, 0.035, 0.01))),
            )

        if self.cfg.spawn_center_pen:
            for i in range(self.cfg.num_center_pen_walls):
                attr = f"cfg_center_pen_wall_{i:02d}"
                key = f"center_pen_wall_{i:02d}"
                wall_cfg = self.cfg.__dict__[attr]
                self.center_pen_walls[key] = RigidObject(wall_cfg)
                self.scene.rigid_objects[key] = self.center_pen_walls[key]

        if self.cfg.spawn_arena_walls:
            for tag, attr in (
                ("n", "cfg_arena_wall_n"),
                ("s", "cfg_arena_wall_s"),
                ("e", "cfg_arena_wall_e"),
                ("w", "cfg_arena_wall_w"),
            ):
                self.arena_walls[tag] = RigidObject(self.cfg.__dict__[attr])
                self.scene.rigid_objects[f"arena_wall_{tag}"] = self.arena_walls[tag]

        for i in range(self.num_robots):
            robot_id = f"robot_{i}"
            self.robots[robot_id] = Articulation(getattr(self.cfg, robot_id))
            self.scene.articulations[robot_id] = self.robots[robot_id]

        for i in range(self.num_teams):
            key = f"bar_{i}"
            self.bars[key] = RigidObject(self.cfg.__dict__[f"cfg_rec_prism_{i}"])
            self.scene.rigid_objects[key] = self.bars[key]

        self.scene.clone_environments(copy_from_source=False)
        self.scene.filter_collisions(global_prim_paths=["/World/ground"])
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: dict[str, torch.Tensor]):
        self._zero_commands_for_done_teams()

        update_mask = self._should_update_cooperation_skill()
        if torch.any(update_mask):
            update_ids = update_mask.nonzero(as_tuple=False).view(-1)
            if self._imitation_demo_mix_ratio > 0.0 and self._imitation_trajectory is not None:
                self._apply_per_env_demo_or_policy_bar_commands(actions, env_ids=update_ids)
                demo_slot = imitation_env_use_demo_mask(
                    self.num_envs, self._imitation_demo_mix_ratio, self.device
                )
                demo_update = update_ids[demo_slot[update_ids]]
                if demo_update.numel() > 0:
                    self._cooperation_skill_decision_index[demo_update] += 1
            else:
                self._apply_cooperation_skill_actions(actions, env_ids=update_ids)
            for agent_id in self.cfg.possible_agents:
                self.actions[agent_id][update_ids] = actions[agent_id][update_ids].clone()
            self._zero_commands_for_done_teams()
            self._decisions_since_reset[update_ids] += 1
        self._advance_cooperation_skill_clock()

        body_obs = self._get_body_observations()
        body_actions = infer_body_actions(self._body_policies, body_obs, self.device)
        self.processed_actions = {}
        for robot_id, robot in self.robots.items():
            self._robot_body_actions[robot_id] = body_actions[robot_id].clone()
            self.processed_actions[robot_id] = (
                self.cfg.action_scale * self._robot_body_actions[robot_id] + robot.data.default_joint_pos
            )
        if self.cfg.independent_team_episode:
            for team_idx in range(self.num_teams):
                done = self._team_done_buf[:, team_idx]
                if not torch.any(done):
                    continue
                for robot_idx in self.team_to_robots[team_idx]:
                    robot_id = f"robot_{robot_idx}"
                    robot = self.robots[robot_id]
                    self._robot_body_actions[robot_id][done] = 0.0
                    self.processed_actions[robot_id][done] = robot.data.default_joint_pos[done]

    def _apply_action(self):
        for robot_id, robot in self.robots.items():
            robot.set_joint_position_target(self.processed_actions[robot_id])

    def _cooperation_skill_lidar_obs(
        self,
        team_idx: int,
        bar_pos_local_xy: torch.Tensor,
        log_axis_xy: torch.Tensor,
    ) -> torch.Tensor:
        origins_xy = self.scene.env_origins[:, :2]
        other_bar_centers: list[torch.Tensor] = []
        other_bar_axes: list[torch.Tensor] = []
        for other_team in range(self.num_teams):
            if other_team == team_idx:
                continue
            other_bar = self._team_bar(other_team)
            other_bar_centers.append(other_bar.data.root_com_pos_w[:, :2] - origins_xy)
            other_bar_axes.append(self._log_axis_xy_w(other_team))

        other_robot_centers: list[torch.Tensor] = []
        for robot_id, robot in self.robots.items():
            if self.robot_to_team[int(robot_id.split("_")[1])] == team_idx:
                continue
            other_robot_centers.append(robot.data.root_com_pos_w[:, :2] - origins_xy)

        bar_half_length = 0.5 * float(self.cfg.bar_length)
        bar_half_width = float(self.cfg.log_cross_section_radius or bar_half_length)
        return sample_cooperation_skill_lidar_torch(
            bar_pos_local_xy,
            log_axis_xy,
            self._yard_wall_rects,
            torch.stack(other_bar_centers, dim=1),
            torch.stack(other_bar_axes, dim=1),
            torch.stack(other_robot_centers, dim=1),
            num_rays=int(self.cfg.cooperation_skill_lidar_num_rays),
            max_range=float(self.cfg.cooperation_skill_lidar_max_range),
            bar_half_length=bar_half_length,
            bar_half_width=bar_half_width,
            robot_radius=float(self.cfg.cooperation_skill_lidar_robot_radius),
        )

    def _cooperation_skill_pen_grad_direction_xy_b(
        self,
        team_idx: int,
        bar_pos_local_xy: torch.Tensor,
    ) -> torch.Tensor:
        """查表测地距离最速下降方向（env 局部 xy）→ 杆体水平面 unit xy。"""
        if self._cached_team_pen_grads_xy is None:
            self._refresh_pen_lut_cache()
        direction = -self._cached_team_pen_grads_xy[:, team_idx]
        norm = torch.linalg.norm(direction, dim=-1, keepdim=True)
        dir_env_xy = torch.where(norm > 1e-6, direction / norm, torch.zeros_like(direction))
        bar_q_w = self._team_bar(team_idx).data.root_com_quat_w
        dir_env = torch.cat([dir_env_xy, torch.zeros(self.num_envs, 1, device=self.device)], dim=-1)
        dir_b = quat_rotate_inverse(bar_q_w, dir_env)
        return dir_b[:, :2]

    def _cooperation_skill_other_bars_obs(
        self,
        team_idx: int,
        team_pen_dists: torch.Tensor,
    ) -> torch.Tensor:
        """其他队原木：体坐标 xy + 各队测地距离，形状 ``(num_envs, (num_teams-1)*3)``。"""
        self_bar = self._team_bar(team_idx)
        self_pos_w = self_bar.data.root_com_pos_w
        self_q_w = self_bar.data.root_com_quat_w
        other_features: list[torch.Tensor] = []
        for other_team in range(self.num_teams):
            if other_team == team_idx:
                continue
            other_pos_w = self._team_bar(other_team).data.root_com_pos_w
            rel_local = quat_rotate_inverse(self_q_w, other_pos_w - self_pos_w)
            other_features.append(
                torch.cat([rel_local[:, :2], team_pen_dists[:, other_team : other_team + 1]], dim=-1)
            )
        return torch.cat(other_features, dim=-1)

    def _get_observations(self) -> dict:
        self.previous_actions = copy.deepcopy(self.actions)
        obs = {}
        origins = self.scene.env_origins
        team_pen_dists = self._team_bar_pen_distances()
        for team_idx in range(self.num_teams):
            bar = self._team_bar(team_idx)
            log_pos_local_xy = bar.data.root_com_pos_w[:, :2] - origins[:, :2]
            log_axis_xy = self._log_axis_xy_w(team_idx)
            lidar = self._cooperation_skill_lidar_obs(team_idx, log_pos_local_xy, log_axis_xy)
            other_bars_obs = self._cooperation_skill_other_bars_obs(team_idx, team_pen_dists)
            bar_vel_xy_w = bar.data.root_com_lin_vel_w[:, :2]
            bar_ang_vel_wz = bar.data.root_ang_vel_w[:, 2:3]
            bar_normal_xy_w = self._log_normal_xy_w(team_idx)
            pen_distance = team_pen_dists[:, team_idx : team_idx + 1]
            pen_grad_dir_xy_b = self._cooperation_skill_pen_grad_direction_xy_b(team_idx, log_pos_local_xy)
            obs[cooperation_skill_agent_id(team_idx)] = torch.cat(
                [
                    lidar,
                    other_bars_obs,
                    bar_vel_xy_w,
                    bar_ang_vel_wz,
                    bar_normal_xy_w,
                    pen_distance,
                    pen_grad_dir_xy_b,
                ],
                dim=-1,
            )
        self._record_trajectory_sample()
        return obs

    def _get_body_observations(self) -> dict:
        self._robot_previous_body_actions = copy.deepcopy(self._robot_body_actions)
        obs = {}
        for robot_id, robot in self.robots.items():
            team_idx = self.robot_to_team[int(robot_id.split("_")[1])]
            bar = self._team_bar(team_idx)
            mate_id = self._mate_id(robot_id)
            teammate = self.robots[mate_id]

            log_pos_w = bar.data.root_com_pos_w
            log_q_w = bar.data.root_com_quat_w
            ex = torch.zeros(self.num_envs, 3, device=self.device, dtype=log_pos_w.dtype)
            ex[:, 0] = 1.0
            log_axis_w = quat_apply(log_q_w, ex)
            log_axis_w = log_axis_w / (torch.linalg.norm(log_axis_w, dim=-1, keepdim=True) + 1e-8)

            commands_obs = self._commands[:, team_idx].clone()
            commands_obs[:, 3] = self._commands[:, team_idx, 3] - self.scene.env_origins[:, 2]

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
                    robot.data.root_com_lin_vel_b,
                    robot.data.root_com_ang_vel_b,
                    robot.data.projected_gravity_b,
                    commands_obs,
                    robot.data.joint_pos - robot.data.default_joint_pos,
                    robot.data.joint_vel,
                    self._robot_body_actions[robot_id],
                    teammate_rel,
                    log_com_b,
                    log_axis_b,
                    bar_roll,
                ],
                dim=-1,
            )
        return obs

    def get_y_euler_from_quat(self, quaternion):
        w, x, y, z = quaternion[:, 0], quaternion[:, 1], quaternion[:, 2], quaternion[:, 3]
        return torch.arcsin(2 * (w * y - z * x))

    def _log_axis_xy_w(self, team_idx: int) -> torch.Tensor:
        bar = self._team_bar(team_idx)
        ex = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float32)
        ex[:, 0] = 1.0
        axis_w = quat_apply(bar.data.root_com_quat_w, ex)
        axis_xy = axis_w[:, :2]
        return axis_xy / (torch.linalg.norm(axis_xy, dim=-1, keepdim=True) + 1e-8)

    def _log_normal_xy_w(self, team_idx: int) -> torch.Tensor:
        """本队杆法向 unit xy（世界系水平面，与 ``v_forward`` 正方向一致）。"""
        return bar_normal_xy_w_from_axis_xy(self._log_axis_xy_w(team_idx))

    def _set_debug_vis_impl(self, debug_vis: bool) -> None:
        if debug_vis:
            if (
                not hasattr(self, "_command_visualizer")
                or getattr(self, "_command_vis_num_teams", None) != self.num_teams
            ):
                self._command_visualizer = define_team_command_markers(self.num_teams)
                self._command_vis_num_teams = int(self.num_teams)
            self._command_visualizer.set_visibility(True)
        elif hasattr(self, "_command_visualizer"):
            self._command_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event) -> None:
        if not hasattr(self, "_command_visualizer") or not self._command_visualizer.is_visible():
            return
        marker_ids_list: list[torch.Tensor] = []
        marker_locations_list: list[torch.Tensor] = []
        marker_scales_list: list[torch.Tensor] = []
        marker_orientations_list: list[torch.Tensor] = []
        for team_idx in range(self.num_teams):
            bar = self._team_bar(team_idx)
            ids, locs, scales, quats = draw_team_decoded_commands(
                self._command_visualizer,
                bar_pos_w=bar.data.root_com_pos_w,
                axis_xy=self._log_axis_xy_w(team_idx),
                commands=self._commands[:, team_idx],
                team_idx=team_idx,
                device=self.device,
            )
            marker_ids_list.append(ids)
            marker_locations_list.append(locs)
            marker_scales_list.append(scales)
            marker_orientations_list.append(quats)
        self._command_visualizer.visualize(
            torch.cat(marker_locations_list, dim=0),
            torch.cat(marker_orientations_list, dim=0),
            scales=torch.cat(marker_scales_list, dim=0),
            marker_indices=torch.cat(marker_ids_list, dim=0),
        )

    def _team_bar_inside_pen(self) -> torch.Tensor:
        """各队杆质心是否已穿过进门判定线进入北侧（进门奖励），形状 ``(num_envs, num_teams)``。"""
        origins_xy = self.scene.env_origins[:, :2]
        north_y = (
            float(self.cfg.arena_mid_wall_y)
            + 0.5 * float(self.cfg.center_pen_wall_thickness)
            + float(self.cfg.door_passage_north_offset_m)
        )
        inside: list[torch.Tensor] = []
        for team_idx in range(self.num_teams):
            bar_xy = self._team_bar(team_idx).data.root_com_pos_w[:, :2] - origins_xy
            inside.append(bar_xy[:, 1] > north_y)
        return torch.stack(inside, dim=1)

    def _team_pure_lateral_bar_command(self, team_idx: int) -> torch.Tensor:
        """当前杆速指令为纯沿轴侧移：``|v_forward|``、``|ω_yaw|`` 近 0 且 ``|v_along|`` 足够大。"""
        eps = float(self.cfg.door_cross_lateral_cmd_eps)
        v_along_min = float(self.cfg.door_cross_lateral_v_along_min)
        cmd = self._commands[:, team_idx]
        return (
            (torch.abs(cmd[:, 0]) <= eps)
            & (torch.abs(cmd[:, 1]) <= eps)
            & (torch.abs(cmd[:, 2]) >= v_along_min)
        )

    def _team_door_cross_phase(self, team_idx: int) -> torch.Tensor:
        """过门阶段：杆质心在门洞中心 ``x±band_x`` 且 ``y±band_y`` 矩形内。"""
        band_x = float(self.cfg.door_cross_lateral_phase_x_band_m)
        band_y = float(self.cfg.door_cross_lateral_phase_y_band_m)
        door_x, door_y = self.cfg.center_pen_door_center_xy
        bar_pos = self._team_bar(team_idx).data.root_com_pos_w[:, :2] - self.scene.env_origins[:, :2]
        return (torch.abs(bar_pos[:, 0] - float(door_x)) <= band_x) & (
            torch.abs(bar_pos[:, 1] - float(door_y)) <= band_y
        )

    def get_door_cross_phase_actor_train_env_mask(self) -> torch.Tensor:
        """任一队处于过门区域时，该 env 全部 hold 步纳入 actor PPO。"""
        if not bool(self.cfg.door_cross_lateral_phase_actor_train_enabled):
            return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        env_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        for team_idx in range(self.num_teams):
            team_in_phase = self._team_door_cross_phase(team_idx)
            if self.cfg.independent_team_episode:
                team_in_phase = team_in_phase & (~self._team_done_buf[:, team_idx])
            env_mask = env_mask | team_in_phase
        return env_mask

    def _compute_door_cross_lateral_abs_match_bonus(self) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """在更新 ``_prev_team_pen_shape_buf`` 之前调用。"""
        team_pen_dists = self._team_bar_pen_distances()
        grad_peak_m = float(self.cfg.episode_distance_reward_grad_peak_m)
        shape_beta = float(self.cfg.episode_distance_reward_shape_beta)
        shape_per_team = _episode_distance_reward_factor(team_pen_dists, grad_peak_m, shape_beta)
        shape_delta = shape_per_team - self._prev_team_pen_shape_buf

        scale = float(self.cfg.episode_distance_reward_scale)
        teammate_scale = float(self.cfg.episode_distance_reward_teammate_scale)
        match_scale = float(self.cfg.door_cross_lateral_abs_match_scale)
        shape_sum = shape_per_team.sum(dim=1, keepdim=True)
        r_dist_abs_per_team = (
            scale
            * (shape_per_team + teammate_scale * (shape_sum - shape_per_team))
            * self.step_dt
        )

        if self.cfg.independent_team_episode:
            team_active = ~self._team_done_buf
        else:
            team_active = torch.ones(
                self.num_envs, self.num_teams, dtype=torch.bool, device=self.device
            )

        bonus_by_agent: dict[str, torch.Tensor] = {}
        r_lateral_mean = torch.zeros(self.num_envs, device=self.device)
        for team_idx in range(self.num_teams):
            active = team_active[:, team_idx]
            approaching = shape_delta[:, team_idx] > 0.0
            mask = (
                active
                & self._team_door_cross_phase(team_idx)
                & self._team_pure_lateral_bar_command(team_idx)
                & approaching
            )
            bonus = torch.zeros(self.num_envs, device=self.device)
            bonus[mask] = match_scale * r_dist_abs_per_team[mask, team_idx]
            bonus_by_agent[cooperation_skill_agent_id(team_idx)] = bonus
            r_lateral_mean += bonus
            self._episode_sums[f"door_cross_lateral_reward_team_{team_idx}"] += bonus
        r_lateral_mean /= float(self.num_teams)
        return bonus_by_agent, r_lateral_mean

    def _get_rewards(self) -> dict:
        bonus_by_agent: dict[str, torch.Tensor] | None = None
        r_lateral_mean: torch.Tensor | None = None
        if bool(self.cfg.door_cross_lateral_abs_match_reward_enabled):
            bonus_by_agent, r_lateral_mean = self._compute_door_cross_lateral_abs_match_bonus()

        time_out = self._get_timeouts()
        fall_penalty = float(self.cfg.fall_penalty)
        if self.cfg.independent_team_episode:
            team_fall_penalty = self._team_newly_fallen_buf & ~time_out.unsqueeze(-1)
            team_active = ~self._team_done_buf
        else:
            team_fallen = self._get_team_fallen()
            team_fall_penalty = team_fallen & ~time_out.unsqueeze(-1)
            team_active = torch.ones(self.num_envs, self.num_teams, dtype=torch.bool, device=self.device)
        team_pen_dists = self._team_bar_pen_distances()
        scale = float(self.cfg.episode_distance_reward_scale)
        delta_scale_pos = float(self.cfg.episode_distance_delta_reward_scale_positive)
        delta_scale_neg = float(self.cfg.episode_distance_delta_reward_scale_negative)
        grad_peak_m = float(self.cfg.episode_distance_reward_grad_peak_m)
        shape_beta = float(self.cfg.episode_distance_reward_shape_beta)
        door_reward_enter = float(self.cfg.door_passage_reward)
        door_reward_other = float(self.cfg.door_passage_reward_other_teams)
        inside_pen = self._team_bar_inside_pen()
        new_enter = inside_pen & ~self._team_door_passage_rewarded
        any_new_enter = new_enter.any(dim=1)
        rewards: dict[str, torch.Tensor] = {}
        r_dist_abs_mean = torch.zeros(self.num_envs, device=self.device)
        r_dist_delta_mean = torch.zeros(self.num_envs, device=self.device)
        r_dist_delta_pos_mean = torch.zeros(self.num_envs, device=self.device)
        r_dist_delta_neg_mean = torch.zeros(self.num_envs, device=self.device)
        r_door_step = torch.zeros(self.num_envs, device=self.device)
        r_fall_mean = torch.zeros(self.num_envs, device=self.device)
        r_task_mean = torch.zeros(self.num_envs, device=self.device)
        task_reward = float(self.cfg.task_complete_reward)
        task_newly = self._task_newly_completed_buf
        shape_per_team = _episode_distance_reward_factor(team_pen_dists, grad_peak_m, shape_beta)
        shape_delta = shape_per_team - self._prev_team_pen_shape_buf
        self._prev_team_pen_shape_buf = shape_per_team.clone()
        teammate_scale = float(self.cfg.episode_distance_reward_teammate_scale)
        shape_sum = shape_per_team.sum(dim=1, keepdim=True)
        r_dist_abs_per_team = (
            scale
            * (shape_per_team + teammate_scale * (shape_sum - shape_per_team))
            * self.step_dt
        )
        for team_idx in range(self.num_teams):
            active = team_active[:, team_idx]
            r_dist_abs = r_dist_abs_per_team[:, team_idx]
            r_dist_delta, r_dist_delta_pos, r_dist_delta_neg = _episode_distance_delta_reward(
                shape_delta[:, team_idx], delta_scale_pos, delta_scale_neg
            )
            r_dist_abs[~active] = 0.0
            r_dist_delta[~active] = 0.0
            r_dist_delta_pos[~active] = 0.0
            r_dist_delta_neg[~active] = 0.0
            r_dist = r_dist_abs + r_dist_delta
            r_door = torch.zeros(self.num_envs, device=self.device)
            r_door[new_enter[:, team_idx]] = door_reward_enter
            r_door[any_new_enter & ~new_enter[:, team_idx]] += door_reward_other
            r_door[~active] = 0.0
            r_fall = torch.zeros(self.num_envs, device=self.device)
            r_fall[team_fall_penalty[:, team_idx]] = fall_penalty
            r_task = torch.zeros(self.num_envs, device=self.device)
            r_task[task_newly] = task_reward
            rewards[cooperation_skill_agent_id(team_idx)] = r_fall + r_dist + r_door + r_task
            r_dist_abs_mean += r_dist_abs
            r_dist_delta_mean += r_dist_delta
            r_dist_delta_pos_mean += r_dist_delta_pos
            r_dist_delta_neg_mean += r_dist_delta_neg
            self._episode_sums[f"distance_delta_reward_team_{team_idx}"] += r_dist_delta
            r_door_step += r_door
            r_fall_mean += r_fall
            r_task_mean += r_task
        self._team_door_passage_rewarded = self._team_door_passage_rewarded | new_enter
        self._episode_door_passage_count += new_enter.float().sum(dim=1)
        r_dist_abs_mean /= float(self.num_teams)
        r_dist_delta_mean /= float(self.num_teams)
        r_dist_delta_pos_mean /= float(self.num_teams)
        r_dist_delta_neg_mean /= float(self.num_teams)
        r_fall_mean /= float(self.num_teams)
        r_task_mean /= float(self.num_teams)
        self._episode_sums["fall_penalty"] += r_fall_mean
        self._episode_sums["distance_reward"] += r_dist_abs_mean
        self._episode_sums["distance_delta_reward"] += r_dist_delta_mean
        self._episode_sums["distance_delta_reward_positive"] += r_dist_delta_pos_mean
        self._episode_sums["distance_delta_reward_negative"] += r_dist_delta_neg_mean
        self._episode_sums["door_passage_reward"] += r_door_step
        self._episode_sums["task_complete_reward"] += r_task_mean

        if bonus_by_agent is not None and r_lateral_mean is not None:
            for agent_id, bonus in bonus_by_agent.items():
                rewards[agent_id] = rewards[agent_id] + bonus
            self._episode_sums["door_cross_lateral_reward"] += r_lateral_mean
        return rewards

    def _get_team_robot_fallen(self) -> torch.Tensor:
        """各队任一机器狗摔倒，形状 ``(num_envs, num_teams)``。"""
        fallen: list[torch.Tensor] = []
        for team_idx in range(self.num_teams):
            team_robot_fallen = [
                self.robots[f"robot_{robot_idx}"].data.root_com_pos_w[:, 2] < self.cfg.robot_min_z_pos
                for robot_idx in self.team_to_robots[team_idx]
            ]
            fallen.append(torch.any(torch.stack(team_robot_fallen), dim=0))
        return torch.stack(fallen, dim=1)

    def _get_team_bar_fallen(self) -> torch.Tensor:
        """各队杆摔倒，形状 ``(num_envs, num_teams)``。"""
        fallen: list[torch.Tensor] = []
        for team_idx in range(self.num_teams):
            bar = self._team_bar(team_idx)
            bar_z_pos = bar.data.body_com_pos_w[:, :, 2].amin(dim=1)
            bar_roll_angle = torch.abs(self.get_y_euler_from_quat(bar.data.root_com_quat_w))
            fallen.append(
                torch.logical_or(
                    bar_roll_angle > self.cfg.max_bar_roll_angle_rad,
                    bar_z_pos < self.cfg.bar_z_min_pos,
                )
            )
        return torch.stack(fallen, dim=1)

    def _get_team_fallen(self) -> torch.Tensor:
        """各队机器狗或杆任一摔倒，形状 ``(num_envs, num_teams)``。"""
        return torch.logical_or(self._get_team_robot_fallen(), self._get_team_bar_fallen())

    def _get_robot_fallen(self):
        return self._get_team_robot_fallen().any(dim=1)

    def _get_bar_fallen(self):
        return self._get_team_bar_fallen().any(dim=1)

    def _get_timeouts(self):
        return self.episode_length_buf >= self.max_episode_length - 1

    def _get_dones(self) -> tuple[dict, dict]:
        time_out = self._get_timeouts()
        task_complete = self._get_task_complete_mask()
        self._task_newly_completed_buf = task_complete & ~self._task_completed_buf
        self._task_completed_buf = self._task_completed_buf | task_complete
        if self.cfg.independent_team_episode:
            team_fallen = self._get_team_fallen()
            self._team_newly_fallen_buf = team_fallen & ~self._team_done_buf
            self._team_done_buf = self._team_done_buf | team_fallen
            if torch.any(task_complete):
                self._team_done_buf[task_complete] = True
            return (
                {cooperation_skill_agent_id(t): self._team_done_buf[:, t] for t in range(self.num_teams)},
                {cooperation_skill_agent_id(t): time_out for t in range(self.num_teams)},
            )
        terminated = torch.logical_or(self._get_robot_fallen(), self._get_bar_fallen())
        terminated = torch.logical_or(terminated, task_complete)
        return (
            {cooperation_skill_agent_id(t): terminated for t in range(self.num_teams)},
            {cooperation_skill_agent_id(t): time_out for t in range(self.num_teams)},
        )

    def _reset_idx(self, env_ids: torch.Tensor):
        reset_env_ids = env_ids
        if len(reset_env_ids) == 0:
            return

        episode_steps = self.episode_length_buf[reset_env_ids].to(dtype=torch.float32).clamp(min=1.0)
        episode_dur_s = episode_steps * self.step_dt
        robot_fallen = self._get_robot_fallen()[reset_env_ids]
        bar_fallen = self._get_bar_fallen()[reset_env_ids]
        time_out = self._get_timeouts()[reset_env_ids]
        task_completed = self._task_completed_buf[reset_env_ids]
        if self.cfg.independent_team_episode:
            team_done_at_reset = self._team_done_buf[reset_env_ids].float().sum(dim=1)
            mean_active_teams_at_reset = float((self.num_teams - torch.mean(team_done_at_reset)).item())
        else:
            mean_active_teams_at_reset = None

        self._maybe_export_trajectory_png(reset_env_ids)

        super()._reset_idx(env_ids)

        for wall in self.center_pen_walls.values():
            wall_state = wall.data.default_root_state.clone()[reset_env_ids]
            wall_state[:, 0:3] = wall_state[:, 0:3] + self.scene.env_origins[reset_env_ids]
            wall.write_root_state_to_sim(wall_state, reset_env_ids)
            wall.reset(reset_env_ids)

        for wall in self.arena_walls.values():
            wall_state = wall.data.default_root_state.clone()[reset_env_ids]
            wall_state[:, 0:3] = wall_state[:, 0:3] + self.scene.env_origins[reset_env_ids]
            wall.write_root_state_to_sim(wall_state, reset_env_ids)
            wall.reset(reset_env_ids)

        for i in range(self.num_teams):
            bar = self.bars[f"bar_{i}"]
            default_state = bar.data.default_root_state.clone()[reset_env_ids]
            default_state[:, 0:3] = default_state[:, 0:3] + self.scene.env_origins[reset_env_ids]
            bar.write_root_state_to_sim(default_state, reset_env_ids)
            bar.reset(reset_env_ids)
        self._invalidate_team_bar_pose_cache()

        for agent in self.cfg.possible_agents:
            self.actions[agent][reset_env_ids] = 0.0
            self.previous_actions[agent][reset_env_ids] = 0.0

        for robot_id in self._robot_body_actions:
            self._robot_body_actions[robot_id][reset_env_ids] = 0.0
            self._robot_previous_body_actions[robot_id][reset_env_ids] = 0.0

        self._init_team_velocity_commands(reset_env_ids)
        self._cooperation_skill_step_counter[reset_env_ids] = 0
        self._cooperation_skill_decision_index[reset_env_ids] = 0
        self._decisions_since_reset[reset_env_ids] = 0
        if (
            getattr(self._imitation_trajectory, "is_dual", False)
            and str(self.cfg.imitation_trajectory_dual_mode) == "random"
        ):
            self._imitation_use_mirror[reset_env_ids] = torch.rand(
                reset_env_ids.numel(), device=self.device
            ) < 0.5
        self._team_door_passage_rewarded[reset_env_ids] = False
        self._team_done_buf[reset_env_ids] = False
        self._team_newly_fallen_buf[reset_env_ids] = False
        self._task_completed_buf[reset_env_ids] = False
        self._task_newly_completed_buf[reset_env_ids] = False

        self._sync_prev_team_pen_shape_buf(reset_env_ids)

        self._invalidate_pen_lut_cache()

        for _, robot in self.robots.items():
            r_env_ids = reset_env_ids
            if r_env_ids is None or len(r_env_ids) == self.num_envs:
                r_env_ids = robot._ALL_INDICES
            robot.reset(r_env_ids)
            if len(r_env_ids) == self.num_envs:
                if self._imitation_warmup_active or bool(self.cfg.imitation_learning_enabled):
                    self.episode_length_buf[:] = 0
                else:
                    self.episode_length_buf[:] = torch.randint_like(
                        self.episode_length_buf, high=int(self.max_episode_length)
                    )
            joint_pos = robot.data.default_joint_pos[r_env_ids]
            joint_vel = robot.data.default_joint_vel[r_env_ids]
            default_root_state = robot.data.default_root_state[r_env_ids]
            default_root_state[:, :3] += self.scene.env_origins[r_env_ids]
            robot.write_root_pose_to_sim(default_root_state[:, :7], r_env_ids)
            robot.write_root_velocity_to_sim(default_root_state[:, 7:], r_env_ids)
            robot.write_joint_state_to_sim(joint_pos, joint_vel, None, r_env_ids)

        extras: dict[str, float] = {
            "指标/平均回合时长_秒": float(torch.mean(episode_dur_s).item()),
            "指标/机器狗摔倒比例": float(torch.mean(robot_fallen.float()).item()),
            "指标/杆摔倒比例": float(torch.mean(bar_fallen.float()).item()),
            "指标/超时比例": float(torch.mean(time_out.float()).item()),
            "指标/任务完成比例": float(torch.mean(task_completed.float()).item()),
        }
        if self.cfg.independent_team_episode and mean_active_teams_at_reset is not None:
            extras["指标/重置时平均存活队数"] = mean_active_teams_at_reset
        door_passage_counts = self._episode_door_passage_count[reset_env_ids]
        extras["指标/平均进门次数"] = float(torch.mean(door_passage_counts).item())
        extras["指标/有进门回合比例"] = float(torch.mean((door_passage_counts > 0).float()).item())
        extras["指标/两队同时进门比例"] = float(
            torch.mean((door_passage_counts >= float(self.num_teams)).float()).item()
        )
        for key in self._episode_sums.keys():
            episodic_sum = self._episode_sums[key][reset_env_ids]
            label = self._episode_sum_log_cn.get(key, key)
            extras[f"回合回报/{label}"] = float(torch.mean(episodic_sum).item())
            self._episode_sums[key][reset_env_ids] = 0.0
        self._episode_door_passage_count[reset_env_ids] = 0.0
        self.extras["log"] = extras
