# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CenterYard 高层 ``cooperation_skill``：每队一个 agent，策略参数共享。

动作 3 维（网络输出先 clamp 到 [-1, 1]，再解码）：
  vx   — 法向速度系数 ∈ [-1, 1]；
         vx≤-0.3 纯倒车：vx∈[-1,-0.3] 线性映射 v_forward∈[-1,-0.5]×max，v_along=0，ω_yaw=0；
         -0.3<vx<0.3 沿轴模式：v_forward=0；``vy`` 离散 v_along ∈ {-0.5, 0, 0.5} m/s；
         沿轴区且 v_along=0 时 ``vyaw`` 可离散 ω_yaw ∈ {-0.5, 0, 0.5}（原地旋转）；
         vx≥0.3 法向前进：v_forward 两档离散（与 Speed 低层一致）
           [0.3, 0.5)→0.5×max，[0.5, 1.0]→1.0×max；v_along=0，ω_yaw 由 vyaw 离散
  vy   — 沿轴系数；沿轴模式时传入 v_along
  vyaw — 偏航系数；法向前进或沿轴原地旋转时有效
"""

from __future__ import annotations

import torch

from .center_yard_training_cfg import CENTER_YARD_COOPERATION_SKILL_LIDAR_NUM_RAYS

_NUM_TEAMS = 4
COOPERATION_SKILL_ACTION_DIM = 3
COOPERATION_SKILL_LIDAR_NUM_RAYS = CENTER_YARD_COOPERATION_SKILL_LIDAR_NUM_RAYS
COOPERATION_SKILL_BAR_VEL_XY_W_DIM = 2
COOPERATION_SKILL_BAR_ANG_VEL_W_DIM = 1
COOPERATION_SKILL_BAR_NORMAL_XY_W_DIM = 2
COOPERATION_SKILL_PEN_DISTANCE_DIM = 1
# 查表 −∇(测地距离) 单位方向，投影到杆体水平面 xy
COOPERATION_SKILL_PEN_GRAD_DIR_XY_B_DIM = 2
COOPERATION_SKILL_VX_REVERSE_THRESHOLD = -0.3
COOPERATION_SKILL_VX_FORWARD_THRESHOLD = 0.3
# 法向低速/高速分界：与 Speed ``command_v_forward_low/high`` 两档语义对齐
COOPERATION_SKILL_VX_FORWARD_HIGH_THRESHOLD = 0.5
COOPERATION_SKILL_V_FORWARD_OUTPUT_MAX = 1.0
COOPERATION_SKILL_V_FORWARD_OUTPUT_LOW = 0.5
COOPERATION_SKILL_V_REVERSE_OUTPUT_MIN = -1.0
COOPERATION_SKILL_V_REVERSE_OUTPUT_MAX = -0.5
COOPERATION_SKILL_VY_DISCRETE_VALUES = (-0.5, 0.0, 0.5)
COOPERATION_SKILL_VYAW_DISCRETE_VALUES = (-0.5, 0.0, 0.5)


def cooperation_skill_other_bar_local_xy_dim(num_teams: int) -> int:
    return max(0, int(num_teams) - 1) * 2


def cooperation_skill_other_bars_obs_dim(num_teams: int) -> int:
    """每支其他队：体坐标 xy (2) + 该队杆到中心围栏测地距离 (1)。"""
    return max(0, int(num_teams) - 1) * 3


def cooperation_skill_obs_dim(num_teams: int = _NUM_TEAMS, num_rays: int | None = None) -> int:
    """lidar + other_bars + bar_vel_xy_w + bar_ang_vel_wz + bar_normal_xy_w + own_pen_dist + pen_grad_dir_xy_b"""
    rays = COOPERATION_SKILL_LIDAR_NUM_RAYS if num_rays is None else int(num_rays)
    return (
        rays
        + cooperation_skill_other_bars_obs_dim(num_teams)
        + COOPERATION_SKILL_BAR_VEL_XY_W_DIM
        + COOPERATION_SKILL_BAR_ANG_VEL_W_DIM
        + COOPERATION_SKILL_BAR_NORMAL_XY_W_DIM
        + COOPERATION_SKILL_PEN_DISTANCE_DIM
        + COOPERATION_SKILL_PEN_GRAD_DIR_XY_B_DIM
    )


def bar_normal_xy_w_from_axis_xy(axis_xy: torch.Tensor) -> torch.Tensor:
    """杆轴 unit xy 的左手 90° 法向 unit xy（与 ``v_forward`` 正方向一致）。"""
    return torch.stack([-axis_xy[:, 1], axis_xy[:, 0]], dim=-1)


# 默认四队观测维（29）；两队为 23
COOPERATION_SKILL_OTHER_BAR_LOCAL_XY_DIM = cooperation_skill_other_bar_local_xy_dim(_NUM_TEAMS)
COOPERATION_SKILL_OTHER_BARS_OBS_DIM = cooperation_skill_other_bars_obs_dim(_NUM_TEAMS)
COOPERATION_SKILL_OBS_DIM = cooperation_skill_obs_dim(_NUM_TEAMS)


def cooperation_skill_agent_id(team_idx: int) -> str:
    return f"cooperation_skill_{team_idx}"


def cooperation_skill_agent_ids(num_teams: int = _NUM_TEAMS) -> list[str]:
    return [cooperation_skill_agent_id(i) for i in range(num_teams)]


def cooperation_skill_control_period_steps(step_dt: float, period_s: float) -> int:
    return max(1, int(round(float(period_s) / float(step_dt))))


def sync_cooperation_skill_spaces(cfg) -> None:
    """写回 ``cooperation_skill_*`` 的 action / observation space。"""
    num_teams = int(getattr(cfg, "num_teams", _NUM_TEAMS))
    num_rays = int(getattr(cfg, "cooperation_skill_lidar_num_rays", COOPERATION_SKILL_LIDAR_NUM_RAYS))
    obs_dim = cooperation_skill_obs_dim(num_teams, num_rays=num_rays)
    agents = cooperation_skill_agent_ids(num_teams)
    cfg.possible_agents = agents
    cfg.action_space = COOPERATION_SKILL_ACTION_DIM
    cfg.action_spaces = {agent: COOPERATION_SKILL_ACTION_DIM for agent in agents}
    cfg.observation_space = obs_dim
    cfg.observation_spaces = {agent: obs_dim for agent in agents}
    cfg.state_space = -1
    cfg.state_spaces = {agent: -1 for agent in agents}


def discretize_vy_to_along_velocity(vy: torch.Tensor) -> torch.Tensor:
    """``vy`` ∈ [-1, 1] → v_along ∈ {-0.5, 0, 0.5} m/s（三等分区间，与 Speed 纯侧移一致）。"""
    v_along = torch.zeros_like(vy)
    v_along = torch.where(vy < -1.0 / 3.0, torch.full_like(vy, -0.5), v_along)
    v_along = torch.where(vy > 1.0 / 3.0, torch.full_like(vy, 0.5), v_along)
    return v_along


def discretize_vyaw_to_yaw_rate(vyaw: torch.Tensor) -> torch.Tensor:
    """``vyaw`` ∈ [-1, 1] → ω_yaw ∈ {-0.5, 0, 0.5}（三等分区间）。"""
    v_yaw = torch.zeros_like(vyaw)
    v_yaw = torch.where(vyaw < -1.0 / 3.0, torch.full_like(vyaw, -0.5), v_yaw)
    v_yaw = torch.where(vyaw > 1.0 / 3.0, torch.full_like(vyaw, 0.5), v_yaw)
    return v_yaw


def _linear_map_vx_to_reverse_coeff(vx: torch.Tensor) -> torch.Tensor:
    """``vx`` ∈ [-1, reverse_threshold] → 系数 ∈ [-1, -0.5]。"""
    hi = COOPERATION_SKILL_VX_REVERSE_THRESHOLD
    span = hi - (-1.0)
    out_lo = COOPERATION_SKILL_V_REVERSE_OUTPUT_MIN
    out_hi = COOPERATION_SKILL_V_REVERSE_OUTPUT_MAX
    t = (vx - (-1.0)) / span
    return out_lo + t * (out_hi - out_lo)


def _discretize_vx_to_forward_coeff(vx: torch.Tensor) -> torch.Tensor:
    """``vx`` ∈ [forward_threshold, 1] → 系数 ∈ {0.5, 1.0}（与 Speed 法向两档一致）。"""
    lo = COOPERATION_SKILL_VX_FORWARD_THRESHOLD
    hi = COOPERATION_SKILL_VX_FORWARD_HIGH_THRESHOLD
    out_lo = COOPERATION_SKILL_V_FORWARD_OUTPUT_LOW
    out_hi = COOPERATION_SKILL_V_FORWARD_OUTPUT_MAX
    use_low = (vx >= lo) & (vx < hi)
    use_high = vx >= hi
    out = torch.zeros_like(vx)
    out = torch.where(use_low, torch.full_like(vx, out_lo), out)
    out = torch.where(use_high, torch.full_like(vx, out_hi), out)
    return out


def decode_cooperation_skill_to_bar_commands(
    raw_action: torch.Tensor,
    v_forward_max: float,
    env_origin_z: torch.Tensor,
    command_target_log_com_z: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``raw_action`` (..., 3) → ``(v_forward, ω_yaw, v_along, z_target)``。"""
    vx = raw_action[..., 0].clamp(-1.0, 1.0)
    vy = raw_action[..., 1].clamp(-1.0, 1.0)
    vyaw = raw_action[..., 2].clamp(-1.0, 1.0)

    use_reverse = vx <= COOPERATION_SKILL_VX_REVERSE_THRESHOLD
    use_along = (vx > COOPERATION_SKILL_VX_REVERSE_THRESHOLD) & (vx < COOPERATION_SKILL_VX_FORWARD_THRESHOLD)
    use_forward_lateral = vx >= COOPERATION_SKILL_VX_FORWARD_THRESHOLD

    along_from_vy = discretize_vy_to_along_velocity(vy)
    yaw_from_vyaw = discretize_vyaw_to_yaw_rate(vyaw)
    use_pure_yaw = use_along & (torch.abs(along_from_vy) < 1e-6) & (torch.abs(yaw_from_vyaw) > 1e-6)

    v_along = torch.where(
        use_along & ~use_pure_yaw,
        along_from_vy,
        torch.zeros_like(vy),
    )
    v_forward = torch.zeros_like(vx)
    v_max = float(v_forward_max)
    v_forward = torch.where(
        use_reverse,
        _linear_map_vx_to_reverse_coeff(vx) * v_max,
        v_forward,
    )
    v_forward = torch.where(
        use_forward_lateral,
        _discretize_vx_to_forward_coeff(vx) * v_max,
        v_forward,
    )
    v_yaw = torch.where(
        use_forward_lateral,
        yaw_from_vyaw,
        torch.zeros_like(vyaw),
    )
    v_yaw = torch.where(
        use_pure_yaw,
        yaw_from_vyaw,
        v_yaw,
    )

    z_target = float(command_target_log_com_z) + env_origin_z
    return v_forward, v_yaw, v_along, z_target


def encode_bar_commands_to_cooperation_skill_action(
    v_forward: float,
    omega_yaw: float,
    v_along: float,
    *,
    v_forward_max: float = 1.0,
    atol: float = 1e-5,
) -> tuple[float, float, float]:
    """``(v_forward, ω_yaw, v_along)`` → 与 ``decode_cooperation_skill_to_bar_commands`` 互逆的 3 维动作。"""
    vf = float(v_forward)
    wy = float(omega_yaw)
    va = float(v_along)
    v_max = float(v_forward_max)

    if abs(va) > atol and abs(vf) <= atol and abs(wy) <= atol:
        if abs(va - 0.5) < atol:
            return (0.0, 1.0, 0.0)
        if abs(va + 0.5) < atol:
            return (0.0, -1.0, 0.0)
        return (0.0, 0.0, 0.0)

    if abs(vf) <= atol and abs(va) <= atol and abs(wy) > atol:
        if abs(wy - 0.5) < atol:
            return (0.0, 0.0, 1.0)
        if abs(wy + 0.5) < atol:
            return (0.0, 0.0, -1.0)
        return (0.0, 0.0, 0.0)

    if vf < -atol:
        coeff = vf / v_max
        t = (coeff - COOPERATION_SKILL_V_REVERSE_OUTPUT_MIN) / (
            COOPERATION_SKILL_V_REVERSE_OUTPUT_MAX - COOPERATION_SKILL_V_REVERSE_OUTPUT_MIN
        )
        vx = -1.0 + t * (COOPERATION_SKILL_VX_REVERSE_THRESHOLD - (-1.0))
        return (float(vx), 0.0, 0.0)

    if vf > atol or abs(wy) > atol:
        coeff = vf / v_max if vf > atol else COOPERATION_SKILL_V_FORWARD_OUTPUT_MAX
        if coeff <= COOPERATION_SKILL_V_FORWARD_OUTPUT_LOW + atol:
            vx = 0.5 * (
                COOPERATION_SKILL_VX_FORWARD_THRESHOLD + COOPERATION_SKILL_VX_FORWARD_HIGH_THRESHOLD
            )
        else:
            vx = 0.5 * (COOPERATION_SKILL_VX_FORWARD_HIGH_THRESHOLD + 1.0)
        vyaw = 0.0
        if abs(wy - 0.5) < atol:
            vyaw = 1.0
        elif abs(wy + 0.5) < atol:
            vyaw = -1.0
        return (float(vx), 0.0, vyaw)

    return (0.0, 0.0, 0.0)
