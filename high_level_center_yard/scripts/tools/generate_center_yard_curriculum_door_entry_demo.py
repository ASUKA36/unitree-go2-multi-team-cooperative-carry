#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""生成 CenterYard（2 队）分段进门模仿学习预制轨迹。

几何与 ``Go2MultiAgentCenterYardFlatEnvCfg`` 对齐：
  - 门洞 y=0、宽 2 m；两队门南 spawn（team0 x≈-3，team1 x≈+3，y≈-5）；
  - 初始杆轴沿 +x；``v_forward>0`` 为北（+y），``v_along>0`` 为 +x。

team0 进门段：… → 原地静止（5 步）→ … → 全速北进（至 episode 末）。
team1：**法向前进 → 横移对准(-x) → 前进+正转向对准 → 沿轴过门 → 转回正向 → 法向北进**。

用法::

    python scripts/tools/generate_center_yard_curriculum_door_entry_demo.py
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
import types
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[2]
_PKG = _REPO / "source" / "isaaclab_tasks" / "isaaclab_tasks" / "direct" / "go2_multi_agent"


def _load_go2_module(module_name: str, filename: str):
    for pkg in ("isaaclab_tasks", "isaaclab_tasks.direct", "isaaclab_tasks.direct.go2_multi_agent"):
        if pkg not in sys.modules:
            sys.modules[pkg] = types.ModuleType(pkg)
    path = _PKG / filename
    full_name = f"isaaclab_tasks.direct.go2_multi_agent.{module_name}"
    spec = importlib.util.spec_from_file_location(full_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_center_yard_training_cfg = _load_go2_module("center_yard_training_cfg", "center_yard_training_cfg.py")
_go2_cooperation_skill = _load_go2_module("go2_cooperation_skill", "go2_cooperation_skill.py")

CENTER_YARD_COOPERATION_SKILL_CONTROL_PERIOD_S = (
    _center_yard_training_cfg.CENTER_YARD_COOPERATION_SKILL_CONTROL_PERIOD_S
)
CENTER_YARD_HARL_EPISODE_LENGTH = _center_yard_training_cfg.CENTER_YARD_HARL_EPISODE_LENGTH
CENTER_YARD_CURRICULUM_EPISODE_LENGTH_S = _center_yard_training_cfg.CENTER_YARD_CURRICULUM_EPISODE_LENGTH_S
center_yard_cooperation_skill_period_steps = _center_yard_training_cfg.center_yard_cooperation_skill_period_steps
center_yard_curriculum_decisions_per_episode = _center_yard_training_cfg.center_yard_curriculum_decisions_per_episode
decode_cooperation_skill_to_bar_commands = _go2_cooperation_skill.decode_cooperation_skill_to_bar_commands

_DEFAULT_OUT = _PKG / "data" / "center_yard_curriculum_two_team_door_entry_demo.npz"

_DEFAULT_LINEUP_SPACING_X = 3.0
_DEFAULT_LINEUP_DISTANCE_FROM_DOOR = 5.0
_DEFAULT_BAR_COM_Z = 0.39
# 低层 Speed 预训练杆高目标（写入 commands z；与杆 spawn 高度解耦）
_DEFAULT_COMMAND_LOG_COM_Z = 0.375
# 法向前进阶段目标时长（秒）；决策步数 = ceil(duration / period_s)，随 1Hz 自动加倍
_FWD_DURATION_TEAM0_S = 2.0
_FWD_DURATION_TEAM1_S = 4.0
_ENTER_EXTRA_DURATION_S = 4.0
# 横移对准：两队固定步数；team0 横移延续后再法向前进+顺时针若干秒
_ALIGN_STEPS = 4
_TEAM1_ALIGN_STEP_DELTA = 1  # Team1 横移对准 5 步（Team0 为 4 步）
# team0 进门段（决策索引与 1Hz 对齐）
_TEAM0_FWD_STEPS = 0
_TEAM0_INITIAL_HOLD_STEPS = 0
_TEAM0_ALIGN_STEPS = 4  # 横移对准 (+x)
_TEAM0_ALIGN_TAIL_STEPS = 0  # 横移延续（与 align 合并为 d0-3 共 4 步）
_TEAM0_ALIGN_HOLD_DURATION_S = 3.0  # 横移延续后：法向前进 + 顺时针
_TEAM0_APPROACH_FWD_PRE_STEPS = 3  # 原地静止
_TEAM0_APPROACH_REV_STEPS = 2  # 静止后倒车
_TEAM0_POST_HOLD_FWD_STEPS = 4  # 静止后全速法向 + 逆时针
_TEAM0_MID_FWD_STEPS = 0  # 已删除半速法向前进段
_TEAM0_FWD_YAW_CCW_STEPS = 2  # 逆时针旋转
_TEAM0_ENTER_STEPS = 7  # 沿轴过门
_TEAM0_FACE_STEPS = 6  # 全速法向+顺时针回正
_TEAM0_FACE_STEP_DELTA = 0
# team1：无停稳步；沿轴过门比默认少 2 步
_TEAM1_HOLD_STEPS = 0
_TEAM1_YAW_STEPS = 3  # 前进+正偏航对准
_TEAM1_POST_YAW_REV_STEPS = 1  # 对准后倒车
_TEAM1_ENTER_STEPS = 5  # 沿轴过门
_TEAM1_FACE_STEPS = 3  # 法向+顺时针回正
_V_ALONG_MPS = 0.5
_OMEGA_YAW_RADS = 0.5
_V_FORWARD_MAX = 1.0
_FWD_MPS = 1.0  # decode 法向高速档 vx∈[0.5,1] → v_forward_max

_ALONG_P = (0.0, 1.0, 0.0)
_ALONG_N = (0.0, -1.0, 0.0)
_HOLD = (0.0, 0.0, 0.0)
_FWD = (0.75, 0.0, 0.0)  # 法向高速档 [0.5,1] → 1.0×max
_FWD_FULL = (1.0, 0.0, 0.0)
_FWD_HALF = (0.4, 0.0, 0.0)  # 法向低速档 [0.3,0.5) → 0.5×max
_REV_HALF = (-0.5, 0.0, 0.0)
_FWD_SLOW = (0.3, 0.0, 0.0)  # 法向低速档边界
_FWD_MID = (0.65, 0.0, 0.0)  # 法向高速档
_YAW_CCW = (0.4, 0.0, 1.0)
_YAW_CW = (0.4, 0.0, -1.0)
# vx=0 沿轴区：无法从 action 解码出 ω_yaw，须配合 command 覆盖；动作仅表意图
_ROT_CCW = (0.0, 0.0, 1.0)
_ROT_CW = (0.0, 0.0, -1.0)
# 法向前进 + 正偏航（ω_yaw>0）边进边转对准
_FWD_YAW_ALIGN = (0.75, 0.0, 1.0)
# 法向前进 + 负偏航（ω_yaw<0）边进边顺时针回正
_FWD_YAW_FACE_CW = (0.75, 0.0, -1.0)
# vx=1 → 法向全速 + 顺时针
_FWD_FULL_YAW_CW = (1.0, 0.0, -1.0)
# vx=1 → 法向全速 + 逆时针
_FWD_FULL_YAW_CCW = (1.0, 0.0, 1.0)
# vx=0.3 → v_forward=0.5×max；team0 法向前进+顺时针 用半速法向
_FWD_HALF_YAW_CW = (0.3, 0.0, -1.0)

_CMD_YAW_TO_NORTH = (0.0, _OMEGA_YAW_RADS, 0.0)
_CMD_YAW_TO_EAST = (0.0, -_OMEGA_YAW_RADS, 0.0)


def _steps_for_duration(duration_s: float, period_s: float) -> int:
    return max(1, int(math.ceil(float(duration_s) / float(period_s))))


def _default_fwd_steps(period_s: float) -> tuple[int, int]:
    return (
        _steps_for_duration(_FWD_DURATION_TEAM0_S, period_s),
        _steps_for_duration(_FWD_DURATION_TEAM1_S, period_s),
    )


def _steps_for_distance(distance_m: float, speed_mps: float, period_s: float) -> int:
    return max(1, int(math.ceil(float(distance_m) / (float(speed_mps) * float(period_s)))))


def _steps_for_yaw(angle_rad: float, omega_rads: float, period_s: float) -> int:
    return max(1, int(math.ceil(float(angle_rad) / (float(omega_rads) * float(period_s)))))


def _action_to_bar_cmd(
    action: tuple[float, float, float],
    z_log: float,
    v_forward_max: float = _V_FORWARD_MAX,
) -> tuple[float, float, float, float]:
    raw = torch.tensor([action], dtype=torch.float32)
    vf, wy, va, _z = decode_cooperation_skill_to_bar_commands(
        raw, float(v_forward_max), torch.zeros(1), float(z_log)
    )
    return (float(vf[0]), float(wy[0]), float(va[0]), float(z_log))


def _fill_segment(
    commands: np.ndarray,
    actions: np.ndarray,
    team: int,
    start: int,
    end: int,
    action: tuple[float, float, float],
    *,
    z_log: float,
    command: tuple[float, float, float, float] | None = None,
) -> None:
    cmd = command if command is not None else _action_to_bar_cmd(action, z_log)
    for d in range(start, end + 1):
        commands[d, team] = cmd
        actions[d, team] = action


def _build_team_timeline(
    start: int,
    num_decisions: int,
    *,
    fwd_steps: int,
    align_steps: int,
    hold_steps: int,
    yaw_steps: int,
    enter_steps: int,
    face_steps: int,
    post_yaw_rev_steps: int = 0,
) -> dict[str, tuple[int, int]]:
    t = int(start)
    phases: dict[str, tuple[int, int]] = {}

    phases["fwd"] = (t, t + fwd_steps - 1)
    t += fwd_steps

    phases["align"] = (t, t + align_steps - 1)
    t += align_steps

    if hold_steps > 0:
        phases["hold"] = (t, t + hold_steps - 1)
        t += hold_steps

    phases["yaw"] = (t, t + yaw_steps - 1)
    t += yaw_steps

    if post_yaw_rev_steps > 0:
        phases["yaw_rev"] = (t, t + post_yaw_rev_steps - 1)
        t += post_yaw_rev_steps

    phases["enter"] = (t, t + enter_steps - 1)
    t += enter_steps

    phases["face"] = (t, t + face_steps - 1)
    t += face_steps

    phases["north"] = (t, num_decisions - 1)
    return phases


def _build_team0_timeline(
    num_decisions: int,
    *,
    fwd_steps: int,
    initial_hold_steps: int,
    align_steps: int,
    align_hold_steps: int,
    align_tail_steps: int,
    approach_fwd_pre_steps: int,
    approach_rev_steps: int,
    post_hold_fwd_steps: int,
    mid_hold_steps: int,
    approach_fwd_post_steps: int,
    yaw_steps: int,
    enter_steps: int,
    face_steps: int,
) -> dict[str, tuple[int, int]]:
    """team0：横移对准 → 横移延续 → 法向前进+顺时针 → … → 余下步数全速法向向北。"""
    t = 0
    phases: dict[str, tuple[int, int]] = {}

    if fwd_steps > 0:
        phases["fwd"] = (t, t + fwd_steps - 1)
        t += fwd_steps

    if initial_hold_steps > 0:
        phases["initial_hold"] = (t, t + initial_hold_steps - 1)
        t += initial_hold_steps

    phases["align"] = (t, t + align_steps - 1)
    t += align_steps

    if align_tail_steps > 0:
        phases["align_tail"] = (t, t + align_tail_steps - 1)
        t += align_tail_steps

    if approach_rev_steps > 0:
        phases["approach_rev"] = (t, t + approach_rev_steps - 1)
        t += approach_rev_steps

    if align_hold_steps > 0:
        phases["align_hold"] = (t, t + align_hold_steps - 1)
        t += align_hold_steps

    phases["approach_fwd_pre"] = (t, t + approach_fwd_pre_steps - 1)
    t += approach_fwd_pre_steps

    if mid_hold_steps > 0:
        phases["mid_hold"] = (t, t + mid_hold_steps - 1)
        t += mid_hold_steps

    if post_hold_fwd_steps > 0:
        phases["post_hold_fwd"] = (t, t + post_hold_fwd_steps - 1)
        t += post_hold_fwd_steps

    phases["approach_fwd_post"] = (t, t + approach_fwd_post_steps - 1)
    t += approach_fwd_post_steps

    if yaw_steps > 0:
        phases["yaw"] = (t, t + yaw_steps - 1)
        t += yaw_steps

    phases["enter"] = (t, t + enter_steps - 1)
    t += enter_steps

    phases["face"] = (t, t + face_steps - 1)
    t += face_steps

    if t < num_decisions:
        phases["north"] = (t, num_decisions - 1)
        t = num_decisions
    if t > num_decisions:
        raise ValueError(
            f"team0 planned {t} decision steps, exceeds num_decisions={num_decisions}"
        )
    return phases


def _plan_two_team_phases(
    *,
    lineup_spacing_x: float,
    lineup_distance_from_door: float,
    period_s: float,
    num_decisions: int,
    fwd_steps_team0: int,
    fwd_steps_team1: int,
) -> tuple[dict[str, tuple[int, int]], dict[str, tuple[int, int]]]:
    """两队：先法向前进，再横移对准，再转弯过门。"""
    align_steps_team0 = _TEAM0_ALIGN_STEPS
    align_steps_team1 = max(1, _ALIGN_STEPS + _TEAM1_ALIGN_STEP_DELTA)

    yaw_steps = _steps_for_yaw(0.5 * math.pi, _OMEGA_YAW_RADS, period_s)
    hold_steps = 1
    face_steps = yaw_steps

    north_dist = float(lineup_distance_from_door) + 0.5
    fwd_step_dist = _FWD_MPS * float(period_s)
    enter_extra = _steps_for_duration(_ENTER_EXTRA_DURATION_S, period_s)
    enter_steps_team0 = _steps_for_distance(
        max(1.0, north_dist - fwd_step_dist * int(fwd_steps_team0)), _V_ALONG_MPS, period_s
    ) + enter_extra
    enter_steps_team1 = _steps_for_distance(
        max(1.0, north_dist - fwd_step_dist * int(fwd_steps_team1)), _V_ALONG_MPS, period_s
    ) + enter_extra
    enter_steps = max(enter_steps_team0, enter_steps_team1)

    team0 = _build_team0_timeline(
        num_decisions,
        fwd_steps=_TEAM0_FWD_STEPS,
        initial_hold_steps=_TEAM0_INITIAL_HOLD_STEPS,
        align_steps=align_steps_team0,
        align_hold_steps=_steps_for_duration(_TEAM0_ALIGN_HOLD_DURATION_S, period_s),
        align_tail_steps=_TEAM0_ALIGN_TAIL_STEPS,
        approach_fwd_pre_steps=_TEAM0_APPROACH_FWD_PRE_STEPS,
        approach_rev_steps=_TEAM0_APPROACH_REV_STEPS,
        post_hold_fwd_steps=_TEAM0_POST_HOLD_FWD_STEPS,
        mid_hold_steps=_TEAM0_MID_FWD_STEPS,
        approach_fwd_post_steps=_TEAM0_FWD_YAW_CCW_STEPS,
        yaw_steps=0,
        enter_steps=_TEAM0_ENTER_STEPS,
        face_steps=_TEAM0_FACE_STEPS,
    )
    team1 = _build_team_timeline(
        0,
        num_decisions,
        fwd_steps=int(fwd_steps_team1),
        align_steps=align_steps_team1,
        hold_steps=_TEAM1_HOLD_STEPS,
        yaw_steps=_TEAM1_YAW_STEPS,
        post_yaw_rev_steps=_TEAM1_POST_YAW_REV_STEPS,
        enter_steps=_TEAM1_ENTER_STEPS,
        face_steps=_TEAM1_FACE_STEPS,
    )

    team0_overflow = "north" in team0 and team0["north"][0] > num_decisions - 1
    if team0_overflow or team1["north"][0] > num_decisions - 1:
        team0_north_from = team0["north"][0] if "north" in team0 else "—"
        raise ValueError(
            f"planned phases exceed num_decisions={num_decisions}; "
            f"team0 north from {team0_north_from}, team1 north from {team1['north'][0]}. "
            "Increase episode length or shorten fwd/align/enter segments."
        )
    return team0, team1


def _fill_team0_trajectory(
    commands: np.ndarray,
    actions: np.ndarray,
    phases: dict[str, tuple[int, int]],
    *,
    z_log: float,
    yaw_north_cmd: tuple[float, float, float, float],
    yaw_east_cmd: tuple[float, float, float, float],
) -> None:
    team = 0
    if "fwd" in phases:
        s, e = phases["fwd"]
        _fill_segment(commands, actions, team, s, e, _FWD, z_log=z_log)
    if "initial_hold" in phases:
        s, e = phases["initial_hold"]
        _fill_segment(commands, actions, team, s, e, _HOLD, z_log=z_log)
    s, e = phases["align"]
    _fill_segment(commands, actions, team, s, e, _ALONG_P, z_log=z_log)
    if "align_tail" in phases:
        s, e = phases["align_tail"]
        _fill_segment(commands, actions, team, s, e, _ALONG_P, z_log=z_log)
    if "approach_rev" in phases:
        s, e = phases["approach_rev"]
        _fill_segment(commands, actions, team, s, e, _REV_HALF, z_log=z_log)
    if "align_hold" in phases:
        s, e = phases["align_hold"]
        _fill_segment(commands, actions, team, s, e, _ROT_CW, z_log=z_log)
    s, e = phases["approach_fwd_pre"]
    _fill_segment(commands, actions, team, s, e, _HOLD, z_log=z_log)
    if "mid_hold" in phases:
        s, e = phases["mid_hold"]
        _fill_segment(commands, actions, team, s, e, _FWD_HALF, z_log=z_log)
    if "post_hold_fwd" in phases:
        s, e = phases["post_hold_fwd"]
        _fill_segment(commands, actions, team, s, e, _FWD_FULL_YAW_CCW, z_log=z_log)
    s, e = phases["approach_fwd_post"]
    _fill_segment(commands, actions, team, s, e, _ROT_CCW, z_log=z_log)
    if "yaw" in phases:
        s, e = phases["yaw"]
        _fill_segment(commands, actions, team, s, e, _ROT_CCW, z_log=z_log)
    s, e = phases["enter"]
    _fill_segment(commands, actions, team, s, e, _ALONG_P, z_log=z_log)
    s, e = phases["face"]
    _fill_segment(commands, actions, team, s, e, _FWD_FULL_YAW_CW, z_log=z_log)
    if "north" in phases:
        s, e = phases["north"]
        _fill_segment(commands, actions, team, s, e, _FWD_FULL, z_log=z_log)


def _fill_team_trajectory(
    commands: np.ndarray,
    actions: np.ndarray,
    team: int,
    phases: dict[str, tuple[int, int]],
    *,
    align_action: tuple[float, float, float],
    z_log: float,
    yaw_north_cmd: tuple[float, float, float, float],
    yaw_east_cmd: tuple[float, float, float, float],
    yaw_action: tuple[float, float, float] = _YAW_CCW,
    yaw_command: tuple[float, float, float, float] | None = None,
    face_action: tuple[float, float, float] = _YAW_CW,
    face_command: tuple[float, float, float, float] | None = None,
    enter_action: tuple[float, float, float] = _ALONG_P,
    fwd_action: tuple[float, float, float] = _FWD,
) -> None:
    s, e = phases["fwd"]
    _fill_segment(commands, actions, team, s, e, fwd_action, z_log=z_log)
    s, e = phases["align"]
    _fill_segment(commands, actions, team, s, e, align_action, z_log=z_log)
    if "hold" in phases:
        s, e = phases["hold"]
        if s <= e:
            _fill_segment(commands, actions, team, s, e, _HOLD, z_log=z_log)
    s, e = phases["yaw"]
    _fill_segment(commands, actions, team, s, e, yaw_action, z_log=z_log, command=yaw_command)
    if "yaw_rev" in phases:
        s, e = phases["yaw_rev"]
        _fill_segment(commands, actions, team, s, e, _REV_HALF, z_log=z_log)
    s, e = phases["enter"]
    _fill_segment(commands, actions, team, s, e, enter_action, z_log=z_log)
    s, e = phases["face"]
    _fill_segment(commands, actions, team, s, e, face_action, z_log=z_log, command=face_command)
    s, e = phases["north"]
    _fill_segment(commands, actions, team, s, e, _FWD_FULL, z_log=z_log)


def build_two_team_door_entry_trajectory(
    num_decisions: int,
    *,
    lineup_spacing_x: float = _DEFAULT_LINEUP_SPACING_X,
    lineup_distance_from_door: float = _DEFAULT_LINEUP_DISTANCE_FROM_DOOR,
    z_log: float = _DEFAULT_COMMAND_LOG_COM_Z,
    period_s: float = CENTER_YARD_COOPERATION_SKILL_CONTROL_PERIOD_S,
    fwd_steps_team0: int | None = None,
    fwd_steps_team1: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict, dict]:
    """两队：法向前进 → 横移 → 转弯过门；episode 加长部分全部用于法向向北。"""
    min_decisions = max(8, center_yard_curriculum_decisions_per_episode())
    if num_decisions < min_decisions:
        raise ValueError(f"need at least {min_decisions} decision steps, got {num_decisions}")

    fwd0, fwd1 = _default_fwd_steps(period_s)
    if fwd_steps_team0 is None:
        fwd_steps_team0 = fwd0
    if fwd_steps_team1 is None:
        fwd_steps_team1 = fwd1

    commands = np.zeros((num_decisions, 2, 4), dtype=np.float32)
    actions = np.zeros((num_decisions, 2, 3), dtype=np.float32)
    team0_phases, team1_phases = _plan_two_team_phases(
        lineup_spacing_x=lineup_spacing_x,
        lineup_distance_from_door=lineup_distance_from_door,
        period_s=period_s,
        num_decisions=num_decisions,
        fwd_steps_team0=fwd_steps_team0,
        fwd_steps_team1=fwd_steps_team1,
    )

    yaw_north_cmd = (*_CMD_YAW_TO_NORTH, float(z_log))
    yaw_east_cmd = (*_CMD_YAW_TO_EAST, float(z_log))

    _fill_team0_trajectory(
        commands, actions, team0_phases,
        z_log=z_log,
        yaw_north_cmd=yaw_north_cmd, yaw_east_cmd=yaw_east_cmd,
    )
    _fill_team_trajectory(
        commands, actions, 1, team1_phases,
        align_action=_ALONG_N, z_log=z_log,
        yaw_north_cmd=yaw_north_cmd, yaw_east_cmd=yaw_east_cmd,
        yaw_action=_FWD_YAW_ALIGN,
        yaw_command=None,
        face_action=_FWD_YAW_FACE_CW,
        face_command=None,
        enter_action=_ALONG_P,
        fwd_action=_FWD_SLOW,
    )

    return commands, actions, team0_phases, team1_phases


def phase_label_for_team(team_idx: int, decision_idx: int, phases: dict[str, tuple[int, int]]) -> str:
    prefix = f"T{team_idx}"
    if team_idx == 0 and "approach_fwd_pre" in phases:
        order = (
            "fwd",
            "initial_hold",
            "align",
            "align_tail",
            "approach_rev",
            "align_hold",
            "approach_fwd_pre",
            "mid_hold",
            "post_hold_fwd",
            "approach_fwd_post",
            "enter",
            "face",
            "north",
        )
        names = {
            "fwd": "法向前进",
            "initial_hold": "原地静止",
            "align": "横移对准(+x)",
            "align_hold": "顺时针旋转",
            "align_tail": "横移对准(+x)",
            "approach_fwd_pre": "原地静止",
            "approach_rev": "倒车",
            "post_hold_fwd": "全速法向+逆时针",
            "mid_hold": "法向前进",
            "approach_fwd_post": "逆时针旋转",
            "enter": "沿轴过门",
            "face": "全速法向+顺时针回正",
            "north": "全速北进",
        }
        if "fwd" not in phases:
            order = tuple(k for k in order if k != "fwd")
        if "north" not in phases:
            order = tuple(k for k in order if k != "north")
    else:
        order = ("fwd", "align", "hold", "yaw", "yaw_rev", "enter", "face", "north")
        names = {
            "fwd": "法向前进",
            "align": "横移对准(+x)" if team_idx == 0 else "横移对准(-x)",
            "hold": "停稳",
            "yaw": "前进+正转向对准" if team_idx == 1 else "转弯侧身",
            "yaw_rev": "倒车",
            "enter": "沿轴过门(+x)" if team_idx == 1 else "沿轴过门",
            "face": "法向前进+顺时针回正" if team_idx == 1 else "转回正向",
            "north": "全速北进" if team_idx == 1 else "法向北进",
        }
    if team_idx == 1 and "hold" not in phases:
        order = tuple(k for k in order if k != "hold")
    if "yaw_rev" not in phases:
        order = tuple(k for k in order if k != "yaw_rev")
    for key in order:
        s, e = phases[key]
        if s <= decision_idx <= e:
            return f"{prefix}:{names[key]}"
    return f"{prefix}:—"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 2-team CenterYard door-entry imitation demo.")
    parser.add_argument("--output", type=str, default=str(_DEFAULT_OUT))
    parser.add_argument("--num-decisions", type=int, default=None)
    parser.add_argument("--lineup-spacing-x", type=float, default=_DEFAULT_LINEUP_SPACING_X)
    parser.add_argument("--lineup-distance-from-door", type=float, default=_DEFAULT_LINEUP_DISTANCE_FROM_DOOR)
    parser.add_argument("--bar-com-z", type=float, default=_DEFAULT_BAR_COM_Z, help="(legacy) unused; see --command-log-com-z")
    parser.add_argument(
        "--command-log-com-z",
        type=float,
        default=_DEFAULT_COMMAND_LOG_COM_Z,
        help="commands z column (Speed body target height, default 0.375).",
    )
    parser.add_argument(
        "--fwd-duration-team0",
        type=float,
        default=_FWD_DURATION_TEAM0_S,
        help="Team0 forward phase duration in seconds (steps = ceil(duration/period_s)).",
    )
    parser.add_argument(
        "--fwd-duration-team1",
        type=float,
        default=_FWD_DURATION_TEAM1_S,
        help="Team1 forward phase duration in seconds.",
    )
    args = parser.parse_args()

    period = center_yard_cooperation_skill_period_steps()
    period_s = CENTER_YARD_COOPERATION_SKILL_CONTROL_PERIOD_S
    num_decisions = (
        int(args.num_decisions)
        if args.num_decisions is not None
        else center_yard_curriculum_decisions_per_episode()
    )

    fwd0 = _steps_for_duration(float(args.fwd_duration_team0), period_s)
    fwd1 = _steps_for_duration(float(args.fwd_duration_team1), period_s)
    commands, actions, t0, t1 = build_two_team_door_entry_trajectory(
        num_decisions,
        lineup_spacing_x=float(args.lineup_spacing_x),
        lineup_distance_from_door=float(args.lineup_distance_from_door),
        z_log=float(args.command_log_com_z),
        period_s=period_s,
        fwd_steps_team0=fwd0,
        fwd_steps_team1=fwd1,
    )
    out = Path(args.output).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        commands=commands,
        cooperation_skill_actions=actions,
        num_teams=np.array(2, dtype=np.int32),
        description=np.array(
            "CenterYard 2-team: forward north, lateral align, yaw, through door, face east, march north"
        ),
    )

    print(f"Wrote {out}")
    print(f"  shape commands={commands.shape} actions={actions.shape} T={num_decisions}")
    print(f"  period_s={period_s}  fwd_steps_team0={fwd0}  fwd_steps_team1={fwd1}")
    print(f"  Team0 phases: {t0}")
    print(f"  Team1 phases: {t1}")


if __name__ == "__main__":
    main()
