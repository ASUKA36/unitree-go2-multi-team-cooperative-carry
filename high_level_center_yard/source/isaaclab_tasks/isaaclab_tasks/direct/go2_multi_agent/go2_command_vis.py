# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""各队解码后的杆速指令可视化（回放 / debug 用）。"""

from __future__ import annotations

import torch

import isaaclab.sim as sim_utils
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.math import quat_from_angle_axis, quat_from_euler_xyz

# marker_indices：0=z 目标球；1..4 为各队箭头颜色
_TEAM_ARROW_COLORS = (
    (0.90, 0.15, 0.10),
    (0.95, 0.55, 0.10),
    (0.20, 0.75, 0.25),
    (0.55, 0.25, 0.85),
)
_ARROW_MARKER_BASE_INDEX = 1
_Z_TARGET_MARKER_INDEX = 0

_ARROW_SPEED_SCALE = 3.0
_ARROW_MIN_LEN_SCALE = 0.35
_ARROW_Z_OFFSET_CMD = 0.28
_ARROW_AXIS_OFFSET_YAW = 0.35
_ARROW_AXIS_OFFSET_ALONG = 0.35
_ARROW_Z_OFFSET_YAW_CMD = 0.30
_ARROW_Z_OFFSET_ALONG_CMD = 0.32


def define_team_command_markers(num_teams: int = 4) -> VisualizationMarkers:
    """各队下层杆速指令：z 目标球 + 分色箭头（v_forward / v_along / ω_yaw）。

    仅注册 ``num_teams`` 种箭头 prototype，避免 2 队任务下 proto3/4 空实例刷屏 USD 警告。
    """
    if num_teams < 1 or num_teams > len(_TEAM_ARROW_COLORS):
        raise ValueError(
            f"num_teams must be in [1, {len(_TEAM_ARROW_COLORS)}], got {num_teams}"
        )
    markers = {
        "z_target": sim_utils.SphereCfg(
            radius=0.08,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.85, 0.2)),
        ),
    }
    for team_idx in range(int(num_teams)):
        color = _TEAM_ARROW_COLORS[team_idx]
        markers[f"arrow_{team_idx}"] = sim_utils.UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/UIElements/arrow_x.usd",
            scale=(1.0, 0.30, 0.30),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
        )
    cfg = VisualizationMarkersCfg(
        prim_path=f"/Visuals/CenterYardTeamCommands_t{int(num_teams)}",
        markers=markers,
    )
    return VisualizationMarkers(cfg)


def _perp_xy_from_axis(axis_xy: torch.Tensor) -> torch.Tensor:
    return torch.stack([-axis_xy[:, 1], axis_xy[:, 0]], dim=-1)


def _xy_from_v_forward(v_forward: torch.Tensor, perp_xy: torch.Tensor) -> torch.Tensor:
    return v_forward.unsqueeze(-1) * perp_xy


def _xy_from_v_along(v_along: torch.Tensor, axis_xy: torch.Tensor) -> torch.Tensor:
    return v_along.unsqueeze(-1) * axis_xy


def _xy_from_omega_yaw(omega_yaw: torch.Tensor, perp_xy: torch.Tensor) -> torch.Tensor:
    return omega_yaw.unsqueeze(-1) * perp_xy


def _resolve_xy_velocity_arrow(
    xy_velocity: torch.Tensor,
    default_scale: tuple[float, float, float],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = xy_velocity.shape[0]
    scale = torch.tensor(default_scale, device=device, dtype=xy_velocity.dtype).repeat(n, 1)
    speed = torch.linalg.norm(xy_velocity, dim=1)
    scale[:, 0] *= torch.clamp(speed * _ARROW_SPEED_SCALE, min=_ARROW_MIN_LEN_SCALE)

    heading = torch.atan2(xy_velocity[:, 1], xy_velocity[:, 0])
    heading = torch.where(
        speed > 1e-6,
        heading,
        torch.full_like(heading, 0.5 * torch.pi),
    )
    zeros = torch.zeros_like(heading)
    return scale, quat_from_euler_xyz(zeros, zeros, heading)


def draw_team_decoded_commands(
    visualizer: VisualizationMarkers,
    *,
    bar_pos_w: torch.Tensor,
    axis_xy: torch.Tensor,
    commands: torch.Tensor,
    team_idx: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """单队 marker 批：z 目标 + v_forward / v_along / ω_yaw 指令箭头。"""
    n = bar_pos_w.shape[0]
    perp_xy = _perp_xy_from_axis(axis_xy)
    cmd_vf_xy = _xy_from_v_forward(commands[:, 0], perp_xy)
    cmd_va_xy = _xy_from_v_along(commands[:, 2], axis_xy)
    cmd_yaw_xy = _xy_from_omega_yaw(commands[:, 1], perp_xy)

    default_arrow_scale = visualizer.cfg.markers[f"arrow_{team_idx}"].scale
    cmd_vf_scale, cmd_vf_quat = _resolve_xy_velocity_arrow(cmd_vf_xy, default_arrow_scale, device)
    cmd_va_scale, cmd_va_quat = _resolve_xy_velocity_arrow(cmd_va_xy, default_arrow_scale, device)
    cmd_yaw_scale, cmd_yaw_quat = _resolve_xy_velocity_arrow(cmd_yaw_xy, default_arrow_scale, device)

    target_pos = torch.stack([bar_pos_w[:, 0], bar_pos_w[:, 1], commands[:, 3]], dim=-1)

    cmd_vf_anchor = bar_pos_w.clone()
    cmd_vf_anchor[:, 2] += _ARROW_Z_OFFSET_CMD

    along_xy = bar_pos_w[:, :2] - axis_xy * float(_ARROW_AXIS_OFFSET_ALONG)
    cmd_va_anchor = bar_pos_w.clone()
    cmd_va_anchor[:, :2] = along_xy
    cmd_va_anchor[:, 2] += _ARROW_Z_OFFSET_ALONG_CMD

    yaw_xy = bar_pos_w[:, :2] + axis_xy * float(_ARROW_AXIS_OFFSET_YAW)
    cmd_yaw_anchor = bar_pos_w.clone()
    cmd_yaw_anchor[:, :2] = yaw_xy
    cmd_yaw_anchor[:, 2] += _ARROW_Z_OFFSET_YAW_CMD

    arrow_marker_idx = _ARROW_MARKER_BASE_INDEX + team_idx
    if arrow_marker_idx >= visualizer.num_prototypes:
        raise ValueError(
            f"team_idx={team_idx} needs marker index {arrow_marker_idx} but visualizer has "
            f"{visualizer.num_prototypes} prototypes; recreate with define_team_command_markers(num_teams=...)"
        )
    marker_ids = torch.tensor(
        [_Z_TARGET_MARKER_INDEX, arrow_marker_idx, arrow_marker_idx, arrow_marker_idx],
        device=device,
        dtype=torch.long,
    ).repeat_interleave(n)
    marker_locations = torch.cat(
        [target_pos, cmd_vf_anchor, cmd_va_anchor, cmd_yaw_anchor],
        dim=0,
    )
    marker_scales = torch.cat(
        [
            torch.ones((n, 3), device=device),
            cmd_vf_scale,
            cmd_va_scale,
            cmd_yaw_scale,
        ],
        dim=0,
    )
    identity_quat = quat_from_angle_axis(
        torch.zeros(n, device=device),
        torch.tensor([0.0, 0.0, 1.0], device=device),
    )
    marker_orientations = torch.cat(
        [identity_quat, cmd_vf_quat, cmd_va_quat, cmd_yaw_quat],
        dim=0,
    )
    return marker_ids, marker_locations, marker_scales, marker_orientations
