# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CenterYard 训练轨迹俯视图导出（各队杆质心折线 + 周期性杆姿态 + 围栏/门洞）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

_TEAM_TRAJECTORY_COLORS = ("#e41a1c", "#377eb8", "#4daf4a", "#984ea3")


def _team_trajectory_label(team_idx: int) -> str:
    return f"team_{team_idx}"


def _split_trajectory_xy_axis(trajectory: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """``(T, num_teams, 2)`` 或 ``(T, num_teams, 4)`` → xy 与可选 axis_xy。"""
    traj = np.asarray(trajectory, dtype=np.float64)
    if traj.ndim != 3 or traj.shape[1] < 1:
        raise ValueError(f"trajectory must have shape (T, num_teams, C) with C in {{2, 4}}, got {traj.shape}")
    if traj.shape[2] == 2:
        return traj, None
    if traj.shape[2] == 4:
        return traj[..., :2], traj[..., 2:4]
    raise ValueError(f"trajectory last dim must be 2 (xy) or 4 (xy+axis), got {traj.shape}")


def save_center_yard_trajectory_png(
    output_path: str | Path,
    trajectory_xy: np.ndarray,
    wall_rects_xy: torch.Tensor | np.ndarray,
    *,
    arena_half: float = 7.5,
    distance_goal_xy: tuple[float, float] = (0.0, 7.5),
    episode_index: int = 0,
    episode_duration_s: float | None = None,
    num_teams: int | None = None,
    control_step_dt: float | None = None,
    pose_sample_interval_s: float = 2.0,
    bar_half_length: float = 1.0,
    dpi: int = 120,
) -> Path:
    """保存俯视图 PNG。

    Args:
        output_path: 输出 ``.png`` 路径。
        trajectory_xy: ``(T, num_teams, 2)`` 杆质心 env 局部 xy；或 ``(T, num_teams, 4)`` 末两维为杆轴单位向量。
        wall_rects_xy: ``(N, 4)`` 矩形 ``(x0, x1, y0, y1)``。
        arena_half: 外场半宽（米），用于画场地边界。
        distance_goal_xy: 测地距离目标点（门对侧外场墙中点）。
        episode_index: 写入标题的全局 episode 编号。
        episode_duration_s: 本局实际时长（秒）；写入标题。
        num_teams: 队数；默认从 ``trajectory_xy.shape[1]`` 推断。
        control_step_dt: 环境控制步长（秒）；用于按时间间隔抽帧画杆姿态。
        pose_sample_interval_s: 每隔该秒数在轨迹上画一根杆线段；``<= 0`` 关闭。
        bar_half_length: 杆轴向半长（米），用于姿态线段两端。
        dpi: 图像分辨率。
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    traj_xy, traj_axis = _split_trajectory_xy_axis(trajectory_xy)
    if traj_xy.shape[2] != 2:
        raise ValueError(f"trajectory xy must have last dim 2, got {traj_xy.shape}")

    n_teams = int(num_teams) if num_teams is not None else int(traj_xy.shape[1])
    if n_teams != traj_xy.shape[1]:
        raise ValueError(
            f"num_teams={n_teams} does not match trajectory_xy team axis {traj_xy.shape[1]}"
        )

    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(wall_rects_xy, torch.Tensor):
        rects = wall_rects_xy.detach().cpu().numpy()
    else:
        rects = np.asarray(wall_rects_xy, dtype=np.float64)

    fig, ax = plt.subplots(figsize=(7.5, 7.5), constrained_layout=True)
    margin = 0.8
    ax.set_xlim(-arena_half - margin, arena_half + margin)
    ax.set_ylim(-arena_half - margin, arena_half + margin)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    if episode_duration_s is not None:
        ax.set_title(
            f"CenterYard bar trajectories ({n_teams} teams) — "
            f"episode {episode_index} ({float(episode_duration_s):.2f} s)"
        )
    else:
        ax.set_title(f"CenterYard bar trajectories ({n_teams} teams) — episode {episode_index}")

    arena = Rectangle(
        (-arena_half, -arena_half),
        2.0 * arena_half,
        2.0 * arena_half,
        fill=False,
        edgecolor="#666666",
        linewidth=1.2,
        linestyle="--",
        label="arena",
    )
    ax.add_patch(arena)

    for x0, x1, y0, y1 in rects:
        ax.add_patch(
            Rectangle(
                (float(x0), float(y0)),
                float(x1 - x0),
                float(y1 - y0),
                facecolor="#b0b0b0",
                edgecolor="#505050",
                linewidth=0.6,
                alpha=0.85,
            )
        )

    gx, gy = float(distance_goal_xy[0]), float(distance_goal_xy[1])
    ax.plot(gx, gy, marker="*", markersize=14, color="#ff7f00", label="distance goal")

    t_steps = int(traj_xy.shape[0])
    if control_step_dt is None and episode_duration_s is not None and t_steps > 1:
        control_step_dt = float(episode_duration_s) / float(t_steps - 1)
    pose_stride = 1
    draw_pose = (
        traj_axis is not None
        and pose_sample_interval_s > 0.0
        and control_step_dt is not None
        and float(control_step_dt) > 0.0
    )
    if draw_pose:
        pose_stride = max(1, int(round(float(pose_sample_interval_s) / float(control_step_dt))))

    hl = float(bar_half_length)
    pose_label_added = False
    for team_idx in range(n_teams):
        path = traj_xy[:, team_idx, :]
        color = _TEAM_TRAJECTORY_COLORS[team_idx % len(_TEAM_TRAJECTORY_COLORS)]
        label = _team_trajectory_label(team_idx)
        ax.plot(path[:, 0], path[:, 1], color=color, linewidth=1.4, alpha=0.9, label=label)
        ax.plot(path[0, 0], path[0, 1], marker="o", markersize=5, color=color)
        ax.plot(path[-1, 0], path[-1, 1], marker="x", markersize=6, color=color)

        if not draw_pose:
            continue
        axis_path = traj_axis[:, team_idx, :]
        for t_idx in range(0, t_steps, pose_stride):
            cx, cy = path[t_idx, 0], path[t_idx, 1]
            ax_dir, ay_dir = axis_path[t_idx, 0], axis_path[t_idx, 1]
            norm = float(np.hypot(ax_dir, ay_dir))
            if norm < 1e-6:
                continue
            ax_dir /= norm
            ay_dir /= norm
            pose_label = "bar pose (every {:.1f}s)".format(float(pose_sample_interval_s)) if not pose_label_added else None
            ax.plot(
                [cx - hl * ax_dir, cx + hl * ax_dir],
                [cy - hl * ay_dir, cy + hl * ay_dir],
                color=color,
                linewidth=2.4,
                alpha=0.75,
                solid_capstyle="round",
                label=pose_label,
            )
            pose_label_added = True

    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax.grid(True, alpha=0.25, linewidth=0.5)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out
