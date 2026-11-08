#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""可视化 CenterYard 测地距离稠密奖励场（与 ``Go2MultiAgentCenterYardFlatEnvCfg`` 默认参数一致）。

绝对项每步奖励：``episode_distance_reward_scale * f(d) * step_dt``，
其中 ``f(d)=exp(-(d/L)^beta)``，``L`` 由 ``grad_peak_m`` 与 ``shape_beta`` 导出。

用法::

    python scripts/tools/visualize_center_yard_pen_distance_reward.py
    python scripts/tools/visualize_center_yard_pen_distance_reward.py --output /tmp/reward.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

_REPO = Path(__file__).resolve().parents[2]
_PKG = _REPO / "source/isaaclab_tasks/isaaclab_tasks/direct/go2_multi_agent"
sys.path.insert(0, str(_PKG))
import go2_center_yard_obstacle_field as _obstacle_field  # noqa: E402
import center_yard_training_cfg as _training_cfg  # noqa: E402

default_bundled_pen_distance_lut_path = _obstacle_field.default_bundled_pen_distance_lut_path
load_center_yard_pen_distance_lut_npz = _obstacle_field.load_center_yard_pen_distance_lut_npz
build_obstacle_aware_pen_distance_lut_numpy = _obstacle_field.build_obstacle_aware_pen_distance_lut_numpy
default_obstacle_field_params = _obstacle_field.default_obstacle_field_params
_meta_from_build_dict = _obstacle_field._meta_from_build_dict
build_center_yard_wall_rects_xy = _obstacle_field.build_center_yard_wall_rects_xy

DEFAULT_REWARD_SCALE = 2.5
DEFAULT_GRAD_PEAK_M = 8.0
DEFAULT_SHAPE_BETA = 3.0


def _episode_distance_reward_factor_numpy(
    distances: np.ndarray,
    grad_peak_m: float,
    shape_beta: float,
) -> np.ndarray:
    peak_m = float(grad_peak_m)
    beta = float(shape_beta)
    if peak_m <= 0.0:
        raise ValueError(f"grad_peak_m must be positive, got {peak_m}")
    if beta <= 1.0:
        return np.exp(-distances / peak_m)
    inner = (beta - 1.0) / beta
    length_scale = peak_m / (inner ** (1.0 / beta))
    normalized = distances / length_scale
    return np.exp(-np.power(normalized, beta))


def _control_step_dt() -> float:
    return _training_cfg.center_yard_control_step_dt()


def _load_table(lut_path: Path) -> tuple[np.ndarray, _obstacle_field.CenterYardPenDistanceLUTMeta]:
    if lut_path.is_file():
        table, _, _, meta = load_center_yard_pen_distance_lut_npz(lut_path)
        return table, meta
    params = default_obstacle_field_params()
    table, _, _, raw = build_obstacle_aware_pen_distance_lut_numpy(params)
    return table, _meta_from_build_dict(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize CenterYard geodesic distance dense reward field.")
    parser.add_argument(
        "--input",
        type=str,
        default=str(default_bundled_pen_distance_lut_path()),
        help="Path to .npz distance LUT (default: bundled data file).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(_PKG / "data/center_yard_pen_distance_reward.png"),
        help="Top-down reward PNG path.",
    )
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument(
        "--reward-scale",
        type=float,
        default=DEFAULT_REWARD_SCALE,
        help="episode_distance_reward_scale (single team).",
    )
    parser.add_argument(
        "--grad-peak-m",
        type=float,
        default=DEFAULT_GRAD_PEAK_M,
        help="episode_distance_reward_grad_peak_m.",
    )
    parser.add_argument(
        "--shape-beta",
        type=float,
        default=DEFAULT_SHAPE_BETA,
        help="episode_distance_reward_shape_beta.",
    )
    parser.add_argument(
        "--step-dt",
        type=float,
        default=None,
        help="Control step dt (default: center_yard_control_step_dt).",
    )
    parser.add_argument("--vmin", type=float, default=0.0, help="Colorbar lower limit.")
    parser.add_argument("--vmax", type=float, default=None, help="Colorbar upper limit (default: scale×dt).")
    args = parser.parse_args()

    dist_table, meta = _load_table(Path(args.input))
    step_dt = _control_step_dt() if args.step_dt is None else float(args.step_dt)

    finite = np.isfinite(dist_table)
    shape = np.zeros_like(dist_table, dtype=np.float64)
    shape[finite] = _episode_distance_reward_factor_numpy(
        dist_table[finite],
        grad_peak_m=float(args.grad_peak_m),
        shape_beta=float(args.shape_beta),
    )
    reward = float(args.reward_scale) * shape * step_dt
    reward[~finite] = np.nan

    ny, nx = reward.shape
    extent = [meta.x_min, meta.x_max, meta.y_min, meta.y_max]
    vmax = float(args.reward_scale) * step_dt if args.vmax is None else float(args.vmax)

    fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
    norm = mcolors.PowerNorm(gamma=0.75, vmin=float(args.vmin), vmax=vmax)
    im = ax.imshow(
        reward,
        origin="lower",
        extent=extent,
        cmap="turbo",
        norm=norm,
        interpolation="nearest",
        aspect="equal",
    )
    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label(f"absolute distance reward per step (scale×f(d)×dt, dt={step_dt:.3g}s)")

    params = default_obstacle_field_params(
        arena_side_length=meta.arena_side_length,
        center_pen_side_length=meta.center_pen_side_length,
        cell_size=meta.cell_size,
        center_pen_door_side=meta.center_pen_door_side,
        center_pen_shift_toward_arena_center=meta.center_pen_shift_toward_arena_center,
        arena_wall_thickness=meta.arena_wall_thickness,
        center_pen_wall_thickness=meta.center_pen_wall_thickness,
        center_pen_door_gap=meta.center_pen_door_gap,
        center_pen_side_wall_door_extension=meta.center_pen_side_wall_door_extension,
        arena_mid_wall_y=meta.arena_mid_wall_y,
        center_pen_center_xy=meta.pen_center_xy,
        spawn_arena_walls=meta.spawn_arena_walls,
    )
    for x0, x1, y0, y1 in build_center_yard_wall_rects_xy(params):
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color="white", lw=0.6, alpha=0.85)

    pcx, pcy = meta.pen_center_xy
    ax.plot(pcx, pcy, "r+", ms=10, mew=1.2, label="door center")
    gcx, gcy = meta.distance_goal_xy
    ax.plot(gcx, gcy, "*", color="cyan", ms=14, mew=1.0, label=f"goal ({gcx:.1f},{gcy:.1f})")
    ax.plot(0.0, 0.0, "w+", ms=8, mew=1.0, label="arena origin")

    spawn = 6.5
    for sx, sy in ((spawn, spawn), (-spawn, spawn), (-spawn, -spawn), (spawn, -spawn)):
        ax.plot(sx, sy, "x", color="orange", ms=6, mew=1.0)

    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(
        f"CenterYard geodesic distance reward  {nx}×{ny}  cell={meta.cell_size} m\n"
        f"scale={float(args.reward_scale):.3g}  grad_peak={float(args.grad_peak_m):.1g} m  "
        f"beta={float(args.shape_beta):.1g}  max={vmax:.4g}/step (single team)"
    )
    ax.legend(loc="upper right", fontsize=8)

    out = Path(args.output).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=int(args.dpi))
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
