#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""可视化 CenterYard 测地距离查表 ``center_yard_pen_distance_lut.npz``。

用法::

    python scripts/tools/visualize_center_yard_pen_distance_lut.py
    python scripts/tools/visualize_center_yard_pen_distance_lut.py --output /tmp/lut.png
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

default_bundled_pen_distance_lut_path = _obstacle_field.default_bundled_pen_distance_lut_path
load_center_yard_pen_distance_lut_npz = _obstacle_field.load_center_yard_pen_distance_lut_npz
build_obstacle_aware_pen_distance_lut_numpy = _obstacle_field.build_obstacle_aware_pen_distance_lut_numpy
default_obstacle_field_params = _obstacle_field.default_obstacle_field_params
_meta_from_build_dict = _obstacle_field._meta_from_build_dict
build_center_yard_wall_rects_xy = _obstacle_field.build_center_yard_wall_rects_xy


def _load_table(lut_path: Path) -> tuple[np.ndarray, _obstacle_field.CenterYardPenDistanceLUTMeta]:
    if lut_path.is_file():
        table, _, _, meta = load_center_yard_pen_distance_lut_npz(lut_path)
        return table, meta
    params = default_obstacle_field_params()
    table, _, _, raw = build_obstacle_aware_pen_distance_lut_numpy(params)
    return table, _meta_from_build_dict(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize CenterYard pen distance LUT.")
    parser.add_argument(
        "--input",
        type=str,
        default=str(default_bundled_pen_distance_lut_path()),
        help="Path to .npz LUT (default: bundled data file).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(_PKG / "data/center_yard_pen_distance_lut.png"),
        help="Top-down LUT PNG path.",
    )
    parser.add_argument(
        "--side-output",
        type=str,
        default=str(_PKG / "data/center_yard_side_section.png"),
        help="Side cross-section (x-z at mid wall) PNG path.",
    )
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--vmin", type=float, default=0.0, help="Colorbar lower limit (m).")
    parser.add_argument("--vmax", type=float, default=25.0, help="Colorbar upper limit (m).")
    args = parser.parse_args()

    table, meta = _load_table(Path(args.input))
    ny, nx = table.shape
    extent = [meta.x_min, meta.x_max, meta.y_min, meta.y_max]

    fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
    # turbo_r：低距离（目标附近）偏暖色、高距离偏冷色，全段色相变化大，比 viridis 更易区分
    norm = mcolors.PowerNorm(gamma=0.75, vmin=float(args.vmin), vmax=float(args.vmax))
    im = ax.imshow(
        table,
        origin="lower",
        extent=extent,
        cmap="turbo_r",
        norm=norm,
        interpolation="nearest",
        aspect="equal",
    )
    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("geodesic distance to goal (m)")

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
        f"CenterYard geodesic distance LUT  {nx}×{ny}  cell={meta.cell_size} m\n"
        f"goal={meta.distance_goal_kind}  door={meta.center_pen_door_side}  "
        f"max={float(args.vmax):.1f} m"
    )
    ax.legend(loc="upper right", fontsize=8)

    out = Path(args.output).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=int(args.dpi))
    plt.close(fig)
    print(f"Wrote {out}")

    _save_side_section_figure(
        meta=meta,
        output=Path(args.side_output).expanduser().resolve(),
        dpi=int(args.dpi),
    )


def _save_side_section_figure(
    meta: _obstacle_field.CenterYardPenDistanceLUTMeta,
    output: Path,
    dpi: int,
) -> None:
    """正中隔墙 x-z 侧剖（自南侧沿 -y 看向场地）：门洞宽 ``center_pen_door_gap``。"""
    arena_half = 0.5 * float(meta.arena_side_length)
    wall_h = 0.8  # ``center_pen_wall_height`` in env cfg
    gap_half = 0.5 * float(meta.center_pen_door_gap)
    y_wall = float(meta.arena_mid_wall_y)

    fig, ax = plt.subplots(figsize=(9, 3.8), constrained_layout=True)
    ax.set_facecolor("#1a1a1a")
    ax.set_xlim(-arena_half - 0.4, arena_half + 0.4)
    ax.set_ylim(-0.05, wall_h + 0.35)

    seg_specs = (
        (-arena_half, -gap_half, "west segment"),
        (gap_half, arena_half, "east segment"),
    )
    for x0, x1, label in seg_specs:
        ax.add_patch(
            plt.Rectangle(
                (x0, 0.0),
                x1 - x0,
                wall_h,
                facecolor="#c9b896",
                edgecolor="white",
                lw=0.8,
                alpha=0.95,
            )
        )
        ax.text(0.5 * (x0 + x1), wall_h + 0.08, label, ha="center", color="white", fontsize=7)

    ax.plot(
        [-gap_half, gap_half],
        [0.0, 0.0],
        color="cyan",
        lw=2.0,
        label=f"door opening {2.0 * gap_half:.1f} m",
    )
    ax.plot(0.0, 0.0, "r+", ms=10, mew=1.2, label="door center (x=0)")
    ax.axvline(-gap_half, color="cyan", ls="--", lw=0.8, alpha=0.7)
    ax.axvline(gap_half, color="cyan", ls="--", lw=0.8, alpha=0.7)

    spawn = 6.5
    for sx in (spawn, -spawn):
        ax.plot(sx, 0.02, "x", color="orange", ms=6, mew=1.0)

    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m)")
    ax.set_title(
        f"CenterYard mid-wall side section (view from south)  "
        f"door_gap={2.0 * gap_half:.1f} m  y_wall={y_wall:.1f} m  wall_h={wall_h:.1f} m"
    )
    ax.legend(loc="upper right", fontsize=8)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi)
    plt.close(fig)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
