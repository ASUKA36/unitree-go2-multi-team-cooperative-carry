#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""生成 CenterYard 障碍物感知测地距离查表 ``.npz``（8 连通多源 Dijkstra / 等价 A*）。

默认参数与 ``Go2MultiAgentCenterYardFlatEnvCfg`` + ``_sync_center_yard_geometry`` 一致。

用法::

    python scripts/tools/generate_center_yard_pen_distance_lut.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_PKG = _REPO / "source/isaaclab_tasks/isaaclab_tasks/direct/go2_multi_agent"
# 直接加载模块，避免 import isaaclab_tasks 触发 Isaac Sim (omni.kit) 依赖。
sys.path.insert(0, str(_PKG))
import center_yard_training_cfg as _training_cfg  # noqa: E402
import go2_center_yard_obstacle_field as _obstacle_field  # noqa: E402

CenterYardObstacleFieldParams = _obstacle_field.CenterYardObstacleFieldParams
default_bundled_pen_distance_lut_path = _obstacle_field.default_bundled_pen_distance_lut_path
save_center_yard_pen_distance_lut_npz = _obstacle_field.save_center_yard_pen_distance_lut_npz

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate obstacle-aware CenterYard pen distance LUT (.npz).")
    parser.add_argument("--output", type=str, default=str(default_bundled_pen_distance_lut_path()))
    parser.add_argument("--arena-side-length", type=float, default=15.0)
    parser.add_argument("--arena-wall-thickness", type=float, default=0.2)
    parser.add_argument("--no-arena-walls", action="store_true")
    parser.add_argument("--center-pen-side-length", type=float, default=4.0)
    parser.add_argument("--center-pen-wall-thickness", type=float, default=0.15)
    parser.add_argument("--center-pen-door-gap", type=float, default=_training_cfg.CENTER_YARD_DOOR_GAP)
    parser.add_argument("--center-pen-side-wall-door-extension", type=float, default=0.0)
    parser.add_argument("--center-pen-door-side", type=str, default="south")
    parser.add_argument("--center-pen-shift", type=float, default=0.0)
    parser.add_argument("--arena-mid-wall-y", type=float, default=0.0)
    parser.add_argument("--cell-size", type=float, default=0.1)
    parser.add_argument("--pen-center-x", type=float, default=0.0)
    parser.add_argument("--pen-center-y", type=float, default=None)
    args = parser.parse_args()

    mid_y = float(args.arena_mid_wall_y)
    pen_center = (
        float(args.pen_center_x),
        mid_y if args.pen_center_y is None else float(args.pen_center_y),
    )

    params = CenterYardObstacleFieldParams(
        arena_side_length=float(args.arena_side_length),
        arena_wall_thickness=float(args.arena_wall_thickness),
        spawn_arena_walls=not args.no_arena_walls,
        center_pen_side_length=float(args.center_pen_side_length),
        center_pen_wall_thickness=float(args.center_pen_wall_thickness),
        center_pen_door_gap=float(args.center_pen_door_gap),
        center_pen_side_wall_door_extension=float(args.center_pen_side_wall_door_extension),
        center_pen_door_side=str(args.center_pen_door_side),
        center_pen_shift_toward_arena_center=float(args.center_pen_shift),
        arena_mid_wall_y=mid_y,
        center_pen_center_xy=pen_center,
        cell_size=float(args.cell_size),
    )

    t0 = time.perf_counter()
    meta = save_center_yard_pen_distance_lut_npz(args.output, params=params)
    elapsed = time.perf_counter() - t0
    out = Path(args.output).resolve()
    print(
        f"Wrote {out} shape={meta.shape} kind={meta.distance_field_kind} "
        f"goal={meta.distance_goal_kind} goal_xy={meta.distance_goal_xy} "
        f"cell={meta.cell_size} pen_center={meta.pen_center_xy} "
        f"with_grad_xy=True ({elapsed:.2f}s)"
    )


if __name__ == "__main__":
    main()
