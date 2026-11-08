#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""从默认 2 队进门 demo 生成左右对称预热轨迹。

变换（相对 ``center_yard_curriculum_two_team_door_entry_demo.npz``）：
  1. 交换 team0 / team1 的动作与杆速指令；
  2. 对每个动作：``vy``、``vyaw`` 取反（左/右沿轴侧移、左/右转互换）；
  3. 对杆速指令：``v_along``、``omega_yaw`` 取反（``v_forward``、``z`` 不变）；
  4. team1 逆时针旋转在 d18 多 1 步（d16-18，相对 primary team0 的 d16-17）。

用法::

    python scripts/tools/generate_center_yard_curriculum_door_entry_demo_mirror.py
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np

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
_load_go2_module("go2_cooperation_skill", "go2_cooperation_skill.py")
_imitation = _load_go2_module("go2_center_yard_imitation", "go2_center_yard_imitation.py")

_DEFAULT_SRC = _PKG / "data" / "center_yard_curriculum_two_team_door_entry_demo.npz"
_DEFAULT_OUT = _PKG / "data" / _imitation._DEFAULT_MIRROR_DEMO_FILENAME

# 镜像轨 team1（对应 primary team0）逆时针旋转：在 swap 后 d16-17 基础上延长到 d18
_MIRROR_CCW_TEAM_IDX = 1
_MIRROR_CCW_EXTEND_DEC = 18


def extend_mirror_ccw_rotation_step(
    commands: np.ndarray,
    actions: np.ndarray,
    *,
    team_idx: int = _MIRROR_CCW_TEAM_IDX,
    extend_through_dec: int = _MIRROR_CCW_EXTEND_DEC,
) -> tuple[np.ndarray, np.ndarray]:
    """镜像轨迹：team1 逆时针旋转多 1 步（d18 复制 d17），沿轴过门相应少 1 步。"""
    cmds = np.asarray(commands, dtype=np.float32).copy()
    acts = np.asarray(actions, dtype=np.float32).copy()
    src = int(extend_through_dec) - 1
    dst = int(extend_through_dec)
    if src < 0 or dst >= cmds.shape[0]:
        raise ValueError(f"extend_through_dec={extend_through_dec} out of range T={cmds.shape[0]}")
    cmds[dst, team_idx] = cmds[src, team_idx]
    acts[dst, team_idx] = acts[src, team_idx]
    return cmds, acts


def main() -> None:
    parser = argparse.ArgumentParser(description="Build mirror-swapped 2-team door-entry imitation demo.")
    parser.add_argument("--input", type=str, default=str(_DEFAULT_SRC), help="Source .npz trajectory.")
    parser.add_argument("--output", type=str, default=str(_DEFAULT_OUT), help="Output .npz path.")
    args = parser.parse_args()

    src = Path(args.input).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(
            f"Source trajectory not found: {src}. "
            "Run scripts/tools/generate_center_yard_curriculum_door_entry_demo.py first."
        )

    cmds, acts = _imitation.load_two_team_trajectory_npz(src)
    new_cmds, new_acts = _imitation.mirror_swap_two_team_trajectory(cmds, acts)
    new_cmds, new_acts = extend_mirror_ccw_rotation_step(new_cmds, new_acts)
    out = _imitation.save_two_team_trajectory_npz(
        args.output,
        new_cmds,
        new_acts,
        description=(
            "Mirror of 2-team door-entry demo: swap team0/team1, flip vy/vyaw and v_along/omega_yaw"
        ),
    )
    print(f"Wrote {out}")
    print(f"  from {src}")
    print(f"  shape commands={new_cmds.shape} actions={new_acts.shape}")


if __name__ == "__main__":
    main()
