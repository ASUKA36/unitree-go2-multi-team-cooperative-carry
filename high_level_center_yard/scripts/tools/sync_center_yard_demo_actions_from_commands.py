#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""将 demo ``.npz`` 中 ``cooperation_skill_actions`` 与 ``commands`` 对齐（decode 一致）。"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[2]
_PKG = _REPO / "source" / "isaaclab_tasks" / "isaaclab_tasks" / "direct" / "go2_multi_agent"
_DEFAULT_PRIMARY = _PKG / "data" / "center_yard_curriculum_two_team_door_entry_demo.npz"
_DEFAULT_MIRROR = _PKG / "data" / "center_yard_curriculum_two_team_door_entry_demo_mirror.npz"


def _load_go2_module(module_name: str, filename: str):
    for pkg in ("isaaclab_tasks", "isaaclab_tasks.direct", "isaaclab_tasks.direct.go2_multi_agent"):
        if pkg not in sys.modules:
            mod = types.ModuleType(pkg)
            if pkg == "isaaclab_tasks.direct.go2_multi_agent":
                mod.__path__ = [str(_PKG)]
            sys.modules[pkg] = mod
    path = _PKG / filename
    full_name = f"isaaclab_tasks.direct.go2_multi_agent.{module_name}"
    spec = importlib.util.spec_from_file_location(full_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _count_mismatches(commands: np.ndarray, actions: np.ndarray, decode_fn) -> int:
    mism = 0
    for t in range(commands.shape[0]):
        for team in range(commands.shape[1]):
            raw = torch.as_tensor(actions[t, team], dtype=torch.float32).unsqueeze(0)
            vf, wy, va, _ = decode_fn(raw, 1.0, torch.zeros(1), float(commands[t, team, 3]))
            if not (
                abs(float(vf[0]) - float(commands[t, team, 0])) < 1e-4
                and abs(float(wy[0]) - float(commands[t, team, 1])) < 1e-4
                and abs(float(va[0]) - float(commands[t, team, 2])) < 1e-4
            ):
                mism += 1
    return mism


def sync_npz(path: Path, sync_fn, decode_fn) -> int:
    data = np.load(path)
    cmds = np.asarray(data["commands"], dtype=np.float32)
    old = np.asarray(data["cooperation_skill_actions"], dtype=np.float32)
    before = _count_mismatches(cmds, old, decode_fn)
    new = sync_fn(cmds)
    after = _count_mismatches(cmds, new, decode_fn)
    changed = int(np.sum(np.abs(old - new) > 1e-4))
    np.savez(
        path,
        commands=cmds,
        cooperation_skill_actions=new,
        num_teams=data["num_teams"],
        description=data["description"],
    )
    print(f"{path.name}: mismatches {before} -> {after}, changed action entries {changed}")
    return changed


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync demo actions from bar commands.")
    parser.add_argument("--primary", type=str, default=str(_DEFAULT_PRIMARY))
    parser.add_argument("--mirror", type=str, default=str(_DEFAULT_MIRROR))
    args = parser.parse_args()

    _load_go2_module("center_yard_training_cfg", "center_yard_training_cfg.py")
    coop = _load_go2_module("go2_cooperation_skill", "go2_cooperation_skill.py")
    imitation = _load_go2_module("go2_center_yard_imitation", "go2_center_yard_imitation.py")

    sync_fn = imitation.sync_cooperation_skill_actions_from_commands
    decode_fn = coop.decode_cooperation_skill_to_bar_commands

    sync_npz(Path(args.primary).expanduser().resolve(), sync_fn, decode_fn)
    mirror = Path(args.mirror).expanduser().resolve()
    if mirror.is_file():
        sync_npz(mirror, sync_fn, decode_fn)


if __name__ == "__main__":
    main()
