#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""双轨混合示意图：并排对比 even_odd 下 primary(env0) 与 mirror(env1) 开局动作差异。

无需 Isaac Sim，从 .npz 读取动作并在俯视图标注各队初段运动意图。

用法::

    python scripts/tools/visualize_center_yard_dual_trajectory_mixed.py
    python scripts/tools/visualize_center_yard_dual_trajectory_mixed.py -o /tmp/dual_mixed.png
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
_DEFAULT_PRIMARY = _PKG / "data" / "center_yard_curriculum_two_team_door_entry_demo.npz"
_DEFAULT_MIRROR = _PKG / "data" / "center_yard_curriculum_two_team_door_entry_demo_mirror.npz"
_DEFAULT_OUT = _REPO / "results" / "center_yard_dual_trajectory_mixed_compare.png"

# CenterYard 两队门侧 spawn（杆心，env 局部）
_SPAWN = np.array([[-3.0, -5.0], [3.0, -5.0]], dtype=np.float64)
_ARENA_HALF = 7.5


def _load_go2_module(module_name: str, filename: str):
    for pkg in ("isaaclab_tasks", "isaaclab_tasks.direct", "isaaclab_tasks.direct.go2_multi_agent"):
        if pkg not in sys.modules:
            sys.modules[pkg] = types.ModuleType(pkg)
    spec = importlib.util.spec_from_file_location(
        f"isaaclab_tasks.direct.go2_multi_agent.{module_name}", _PKG / filename
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"isaaclab_tasks.direct.go2_multi_agent.{module_name}"] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_training_cfg = _load_go2_module("center_yard_training_cfg", "center_yard_training_cfg.py")
_DOOR_GAP = float(_training_cfg.CENTER_YARD_DOOR_GAP)


def _action_arrow_xy(action: np.ndarray, scale: float = 1.2) -> np.ndarray:
    """从 cooperation_skill 动作近似水平面运动方向（俯视）。"""
    vx, vy, _ = float(action[0]), float(action[1]), float(action[2])
    if abs(vx) >= 0.3 and abs(vy) < 0.3:
        return np.array([0.0, scale * np.sign(vx)], dtype=np.float64)
    if abs(vy) >= 0.3:
        return np.array([scale * np.sign(vy), 0.0], dtype=np.float64)
    if abs(vx) > 1e-3 or abs(vy) > 1e-3:
        v = np.array([vy, vx], dtype=np.float64)
        n = np.linalg.norm(v)
        return scale * v / max(n, 1e-6)
    return np.array([0.0, 0.0])


def _draw_panel(ax, acts: np.ndarray, title: str, decision_times: list[int]) -> None:
    import matplotlib.pyplot as plt

    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlim(-7.5, 7.5)
    ax.set_ylim(-7.0, 8.0)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25)
    ax.axhline(0, color="0.55", lw=1.2, zorder=0)
    ax.fill_between(
        [-_DOOR_GAP / 2, _DOOR_GAP / 2],
        -0.15,
        0.15,
        color="0.92",
        zorder=0,
        label="door gap",
    )
    rect = plt.Rectangle(
        (-_ARENA_HALF, -_ARENA_HALF),
        2 * _ARENA_HALF,
        2 * _ARENA_HALF,
        fill=False,
        ls="--",
        ec="0.45",
        lw=1,
    )
    ax.add_patch(rect)

    colors = ("#e41a1c", "#377eb8")
    for team, (x0, y0) in enumerate(_SPAWN):
        ax.plot(x0, y0, "o", color=colors[team], ms=8, zorder=3)
        ax.text(x0, y0 - 0.55, f"team{team}", ha="center", fontsize=9, color=colors[team])

    for t in decision_times:
        for team in (0, 1):
            arr = _action_arrow_xy(acts[t, team])
            if np.linalg.norm(arr) < 1e-3:
                continue
            x0, y0 = _SPAWN[team]
            ax.annotate(
                "",
                xy=(x0 + arr[0], y0 + arr[1]),
                xytext=(x0, y0),
                arrowprops=dict(arrowstyle="->", color=colors[team], lw=2.2, alpha=0.85),
                zorder=4,
            )
            ax.text(
                x0 + arr[0] * 1.15,
                y0 + arr[1] * 1.15,
                f"t={t}",
                fontsize=8,
                color=colors[team],
                ha="center",
            )

    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Side-by-side dual-track imitation intent diagram.")
    parser.add_argument("--primary", type=str, default=str(_DEFAULT_PRIMARY))
    parser.add_argument("--mirror", type=str, default=str(_DEFAULT_MIRROR))
    parser.add_argument("-o", "--output", type=str, default=str(_DEFAULT_OUT))
    parser.add_argument(
        "--decisions",
        type=int,
        nargs="+",
        default=[0, 6],
        help="Decision indices to draw motion arrows (default: 0 6).",
    )
    args = parser.parse_args()

    _load_go2_module("center_yard_training_cfg", "center_yard_training_cfg.py")
    _load_go2_module("go2_cooperation_skill", "go2_cooperation_skill.py")
    im = _load_go2_module("go2_center_yard_imitation", "go2_center_yard_imitation.py")
    load_mod = im.load_two_team_trajectory_npz

    _, orig_a = load_mod(args.primary)
    _, mir_a = load_mod(args.mirror)
    times = [int(t) for t in args.decisions]

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))
    _draw_panel(
        axes[0],
        orig_a,
        "env0 · primary track\neven env: left +x strafe, right north first",
        times,
    )
    _draw_panel(
        axes[1],
        mir_a,
        "env1 · mirror track\nodd env: left north first, right -x strafe",
        times,
    )
    fig.suptitle(
        "CenterYard dual even_odd: two door-entry scripts in one rollout (arrows = action intent)",
        fontsize=12,
        y=1.02,
    )
    fig.tight_layout()

    out = Path(args.output).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
