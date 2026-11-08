# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""查看指定并行 env 在 reset 后、零动作下的初始静止状态（数值 + 可选 GUI）。

仓库根目录::

    ./isaaclab.sh -p tools/view_env_initial_static_state.py
    ./isaaclab.sh -p tools/view_env_initial_static_state.py --env-id 0 --num-envs 1
    ./isaaclab.sh -p tools/view_env_initial_static_state.py --env-id 2 --num-envs 4 --seed 42
    ./isaaclab.sh -p tools/view_env_initial_static_state.py --settle-steps 60
    ./isaaclab.sh -p tools/view_env_initial_static_state.py --task Isaac-Multi-Agent-Flat-Anymal-C-ThreeTeam-Direct-v0
    ./isaaclab.sh -p tools/view_env_initial_static_state.py --task Isaac-Multi-Agent-Flat-Unitree-Go2-CenterYard-Direct-v0
    ./isaaclab.sh -p tools/view_env_initial_static_state.py --headless   # 只打印，不开 3D 窗口

默认在 reset 后不再 step（``--settle-steps 0``），表示「初始瞬间」；
若加 ``--settle-steps N``，则用零动作多步物理仿真后再读（仍无策略输出）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

THREE_TEAM_TASK = "Isaac-Multi-Agent-Flat-Anymal-C-ThreeTeam-Direct-v0"
GO2_DUAL_TASK = "Isaac-Multi-Agent-Flat-Unitree-Go2-Direct-v0"
GO2_CENTER_YARD_TASK = "Isaac-Multi-Agent-Flat-Unitree-Go2-CenterYard-Direct-v0"
# 旧名别名（与 CenterYard 同一 env）
GO2_CENTER_YARD_CURRICULUM_TASK = "Isaac-Multi-Agent-Flat-Unitree-Go2-CenterYard-Curriculum-Direct-v0"


def _prepend_repo_source_to_syspath() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ext_root = repo_root / "source" / "isaaclab_tasks"
    if ext_root.is_dir() and str(ext_root) not in sys.path:
        sys.path.insert(0, str(ext_root))


_prepend_repo_source_to_syspath()


def _t(x: Any, env_id: int) -> float:
    return float(x[env_id].detach().cpu().item())


def _v3(t: Any, env_id: int) -> tuple[float, float, float]:
    row = t[env_id].detach().cpu().numpy().reshape(-1)[:3]
    return float(row[0]), float(row[1]), float(row[2])


def _norm3(v: tuple[float, float, float]) -> float:
    return float(np.linalg.norm(v))


def _wrap_to_pi_scalar(angle: float) -> float:
    """标量角度归一化到 (-pi, pi]（诊断脚本用，避免 wrap_to_pi 只吃 Tensor）。"""
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def _fmt_vec3(v: tuple[float, float, float]) -> str:
    return f"({v[0]:+.4f}, {v[1]:+.4f}, {v[2]:+.4f})"


def _sync_env_cfg(task_id: str, env_cfg: Any) -> None:
    if task_id == GO2_DUAL_TASK:
        from isaaclab_tasks.direct.go2_multi_agent.go2_multi_agent import _sync_half_round_log_spawn_flat

        _sync_half_round_log_spawn_flat(env_cfg)
    elif task_id == THREE_TEAM_TASK:
        from isaaclab_tasks.direct.go2_multi_agent.three_team_bar import _sync_half_round_log_spawn

        _sync_half_round_log_spawn(env_cfg)
    elif task_id in (GO2_CENTER_YARD_TASK, GO2_CENTER_YARD_CURRICULUM_TASK):
        from isaaclab_tasks.direct.go2_multi_agent.go2_multi_agent_center_yard import _sync_center_yard_geometry

        _sync_center_yard_geometry(env_cfg)


def _print_center_yard_report(u: Any, env_id: int, env_cfg: Any, label: str) -> None:
    origin = _v3(u.scene.env_origins, env_id)
    print(f"\n{'=' * 72}")
    print(f"  {label} | env_id={env_id} | origin={_fmt_vec3(origin)}")
    print(f"{'=' * 72}")
    arena = float(getattr(env_cfg, "arena_side_length", 15.0))
    half = 0.5 * arena
    print(
        f"\n[场地] 边长 {arena:.1f} m (x,y∈[{-half:+.1f},{half:+.1f}])  "
        f"door_side={getattr(env_cfg, 'center_pen_door_side', '?')}  "
        f"door_center={getattr(env_cfg, 'center_pen_door_center_xy', (0, 0))}"
    )
    lineup_spacing = getattr(env_cfg, "team_lineup_spacing_x", None)
    lineup_dist = getattr(env_cfg, "team_lineup_distance_from_door", None)
    if lineup_spacing is not None:
        print(f"  door-side lineup: spacing={lineup_spacing}  distance_from_door={lineup_dist}")
    else:
        print(f"  corner spawn: team_corner_xy={getattr(env_cfg, 'team_corner_xy', 0):.2f}")

    num_teams = int(getattr(u, "num_teams", getattr(env_cfg, "num_teams", len(u.bars))))
    print(f"\n[{num_teams} 队杆质心] env 局部 xy（与轨迹 PNG 同坐标系）")
    bar_local_xy: list[tuple[float, float]] = []
    for team_idx in range(num_teams):
        com = _v3(u.bars[f"bar_{team_idx}"].data.root_com_pos_w, env_id)
        local = (com[0] - origin[0], com[1] - origin[1], com[2] - origin[2])
        bar_local_xy.append((local[0], local[1]))
        print(f"  bar_{team_idx}: local_xy=({local[0]:+.4f}, {local[1]:+.4f})  pos_w={_fmt_vec3(com)}")

    xs = [p[0] for p in bar_local_xy]
    ys = [p[1] for p in bar_local_xy]
    print(f"\n[对齐检查] x 范围 [{min(xs):+.4f}, {max(xs):+.4f}]  y 极差 {max(ys)-min(ys):.4f} m")
    if max(ys) - min(ys) < 0.05:
        print("  → y 方向共线（正常）")
    else:
        print("  → y 方向未对齐（异常）")
    if abs(sum(xs)) < 0.2:
        print("  → x 方向关于原点对称（正常）")
    else:
        print(f"  → x 质心偏移 {sum(xs) / num_teams:+.4f} m（可能偏一侧）")

    print("\n[机器狗质心] env 局部 xy")
    for agent_id in sorted(u.robots.keys(), key=lambda s: int(s.split("_")[1])):
        com = _v3(u.robots[agent_id].data.root_com_pos_w, env_id)
        local = (com[0] - origin[0], com[1] - origin[1])
        print(f"  {agent_id}: local_xy=({local[0]:+.4f}, {local[1]:+.4f})")


def _zero_actions(u: Any) -> dict[str, Any]:
    import torch

    n = u.num_envs
    return {
        agent: torch.zeros(n, u.cfg.action_spaces[agent], device=u.device) for agent in u.cfg.possible_agents
    }


def _print_dual_agent_report(u: Any, env_id: int, env_cfg: Any, label: str) -> None:
    origin = _v3(u.scene.env_origins, env_id)
    cmd_vx = _t(u._commands[:, 0], env_id)
    cmd_vy = _t(u._commands[:, 1], env_id)
    cmd_yaw_rate = _t(u._commands[:, 2], env_id)
    cmd_z = _t(u._commands[:, 3], env_id)

    print(f"\n{'=' * 72}")
    print(f"  {label} | env_id={env_id} | origin={_fmt_vec3(origin)}")
    print(f"{'=' * 72}")

    print("\n[杆任务指令 _commands 世界系]")
    print(f"  vx, vy (m/s): ({cmd_vx:+.4f}, {cmd_vy:+.4f})  yaw_rate (rad/s): {cmd_yaw_rate:+.4f}")
    print(f"  z 目标 (m): {cmd_z:.4f}  (相对原点 z: {cmd_z - origin[2]:.4f})")

    log = u.object
    log_com = _v3(log.data.root_com_pos_w, env_id)
    log_vel = _v3(log.data.root_com_lin_vel_w, env_id)
    log_ang = _v3(log.data.root_com_ang_vel_w, env_id)

    print("\n[原木 / 杆]")
    print(f"  质心 pos_w: {_fmt_vec3(log_com)}")
    print(f"  线速度 vel_w: {_fmt_vec3(log_vel)}  |v|={_norm3(log_vel):.6f}")
    print(f"  角速度 ang_w: {_fmt_vec3(log_ang)}  |w|={_norm3(log_ang):.6f}")
    print(
        f"  速度误差 Δv_xy: ({log_vel[0]-cmd_vx:+.4f}, {log_vel[1]-cmd_vy:+.4f})  "
        f"Δyaw_rate: {log_ang[2]-cmd_yaw_rate:+.4f}  Δz: {log_com[2]-cmd_z:+.4f}"
    )

    print("\n[机器狗]")
    for agent_id, robot in u.robots.items():
        com = _v3(robot.data.root_com_pos_w, env_id)
        vel_b = _v3(robot.data.root_com_lin_vel_b, env_id)
        vel_w = _v3(robot.data.root_com_lin_vel_w, env_id)
        grav = _v3(robot.data.projected_gravity_b, env_id)
        print(f"  {agent_id}:")
        print(f"    质心 pos_w: {_fmt_vec3(com)}  z={com[2]:.4f}")
        print(f"    线速度 body: {_fmt_vec3(vel_b)}  |v|={_norm3(vel_b):.6f}")
        print(f"    线速度 world: {_fmt_vec3(vel_w)}  |v|={_norm3(vel_w):.6f}")
        print(f"    projected_gravity_b: {_fmt_vec3(grav)}")
        jpos = robot.data.joint_pos[env_id] - robot.data.default_joint_pos[env_id]
        jvel = robot.data.joint_vel[env_id]
        print(f"    关节偏移 (相对默认): min={jpos.min().item():+.4f} max={jpos.max().item():+.4f}")
        print(f"    关节速度:           min={jvel.min().item():+.4f} max={jvel.max().item():+.4f}")

    mate = u.robots["robot_1"] if "robot_0" in u.robots else None
    if mate is not None and len(u.robots) == 2:
        p0 = _v3(u.robots["robot_0"].data.root_com_pos_w, env_id)
        p1 = _v3(u.robots["robot_1"].data.root_com_pos_w, env_id)
        dist_xy = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        print(f"\n  双机质心水平间距: {dist_xy:.4f} m")

    # 与 cfg 阈值对照
    print("\n[判据 / 配置阈值]")
    print(f"  robot_min_z_pos: {env_cfg.robot_min_z_pos}")
    print(f"  bar_z_min_pos:   {env_cfg.bar_z_min_pos}")
    print(f"  command_target_log_com_z: {env_cfg.command_target_log_com_z}")

    # 初始瞬间奖励分量（不调用 _get_rewards，避免改 episode_sums / 画 marker）
    lin_vel_err = (log_vel[0] - cmd_vx) ** 2 + (log_vel[1] - cmd_vy) ** 2
    sigma_xy = float(getattr(env_cfg, "lin_vel_tracking_sigma", 0.25))
    sigma_yaw = float(getattr(env_cfg, "ang_vel_tracking_sigma", 0.25))
    r_lin = np.exp(-lin_vel_err / sigma_xy) * float(getattr(env_cfg, "lin_vel_xy_reward_scale", 1.0))
    r_yaw = np.exp(-((log_ang[2] - cmd_yaw_rate) ** 2) / sigma_yaw) * float(getattr(env_cfg, "ang_vel_z_reward_scale", 1.0))
    dz = cmd_z - log_com[2]
    dt = float(u.step_dt)
    bar_z_scale = getattr(env_cfg, "bar_z_pos_scale", None)
    if bar_z_scale is not None:
        r_pos_z = -(dz**2) * float(bar_z_scale) * dt
    else:
        abs_dz = abs(dz)
        low_gain = float(getattr(env_cfg, "bar_pos_z_low_gain", 1.0))
        pos_z_err = abs_dz * low_gain if dz > 0 else abs_dz
        r_pos_z = -pos_z_err * float(getattr(env_cfg, "bar_pos_z_reward_scale", 0.0)) * dt
    print("\n[按当前 cfg 估算的单步奖励 (× step_dt，两 agent 共享)]")
    print(f"  track_lin_vel_xy_exp: {r_lin * dt:.6f}")
    print(f"  track_ang_vel_z_exp:  {r_yaw * dt:.6f}")
    print(f"  track_bar_pos_z:      {r_pos_z:.6f}")


def _print_three_team_report(u: Any, env_id: int, env_cfg: Any, label: str) -> None:
    origin = _v3(u.scene.env_origins, env_id)

    print(f"\n{'=' * 72}")
    print(f"  {label} | env_id={env_id} | origin={_fmt_vec3(origin)}")
    print(f"{'=' * 72}")

    print("\n[机器狗]")
    for i in range(6):
        rid = f"robot_{i}"
        robot = u.robots[rid]
        com = _v3(robot.data.root_com_pos_w, env_id)
        vel_w = _v3(robot.data.root_com_lin_vel_w, env_id)
        print(f"  {rid}: com z={com[2]:.4f}  |v|={_norm3(vel_w):.6f}  pos_w={_fmt_vec3(com)}")

    print("\n[各队杆体]")
    num_teams = int(getattr(u, "num_teams", 3))
    for team_idx in range(num_teams):
        bar = u.objects[f"bar_{team_idx}"]
        com = _v3(bar.data.root_com_pos_w, env_id)
        vel_w = _v3(bar.data.root_com_lin_vel_w, env_id)
        print(f"  bar_{team_idx}: com z={com[2]:.4f}  |v|={_norm3(vel_w):.6f}  pos_w={_fmt_vec3(com)}")

    if hasattr(u, "_commands"):
        print("\n[各队速度指令 _commands[env_id]] (vx, vy, vz)")
        for team_idx in range(num_teams):
            c = u._commands[env_id, team_idx].detach().cpu().numpy()
            print(f"  team {team_idx}: ({c[0]:+.4f}, {c[1]:+.4f}, {c[2]:+.4f})")


def _print_surround_report(u: Any, env_id: int, env_cfg: Any, label: str) -> None:
    origin = _v3(u.scene.env_origins, env_id)
    print(f"\n{'=' * 72}")
    print(f"  {label} | env_id={env_id} | origin={_fmt_vec3(origin)}")
    print(f"{'=' * 72}")
    arena = float(getattr(env_cfg, "arena_side_length", 10.0))
    half = 0.5 * arena
    print(
        f"\n[场地] 边长 {arena:.1f} m (x,y∈[{-half:+.1f},{half:+.1f}])  "
        f"team_corner_xy={getattr(env_cfg, 'team_corner_xy', 0):.2f}"
    )
    pillar = u.center_pillar
    pcom = _v3(pillar.data.root_com_pos_w, env_id)
    print(f"\n[中心地标] pos_w={_fmt_vec3(pcom)}")
    if getattr(env_cfg, "use_center_pisa_tower_usd", False):
        print(
            f"  center landmark USD: {getattr(env_cfg, 'center_landmark_usd_path', '?')}  "
            f"scale={getattr(env_cfg, 'center_landmark_usd_scale', (1, 1, 1))}  "
            f"rot_deg={getattr(env_cfg, 'center_landmark_rot_euler_deg', (0, 0, 0))}"
        )
        print(f"  path: {getattr(env_cfg, 'center_landmark_usd_path', '')}")
    else:
        print(
            f"  圆柱 r={getattr(env_cfg, 'center_pillar_radius', 0):.2f}  "
            f"h={getattr(env_cfg, 'center_pillar_height', 0):.2f}"
        )
    for team_idx in range(4):
        bar = u.bars[f"bar_{team_idx}"]
        com = _v3(bar.data.root_com_pos_w, env_id)
        print(f"  bar_{team_idx}: pos_w={_fmt_vec3(com)}")
    for agent_id in sorted(u.robots.keys(), key=lambda s: int(s.split("_")[1])):
        com = _v3(u.robots[agent_id].data.root_com_pos_w, env_id)
        print(f"  {agent_id}: pos_w={_fmt_vec3(com)}")


def _print_report(u: Any, env_cfg: Any, env_id: int, settle_steps: int) -> None:
    label = "reset 后零动作静止" if settle_steps == 0 else f"reset + {settle_steps} 步零动作后"
    if hasattr(u, "bars") and hasattr(u, "center_pillar"):
        _print_surround_report(u, env_id, env_cfg, label)
    elif hasattr(u, "bars") and hasattr(u, "_commands") and getattr(u._commands, "ndim", 0) == 3:
        _print_center_yard_report(u, env_id, env_cfg, label)
    elif hasattr(u, "object") and hasattr(u, "_commands") and u._commands.ndim == 2:
        _print_dual_agent_report(u, env_id, env_cfg, label)
    elif hasattr(u, "objects"):
        _print_three_team_report(u, env_id, env_cfg, label)
    else:
        print(f"[warn] 未识别的环境类型: {type(u).__name__}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect one vectorized env slot right after reset (zero action, static pose)."
    )
    parser.add_argument("--task", type=str, default=GO2_DUAL_TASK, help="Gym task id.")
    parser.add_argument("--env-id", type=int, default=0, help="Which env index to print (0 .. num_envs-1).")
    parser.add_argument(
        "--num-envs",
        type=int,
        default=None,
        help="Parallel env count (default: max(1, env_id+1)). Use >1 to inspect far env layout in GUI.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional reset seed.")
    parser.add_argument(
        "--settle-steps",
        type=int,
        default=0,
        help="Extra zero-action env.step() after reset (0 = true initial instant).",
    )
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    if args.env_id < 0:
        parser.error("--env-id must be >= 0")

    num_envs = args.num_envs if args.num_envs is not None else max(1, args.env_id + 1)
    if args.env_id >= num_envs:
        parser.error(f"--env-id {args.env_id} must be < --num-envs {num_envs}")

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    import torch
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env_cfg = parse_env_cfg(args.task, device=device, num_envs=num_envs)
    _sync_env_cfg(args.task, env_cfg)

    print(
        f"\n[加载] task={args.task}  num_envs={num_envs}  env_id={args.env_id}  "
        f"settle_steps={args.settle_steps}  seed={args.seed}\n",
        flush=True,
    )

    env = gym.make(args.task, cfg=env_cfg)
    u = env.unwrapped
    u.sim.set_setting("/physics/cooking/ujitsoCollisionCooking", False)
    u.sim._app_control_on_stop_handle = None

    reset_kw = {"seed": args.seed} if args.seed is not None else {}
    env.reset(**reset_kw)

    if args.settle_steps > 0:
        zero = _zero_actions(u)
        for step_i in range(args.settle_steps):
            env.step(zero)
            if (step_i + 1) % max(1, args.settle_steps // 5) == 0 or step_i + 1 == args.settle_steps:
                print(f"  [settle] step {step_i + 1}/{args.settle_steps}", flush=True)

    _print_report(u, env_cfg, args.env_id, args.settle_steps)

    print(
        f"\n[仿真] step_dt={float(u.step_dt):.4f}s  max_episode_length={int(u.max_episode_length)}  "
        f"agents={u.possible_agents}\n",
        flush=True,
    )

    headless = getattr(args, "headless", False)
    if headless:
        env.close()
        simulation_app.close()
        return

    print("[GUI] 保持 Isaac Sim 窗口；旋转视角查看该 env 初始布局，关闭窗口即退出。", flush=True)
    try:
        while simulation_app.is_running():
            u.sim.render()
    finally:
        env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
