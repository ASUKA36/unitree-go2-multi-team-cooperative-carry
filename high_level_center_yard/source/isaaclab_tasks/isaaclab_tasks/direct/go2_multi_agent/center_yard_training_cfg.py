# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CenterYard 训练/回放时长与 HARL ``episode_length`` 的统一配置源。"""

from __future__ import annotations

import math

# 环境控制步时长 = sim.dt × decimation；episode 步数 = ceil(episode_length_s / step_dt)
# 两队门侧进门任务单局时长；进门 demo 在固定进门段之后的额外决策步均为法向向北
CENTER_YARD_EPISODE_LENGTH_S = 45.0
# 兼容旧名（与 ``CENTER_YARD_EPISODE_LENGTH_S`` 相同）
CENTER_YARD_CURRICULUM_EPISODE_LENGTH_S = CENTER_YARD_EPISODE_LENGTH_S
# 场地正中隔墙门洞宽度（米）；环境/测地查表/可视化脚本均以此为准
CENTER_YARD_DOOR_GAP = 2.0
CENTER_YARD_SIM_DT = 1.0 / 200.0
CENTER_YARD_DECIMATION = 4
# 高层 cooperation_skill 决策频率 1 Hz → cooperation_skill_control_period_s=1.0
CENTER_YARD_COOPERATION_SKILL_CONTROL_PERIOD_S = 1.0
# cooperation_skill 观测：2D 雷达射线数（原 18 → 12）；观测维 = 此值 + (num_teams-1)*3 + 8（含测地距离 1 + 体坐标测地梯度方向 2）
CENTER_YARD_COOPERATION_SKILL_LIDAR_NUM_RAYS = 12


def center_yard_control_step_dt(
    sim_dt: float | None = None,
    decimation: int | None = None,
) -> float:
    dt = CENTER_YARD_SIM_DT if sim_dt is None else float(sim_dt)
    dec = CENTER_YARD_DECIMATION if decimation is None else int(decimation)
    return dt * dec


def center_yard_cooperation_skill_period_steps(
    period_s: float | None = None,
    sim_dt: float | None = None,
    decimation: int | None = None,
) -> int:
    """cooperation_skill 两次决策之间的 env 控制步数（50 Hz 下 1 Hz → 50 步）。"""
    period = (
        CENTER_YARD_COOPERATION_SKILL_CONTROL_PERIOD_S if period_s is None else float(period_s)
    )
    step_dt = center_yard_control_step_dt(sim_dt, decimation)
    return max(1, int(round(period / step_dt)))


def center_yard_episode_length_steps(
    episode_length_s: float | None = None,
    sim_dt: float | None = None,
    decimation: int | None = None,
) -> int:
    """HARL ``train.episode_length`` 须与此一致（train/play 会按 env cfg 自动同步）。"""
    length_s = CENTER_YARD_EPISODE_LENGTH_S if episode_length_s is None else float(episode_length_s)
    step_dt = center_yard_control_step_dt(sim_dt, decimation)
    return int(math.ceil(length_s / step_dt))


# 默认 HARL yaml 值（``harl_mappo_center_yard_cfg.yaml`` 应与此相同；45s / 0.02s = 2250 步）
CENTER_YARD_HARL_EPISODE_LENGTH = center_yard_episode_length_steps()
CENTER_YARD_CURRICULUM_HARL_EPISODE_LENGTH = CENTER_YARD_HARL_EPISODE_LENGTH


def center_yard_curriculum_episode_length_steps(
    sim_dt: float | None = None,
    decimation: int | None = None,
) -> int:
    """兼容旧名：等同 ``center_yard_episode_length_steps()``。"""
    return center_yard_episode_length_steps(CENTER_YARD_EPISODE_LENGTH_S, sim_dt, decimation)


def center_yard_decisions_per_episode(
    period_s: float | None = None,
    sim_dt: float | None = None,
    decimation: int | None = None,
) -> int:
    """单局 cooperation_skill 决策步数（45s @ 1Hz → 45）。"""
    period_steps = center_yard_cooperation_skill_period_steps(period_s, sim_dt, decimation)
    ep_steps = center_yard_episode_length_steps(CENTER_YARD_EPISODE_LENGTH_S, sim_dt, decimation)
    return max(1, ep_steps // period_steps)


def center_yard_curriculum_decisions_per_episode(
    period_s: float | None = None,
    sim_dt: float | None = None,
    decimation: int | None = None,
) -> int:
    """兼容旧名：等同 ``center_yard_decisions_per_episode``。"""
    return center_yard_decisions_per_episode(period_s, sim_dt, decimation)


def sync_harl_episode_length_from_env_cfg(env_cfg, algo_args: dict) -> None:
    """将 HARL ``train.episode_length`` 与 env ``episode_length_s`` / sim 步长对齐。

    并校验 rollout 步数为 cooperation_skill 决策周期的整数倍，使 ``isaac_lab_env_patch``
    的 decision mask 与 env ``_cooperation_skill_step_counter`` 每局对齐。
    """
    if not hasattr(env_cfg, "episode_length_s"):
        return
    sim_cfg = getattr(env_cfg, "sim", None)
    sim_dt = float(getattr(sim_cfg, "dt", CENTER_YARD_SIM_DT))
    decimation = int(getattr(env_cfg, "decimation", CENTER_YARD_DECIMATION))
    step_dt = sim_dt * decimation
    expected = center_yard_episode_length_steps(float(env_cfg.episode_length_s), sim_dt, decimation)
    period_s = float(
        getattr(
            env_cfg,
            "cooperation_skill_control_period_s",
            CENTER_YARD_COOPERATION_SKILL_CONTROL_PERIOD_S,
        )
    )
    period_steps = center_yard_cooperation_skill_period_steps(period_s, sim_dt, decimation)
    if expected % period_steps != 0:
        raise ValueError(
            f"CenterYard train.episode_length={expected} must be a multiple of "
            f"cooperation_skill period_steps={period_steps} "
            f"(period_s={period_s}, step_dt={step_dt}) so actor PPO uses whole decision cycles."
        )
    decisions_per_rollout = expected // period_steps
    actor_train_steps = decisions_per_rollout
    midpoint_enabled = bool(
        getattr(env_cfg, "cooperation_skill_midpoint_actor_train_enabled", False)
    )
    if midpoint_enabled and period_steps >= 2:
        actor_train_steps = decisions_per_rollout * 2
    train_args = algo_args.setdefault("train", {})
    yaml_val = train_args.get("episode_length")
    if yaml_val is not None and int(yaml_val) != expected:
        print(
            f"[INFO] CenterYard: 同步 train.episode_length {yaml_val} -> {expected} "
            f"(episode_length_s={float(env_cfg.episode_length_s)}, step_dt={step_dt})"
        )
    train_args["episode_length"] = expected
    print(
        f"[INFO] CenterYard: cooperation_skill 决策频率 {1.0 / period_s:.4g} Hz "
        f"（每决策 {period_steps} 个 env 步，每 rollout {decisions_per_rollout} 次决策"
        f"{'' if not midpoint_enabled else f' + {decisions_per_rollout} 中间步 → actor 约 {actor_train_steps} 训练步'}）；"
        "actor PPO 在决策步"
        f"{'与中间步' if midpoint_enabled else ''}训练（isaac_lab_env_patch）。"
    )
