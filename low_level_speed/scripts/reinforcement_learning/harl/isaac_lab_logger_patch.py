# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Patch HARL IsaacLabLogger so console/TensorBoard metrics match env semantics.

Install: imported automatically from train.py / play.py before the runner is created.

Changes:
- Append log scalars only when the env provides a non-empty dict (reset steps).
- Print per-key mean over logging window (not misleading sums).
- ``回合回报/合计`` = sum of means of ``回合回报/*`` keys (兼容旧 ``Episode_Return/*``).
- Skip ``指标/*`` / ``Metrics/*`` in that total.
- Actor/Critic 指标仅写入 TensorBoard，不在控制台打印。
- TensorBoard 横轴用 HARL ``episode``（每轮 1 点）；``train/total_env_steps`` 记录对应总 env 步数。
"""

from __future__ import annotations

import time

import numpy as np

# 回合回报项前缀（中/英兼容）
_EPISODE_RETURN_PREFIXES = ("回合回报/", "Episode_Return/")
_EPISODE_RETURN_TOTAL_KEYS = ("回合回报/合计", "Episode_Return/total")
_LEGACY_TOTAL_REWARD_KEY = "Total_Reward"
_CN_TOTAL_REWARD_KEY = "总回报"


def _is_episode_return_item(key: str) -> bool:
    if key in _EPISODE_RETURN_TOTAL_KEYS:
        return False
    return any(key.startswith(prefix) for prefix in _EPISODE_RETURN_PREFIXES)


def apply_isaac_lab_logger_patch() -> None:
    from harl.envs.isaaclab.Isaac_lab_logger import IsaacLabLogger

    if getattr(IsaacLabLogger, "_isaaclab_logger_patch_applied", False):
        return

    def per_step(self, other_data):
        self.step_count += 1
        if not other_data:
            return
        for key, val in other_data.items():
            if key not in self.other_data_log:
                self.other_data_log[key] = []
            if isinstance(val, np.ndarray) and val.size == 1:
                val = val.item()
            self.other_data_log[key].append(float(val))

    def episode_log(self, actor_train_infos, critic_train_info, actor_buffer, critic_buffer):
        self.total_num_steps = (
            self.episode
            * self.algo_args["train"]["episode_length"]
            * self.algo_args["train"]["n_rollout_threads"]
        )
        self.end = time.time()

        self.total_episode_return = 0.0
        if self.other_data_log:
            print("\n===== 回合日志（本 log 窗口内 env reset 均值）=====")
            for key, values in self.other_data_log.items():
                mean_val = float(np.mean(values))
                print(f"{key}: {mean_val}")
                self.writter.add_scalar(key, mean_val, self.total_num_steps)
                if _is_episode_return_item(key):
                    self.total_episode_return += mean_val

            self.other_data_log.clear()

            self.writter.add_scalar("回合回报/合计", self.total_episode_return, self.total_num_steps)
            print(f"回合回报合计（各回报项均值之和）: {self.total_episode_return:.4f}")
            self.total_reward = self.total_episode_return
            if getattr(self, "_isaaclab_exclude_from_best_model", False):
                self.total_reward = float("-inf")
                print("（模仿学习预热阶段：本轮回报不参与 best_model 评选）")
            # 兼容旧 TensorBoard 曲线名
            self.writter.add_scalar(_LEGACY_TOTAL_REWARD_KEY, self.total_episode_return, self.total_num_steps)
            self.writter.add_scalar(_CN_TOTAL_REWARD_KEY, self.total_episode_return, self.total_num_steps)
        else:
            self.total_reward = float("-inf")

        print("==============================================")
        print(
            "环境 {} | 任务 {} | 算法 {} | 实验 {} | 轮次 {}/{} | 总步数 {}/{} | FPS {}.".format(
                self.args["env"],
                self.task_name,
                self.args["algo"],
                self.args["exp_name"],
                self.episode,
                self.episodes,
                self.total_num_steps,
                self.algo_args["train"]["num_env_steps"],
                int(self.total_num_steps / (self.end - self.start)),
            )
        )

        self.log_actor(actor_train_infos)
        if isinstance(critic_buffer, dict):
            for team, buffer in critic_buffer.items():
                critic_train_info[team][f"average_step_rewards_{team}"] = buffer.get_mean_rewards()
                for k, v in critic_train_info[team].items():
                    critic_k = f"critic/{team}/" + k
                    self.writter.add_scalar(critic_k, v, self.total_num_steps)
        else:
            critic_train_info["average_step_rewards"] = critic_buffer.get_mean_rewards()
            self.log_critic(critic_train_info)

    IsaacLabLogger.per_step = per_step
    IsaacLabLogger.episode_log = episode_log
    IsaacLabLogger._isaaclab_logger_patch_applied = True
