# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Patch HARL IsaacLab integration for Isaac Lab (CUDA tensors) + 4-agent FP.

Isaac Lab returns CUDA tensors from ``reset``/``step``. HARL actor/critic buffers are
``torch`` on GPU.

Fixes:
- ``infos`` has ``n_agents`` entries (upstream ``[[{}, {}]]`` breaks FP with 4 teams).
- ``warmup``: ensure actor/critic buffer writes use GPU float tensors.
- ``collect``/``compute``: FP critic batching/unbatching for multi-agent teams.
- ``dones`` kept as CPU ``torch`` for ``torch.all(dones, axis=1)`` in ``insert``.
- CenterYard cooperation_skill: held actions between decision steps; actor PPO on decision
  steps and optionally on the midpoint step within each hold period (env still only applies
  new commands on decision steps; buffer stores every env step for critic / GAE).
- CenterYard imitation warmup: first N training episodes override low-level bar commands
  from prefab trajectories; optional decay reduces fraction of env slots on demo; demo 索引与 env
  ``_cooperation_skill_decision_index`` 对齐（per-env）。
"""

from __future__ import annotations

import numpy as np
import torch


def _to_device_float(x, device: torch.device) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=torch.float32)
    return torch.as_tensor(x, device=device, dtype=torch.float32)


def _to_numpy_float(x) -> np.ndarray:
    """FP critic buffer (NumPy) ← Isaac Lab CUDA tensors."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(np.float32, copy=False)
    return np.asarray(x, dtype=np.float32)


class _ValueNormNumpyBridge:
    """Let ``OnPolicyCriticBufferFP.compute_returns`` use a CUDA ``ValueNorm``."""

    def __init__(self, value_norm) -> None:
        self._value_norm = value_norm

    def denormalize(self, input_vector):
        if isinstance(input_vector, np.ndarray):
            input_vector = torch.from_numpy(input_vector)
        input_vector = input_vector.to(
            dtype=torch.float32, device=self._value_norm.running_mean.device
        )
        out = self._value_norm.denormalize(input_vector)
        return out.detach().cpu().numpy()


def _empty_agent_infos(n_envs: int, n_agents: int) -> list:
    return [[{} for _ in range(n_agents)] for _ in range(n_envs)]


def _critic_buf_tensor(x, device: torch.device) -> torch.Tensor:
    """NumPy or torch critic-buffer slice → float tensor on ``device``."""
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=torch.float32)
    return torch.as_tensor(x, dtype=torch.float32, device=device)


def _fp_critic_batch(x, device: torch.device) -> torch.Tensor:
    """``(n_threads, n_agents, *rest)`` → ``(n_threads * n_agents, *rest)`` on device."""
    t = _critic_buf_tensor(x, device)
    if t.ndim < 2:
        return t
    n_threads, n_agents = t.shape[0], t.shape[1]
    return t.reshape(n_threads * n_agents, *t.shape[2:])


def _fp_unbatch(values: torch.Tensor, n_threads: int, n_agents: int) -> torch.Tensor:
    return values.reshape(n_threads, n_agents, *values.shape[1:])


def _patch_critic_buffer_insert(buffer_cls) -> None:
    if getattr(buffer_cls, "_isaaclab_insert_patch_applied", False):
        return

    _orig_insert = buffer_cls.insert

    def insert(self, share_obs, rnn_states_critic, value_preds, rewards, masks, bad_masks):
        _orig_insert(
            self,
            _to_numpy_float(share_obs),
            _to_numpy_float(rnn_states_critic),
            _to_numpy_float(value_preds),
            _to_numpy_float(rewards),
            _to_numpy_float(masks),
            _to_numpy_float(bad_masks),
        )

    buffer_cls.insert = insert
    buffer_cls._isaaclab_insert_patch_applied = True


def _patch_ma_runner_train(runner_cls) -> None:
    if getattr(runner_cls, "_isaaclab_ma_train_patch_applied", False):
        return

    from harl.utils.models_tools import torch_nanstd

    def train(self):
        """MAPPO train with NumPy FP critic buffer + CUDA ValueNorm."""
        actor_train_infos = []

        returns_t = _to_device_float(self.critic_buffer.returns[:-1], self.device)
        value_preds_t = _to_device_float(self.critic_buffer.value_preds[:-1], self.device)
        if self.value_normalizer is not None:
            advantages = returns_t - self.value_normalizer.denormalize(value_preds_t)
        else:
            advantages = returns_t - value_preds_t

        if self.state_type == "FP":
            active_masks_collector = [
                self.actor_buffer[i].active_masks for i in range(self.num_agents)
            ]
            active_masks_array = torch.stack(active_masks_collector, axis=2)
            advantages_copy = advantages.clone()
            advantages_copy[active_masks_array[:-1] == 0.0] = torch.nan
            mean_advantages = torch.nanmean(advantages_copy)
            std_advantages = torch_nanstd(advantages_copy)
            advantages = (advantages - mean_advantages) / (std_advantages + 1e-5)

        if self.share_param:
            actor_train_info = self.actor[0].share_param_train(
                self.actor_buffer, advantages.clone(), self.num_agents, self.state_type
            )
            for _ in torch.randperm(self.num_agents):
                actor_train_infos.append(actor_train_info)
        else:
            for agent_id in range(self.num_agents):
                if self.state_type == "EP":
                    actor_train_info = self.actor[agent_id].train(
                        self.actor_buffer[agent_id], advantages.clone(), "EP"
                    )
                elif self.state_type == "FP":
                    actor_train_info = self.actor[agent_id].train(
                        self.actor_buffer[agent_id],
                        advantages[:, :, agent_id].clone(),
                        "FP",
                    )
                else:
                    raise NotImplementedError
                actor_train_infos.append(actor_train_info)

        critic_train_info = self.critic.train(self.critic_buffer, self.value_normalizer)
        return actor_train_infos, critic_train_info

    runner_cls.train = train
    runner_cls._isaaclab_ma_train_patch_applied = True


def _resolve_center_yard_unwrapped(env):
    """Locate CenterYard env with imitation API through IsaacLabEnv wrappers."""
    cur = env
    for _ in range(8):
        if cur is None:
            break
        if hasattr(cur, "set_imitation_warmup_active") and hasattr(cur, "_imitation_trajectory"):
            return cur
        nxt = getattr(cur, "env", None)
        if nxt is None:
            nxt = getattr(cur, "unwrapped", None)
        cur = nxt
    return None


def _init_imitation_learning_state(runner) -> None:
    env_u = _resolve_center_yard_unwrapped(runner.env)
    if env_u is None:
        runner._il_enabled = False
        return
    cfg = getattr(env_u, "cfg", None)
    runner._il_enabled = bool(getattr(cfg, "imitation_learning_enabled", False))
    runner._il_warmup_episodes = int(getattr(cfg, "imitation_learning_warmup_episodes", 20))
    runner._il_decay_episodes = int(getattr(cfg, "imitation_learning_decay_episodes", 0))
    runner._il_trajectory = getattr(env_u, "_imitation_trajectory", None)
    runner._il_env_use_mirror = getattr(env_u, "_imitation_use_mirror", None)
    runner._il_period_steps = max(1, resolve_cooperation_skill_hold_period(runner.env))
    runner._il_warmup_tune_enabled = bool(getattr(cfg, "imitation_warmup_tune_enabled", False))
    runner._il_warmup_actor_lr = float(getattr(cfg, "imitation_warmup_actor_lr", 0.0))
    runner._il_warmup_critic_lr = float(getattr(cfg, "imitation_warmup_critic_lr", 0.0))
    runner._il_warmup_entropy_coef = float(getattr(cfg, "imitation_warmup_entropy_coef", 0.0))
    runner._il_warmup_clip_param = float(getattr(cfg, "imitation_warmup_clip_param", 0.0))
    if runner._il_warmup_tune_enabled:
        algo_args = getattr(runner, "algo_args", {})
        runner._il_baseline_actor_lr = float(algo_args.get("model", {}).get("lr", 0.0))
        runner._il_baseline_critic_lr = float(algo_args.get("model", {}).get("critic_lr", 0.0))
        runner._il_baseline_entropy_coef = float(algo_args.get("algo", {}).get("entropy_coef", 0.0))
        runner._il_baseline_clip_param = float(algo_args.get("algo", {}).get("clip_param", 0.0))
    else:
        runner._il_baseline_actor_lr = 0.0
        runner._il_baseline_critic_lr = 0.0
        runner._il_baseline_entropy_coef = 0.0
        runner._il_baseline_clip_param = 0.0
    runner._il_warmup_hparams_active = False


def _set_optimizer_lr(optimizer, lr: float) -> None:
    for param_group in optimizer.param_groups:
        param_group["lr"] = float(lr)


def _is_full_imitation_warmup_episode(runner) -> bool:
    """全 demo warmup 轮（episode≤warmup_episodes），非 decay。"""
    if not getattr(runner, "_il_enabled", False):
        return False
    if not getattr(runner, "_il_warmup_tune_enabled", False):
        return False
    episode = int(getattr(runner.logger, "episode", 1))
    return episode <= int(runner._il_warmup_episodes)


def _apply_actor_train_hparams(actor, *, lr: float, entropy_coef: float, clip_param: float) -> None:
    actor.lr = float(lr)
    actor.entropy_coef = float(entropy_coef)
    actor.clip_param = float(clip_param)
    _set_optimizer_lr(actor.actor_optimizer, lr)


def _sync_imitation_warmup_train_hyperparams(runner) -> None:
    """全 demo warmup 阶段切换专用 lr/entropy/clip；进入 decay 后恢复 yaml 基线。"""
    if not getattr(runner, "_il_enabled", False):
        return
    if not getattr(runner, "_il_warmup_tune_enabled", False):
        return
    use_warmup = _is_full_imitation_warmup_episode(runner)
    if use_warmup:
        actor_lr = float(runner._il_warmup_actor_lr)
        critic_lr = float(runner._il_warmup_critic_lr)
        entropy_coef = float(runner._il_warmup_entropy_coef)
        clip_param = float(runner._il_warmup_clip_param)
    else:
        actor_lr = float(runner._il_baseline_actor_lr)
        critic_lr = float(runner._il_baseline_critic_lr)
        entropy_coef = float(runner._il_baseline_entropy_coef)
        clip_param = float(runner._il_baseline_clip_param)

    if getattr(runner, "share_param", False):
        _apply_actor_train_hparams(
            runner.actor[0], lr=actor_lr, entropy_coef=entropy_coef, clip_param=clip_param
        )
    else:
        for agent_id in range(runner.num_agents):
            _apply_actor_train_hparams(
                runner.actor[agent_id],
                lr=actor_lr,
                entropy_coef=entropy_coef,
                clip_param=clip_param,
            )

    runner.critic.critic_lr = critic_lr
    _set_optimizer_lr(runner.critic.critic_optimizer, critic_lr)

    prev = bool(getattr(runner, "_il_warmup_hparams_active", False))
    if use_warmup != prev:
        runner._il_warmup_hparams_active = use_warmup
        phase = "warmup 专用" if use_warmup else "yaml 基线"
        print(
            f"[INFO] CenterYard 模仿学习超参 → {phase}："
            f" actor_lr={actor_lr:g} critic_lr={critic_lr:g} "
            f"entropy={entropy_coef:g} clip={clip_param:g}"
        )


def _imitation_demo_mix_ratio(runner) -> float:
    """走 demo 的 env 比例：warmup 阶段为 1；之后 ``decay_episodes`` 轮线性降至 0。"""
    if not getattr(runner, "_il_enabled", False):
        return 0.0
    episode = int(getattr(runner.logger, "episode", 1))
    warmup = int(runner._il_warmup_episodes)
    decay = int(getattr(runner, "_il_decay_episodes", 0))
    if episode <= warmup:
        return 1.0
    if decay <= 0:
        return 0.0
    if episode <= warmup + decay:
        return max(0.0, 1.0 - (episode - warmup) / float(decay))
    return 0.0


def _imitation_warmup_active(runner) -> bool:
    return _imitation_demo_mix_ratio(runner) > 0.0


def _sync_imitation_warmup_state(runner) -> None:
    env_u = _resolve_center_yard_unwrapped(runner.env)
    if env_u is None:
        return
    mix = _imitation_demo_mix_ratio(runner)
    if hasattr(env_u, "set_imitation_demo_mix_ratio"):
        env_u.set_imitation_demo_mix_ratio(mix)
    else:
        env_u.set_imitation_warmup_active(mix > 0.0)


def _collect_imitation_decision_index(runner, step: int) -> torch.Tensor:
    """预热 demo 的 per-env 决策索引，与 CenterYard ``_cooperation_skill_decision_index`` 一致。

    ``collect`` 在 ``env.step`` 之前执行；决策步上 env 先用当前 index 播放 demo，再 +1。
    异步 reset 后各 env index 独立归零，不可用全局 ``step // period``。
    """
    n_threads = int(runner.algo_args["train"]["n_rollout_threads"])
    env_u = _resolve_center_yard_unwrapped(runner.env)
    if env_u is not None and hasattr(env_u, "_cooperation_skill_decision_index"):
        idx = env_u._cooperation_skill_decision_index
        if isinstance(idx, torch.Tensor) and int(idx.shape[0]) == n_threads:
            return idx.to(device=runner.device, dtype=torch.long)
    period = max(1, int(getattr(runner, "_il_period_steps", 1)))
    return torch.full(
        (n_threads,),
        step // period,
        device=runner.device,
        dtype=torch.long,
    )


def _apply_imitation_demo_actions(
    runner,
    step: int,
    action_collector: list[torch.Tensor],
    action_log_prob_collector: list[torch.Tensor],
    obs_steps: list[torch.Tensor],
    rnn_steps: list[torch.Tensor],
    masks_steps: list[torch.Tensor],
    avail_steps: list,
    is_decision_env: torch.Tensor | None,
) -> None:
    mix = _imitation_demo_mix_ratio(runner)
    if mix <= 0.0 or runner._il_trajectory is None:
        return
    n_threads = int(runner.algo_args["train"]["n_rollout_threads"])
    from isaaclab_tasks.direct.go2_multi_agent.go2_center_yard_imitation import (
        imitation_env_use_demo_mask,
    )

    use_demo = imitation_env_use_demo_mask(n_threads, mix, runner.device)
    decision_idx = _collect_imitation_decision_index(runner, step)
    traj_kwargs = {}
    if getattr(runner._il_trajectory, "is_dual", False):
        traj_kwargs["env_use_mirror"] = runner._il_env_use_mirror
    demo_all = runner._il_trajectory.cooperation_skill_actions_for_decision(
        decision_idx, runner.device, **traj_kwargs
    )
    for agent_id in range(runner.num_agents):
        demo = demo_all[:, agent_id, :]
        policy = action_collector[agent_id]
        picked = torch.where(use_demo.unsqueeze(-1), demo, policy)
        if is_decision_env is not None:
            dec = is_decision_env.unsqueeze(-1)
            use_demo_dec = dec & use_demo.unsqueeze(-1)
            action_collector[agent_id] = torch.where(dec, picked, action_collector[agent_id])
            eval_log_prob, _, _ = runner.actor[agent_id].evaluate_actions(
                obs_steps[agent_id],
                rnn_steps[agent_id],
                demo,
                masks_steps[agent_id],
                avail_steps[agent_id],
                None,
            )
            action_log_prob_collector[agent_id] = torch.where(
                use_demo_dec,
                eval_log_prob,
                action_log_prob_collector[agent_id],
            )
        else:
            action_collector[agent_id] = picked


def _reset_action_std_boost_cfg(cfg) -> tuple[bool, int, float]:
    enabled = bool(
        getattr(cfg, "reset_action_std_boost_enabled", False)
        or getattr(cfg, "reset_action_noise_enabled", False)
    )
    n_decisions = int(
        getattr(
            cfg,
            "reset_action_std_boost_decisions",
            getattr(cfg, "reset_action_noise_decisions", 0),
        )
    )
    scale = float(
        getattr(
            cfg,
            "reset_action_std_scale",
            getattr(cfg, "reset_action_noise_std", 2.0),
        )
    )
    return enabled, max(0, n_decisions), max(1.0, float(scale))


def _resolve_reset_action_std_scale(
    runner,
    is_decision_env: torch.Tensor | None,
) -> torch.Tensor | None:
    """Per-env 策略 std 乘子；非 boost 槽位为 1.0。形状 ``(n_threads, 1)``。"""
    if is_decision_env is None:
        return None
    env_u = _resolve_center_yard_unwrapped(runner.env)
    if env_u is None:
        return None
    cfg = getattr(env_u, "cfg", None)
    if cfg is None:
        return None
    enabled, n_decisions, scale = _reset_action_std_boost_cfg(cfg)
    if not enabled or n_decisions <= 0 or scale <= 1.0:
        return None

    decisions_since = getattr(env_u, "_decisions_since_reset", None)
    if decisions_since is None:
        return None

    n_threads = int(runner.algo_args["train"]["n_rollout_threads"])
    out = torch.ones(n_threads, 1, device=runner.device, dtype=torch.float32)
    boost_env = is_decision_env & (decisions_since < n_decisions)

    if getattr(runner, "_il_enabled", False) and _imitation_demo_mix_ratio(runner) > 0.0:
        from isaaclab_tasks.direct.go2_multi_agent.go2_center_yard_imitation import (
            imitation_env_use_demo_mask,
        )

        use_demo = imitation_env_use_demo_mask(
            n_threads, _imitation_demo_mix_ratio(runner), runner.device
        )
        boost_env = boost_env & ~use_demo

    out[boost_env] = float(scale)
    if not bool(torch.any(boost_env).item()):
        return None
    return out


def _stochastic_policy_actor_features(stochastic_policy, obs, rnn_states, masks):
    from harl.utils.envs_tools import check

    obs = check(obs).to(**stochastic_policy.tpdv)
    rnn_states = check(rnn_states).to(**stochastic_policy.tpdv)
    masks = check(masks).to(**stochastic_policy.tpdv)
    features = stochastic_policy.base(obs)
    if stochastic_policy.use_naive_recurrent_policy or stochastic_policy.use_recurrent_policy:
        features, rnn_states = stochastic_policy.rnn(features, rnn_states, masks)
    return features, rnn_states


def _stochastic_policy_action_distribution(stochastic_policy, actor_features, available_actions):
    if available_actions is not None:
        from harl.utils.envs_tools import check

        available_actions = check(available_actions).to(**stochastic_policy.tpdv)
    return stochastic_policy.act.action_out(actor_features, available_actions)


def _broadcast_std_scale(std_scale: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    if std_scale.ndim == 1:
        std_scale = std_scale.unsqueeze(-1)
    while std_scale.ndim < std.ndim:
        std_scale = std_scale.unsqueeze(-1)
    return std * std_scale


def _mappo_get_actions_with_std_scale(
    actor_algo,
    obs,
    rnn_states,
    masks,
    available_actions,
    std_scale: torch.Tensor,
):
    features, rnn_states = _stochastic_policy_actor_features(actor_algo.actor, obs, rnn_states, masks)
    base_dist = _stochastic_policy_action_distribution(actor_algo.actor, features, available_actions)
    scaled_std = _broadcast_std_scale(std_scale, base_dist.stddev)
    dist = torch.distributions.Normal(base_dist.mean, scaled_std)
    actions = dist.sample()
    action_log_probs = dist.log_prob(actions)
    return actions, action_log_probs, rnn_states


def _mappo_evaluate_actions_with_std_scale(
    actor_algo,
    obs,
    rnn_states,
    action,
    masks,
    available_actions,
    active_masks,
    std_scale: torch.Tensor | None,
):
    if std_scale is None:
        return actor_algo.evaluate_actions(
            obs, rnn_states, action, masks, available_actions, active_masks
        )
    from harl.utils.envs_tools import check

    policy = actor_algo.actor
    obs = check(obs).to(**policy.tpdv)
    rnn_states = check(rnn_states).to(**policy.tpdv)
    action = check(action).to(**policy.tpdv)
    masks = check(masks).to(**policy.tpdv)
    std_scale = check(std_scale).to(**policy.tpdv)
    if available_actions is not None:
        available_actions = check(available_actions).to(**policy.tpdv)
    if active_masks is not None:
        active_masks = check(active_masks).to(**policy.tpdv)

    features, _ = _stochastic_policy_actor_features(policy, obs, rnn_states, masks)
    base_dist = _stochastic_policy_action_distribution(policy, features, available_actions)
    scaled_std = _broadcast_std_scale(std_scale, base_dist.stddev)
    dist = torch.distributions.Normal(base_dist.mean, scaled_std)
    action_log_probs = dist.log_prob(action)
    if active_masks is not None and actor_algo.use_policy_active_masks:
        dist_entropy = (dist.entropy().sum(-1) * active_masks.squeeze(-1)).sum() / active_masks.sum()
    else:
        dist_entropy = dist.entropy().sum(-1).mean()
    return action_log_probs, dist_entropy, dist


def _patch_mappo_reset_std_boost_train() -> None:
    from harl.algorithms.actors.mappo import MAPPO
    from harl.utils.envs_tools import check

    if getattr(MAPPO, "_isaaclab_reset_std_boost_patch_applied", False):
        return

    _orig_update = MAPPO.update

    def update(self, sample):
        action_std_scales_batch = None
        if len(sample) >= 9:
            action_std_scales_batch = sample[8]
            sample = sample[:8]

        (
            obs_batch,
            rnn_states_batch,
            actions_batch,
            masks_batch,
            active_masks_batch,
            old_action_log_probs_batch,
            adv_targ,
            available_actions_batch,
        ) = sample

        old_action_log_probs_batch = check(old_action_log_probs_batch).to(**self.tpdv)
        adv_targ = check(adv_targ).to(**self.tpdv)
        active_masks_batch = check(active_masks_batch).to(**self.tpdv)
        if action_std_scales_batch is not None:
            action_std_scales_batch = check(action_std_scales_batch).to(**self.tpdv)

        action_log_probs, dist_entropy, _ = _mappo_evaluate_actions_with_std_scale(
            self,
            obs_batch,
            rnn_states_batch,
            actions_batch,
            masks_batch,
            available_actions_batch,
            active_masks_batch,
            action_std_scales_batch,
        )

        imp_weights = getattr(torch, self.action_aggregation)(
            torch.exp(action_log_probs - old_action_log_probs_batch),
            dim=-1,
            keepdim=True,
        )

        surr1 = imp_weights * adv_targ
        surr2 = torch.clamp(imp_weights, 1.0 - self.clip_param, 1.0 + self.clip_param) * adv_targ

        if self.use_policy_active_masks:
            policy_action_loss = (
                -torch.sum(torch.min(surr1, surr2), dim=-1, keepdim=True) * active_masks_batch
            ).sum() / active_masks_batch.sum()
        else:
            policy_action_loss = -torch.sum(torch.min(surr1, surr2), dim=-1, keepdim=True).mean()

        policy_loss = policy_action_loss

        self.actor_optimizer.zero_grad()
        (policy_loss - dist_entropy * self.entropy_coef).backward()

        if self.use_max_grad_norm:
            import torch.nn as nn

            actor_grad_norm = nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        else:
            from harl.utils.models_tools import get_grad_norm

            actor_grad_norm = get_grad_norm(self.actor.parameters())

        self.actor_optimizer.step()

        return policy_loss, dist_entropy, actor_grad_norm, imp_weights

    def share_param_train(self, actor_buffer, advantages, num_agents, state_type):
        train_info = {}
        train_info["policy_loss"] = 0
        train_info["dist_entropy"] = 0
        train_info["actor_grad_norm"] = 0
        train_info["ratio"] = 0

        if state_type == "EP":
            advantages_ori_list = []
            advantages_copy_list = []
            for agent_id in range(num_agents):
                advantages_ori = advantages.clone()
                advantages_ori_list.append(advantages_ori)
                advantages_copy = advantages.clone()
                advantages_copy[actor_buffer[agent_id].active_masks[:-1] == 0.0] = torch.nan
                advantages_copy_list.append(advantages_copy)
            advantages_ori_tensor = torch.stack(advantages_ori_list)
            advantages_copy_tensor = torch.stack(advantages_copy_list)
            mean_advantages = torch.nanmean(advantages_copy_tensor)
            from harl.utils.models_tools import torch_nanstd

            std_advantages = torch_nanstd(advantages_copy_tensor)
            normalized_advantages = (advantages_ori_tensor - mean_advantages) / (
                std_advantages + 1e-5
            )
            advantages_list = [normalized_advantages[agent_id] for agent_id in range(num_agents)]
        elif state_type == "FP":
            advantages_list = [advantages[:, :, agent_id] for agent_id in range(num_agents)]
        else:
            raise NotImplementedError

        for _ in range(self.ppo_epoch):
            data_generators = []
            for agent_id in range(num_agents):
                if self.use_recurrent_policy:
                    data_generator = actor_buffer[agent_id].recurrent_generator_actor(
                        advantages_list[agent_id],
                        self.actor_num_mini_batch,
                        self.data_chunk_length,
                    )
                elif self.use_naive_recurrent_policy:
                    data_generator = actor_buffer[agent_id].naive_recurrent_generator_actor(
                        advantages_list[agent_id], self.actor_num_mini_batch
                    )
                else:
                    data_generator = actor_buffer[agent_id].feed_forward_generator_actor(
                        advantages_list[agent_id], self.actor_num_mini_batch
                    )
                data_generators.append(data_generator)

            for _ in range(self.actor_num_mini_batch):
                batches: list[list] = [[] for _ in range(9)]
                for generator in data_generators:
                    sample = next(generator)
                    for i in range(min(len(sample), 9)):
                        batches[i].append(sample[i])
                for i in range(7):
                    batches[i] = torch.concatenate(batches[i], axis=0)
                if batches[7] and batches[7][0] is None:
                    batches[7] = None
                else:
                    batches[7] = torch.concatenate(batches[7], axis=0)
                if batches[8]:
                    batches[8] = torch.concatenate(batches[8], axis=0)
                else:
                    batches[8] = None
                policy_loss, dist_entropy, actor_grad_norm, imp_weights = self.update(
                    tuple(batches[:8] + [batches[8]])
                )

                train_info["policy_loss"] += policy_loss.item()
                train_info["dist_entropy"] += dist_entropy.item()
                train_info["actor_grad_norm"] += actor_grad_norm
                train_info["ratio"] += imp_weights.mean()

        num_updates = self.ppo_epoch * self.actor_num_mini_batch
        for k in train_info.keys():
            train_info[k] /= num_updates
        return train_info

    MAPPO.update = update
    MAPPO.share_param_train = share_param_train
    MAPPO._isaaclab_reset_std_boost_patch_applied = True


def _sync_logger_warmup_best_model_exclusion(runner) -> None:
    """预热轮次：回报仍写入 TensorBoard，但 ``total_reward`` 不参与 best_model 评选。"""
    exclude = _imitation_warmup_active(runner)
    runner.logger._isaaclab_exclude_from_best_model = exclude
    if exclude:
        runner.logger.total_reward = float("-inf")


def _patch_runner_imitation_learning(runner_cls) -> None:
    if getattr(runner_cls, "_isaaclab_imitation_patch_applied", False):
        return

    _orig_run = runner_cls.run

    def run(self):
        if not getattr(self, "_il_state_initialized", False):
            _init_imitation_learning_state(self)
            _sync_imitation_warmup_train_hyperparams(self)
            self._il_state_initialized = True
        _orig_episode_init = self.logger.episode_init

        def episode_init(episode):
            _orig_episode_init(episode)
            _sync_imitation_warmup_state(self)
            _sync_imitation_warmup_train_hyperparams(self)
            _sync_logger_warmup_best_model_exclusion(self)
            if getattr(self, "_il_enabled", False):
                mix = _imitation_demo_mix_ratio(self)
                decay = int(getattr(self, "_il_decay_episodes", 0))
                if mix > 0.0 and episode == 1 and resolve_imitation_warmup_all_steps_actor_train(self.env):
                    print(
                        "[INFO] CenterYard 模仿 warmup：demo mix>0 时全部 env 步纳入 actor PPO"
                        "（hold 步仍执行 held 动作，buffer 用 evaluate_actions 重算 log_prob）。"
                    )
                if mix > 0.0 and decay > 0 and episode > int(self._il_warmup_episodes):
                    n_demo = int(round(mix * int(self.algo_args["train"]["n_rollout_threads"])))
                    print(
                        f"[INFO] CenterYard 模仿 demo env 比例={mix:.3f} "
                        f"({n_demo}/{int(self.algo_args['train']['n_rollout_threads'])} envs, "
                        f"decay {episode - int(self._il_warmup_episodes)}/{decay})"
                    )

        self.logger.episode_init = episode_init
        try:
            return _orig_run(self)
        finally:
            self.logger.episode_init = _orig_episode_init

    runner_cls.run = run
    runner_cls._isaaclab_imitation_patch_applied = True


def cooperation_skill_control_period_steps(step_dt: float, period_s: float) -> int:
    """Match ``go2_cooperation_skill.cooperation_skill_control_period_steps``."""
    return max(1, int(round(float(period_s) / float(step_dt))))


def resolve_cooperation_skill_hold_period(env) -> int:
    """Return hold period in env control steps; 0 disables runner-side hold logic."""
    try:
        unwrapped = env.unwrapped
        cfg = getattr(unwrapped, "cfg", None)
        period_s = getattr(cfg, "cooperation_skill_control_period_s", None)
        step_dt = getattr(unwrapped, "step_dt", None)
        if period_s is None or step_dt is None:
            return 0
        period = cooperation_skill_control_period_steps(float(step_dt), float(period_s))
        return period if period > 1 else 0
    except Exception:
        return 0


def resolve_cooperation_skill_midpoint_actor_train_enabled(env) -> bool:
    """Read ``cooperation_skill_midpoint_actor_train_enabled`` from CenterYard env cfg."""
    try:
        cur = env
        for _ in range(8):
            if cur is None:
                break
            cfg = getattr(cur, "cfg", None)
            if cfg is not None and hasattr(cfg, "cooperation_skill_midpoint_actor_train_enabled"):
                return bool(getattr(cfg, "cooperation_skill_midpoint_actor_train_enabled", False))
            nxt = getattr(cur, "env", None)
            if nxt is None:
                nxt = getattr(cur, "unwrapped", None)
            cur = nxt
    except Exception:
        pass
    return False


def resolve_door_cross_phase_actor_train_enabled(env) -> bool:
    """Read ``door_cross_lateral_phase_actor_train_enabled`` from CenterYard env cfg."""
    try:
        cur = env
        for _ in range(8):
            if cur is None:
                break
            cfg = getattr(cur, "cfg", None)
            if cfg is not None and hasattr(cfg, "door_cross_lateral_phase_actor_train_enabled"):
                return bool(getattr(cfg, "door_cross_lateral_phase_actor_train_enabled", False))
            nxt = getattr(cur, "env", None)
            if nxt is None:
                nxt = getattr(cur, "unwrapped", None)
            cur = nxt
    except Exception:
        pass
    return False


def _collect_door_cross_phase_env_mask(runner) -> torch.Tensor | None:
    """Per-env mask: True when any active team is in door-cross phase (same bounds as lateral reward)."""
    try:
        cur = runner.env
        for _ in range(12):
            if cur is None:
                break
            if hasattr(cur, "get_door_cross_phase_actor_train_env_mask"):
                mask = cur.get_door_cross_phase_actor_train_env_mask()
                n_threads = int(runner.algo_args["train"]["n_rollout_threads"])
                if int(mask.shape[0]) != n_threads:
                    return None
                return mask.to(device=runner.device, dtype=torch.bool)
            nxt = getattr(cur, "env", None)
            if nxt is None:
                nxt = getattr(cur, "unwrapped", None)
            cur = nxt
    except Exception:
        return None
    return None


def cooperation_skill_midpoint_step(period_steps: int) -> int:
    """Hold 周期内“中间步”的 counter 值（period=50 → 25）。"""
    return max(0, int(period_steps) // 2)


def resolve_imitation_warmup_all_steps_actor_train(env) -> bool:
    """Read ``imitation_warmup_all_steps_actor_train`` from CenterYard env cfg."""
    try:
        cur = env
        for _ in range(8):
            if cur is None:
                break
            cfg = getattr(cur, "cfg", None)
            if cfg is not None and hasattr(cfg, "imitation_warmup_all_steps_actor_train"):
                return bool(getattr(cfg, "imitation_warmup_all_steps_actor_train", True))
            nxt = getattr(cur, "env", None)
            if nxt is None:
                nxt = getattr(cur, "unwrapped", None)
            cur = nxt
    except Exception:
        pass
    return True


def cooperation_skill_actor_train_mask(
    counter: torch.Tensor,
    period_steps: int,
    *,
    midpoint_enabled: bool,
) -> torch.Tensor:
    """Actor PPO 参与步：决策步 counter==0；可选 midpoint counter==period//2。

    中间步 env 仍 hold 上一决策动作，buffer 存 (obs_mid, held_action, log_prob(obs_mid|held))。
    """
    is_decision = counter == 0
    if not midpoint_enabled or int(period_steps) < 2:
        return is_decision
    midpoint = cooperation_skill_midpoint_step(int(period_steps))
    if midpoint <= 0:
        return is_decision
    return is_decision | (counter == midpoint)


def cooperation_skill_actor_train_mask_for_collect(
    runner,
    counter: torch.Tensor,
    period_steps: int,
    *,
    midpoint_enabled: bool,
    door_phase_env: torch.Tensor | None = None,
) -> torch.Tensor:
    """模仿 warmup（demo mix>0）时全部 env 步纳入 actor PPO；否则决策步 ± 可选中间步。

    过门区域内（与侧移奖励同范围）可将该 env 的全部 hold 步纳入 actor PPO，控制频率仍为 1 Hz。
    """
    if (
        getattr(runner, "_il_enabled", False)
        and _imitation_warmup_active(runner)
        and resolve_imitation_warmup_all_steps_actor_train(runner.env)
    ):
        return torch.ones(int(counter.shape[0]), dtype=torch.bool, device=counter.device)
    base = cooperation_skill_actor_train_mask(
        counter,
        period_steps,
        midpoint_enabled=midpoint_enabled,
    )
    if door_phase_env is not None and bool(door_phase_env.any().item()):
        return base | door_phase_env
    return base


def advance_cooperation_skill_hold_counter(
    counter: torch.Tensor,
    period_steps: int,
    done_envs: torch.Tensor,
) -> torch.Tensor:
    """Per-env decision counter aligned with CenterYard ``_cooperation_skill_step_counter``."""
    counter = counter + 1
    if period_steps > 0:
        counter[counter >= period_steps] = 0
    counter[done_envs] = 0
    return counter


def _init_cooperation_skill_hold_state(runner) -> None:
    period = resolve_cooperation_skill_hold_period(runner.env)
    runner._cs_hold_enabled = period > 1
    runner._cs_hold_period_steps = period
    runner._cs_midpoint_actor_train_enabled = resolve_cooperation_skill_midpoint_actor_train_enabled(
        runner.env
    )
    runner._cs_door_phase_actor_train_enabled = resolve_door_cross_phase_actor_train_enabled(
        runner.env
    )
    if not runner._cs_hold_enabled:
        return
    n_threads = int(runner.algo_args["train"]["n_rollout_threads"])
    n_agents = int(runner.num_agents)
    act_dim = int(runner.actor_buffer[0].actions.shape[-1])
    runner._cs_hold_counter = torch.zeros(n_threads, dtype=torch.long, device=runner.device)
    runner._cs_held_actions = torch.zeros(n_threads, n_agents, act_dim, device=runner.device)
    if runner._cs_midpoint_actor_train_enabled:
        mid = cooperation_skill_midpoint_step(int(period))
        print(
            "[INFO] CenterYard actor 中间步训练："
            f" hold 周期 {int(period)} env 步，counter={mid} 纳入 PPO"
            "（env 仍仅在 counter=0 更新杆指令；中间步用 held action + 重算 log_prob）。"
        )
    if runner._cs_door_phase_actor_train_enabled:
        print(
            "[INFO] CenterYard 过门区域 actor 全 hold 步训练："
            " 判定范围与 door_cross_lateral 侧移奖励一致（x/y band）；控制频率仍为 1 Hz。"
        )


def _reset_cooperation_skill_hold_state(runner) -> None:
    if not getattr(runner, "_cs_hold_enabled", False):
        return
    runner._cs_hold_counter.zero_()
    runner._cs_held_actions.zero_()


def _collect_critic_values(runner, step: int):
    n_threads = runner.algo_args["train"]["n_rollout_threads"]
    if runner.state_type == "EP":
        value, rnn_state_critic = runner.critic.get_values(
            _critic_buf_tensor(runner.critic_buffer.share_obs[step], runner.device),
            _critic_buf_tensor(runner.critic_buffer.rnn_states_critic[step], runner.device),
            _critic_buf_tensor(runner.critic_buffer.masks[step], runner.device),
        )
        return value, rnn_state_critic
    if runner.state_type == "FP":
        value, rnn_state_critic = runner.critic.get_values(
            _fp_critic_batch(runner.critic_buffer.share_obs[step], runner.device),
            _fp_critic_batch(runner.critic_buffer.rnn_states_critic[step], runner.device),
            _fp_critic_batch(runner.critic_buffer.masks[step], runner.device),
        )
        return (
            _fp_unbatch(value, n_threads, runner.num_agents),
            _fp_unbatch(rnn_state_critic, n_threads, runner.num_agents),
        )
    raise NotImplementedError


def _patch_actor_buffer_decision_masks() -> None:
    from harl.common.buffers.on_policy_actor_buffer import OnPolicyActorBuffer

    if getattr(OnPolicyActorBuffer, "_isaaclab_decision_masks_patch_applied", False):
        return

    _orig_init = OnPolicyActorBuffer.__init__

    def __init__(self, args, obs_space, act_space, device="cuda:0"):
        _orig_init(self, args, obs_space, act_space, device)
        self.decision_masks = torch.ones_like(self.active_masks)
        self.action_std_scales = torch.ones_like(self.active_masks)

    def insert(
        self,
        obs,
        rnn_states,
        actions,
        action_log_probs,
        masks,
        active_masks=None,
        available_actions=None,
        decision_masks=None,
        action_std_scales=None,
    ):
        step_idx = self.step
        if decision_masks is not None:
            self.decision_masks[step_idx] = decision_masks.clone()
        if action_std_scales is not None:
            self.action_std_scales[step_idx] = action_std_scales.clone()
        obs_space = self.obs.shape[-1]
        self.obs[step_idx + 1] = obs[:, :obs_space].clone()
        self.rnn_states[step_idx + 1] = rnn_states.clone()
        act_space = self.actions.shape[-1]
        self.actions[step_idx] = actions[:, :act_space].clone()
        self.action_log_probs[step_idx] = action_log_probs[:, :act_space].clone()
        self.masks[step_idx + 1] = masks.clone()
        if active_masks is not None:
            self.active_masks[step_idx + 1] = active_masks.clone()
        if available_actions is not None:
            self.available_actions[step_idx + 1] = available_actions.clone()
        self.step = (self.step + 1) % self.episode_length

    def after_update(self):
        self.obs[0] = self.obs[-1].clone()
        self.rnn_states[0] = self.rnn_states[-1].clone()
        self.masks[0] = self.masks[-1].clone()
        self.active_masks[0] = self.active_masks[-1].clone()
        self.decision_masks[0] = self.decision_masks[-1].clone()
        self.action_std_scales[0] = self.action_std_scales[-1].clone()
        if self.available_actions is not None:
            self.available_actions[0] = self.available_actions[-1].clone()

    def feed_forward_generator_actor(
        self, advantages, actor_num_mini_batch=None, mini_batch_size=None
    ):
        episode_length, n_rollout_threads = self.actions.shape[0:2]
        batch_size = n_rollout_threads * episode_length
        if mini_batch_size is None:
            assert batch_size >= actor_num_mini_batch, (
                f"The number of processes ({n_rollout_threads}) "
                f"* the number of steps ({episode_length}) = {n_rollout_threads * episode_length}"
                f" is required to be greater than or equal to the number of actor mini batches ({actor_num_mini_batch})."
            )
            mini_batch_size = batch_size // actor_num_mini_batch

        rand = torch.randperm(batch_size).numpy()
        sampler = [
            rand[i * mini_batch_size : (i + 1) * mini_batch_size]
            for i in range(actor_num_mini_batch)
        ]

        obs = self.obs[:-1].reshape(-1, *self.obs.shape[2:])
        rnn_states = self.rnn_states[:-1].reshape(-1, *self.rnn_states.shape[2:])
        actions = self.actions.reshape(-1, self.actions.shape[-1])
        if self.available_actions is not None:
            available_actions = self.available_actions[:-1].reshape(
                -1, self.available_actions.shape[-1]
            )
        masks = self.masks[:-1].reshape(-1, 1)
        active_masks = self.active_masks[:-1].reshape(-1, 1)
        policy_active_masks = active_masks * self.decision_masks[:-1].reshape(-1, 1)
        action_log_probs = self.action_log_probs.reshape(-1, self.action_log_probs.shape[-1])
        action_std_scales = self.action_std_scales.reshape(-1, 1)
        if self.factor is not None:
            factor = self.factor.reshape(-1, self.factor.shape[-1])
        advantages = advantages.reshape(-1, 1)

        for indices in sampler:
            obs_batch = obs[indices]
            rnn_states_batch = rnn_states[indices]
            actions_batch = actions[indices]
            if self.available_actions is not None:
                available_actions_batch = available_actions[indices]
            else:
                available_actions_batch = None
            masks_batch = masks[indices]
            active_masks_batch = policy_active_masks[indices]
            old_action_log_probs_batch = action_log_probs[indices]
            action_std_scales_batch = action_std_scales[indices]
            adv_targ = advantages[indices]

            if self.factor is None:
                yield (
                    obs_batch,
                    rnn_states_batch,
                    actions_batch,
                    masks_batch,
                    active_masks_batch,
                    old_action_log_probs_batch,
                    adv_targ,
                    available_actions_batch,
                    action_std_scales_batch,
                )
            else:
                factor_batch = factor[indices]
                yield (
                    obs_batch,
                    rnn_states_batch,
                    actions_batch,
                    masks_batch,
                    active_masks_batch,
                    old_action_log_probs_batch,
                    adv_targ,
                    available_actions_batch,
                    factor_batch,
                    action_std_scales_batch,
                )

    OnPolicyActorBuffer.__init__ = __init__
    OnPolicyActorBuffer.insert = insert
    OnPolicyActorBuffer.after_update = after_update
    OnPolicyActorBuffer.feed_forward_generator_actor = feed_forward_generator_actor
    OnPolicyActorBuffer._isaaclab_decision_masks_patch_applied = True


def _patch_runner_collect_compute_insert(runner_cls) -> None:
    if getattr(runner_cls, "_isaaclab_collect_compute_patch_applied", False):
        return

    def collect(self, step):
        if not getattr(self, "_cs_hold_initialized", False):
            _init_cooperation_skill_hold_state(self)
            self._cs_hold_initialized = True
        if not getattr(self, "_il_state_initialized", False):
            _init_imitation_learning_state(self)
            _sync_imitation_warmup_train_hyperparams(self)
            self._il_state_initialized = True
        _sync_imitation_warmup_state(self)

        with torch.inference_mode():
            is_decision_env = None
            is_actor_train_env = None
            if getattr(self, "_cs_hold_enabled", False):
                is_decision_env = self._cs_hold_counter == 0
                door_phase_env = None
                if getattr(self, "_cs_door_phase_actor_train_enabled", False):
                    door_phase_env = _collect_door_cross_phase_env_mask(self)
                is_actor_train_env = cooperation_skill_actor_train_mask_for_collect(
                    self,
                    self._cs_hold_counter,
                    int(self._cs_hold_period_steps),
                    midpoint_enabled=bool(
                        getattr(self, "_cs_midpoint_actor_train_enabled", False)
                    ),
                    door_phase_env=door_phase_env,
                )

            std_scale_env = _resolve_reset_action_std_scale(self, is_decision_env)

            action_collector = []
            action_log_prob_collector = []
            rnn_state_collector = []
            obs_steps = []
            rnn_steps = []
            masks_steps = []
            avail_steps = []
            for agent_id in range(self.num_agents):
                obs_step = self.actor_buffer[agent_id].obs[step]
                rnn_step = self.actor_buffer[agent_id].rnn_states[step]
                masks_step = self.actor_buffer[agent_id].masks[step]
                avail = (
                    self.actor_buffer[agent_id].available_actions[step]
                    if self.actor_buffer[agent_id].available_actions is not None
                    else None
                )
                obs_steps.append(obs_step)
                rnn_steps.append(rnn_step)
                masks_steps.append(masks_step)
                avail_steps.append(avail)
                if std_scale_env is not None:
                    action, action_log_prob, rnn_state = _mappo_get_actions_with_std_scale(
                        self.actor[agent_id],
                        obs_step,
                        rnn_step,
                        masks_step,
                        avail,
                        std_scale_env,
                    )
                else:
                    action, action_log_prob, rnn_state = self.actor[agent_id].get_actions(
                        obs_step, rnn_step, masks_step, avail
                    )

                action_collector.append(action)
                action_log_prob_collector.append(action_log_prob)
                rnn_state_collector.append(rnn_state)

            _apply_imitation_demo_actions(
                self,
                step,
                action_collector,
                action_log_prob_collector,
                obs_steps,
                rnn_steps,
                masks_steps,
                avail_steps,
                is_decision_env,
            )

            for agent_id in range(self.num_agents):
                action = action_collector[agent_id]
                action_log_prob = action_log_prob_collector[agent_id]
                obs_step = obs_steps[agent_id]
                rnn_step = rnn_steps[agent_id]
                masks_step = masks_steps[agent_id]
                avail = avail_steps[agent_id]

                if is_decision_env is not None:
                    held = self._cs_held_actions[:, agent_id]
                    dec = is_decision_env.unsqueeze(-1)
                    action = torch.where(dec, action, held)
                    eval_log_prob, _, _ = self.actor[agent_id].evaluate_actions(
                        obs_step, rnn_step, held, masks_step, avail, None
                    )
                    action_log_prob = torch.where(dec, action_log_prob, eval_log_prob)
                    self._cs_held_actions[:, agent_id] = torch.where(dec, action, held)

                action_collector[agent_id] = action
                action_log_prob_collector[agent_id] = action_log_prob

            if self.is_heter_action_space:
                for i in range(len(action_collector)):
                    pad_diff = self.max_action_space - action_collector[i].shape[1]
                    if pad_diff > 0:
                        action_collector[i] = torch.nn.functional.pad(
                            action_collector[i], pad=(0, pad_diff), mode="constant", value=0
                        )
                        action_log_prob_collector[i] = torch.nn.functional.pad(
                            action_log_prob_collector[i], pad=(0, pad_diff), mode="constant", value=0
                        )

            actions = torch.stack(action_collector).permute(1, 0, 2).contiguous()
            action_log_probs = torch.stack(action_log_prob_collector).permute(1, 0, 2).contiguous()
            rnn_states = torch.stack(rnn_state_collector).permute(1, 0, 2, 3).contiguous()
            values, rnn_states_critic = _collect_critic_values(self, step)

            if is_actor_train_env is not None:
                self._cs_last_actor_train_mask = is_actor_train_env.float().view(-1, 1, 1)
            elif is_decision_env is not None:
                self._cs_last_actor_train_mask = is_decision_env.float().view(-1, 1, 1)
            if std_scale_env is not None:
                self._cs_last_action_std_scale = std_scale_env.clone()
            else:
                n_threads = int(self.algo_args["train"]["n_rollout_threads"])
                self._cs_last_action_std_scale = torch.ones(
                    n_threads, 1, device=self.device, dtype=torch.float32
                )

        return values, actions, action_log_probs, rnn_states, rnn_states_critic

    def compute(self):
        with torch.inference_mode():
            n_threads = self.algo_args["train"]["n_rollout_threads"]
            if self.state_type == "EP":
                next_value, _ = self.critic.get_values(
                    _critic_buf_tensor(self.critic_buffer.share_obs[-1], self.device),
                    _critic_buf_tensor(self.critic_buffer.rnn_states_critic[-1], self.device),
                    _critic_buf_tensor(self.critic_buffer.masks[-1], self.device),
                )
                value_normalizer = self.value_normalizer
            elif self.state_type == "FP":
                next_value, _ = self.critic.get_values(
                    _fp_critic_batch(self.critic_buffer.share_obs[-1], self.device),
                    _fp_critic_batch(self.critic_buffer.rnn_states_critic[-1], self.device),
                    _fp_critic_batch(self.critic_buffer.masks[-1], self.device),
                )
                next_value = _fp_unbatch(next_value, n_threads, self.num_agents)
                next_value = _to_numpy_float(next_value)
                value_normalizer = (
                    _ValueNormNumpyBridge(self.value_normalizer)
                    if self.value_normalizer is not None
                    else None
                )
            else:
                raise NotImplementedError
            self.critic_buffer.compute_returns(next_value, value_normalizer)

    _orig_insert = runner_cls.insert

    def insert(self, data):
        _orig_insert(self, data)
        if not getattr(self, "_cs_hold_enabled", False):
            return

        actor_train_masks = self._cs_last_actor_train_mask.expand(-1, self.num_agents, 1).clone()
        action_std_scales = self._cs_last_action_std_scale.clone()
        for agent_id in range(self.num_agents):
            buf = self.actor_buffer[agent_id]
            step_idx = (buf.step - 1) % buf.episode_length
            buf.decision_masks[step_idx] = actor_train_masks[:, agent_id].clone()
            buf.action_std_scales[step_idx] = action_std_scales.clone()

        dones = data[3]
        if isinstance(dones, torch.Tensor):
            dones_env = torch.all(dones, axis=1)
            if dones_env.device != self.device:
                dones_env = dones_env.to(device=self.device)
        else:
            dones_env = torch.all(torch.as_tensor(dones, dtype=torch.bool), axis=1).to(self.device)
        self._cs_hold_counter = advance_cooperation_skill_hold_counter(
            self._cs_hold_counter,
            int(self._cs_hold_period_steps),
            dones_env,
        )

    runner_cls.collect = collect
    runner_cls.compute = compute
    runner_cls.insert = insert
    runner_cls._isaaclab_collect_compute_patch_applied = True


def apply_isaac_lab_env_patch() -> None:
    from harl.common.buffers.on_policy_critic_buffer_fp import OnPolicyCriticBufferFP
    from harl.envs.isaaclab.Isaac_lab_env import IsaacLabEnv
    from harl.runners.on_policy_base_runner import OnPolicyBaseRunner
    from harl.runners.on_policy_ma_runner import OnPolicyMARunner

    if getattr(IsaacLabEnv, "_isaaclab_env_patch_applied", False):
        return

    _patch_critic_buffer_insert(OnPolicyCriticBufferFP)
    _patch_ma_runner_train(OnPolicyMARunner)
    _patch_actor_buffer_decision_masks()
    _patch_mappo_reset_std_boost_train()
    _patch_runner_collect_compute_insert(OnPolicyBaseRunner)
    _patch_runner_imitation_learning(OnPolicyBaseRunner)

    _orig_step = IsaacLabEnv.step

    def step(self, actions: torch.Tensor):
        obs, share_obs, rewards, dones, _infos, available_actions = _orig_step(self, actions)
        if isinstance(dones, torch.Tensor):
            dones = dones.detach().cpu()
        else:
            dones = torch.as_tensor(dones, dtype=torch.bool)
        infos = _empty_agent_infos(self.n_envs, self.n_agents)
        return obs, share_obs, rewards, dones, infos, available_actions

    def warmup(self):
        obs, share_obs, available_actions = self.env.reset()
        for agent_id, (_, agent_observation) in enumerate(obs.items()):
            self.actor_buffer[agent_id].obs[0] = _to_device_float(agent_observation, self.device)
            if self.actor_buffer[agent_id].available_actions is not None:
                if available_actions is not None:
                    av = _to_device_float(available_actions[:, agent_id], self.device)
                    self.actor_buffer[agent_id].available_actions[0] = av
        if self.state_type == "EP":
            self.critic_buffer.share_obs[0] = _to_device_float(share_obs[:, 0], self.device)
        elif self.state_type == "FP":
            self.critic_buffer.share_obs[0] = _to_numpy_float(share_obs)
        _reset_cooperation_skill_hold_state(self)

    IsaacLabEnv.step = step
    OnPolicyBaseRunner.warmup = warmup
    IsaacLabEnv._isaaclab_env_patch_applied = True
    print(
        "[IsaacLab-HARL] isaac_lab_env_patch applied: "
        "GPU torch buffers, FP collect/compute, infos=n_agents, "
        "cooperation_skill held-action + decision/midpoint/door-phase-all-hold-steps actor loss (CenterYard), "
        "imitation warmup overrides low-level bar commands, "
        "reset std-boost on first N decision steps (policy distribution)"
    )
