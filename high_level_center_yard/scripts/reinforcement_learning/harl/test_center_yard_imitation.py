#!/usr/bin/env python3
"""Unit tests for CenterYard imitation trajectory helpers."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

import importlib.util
import types

_REPO_ROOT = Path(__file__).resolve().parents[3]
_GO2_MA = _REPO_ROOT / "source" / "isaaclab_tasks" / "isaaclab_tasks" / "direct" / "go2_multi_agent"


def _load_go2_module(module_name: str, filename: str):
    for pkg in ("isaaclab_tasks", "isaaclab_tasks.direct", "isaaclab_tasks.direct.go2_multi_agent"):
        if pkg not in sys.modules:
            sys.modules[pkg] = types.ModuleType(pkg)
    path = _GO2_MA / filename
    full_name = f"isaaclab_tasks.direct.go2_multi_agent.{module_name}"
    spec = importlib.util.spec_from_file_location(full_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_center_yard_training_cfg = _load_go2_module("center_yard_training_cfg", "center_yard_training_cfg.py")
_go2_cooperation_skill = _load_go2_module("go2_cooperation_skill", "go2_cooperation_skill.py")
_go2_center_yard_imitation = _load_go2_module("go2_center_yard_imitation", "go2_center_yard_imitation.py")

CenterYardImitationTrajectory = _go2_center_yard_imitation.CenterYardImitationTrajectory
CenterYardDualImitationTrajectory = _go2_center_yard_imitation.CenterYardDualImitationTrajectory
default_bar_commands = _go2_center_yard_imitation.default_bar_commands
default_cooperation_skill_actions = _go2_center_yard_imitation.default_cooperation_skill_actions
mirror_cooperation_skill_action = _go2_center_yard_imitation.mirror_cooperation_skill_action
mirror_bar_commands = _go2_center_yard_imitation.mirror_bar_commands
mirror_swap_two_team_trajectory = _go2_center_yard_imitation.mirror_swap_two_team_trajectory
imitation_env_use_mirror_mask = _go2_center_yard_imitation.imitation_env_use_mirror_mask
imitation_env_use_demo_mask = _go2_center_yard_imitation.imitation_env_use_demo_mask
CENTER_YARD_HARL_EPISODE_LENGTH = _center_yard_training_cfg.CENTER_YARD_HARL_EPISODE_LENGTH
center_yard_cooperation_skill_period_steps = (
    _center_yard_training_cfg.center_yard_cooperation_skill_period_steps
)


def test_default_trajectory_shapes():
    period = center_yard_cooperation_skill_period_steps()
    num_decisions = CENTER_YARD_HARL_EPISODE_LENGTH // period
    traj = CenterYardImitationTrajectory.from_cfg(num_teams=4, num_decisions=num_decisions)
    assert traj.num_decisions == num_decisions
    idx = torch.tensor([0, 1, num_decisions, num_decisions + 5])
    cmds = traj.bar_commands_for_decision(idx, torch.zeros(4), torch.device("cpu"))
    assert cmds.shape == (4, 4, 4)
    assert torch.all(cmds[..., 0] == 0.0)
    assert torch.all(cmds[..., 1] == 0.0)
    assert torch.all(cmds[..., 2] == 0.5)
    acts = traj.cooperation_skill_actions_for_decision(idx, torch.device("cpu"))
    assert acts.shape == (4, 4, 3)
    assert torch.allclose(acts[..., 0], torch.tensor(0.0))
    assert torch.allclose(acts[..., 1], torch.tensor(1.0))


def test_scalar_decision_index_shape():
    traj = CenterYardImitationTrajectory.from_cfg(num_teams=2, num_decisions=5)
    idx = torch.tensor(0)
    cmds = traj.bar_commands_for_decision(idx, torch.tensor([0.0]), torch.device("cpu"))
    assert cmds.shape == (1, 2, 4)
    acts = traj.cooperation_skill_actions_for_decision(idx, torch.device("cpu"))
    assert acts.shape == (1, 2, 3)


def test_load_npz_roundtrip():
    period = center_yard_cooperation_skill_period_steps()
    num_decisions = 5
    cmds = default_bar_commands(num_decisions, 2, v_along=0.25)
    acts = default_cooperation_skill_actions(num_decisions, 2, action=(0.0, 0.5, 0.0))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "demo.npz"
        np.savez(path, commands=cmds, cooperation_skill_actions=acts, num_teams=2)
        traj = CenterYardImitationTrajectory.from_cfg(
            num_teams=2,
            num_decisions=num_decisions,
            trajectory_path=str(path),
        )
        out = traj.bar_commands_for_decision(torch.tensor([0]), torch.tensor([0.1]), torch.device("cpu"))
        assert out.shape == (1, 2, 4)
        assert abs(float(out[0, 0, 2].item()) - 0.25) < 1e-6
        assert abs(float(out[0, 0, 3].item()) - (0.38 + 0.1)) < 1e-6


def test_patch_helpers_import():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from isaac_lab_env_patch import (  # noqa: E402
        _imitation_demo_mix_ratio,
        _imitation_warmup_active,
        _init_imitation_learning_state,
    )

    class _Logger:
        episode = 3

    class _Cfg:
        imitation_learning_enabled = True
        imitation_learning_warmup_episodes = 20
        imitation_learning_decay_episodes = 0

    class _EnvU:
        cfg = _Cfg()
        _imitation_trajectory = object()

        def set_imitation_demo_mix_ratio(self, mix_ratio: float) -> None:
            self.mix_ratio = mix_ratio

        def set_imitation_warmup_active(self, active: bool) -> None:
            self.active = active

    class _Env:
        env = _EnvU()

    class _Runner:
        env = _Env()
        logger = _Logger()

    runner = _Runner()
    _init_imitation_learning_state(runner)
    assert runner._il_enabled is True
    assert _imitation_warmup_active(runner) is True
    assert _imitation_demo_mix_ratio(runner) == 1.0
    runner.logger.episode = 21
    assert _imitation_warmup_active(runner) is False
    assert _imitation_demo_mix_ratio(runner) == 0.0


def test_imitation_env_use_demo_mask():
    mask = imitation_env_use_demo_mask(128, 1.0, torch.device("cpu"))
    assert mask.sum().item() == 128
    mask = imitation_env_use_demo_mask(128, 0.0, torch.device("cpu"))
    assert mask.sum().item() == 0
    mask = imitation_env_use_demo_mask(128, 0.5, torch.device("cpu"))
    assert mask.sum().item() == 64
    assert mask[:64].all() and not mask[64:].any()
    mask = imitation_env_use_demo_mask(10, 0.3, torch.device("cpu"))
    assert mask.sum().item() == 3


def test_imitation_demo_mix_ratio_decay():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from isaac_lab_env_patch import _imitation_demo_mix_ratio, _init_imitation_learning_state  # noqa: E402

    class _Logger:
        episode = 1

    class _Cfg:
        imitation_learning_enabled = True
        imitation_learning_warmup_episodes = 10
        imitation_learning_decay_episodes = 4

    class _EnvU:
        cfg = _Cfg()
        _imitation_trajectory = object()

        def set_imitation_demo_mix_ratio(self, mix_ratio: float) -> None:
            self.mix_ratio = mix_ratio

        def set_imitation_warmup_active(self, active: bool) -> None:
            self.active = active

    class _Env:
        env = _EnvU()

    class _Runner:
        env = _Env()
        logger = _Logger()

    runner = _Runner()
    _init_imitation_learning_state(runner)
    cases = {
        1: 1.0,
        10: 1.0,
        11: 0.75,
        12: 0.5,
        13: 0.25,
        14: 0.0,
        15: 0.0,
    }
    for ep, expected in cases.items():
        runner.logger.episode = ep
        got = _imitation_demo_mix_ratio(runner)
        assert abs(got - expected) < 1e-9, f"episode {ep}: got {got}, expected {expected}"


def test_collect_imitation_decision_index_per_env():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from isaac_lab_env_patch import _collect_imitation_decision_index  # noqa: E402

    class _EnvU:
        _imitation_trajectory = object()
        _cooperation_skill_decision_index = torch.tensor([0, 5, 2], dtype=torch.long)

        def set_imitation_warmup_active(self, active: bool) -> None:
            pass

    class _Env:
        env = _EnvU()

    class _Runner:
        env = _Env()
        device = torch.device("cpu")
        algo_args = {"train": {"n_rollout_threads": 3}}
        _il_period_steps = 50

    runner = _Runner()
    idx = _collect_imitation_decision_index(runner, step=100)
    assert idx.tolist() == [0, 5, 2]


def test_warmup_excluded_from_best_model():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from isaac_lab_env_patch import (  # noqa: E402
        _init_imitation_learning_state,
        _sync_logger_warmup_best_model_exclusion,
    )

    class _Logger:
        episode = 5
        total_reward = 999.0

    class _Cfg:
        imitation_learning_enabled = True
        imitation_learning_warmup_episodes = 20
        imitation_learning_decay_episodes = 0

    class _EnvU:
        cfg = _Cfg()
        _imitation_trajectory = object()

        def set_imitation_demo_mix_ratio(self, mix_ratio: float) -> None:
            self.mix_ratio = mix_ratio

        def set_imitation_warmup_active(self, active: bool) -> None:
            self.active = active

    class _Env:
        env = _EnvU()

    class _Runner:
        env = _Env()
        logger = _Logger()

    runner = _Runner()
    _init_imitation_learning_state(runner)
    _sync_logger_warmup_best_model_exclusion(runner)
    assert runner.logger._isaaclab_exclude_from_best_model is True
    assert runner.logger.total_reward == float("-inf")

    runner.logger.episode = 21
    _sync_logger_warmup_best_model_exclusion(runner)
    assert runner.logger._isaaclab_exclude_from_best_model is False


def test_imitation_warmup_train_hyperparams():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from isaac_lab_env_patch import (  # noqa: E402
        _init_imitation_learning_state,
        _sync_imitation_warmup_train_hyperparams,
    )

    class _Actor:
        def __init__(self, lr: float, entropy: float, clip: float):
            self.lr = lr
            self.entropy_coef = entropy
            self.clip_param = clip
            self.actor_optimizer = torch.optim.Adam([torch.zeros(1, requires_grad=True)], lr=lr)

    class _Critic:
        def __init__(self, lr: float):
            self.critic_lr = lr
            self.critic_optimizer = torch.optim.Adam([torch.zeros(1, requires_grad=True)], lr=lr)

    class _Logger:
        episode = 5

    class _Cfg:
        imitation_learning_enabled = True
        imitation_learning_warmup_episodes = 10
        imitation_learning_decay_episodes = 4
        imitation_warmup_tune_enabled = True
        imitation_warmup_actor_lr = 3e-4
        imitation_warmup_critic_lr = 3e-4
        imitation_warmup_entropy_coef = 0.005
        imitation_warmup_clip_param = 0.3

    class _EnvU:
        cfg = _Cfg()
        _imitation_trajectory = object()

        def set_imitation_demo_mix_ratio(self, mix_ratio: float) -> None:
            self.mix_ratio = mix_ratio

        def set_imitation_warmup_active(self, active: bool) -> None:
            self.active = active

    class _Env:
        env = _EnvU()

    class _Runner:
        env = _Env()
        logger = _Logger()
        share_param = True
        num_agents = 4
        algo_args = {
            "model": {"lr": 1e-4, "critic_lr": 1e-4},
            "algo": {"entropy_coef": 0.02, "clip_param": 0.2},
        }

    runner = _Runner()
    runner.actor = [_Actor(1e-4, 0.02, 0.2)]
    runner.critic = _Critic(1e-4)
    _init_imitation_learning_state(runner)

    _sync_imitation_warmup_train_hyperparams(runner)
    assert runner.actor[0].lr == 3e-4
    assert runner.actor[0].entropy_coef == 0.005
    assert runner.actor[0].clip_param == 0.3
    assert runner.actor[0].actor_optimizer.param_groups[0]["lr"] == 3e-4
    assert runner.critic.critic_lr == 3e-4
    assert runner.critic.critic_optimizer.param_groups[0]["lr"] == 3e-4

    runner.logger.episode = 11
    _sync_imitation_warmup_train_hyperparams(runner)
    assert runner.actor[0].lr == 1e-4
    assert runner.actor[0].entropy_coef == 0.02
    assert runner.actor[0].clip_param == 0.2
    assert runner.critic.critic_lr == 1e-4


def test_reset_action_std_boost_scale():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from isaac_lab_env_patch import _resolve_reset_action_std_scale  # noqa: E402

    class _Cfg:
        reset_action_std_boost_enabled = True
        reset_action_std_boost_decisions = 2
        reset_action_std_scale = 2.0

    class _EnvU:
        cfg = _Cfg()
        _decisions_since_reset = torch.tensor([0, 1, 2, 0], dtype=torch.long)
        _imitation_trajectory = object()

        def set_imitation_demo_mix_ratio(self, mix_ratio: float) -> None:
            pass

        def set_imitation_warmup_active(self, active: bool) -> None:
            pass

    class _Env:
        env = _EnvU()

    class _Runner:
        env = _Env()
        device = torch.device("cpu")
        _il_enabled = False
        algo_args = {"train": {"n_rollout_threads": 4}}

    runner = _Runner()
    is_decision = torch.tensor([True, True, True, False])
    scale = _resolve_reset_action_std_scale(runner, is_decision)
    assert scale is not None
    assert scale[0, 0].item() == 2.0
    assert scale[1, 0].item() == 2.0
    assert scale[2, 0].item() == 1.0
    assert scale[3, 0].item() == 1.0


def test_mappo_scaled_log_prob_matches_sample():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from isaac_lab_env_patch import (  # noqa: E402
        _mappo_evaluate_actions_with_std_scale,
        _mappo_get_actions_with_std_scale,
    )
    from harl.models.policy_models.stochastic_policy import StochasticPolicy  # noqa: E402
    from gymnasium.spaces import Box

    args = {
        "hidden_sizes": [32, 32],
        "activation_func": "relu",
        "use_feature_normalization": False,
        "initialization_method": "orthogonal_",
        "gain": 0.01,
        "use_naive_recurrent_policy": False,
        "use_recurrent_policy": False,
        "recurrent_n": 1,
        "std_x_coef": 1.0,
        "std_y_coef": 0.75,
        "use_policy_active_masks": True,
    }
    obs_space = Box(low=-1.0, high=1.0, shape=(8,), dtype=np.float32)
    act_space = Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
    device = torch.device("cpu")

    class _ActorAlgo:
        def __init__(self):
            self.actor = StochasticPolicy(args, obs_space, act_space, device)
            self.use_policy_active_masks = True
            self.tpdv = dict(dtype=torch.float32, device=device)

        def evaluate_actions(self, *a, **k):
            return _mappo_evaluate_actions_with_std_scale(self, *a, **k)

    algo = _ActorAlgo()
    obs = torch.randn(4, 8)
    rnn = torch.zeros(4, 1, 32)
    masks = torch.ones(4, 1)
    std_scale = torch.tensor([[2.0], [2.0], [1.0], [1.0]])
    torch.manual_seed(0)
    actions, log_probs, _ = _mappo_get_actions_with_std_scale(algo, obs, rnn, masks, None, std_scale)
    eval_log_probs, _, _ = _mappo_evaluate_actions_with_std_scale(
        algo, obs, rnn, actions, masks, None, None, std_scale
    )
    assert torch.allclose(log_probs, eval_log_probs, rtol=1e-5, atol=1e-5)


def test_mirror_cooperation_skill_action():
    """Lateral and yaw flip sign; forward unchanged."""
    orig = np.array([0.0, -1.0, 0.5], dtype=np.float32)
    mirrored = mirror_cooperation_skill_action(orig)
    np.testing.assert_allclose(mirrored, [0.0, 1.0, -0.5])
    np.testing.assert_allclose(mirror_cooperation_skill_action(mirrored), orig)


def test_mirror_swap_two_team_trajectory():
    """Swap teams then mirror: team0 gets mirrored old team1."""
    cmds = np.zeros((2, 2, 4), dtype=np.float32)
    acts = np.array(
        [
            [[0.0, 1.0, 0.0], [0.75, 0.0, 0.0]],
            [[0.75, 0.0, 0.0], [0.0, -1.0, 0.0]],
        ],
        dtype=np.float32,
    )
    new_cmds, new_acts = mirror_swap_two_team_trajectory(cmds, acts)
    np.testing.assert_allclose(new_acts[0, 0], [0.75, 0.0, 0.0])
    np.testing.assert_allclose(new_acts[0, 1], [0.0, -1.0, 0.0])
    np.testing.assert_allclose(new_acts[1, 0], [0.0, 1.0, 0.0])
    np.testing.assert_allclose(new_acts[1, 1], [0.75, 0.0, 0.0])


def test_dual_trajectory_even_odd_per_env():
    num_decisions = 4
    primary_cmds = default_bar_commands(num_decisions, 2, v_along=0.5)
    mirror_cmds = default_bar_commands(num_decisions, 2, v_along=-0.25)
    primary_acts = default_cooperation_skill_actions(num_decisions, 2, action=(0.0, 1.0, 0.0))
    mirror_acts = default_cooperation_skill_actions(num_decisions, 2, action=(0.0, -1.0, 0.0))
    dual = CenterYardDualImitationTrajectory(
        CenterYardImitationTrajectory(primary_cmds, primary_acts, 2),
        CenterYardImitationTrajectory(mirror_cmds, mirror_acts, 2),
    )
    idx = torch.tensor([0, 0, 1, 1])
    mask = imitation_env_use_mirror_mask(4, device=torch.device("cpu"), mode="even_odd")
    assert mask.tolist() == [False, True, False, True]
    acts = dual.cooperation_skill_actions_for_decision(idx, torch.device("cpu"), env_use_mirror=mask)
    np.testing.assert_allclose(acts[0, 0, 1], 1.0)
    np.testing.assert_allclose(acts[1, 0, 1], -1.0)
    cmds = dual.bar_commands_for_decision(
        idx,
        torch.zeros(4),
        torch.device("cpu"),
        env_use_mirror=mask,
    )
    np.testing.assert_allclose(cmds[0, 0, 2], 0.5)
    np.testing.assert_allclose(cmds[1, 0, 2], -0.25)


def test_from_cfg_dual_with_mirror_path():
    period = center_yard_cooperation_skill_period_steps()
    num_decisions = 5
    cmds_a = default_bar_commands(num_decisions, 2, v_along=0.4)
    acts_a = default_cooperation_skill_actions(num_decisions, 2, action=(0.0, 1.0, 0.0))
    cmds_b = default_bar_commands(num_decisions, 2, v_along=0.2)
    acts_b = default_cooperation_skill_actions(num_decisions, 2, action=(0.0, -1.0, 0.0))
    with tempfile.TemporaryDirectory() as tmp:
        primary_path = Path(tmp) / "primary.npz"
        mirror_path = Path(tmp) / "mirror.npz"
        np.savez(primary_path, commands=cmds_a, cooperation_skill_actions=acts_a, num_teams=2)
        np.savez(mirror_path, commands=cmds_b, cooperation_skill_actions=acts_b, num_teams=2)
        traj = CenterYardImitationTrajectory.from_cfg(
            num_teams=2,
            num_decisions=num_decisions,
            trajectory_path=str(primary_path),
            mirror_trajectory_path=str(mirror_path),
        )
        assert isinstance(traj, CenterYardDualImitationTrajectory)
        mask = torch.tensor([False, True])
        out = traj.bar_commands_for_decision(
            torch.tensor([0, 0]),
            torch.tensor([0.0, 0.0]),
            torch.device("cpu"),
            env_use_mirror=mask,
        )
        assert abs(float(out[0, 0, 2].item()) - 0.4) < 1e-6
        assert abs(float(out[1, 0, 2].item()) - 0.2) < 1e-6


def main() -> int:
    tests = [
        test_default_trajectory_shapes,
        test_scalar_decision_index_shape,
        test_load_npz_roundtrip,
        test_mirror_cooperation_skill_action,
        test_mirror_swap_two_team_trajectory,
        test_dual_trajectory_even_odd_per_env,
        test_from_cfg_dual_with_mirror_path,
        test_patch_helpers_import,
        test_imitation_env_use_demo_mask,
        test_imitation_demo_mix_ratio_decay,
        test_imitation_warmup_train_hyperparams,
        test_reset_action_std_boost_scale,
        test_mappo_scaled_log_prob_matches_sample,
        test_collect_imitation_decision_index_per_env,
        test_warmup_excluded_from_best_model,
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"[PASS] {fn.__name__}")
        except Exception as exc:
            print(f"[FAIL] {fn.__name__}: {exc}")
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
