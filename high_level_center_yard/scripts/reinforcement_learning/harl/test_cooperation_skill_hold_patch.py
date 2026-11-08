#!/usr/bin/env python3
"""Tests for cooperation_skill held-action rollout helpers."""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from isaac_lab_env_patch import (  # noqa: E402
    advance_cooperation_skill_hold_counter,
    apply_isaac_lab_env_patch,
    cooperation_skill_actor_train_mask,
    cooperation_skill_actor_train_mask_for_collect,
    cooperation_skill_control_period_steps,
    cooperation_skill_midpoint_step,
)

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
COOPERATION_SKILL_OBS_DIM = _go2_cooperation_skill.COOPERATION_SKILL_OBS_DIM


def test_period_steps_matches_center_yard():
    # 与 center_yard_training_cfg：step_dt=0.02s，cooperation_skill 每 1.0s 决策 → 50 env 步
    step_dt = 0.02
    period_s = float(_center_yard_training_cfg.CENTER_YARD_COOPERATION_SKILL_CONTROL_PERIOD_S)
    period_steps = cooperation_skill_control_period_steps(step_dt, period_s)
    assert period_steps == 50
    assert int(_center_yard_training_cfg.CENTER_YARD_HARL_EPISODE_LENGTH) % period_steps == 0


def test_hold_counter_wrap_and_reset_on_done():
    period_steps = int(_center_yard_training_cfg.center_yard_cooperation_skill_period_steps())
    counter = torch.tensor([0, 25, 49], dtype=torch.long)
    done = torch.tensor([False, True, False])
    counter = advance_cooperation_skill_hold_counter(counter, period_steps, done)
    assert counter.tolist() == [1, 0, 0]


def test_patch_idempotent():
    apply_isaac_lab_env_patch()
    apply_isaac_lab_env_patch()


def test_cooperation_skill_obs_dim():
    assert COOPERATION_SKILL_OBS_DIM == 29
    assert _go2_cooperation_skill.cooperation_skill_obs_dim(2) == 23


def test_decision_masks_generator_shape():
    from harl.common.buffers.on_policy_actor_buffer import OnPolicyActorBuffer
    from gymnasium.spaces import Box

    ep_len = int(_center_yard_training_cfg.CENTER_YARD_HARL_EPISODE_LENGTH)

    apply_isaac_lab_env_patch()
    args = {
        "episode_length": ep_len,
        "n_rollout_threads": 16,
        "hidden_sizes": [128, 128],
        "recurrent_n": 1,
    }
    buf = OnPolicyActorBuffer(
        args,
        Box(-1, 1, shape=(COOPERATION_SKILL_OBS_DIM,), dtype=np.float32),
        Box(-1, 1, shape=(3,), dtype=np.float32),
    )
    adv = torch.zeros(ep_len, 16, 4, 1)
    gen = buf.feed_forward_generator_actor(adv, actor_num_mini_batch=1)
    sample = next(gen)
    active_masks_batch = sample[4]
    assert active_masks_batch.shape[0] == ep_len * 16
    print("[PASS] decision_masks generator batch shape", active_masks_batch.shape)


def test_midpoint_actor_train_mask():
    period = 50
    mid = cooperation_skill_midpoint_step(period)
    assert mid == 25
    counter = torch.arange(period, dtype=torch.long)
    mask_off = cooperation_skill_actor_train_mask(counter, period, midpoint_enabled=False)
    assert mask_off.sum().item() == 1
    assert bool(mask_off[0].item())
    mask_on = cooperation_skill_actor_train_mask(counter, period, midpoint_enabled=True)
    assert mask_on.sum().item() == 2
    assert mask_on.tolist()[0] is True or mask_on[0].item() == 1.0
    assert bool(mask_on[25].item())
    assert not bool(mask_on[24].item())
    assert not bool(mask_on[26].item())


def test_warmup_all_steps_actor_train_mask():
    period = 50
    counter = torch.arange(period, dtype=torch.long)

    class _Cfg:
        imitation_warmup_all_steps_actor_train = True

    class _EnvU:
        cfg = _Cfg()

    class _Env:
        env = _EnvU()

    class _Logger:
        episode = 5

    class _Runner:
        _il_enabled = True
        _il_warmup_episodes = 20
        _il_decay_episodes = 10
        env = _Env()
        logger = _Logger()

    runner = _Runner()
    mask_warm = cooperation_skill_actor_train_mask_for_collect(
        runner, counter, period, midpoint_enabled=False
    )
    assert bool(mask_warm.all().item())

    runner.logger.episode = 25
    mask_decay = cooperation_skill_actor_train_mask_for_collect(
        runner, counter, period, midpoint_enabled=True
    )
    assert bool(mask_decay.all().item())

    runner.logger.episode = 40
    mask_after = cooperation_skill_actor_train_mask_for_collect(
        runner, counter, period, midpoint_enabled=True
    )
    assert mask_after.sum().item() == 2


def test_door_phase_actor_train_all_hold_steps():
    period = 50
    counter = torch.tensor([0, 12, 25, 37, 49], dtype=torch.long)
    door_phase_env = torch.tensor([False, True, True, False, False])

    class _Runner:
        _il_enabled = False
        env = object()

    mask = cooperation_skill_actor_train_mask_for_collect(
        _Runner(),
        counter,
        period,
        midpoint_enabled=True,
        door_phase_env=door_phase_env,
    )
    assert bool(mask[0].item())
    assert bool(mask[1].item())
    assert bool(mask[2].item())
    assert not bool(mask[3].item())
    assert not bool(mask[4].item())


def main() -> int:
    tests = [
        test_period_steps_matches_center_yard,
        test_hold_counter_wrap_and_reset_on_done,
        test_patch_idempotent,
        test_cooperation_skill_obs_dim,
        test_decision_masks_generator_shape,
        test_midpoint_actor_train_mask,
        test_warmup_all_steps_actor_train_mask,
        test_door_phase_actor_train_all_hold_steps,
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
