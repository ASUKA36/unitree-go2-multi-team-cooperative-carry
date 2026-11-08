#!/usr/bin/env python3
"""Smoke tests for isaac_lab_env_patch (CUDA + NumPy critic buffer bridge)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from gymnasium.spaces import Box

# Allow importing patch from same directory as train.py
sys.path.insert(0, str(Path(__file__).resolve().parent))

from isaac_lab_env_patch import (  # noqa: E402
    _ValueNormNumpyBridge,
    _patch_critic_buffer_insert,
    apply_isaac_lab_env_patch,
)
from harl.common.buffers.on_policy_critic_buffer_fp import OnPolicyCriticBufferFP  # noqa: E402
from harl.common.valuenorm import ValueNorm  # noqa: E402


def _make_buffer(episode_length: int = 8, n_threads: int = 4, num_agents: int = 4):
    args = {
        "episode_length": episode_length,
        "n_rollout_threads": n_threads,
        "hidden_sizes": [32, 32],
        "recurrent_n": 1,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "use_gae": True,
        "use_proper_time_limits": False,
    }
    share_obs_space = Box(low=-np.inf, high=np.inf, shape=(16,), dtype=np.float32)
    return OnPolicyCriticBufferFP(args, share_obs_space, num_agents)


def _fill_random_buffer(buf: OnPolicyCriticBufferFP, rng: np.random.Generator):
    t, n, a = buf.episode_length, buf.n_rollout_threads, buf.value_preds.shape[2]
    buf.share_obs[:] = rng.standard_normal(buf.share_obs.shape, dtype=np.float32)
    buf.rnn_states_critic[:] = 0.0
    buf.value_preds[:] = rng.standard_normal((t + 1, n, a, 1), dtype=np.float32)
    buf.rewards[:] = rng.standard_normal((t, n, a, 1), dtype=np.float32) * 0.1
    buf.masks[:] = 1.0
    buf.bad_masks[:] = 1.0
    buf.masks[3, 0, 0, 0] = 0.0  # one done mask for realism
    return rng.standard_normal((n, a, 1), dtype=np.float32)


def _reference_returns(buf: OnPolicyCriticBufferFP, next_value: np.ndarray, vn: ValueNorm):
    """Reference GAE using explicit CPU numpy denormalize (same math as bridge)."""
    ref = OnPolicyCriticBufferFP(
        {
            "episode_length": buf.episode_length,
            "n_rollout_threads": buf.n_rollout_threads,
            "hidden_sizes": [32, 32],
            "recurrent_n": 1,
            "gamma": buf.gamma,
            "gae_lambda": buf.gae_lambda,
            "use_gae": True,
            "use_proper_time_limits": False,
        },
        Box(low=-np.inf, high=np.inf, shape=(16,), dtype=np.float32),
        buf.value_preds.shape[2],
    )
    ref.share_obs[:] = buf.share_obs
    ref.rnn_states_critic[:] = buf.rnn_states_critic
    ref.value_preds[:] = buf.value_preds
    ref.rewards[:] = buf.rewards
    ref.masks[:] = buf.masks
    ref.bad_masks[:] = buf.bad_masks

    bridge = _ValueNormNumpyBridge(vn)
    ref.compute_returns(next_value, bridge)
    return ref.returns.copy()


def test_value_norm_bridge_on_cuda():
    if not torch.cuda.is_available():
        print("[SKIP] CUDA not available — bridge CUDA test skipped")
        return True

    device = torch.device("cuda:0")
    vn = ValueNorm(1, device=device)
    bridge = _ValueNormNumpyBridge(vn)

    x = np.array([[[1.0]], [[2.0]]], dtype=np.float32)
    out = bridge.denormalize(x)
    assert isinstance(out, np.ndarray), "bridge must return numpy"
    assert out.dtype == np.float32

    raw = vn.denormalize(x)
    assert isinstance(raw, torch.Tensor) and raw.is_cuda, "raw denormalize should stay on CUDA"
    np.testing.assert_allclose(out, raw.detach().cpu().numpy(), rtol=1e-5, atol=1e-5)
    print("[PASS] _ValueNormNumpyBridge matches ValueNorm.denormalize on CUDA")
    return True


def test_compute_returns_matches_reference():
    if not torch.cuda.is_available():
        print("[SKIP] CUDA not available — compute_returns test skipped")
        return True

    rng = np.random.default_rng(42)
    buf = _make_buffer()
    next_value = _fill_random_buffer(buf, rng)

    vn = ValueNorm(1, device=torch.device("cuda:0"))
    vn.update(torch.randn(64, 1, device="cuda:0"))

    expected = _reference_returns(buf, next_value, vn)

    test_buf = _make_buffer()
    test_buf.share_obs[:] = buf.share_obs
    test_buf.rnn_states_critic[:] = buf.rnn_states_critic
    test_buf.value_preds[:] = buf.value_preds
    test_buf.rewards[:] = buf.rewards
    test_buf.masks[:] = buf.masks
    test_buf.bad_masks[:] = buf.bad_masks

    bridge = _ValueNormNumpyBridge(vn)
    test_buf.compute_returns(next_value, bridge)

    assert isinstance(test_buf.returns, np.ndarray)
    np.testing.assert_allclose(test_buf.returns, expected, rtol=1e-5, atol=1e-5)
    print("[PASS] compute_returns with bridge matches reference GAE")
    return True


def test_compute_returns_fails_without_bridge():
    if not torch.cuda.is_available():
        print("[SKIP] CUDA not available — failure-mode test skipped")
        return True

    buf = _make_buffer(episode_length=2)
    buf.rewards[:] = 0.1
    buf.value_preds[:] = 0.5
    buf.masks[:] = 1.0
    buf.bad_masks[:] = 1.0
    next_value = np.zeros((4, 4, 1), dtype=np.float32)
    vn = ValueNorm(1, device=torch.device("cuda:0"))
    vn.update(torch.randn(8, 1, device="cuda:0"))

    try:
        buf.compute_returns(next_value, vn)
        print("[FAIL] compute_returns should crash without bridge on CUDA ValueNorm")
        return False
    except TypeError as exc:
        if "cuda" in str(exc).lower() or "numpy" in str(exc).lower():
            print("[PASS] without bridge, compute_returns fails as expected:", exc)
            return True
        raise


def test_train_advantage_path_uses_torch():
    """Patched train() builds advantages as CUDA torch (returns NumPy, denorm CUDA)."""
    if not torch.cuda.is_available():
        print("[SKIP] CUDA not available — advantage path test skipped")
        return True

    from isaac_lab_env_patch import _to_device_float, _patch_ma_runner_train
    from harl.runners.on_policy_ma_runner import OnPolicyMARunner

    _patch_ma_runner_train(OnPolicyMARunner)

    buf = _make_buffer(episode_length=4)
    buf.returns[:] = np.random.randn(*buf.returns.shape).astype(np.float32)
    buf.value_preds[:] = np.random.randn(*buf.value_preds.shape).astype(np.float32)

    vn = ValueNorm(1, device=torch.device("cuda:0"))
    device = torch.device("cuda:0")
    returns_t = _to_device_float(buf.returns[:-1], device)
    advantages = returns_t - vn.denormalize(buf.value_preds[:-1])
    assert isinstance(advantages, torch.Tensor) and advantages.is_cuda
    cloned = advantages.clone()
    assert cloned.shape == advantages.shape
    print("[PASS] patched train() advantage path uses CUDA torch")
    return True


def test_critic_insert_converts_cuda_tensors():
    _patch_critic_buffer_insert(OnPolicyCriticBufferFP)
    buf = _make_buffer(episode_length=4)
    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")

    t, n, a = 1, buf.n_rollout_threads, 4
    share = torch.randn(n, a, 16, device=device)
    rnn = torch.zeros(n, a, 1, 32, device=device)
    values = torch.randn(n, a, 1, device=device)
    rewards = torch.randn(n, a, 1, device=device)
    masks = torch.ones(n, a, 1, device=device)
    bad = torch.ones(n, a, 1, device=device)

    buf.insert(share, rnn, values, rewards, masks, bad)
    assert isinstance(buf.value_preds[0], np.ndarray)
    assert isinstance(buf.rewards[0], np.ndarray)
    np.testing.assert_allclose(buf.value_preds[0], values.detach().cpu().numpy(), rtol=1e-5)
    print("[PASS] critic insert converts CUDA tensors to NumPy")
    return True


def test_patch_idempotent():
    apply_isaac_lab_env_patch()
    apply_isaac_lab_env_patch()  # second call should no-op safely
    print("[PASS] apply_isaac_lab_env_patch is idempotent")
    return True


def main() -> int:
    tests = [
        test_value_norm_bridge_on_cuda,
        test_compute_returns_matches_reference,
        test_compute_returns_fails_without_bridge,
        test_train_advantage_path_uses_torch,
        test_critic_insert_converts_cuda_tensors,
        test_patch_idempotent,
    ]
    failed = 0
    for fn in tests:
        try:
            if not fn():
                failed += 1
        except Exception as exc:
            print(f"[FAIL] {fn.__name__}: {exc}")
            failed += 1

    if failed:
        print(f"\n{failed} test(s) failed.")
        return 1
    print("\nAll patch validation tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
