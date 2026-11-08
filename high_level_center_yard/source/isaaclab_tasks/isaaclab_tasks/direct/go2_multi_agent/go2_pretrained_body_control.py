# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""从 ``go2_multi_agent_speed`` MAPPO checkpoint 加载 Go2 身体控制 actor。"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import torch
from gymnasium.spaces import Box

from harl.models.policy_models.stochastic_policy import StochasticPolicy

GO2_BODY_POLICY_MODEL_ARGS: dict = {
    "hidden_sizes": [128, 128],
    "activation_func": "relu",
    "use_feature_normalization": True,
    "initialization_method": "orthogonal_",
    "gain": 0.01,
    "use_naive_recurrent_policy": False,
    "use_recurrent_policy": False,
    "recurrent_n": 1,
    "use_policy_active_masks": True,
    "data_chunk_length": 10,
    "std_x_coef": 1.0,
    "std_y_coef": 0.5,
}

DEFAULT_GO2_BODY_CHECKPOINT_DIR: str = (
    "/home/xdy/桌面/IsaacLab-HARL/results/isaaclab/Isaac-Multi-Agent-Flat-Unitree-Go2-Speed-Direct-v0/mappo/6-25精确控制调参/seed-00001-2026-06-25-21-10-26/best_model"
)


def _resolve_actor_checkpoint_root(candidate: Path) -> Path:
    """若传入 seed 根目录，自动落到含 ``actor_agent_robot_0.pt`` 的子目录。"""
    candidate = candidate.expanduser().resolve()
    if speed_actor_checkpoint_path(candidate, "robot_0").is_file():
        return candidate
    for sub in ("best_model", "models"):
        nested = candidate / sub
        if nested.is_dir() and speed_actor_checkpoint_path(nested, "robot_0").is_file():
            return nested
    return candidate


def default_speed_body_checkpoint_dir() -> Path:
    """Speed MAPPO best_model 默认路径。"""
    return Path(DEFAULT_GO2_BODY_CHECKPOINT_DIR).expanduser().resolve()


def resolve_body_checkpoint_dir(path: str = "") -> Path:
    """解析 checkpoint 目录；空字符串时使用默认 Speed best_model。"""
    if path:
        candidate = Path(path).expanduser()
        if not candidate.is_absolute():
            candidate = Path(__file__).resolve().parent / candidate
        candidate = _resolve_actor_checkpoint_root(candidate)
        if candidate.is_dir() and speed_actor_checkpoint_path(candidate, "robot_0").is_file():
            return candidate
        raise FileNotFoundError(
            f"Body control checkpoint directory not found or missing actor weights: {candidate}"
        )
    default = _resolve_actor_checkpoint_root(default_speed_body_checkpoint_dir())
    if not default.is_dir() or not speed_actor_checkpoint_path(default, "robot_0").is_file():
        raise FileNotFoundError(f"Default speed body checkpoint directory not found: {default}")
    return default


def speed_actor_checkpoint_path(checkpoint_dir: Path, speed_robot_id: str) -> Path:
    return checkpoint_dir / f"actor_agent_{speed_robot_id}.pt"


def materialize_center_yard_actor_checkpoints(
    dst_dir: str | Path,
    src_dir: str | Path = "",
    num_robots: int = 8,
) -> Path:
    """将 Speed 的 ``robot_0``/``robot_1`` actor 复制为 CenterYard 的 ``robot_0..N-1``（供 HARL ``--dir`` 加载）。"""
    src = resolve_body_checkpoint_dir(str(src_dir)) if src_dir else resolve_body_checkpoint_dir("")
    dst = Path(dst_dir).expanduser().resolve()
    dst.mkdir(parents=True, exist_ok=True)

    for i in range(num_robots):
        speed_id = f"robot_{i % 2}"
        src_file = speed_actor_checkpoint_path(src, speed_id)
        if not src_file.is_file():
            raise FileNotFoundError(f"Missing speed body actor checkpoint: {src_file}")
        shutil.copy2(src_file, dst / f"actor_agent_robot_{i}.pt")

    for optional in ("critic_agent.pt", "value_normalizer.pt"):
        opt_src = src / optional
        if opt_src.is_file():
            shutil.copy2(opt_src, dst / optional)

    return dst


def build_go2_body_policy(obs_dim: int, act_dim: int, device: torch.device) -> StochasticPolicy:
    obs_space = Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
    act_space = Box(-1.0, 1.0, shape=(act_dim,), dtype=np.float32)
    return StochasticPolicy(GO2_BODY_POLICY_MODEL_ARGS, obs_space, act_space, device)


def load_go2_body_policy_weights(policy: StochasticPolicy, checkpoint_path: Path) -> None:
    state_dict = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
    policy.load_state_dict(state_dict)


def load_go2_body_policies_for_center_yard(
    checkpoint_dir: str | Path,
    obs_dim: int,
    act_dim: int,
    num_robots: int,
    device: torch.device,
) -> dict[str, StochasticPolicy]:
    """为 ``robot_0..`` 加载 Speed 身体 actor；偶数位用 ``robot_0``，奇数位用 ``robot_1``。"""
    if isinstance(checkpoint_dir, Path):
        ckpt_dir = _resolve_actor_checkpoint_root(checkpoint_dir)
    else:
        ckpt_dir = resolve_body_checkpoint_dir(checkpoint_dir)
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Body control checkpoint directory not found: {ckpt_dir}")

    policies: dict[str, StochasticPolicy] = {}
    cache: dict[str, StochasticPolicy] = {}
    for i in range(num_robots):
        agent_id = f"robot_{i}"
        speed_id = f"robot_{i % 2}"
        if speed_id not in cache:
            policy = build_go2_body_policy(obs_dim, act_dim, device)
            actor_path = speed_actor_checkpoint_path(ckpt_dir, speed_id)
            if not actor_path.is_file():
                raise FileNotFoundError(f"Missing speed body actor checkpoint: {actor_path}")
            load_go2_body_policy_weights(policy, actor_path)
            policy.eval()
            for param in policy.parameters():
                param.requires_grad = False
            cache[speed_id] = policy
        policies[agent_id] = cache[speed_id]
    return policies


@torch.inference_mode()
def infer_body_actions(
    policies: dict[str, StochasticPolicy],
    obs: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """对每台机器狗运行确定性 body actor。"""
    actions: dict[str, torch.Tensor] = {}
    for agent_id, policy in policies.items():
        obs_tensor = obs[agent_id]
        if obs_tensor.dim() == 1:
            obs_tensor = obs_tensor.unsqueeze(0)
        batch = obs_tensor.shape[0]
        rnn_states = torch.zeros(batch, 1, policy.hidden_sizes[-1], device=device)
        masks = torch.ones(batch, 1, device=device)
        body_action, _, _ = policy(obs_tensor, rnn_states, masks, deterministic=True)
        actions[agent_id] = body_action.to(dtype=obs[agent_id].dtype)
    return actions
