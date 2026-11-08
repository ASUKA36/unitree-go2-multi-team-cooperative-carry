# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CenterYard 模仿学习：预制杆速指令轨迹，用于训练初期覆盖低层 ``_commands`` 输入。

轨迹按 **cooperation_skill 决策步** 索引（1 Hz，每 ``period_steps`` 个 env 控制步一次）。
默认轨迹为沿杆轴 0.5 m/s 侧移（与 Speed 沿轴特训一致），可循环至 episode 结束。

可选 ``.npz`` 字段：
  - ``commands``：``(T, num_teams, 4)`` — ``(v_forward, omega_yaw, v_along, z_log)``，z 为相对 env 原点的对数质心高度；
  - ``cooperation_skill_actions``：``(T, num_teams, 3)`` — 可选，供 runner 写入 buffer。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .go2_cooperation_skill import (
    COOPERATION_SKILL_ACTION_DIM,
    decode_cooperation_skill_to_bar_commands,
    encode_bar_commands_to_cooperation_skill_action,
)

# 沿轴模式：vx=0, vy=1 → v_along=0.5 m/s（见 decode_cooperation_skill_to_bar_commands）
_DEFAULT_ALONG_AXIS_ACTION = (0.0, 1.0, 0.0)
_DEFAULT_V_ALONG_MPS = 0.5

_DEFAULT_MIRROR_DEMO_FILENAME = "center_yard_curriculum_two_team_door_entry_demo_mirror.npz"


def _resolve_trajectory_path(path: str) -> Path | None:
    if not path:
        return None
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = Path(__file__).resolve().parent / candidate
    candidate = candidate.resolve()
    if not candidate.is_file():
        raise FileNotFoundError(f"Imitation trajectory file not found: {candidate}")
    return candidate


def default_cooperation_skill_actions(
    num_decisions: int,
    num_teams: int,
    action: tuple[float, float, float] = _DEFAULT_ALONG_AXIS_ACTION,
) -> np.ndarray:
    """``(T, num_teams, 3)`` 默认可克隆的高层动作。"""
    base = np.asarray(action, dtype=np.float32)
    return np.tile(base, (int(num_decisions), int(num_teams), 1))


def default_bar_commands(
    num_decisions: int,
    num_teams: int,
    v_along: float = _DEFAULT_V_ALONG_MPS,
    command_target_log_com_z: float = 0.375,
) -> np.ndarray:
    """``(T, num_teams, 4)`` 默认杆速指令：纯沿轴，z 为相对 env 原点的高度。"""
    cmds = np.zeros((int(num_decisions), int(num_teams), 4), dtype=np.float32)
    cmds[..., 2] = float(v_along)
    cmds[..., 3] = float(command_target_log_com_z)
    return cmds


def mirror_cooperation_skill_action(actions: np.ndarray) -> np.ndarray:
    """场地左右镜像：沿轴 ``vy`` 与法向偏航 ``vyaw`` 取反（左转↔右转，±x 侧移↔∓x）。"""
    out = np.asarray(actions, dtype=np.float32).copy()
    if out.shape[-1] != COOPERATION_SKILL_ACTION_DIM:
        raise ValueError(f"expected last dim {COOPERATION_SKILL_ACTION_DIM}, got {out.shape}")
    out[..., 1] *= -1.0
    out[..., 2] *= -1.0
    return out


def mirror_bar_commands(commands: np.ndarray) -> np.ndarray:
    """场地左右镜像：``v_along`` 与 ``omega_yaw`` 取反，``v_forward`` / ``z`` 不变。"""
    out = np.asarray(commands, dtype=np.float32).copy()
    if out.shape[-1] != 4:
        raise ValueError(f"commands last dim must be 4, got {out.shape}")
    out[..., 1] *= -1.0
    out[..., 2] *= -1.0
    return out


def mirror_swap_two_team_trajectory(
    commands: np.ndarray,
    actions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """旧轨迹左右对称：team0←mirror(旧team1)，team1←mirror(旧team0)。"""
    cmds = np.asarray(commands, dtype=np.float32)
    acts = np.asarray(actions, dtype=np.float32)
    if cmds.ndim != 3 or acts.ndim != 3 or cmds.shape[:2] != acts.shape[:2]:
        raise ValueError(f"commands {cmds.shape} and actions {acts.shape} must match (T, teams, *)")
    if cmds.shape[1] != 2:
        raise ValueError(f"mirror_swap_two_team_trajectory requires 2 teams, got {cmds.shape[1]}")
    new_cmds = np.stack(
        [mirror_bar_commands(cmds[:, 1, :]), mirror_bar_commands(cmds[:, 0, :])],
        axis=1,
    )
    new_acts = np.stack(
        [
            mirror_cooperation_skill_action(acts[:, 1, :]),
            mirror_cooperation_skill_action(acts[:, 0, :]),
        ],
        axis=1,
    )
    return new_cmds, new_acts


def load_two_team_trajectory_npz(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """读取 ``commands`` 与 ``cooperation_skill_actions``。"""
    data = np.load(Path(path))
    cmds = np.asarray(data["commands"], dtype=np.float32)
    if "cooperation_skill_actions" not in data:
        raise ValueError(f"missing cooperation_skill_actions in {path}")
    acts = np.asarray(data["cooperation_skill_actions"], dtype=np.float32)
    return cmds, acts


def sync_cooperation_skill_actions_from_commands(
    commands: np.ndarray,
    *,
    v_forward_max: float = 1.0,
    atol: float = 1e-4,
) -> np.ndarray:
    """由 ``commands`` 反推 ``cooperation_skill_actions``，保证 decode(action)==command（前三维）。"""
    cmds = np.asarray(commands, dtype=np.float32)
    if cmds.ndim != 3 or cmds.shape[2] != 4:
        raise ValueError(f"commands must be (T, num_teams, 4), got {cmds.shape}")
    actions = np.zeros((cmds.shape[0], cmds.shape[1], COOPERATION_SKILL_ACTION_DIM), dtype=np.float32)
    for t in range(cmds.shape[0]):
        for team in range(cmds.shape[1]):
            vf, wy, va = cmds[t, team, 0], cmds[t, team, 1], cmds[t, team, 2]
            actions[t, team] = encode_bar_commands_to_cooperation_skill_action(
                float(vf), float(wy), float(va), v_forward_max=float(v_forward_max)
            )
            raw = torch.as_tensor(actions[t, team], dtype=torch.float32).unsqueeze(0)
            dec_vf, dec_wy, dec_va, _ = decode_cooperation_skill_to_bar_commands(
                raw, float(v_forward_max), torch.zeros(1), float(cmds[t, team, 3])
            )
            if (
                abs(float(dec_vf[0]) - float(vf)) > atol
                or abs(float(dec_wy[0]) - float(wy)) > atol
                or abs(float(dec_va[0]) - float(va)) > atol
            ):
                raise ValueError(
                    f"encode/decode mismatch at t={t} team={team}: "
                    f"cmd=({vf},{wy},{va}) action={actions[t, team]} "
                    f"decoded=({float(dec_vf[0])},{float(dec_wy[0])},{float(dec_va[0])})"
                )
    return actions


def save_two_team_trajectory_npz(
    path: str | Path,
    commands: np.ndarray,
    actions: np.ndarray,
    *,
    description: str,
) -> Path:
    out = Path(path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        commands=np.asarray(commands, dtype=np.float32),
        cooperation_skill_actions=np.asarray(actions, dtype=np.float32),
        num_teams=np.array(2, dtype=np.int32),
        description=np.array(description),
    )
    return out


class CenterYardImitationTrajectory:
    """按决策步索引的预制杆速 / 高层动作轨迹。"""

    def __init__(
        self,
        commands: np.ndarray | torch.Tensor,
        cooperation_skill_actions: np.ndarray | torch.Tensor | None,
        num_teams: int,
    ) -> None:
        self.num_teams = int(num_teams)
        cmds = np.asarray(commands, dtype=np.float32)
        if cmds.ndim != 3 or cmds.shape[1] != self.num_teams or cmds.shape[2] != 4:
            raise ValueError(
                f"commands must be (T, num_teams, 4), got {cmds.shape} with num_teams={self.num_teams}"
            )
        self._commands = cmds
        self._num_decisions = int(cmds.shape[0])

        if cooperation_skill_actions is None:
            self._actions = default_cooperation_skill_actions(self._num_decisions, self.num_teams)
        else:
            acts = np.asarray(cooperation_skill_actions, dtype=np.float32)
            if acts.ndim != 3 or acts.shape[1] != self.num_teams or acts.shape[2] != COOPERATION_SKILL_ACTION_DIM:
                raise ValueError(
                    f"cooperation_skill_actions must be (T, num_teams, 3), got {acts.shape}"
                )
            self._actions = acts

    @property
    def num_decisions(self) -> int:
        return self._num_decisions

    def _clamp_decision_index(self, decision_index: torch.Tensor) -> torch.Tensor:
        return decision_index.remainder(self._num_decisions)

    def _sample_table(self, table: np.ndarray, decision_index: torch.Tensor) -> np.ndarray:
        """按 env 批量索引轨迹表，始终返回 ``(n_envs, num_teams, dim)``。"""
        idx = self._clamp_decision_index(decision_index.long().to("cpu")).numpy().reshape(-1)
        sampled = table[idx]
        if sampled.ndim == 2:
            sampled = sampled[np.newaxis, ...]
        return sampled

    def bar_commands_for_decision(
        self,
        decision_index: torch.Tensor,
        env_origin_z: torch.Tensor,
        device: torch.device,
        *,
        env_use_mirror: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """决策步 → ``(n_envs, num_teams, 4)`` 世界系杆速指令（z 已加 env 原点）。"""
        sampled = self._sample_table(self._commands, decision_index)
        out = torch.as_tensor(sampled, device=device, dtype=torch.float32).clone()
        z_log = out[..., 3]
        out[..., 3] = z_log + env_origin_z.unsqueeze(-1)
        return out

    def cooperation_skill_actions_for_decision(
        self,
        decision_index: torch.Tensor,
        device: torch.device,
        *,
        env_use_mirror: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """决策步 → ``(n_envs, num_teams, 3)``。"""
        sampled = self._sample_table(self._actions, decision_index)
        return torch.as_tensor(sampled, device=device, dtype=torch.float32)

    @classmethod
    def _load_from_npz_or_default(
        cls,
        *,
        num_teams: int,
        num_decisions: int,
        trajectory_path: str,
        command_target_log_com_z: float,
    ) -> CenterYardImitationTrajectory:
        path = _resolve_trajectory_path(trajectory_path)
        if path is None:
            return cls(
                default_bar_commands(num_decisions, num_teams, command_target_log_com_z=command_target_log_com_z),
                default_cooperation_skill_actions(num_decisions, num_teams),
                num_teams,
            )
        data = np.load(path)
        cmds = data["commands"]
        actions = data["cooperation_skill_actions"] if "cooperation_skill_actions" in data else None
        file_teams = int(data["num_teams"]) if "num_teams" in data else int(cmds.shape[1])
        if file_teams != int(num_teams):
            raise ValueError(
                f"Trajectory num_teams={file_teams} does not match env num_teams={num_teams}"
            )
        return cls(cmds, actions, num_teams)

    @classmethod
    def from_cfg(
        cls,
        *,
        num_teams: int,
        num_decisions: int,
        trajectory_path: str = "",
        mirror_trajectory_path: str = "",
        command_target_log_com_z: float = 0.375,
    ) -> CenterYardImitationTrajectory | CenterYardDualImitationTrajectory:
        primary = cls._load_from_npz_or_default(
            num_teams=num_teams,
            num_decisions=num_decisions,
            trajectory_path=trajectory_path,
            command_target_log_com_z=command_target_log_com_z,
        )
        mirror_path = _resolve_trajectory_path(mirror_trajectory_path)
        if mirror_path is None:
            return primary
        mirror = cls._load_from_npz_or_default(
            num_teams=num_teams,
            num_decisions=num_decisions,
            trajectory_path=mirror_trajectory_path,
            command_target_log_com_z=command_target_log_com_z,
        )
        return CenterYardDualImitationTrajectory(primary, mirror)


class CenterYardDualImitationTrajectory:
    """按 env 在 primary / mirror 两条轨迹间切换（共享 actor 同时看到两侧示范）。"""

    is_dual = True

    def __init__(
        self,
        primary: CenterYardImitationTrajectory,
        mirror: CenterYardImitationTrajectory,
    ) -> None:
        if primary.num_teams != mirror.num_teams:
            raise ValueError(
                f"primary num_teams={primary.num_teams} != mirror num_teams={mirror.num_teams}"
            )
        if primary.num_decisions != mirror.num_decisions:
            raise ValueError(
                f"primary num_decisions={primary.num_decisions} != mirror num_decisions={mirror.num_decisions}"
            )
        self.num_teams = primary.num_teams
        self._primary = primary
        self._mirror = mirror

    @property
    def num_decisions(self) -> int:
        return self._primary.num_decisions

    def _blend(
        self,
        primary: torch.Tensor,
        mirror: torch.Tensor,
        env_use_mirror: torch.Tensor,
    ) -> torch.Tensor:
        mask = env_use_mirror.to(device=primary.device, dtype=torch.bool).view(-1, 1, 1)
        return torch.where(mask, mirror, primary)

    def bar_commands_for_decision(
        self,
        decision_index: torch.Tensor,
        env_origin_z: torch.Tensor,
        device: torch.device,
        *,
        env_use_mirror: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if env_use_mirror is None:
            raise ValueError("CenterYardDualImitationTrajectory requires env_use_mirror")
        primary = self._primary.bar_commands_for_decision(decision_index, env_origin_z, device)
        mirror = self._mirror.bar_commands_for_decision(decision_index, env_origin_z, device)
        return self._blend(primary, mirror, env_use_mirror)

    def cooperation_skill_actions_for_decision(
        self,
        decision_index: torch.Tensor,
        device: torch.device,
        *,
        env_use_mirror: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if env_use_mirror is None:
            raise ValueError("CenterYardDualImitationTrajectory requires env_use_mirror")
        primary = self._primary.cooperation_skill_actions_for_decision(decision_index, device)
        mirror = self._mirror.cooperation_skill_actions_for_decision(decision_index, device)
        return self._blend(primary, mirror, env_use_mirror)


def imitation_env_use_mirror_mask(
    num_envs: int,
    *,
    device: torch.device,
    mode: str = "even_odd",
) -> torch.Tensor:
    """为每个 env 槽位生成是否使用 mirror 轨迹的掩码。

    - ``even_odd``：偶数 env 用 primary，奇数 env 用 mirror（稳定、可复现）；
    - ``random``：每个 env 独立 50% 概率用 mirror（通常在 reset 时重采样）。
    """
    if mode == "random":
        return torch.rand(num_envs, device=device) < 0.5
    if mode != "even_odd":
        raise ValueError(f"unknown imitation_trajectory_dual_mode={mode!r}, expected even_odd or random")
    return (torch.arange(num_envs, device=device) % 2) == 1


def imitation_env_use_demo_mask(
    num_envs: int,
    mix_ratio: float,
    device: torch.device | str,
) -> torch.Tensor:
    """按 env 槽位划分 demo / 策略：前 ``round(mix * num_envs)`` 个槽位走 demo（稳定可复现）。

    ``mix_ratio=1`` → 全部 demo；``0`` → 全部策略；中间值 → 部分 env demo、其余策略。
    """
    mix = float(max(0.0, min(1.0, mix_ratio)))
    if mix <= 0.0:
        return torch.zeros(num_envs, dtype=torch.bool, device=device)
    if mix >= 1.0:
        return torch.ones(num_envs, dtype=torch.bool, device=device)
    num_demo = int(round(mix * float(num_envs)))
    num_demo = max(0, min(int(num_envs), num_demo))
    if num_demo <= 0:
        return torch.zeros(num_envs, dtype=torch.bool, device=device)
    if num_demo >= num_envs:
        return torch.ones(num_envs, dtype=torch.bool, device=device)
    return torch.arange(num_envs, device=device) < num_demo
