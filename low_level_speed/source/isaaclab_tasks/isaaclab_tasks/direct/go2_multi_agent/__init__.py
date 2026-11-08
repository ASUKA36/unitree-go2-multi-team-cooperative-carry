# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Gym registration for Go2 dual-robot Speed (low-level bar-velocity tracking)."""

import gymnasium as gym

from . import agents
from .go2_multi_agent_speed import Go2MultiAgentSpeedBar, Go2MultiAgentSpeedFlatEnvCfg

gym.register(
    id="Isaac-Multi-Agent-Flat-Unitree-Go2-Speed-Direct-v0",
    entry_point=Go2MultiAgentSpeedBar,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": Go2MultiAgentSpeedFlatEnvCfg,
        "harl_mappo_cfg_entry_point": f"{agents.__name__}:harl_mappo_cfg.yaml",
    },
)
