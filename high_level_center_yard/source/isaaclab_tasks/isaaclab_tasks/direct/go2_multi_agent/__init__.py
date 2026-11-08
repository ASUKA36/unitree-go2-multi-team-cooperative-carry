# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Gym registration for Go2 CenterYard high-level cooperation_skill."""

import gymnasium as gym

from . import agents
from .go2_multi_agent_center_yard import Go2MultiAgentCenterYardBar, Go2MultiAgentCenterYardFlatEnvCfg

_GO2_MULTI_AGENT_CENTER_YARD_KWARGS = {
    "env_cfg_entry_point": Go2MultiAgentCenterYardFlatEnvCfg,
    "harl_mappo_cfg_entry_point": f"{agents.__name__}:harl_mappo_center_yard_cfg.yaml",
    "harl_mappo_unshare_cfg_entry_point": f"{agents.__name__}:harl_mappo_unshare_center_yard_cfg.yaml",
}

gym.register(
    id="Isaac-Multi-Agent-Flat-Unitree-Go2-CenterYard-Direct-v0",
    entry_point=Go2MultiAgentCenterYardBar,
    disable_env_checker=True,
    kwargs=_GO2_MULTI_AGENT_CENTER_YARD_KWARGS,
)

# Legacy task id (same env)
gym.register(
    id="Isaac-Multi-Agent-Flat-Unitree-Go2-CenterYard-Curriculum-Direct-v0",
    entry_point=Go2MultiAgentCenterYardBar,
    disable_env_checker=True,
    kwargs=_GO2_MULTI_AGENT_CENTER_YARD_KWARGS,
)
