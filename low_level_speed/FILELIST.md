# Low-level Speed file list

| Relative path | Role |
|---------------|------|
| `source/.../go2_multi_agent_speed.py` | Env, plane scene, log asset, rewards, command sampling |
| `source/.../three_team_bar.py` | Half-round log mesh |
| `source/.../center_yard_training_cfg.py` | Imported by `train.py` / `play.py` |
| `source/.../agents/harl_mappo_cfg.yaml` | MAPPO config |
| `source/.../agents/__init__.py` | Package init |
| `source/.../go2_multi_agent/__init__.py` | Gym registration |
| `source/isaaclab_assets/.../unitree.py` | Go2 USD and actuators |
| `scripts/reinforcement_learning/harl/train.py` | Train entry |
| `scripts/reinforcement_learning/harl/play.py` | Play entry |
| `scripts/reinforcement_learning/harl/isaac_lab_env_patch.py` | HARL-Isaac patch |
| `scripts/reinforcement_learning/harl/isaac_lab_logger_patch.py` | Logger patch |
| `scripts/reinforcement_learning/harl/test_isaac_lab_env_patch.py` | Patch tests |
| `tools/view_env_initial_static_state.py` | Reset-state viewer |
