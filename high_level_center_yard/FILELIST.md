# High-level CenterYard file list

| Relative path | Role |
|---------------|------|
| `source/.../go2_multi_agent_center_yard.py` | Env, arena/wall/door spawn, rewards |
| `source/.../go2_center_yard_obstacle_field.py` | Obstacle field and geodesic LUT |
| `source/.../go2_center_yard_imitation.py` | Imitation trajectories |
| `source/.../go2_center_yard_trajectory_log.py` | Trajectory plots |
| `source/.../go2_cooperation_skill.py` | High-level obs/action/decode |
| `source/.../go2_command_vis.py` | Command arrows |
| `source/.../go2_pretrained_body_control.py` | Load Speed actors |
| `source/.../three_team_bar.py` | Half-round log mesh |
| `source/.../center_yard_training_cfg.py` | Episode length and decision period |
| `source/.../agents/harl_mappo_center_yard_cfg.yaml` | Shared MAPPO |
| `source/.../agents/harl_mappo_unshare_center_yard_cfg.yaml` | Unshared MAPPO |
| `source/.../data/*.npz` | LUT and door-entry demos |
| `source/isaaclab_assets/.../unitree.py` | Go2 asset |
| `scripts/reinforcement_learning/harl/train.py` | Train (warmup / ablation CLI) |
| `scripts/reinforcement_learning/harl/play.py` | Play |
| `scripts/reinforcement_learning/harl/isaac_lab_env_patch.py` | Hold / decision steps |
| `scripts/reinforcement_learning/harl/run_center_yard_ablation.sh` | Ablation batch |
| `scripts/tools/generate_center_yard_*.py` | Regenerate LUT / demo |
| `scripts/tools/play_center_yard_imitation_demo.py` | Demo playback |
| `scripts/tools/visualize_center_yard_*.py` | LUT / reward / trajectory figures |
