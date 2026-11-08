# High-level control: Go2 CenterYard (two-team door crossing)

Two teams, each with two Go2 robots and one log, cross a gated mid-wall. **High-level** MAPPO uses one `cooperation_skill` agent per team (shared parameters by default) at 1 Hz with a 3-D skill action. **Low-level** joints come from a frozen Speed actor.

Gym id:

```text
Isaac-Multi-Agent-Flat-Unitree-Go2-CenterYard-Direct-v0
```

Legacy id `Isaac-Multi-Agent-Flat-Unitree-Go2-CenterYard-Curriculum-Direct-v0` maps to the same env.

## 1. Task

| Item | Value |
|------|--------|
| Teams | 2 by default; each team = 2x Go2 + 1 half-round log |
| High-level agents | `cooperation_skill_0`, `cooperation_skill_1` |
| High-level action | 3-D `(vx, vy, vyaw)` -> bar `(v_forward, omega_yaw, v_along, z)` |
| High-level obs | 12-ray 2D lidar + other-team features + geodesic distance/gradient (`go2_cooperation_skill.py`) |
| Decision rate | 1 Hz (`cooperation_skill_control_period_s=1.0`, every 50 env steps) |
| Control step | `dt=1/200`, `decimation=4` -> 50 Hz |
| Episode | 45 s -> HARL `episode_length=2250` |
| Algorithm | `mappo` (shared) or `mappo_unshare` |

Scene (procedural, no extra USD level):

- 15 m square arena
- East-west mid wall, 2 m door (`CENTER_YARD_DOOR_GAP`)
- Teams lined up on the south side of the door

Geodesic LUT: `data/center_yard_pen_distance_lut.npz`. Door-entry imitation demos: `data/center_yard_curriculum_two_team_door_entry_demo.npz` and the mirror file. Those `.npz` files are lookup/demo tables, not neural-network checkpoints.

## 2. Layout (relative to this folder)

```text
source/isaaclab_tasks/isaaclab_tasks/direct/go2_multi_agent/
  __init__.py
  go2_multi_agent_center_yard.py      # env, walls, rewards, reset
  go2_center_yard_obstacle_field.py   # occupancy grid and geodesic LUT
  go2_center_yard_imitation.py        # demo trajectories
  go2_center_yard_trajectory_log.py   # top-down PNG
  go2_cooperation_skill.py            # high-level spaces and decode
  go2_command_vis.py
  go2_pretrained_body_control.py      # load Speed actors
  three_team_bar.py
  center_yard_training_cfg.py
  agents/harl_mappo_center_yard_cfg.yaml
  agents/harl_mappo_unshare_center_yard_cfg.yaml
  data/*.npz
source/isaaclab_assets/isaaclab_assets/robots/unitree.py
scripts/reinforcement_learning/harl/
  train.py
  play.py
  isaac_lab_env_patch.py
  isaac_lab_logger_patch.py
  run_center_yard_ablation.sh
  test_*.py
scripts/tools/                        # regenerate LUT / demo / plots
tools/view_env_initial_static_state.py
```

## 3. Overlay onto IsaacLab-HARL

1. Install IsaacLab-HARL (Isaac Sim 4.5 + modified HARL).
2. Train Speed first, or keep an existing Speed `best_model`.
3. Copy this folder's `source/`, `scripts/`, and `tools/` onto the repo root.
4. If the target already has a full `go2_multi_agent/__init__.py`, do not replace it with this slim file.

### Low-level weights

`DEFAULT_GO2_BODY_CHECKPOINT_DIR` in `go2_pretrained_body_control.py` is a machine-specific absolute path. Set `Go2MultiAgentCenterYardFlatEnvCfg.pretrained_body_control_dir` (or that default) to your Speed `best_model`, for example:

```text
.../mappo/<exp_name>/seed-00001-.../best_model
```

The loader must find `actor_agent_robot_0.pt` (a seed root is OK; it will look under `best_model/` or `models/`).

## 4. Train

From the repository root:

```bash
conda activate env_isaaclab
./isaaclab.sh -p scripts/reinforcement_learning/harl/train.py \
  --algorithm mappo \
  --task Isaac-Multi-Agent-Flat-Unitree-Go2-CenterYard-Direct-v0 \
  --num_envs 256 \
  --num_env_steps 80000000 \
  --seed 1 \
  --save_interval 25 \
  --save_checkpoints \
  --checkpoint_interval 25 \
  --log_interval 1 \
  --exp_name center_yard \
  --imitation_warmup \
  --imitation_warmup_episodes 10 \
  --imitation_warmup_decay_episodes 30 \
  --headless
```

Drop `--imitation_warmup` and related flags for pure RL.

Unshared actors:

```bash
./isaaclab.sh -p scripts/reinforcement_learning/harl/train.py \
  --algorithm mappo_unshare \
  --task Isaac-Multi-Agent-Flat-Unitree-Go2-CenterYard-Direct-v0 \
  --num_envs 256 \
  --num_env_steps 80000000 \
  --exp_name center_yard_unshare \
  --headless
```

`train.py` syncs HARL `episode_length` to 2250 and checks it is a multiple of the 50-step decision period.

### Ablation script

```bash
./scripts/reinforcement_learning/harl/run_center_yard_ablation.sh
./scripts/reinforcement_learning/harl/run_center_yard_ablation.sh --variants A0,Full --dry-run
```

| Variant | Meaning |
|---------|---------|
| A0 | hierarchical hold only |
| A1 | + mid-hold densify + door-band all-hold |
| A2 | + lateral shaping |
| Full | + demo warmup and decay |

CLI: `--midpoint_actor_train`, `--door_phase_all_hold`, `--lateral_shaping`, `--independent_team_episode`, `--trajectory_log`.

## 5. Play and visualization

```bash
./isaaclab.sh -p scripts/reinforcement_learning/harl/play.py \
  --algorithm mappo \
  --task Isaac-Multi-Agent-Flat-Unitree-Go2-CenterYard-Direct-v0 \
  --num_envs 16 \
  --dir <path_to_center_yard_checkpoint> \
  --debug
```

```bash
./isaaclab.sh -p tools/view_env_initial_static_state.py \
  --task Isaac-Multi-Agent-Flat-Unitree-Go2-CenterYard-Direct-v0
```

```bash
./isaaclab.sh -p scripts/tools/play_center_yard_imitation_demo.py
```

Regenerate LUT / demos:

```bash
python scripts/tools/generate_center_yard_pen_distance_lut.py
python scripts/tools/generate_center_yard_curriculum_door_entry_demo.py
python scripts/tools/generate_center_yard_curriculum_door_entry_demo_mirror.py
```

## 6. Unit tests (no Isaac Sim GUI)

```bash
python scripts/reinforcement_learning/harl/test_center_yard_imitation.py
python scripts/reinforcement_learning/harl/test_cooperation_skill_hold_patch.py
```

## 7. Hyperparameters

| Quantity | File |
|----------|------|
| 45 s, 2 m door, 1 Hz, 12 rays | `center_yard_training_cfg.py` |
| MAPPO lr / entropy / `std_y_coef` | `agents/harl_mappo_center_yard_cfg.yaml` |
| Door reward, arena size, imitation defaults | env cfg in `go2_multi_agent_center_yard.py` |
| Decision mask, hold, demo override | `isaac_lab_env_patch.py` |

YAML `env.state_type: FP` uses per-team rewards for GAE. `share_param: True` still shares the actor.

## 8. Repro checklist

- [ ] Isaac Sim 4.5 + HARL can run `train.py`
- [ ] Local Speed `actor_agent_robot_0.pt` / `robot_1.pt` path is valid
- [ ] `data/center_yard_pen_distance_lut.npz` is present
- [ ] Both demo npz files exist if `--imitation_warmup` is on
- [ ] `--num_envs` fits GPU memory (256 is the reference)
- [ ] After training, `best_model/actor_agent_cooperation_skill_0.pt` appears under your run dir

## 9. License

Isaac Lab BSD-3-Clause. Keep source copyright headers.
