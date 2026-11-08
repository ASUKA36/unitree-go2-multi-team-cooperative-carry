# Low-level control: Go2 Speed (bar-velocity tracking)

Two Unitree Go2 robots carry a half-round log. **MAPPO** trains joint-level body control so the log tracks sampled commands (normal speed, along-axis speed, yaw rate, height). CenterYard loads this task's `best_model` as a frozen low-level controller.

Gym id:

```text
Isaac-Multi-Agent-Flat-Unitree-Go2-Speed-Direct-v0
```

## 1. Task

| Item | Value |
|------|--------|
| Robots | 2 x Unitree Go2 (12 joints each) |
| HARL agents | `robot_0`, `robot_1` (shared MAPPO actor) |
| Action | 12-D joint-position increment (`action_scale=0.25`) |
| Observation | proprio 13 + 3x12 + task 11 = 60 |
| Control step | `sim.dt=1/200`, `decimation=4` -> 50 Hz |
| Episode | 30 s -> HARL `episode_length=1500` |
| Scene | infinite plane; log mesh is generated in code (not a USD level) |

Command vector (4-D): `v_forward` (normal to log axis), `omega_yaw`, `v_along` (along log axis), `z` (target height). Training resamples straight / lateral / yaw / stand-still modes.

## 2. Layout (relative to this folder)

```text
source/isaaclab_tasks/isaaclab_tasks/direct/go2_multi_agent/
  __init__.py                      # Speed gym registration
  go2_multi_agent_speed.py         # env, scene, rewards
  three_team_bar.py                # MeshHalfRoundLogCfg
  center_yard_training_cfg.py      # imported by train.py / play.py
  agents/
    __init__.py
    harl_mappo_cfg.yaml            # MAPPO hyperparameters
source/isaaclab_assets/isaaclab_assets/robots/unitree.py
scripts/reinforcement_learning/harl/
  train.py
  play.py
  isaac_lab_env_patch.py
  isaac_lab_logger_patch.py
  test_isaac_lab_env_patch.py
tools/view_env_initial_static_state.py
```

Go2 USD (Nucleus):

```text
{ISAACLAB_NUCLEUS_DIR}/Robots/Unitree/Go2/go2.usd
```

Plane and log spawn live in `Go2MultiAgentSpeedFlatEnvCfg`.

## 3. Overlay onto IsaacLab-HARL

1. Install conda, Isaac Lab 4.5, Isaac Sim, and HARL using the parent IsaacLab-HARL README.
2. Copy this folder's `source/`, `scripts/`, and `tools/` onto the IsaacLab-HARL repo root (same relative paths).
3. If the target already has a full `go2_multi_agent/__init__.py` (CenterYard and other tasks), **do not** replace it with this slim file. Only update `go2_multi_agent_speed.py`, `three_team_bar.py`, and `harl_mappo_cfg.yaml`.

After overlay, `import isaaclab_tasks` should register the Speed gym id.

## 4. Train

From the IsaacLab-HARL **repository root**:

```bash
conda activate env_isaaclab
./isaaclab.sh -p scripts/reinforcement_learning/harl/train.py \
  --algorithm mappo \
  --task Isaac-Multi-Agent-Flat-Unitree-Go2-Speed-Direct-v0 \
  --num_envs 256 \
  --num_env_steps 10000000 \
  --seed 1 \
  --save_interval 25 \
  --save_checkpoints \
  --checkpoint_interval 200 \
  --log_interval 1 \
  --exp_name go2_speed \
  --headless
```

Lower `--num_envs` to 64 or 128 if VRAM is tight. YAML defaults: `episode_length: 1500`, `hidden_sizes: [128, 128]`, `share_param: True`.

Outputs:

```text
scripts/reinforcement_learning/harl/results/isaaclab/Isaac-Multi-Agent-Flat-Unitree-Go2-Speed-Direct-v0/mappo/<exp_name>/seed-.../
  best_model/actor_agent_robot_0.pt
  best_model/actor_agent_robot_1.pt
  best_model/critic_agent.pt
```

```bash
tensorboard --logdir scripts/reinforcement_learning/harl/results
```

## 5. Play

```bash
./isaaclab.sh -p scripts/reinforcement_learning/harl/play.py \
  --algorithm mappo \
  --task Isaac-Multi-Agent-Flat-Unitree-Go2-Speed-Direct-v0 \
  --num_envs 16 \
  --dir <path_to_seed_or_best_model> \
  --debug
```

Inspect the reset pose (zero action):

```bash
./isaaclab.sh -p tools/view_env_initial_static_state.py \
  --task Isaac-Multi-Agent-Flat-Unitree-Go2-Speed-Direct-v0 \
  --num-envs 1
```

## 6. Hand-off to high-level

Give CenterYard the whole `best_model/` directory (at least both `actor_agent_robot_*.pt`) via `pretrained_body_control_dir`.

## 7. Where to edit

- Rewards and command sampling: `Go2MultiAgentSpeedFlatEnvCfg` in `go2_multi_agent_speed.py`
- Spawn pose, log length 2 m, radius 0.10 m, mass 8 kg: same cfg
- MAPPO: `agents/harl_mappo_cfg.yaml`
- Go2 DC-motor actuator (effort 23.5): `UNITREE_GO2_CFG` in `unitree.py`

## 8. License

Isaac Lab BSD-3-Clause. Keep source copyright headers.
