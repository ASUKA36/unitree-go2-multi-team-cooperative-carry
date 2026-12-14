# Unitree Go2 Multi-Team Cooperative Carry

Hierarchical MAPPO overlays for **multi-team Unitree Go2 cooperative bar carrying** in Isaac Lab + HARL.

Two Go2 robots per team lift a half-round log. A frozen **low-level** policy tracks bar velocity at 50 Hz. A **high-level** policy (one agent per team, 1 Hz) outputs a 3-D cooperation skill, decoded into bar commands, so two teams can carry their logs through a gated mid-wall.

This repository is **not** a full Isaac Lab install. Overlay the packages onto a working [IsaacLab-HARL](https://github.com/DIRECTLab/IsaacLab-HARL) tree (Isaac Sim / Isaac Lab 4.5 + the modified HARL fork).

## Demos

Play the clips in the browser: [demo page](https://asuka36.github.io/unitree-go2-multi-team-cooperative-carry/demos/).

| Clip | What it shows |
|------|----------------|
| [Cooperative carry](https://asuka36.github.io/unitree-go2-multi-team-cooperative-carry/demos/#carry) | CenterYard task: a demo of the successfully trained policy; two teams carry their logs from the south side through the mid-wall door (45 s). |
| [Low-level control](https://asuka36.github.io/unitree-go2-multi-team-cooperative-carry/demos/#low-level) | Speed task: Go2 pairs carry a half-round log and track bar velocity on a flat plane (41 s). |

## Packages

| Folder | Role | Gym task |
|--------|------|----------|
| [`low_level_speed`](low_level_speed/) | Joint-level body control: track bar `v_forward`, `omega_yaw`, `v_along`, `z` | `Isaac-Multi-Agent-Flat-Unitree-Go2-Speed-Direct-v0` |
| [`high_level_center_yard`](high_level_center_yard/) | Team-level door crossing with frozen Speed actors | `Isaac-Multi-Agent-Flat-Unitree-Go2-CenterYard-Direct-v0` |

Train **low-level first**, then point CenterYard `pretrained_body_control_dir` at the Speed `best_model`.

```text
High-level MAPPO (1 Hz, one agent per team)
    -> 3-D action (vx, vy, vyaw)
           -> bar command (v_forward, omega_yaw, v_along, z)
                  -> frozen Speed MAPPO (50 Hz)
                         -> 12-D joint action -> Go2 actuators
```

- Low-level scene: infinite plane, two Go2 robots, one procedurally meshed log.
- High-level scene: 15 m arena, east-west mid wall, 2 m door, two teams on the south side.

Per-package details: [`low_level_speed/README.md`](low_level_speed/README.md), [`high_level_center_yard/README.md`](high_level_center_yard/README.md).

## Requirements

- Conda env `env_isaaclab`
- Isaac Sim / Isaac Lab **4.5.0**
- HARL fork: https://github.com/DIRECTLab/HARL
- NVIDIA GPU

```bash
./isaaclab.sh -c
conda activate env_isaaclab
./isaaclab.sh -i
pip install isaacsim[all]==4.5.0 --extra-index-url https://pypi.nvidia.com
pip install isaacsim[extscache]==4.5.0 --extra-index-url https://pypi.nvidia.com
```

## How to use

### 1. Overlay onto IsaacLab-HARL

From an IsaacLab-HARL clone, copy matching relative paths. High-level includes the CenterYard env plus the shared HARL train/play scripts; overlay it **after** (or instead of) copying only the Speed env files.

```bash
# example: copy high-level (env + train/play) onto IsaacLab-HARL
cp -r high_level_center_yard/source/.   /path/to/IsaacLab-HARL/source/
cp -r high_level_center_yard/scripts/.  /path/to/IsaacLab-HARL/scripts/
cp -r high_level_center_yard/tools/.    /path/to/IsaacLab-HARL/tools/

# Speed env (if you train low-level on a tree that does not already have it)
cp -r low_level_speed/source/.          /path/to/IsaacLab-HARL/source/
```

On Windows, copy the same folders in Explorer or with `robocopy`.

If IsaacLab-HARL already has a full `go2_multi_agent/__init__.py` that registers both tasks, **do not** replace it with a package's slim `__init__.py`. Merge only the env modules and YAML configs.

After overlay, `import isaaclab_tasks` should register the gym ids above.

### 2. Train low-level Speed

Run from the **IsaacLab-HARL repository root**:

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

Lower `--num_envs` if VRAM is tight. Checkpoints appear under `scripts/reinforcement_learning/harl/results/.../best_model/` (`actor_agent_robot_0.pt`, `actor_agent_robot_1.pt`).

Play:

```bash
./isaaclab.sh -p scripts/reinforcement_learning/harl/play.py \
  --algorithm mappo \
  --task Isaac-Multi-Agent-Flat-Unitree-Go2-Speed-Direct-v0 \
  --num_envs 16 \
  --dir <path_to_seed_or_best_model> \
  --debug
```

### 3. Train high-level CenterYard

Set `Go2MultiAgentCenterYardFlatEnvCfg.pretrained_body_control_dir` (or `DEFAULT_GO2_BODY_CHECKPOINT_DIR` in `go2_pretrained_body_control.py`) to the Speed `best_model` directory so the loader finds `actor_agent_robot_0.pt`.

```bash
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

Omit `--imitation_warmup` for pure RL. Unshared actors: `--algorithm mappo_unshare`.

Play:

```bash
./isaaclab.sh -p scripts/reinforcement_learning/harl/play.py \
  --algorithm mappo \
  --task Isaac-Multi-Agent-Flat-Unitree-Go2-CenterYard-Direct-v0 \
  --num_envs 16 \
  --dir <path_to_center_yard_checkpoint> \
  --debug
```

Optional ablation batch (see the high-level README):

```bash
./scripts/reinforcement_learning/harl/run_center_yard_ablation.sh
```

## License

Isaac Lab BSD-3-Clause. Keep source copyright headers.
