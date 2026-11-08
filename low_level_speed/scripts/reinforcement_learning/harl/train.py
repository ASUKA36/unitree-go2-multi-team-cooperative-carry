# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train an algorithm."""

import argparse
import sys
import time

from huggingface_hub import snapshot_download

from isaaclab.app import AppLauncher
from isaaclab.utils import HF_POLICY_MAP, HF_REPO_ID, policies_summary

parser = argparse.ArgumentParser(
    description="Train an RL agent with HARL.",
    formatter_class=argparse.RawTextHelpFormatter,
    epilog=policies_summary(HF_POLICY_MAP),
)

parser.add_argument("--video", action="store_true", help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=500, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=20000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=1, help="Seed used for the environment")
parser.add_argument("--save_interval", type=int, default=None, help="How often to save the model")
parser.add_argument("--save_checkpoints", action="store_true", default=False, help="Whether or not to save checkpoints")
parser.add_argument(
    "--checkpoint_interval",
    type=int,
    default=200,
    help="How often to save a model checkpoint (episodes, episodes = num_envs*episode_length steps)",
)
parser.add_argument("--log_interval", type=int, default=None, help="How often to log outputs")
parser.add_argument("--exp_name", type=str, default="test", help="Name of the Experiment")
parser.add_argument("--num_env_steps", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument("--dir", type=str, default=None, help="folder with trained models")
parser.add_argument("--debug", action="store_true", help="whether to run in debug mode for visualization")
parser.add_argument(
    "--adversarial_training_mode",
    default="parallel",
    choices=["parallel", "ladder", "leapfrog"],
    help=(
        "the mode type for adversarial training,                     note on ladder training with teams that are"
        " composed of heterogeneous agents, the two teams must place the robots in the same order in their environment "
        "                    for ladder to work"
    ),
)
parser.add_argument(
    "--adversarial_training_iterations",
    default=50_000_000,
    type=int,
    help="the number of iterations to swap training for adversarial modes like ladder and leapfrog",
)

parser.add_argument(
    "--algorithm",
    type=str,
    default="happo",
    choices=["happo", "hatrpo", "haa2c", "mappo", "mappo_unshare", "happo_adv"],
    help="Algorithm name. Choose from: happo, hatrpo, haa2c, mappo, and mappo_unshare.",
)
parser.add_argument(
    "--load_starting_policy",
    action="store_true",
    help="If set, load the starting policy for this env from HuggingFace (if one exists).",
)
parser.add_argument(
    "--load_trained_policy",
    action="store_true",
    help="If set, load the trained policy for this env from HuggingFace (if one exists).",
)
parser.add_argument(
    "--trajectory_log",
    action="store_true",
    help="CenterYard: save top-down bar trajectory PNG every N completed episodes of env_0.",
)
parser.add_argument(
    "--trajectory_log_interval",
    type=int,
    default=50,
    help="CenterYard --trajectory_log: save one PNG every this many completed episodes of env_0.",
)
parser.add_argument(
    "--trajectory_log_subdir",
    type=str,
    default="trajectories",
    help="CenterYard --trajectory_log: subdirectory under the HARL run folder for PNG output.",
)
parser.add_argument(
    "--trajectory_log_pose_interval_s",
    type=float,
    default=2.0,
    help="CenterYard --trajectory_log: draw bar pose segment every this many seconds on PNG; <=0 disables.",
)
parser.add_argument(
    "--imitation_warmup",
    action="store_true",
    help="CenterYard: first N training episodes use prefab trajectories to override low-level bar commands.",
)
parser.add_argument(
    "--imitation_warmup_episodes",
    type=int,
    default=None,
    help="CenterYard --imitation_warmup: full-demo episodes (default: env cfg value).",
)
parser.add_argument(
    "--imitation_warmup_decay_episodes",
    type=int,
    default=None,
    help="CenterYard --imitation_warmup: linear decay episodes after warmup (default: env cfg value).",
)
parser.add_argument(
    "--imitation_trajectory_path",
    type=str,
    default="",
    help="CenterYard --imitation_warmup: optional .npz with keys commands (T,teams,4) and cooperation_skill_actions.",
)
parser.add_argument(
    "--imitation_trajectory_mirror_path",
    type=str,
    default="",
    help="CenterYard --imitation_warmup: optional mirror .npz; non-empty enables per-env dual trajectories.",
)
parser.add_argument(
    "--imitation_trajectory_dual_mode",
    type=str,
    default="",
    choices=["", "even_odd", "random"],
    help="CenterYard dual imitation: even_odd (stable per env slot) or random (resample on reset).",
)
parser.add_argument(
    "--independent_team_episode",
    action=argparse.BooleanOptionalAction,
    default=None,
    help=(
        "CenterYard: 单队 fall 是否仅终止该队（True，默认 cfg）；"
        "False 时任一队 fall/任务完成即整 env reset。"
    ),
)
parser.add_argument(
    "--log_dir",
    type=str,
    default=None,
    help="Override HARL logger.log_dir (default: yaml ``./results``).",
)
parser.add_argument(
    "--midpoint_actor_train",
    action=argparse.BooleanOptionalAction,
    default=None,
    help=(
        "CenterYard ablation: enable/disable mid-hold densify "
        "(``cooperation_skill_midpoint_actor_train_enabled``)."
    ),
)
parser.add_argument(
    "--door_phase_all_hold",
    action=argparse.BooleanOptionalAction,
    default=None,
    help=(
        "CenterYard ablation: enable/disable door-band all-hold actor steps "
        "(``door_cross_lateral_phase_actor_train_enabled``)."
    ),
)
parser.add_argument(
    "--lateral_shaping",
    action=argparse.BooleanOptionalAction,
    default=None,
    help=(
        "CenterYard ablation: enable/disable door-cross lateral shaping reward "
        "(``door_cross_lateral_abs_match_reward_enabled``)."
    ),
)


# Recording cameras for every vectorized environment is very memory-heavy in Isaac Sim.
# Keep this limit conservative to prevent process termination by the OS (OOM killer).
MAX_VIDEO_ENVS = 16

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video
if args_cli.video:
    if args_cli.num_envs is not None and args_cli.num_envs > MAX_VIDEO_ENVS:
        raise ValueError(
            f"--video with --num_envs={args_cli.num_envs} is likely to exceed GPU/system memory and be killed. "
            f"Use --num_envs <= {MAX_VIDEO_ENVS}, or disable --video during training and record with play.py."
        )
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import os
import sys
from pathlib import Path

_HARL_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_HARL_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_HARL_SCRIPT_DIR))

from harl.runners import RUNNER_REGISTRY

from isaac_lab_logger_patch import apply_isaac_lab_logger_patch
from isaac_lab_env_patch import apply_isaac_lab_env_patch

apply_isaac_lab_logger_patch()
apply_isaac_lab_env_patch()

from isaaclab.envs import DirectMARLEnvCfg, DirectRLEnvCfg, ManagerBasedRLEnvCfg

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.direct.go2_multi_agent.center_yard_training_cfg import sync_harl_episode_length_from_env_cfg
from isaaclab_tasks.utils.hydra import hydra_task_config

algorithm = args_cli.algorithm.lower()
agent_cfg_entry_point = f"harl_{algorithm}_cfg_entry_point"


def _configure_model_dir(args: dict, algo_args: dict) -> None:
    """Apply HF/local policy loading rules and set algo_args['train']['model_dir']."""
    task_name = args.get("task")
    provided_dir = bool(args.get("dir"))
    load_trained = bool(args.get("load_trained_policy"))
    load_starting = bool(args.get("load_starting_policy"))

    # mutual exclusivity:
    if load_trained and load_starting:
        raise ValueError("Cannot set both --load_trained_policy and --load_starting_policy.")
    if provided_dir and (load_trained or load_starting):
        raise ValueError("Cannot combine --dir with --load_trained_policy/--load_starting_policy.")

    # default: use --dir (if provided)
    if provided_dir:
        algo_args["train"]["model_dir"] = args["dir"]
        return

    # HF load
    if load_trained:
        entry = HF_POLICY_MAP.get(task_name, {})
        policy_location = entry.get("trained")
        if not policy_location:
            print("Sorry, a trained policy doesn't exist for this env.")
            return

        base = snapshot_download(
            repo_id=HF_REPO_ID,
            repo_type="dataset",
            revision="main",
            allow_patterns=[f"{policy_location}/**"],
        )
        algo_args["train"]["model_dir"] = os.path.join(base, policy_location)
        return

    if load_starting:
        entry = HF_POLICY_MAP.get(task_name, {})
        policy_location = entry.get("starting")
        if not policy_location:
            print("Sorry, a starting policy doesn't exist for this env.")
            return

        base = snapshot_download(
            repo_id=HF_REPO_ID,
            repo_type="dataset",
            revision="main",
            allow_patterns=[f"{policy_location}/**"],
        )
        algo_args["train"]["model_dir"] = os.path.join(base, policy_location)
        return

    # If nothing specified, leave whatever hydra config provides (or None).
    # This mirrors the old behavior where user might rely on the default model_dir in config.
    return


@hydra_task_config(args_cli.task, agent_cfg_entry_point)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: dict):

    args = args_cli.__dict__

    args["env"] = "isaaclab"

    args["algo"] = args["algorithm"]

    algo_args = agent_cfg

    algo_args["eval"]["use_eval"] = False
    # Keep Hydra/yaml values when CLI omits optional overrides (argparse uses None for "not set").
    if args["num_envs"] is not None:
        env_cfg.scene.num_envs = args["num_envs"]
    else:
        args["num_envs"] = int(env_cfg.scene.num_envs)
    algo_args["train"]["n_rollout_threads"] = args["num_envs"]
    if args["num_env_steps"] is not None:
        algo_args["train"]["num_env_steps"] = args["num_env_steps"]
    if args["save_interval"] is not None:
        algo_args["train"]["eval_interval"] = args["save_interval"]
    algo_args["train"]["save_checkpoints"] = args["save_checkpoints"]
    algo_args["train"]["checkpoint_interval"] = args["checkpoint_interval"]
    if args["log_interval"] is not None:
        algo_args["train"]["log_interval"] = args["log_interval"]
    if args["dir"] is not None:
        algo_args["train"]["model_dir"] = args["dir"]
    algo_args["seed"]["specify_seed"] = True
    algo_args["seed"]["seed"] = args["seed"]
    algo_args["algo"]["adversarial_training_mode"] = args["adversarial_training_mode"]
    algo_args["algo"]["adversarial_training_iterations"] = args["adversarial_training_iterations"]

    algo_args.setdefault("train", {})
    algo_args.setdefault("logger", {})
    if args_cli.log_dir:
        algo_args["logger"]["log_dir"] = str(args_cli.log_dir)
        print(f"[INFO] HARL logger.log_dir -> {algo_args['logger']['log_dir']}")
    _configure_model_dir(args, algo_args)

    # Ablation toggles must be applied before episode_length / actor-train-step sync.
    if (
        hasattr(env_cfg, "cooperation_skill_midpoint_actor_train_enabled")
        and args_cli.midpoint_actor_train is not None
    ):
        env_cfg.cooperation_skill_midpoint_actor_train_enabled = bool(args_cli.midpoint_actor_train)
        print(
            "[INFO] CenterYard mid-hold densify "
            f"(midpoint actor train) = {env_cfg.cooperation_skill_midpoint_actor_train_enabled}"
        )
    if (
        hasattr(env_cfg, "door_cross_lateral_phase_actor_train_enabled")
        and args_cli.door_phase_all_hold is not None
    ):
        env_cfg.door_cross_lateral_phase_actor_train_enabled = bool(args_cli.door_phase_all_hold)
        print(
            "[INFO] CenterYard door-band all-hold "
            f"= {env_cfg.door_cross_lateral_phase_actor_train_enabled}"
        )
    if (
        hasattr(env_cfg, "door_cross_lateral_abs_match_reward_enabled")
        and args_cli.lateral_shaping is not None
    ):
        env_cfg.door_cross_lateral_abs_match_reward_enabled = bool(args_cli.lateral_shaping)
        print(
            "[INFO] CenterYard lateral shaping "
            f"= {env_cfg.door_cross_lateral_abs_match_reward_enabled}"
        )

    sync_harl_episode_length_from_env_cfg(env_cfg, algo_args)

    env_args = {}
    env_args["task"] = args["task"]
    env_args["config"] = env_cfg
    hms_time = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
    run_log_dir = os.path.join(
        algo_args["logger"]["log_dir"],
        "isaaclab",
        args["task"],
        args["algorithm"],
        args["exp_name"],
        "-".join(["seed-{:0>5}".format(agent_cfg["seed"]["seed"]), hms_time]),
    )
    env_args["video_settings"] = {
        "video": bool(args["video"]),
        "video_length": args["video_length"],
        "video_interval": args["video_interval"],
        "log_dir": os.path.join(run_log_dir, "videos"),
    }

    if args_cli.trajectory_log and hasattr(env_cfg, "trajectory_log_enabled"):
        env_cfg.trajectory_log_enabled = True
        env_cfg.trajectory_log_interval = max(1, int(args_cli.trajectory_log_interval))
        env_cfg.trajectory_log_subdir = str(args_cli.trajectory_log_subdir)
        env_cfg.trajectory_log_dir = os.path.join(run_log_dir, str(args_cli.trajectory_log_subdir))
        if hasattr(env_cfg, "trajectory_log_pose_interval_s"):
            env_cfg.trajectory_log_pose_interval_s = float(args_cli.trajectory_log_pose_interval_s)

    if hasattr(env_cfg, "imitation_learning_enabled"):
        if args_cli.imitation_warmup:
            env_cfg.imitation_learning_enabled = True
            if args_cli.imitation_warmup_episodes is not None:
                env_cfg.imitation_learning_warmup_episodes = max(
                    1, int(args_cli.imitation_warmup_episodes)
                )
            else:
                env_cfg.imitation_learning_warmup_episodes = max(
                    1, int(getattr(env_cfg, "imitation_learning_warmup_episodes", 20))
                )
            if args_cli.imitation_warmup_decay_episodes is not None:
                env_cfg.imitation_learning_decay_episodes = max(
                    0, int(args_cli.imitation_warmup_decay_episodes)
                )
            else:
                env_cfg.imitation_learning_decay_episodes = max(
                    0, int(getattr(env_cfg, "imitation_learning_decay_episodes", 0))
                )
            if args_cli.imitation_trajectory_path:
                env_cfg.imitation_trajectory_path = str(args_cli.imitation_trajectory_path)
            if args_cli.imitation_trajectory_mirror_path:
                env_cfg.imitation_trajectory_mirror_path = str(args_cli.imitation_trajectory_mirror_path)
            if args_cli.imitation_trajectory_dual_mode:
                env_cfg.imitation_trajectory_dual_mode = str(args_cli.imitation_trajectory_dual_mode)
            dual = bool(getattr(env_cfg, "imitation_trajectory_mirror_path", ""))
            decay = int(getattr(env_cfg, "imitation_learning_decay_episodes", 0))
            decay_msg = (
                f" 之后 {decay} 轮线性减少 demo env 比例（1→0）。"
                if decay > 0
                else " 之后硬切换为纯策略。"
            )
            print(
                f"[INFO] CenterYard 模仿学习 warmup：前 {env_cfg.imitation_learning_warmup_episodes} 轮"
                f" 全部 env 走 demo；{decay_msg}"
                " demo / 策略按 env 槽位划分（非动作插值）；观测与奖励不变。"
                + (
                    f" 双轨迹 per-env 模式={getattr(env_cfg, 'imitation_trajectory_dual_mode', 'even_odd')}。"
                    if dual
                    else ""
                )
                + (
                    " demo mix>0 时全部 env 步纳入 actor PPO。"
                    if bool(getattr(env_cfg, "imitation_warmup_all_steps_actor_train", True))
                    else ""
                )
            )
            if bool(getattr(env_cfg, "imitation_warmup_tune_enabled", False)):
                print(
                    "[INFO] CenterYard warmup 专用超参（全 demo 阶段）："
                    f" actor_lr={float(getattr(env_cfg, 'imitation_warmup_actor_lr', 0.0)):g}"
                    f" critic_lr={float(getattr(env_cfg, 'imitation_warmup_critic_lr', 0.0)):g}"
                    f" entropy={float(getattr(env_cfg, 'imitation_warmup_entropy_coef', 0.0)):g}"
                    f" clip={float(getattr(env_cfg, 'imitation_warmup_clip_param', 0.0)):g}"
                    "；decay 起恢复 harl yaml 基线。"
                )
        else:
            # CenterYard cfg 默认 imitation_learning_enabled=True；仅 --imitation_warmup 时启用
            env_cfg.imitation_learning_enabled = False
            print("[INFO] CenterYard 模仿学习 warmup：关闭（需要预热请加 --imitation_warmup）。")

    if (
        hasattr(env_cfg, "independent_team_episode")
        and args_cli.independent_team_episode is not None
    ):
        env_cfg.independent_team_episode = bool(args_cli.independent_team_episode)
        if env_cfg.independent_team_episode:
            print(
                "[INFO] CenterYard independent_team_episode=True："
                "单队 fall 仅终止该队，另一队继续直至两队均 done 或 timeout。"
            )
        else:
            print(
                "[INFO] CenterYard independent_team_episode=False："
                "任一队 fall 或任务完成即整 env reset（两队同步终止）。"
            )

    if bool(getattr(env_cfg, "reset_action_std_boost_enabled", False)) or bool(
        getattr(env_cfg, "reset_action_noise_enabled", False)
    ):
        n_dec = int(
            getattr(
                env_cfg,
                "reset_action_std_boost_decisions",
                getattr(env_cfg, "reset_action_noise_decisions", 0),
            )
        )
        scale = float(getattr(env_cfg, "reset_action_std_scale", 2.0))
        print(
            "[INFO] CenterYard reset 探索增强：前"
            f" {n_dec} 个决策步策略 std×{scale:g}（DiagGaussian 内采样；"
            "collect/update 同一分布；demo 槽位除外）。"
        )

    env_args["headless"] = args["headless"]
    env_args["debug"] = args["debug"]
    env_args["state_type"] = str(agent_cfg.get("env", {}).get("state_type", "EP"))

    # create runner

    runner = RUNNER_REGISTRY[args["algo"]](args, algo_args, env_args)
    runner.run()
    runner.close()


if __name__ == "__main__":
    main()  # type: ignore
    simulation_app.close()
