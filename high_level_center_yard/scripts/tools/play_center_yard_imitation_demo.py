#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""在仿真中回放 CenterYard 模仿学习预制轨迹（无需加载 HARL 策略）。

默认回放两队进门 demo；GUI 默认从场地中心正上方俯视，并可导出轨迹俯视图 PNG /
可播放 H.264 视频（``--video``，手动抓帧写入，避免黑屏）。

仓库根目录::

    ./isaaclab.sh -p scripts/tools/play_center_yard_imitation_demo.py
    ./isaaclab.sh -p scripts/tools/play_center_yard_imitation_demo.py --debug
    ./isaaclab.sh -p scripts/tools/play_center_yard_imitation_demo.py --save-trajectory-png
    ./isaaclab.sh -p scripts/tools/play_center_yard_imitation_demo.py \\
        --video --headless --episodes 1
    ./isaaclab.sh -p scripts/tools/play_center_yard_imitation_demo.py \\
        --video --video-resolution 1920x1080 --rendering_mode quality
    ./isaaclab.sh -p scripts/tools/play_center_yard_imitation_demo.py \\
        --video --rendering_mode balanced   # 若 quality 卡住可降级
    ./isaaclab.sh -p scripts/tools/play_center_yard_imitation_demo.py --debug --num-envs 16
    ./isaaclab.sh -p scripts/tools/play_center_yard_imitation_demo.py --debug --quiet --num-envs 16
    ./isaaclab.sh -p scripts/tools/play_center_yard_imitation_demo.py --log-decisions --env-id 0
    ./isaaclab.sh -p scripts/tools/play_center_yard_imitation_demo.py \\
        --trajectory data/center_yard_curriculum_two_team_door_entry_demo.npz \\
        --num-envs 8 --headless --episodes 3 --save-trajectory-png
    ./isaaclab.sh -p scripts/tools/play_center_yard_imitation_demo.py --debug \\
        --trajectory data/center_yard_curriculum_two_team_door_entry_demo_mirror.npz
    ./isaaclab.sh -p scripts/tools/play_center_yard_imitation_demo.py --debug --dual --num-envs 2 \\
        --log-decisions --log-all-envs
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

_DEFAULT_TASK = "Isaac-Multi-Agent-Flat-Unitree-Go2-CenterYard-Direct-v0"
_DEFAULT_TRAJECTORY = "data/center_yard_curriculum_two_team_door_entry_demo.npz"
_DEFAULT_MIRROR_TRAJECTORY = "data/center_yard_curriculum_two_team_door_entry_demo_mirror.npz"

# 阶段标签与 generate_center_yard_curriculum_door_entry_demo.py 同步
def _load_demo_phase_maps():
    import importlib.util

    gen_path = Path(__file__).resolve().parent / "generate_center_yard_curriculum_door_entry_demo.py"
    spec = importlib.util.spec_from_file_location("center_yard_door_demo_gen", gen_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    period = mod.center_yard_cooperation_skill_period_steps()
    num_decisions = mod.center_yard_curriculum_decisions_per_episode()
    _, _, t0, t1 = mod.build_two_team_door_entry_trajectory(num_decisions)
    return t0, t1, mod.phase_label_for_team


def _team_phase_label(decision_idx: int, team_idx: int, phases, label_fn) -> str:
    if decision_idx < phases["fwd"][0]:
        return f"T{team_idx}:等候"
    return label_fn(team_idx, decision_idx, phases)


def _phase_label(decision_idx: int, num_teams: int, phase_ctx) -> str:
    if num_teams != 2 or phase_ctx is None:
        return f"decision {decision_idx}"
    t0, t1, label_fn = phase_ctx
    return f"{_team_phase_label(decision_idx, 0, t0, label_fn)} | {_team_phase_label(decision_idx, 1, t1, label_fn)}"


def _configure_quiet_omni_logging() -> None:
    """压低 Omniverse/Isaac Sim 控制台 Warning（含退出时的 Replicator/Fabric 卸载噪声）。"""
    try:
        import carb

        settings = carb.settings.get_settings()
        for key in ("/log/level", "/log/fileLogLevel", "/log/outputStreamLevel"):
            settings.set(key, "error")
    except Exception:
        pass


def _shutdown_demo(env, simulation_app) -> None:
    if env is not None:
        try:
            env.unwrapped.set_debug_vis(False)
        except Exception:
            pass
        try:
            env.close()
        except Exception:
            pass
    try:
        simulation_app.close()
    except Exception:
        pass


def _prepend_repo_source() -> None:
    repo = Path(__file__).resolve().parents[2]
    ext = repo / "source" / "isaaclab_tasks"
    if ext.is_dir() and str(ext) not in sys.path:
        sys.path.insert(0, str(ext))


def _sync_center_yard_geometry(task: str, env_cfg) -> None:
    if "CenterYard" not in task:
        return
    from isaaclab_tasks.direct.go2_multi_agent.go2_multi_agent_center_yard import _sync_center_yard_geometry

    _sync_center_yard_geometry(env_cfg)


def _demo_actions_for_step(
    trajectory,
    step_in_episode: int,
    period_steps: int,
    num_envs: int,
    num_teams: int,
    device: str,
    agent_ids: list[str],
    held_demo,
    env_use_mirror=None,
):
    import torch

    if step_in_episode % period_steps == 0 or held_demo is None:
        decision_idx = (step_in_episode // period_steps) % trajectory.num_decisions
        idx = torch.full((num_envs,), decision_idx, dtype=torch.long, device=device)
        kwargs = {}
        if env_use_mirror is not None and getattr(trajectory, "is_dual", False):
            kwargs["env_use_mirror"] = env_use_mirror
        held_demo = trajectory.cooperation_skill_actions_for_decision(
            idx, torch.device(device), **kwargs
        )

    actions = {agent_ids[t]: held_demo[:, t, :].clone() for t in range(num_teams)}
    decision_idx = (step_in_episode // period_steps) % trajectory.num_decisions
    return actions, decision_idx, held_demo


def _apply_top_down_camera(env, *, height: float, env_id: int = 0, focal_length: float = 48.0) -> None:
    """正上方俯视场地中心，并用世界 +Y 作为画面朝上，避免 look-at 万向节导致绕 Z 偏转 45°。"""
    import numpy as np

    u = env.unwrapped
    origin = u.scene.env_origins[int(env_id)].detach().cpu().numpy()
    eye_w = (float(origin[0]), float(origin[1]), float(origin[2] + height))
    lookat_w = (float(origin[0]), float(origin[1]), float(origin[2]))
    # cfg 里仍存相对 origin 的 eye/lookat，便于 UI
    eye_local = (0.0, 0.0, float(height))
    lookat_local = (0.0, 0.0, 0.0)
    if hasattr(u.cfg, "viewer"):
        u.cfg.viewer.origin_type = "env"
        u.cfg.viewer.env_index = int(env_id)
        u.cfg.viewer.eye = eye_local
        u.cfg.viewer.lookat = lookat_local

    cam_path = str(getattr(getattr(u.cfg, "viewer", None), "cam_prim_path", "/OmniverseKit_Persp"))
    try:
        from pxr import Gf, UsdGeom
        import omni.usd

        stage = omni.usd.get_context().get_stage()
        prim = stage.GetPrimAtPath(cam_path)
        if not prim.IsValid():
            raise RuntimeError(f"camera prim missing: {cam_path}")

        # SetLookAt 生成 world→camera；取逆得到 camera→world 写入 Xform
        # up=(0,1,0)：俯视时画面上方=世界 +Y，右方=世界 +X（不会出现 45° 歪斜）
        view = Gf.Matrix4d()
        view.SetLookAt(Gf.Vec3d(*eye_w), Gf.Vec3d(*lookat_w), Gf.Vec3d(0.0, 1.0, 0.0))
        world = view.GetInverse()

        xformable = UsdGeom.Xformable(prim)
        xformable.ClearXformOpOrder()
        xformable.AddTransformOp().Set(world)

        # 拉长焦距，俯视更接近正交、畸变更小
        if prim.IsA(UsdGeom.Camera):
            cam = UsdGeom.Camera(prim)
            cam.GetFocalLengthAttr().Set(float(focal_length))

        # 同步 ViewportCameraController 缓存，避免别处又改回歪斜视角
        vcc = getattr(u, "viewport_camera_controller", None)
        if vcc is not None:
            vcc.cfg.origin_type = "env"
            vcc.cfg.env_index = int(env_id)
            vcc.viewer_origin = u.scene.env_origins[int(env_id)].detach().clone()
            vcc.default_cam_eye = np.asarray(eye_local, dtype=np.float64)
            vcc.default_cam_lookat = np.asarray(lookat_local, dtype=np.float64)

        return
    except Exception as exc:
        # 回退：旧 set_camera_view（仍可能有 roll，但至少能拍）
        print(f"[demo] WARNING: USD top-down camera failed ({exc}); fallback set_camera_view", flush=True)
        u.sim.set_camera_view(eye=eye_w, target=lookat_w, camera_prim_path=cam_path)


def _enable_trajectory_png_log(env, output_dir: Path, *, env_id: int = 0, interval: int = 1) -> None:
    """开启 CenterYard 轨迹俯视图 PNG 导出（与 train --trajectory_log 同一套）。"""
    u = env.unwrapped
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    u.cfg.trajectory_log_enabled = True
    u.cfg.trajectory_log_dir = str(out)
    u.cfg.trajectory_log_interval = max(1, int(interval))
    u.cfg.trajectory_log_env_index = int(env_id)
    u._trajectory_log_enabled = True
    u._trajectory_log_dir = out
    u._trajectory_log_interval = max(1, int(interval))
    u._trajectory_log_env_index = int(env_id)
    u._trajectory_global_episode = 0
    u._trajectory_buffer = []
    print(f"[demo] 轨迹俯视图 PNG → {out}（每 {u._trajectory_log_interval} 局）")


def _parse_resolution(text: str) -> tuple[int, int]:
    raw = str(text).lower().replace("*", "x").replace(",", "x")
    if "x" not in raw:
        raise ValueError(f"invalid resolution {text!r}; expected WIDTHxHEIGHT, e.g. 1920x1080")
    w_s, h_s = raw.split("x", 1)
    w, h = int(w_s), int(h_s)
    if w < 64 or h < 64:
        raise ValueError(f"resolution too small: {w}x{h}")
    return w, h


def _frame_is_black(frame, mean_thresh: float = 1.5) -> bool:
    import numpy as np

    if frame is None:
        return True
    arr = np.asarray(frame)
    if arr.size == 0:
        return True
    return float(arr.mean()) < float(mean_thresh)


class DemoVideoWriter:
    """抓取 rgb_array：写视频，并按固定时间间隔把 PNG 帧存到 ``{stem}.webm/`` 文件夹。"""

    def __init__(
        self,
        env,
        *,
        video_dir: Path,
        name_prefix: str = "center_yard_demo",
        fps: int | None = None,
        frame_stride: int = 1,
        formats: tuple[str, ...] = ("webm", "mp4"),
        snapshot_interval_s: float = 0.5,
        quiet: bool = False,
    ):
        import numpy as np

        self.env = env
        self.u = env.unwrapped
        self.video_dir = Path(video_dir).expanduser().resolve()
        self.video_dir.mkdir(parents=True, exist_ok=True)
        self.name_prefix = str(name_prefix)
        self.fps = max(1, int(fps if fps is not None else round(1.0 / float(self.u.step_dt))))
        self.frame_stride = max(1, int(frame_stride))
        self.formats = tuple(f.lower().lstrip(".") for f in formats) or ("webm",)
        self.quiet = bool(quiet)
        self._frames: list = []
        self._step_count = 0
        self._episode_idx = 0
        self._warmed = False
        self._np = np
        # 每 snapshot_interval_s 存一张 PNG（按控制步换算）
        step_dt = float(self.u.step_dt)
        self.snapshot_interval_s = max(0.0, float(snapshot_interval_s))
        self._snapshot_every_steps = (
            max(1, int(round(self.snapshot_interval_s / step_dt)))
            if self.snapshot_interval_s > 0.0
            else 0
        )
        self._snapshot_dir: Path | None = None
        self._snapshot_count = 0
        self.u.metadata["render_fps"] = self.fps
        if not self.quiet:
            print(
                f"[demo] DemoVideoWriter → {self.video_dir}  "
                f"fps={self.fps} stride={self.frame_stride}  formats={list(self.formats)}  "
                f"prefix={self.name_prefix}",
                flush=True,
            )
            if self._snapshot_every_steps > 0:
                print(
                    f"[demo] PNG snapshots every {self.snapshot_interval_s:.2f}s "
                    f"({self._snapshot_every_steps} steps) → {{prefix}}-episode-N.webm/",
                    flush=True,
                )

    def _ensure_episode_dir(self) -> Path:
        """``results/.../center_yard_demo-episode-0.webm/`` 作为本局输出文件夹。"""
        if self._snapshot_dir is None:
            stem = f"{self.name_prefix}-episode-{self._episode_idx}"
            # 文件夹名带 .webm，帧与视频都放在里面
            self._snapshot_dir = self.video_dir / f"{stem}.webm"
            if self._snapshot_dir.exists() and self._snapshot_dir.is_file():
                # 旧版把同名路径写成了文件，挪走以免无法建目录
                backup = self._snapshot_dir.with_name(self._snapshot_dir.name + ".file.bak")
                self._snapshot_dir.rename(backup)
                if not self.quiet:
                    print(f"[demo] moved old webm file aside → {backup}", flush=True)
            self._snapshot_dir.mkdir(parents=True, exist_ok=True)
            try:
                import os

                os.chmod(self._snapshot_dir, 0o755)
            except Exception:
                pass
            if not self.quiet:
                print(f"[demo] episode output dir → {self._snapshot_dir}", flush=True)
        return self._snapshot_dir

    def warmup(self, max_tries: int = 60) -> bool:
        """反复 render 直到拿到非黑帧（RTX/Replicator 冷启动常需数十帧）。"""
        self._ensure_episode_dir()
        for i in range(max(1, int(max_tries))):
            frame = self.capture_frame(force=True)
            if not _frame_is_black(frame):
                self._warmed = True
                if not self.quiet:
                    print(f"[demo] video warmup ok after {i + 1} renders  mean={float(frame.mean()):.1f}", flush=True)
                return True
            if not self.quiet and (i == 0 or (i + 1) % 10 == 0):
                print(f"[demo] video warmup… {i + 1}/{max_tries} (still black)", flush=True)
        if not self.quiet:
            print("[demo] WARNING: video warmup still black; will keep trying while stepping", flush=True)
        return False

    def capture_frame(self, *, force: bool = False):
        self.u.sim.render()
        frame = self.u.render(recompute=True)
        if frame is None:
            return None
        arr = self._np.asarray(frame)
        if arr.ndim == 3 and arr.shape[-1] > 3:
            arr = arr[:, :, :3]
        if force or not _frame_is_black(arr):
            return arr
        for _ in range(3):
            self.u.sim.render()
            frame = self.u.render(recompute=True)
            arr = self._np.asarray(frame)
            if arr.ndim == 3 and arr.shape[-1] > 3:
                arr = arr[:, :, :3]
            if not _frame_is_black(arr):
                return arr
        return arr

    def _save_snapshot_png(self, frame) -> Path | None:
        if self._snapshot_every_steps <= 0:
            return None
        out_dir = self._ensure_episode_dir()
        t_s = (self._step_count - 1) * float(self.u.step_dt)
        # frame_000000_t0.000s.png
        name = f"frame_{self._snapshot_count:06d}_t{t_s:07.3f}s.png"
        path = out_dir / name
        try:
            from PIL import Image
            import os

            Image.fromarray(frame).save(path)
            os.chmod(path, 0o644)
            self._snapshot_count += 1
            if not self.quiet and (self._snapshot_count == 1 or self._snapshot_count % 10 == 0):
                print(f"[demo] snapshot {self._snapshot_count}: {path.name}", flush=True)
            return path
        except Exception as exc:
            print(f"[demo] ERROR saving snapshot {path}: {exc}", flush=True)
            return None

    def on_step(self) -> None:
        self._step_count += 1
        need_video = (self._step_count - 1) % self.frame_stride == 0
        need_snap = (
            self._snapshot_every_steps > 0
            and (self._step_count - 1) % self._snapshot_every_steps == 0
        )
        if not need_video and not need_snap:
            return

        frame = self.capture_frame()
        if frame is None:
            return
        if _frame_is_black(frame):
            if not self._warmed:
                return
            return
        self._warmed = True
        h, w = int(frame.shape[0]), int(frame.shape[1])
        h2, w2 = h - (h % 2), w - (w % 2)
        if h2 != h or w2 != w:
            frame = frame[:h2, :w2]

        if need_snap:
            self._save_snapshot_png(frame)

        if need_video:
            self._frames.append(frame.copy())

    def close_episode(self) -> list[Path]:
        written: list[Path] = []
        out_dir = self._ensure_episode_dir()
        stem = f"{self.name_prefix}-episode-{self._episode_idx}"

        if self._frames:
            preview = out_dir / f"{stem}-preview.png"
            try:
                from PIL import Image
                import os

                Image.fromarray(self._frames[len(self._frames) // 2]).save(preview)
                os.chmod(preview, 0o644)
                written.append(preview)
            except Exception:
                pass

            for fmt in self.formats:
                out = out_dir / f"{stem}.{fmt}"
                try:
                    self._write_video(out, self._frames, self.fps, fmt)
                    written.append(out)
                    if not self.quiet:
                        print(
                            f"[demo] wrote {fmt.upper()}: {out}  frames={len(self._frames)}  "
                            f"duration≈{len(self._frames) / self.fps:.1f}s",
                            flush=True,
                        )
                        if fmt == "webm":
                            print(
                                "[demo] 请用 Totem/浏览器打开 .webm（系统默认播放器通常无法播 H.264 mp4/avi）",
                                flush=True,
                            )
                except Exception as exc:
                    print(f"[demo] ERROR writing {out}: {exc}", flush=True)
                    import traceback

                    traceback.print_exc()
        elif not self.quiet:
            print("[demo] WARNING: no non-black frames for video encode", flush=True)

        if not self.quiet:
            print(
                f"[demo] PNG snapshots: {self._snapshot_count} files in {out_dir}",
                flush=True,
            )

        # 再复制一份到 /tmp（ASCII 路径），并确保可读
        for path in list(written):
            if path.suffix.lower() in {".avi", ".mp4", ".webm", ".ogv", ".png"}:
                try:
                    import os

                    os.chmod(path, 0o644)
                except Exception:
                    pass
                if path.suffix.lower() in {".avi", ".mp4", ".webm", ".ogv"}:
                    ascii_copy = Path("/tmp") / path.name
                    try:
                        import shutil
                        import os

                        shutil.copyfile(path, ascii_copy)
                        os.chmod(ascii_copy, 0o644)
                        if not self.quiet:
                            print(f"[demo] ASCII copy → {ascii_copy}", flush=True)
                    except Exception:
                        pass

        self._frames = []
        self._episode_idx += 1
        self._step_count = 0
        self._snapshot_dir = None
        self._snapshot_count = 0
        return written

    @staticmethod
    def _write_video(path: Path, frames: list, fps: int, fmt: str) -> None:
        """写到 /tmp（正确后缀）再复制到目标，并 chmod 644。

        - webm/VP8：Ubuntu Totem 默认可播（本机无 H.264 gstreamer 插件）
        - mp4/H.264：其他播放器
        - avi/mpeg4：兼容备份
        """
        import os
        import shutil
        import tempfile

        import imageio.v2 as imageio

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fmt = fmt.lower().lstrip(".")
        suffix = f".{fmt}"

        fd, tmp_name = tempfile.mkstemp(prefix="center_yard_demo_", suffix=suffix, dir="/tmp")
        os.close(fd)
        # mkstemp 默认 0600，必须放开，否则复制后用户打不开
        os.chmod(tmp_name, 0o644)
        tmp = Path(tmp_name)
        writer = None
        try:
            if fmt == "webm":
                writer = imageio.get_writer(
                    str(tmp),
                    fps=int(fps),
                    codec="libvpx",
                    format="FFMPEG",
                    output_params=[
                        "-b:v",
                        "6M",
                        "-crf",
                        "8",
                        "-deadline",
                        "good",
                        "-cpu-used",
                        "2",
                        "-auto-alt-ref",
                        "0",
                    ],
                    macro_block_size=1,
                )
            elif fmt == "avi":
                writer = imageio.get_writer(
                    str(tmp),
                    fps=int(fps),
                    codec="mpeg4",
                    format="FFMPEG",
                    output_params=["-q:v", "2"],
                    macro_block_size=1,
                )
            elif fmt == "mp4":
                writer = imageio.get_writer(
                    str(tmp),
                    fps=int(fps),
                    codec="libx264",
                    format="FFMPEG",
                    pixelformat="yuv420p",
                    output_params=[
                        "-profile:v",
                        "high",
                        "-level",
                        "4.1",
                        "-movflags",
                        "+faststart",
                        "-crf",
                        "14",
                        "-preset",
                        "slow",
                    ],
                    macro_block_size=1,
                )
            elif fmt == "ogv":
                writer = imageio.get_writer(
                    str(tmp),
                    fps=int(fps),
                    codec="libtheora",
                    format="FFMPEG",
                    output_params=["-q:v", "8"],
                    macro_block_size=1,
                )
            else:
                raise ValueError(f"unsupported video format: {fmt}")
            for fr in frames:
                writer.append_data(fr)
        finally:
            if writer is not None:
                writer.close()

        if not tmp.is_file() or tmp.stat().st_size < 1024:
            raise RuntimeError(
                f"ffmpeg produced empty/invalid file: {tmp} "
                f"size={tmp.stat().st_size if tmp.exists() else -1}"
            )

        try:
            # copyfile 不复制 0600 权限；再显式 chmod
            shutil.copyfile(tmp, path)
            os.chmod(path, 0o644)
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass


def _track_label(env, env_id: int) -> str:
    u = env.unwrapped
    if getattr(u._imitation_trajectory, "is_dual", False):
        return "mirror" if bool(u._imitation_use_mirror[env_id].item()) else "primary"
    return "single"


def _bar_local_xy(env, env_id: int = 0) -> list[tuple[float, float]]:
    u = env.unwrapped
    origin = u.scene.env_origins[env_id, :2]
    out = []
    for team_idx in range(int(u.num_teams)):
        bar = u.bars[f"bar_{team_idx}"]
        xy = bar.data.root_com_pos_w[env_id, :2] - origin
        out.append((float(xy[0]), float(xy[1])))
    return out


def _commands_snapshot(env, env_id: int = 0) -> list[tuple[float, float, float, float]]:
    u = env.unwrapped
    rows = []
    for team_idx in range(int(u.num_teams)):
        c = u._commands[env_id, team_idx].detach().cpu().tolist()
        rows.append((float(c[0]), float(c[1]), float(c[2]), float(c[3])))
    return rows


def _log_decision_step(
    env,
    *,
    env_ids: list[int],
    decision_idx: int,
    step_in_ep: int,
    phase_ctx,
    num_teams: int,
    agent_ids: list[str],
    actions: dict,
    trajectory,
    device: str,
    compact: bool,
) -> None:
    import torch

    u = env.unwrapped
    for env_id in env_ids:
        dec_idx_env = int(u._cooperation_skill_decision_index[env_id].item())
        if compact:
            x, y = _bar_local_xy(env, env_id)[0]
            track = _track_label(env, env_id)
            act0 = actions[agent_ids[0]][env_id].detach().cpu().tolist()
            print(
                f"  env{env_id:02d} [{track:7s}] dec{decision_idx:02d} "
                f"act0=[{act0[0]:+.2f},{act0[1]:+.2f},{act0[2]:+.2f}] "
                f"bar0=({x:+.2f},{y:+.2f})",
                flush=True,
            )
            continue
        phase = _phase_label(decision_idx, num_teams, phase_ctx)
        track = _track_label(env, env_id)
        act = actions[agent_ids[0]][env_id].detach().cpu().tolist()
        print(
            f"\n[dec {decision_idx:02d} | env {env_id} | track {track} | env_dec_idx {dec_idx_env} | "
            f"env_step {step_in_ep:04d}] {phase}  "
            f"team0_action=[{act[0]:+.2f},{act[1]:+.2f},{act[2]:+.2f}]"
        )
        for team_idx, (x, y) in enumerate(_bar_local_xy(env, env_id)):
            vf, wy, va, z = _commands_snapshot(env, env_id)[team_idx]
            cmd_kwargs = {}
            if getattr(trajectory, "is_dual", False):
                cmd_kwargs["env_use_mirror"] = u._imitation_use_mirror[env_id : env_id + 1]
            exp = trajectory.bar_commands_for_decision(
                torch.tensor([decision_idx], device=device),
                u.scene.env_origins[env_id : env_id + 1, 2],
                torch.device(device),
                **cmd_kwargs,
            )[0, team_idx].detach().cpu().tolist()
            print(
                f"  bar_{team_idx} xy=({x:+.2f},{y:+.2f})  "
                f"cmd=(vf={vf:+.2f}, w={wy:+.2f}, va={va:+.2f}, z={z:.2f})  "
                f"expected_va={exp[2]:+.2f}"
            )


def main() -> None:
    _prepend_repo_source()

    parser = argparse.ArgumentParser(description="Replay CenterYard imitation demo trajectory in sim.")
    parser.add_argument("--task", type=str, default=_DEFAULT_TASK)
    parser.add_argument(
        "--trajectory",
        type=str,
        default=_DEFAULT_TRAJECTORY,
        help="Path to .npz (relative to go2_multi_agent/ if not absolute).",
    )
    parser.add_argument(
        "--dual",
        action="store_true",
        help="Dual-track even_odd: even envs play --trajectory, odd envs play mirror npz (like training warmup).",
    )
    parser.add_argument(
        "--mirror-trajectory",
        type=str,
        default=_DEFAULT_MIRROR_TRAJECTORY,
        help="Mirror .npz when --dual (relative to go2_multi_agent/ if not absolute).",
    )
    parser.add_argument(
        "--body-checkpoint",
        type=str,
        default="",
        help="Speed MAPPO frozen body control checkpoint dir (best_model with actor_agent_robot_*.pt).",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=1,
        help="Parallel demo instances (default: 1). Use 2+ with --dual to see primary vs mirror side by side.",
    )
    parser.add_argument("--env-id", type=int, default=0, help="Env index for verbose console logs.")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=1, help="Episodes to play before exit (headless).")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Cap steps per episode (default: env max_episode_length).",
    )
    parser.add_argument("--debug", action="store_true", help="Show decoded command arrows on bars.")
    parser.add_argument(
        "--log-decisions",
        action="store_true",
        default=False,
        help="Print bar pose / commands at each cooperation_skill decision (verbose).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress [demo] lines and raise Omniverse log level to error (hides shutdown warnings).",
    )
    parser.add_argument(
        "--log-all-envs",
        action="store_true",
        help="With --log-decisions: one compact line per env at each decision step.",
    )
    parser.add_argument(
        "--top-down",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="GUI: place camera above arena center looking down (default: on). Use --no-top-down to disable.",
    )
    parser.add_argument(
        "--camera-height",
        type=float,
        default=24.0,
        help="Top-down camera height above env origin (m). Default: 24.",
    )
    parser.add_argument(
        "--camera-focal-length",
        type=float,
        default=48.0,
        help="USD camera focal length (mm); larger → flatter top-down. Default: 48.",
    )
    parser.add_argument(
        "--save-trajectory-png",
        action="store_true",
        help="Export top-down bar-trajectory PNG after each finished episode (matplotlib).",
    )
    parser.add_argument(
        "--trajectory-png-dir",
        type=str,
        default="",
        help="Directory for --save-trajectory-png (default: results/center_yard_demo_trajectory).",
    )
    parser.add_argument(
        "--video",
        action="store_true",
        help="Record clear MP4 from viewport rgb_array (enables cameras; writes playable H.264).",
    )
    parser.add_argument(
        "--video-dir",
        type=str,
        default="",
        help="Output directory for --video (default: results/center_yard_demo_videos).",
    )
    parser.add_argument(
        "--video-resolution",
        type=str,
        default="1920x1080",
        help="Viewport capture resolution WIDTHxHEIGHT (default: 1920x1080).",
    )
    parser.add_argument(
        "--video-length",
        type=int,
        default=None,
        help="Deprecated alias: cap episode steps while recording (use --max-steps).",
    )
    parser.add_argument(
        "--video-stride",
        type=int,
        default=1,
        help="Record every N env steps (default: 1 → full 50 fps control rate).",
    )
    parser.add_argument(
        "--video-name",
        type=str,
        default="center_yard_demo",
        help="Output file name prefix (default: center_yard_demo).",
    )
    parser.add_argument(
        "--video-format",
        type=str,
        default="webm,mp4",
        help="Comma-separated formats: webm (Totem 默认可播)、mp4、avi、ogv. Default: webm,mp4.",
    )
    parser.add_argument(
        "--snapshot-interval",
        type=float,
        default=0.5,
        help="Save a PNG every N seconds into {prefix}-episode-K.webm/ (default: 0.5; 0=disable).",
    )

    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    if args.num_envs < 1:
        parser.error("--num-envs must be >= 1")
    if args.env_id < 0 or args.env_id >= args.num_envs:
        parser.error(f"--env-id must be in [0, {args.num_envs})")
    if args.num_envs > 1 and args.log_decisions and not args.log_all_envs and not args.quiet:
        print(
            f"[demo] num_envs={args.num_envs}: decision logs only for env {args.env_id} "
            f"(add --log-all-envs for every env)."
        )

    if args.dual and args.num_envs < 2 and not args.quiet:
        print("[demo] --dual: recommend --num-envs >= 2 (env0=primary, env1=mirror).")

    video_resolution = None
    if args.video:
        try:
            video_resolution = _parse_resolution(args.video_resolution)
        except ValueError as exc:
            parser.error(str(exc))
        args.enable_cameras = True
        if not getattr(args, "rendering_mode_explicit", False):
            # 画质优先；若 RTX 初始化卡住可显式 --rendering_mode balanced
            args.rendering_mode = "quality"
    elif not args.headless and not getattr(args, "rendering_mode_explicit", False):
        args.rendering_mode = "performance"

    if args.quiet:
        import os

        os.environ.setdefault("CARB_LOGGING_LEVEL", "error")

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app
    if args.quiet:
        _configure_quiet_omni_logging()

    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    import torch
    from isaaclab_tasks.direct.go2_multi_agent.go2_cooperation_skill import cooperation_skill_agent_ids
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env_cfg = parse_env_cfg(args.task, device=device, num_envs=int(args.num_envs))
    _sync_center_yard_geometry(args.task, env_cfg)
    if int(args.num_envs) > 1 and hasattr(env_cfg, "scene") and not args.quiet:
        spacing = float(getattr(env_cfg.scene, "env_spacing", 15.5))
        print(f"[demo] parallel grid: {args.num_envs} envs, env_spacing={spacing:.1f} m")

    if not hasattr(env_cfg, "imitation_learning_enabled"):
        raise RuntimeError(f"Task {args.task} is not a CenterYard env with imitation support.")

    env_cfg.imitation_learning_enabled = True
    env_cfg.imitation_trajectory_path = str(args.trajectory)
    if args.dual:
        if hasattr(env_cfg, "imitation_trajectory_mirror_path"):
            env_cfg.imitation_trajectory_mirror_path = str(args.mirror_trajectory)
        if hasattr(env_cfg, "imitation_trajectory_dual_mode"):
            env_cfg.imitation_trajectory_dual_mode = "even_odd"
    elif hasattr(env_cfg, "imitation_trajectory_mirror_path"):
        env_cfg.imitation_trajectory_mirror_path = ""
    if args.body_checkpoint:
        env_cfg.pretrained_body_control_dir = str(args.body_checkpoint)
    if args.debug:
        env_cfg.command_debug_vis = True

    # 创建前预置俯视相机（env 初始化 ViewportCameraController 时生效）
    if args.top_down and hasattr(env_cfg, "viewer"):
        env_cfg.viewer.origin_type = "env"
        env_cfg.viewer.env_index = int(args.env_id)
        env_cfg.viewer.eye = (0.0, 0.0, float(args.camera_height))
        env_cfg.viewer.lookat = (0.0, 0.0, 0.0)
    if args.video and video_resolution is not None and hasattr(env_cfg, "viewer"):
        env_cfg.viewer.resolution = video_resolution
    if args.video and hasattr(env_cfg, "sim") and hasattr(env_cfg.sim, "render"):
        # 提高离屏抓帧清晰度
        try:
            env_cfg.sim.render.antialiasing_mode = "DLSS"
            env_cfg.sim.render.dlss_mode = 2  # Quality
        except Exception:
            pass

    traj_path = Path(args.trajectory)
    if not traj_path.is_absolute():
        pkg = Path(__file__).resolve().parents[2] / "source/isaaclab_tasks/isaaclab_tasks/direct/go2_multi_agent"
        traj_path = (pkg / args.trajectory).resolve()
    if not args.quiet:
        print(f"[demo] task={args.task}")
        print(f"[demo] trajectory={traj_path}")
        if args.dual:
            mir_path = Path(args.mirror_trajectory)
            if not mir_path.is_absolute():
                pkg = Path(__file__).resolve().parents[2] / "source/isaaclab_tasks/isaaclab_tasks/direct/go2_multi_agent"
                mir_path = (pkg / args.mirror_trajectory).resolve()
            print(f"[demo] mirror_trajectory={mir_path}")
            print("[demo] dual even_odd: even env → primary, odd env → mirror")
        if args.body_checkpoint:
            print(f"[demo] body_checkpoint={Path(args.body_checkpoint).expanduser().resolve()}")
        print(f"[demo] num_envs={args.num_envs}  device={device}  debug_vis={args.debug}")
        if args.top_down:
            print(f"[demo] top-down camera: height={float(args.camera_height):.1f} m above env center")
        if args.video:
            print(
                f"[demo] video: resolution={args.video_resolution}  "
                f"rendering_mode={getattr(args, 'rendering_mode', '?')}"
            )

    # RecordVideo 需要 rgb_array；有 GUI 时仍可开窗口，帧来自 viewport 相机
    render_mode = "rgb_array" if args.video else (None if args.headless else "human")
    if not args.quiet:
        print("[demo] creating env (RTX 首次编译可能静默数分钟，请等待)…", flush=True)
    env = gym.make(
        args.task,
        cfg=env_cfg,
        render_mode=render_mode,
        debug=bool(args.debug),
    )
    if not args.quiet:
        print("[demo] env ready", flush=True)
    u = env.unwrapped
    u.sim.set_setting("/physics/cooking/ujitsoCollisionCooking", False)
    u.sim._app_control_on_stop_handle = None
    if not args.debug:
        u.set_debug_vis(False)

    if args.top_down:
        _apply_top_down_camera(
            env,
            height=float(args.camera_height),
            env_id=int(args.env_id),
            focal_length=float(args.camera_focal_length),
        )

    if args.save_trajectory_png:
        png_dir = (
            Path(args.trajectory_png_dir).expanduser()
            if args.trajectory_png_dir
            else Path(__file__).resolve().parents[2] / "results" / "center_yard_demo_trajectory"
        )
        _enable_trajectory_png_log(env, png_dir, env_id=int(args.env_id), interval=1)

    u.set_imitation_warmup_active(True)

    if u._imitation_trajectory is None:
        raise RuntimeError(
            "Imitation trajectory failed to load. Check --trajectory path and num_teams match the task."
        )

    period_steps = int(u._cooperation_skill_period_steps)
    max_steps = int(args.max_steps) if args.max_steps is not None else int(u.max_episode_length)
    if args.video and args.video_length is not None:
        max_steps = min(max_steps, int(args.video_length))
    agent_ids = cooperation_skill_agent_ids(int(u.num_teams))
    trajectory = u._imitation_trajectory
    phase_ctx = _load_demo_phase_maps() if int(u.num_teams) == 2 and args.log_decisions and not args.log_all_envs else None

    video_writer: DemoVideoWriter | None = None
    if args.video:
        video_dir = (
            Path(args.video_dir).expanduser()
            if args.video_dir
            else Path(__file__).resolve().parents[2] / "results" / "center_yard_demo_videos"
        )
        # stride 降低帧数；播放 fps = 控制频率 / stride
        stride = max(1, int(args.video_stride))
        ctrl_fps = max(1, int(round(1.0 / float(u.step_dt))))
        video_writer = DemoVideoWriter(
            env,
            video_dir=video_dir,
            name_prefix=str(args.video_name),
            fps=max(1, ctrl_fps // stride),
            frame_stride=stride,
            formats=tuple(x.strip() for x in str(args.video_format).split(",") if x.strip()),
            snapshot_interval_s=float(args.snapshot_interval),
            quiet=bool(args.quiet),
        )

    if not args.quiet:
        dual = getattr(trajectory, "is_dual", False)
        print(
            f"[demo] period_steps={period_steps}  decisions/episode≈{max_steps // period_steps}  "
            f"trajectory_T={trajectory.num_decisions}  teams={u.num_teams}  "
            f"dual={dual}  warmup_active={u._imitation_warmup_active}"
        )
        if dual:
            for e in range(min(int(u.num_envs), 8)):
                print(f"  env{e}: {_track_label(env, e)}")
            if int(u.num_envs) > 8:
                print(f"  ... ({u.num_envs - 8} more envs)")

    episode = 0
    step_in_ep = 0
    held_demo = None
    steps_executed = 0

    env.reset(seed=int(args.seed))
    if args.top_down:
        _apply_top_down_camera(
            env,
            height=float(args.camera_height),
            env_id=int(args.env_id),
            focal_length=float(args.camera_focal_length),
        )
    if video_writer is not None:
        if not args.quiet:
            print("[demo] recording started…", flush=True)
        video_writer.warmup(max_tries=60)

    if args.log_decisions:
        print(f"\n--- episode {episode + 1} reset ---")
        for team_idx, (x, y) in enumerate(_bar_local_xy(env, args.env_id)):
            print(f"  bar_{team_idx} local_xy=({x:+.3f}, {y:+.3f})")

    try:
        while simulation_app.is_running():
            actions, decision_idx, held_demo = _demo_actions_for_step(
                trajectory,
                step_in_ep,
                period_steps,
                int(u.num_envs),
                int(u.num_teams),
                device,
                agent_ids,
                held_demo,
                env_use_mirror=u._imitation_use_mirror if getattr(trajectory, "is_dual", False) else None,
            )

            if args.top_down and (args.video or not args.headless) and step_in_ep % max(1, period_steps) == 0:
                # 在 step 前锁定俯视，保证抓到的帧是中心正上方（轴对齐）
                _apply_top_down_camera(
                    env,
                    height=float(args.camera_height),
                    env_id=int(args.env_id),
                    focal_length=float(args.camera_focal_length),
                )

            env.step(actions)
            steps_executed += 1
            if video_writer is not None:
                video_writer.on_step()
                if not args.quiet and (
                    steps_executed == 1 or steps_executed % max(50, period_steps) == 0
                ):
                    print(
                        f"[demo] video frame {steps_executed}/{max_steps * int(args.episodes)} "
                        f"(ep {episode + 1} step {step_in_ep + 1} captured={len(video_writer._frames)})",
                        flush=True,
                    )
            if not args.headless and video_writer is None:
                u.sim.render()

            if args.log_decisions and step_in_ep % period_steps == 0:
                log_envs = (
                    list(range(int(u.num_envs)))
                    if args.log_all_envs
                    else [int(args.env_id)]
                )
                if args.log_all_envs and len(log_envs) > 1:
                    print(f"\n[dec {decision_idx:02d} | env_step {step_in_ep:04d}]")
                _log_decision_step(
                    env,
                    env_ids=log_envs,
                    decision_idx=decision_idx,
                    step_in_ep=step_in_ep,
                    phase_ctx=phase_ctx,
                    num_teams=int(u.num_teams),
                    agent_ids=agent_ids,
                    actions=actions,
                    trajectory=trajectory,
                    device=device,
                    compact=bool(args.log_all_envs and len(log_envs) > 1),
                )

            step_in_ep += 1

            if step_in_ep >= max_steps:
                episode += 1
                if args.log_decisions or not args.quiet:
                    print(f"\n[demo] episode {episode} finished ({max_steps} steps)")

                done_all = episode >= int(args.episodes)
                if video_writer is not None:
                    video_writer.close_episode()
                if done_all and args.save_trajectory_png:
                    u._maybe_export_trajectory_png(
                        torch.arange(u.num_envs, device=u.device, dtype=torch.long)
                    )

                if done_all and args.headless:
                    break

                if done_all and not args.headless:
                    if not args.quiet:
                        msg = "\n[GUI] demo 已播完"
                        if video_writer is not None:
                            msg += "（视频已写入 video-dir）"
                        msg += "（俯视中心）；可旋转视角查看，关闭窗口退出。"
                        print(msg)
                    while simulation_app.is_running():
                        if args.top_down:
                            _apply_top_down_camera(
                                env,
                                height=float(args.camera_height),
                                env_id=int(args.env_id),
                                focal_length=float(args.camera_focal_length),
                            )
                        u.sim.render()
                    break

                u.set_imitation_warmup_active(True)
                env.reset(seed=int(args.seed) + episode)
                step_in_ep = 0
                held_demo = None
                if args.top_down:
                    _apply_top_down_camera(
                        env,
                        height=float(args.camera_height),
                        env_id=int(args.env_id),
                        focal_length=float(args.camera_focal_length),
                    )
                if video_writer is not None:
                    video_writer.warmup(max_tries=20)
                if args.log_decisions:
                    print(f"\n--- episode {episode + 1} reset ---")
                    for team_idx, (x, y) in enumerate(_bar_local_xy(env, args.env_id)):
                        print(f"  bar_{team_idx} local_xy=({x:+.3f}, {y:+.3f})")

        if not args.headless and steps_executed < max(10, period_steps) and not args.quiet:
            print(
                f"\n[demo] GUI 过早退出（仅执行 {steps_executed} 步）。"
                " 若窗口闪退：去掉 --debug 重试，或先用 --headless 验证。"
            )

    except KeyboardInterrupt:
        if not args.quiet:
            print("\n[demo] interrupted")
    except Exception:
        print("\n[demo] 运行异常:", flush=True)
        traceback.print_exc()
        raise
    finally:
        _shutdown_demo(env, simulation_app)


if __name__ == "__main__":
    main()
