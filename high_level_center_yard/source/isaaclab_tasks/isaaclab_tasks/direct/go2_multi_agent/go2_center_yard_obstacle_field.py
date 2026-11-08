# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CenterYard 障碍物栅格、测地距离场与预生成查表（多源 Dijkstra / 等价于网格 A*）。

含 ``CenterYardPenDistanceLUT``：训练时从 ``data/center_yard_pen_distance_lut.npz`` O(1) 查表。
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

try:
    from .center_yard_training_cfg import CENTER_YARD_COOPERATION_SKILL_LIDAR_NUM_RAYS, CENTER_YARD_DOOR_GAP
except ImportError:  # standalone tools add ``go2_multi_agent/`` to sys.path directly
    CENTER_YARD_COOPERATION_SKILL_LIDAR_NUM_RAYS = 12
    CENTER_YARD_DOOR_GAP = 2.0

if TYPE_CHECKING:
    from .go2_multi_agent_center_yard import Go2MultiAgentCenterYardFlatEnvCfg

_LUT_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_CENTER_YARD_PEN_DISTANCE_LUT_PATH = _LUT_DIR / "center_yard_pen_distance_lut.npz"
DISTANCE_FIELD_KIND = "obstacle_geodesic"
DISTANCE_GOAL_OPPOSITE_ARENA_WALL_MID = "opposite_arena_wall_midpoint"
DISTANCE_GOAL_PEN_INTERIOR = "pen_interior"

_CENTER_PEN_DOOR_SIDES = ("north", "south", "east", "west")
_SQRT2 = math.sqrt(2.0)
_NEIGHBORS = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, _SQRT2),
    (1, -1, _SQRT2),
    (-1, 1, _SQRT2),
    (-1, -1, _SQRT2),
)


@dataclass(frozen=True)
class CenterYardObstacleFieldParams:
    arena_side_length: float = 15.0
    arena_wall_thickness: float = 0.2
    spawn_arena_walls: bool = True
    center_pen_side_length: float = 4.0
    center_pen_wall_thickness: float = 0.15
    center_pen_door_gap: float = CENTER_YARD_DOOR_GAP
    center_pen_side_wall_door_extension: float = 0.0
    center_pen_door_side: str = "south"
    center_pen_shift_toward_arena_center: float = 0.0
    arena_mid_wall_y: float = 0.0
    center_pen_center_xy: tuple[float, float] = (0.0, 0.0)
    cell_size: float = 0.1


def resolve_center_pen_door_wall_center_xy(
    pen_center_xy: tuple[float, float],
    center_pen_side_length: float,
    door_side: str,
    door_side_extension: float,
) -> tuple[float, float]:
    """门洞横墙中心：在围栏门侧边基础上，再向门外侧平移 ``door_side_extension``。"""
    pcx, pcy = pen_center_xy
    half = 0.5 * float(center_pen_side_length)
    ext = float(door_side_extension)
    door = str(door_side).lower()
    if door == "north":
        return float(pcx), float(pcy) + half + ext
    if door == "south":
        return float(pcx), float(pcy) - half - ext
    if door == "east":
        return float(pcx) + half + ext, float(pcy)
    if door == "west":
        return float(pcx) - half - ext, float(pcy)
    raise ValueError(f"center_pen_door_side must be one of {_CENTER_PEN_DOOR_SIDES}, got {door!r}")


def resolve_center_pen_center_offset(door_side: str, shift: float) -> tuple[float, float]:
    shift = float(shift)
    if shift <= 0.0:
        return (0.0, 0.0)
    door = str(door_side).lower()
    if door == "north":
        return (0.0, -shift)
    if door == "south":
        return (0.0, shift)
    if door == "east":
        return (-shift, 0.0)
    if door == "west":
        return (shift, 0.0)
    raise ValueError(f"center_pen_door_side must be one of {_CENTER_PEN_DOOR_SIDES}, got {door!r}")


def _wall_spec_to_rect_xy(
    center: tuple[float, float, float],
    size: tuple[float, float, float],
) -> tuple[float, float, float, float]:
    cx, cy, _ = center
    sx, sy, _ = size
    return (cx - 0.5 * sx, cx + 0.5 * sx, cy - 0.5 * sy, cy + 0.5 * sy)


def _add_h_bar_rects(
    rects: list[tuple[float, float, float, float]],
    x_right: float,
    x_left: float,
    y_center: float,
    t: float,
) -> None:
    length = x_right - x_left
    rects.append(_wall_spec_to_rect_xy((0.5 * (x_right + x_left), y_center, 0.0), (length, t, 1.0)))


def _add_h_bar_with_gap_rects(
    rects: list[tuple[float, float, float, float]],
    x_right: float,
    x_left: float,
    y_center: float,
    gap_x0: float,
    gap_x1: float,
    t: float,
) -> None:
    if x_right > gap_x1:
        seg = x_right - gap_x1
        rects.append(_wall_spec_to_rect_xy((gap_x1 + 0.5 * seg, y_center, 0.0), (seg, t, 1.0)))
    if gap_x0 > x_left:
        seg = gap_x0 - x_left
        rects.append(_wall_spec_to_rect_xy((x_left + 0.5 * seg, y_center, 0.0), (seg, t, 1.0)))


def _add_v_bar_from_door_wall_to_far_arena_y_rects(
    rects: list[tuple[float, float, float, float]],
    x_center: float,
    y_door_wall: float,
    t: float,
    arena_side_length: float,
    *,
    toward_positive_y: bool,
) -> None:
    arena_half = 0.5 * float(arena_side_length)
    if toward_positive_y:
        y_min, y_max = float(y_door_wall), arena_half
    else:
        y_min, y_max = -arena_half, float(y_door_wall)
    length = y_max - y_min
    rects.append(_wall_spec_to_rect_xy((x_center, 0.5 * (y_min + y_max), 0.0), (t, length, 1.0)))


def _add_h_bar_from_door_wall_to_far_arena_x_rects(
    rects: list[tuple[float, float, float, float]],
    y_center: float,
    x_door_wall: float,
    t: float,
    arena_side_length: float,
    *,
    toward_positive_x: bool,
) -> None:
    arena_half = 0.5 * float(arena_side_length)
    if toward_positive_x:
        x_min, x_max = -arena_half, float(x_door_wall)
    else:
        x_min, x_max = float(x_door_wall), arena_half
    length = x_max - x_min
    rects.append(_wall_spec_to_rect_xy((0.5 * (x_min + x_max), y_center, 0.0), (length, t, 1.0)))


def build_arena_wall_rects_xy(params: CenterYardObstacleFieldParams) -> list[tuple[float, float, float, float]]:
    if not params.spawn_arena_walls:
        return []
    half = 0.5 * float(params.arena_side_length)
    wt = float(params.arena_wall_thickness)
    span = float(params.arena_side_length) + wt
    edge = half + 0.5 * wt
    z = 0.0
    return [
        _wall_spec_to_rect_xy((0.0, edge, z), (span, wt, 1.0)),
        _wall_spec_to_rect_xy((0.0, -edge, z), (span, wt, 1.0)),
        _wall_spec_to_rect_xy((edge, 0.0, z), (wt, span, 1.0)),
        _wall_spec_to_rect_xy((-edge, 0.0, z), (wt, span, 1.0)),
    ]


def build_center_pen_wall_rects_xy(params: CenterYardObstacleFieldParams) -> list[tuple[float, float, float, float]]:
    """场地正中东西向隔墙 + 门洞（与 ``_build_center_pen_wall_specs`` 一致）。"""
    rects: list[tuple[float, float, float, float]] = []
    t = float(params.center_pen_wall_thickness)
    gap_half = 0.5 * float(params.center_pen_door_gap)
    y_center = float(params.arena_mid_wall_y)
    arena_half = 0.5 * float(params.arena_side_length)
    _add_h_bar_with_gap_rects(rects, arena_half, -arena_half, y_center, -gap_half, gap_half, t)
    return rects


def build_center_yard_wall_rects_xy(params: CenterYardObstacleFieldParams) -> list[tuple[float, float, float, float]]:
    return build_arena_wall_rects_xy(params) + build_center_pen_wall_rects_xy(params)


def wall_rects_tensor_from_obstacle_params(
    params: CenterYardObstacleFieldParams,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """``(num_walls, 4)`` 张量 ``(x0, x1, y0, y1)``。"""
    rects = build_center_yard_wall_rects_xy(params)
    if not rects:
        return torch.zeros(0, 4, device=device, dtype=torch.float32)
    return torch.tensor(rects, device=device, dtype=torch.float32)


def _ray_dirs_from_heading(
    heading_xy: torch.Tensor,
    num_rays: int,
) -> torch.Tensor:
    """``heading_xy`` (N, 2) → 单位射线方向 (N, num_rays, 2)。"""
    device = heading_xy.device
    dtype = heading_xy.dtype
    head_ang = torch.atan2(heading_xy[:, 1], heading_xy[:, 0])
    ray_ang = head_ang.unsqueeze(1) + torch.arange(num_rays, device=device, dtype=dtype).unsqueeze(0) * (
        2.0 * math.pi / float(num_rays)
    )
    return torch.stack((torch.cos(ray_ang), torch.sin(ray_ang)), dim=-1)


def _ray_rects_min_dist(
    origins_xy: torch.Tensor,
    dirs: torch.Tensor,
    wall_rects: torch.Tensor,
    max_range: float,
) -> torch.Tensor:
    """射线与轴对齐矩形墙最近交距 ``(N, num_rays)``；无墙段处（门洞）射线可穿过。"""
    n, num_rays = dirs.shape[0], dirs.shape[1]
    device = origins_xy.device
    dtype = origins_xy.dtype
    if wall_rects.numel() == 0:
        return torch.full((n, num_rays), float(max_range), device=device, dtype=dtype)

    w = wall_rects.shape[0]
    ox = origins_xy[:, 0].view(n, 1, 1)
    oy = origins_xy[:, 1].view(n, 1, 1)
    dx = dirs[:, :, 0].view(n, num_rays, 1)
    dy = dirs[:, :, 1].view(n, num_rays, 1)

    x0 = wall_rects[:, 0].view(1, 1, w)
    x1 = wall_rects[:, 1].view(1, 1, w)
    y0 = wall_rects[:, 2].view(1, 1, w)
    y1 = wall_rects[:, 3].view(1, 1, w)

    eps = 1e-8
    inv_dx = torch.where(dx.abs() > eps, 1.0 / dx, torch.full_like(dx, 1e9))
    inv_dy = torch.where(dy.abs() > eps, 1.0 / dy, torch.full_like(dy, 1e9))

    t1 = (x0 - ox) * inv_dx
    t2 = (x1 - ox) * inv_dx
    t3 = (y0 - oy) * inv_dy
    t4 = (y1 - oy) * inv_dy

    tmin = torch.max(torch.min(t1, t2), torch.min(t3, t4))
    tmax = torch.min(torch.max(t1, t2), torch.max(t3, t4))
    hit = (tmax >= 0.0) & (tmax >= tmin)
    t_hit = torch.where(tmin >= 0.0, tmin, tmax)
    t_hit = torch.where(hit, t_hit, torch.full_like(t_hit, float(max_range)))
    return t_hit.amin(dim=2)


def _ray_circles_min_dist(
    origins_xy: torch.Tensor,
    dirs: torch.Tensor,
    circle_centers: torch.Tensor,
    circle_radius: float,
    max_range: float,
    min_t: float = 1e-3,
) -> torch.Tensor:
    """射线与圆（机器狗近似）最近交距 ``(N, num_rays)``。"""
    n, num_rays = dirs.shape[0], dirs.shape[1]
    device = origins_xy.device
    dtype = origins_xy.dtype
    if circle_centers.numel() == 0:
        return torch.full((n, num_rays), float(max_range), device=device, dtype=dtype)

    m = circle_centers.shape[1]
    ox = origins_xy[:, 0].view(n, 1, 1)
    oy = origins_xy[:, 1].view(n, 1, 1)
    dx = dirs[:, :, 0].view(n, num_rays, 1)
    dy = dirs[:, :, 1].view(n, num_rays, 1)
    cx = circle_centers[:, :, 0].view(n, 1, m)
    cy = circle_centers[:, :, 1].view(n, 1, m)
    radius = float(circle_radius)

    oc_x = ox - cx
    oc_y = oy - cy
    b = 2.0 * (oc_x * dx + oc_y * dy)
    c = oc_x * oc_x + oc_y * oc_y - radius * radius
    disc = b * b - 4.0 * c
    valid = disc >= 0.0
    sqrt_disc = torch.sqrt(torch.clamp(disc, min=0.0))
    t0 = (-b - sqrt_disc) * 0.5
    t1 = (-b + sqrt_disc) * 0.5
    t_hit = torch.where(t0 >= min_t, t0, torch.where(t1 >= min_t, t1, float(max_range)))
    t_hit = torch.where(valid, t_hit, float(max_range))
    return t_hit.amin(dim=2)


def _ray_oriented_bars_min_dist(
    origins_xy: torch.Tensor,
    dirs: torch.Tensor,
    bar_centers: torch.Tensor,
    bar_axes: torch.Tensor,
    bar_half_length: float,
    bar_half_width: float,
    max_range: float,
    min_t: float = 1e-3,
) -> torch.Tensor:
    """射线与其他队原木 OBB 最近交距 ``(N, num_rays)``。"""
    n, num_rays = dirs.shape[0], dirs.shape[1]
    device = origins_xy.device
    dtype = origins_xy.dtype
    if bar_centers.numel() == 0:
        return torch.full((n, num_rays), float(max_range), device=device, dtype=dtype)

    b = bar_centers.shape[1]
    ox = origins_xy[:, 0].view(n, 1, 1)
    oy = origins_xy[:, 1].view(n, 1, 1)
    dx = dirs[:, :, 0].view(n, num_rays, 1)
    dy = dirs[:, :, 1].view(n, num_rays, 1)

    cx = bar_centers[:, :, 0].view(n, 1, b)
    cy = bar_centers[:, :, 1].view(n, 1, b)
    ax = bar_axes[:, :, 0].view(n, 1, b)
    ay = bar_axes[:, :, 1].view(n, 1, b)
    px = -ay
    py = ax

    rel_x = ox - cx
    rel_y = oy - cy
    ox_l = rel_x * ax + rel_y * ay
    oy_l = rel_x * px + rel_y * py
    dx_l = dx * ax + dy * ay
    dy_l = dx * px + dy * py

    hl = float(bar_half_length)
    hw = float(bar_half_width)
    x0, x1, y0, y1 = -hl, hl, -hw, hw

    eps = 1e-8
    inv_dx = torch.where(dx_l.abs() > eps, 1.0 / dx_l, torch.full_like(dx_l, 1e9))
    inv_dy = torch.where(dy_l.abs() > eps, 1.0 / dy_l, torch.full_like(dy_l, 1e9))

    t1 = (x0 - ox_l) * inv_dx
    t2 = (x1 - ox_l) * inv_dx
    t3 = (y0 - oy_l) * inv_dy
    t4 = (y1 - oy_l) * inv_dy

    tmin = torch.max(torch.min(t1, t2), torch.min(t3, t4))
    tmax = torch.min(torch.max(t1, t2), torch.max(t3, t4))
    hit = (tmax >= 0.0) & (tmax >= tmin)
    t_hit = torch.where(tmin >= min_t, tmin, torch.where(tmax >= min_t, tmax, float(max_range)))
    t_hit = torch.where(hit, t_hit, torch.full_like(t_hit, float(max_range)))
    return t_hit.amin(dim=2)


def sample_cooperation_skill_lidar_torch(
    origins_xy: torch.Tensor,
    heading_xy: torch.Tensor,
    wall_rects: torch.Tensor,
    other_bar_centers: torch.Tensor,
    other_bar_axes: torch.Tensor,
    other_robot_centers: torch.Tensor,
    num_rays: int = CENTER_YARD_COOPERATION_SKILL_LIDAR_NUM_RAYS,
    max_range: float = 11.0,
    bar_half_length: float = 1.0,
    bar_half_width: float = 0.10,
    robot_radius: float = 0.35,
) -> torch.Tensor:
    """2D 雷达：外场墙 + 中心围栏（门洞可穿过）+ 其他队原木/机器狗。返回 ``(N, num_rays)`` ∈ [0, 1]。"""
    if origins_xy.numel() == 0:
        return torch.zeros(0, num_rays, device=origins_xy.device, dtype=origins_xy.dtype)

    dirs = _ray_dirs_from_heading(heading_xy, num_rays)
    dist = _ray_rects_min_dist(origins_xy, dirs, wall_rects, max_range)
    dist = torch.minimum(
        dist,
        _ray_oriented_bars_min_dist(
            origins_xy,
            dirs,
            other_bar_centers,
            other_bar_axes,
            bar_half_length,
            bar_half_width,
            max_range,
        ),
    )
    dist = torch.minimum(
        dist,
        _ray_circles_min_dist(origins_xy, dirs, other_robot_centers, robot_radius, max_range),
    )
    return dist.clamp(min=0.0, max=float(max_range)) / float(max_range)


def sample_wall_lidar_ranges_torch(
    origins_xy: torch.Tensor,
    heading_xy: torch.Tensor,
    wall_rects: torch.Tensor,
    num_rays: int = CENTER_YARD_COOPERATION_SKILL_LIDAR_NUM_RAYS,
    max_range: float = 11.0,
) -> torch.Tensor:
    """仅墙体雷达（兼容旧接口）。"""
    empty = origins_xy.new_zeros(origins_xy.shape[0], 0, 2)
    return sample_cooperation_skill_lidar_torch(
        origins_xy,
        heading_xy,
        wall_rects,
        empty,
        empty,
        empty,
        num_rays=num_rays,
        max_range=max_range,
    )


def obstacle_params_from_env_cfg(cfg) -> CenterYardObstacleFieldParams:
    mid_y = float(getattr(cfg, "arena_mid_wall_y", 0.0))
    return CenterYardObstacleFieldParams(
        arena_side_length=float(cfg.arena_side_length),
        arena_wall_thickness=float(cfg.arena_wall_thickness),
        spawn_arena_walls=bool(cfg.spawn_arena_walls),
        center_pen_side_length=float(cfg.center_pen_side_length),
        center_pen_wall_thickness=float(cfg.center_pen_wall_thickness),
        center_pen_door_gap=float(cfg.center_pen_door_gap),
        center_pen_side_wall_door_extension=float(cfg.center_pen_side_wall_door_extension),
        center_pen_door_side=str(cfg.center_pen_door_side),
        center_pen_shift_toward_arena_center=float(cfg.center_pen_shift_toward_arena_center),
        arena_mid_wall_y=mid_y,
        center_pen_center_xy=(0.0, mid_y),
        cell_size=float(cfg.distance_lut_cell_size),
    )


def make_grid_centers(
    arena_side_length: float,
    cell_size: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, CenterYardObstacleFieldParams]:
    arena_half = 0.5 * float(arena_side_length)
    x_min = y_min = -arena_half
    x_max = y_max = arena_half
    nx = max(1, int(round(float(arena_side_length) / cell_size)))
    ny = max(1, int(round(float(arena_side_length) / cell_size)))
    xs = x_min + (np.arange(nx, dtype=np.float64) + 0.5) * cell_size
    ys = y_min + (np.arange(ny, dtype=np.float64) + 0.5) * cell_size
    grid_x, grid_y = np.meshgrid(xs, ys)
    return grid_x, grid_y, xs, ys, (x_min, y_min, x_max, y_max, nx, ny)


def rasterize_obstacles(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    wall_rects: list[tuple[float, float, float, float]],
) -> np.ndarray:
    obstacle = np.zeros(grid_x.shape, dtype=bool)
    for x0, x1, y0, y1 in wall_rects:
        obstacle |= (grid_x >= x0) & (grid_x <= x1) & (grid_y >= y0) & (grid_y <= y1)
    return obstacle


def pen_interior_mask(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    pen_center_xy: tuple[float, float],
    pen_half_side: float,
) -> np.ndarray:
    cx, cy = pen_center_xy
    return (np.abs(grid_x - cx) <= pen_half_side) & (np.abs(grid_y - cy) <= pen_half_side)


def bar_inside_pen_interior_xy(
    bar_xy: torch.Tensor,
    pen_center_xy: tuple[float, float],
    pen_half_side: float,
) -> torch.Tensor:
    """``bar_xy`` (..., 2) env 局部 xy 是否在中心围栏内部（与 ``pen_interior_mask`` 一致）。"""
    cx, cy = float(pen_center_xy[0]), float(pen_center_xy[1])
    half = float(pen_half_side)
    return (
        (bar_xy[..., 0] >= cx - half)
        & (bar_xy[..., 0] <= cx + half)
        & (bar_xy[..., 1] >= cy - half)
        & (bar_xy[..., 1] <= cy + half)
    )


def resolve_opposite_arena_wall_midpoint_xy(params: CenterYardObstacleFieldParams) -> tuple[float, float]:
    """门对侧外场围墙内侧边中点（测地距离目标参考点）。"""
    half = 0.5 * float(params.arena_side_length)
    door = str(params.center_pen_door_side).lower()
    if door == "north":
        return (0.0, -half)
    if door == "south":
        return (0.0, half)
    if door == "east":
        return (-half, 0.0)
    if door == "west":
        return (half, 0.0)
    raise ValueError(f"center_pen_door_side must be one of {_CENTER_PEN_DOOR_SIDES}, got {door!r}")


def goal_mask_near_target_xy(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    obstacle: np.ndarray,
    target_xy: tuple[float, float],
    cell_size: float,
    *,
    patch_cells: int = 2,
) -> np.ndarray:
    """目标点附近最近可通行栅格（小邻域），用作多源 Dijkstra 种子。"""
    gx, gy = float(target_xy[0]), float(target_xy[1])
    cell = float(cell_size)
    radius = max(cell, float(patch_cells) * cell)
    near = (grid_x - gx) ** 2 + (grid_y - gy) ** 2 <= radius * radius
    free_near = near & (~obstacle)
    if np.any(free_near):
        return free_near

    dist = (grid_x - gx) ** 2 + (grid_y - gy) ** 2
    order = np.argsort(dist.ravel())
    goal = np.zeros(obstacle.shape, dtype=bool)
    for flat_idx in order:
        iy, ix = np.unravel_index(int(flat_idx), obstacle.shape)
        if not obstacle[iy, ix]:
            goal[iy, ix] = True
            return goal
    raise RuntimeError(f"No free grid cell found near distance goal {target_xy!r}")


def multi_source_grid_geodesic_distance(
    obstacle: np.ndarray,
    goal: np.ndarray,
    cell_size: float,
) -> np.ndarray:
    """多源 Dijkstra：从 ``goal`` 区域向外扩散，得到 8 连通测地距离（米）。"""
    ny, nx = obstacle.shape
    dist = np.full((ny, nx), np.inf, dtype=np.float64)
    pq: list[tuple[float, int, int]] = []

    goal_indices = np.argwhere(goal & (~obstacle))
    for iy, ix in goal_indices:
        dist[iy, ix] = 0.0
        heapq.heappush(pq, (0.0, int(iy), int(ix)))

    while pq:
        d, iy, ix = heapq.heappop(pq)
        if d > dist[iy, ix]:
            continue
        for dy, dx, step_cost in _NEIGHBORS:
            jy = iy + dy
            jx = ix + dx
            if jx < 0 or jx >= nx or jy < 0 or jy >= ny:
                continue
            if obstacle[jy, jx]:
                continue
            if dx != 0 and dy != 0 and (obstacle[iy + dy, ix] or obstacle[iy, ix + dx]):
                continue
            nd = d + step_cost
            if nd < dist[jy, jx]:
                dist[jy, jx] = nd
                heapq.heappush(pq, (nd, jy, jx))

    finite = dist[np.isfinite(dist)]
    fallback = float(np.max(finite) * cell_size) if finite.size else float(max(nx, ny) * cell_size)
    out = dist * float(cell_size)
    out[~np.isfinite(out)] = fallback * 2.0
    out[goal & (~obstacle)] = 0.0
    return out.astype(np.float32)


def compute_pen_distance_gradient_xy_numpy(
    table: np.ndarray,
    cell_size: float,
) -> tuple[np.ndarray, np.ndarray]:
    """在规则网格上对距离场做中心差分，得到 ``grad_x`` / ``grad_y``（与查表索引一致）。"""
    cell = float(cell_size)
    table = np.asarray(table, dtype=np.float32)
    ny, nx = table.shape
    grad_x = np.zeros_like(table)
    grad_y = np.zeros_like(table)
    if nx > 1:
        if nx >= 3:
            grad_x[:, 1:-1] = (table[:, 2:] - table[:, :-2]) / (2.0 * cell)
        grad_x[:, 0] = (table[:, 1] - table[:, 0]) / cell
        grad_x[:, -1] = (table[:, -1] - table[:, -2]) / cell
    if ny > 1:
        if ny >= 3:
            grad_y[1:-1, :] = (table[2:, :] - table[:-2, :]) / (2.0 * cell)
        grad_y[0, :] = (table[1, :] - table[0, :]) / cell
        grad_y[-1, :] = (table[-1, :] - table[-2, :]) / cell
    return grad_x, grad_y


def build_obstacle_aware_pen_distance_lut_numpy(
    params: CenterYardObstacleFieldParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float | int | str | tuple[float, float]]]:
    """构建考虑外墙 + 中心围栏（含门洞）的测地距离查表。"""
    cell = float(params.cell_size)
    if cell <= 0.0:
        raise ValueError(f"cell_size must be positive, got {cell}")

    grid_x, grid_y, _, _, bounds = make_grid_centers(params.arena_side_length, cell)
    x_min, y_min, x_max, y_max, nx, ny = bounds
    pen_half = 0.5 * float(params.center_pen_side_length)

    wall_rects = build_center_yard_wall_rects_xy(params)
    obstacle = rasterize_obstacles(grid_x, grid_y, wall_rects)
    distance_goal_xy = resolve_opposite_arena_wall_midpoint_xy(params)
    goal = goal_mask_near_target_xy(grid_x, grid_y, obstacle, distance_goal_xy, cell)
    table = multi_source_grid_geodesic_distance(obstacle, goal, cell)
    grad_x, grad_y = compute_pen_distance_gradient_xy_numpy(table, cell)

    meta = {
        "x_min": x_min,
        "y_min": y_min,
        "x_max": x_max,
        "y_max": y_max,
        "cell_size": cell,
        "pen_center_xy": params.center_pen_center_xy,
        "pen_half_side": pen_half,
        "shape": (ny, nx),
        "arena_side_length": float(params.arena_side_length),
        "center_pen_side_length": float(params.center_pen_side_length),
        "distance_field_kind": "obstacle_geodesic",
        "arena_wall_thickness": float(params.arena_wall_thickness),
        "center_pen_wall_thickness": float(params.center_pen_wall_thickness),
        "center_pen_door_gap": float(params.center_pen_door_gap),
        "center_pen_side_wall_door_extension": float(params.center_pen_side_wall_door_extension),
        "center_pen_door_side": str(params.center_pen_door_side),
        "center_pen_shift_toward_arena_center": float(params.center_pen_shift_toward_arena_center),
        "arena_mid_wall_y": float(params.arena_mid_wall_y),
        "spawn_arena_walls": int(bool(params.spawn_arena_walls)),
        "distance_goal_kind": DISTANCE_GOAL_OPPOSITE_ARENA_WALL_MID,
        "distance_goal_xy": distance_goal_xy,
    }
    return table, grad_x, grad_y, meta


@dataclass(frozen=True)
class CenterYardPenDistanceLUTMeta:
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    cell_size: float
    pen_center_xy: tuple[float, float]
    pen_half_side: float
    shape: tuple[int, int]
    arena_side_length: float = 0.0
    center_pen_side_length: float = 0.0
    distance_field_kind: str = DISTANCE_FIELD_KIND
    arena_wall_thickness: float = 0.2
    center_pen_wall_thickness: float = 0.15
    center_pen_door_gap: float = CENTER_YARD_DOOR_GAP
    center_pen_side_wall_door_extension: float = 0.0
    center_pen_door_side: str = "south"
    center_pen_shift_toward_arena_center: float = 0.0
    arena_mid_wall_y: float = 0.0
    spawn_arena_walls: bool = True
    distance_goal_kind: str = DISTANCE_GOAL_OPPOSITE_ARENA_WALL_MID
    distance_goal_xy: tuple[float, float] = (0.0, 7.5)


def default_bundled_pen_distance_lut_path() -> Path:
    return DEFAULT_CENTER_YARD_PEN_DISTANCE_LUT_PATH


def default_obstacle_field_params(
    arena_side_length: float = 15.0,
    center_pen_side_length: float = 4.0,
    cell_size: float = 0.1,
    center_pen_door_side: str = "south",
    center_pen_shift_toward_arena_center: float = 0.0,
    **kwargs,
) -> CenterYardObstacleFieldParams:
    pen_center = kwargs.pop("center_pen_center_xy", None)
    if pen_center is None:
        pen_center = resolve_center_pen_center_offset(center_pen_door_side, center_pen_shift_toward_arena_center)
    return CenterYardObstacleFieldParams(
        arena_side_length=float(arena_side_length),
        center_pen_side_length=float(center_pen_side_length),
        center_pen_center_xy=pen_center,
        center_pen_door_side=str(center_pen_door_side),
        center_pen_shift_toward_arena_center=float(center_pen_shift_toward_arena_center),
        cell_size=float(cell_size),
        **kwargs,
    )


def _meta_from_build_dict(raw_meta: dict) -> CenterYardPenDistanceLUTMeta:
    return CenterYardPenDistanceLUTMeta(
        x_min=float(raw_meta["x_min"]),
        y_min=float(raw_meta["y_min"]),
        x_max=float(raw_meta["x_max"]),
        y_max=float(raw_meta["y_max"]),
        cell_size=float(raw_meta["cell_size"]),
        pen_center_xy=tuple(raw_meta["pen_center_xy"]),
        pen_half_side=float(raw_meta["pen_half_side"]),
        shape=tuple(raw_meta["shape"]),
        arena_side_length=float(raw_meta["arena_side_length"]),
        center_pen_side_length=float(raw_meta["center_pen_side_length"]),
        distance_field_kind=str(raw_meta["distance_field_kind"]),
        arena_wall_thickness=float(raw_meta["arena_wall_thickness"]),
        center_pen_wall_thickness=float(raw_meta["center_pen_wall_thickness"]),
        center_pen_door_gap=float(raw_meta["center_pen_door_gap"]),
        center_pen_side_wall_door_extension=float(
            raw_meta.get("center_pen_side_wall_door_extension", 0.0)
        ),
        center_pen_door_side=str(raw_meta["center_pen_door_side"]),
        center_pen_shift_toward_arena_center=float(raw_meta["center_pen_shift_toward_arena_center"]),
        arena_mid_wall_y=float(raw_meta.get("arena_mid_wall_y", 0.0)),
        spawn_arena_walls=bool(raw_meta["spawn_arena_walls"]),
        distance_goal_kind=str(
            raw_meta.get("distance_goal_kind", DISTANCE_GOAL_PEN_INTERIOR)
        ),
        distance_goal_xy=tuple(raw_meta.get("distance_goal_xy", (0.0, 0.0))),
    )


def build_center_yard_pen_distance_lut_from_cfg_numpy(
    cfg: "Go2MultiAgentCenterYardFlatEnvCfg",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, CenterYardPenDistanceLUTMeta]:
    params = obstacle_params_from_env_cfg(cfg)
    table, grad_x, grad_y, raw_meta = build_obstacle_aware_pen_distance_lut_numpy(params)
    return table, grad_x, grad_y, _meta_from_build_dict(raw_meta)


def _meta_to_npz_arrays(meta: CenterYardPenDistanceLUTMeta) -> dict[str, np.ndarray]:
    return {
        "x_min": np.array(meta.x_min, dtype=np.float64),
        "y_min": np.array(meta.y_min, dtype=np.float64),
        "x_max": np.array(meta.x_max, dtype=np.float64),
        "y_max": np.array(meta.y_max, dtype=np.float64),
        "cell_size": np.array(meta.cell_size, dtype=np.float64),
        "pen_center_x": np.array(meta.pen_center_xy[0], dtype=np.float64),
        "pen_center_y": np.array(meta.pen_center_xy[1], dtype=np.float64),
        "pen_half_side": np.array(meta.pen_half_side, dtype=np.float64),
        "arena_side_length": np.array(meta.arena_side_length, dtype=np.float64),
        "center_pen_side_length": np.array(meta.center_pen_side_length, dtype=np.float64),
        "ny": np.array(meta.shape[0], dtype=np.int64),
        "nx": np.array(meta.shape[1], dtype=np.int64),
        "distance_field_kind": np.array(meta.distance_field_kind),
        "arena_wall_thickness": np.array(meta.arena_wall_thickness, dtype=np.float64),
        "center_pen_wall_thickness": np.array(meta.center_pen_wall_thickness, dtype=np.float64),
        "center_pen_door_gap": np.array(meta.center_pen_door_gap, dtype=np.float64),
        "center_pen_side_wall_door_extension": np.array(
            meta.center_pen_side_wall_door_extension, dtype=np.float64
        ),
        "center_pen_door_side": np.array(meta.center_pen_door_side),
        "center_pen_shift": np.array(meta.center_pen_shift_toward_arena_center, dtype=np.float64),
        "arena_mid_wall_y": np.array(meta.arena_mid_wall_y, dtype=np.float64),
        "spawn_arena_walls": np.array(int(meta.spawn_arena_walls), dtype=np.int64),
        "distance_goal_kind": np.array(meta.distance_goal_kind),
        "distance_goal_x": np.array(meta.distance_goal_xy[0], dtype=np.float64),
        "distance_goal_y": np.array(meta.distance_goal_xy[1], dtype=np.float64),
    }


def _meta_from_npz(data: np.lib.npyio.NpzFile) -> CenterYardPenDistanceLUTMeta:
    kind = str(data["distance_field_kind"]) if "distance_field_kind" in data else "euclidean"
    return CenterYardPenDistanceLUTMeta(
        x_min=float(data["x_min"]),
        y_min=float(data["y_min"]),
        x_max=float(data["x_max"]),
        y_max=float(data["y_max"]),
        cell_size=float(data["cell_size"]),
        pen_center_xy=(float(data["pen_center_x"]), float(data["pen_center_y"])),
        pen_half_side=float(data["pen_half_side"]),
        shape=(int(data["ny"]), int(data["nx"])),
        arena_side_length=float(data["arena_side_length"]),
        center_pen_side_length=float(data["center_pen_side_length"]),
        distance_field_kind=kind,
        arena_wall_thickness=float(data["arena_wall_thickness"]) if "arena_wall_thickness" in data else 0.2,
        center_pen_wall_thickness=float(data["center_pen_wall_thickness"])
        if "center_pen_wall_thickness" in data
        else 0.15,
        center_pen_door_gap=float(data["center_pen_door_gap"]) if "center_pen_door_gap" in data else CENTER_YARD_DOOR_GAP,
        center_pen_side_wall_door_extension=float(data["center_pen_side_wall_door_extension"])
        if "center_pen_side_wall_door_extension" in data
        else 0.0,
        center_pen_door_side=str(data["center_pen_door_side"]) if "center_pen_door_side" in data else "south",
        center_pen_shift_toward_arena_center=float(data["center_pen_shift"])
        if "center_pen_shift" in data
        else 0.0,
        arena_mid_wall_y=float(data["arena_mid_wall_y"]) if "arena_mid_wall_y" in data else 0.0,
        spawn_arena_walls=bool(int(data["spawn_arena_walls"])) if "spawn_arena_walls" in data else True,
        distance_goal_kind=str(data["distance_goal_kind"])
        if "distance_goal_kind" in data
        else DISTANCE_GOAL_PEN_INTERIOR,
        distance_goal_xy=(
            float(data["distance_goal_x"]) if "distance_goal_x" in data else 0.0,
            float(data["distance_goal_y"]) if "distance_goal_y" in data else 0.0,
        ),
    )


def lut_meta_matches_cfg(meta: CenterYardPenDistanceLUTMeta, cfg: "Go2MultiAgentCenterYardFlatEnvCfg") -> bool:
    pen_cx, pen_cy = cfg.center_pen_center_xy
    cell = float(cfg.distance_lut_cell_size)
    expected_goal_xy = resolve_opposite_arena_wall_midpoint_xy(obstacle_params_from_env_cfg(cfg))
    return (
        meta.distance_field_kind == DISTANCE_FIELD_KIND
        and abs(meta.arena_side_length - float(cfg.arena_side_length)) < 1e-6
        and abs(meta.center_pen_side_length - float(cfg.center_pen_side_length)) < 1e-6
        and abs(meta.cell_size - cell) < 1e-9
        and abs(meta.pen_center_xy[0] - float(pen_cx)) < 1e-6
        and abs(meta.pen_center_xy[1] - float(pen_cy)) < 1e-6
        and abs(meta.arena_wall_thickness - float(cfg.arena_wall_thickness)) < 1e-6
        and abs(meta.center_pen_wall_thickness - float(cfg.center_pen_wall_thickness)) < 1e-6
        and abs(meta.center_pen_door_gap - float(cfg.center_pen_door_gap)) < 1e-6
        and abs(
            meta.center_pen_side_wall_door_extension - float(cfg.center_pen_side_wall_door_extension)
        ) < 1e-6
        and meta.center_pen_door_side.lower() == str(cfg.center_pen_door_side).lower()
        and abs(meta.center_pen_shift_toward_arena_center - float(cfg.center_pen_shift_toward_arena_center)) < 1e-6
        and abs(meta.arena_mid_wall_y - float(getattr(cfg, "arena_mid_wall_y", 0.0))) < 1e-6
        and meta.spawn_arena_walls == bool(cfg.spawn_arena_walls)
        and meta.distance_goal_kind == DISTANCE_GOAL_OPPOSITE_ARENA_WALL_MID
        and abs(meta.distance_goal_xy[0] - expected_goal_xy[0]) < 1e-6
        and abs(meta.distance_goal_xy[1] - expected_goal_xy[1]) < 1e-6
    )


def save_center_yard_pen_distance_lut_npz(
    path: str | Path,
    params: CenterYardObstacleFieldParams | None = None,
    **legacy_kwargs,
) -> CenterYardPenDistanceLUTMeta:
    """构建并保存障碍物感知测地距离查表 ``.npz``。"""
    if params is None:
        pen_center = legacy_kwargs.pop("center_pen_center_xy")
        params = CenterYardObstacleFieldParams(
            arena_side_length=float(legacy_kwargs.pop("arena_side_length")),
            center_pen_side_length=float(legacy_kwargs.pop("center_pen_side_length")),
            center_pen_center_xy=tuple(pen_center),
            cell_size=float(legacy_kwargs.pop("cell_size")),
            **legacy_kwargs,
        )
    table, grad_x, grad_y, raw_meta = build_obstacle_aware_pen_distance_lut_numpy(params)
    meta = _meta_from_build_dict(raw_meta)
    out = Path(path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"table": table, "grad_x": grad_x, "grad_y": grad_y}
    payload.update(_meta_to_npz_arrays(meta))
    np.savez_compressed(out, **payload)
    return meta


def load_center_yard_pen_distance_lut_npz(
    path: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, CenterYardPenDistanceLUTMeta]:
    lut_path = Path(path).expanduser().resolve()
    if not lut_path.is_file():
        raise FileNotFoundError(f"CenterYard pen distance LUT not found: {lut_path}")
    with np.load(lut_path, allow_pickle=False) as data:
        table = np.asarray(data["table"], dtype=np.float32)
        meta = _meta_from_npz(data)
        if "grad_x" in data and "grad_y" in data:
            grad_x = np.asarray(data["grad_x"], dtype=np.float32)
            grad_y = np.asarray(data["grad_y"], dtype=np.float32)
        else:
            grad_x, grad_y = compute_pen_distance_gradient_xy_numpy(table, meta.cell_size)
    if table.shape != meta.shape:
        raise ValueError(f"LUT shape mismatch: table {table.shape} vs meta {meta.shape}")
    if grad_x.shape != table.shape or grad_y.shape != table.shape:
        raise ValueError(
            f"LUT gradient shape mismatch: grad {grad_x.shape}/{grad_y.shape} vs table {table.shape}"
        )
    return table, grad_x, grad_y, meta


def resolve_pen_distance_lut_path(cfg: "Go2MultiAgentCenterYardFlatEnvCfg") -> Path:
    raw = str(getattr(cfg, "distance_lut_path", "") or "").strip()
    if raw:
        p = Path(raw).expanduser()
        if not p.is_absolute():
            p = Path(__file__).resolve().parent / p
        return p.resolve()
    return default_bundled_pen_distance_lut_path()


class CenterYardPenDistanceLUT:
    """GPU/CPU 可查的障碍物感知测地距离场（扁平索引，含预计算梯度）。"""

    def __init__(
        self,
        table: torch.Tensor,
        meta: CenterYardPenDistanceLUTMeta,
        device: torch.device | str,
        grad_x: np.ndarray | torch.Tensor | None = None,
        grad_y: np.ndarray | torch.Tensor | None = None,
    ):
        self.device = torch.device(device)
        self.meta = meta
        self.nx = int(meta.shape[1])
        self.ny = int(meta.shape[0])
        table = table.to(device=self.device, dtype=torch.float32)
        self.table = table.reshape(-1)
        if grad_x is None or grad_y is None:
            gx, gy = compute_pen_distance_gradient_xy_numpy(
                table.reshape(self.ny, self.nx).detach().cpu().numpy(),
                meta.cell_size,
            )
            grad_x, grad_y = gx, gy
        self.grad_x = torch.as_tensor(grad_x, device=self.device, dtype=torch.float32).reshape(-1)
        self.grad_y = torch.as_tensor(grad_y, device=self.device, dtype=torch.float32).reshape(-1)

    @classmethod
    def from_numpy(
        cls,
        table: np.ndarray,
        meta: CenterYardPenDistanceLUTMeta,
        device: torch.device | str,
        grad_x: np.ndarray | None = None,
        grad_y: np.ndarray | None = None,
    ):
        return cls(torch.from_numpy(table), meta, device, grad_x=grad_x, grad_y=grad_y)

    @classmethod
    def from_npz(cls, path: str | Path, device: torch.device | str = "cpu") -> "CenterYardPenDistanceLUT":
        table, grad_x, grad_y, meta = load_center_yard_pen_distance_lut_npz(path)
        return cls.from_numpy(table, meta, device, grad_x=grad_x, grad_y=grad_y)

    @classmethod
    def from_cfg(
        cls,
        cfg: "Go2MultiAgentCenterYardFlatEnvCfg",
        device: torch.device | str = "cpu",
    ) -> "CenterYardPenDistanceLUT":
        lut_path = resolve_pen_distance_lut_path(cfg)
        if lut_path.is_file():
            table, grad_x, grad_y, meta = load_center_yard_pen_distance_lut_npz(lut_path)
            if not lut_meta_matches_cfg(meta, cfg):
                raise ValueError(
                    "CenterYard pen distance LUT mismatch (obstacle geodesic params differ). "
                    f"Loaded {lut_path}. Regenerate: "
                    "python scripts/tools/generate_center_yard_pen_distance_lut.py "
                    "or set distance_lut_build_at_runtime=True."
                )
            return cls.from_numpy(table, meta, device, grad_x=grad_x, grad_y=grad_y)

        if bool(getattr(cfg, "distance_lut_build_at_runtime", False)):
            table, grad_x, grad_y, meta = build_center_yard_pen_distance_lut_from_cfg_numpy(cfg)
            return cls.from_numpy(table, meta, device, grad_x=grad_x, grad_y=grad_y)

        raise FileNotFoundError(
            f"CenterYard pen distance LUT file missing: {lut_path}. "
            "Run: python scripts/tools/generate_center_yard_pen_distance_lut.py"
        )

    def _flat_index(self, xy: torch.Tensor) -> torch.Tensor:
        x = xy[..., 0]
        y = xy[..., 1]
        ix = torch.floor((x - self.meta.x_min) / self.meta.cell_size).long()
        iy = torch.floor((y - self.meta.y_min) / self.meta.cell_size).long()
        ix = ix.clamp(0, self.nx - 1)
        iy = iy.clamp(0, self.ny - 1)
        return iy * self.nx + ix

    def query(self, xy: torch.Tensor) -> torch.Tensor:
        """``xy`` (..., 2) env 局部坐标 → (...,) 测地距离（米）；仅门对侧外场墙目标点为 0，围栏内部不为 0。"""
        return self.table[self._flat_index(xy)]

    def query_distance_and_gradient_xy(self, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``xy`` (..., 2) → (...,) 距离与 (..., 2) 梯度；共享一次网格索引。"""
        idx = self._flat_index(xy)
        dist = self.table[idx]
        grad = torch.stack((self.grad_x[idx], self.grad_y[idx]), dim=-1)
        return dist, grad

    def query_gradient_xy(self, xy: torch.Tensor) -> torch.Tensor:
        """``xy`` (..., 2) → (..., 2) 预存网格梯度（米/米），一次索引查 ``grad_x``/``grad_y``。"""
        return self.query_distance_and_gradient_xy(xy)[1]

    def query_optimal_velocity_direction_xy(self, xy: torch.Tensor) -> torch.Tensor:
        """``xy`` (..., 2) → (..., 2) 使测地杆距下降最快的单位速度方向；梯度为零处返回零向量。"""
        direction = -self.query_distance_and_gradient_xy(xy)[1]
        norm = torch.linalg.norm(direction, dim=-1, keepdim=True)
        return torch.where(norm > 1e-6, direction / norm, torch.zeros_like(direction))
