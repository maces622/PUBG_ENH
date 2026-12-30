"""合成"游戏截图": 从底图按给定缩放/平移渲染, 再叠加网格线、标点、玩家箭头、毒圈。

用途: 拿到真实截图之前, 用已知真值验证配准精度。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .geometry import Registration
from .maps import BaseMap


@dataclass
class SyntheticShot:
    image: np.ndarray  # 整张"屏幕" (BGR)
    roi: tuple[int, int, int, int]  # 地图区域在屏幕里的位置 (x, y, w, h)
    truth: Registration  # 真值: 屏幕像素 → 世界坐标
    m_per_px: float
    params: dict = field(default_factory=dict)


def _blend_line(view: np.ndarray, axis: int, u: float, alpha: float, width: int, aa: bool, dark: bool = True) -> None:
    """沿 axis 画一条中心在 u 的线 (alpha 混合)。像素下标约定: 像素 k 的中心在连续坐标 k+0.5。

    dark=True 画暗线 (PUBG 的网格线比底色暗), 否则画亮线。
    """
    n = view.shape[1] if axis == 0 else view.shape[0]
    target = 0 if dark else 255

    def blend(k: int, a: float) -> None:
        sl = view[:, k] if axis == 0 else view[k, :]
        sl[:] = (sl * (1 - a) + target * a).astype(np.uint8)

    if aa:  # 按覆盖率混合: 线的连续范围 [U - width/2, U + width/2] 与各像素的重叠
        U = u + 0.5
        for k in range(max(0, int(np.floor(U - width / 2))), min(n, int(np.ceil(U + width / 2)) + 1)):
            cov = min(k + 1, U + width / 2) - max(k, U - width / 2)
            if cov > 0:
                blend(k, alpha * min(1.0, cov))
    else:  # 不抗锯齿: 画 width 个像素, 使它们的中心最接近 u
        k0 = int(np.floor(u - (width - 1) / 2 + 0.5))
        for k in range(max(0, k0), min(n, k0 + width)):
            blend(k, alpha)


def draw_grid(
    view: np.ndarray,
    truth: Registration,
    offset: tuple[int, int],
    *,
    minor: float = 100.0,
    major: float = 1000.0,
    minor_alpha: float = 0.2,
    major_alpha: float = 0.4,
    origin: tuple[float, float] = (0.0, 0.0),
    aa: bool = False,
    dark: bool = True,
) -> None:
    """按世界坐标在 view 上画网格线 (细线每 minor 米, 主线每 major 米)。"""
    h, w = view.shape[:2]
    a = truth.m_per_px
    for axis, n, off in ((0, w, offset[0]), (1, h, offset[1])):
        b = truth.world_from_px[axis, 2]
        lo, hi = sorted((a * off + b, a * (off + n) + b))
        k0 = int(np.ceil((lo - origin[axis]) / minor))
        k1 = int(np.floor((hi - origin[axis]) / minor))
        for k in range(k0, k1 + 1):
            X = origin[axis] + k * minor
            d = X - origin[axis]
            is_major = abs(d - round(d / major) * major) < 1e-6
            _blend_line(view, axis, (X - b) / a - off, major_alpha if is_major else minor_alpha, 2 if is_major else 1, aa, dark)


def _draw_marker(view: np.ndarray, x: int, y: int, color: tuple[int, int, int], label: str) -> None:
    cv2.circle(view, (x, y), 9, color, -1, cv2.LINE_AA)
    cv2.circle(view, (x, y), 9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.fillPoly(view, [np.array([[x - 6, y + 6], [x + 6, y + 6], [x, y + 18]], np.int32)], color, cv2.LINE_AA)
    cv2.putText(view, label, (x + 12, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(view, label, (x + 12, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def _draw_player(view: np.ndarray, x: int, y: int, heading: float) -> None:
    overlay = view.copy()
    cv2.ellipse(overlay, (x, y), (70, 70), heading, -35, 35, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.25, view, 0.75, 0, dst=view)
    th = np.deg2rad(heading)
    tip = (x + 12 * np.cos(th), y - 12 * np.sin(th))
    left = (x + 8 * np.cos(th + 2.4), y - 8 * np.sin(th + 2.4))
    right = (x + 8 * np.cos(th - 2.4), y - 8 * np.sin(th - 2.4))
    cv2.fillPoly(view, [np.array([tip, left, right], np.int32)], (60, 200, 255), cv2.LINE_AA)


def make_screenshot(
    base: BaseMap,
    *,
    center_world: tuple[float, float],
    m_per_px: float,
    roi_size: tuple[int, int] = (1080, 1080),
    offset: tuple[int, int] = (160, 0),
    grid: bool = True,
    grid_aa: bool = False,
    n_markers: int = 6,
    player: bool = True,
    zones: bool = True,
    darken: float = 0.0,
    noise: float = 0.0,
    jpeg_quality: int | None = None,
    seed: int = 0,
) -> SyntheticShot:
    rng = np.random.default_rng(seed)
    w, h = roi_size
    ox, oy = offset
    a = float(m_per_px)
    b = np.array([center_world[0] - a * (ox + w / 2), center_world[1] - a * (oy + h / 2)])
    truth = Registration.from_scale_translation(base.spec.name, a, b)
    view = base.render(np.array([[a, 0.0, a * ox + b[0]], [0.0, a, a * oy + b[1]]]), (w, h)).copy()
    if darken > 0:
        view = (view * (1 - darken)).astype(np.uint8)
    if grid:
        draw_grid(view, truth, offset, minor=base.spec.minor_spacing, major=base.spec.major_spacing,
                  origin=base.spec.grid_origin_m, aa=grid_aa)
    if zones:
        for _ in range(2):
            c = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            cv2.circle(view, c, int(rng.integers(150, 500)), (255, 255, 255) if rng.random() < 0.5 else (255, 120, 40), 3, cv2.LINE_AA)
    colors = [(40, 220, 255), (40, 140, 255), (255, 160, 40), (80, 220, 80)]
    for _ in range(n_markers):
        x, y = int(rng.integers(20, w - 80)), int(rng.integers(20, h - 40))
        _draw_marker(view, x, y, colors[int(rng.integers(0, 4))], f"{int(rng.integers(60, 700))}m")
    if player:
        _draw_player(view, int(rng.integers(100, w - 100)), int(rng.integers(100, h - 100)), float(rng.uniform(0, 360)))
    if noise > 0:
        view = np.clip(view.astype(np.int16) + rng.normal(0, noise, view.shape), 0, 255).astype(np.uint8)
    if jpeg_quality is not None:
        ok, enc = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
        view = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    screen = np.full((h + 2 * oy, w + 2 * ox, 3), 24, np.uint8)
    screen[oy : oy + h, ox : ox + w] = view
    params = dict(center_world=center_world, m_per_px=a, roi_size=roi_size, grid=grid, grid_aa=grid_aa,
                  n_markers=n_markers, player=player, zones=zones, darken=darken, noise=noise, jpeg_quality=jpeg_quality, seed=seed)
    return SyntheticShot(screen, (ox, oy, w, h), truth, a, params)


def registration_error(reg: Registration, truth: Registration, roi: tuple[int, int, int, int]) -> dict[str, float]:
    """在 ROI 的四角 + 中心比较估计与真值。返回最大/平均误差 (米) 和折合的屏幕像素。"""
    x, y, w, h = roi
    pts = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h], [x + w / 2, y + h / 2]], np.float64)
    d = np.linalg.norm(reg.world_many(pts) - truth.world_many(pts), axis=1)
    return {"max_m": float(d.max()), "mean_m": float(d.mean()), "max_px": float(d.max() / truth.m_per_px)}
