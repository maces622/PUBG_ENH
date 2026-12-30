"""固定布局: 1× 缩放下地图区域在截图里的位置, 以及像素 ↔ 世界坐标的换算。

固定用 1× 缩放 (整张地图铺满屏幕高度) 时, 地图区域和缩放比例每次都一样, 标定一次即可;
之后每张截图直接查表换算, 不必再做特征配准。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from .geometry import Registration
from .grid import excess_profile


@dataclass(frozen=True)
class Layout:
    map_name: str
    world_size_m: float
    screen: tuple[int, int]  # 截图尺寸 (w, h)
    origin_px: tuple[float, float]  # 世界 (0, 0) 在截图里的像素坐标
    size_px: int  # 地图区域边长 (像素)
    # 压在地图上的 UI 区域 (截图像素 x0, y0, x1, y1): 找标记时跳过, 免得把工具栏图标当成标点
    ui_exclude: tuple[tuple[int, int, int, int], ...] = ()

    @property
    def m_per_px(self) -> float:
        return self.world_size_m / self.size_px

    def world(self, u: float, v: float) -> tuple[float, float]:
        a = self.m_per_px
        return (u - self.origin_px[0]) * a, (v - self.origin_px[1]) * a

    def px(self, x: float, y: float) -> tuple[float, float]:
        a = self.m_per_px
        return x / a + self.origin_px[0], y / a + self.origin_px[1]

    def map_rect(self) -> tuple[int, int, int, int]:
        """地图区域在截图里的像素范围 (x0, y0, x1, y1), 裁剪到屏幕内。"""
        x0 = max(0, int(np.ceil(self.origin_px[0])))
        y0 = max(0, int(np.ceil(self.origin_px[1])))
        x1 = min(self.screen[0], int(np.floor(self.origin_px[0] + self.size_px)))
        y1 = min(self.screen[1], int(np.floor(self.origin_px[1] + self.size_px)))
        return x0, y0, x1, y1

    def default_ui_exclude(self) -> tuple[tuple[int, int, int, int], ...]:
        """1× 地图上几块固定 UI 的位置 (按地图区域的比例给): 顶部页签、底部中间的进度条、右下角工具栏。"""
        x0, y0, _, _ = self.map_rect()
        n = self.size_px
        return (
            (x0 + int(0.12 * n), y0, x0 + int(0.86 * n), y0 + int(0.06 * n)),
            (x0 + int(0.30 * n), y0 + int(0.95 * n), x0 + int(0.70 * n), y0 + n),
            (x0 + int(0.745 * n), y0 + int(0.925 * n), x0 + n, y0 + n),
        )

    def in_ui(self, u: float, v: float) -> bool:
        return any(x0 <= u < x1 and y0 <= v < y1 for x0, y0, x1, y1 in self.ui_exclude)

    def registration(self) -> Registration:
        a = self.m_per_px
        b = (-self.origin_px[0] * a, -self.origin_px[1] * a)
        return Registration.from_scale_translation(self.map_name, a, b, method="layout")

    def verify(self, image_bgr: np.ndarray, major_spacing: float, min_z: float = 4.0, tol_px: float = 1.5) -> tuple[int, int]:
        """检查主格线是否落在预期位置。返回 (吻合的线数, 视野内的线数)。

        每张截图都做这个快速校验: 地图区域被挪动、缩放或换成别的地图时, 吻合数会明显下降。
        """
        x0, y0, x1, y1 = self.map_rect()
        gray = cv2.cvtColor(image_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        cell = major_spacing / self.m_per_px
        n_cells = int(round(self.world_size_m / major_spacing))
        hit = total = 0
        for axis, n, off in ((0, gray.shape[1], x0), (1, gray.shape[0], y0)):
            e, z, _ = excess_profile(gray, axis=axis)
            org = self.origin_px[axis] - off
            for k in range(n_cells + 1):
                u = org + k * cell
                if u < 3 or u > n - 4:  # 贴着视野边缘的线被 UI 边框挡住, 不算
                    continue
                total += 1
                c = int(round(u))
                if np.abs(z[max(0, c - 2) : c + 3]).max() >= min_z:
                    hit += 1
        return hit, total

    @classmethod
    def calibrate(cls, reg: Registration, screen: tuple[int, int], world_size_m: float) -> "Layout":
        """由一次完整配准 (特征 + 网格) 的结果推出固定布局。

        边长取整 (1× 下地图区域是整数像素见方); 原点优先用网格线反推 (比特征结果准一个量级);
        网格线取整到像素时, 地图边缘也在像素边界上, 原点取整到半像素。
        """
        a_f = reg.m_per_px
        size_px = int(round(world_size_m / a_f))
        a = world_size_m / size_px
        origin = [-reg.world_from_px[0, 2] / a_f, -reg.world_from_px[1, 2] / a_f]
        snapped = False
        if reg.grid:
            for axis, key in ((0, "x"), (1, "y")):
                d = reg.grid.get(key, {})
                pos, world = d.get("pos"), d.get("world")
                if pos and world and len(pos) >= 1:  # 一条线也够定原点 (缩放已由边长取整确定)
                    origin[axis] = float(np.median(np.asarray(pos) - np.asarray(world) / a))
                    snapped = snapped or bool(d.get("snapped"))
        # 游戏的地图边缘画在像素边界上: 估计值离半像素不到 0.3 px 就取整到半像素
        half = [round(v * 2) / 2 for v in origin]
        if snapped or all(abs(o - h) <= 0.3 for o, h in zip(origin, half)):
            origin = half
        layout = cls(reg.map_name, world_size_m, tuple(screen), (origin[0], origin[1]), size_px)
        return replace(layout, ui_exclude=layout.default_ui_exclude())

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "map_name": self.map_name, "world_size_m": self.world_size_m,
            "screen": list(self.screen), "origin_px": list(self.origin_px), "size_px": self.size_px,
            "ui_exclude": [list(r) for r in self.ui_exclude],
        }, indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "Layout":
        d = json.loads(Path(path).read_text())
        return cls(d["map_name"], float(d["world_size_m"]), tuple(d["screen"]), tuple(d["origin_px"]), int(d["size_px"]),
                   tuple(tuple(int(v) for v in r) for r in d.get("ui_exclude", [])))
