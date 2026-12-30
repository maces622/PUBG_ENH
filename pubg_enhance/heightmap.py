"""高度图采样 (16-bit PNG + meta.json)。"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


class HeightMap:
    """世界坐标 (米) → 地面高度 (米), 双线性插值。

    高度图是 2.5D 地形: 只有地表, 不含建筑、桥、石头。
    """

    def __init__(self, png_path: str | Path, meta_path: str | Path):
        meta = json.loads(Path(meta_path).read_text())
        hm = cv2.imread(str(png_path), cv2.IMREAD_UNCHANGED)
        if hm is None or hm.dtype != np.uint16:
            raise ValueError(f"高度图应为 16-bit PNG: {png_path}")
        self.meta = meta
        self.m_per_px = float(meta["meters_per_pixel"])
        self.world_size_m = float(meta["map_size_m"])
        self.z = meta["min_z_m"] + (hm.astype(np.float32) / 65535.0) * (meta["max_z_m"] - meta["min_z_m"])

    def sample(self, x: float, y: float) -> float:
        """世界坐标 (x, y) 处的地面高度。高度图像素中心对应世界坐标 (px + 0.5)·m_per_px。"""
        h, w = self.z.shape
        u = float(np.clip(x / self.m_per_px - 0.5, 0, w - 1.001))
        v = float(np.clip(y / self.m_per_px - 0.5, 0, h - 1.001))
        u0, v0 = int(u), int(v)
        fu, fv = u - u0, v - v0
        p = self.z[v0 : v0 + 2, u0 : u0 + 2]
        return float((p[0, 0] * (1 - fu) + p[0, 1] * fu) * (1 - fv) + (p[1, 0] * (1 - fu) + p[1, 1] * fu) * fv)
