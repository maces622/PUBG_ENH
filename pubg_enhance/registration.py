"""截图 → 世界坐标。

两级配准:
  1. 粗配准: 截图特征 vs 底图的多层级全局索引 (L3 1024 → L1 4096), RANSAC 求缩放+平移。
     层级按分辨率从粗到细试, 因为截图缩放未知, 1× 缩放要配 L3, 8× 缩放要配 L1。
  2. 精配准: 按粗结果从底图裁出与截图同分辨率的局部块, 再做一次双向匹配 + RANSAC,
     把精度推到亚像素。裁块很小, 所以不需要给 8192² 的底图建全局索引。

之后可再用网格线精修 (grid.refine_with_grid)。
"""
from __future__ import annotations

import time
from typing import Callable

import cv2
import numpy as np

from .features import FeatureSet, build_flann, clahe_gray, index_fingerprint, knn_ratio, load_or_build_index, mutual_match, sift_features
from .geometry import Registration, RegistrationError, ransac_scale_translation
from .grid import refine_with_grid
from .maps import BaseMap

__all__ = ["Registrar", "Registration", "RegistrationError"]


class Registrar:
    def __init__(
        self,
        base: BaseMap,
        *,
        coarse_levels: tuple[int, ...] = (3, 2, 1),
        query_features: int = 4000,
        crop_features: int = 6000,
        index_features: dict[int, int] | None = None,
        ratio: float = 0.8,
        use_clahe: bool = True,
        log: Callable[[str], None] | None = None,
    ):
        self.base = base
        self.coarse_levels = tuple(coarse_levels)
        self.query_features = query_features
        self.crop_features = crop_features
        self.index_features = index_features or {1: 40000, 2: 25000, 3: 8000}
        self.ratio = ratio
        self.use_clahe = use_clahe
        self.log = log or (lambda msg: None)
        self._indexes: dict[int, tuple] = {}

    # ---- 底图特征索引 (首次使用时构建, 之后读磁盘缓存) ----
    def index(self, level: int):
        if level not in self._indexes:
            base = self.base
            m_per_px = base.level_m_per_px(level)
            tile = max(32, int(round(1000.0 / m_per_px)))  # 1 km 一格, 保证特征均匀覆盖
            max_features = self.index_features[level]
            asset = base.spec.base_map
            fp = index_fingerprint(asset.sha256, base.path.stat().st_size, level, max_features, tile)
            t0 = time.perf_counter()
            idx = load_or_build_index(
                base.gray(level), level=level, m_per_px=m_per_px,
                cache_path=base.cache_dir / f"sift_L{level}.npz", fingerprint=fp,
                max_features=max_features, tile_px=tile,
            )
            self.log(f"索引 L{level} ({base.width >> level}px): {len(idx.features)} 个特征, {time.perf_counter() - t0:.1f}s")
            self._indexes[level] = (idx, build_flann(idx.features.desc))
        return self._indexes[level]

    def warm_up(self) -> None:
        for level in self.coarse_levels:
            self.index(level)

    # ---- 主流程 ----
    def register(
        self,
        image_bgr: np.ndarray,
        roi: tuple[int, int, int, int] | None = None,
        *,
        prior: Registration | None = None,
        use_grid: bool = True,
    ) -> Registration:
        """把截图中的地图区域配准到底图。

        roi=(x, y, w, h) 是地图区域在整张截图里的位置; 省略则用整张图。
        prior 给出上一帧结果时跳过粗配准 (连续跟踪用)。
        """
        H_img, W_img = image_bgr.shape[:2]
        x0, y0, w, h = roi if roi is not None else (0, 0, W_img, H_img)
        view = image_bgr[y0 : y0 + h, x0 : x0 + w]
        if view.size == 0:
            raise RegistrationError("ROI 为空")
        gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
        prep = clahe_gray(gray) if self.use_clahe else gray
        t0 = time.perf_counter()
        q = sift_features(prep, nfeatures=self.query_features)
        timings = {"sift": time.perf_counter() - t0}
        if len(q) < 30:
            raise RegistrationError(f"截图特征太少 ({len(q)})")

        if prior is None:
            t0 = time.perf_counter()
            a, b, n_inl, n_m, rms, level = self._coarse(q, (x0, y0))
            timings["coarse"] = time.perf_counter() - t0
            method = f"coarse(L{level})"
        else:
            a, b, n_inl, n_m, rms = prior.m_per_px, prior.world_from_px[:2, 2].copy(), 0, 0, float("nan")
            method = "prior"

        t0 = time.perf_counter()
        fine = self._refine(q, a, b, (x0, y0, w, h))
        timings["fine"] = time.perf_counter() - t0
        if fine is not None:
            a, b, n_inl, n_m, rms = fine
            method += "+fine"

        reg = Registration.from_scale_translation(
            self.base.spec.name, a, b, method=method, inliers=n_inl, matches=n_m, rms_px=rms, timings=timings,
        )
        if use_grid:
            t0 = time.perf_counter()
            reg = self.apply_grid(gray, reg, (x0, y0))
            timings["grid"] = time.perf_counter() - t0
        return reg

    def apply_grid(self, gray: np.ndarray, reg: Registration, offset: tuple[int, int] = (0, 0)) -> Registration:
        """在已有配准结果上做网格线精修 (间距、原点都取自地图配置)。gray 是 ROI 的灰度图。"""
        spec = self.base.spec
        return refine_with_grid(
            gray, reg, offset, origin=spec.grid_origin_m, spacings=(spec.major_spacing, spec.minor_spacing),
        )

    # ---- 1. 粗配准 ----
    def _coarse(self, q: FeatureSet, offset: tuple[int, int]):
        best = None
        for level in self.coarse_levels:
            idx, matcher = self.index(level)
            iq, it, _ = knn_ratio(q.desc, idx.features.desc, self.ratio, matcher)
            if len(iq) < 12:
                continue
            src = q.xy[iq].astype(np.float64) + np.asarray(offset, np.float64)
            dst = self.base.world_from_level_px(idx.features.xy[it], level)
            res = ransac_scale_translation(src, dst, 3.0, min_inliers=12)
            if res is None:
                continue
            a, b, mask, rms = res
            n = int(mask.sum())
            self.log(f"粗配准 L{level}: 匹配 {len(iq)}, 内点 {n}, a={a:.3f} m/px, rms={rms:.2f}px")
            if best is None or n > best[2]:
                best = (a, b, n, len(iq), rms, level)
        if best is None:
            raise RegistrationError("粗配准失败: 没有任何层级能匹配上 (截图不是该地图?)")
        return best

    # ---- 2. 精配准 ----
    def _refine(self, q: FeatureSet, a: float, b: np.ndarray, roi: tuple[int, int, int, int], iters: int = 2):
        x0, y0, w, h = roi
        base = self.base
        corners = np.array([[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]], np.float64)
        result = None
        for it in range(iters):
            a_in, b_in = a, b
            level = base.level_for(a)
            s = base.level_m_per_px(level)
            n = base.width >> level
            cpx = (a * corners + b) / s - 0.5  # ROI 四角在该层级的像素坐标
            margin = (0.12 if it == 0 else 0.04) * max(w, h) * a / s
            cx0 = int(np.clip(np.floor(cpx[:, 0].min() - margin), 0, n - 1))
            cy0 = int(np.clip(np.floor(cpx[:, 1].min() - margin), 0, n - 1))
            cx1 = int(np.clip(np.ceil(cpx[:, 0].max() + margin), 0, n - 1))
            cy1 = int(np.clip(np.ceil(cpx[:, 1].max() + margin), 0, n - 1))
            if cx1 - cx0 < 48 or cy1 - cy0 < 48:
                break
            # 裁块按该层级自身的分辨率取样: 裁块像素 (u, v) = 层级像素 (cx0+u, cy0+v),
            # 世界坐标 = ((cx0+u) + 0.5)·s。注意这里用 s 而不是 a, cx0/cy0 是层级像素而非屏幕像素。
            origin = np.array([(cx0 + 0.5) * s, (cy0 + 0.5) * s])
            A_crop = np.array([[s, 0.0, origin[0]], [0.0, s, origin[1]]])
            crop = base.render(A_crop, (cx1 - cx0 + 1, cy1 - cy0 + 1), level=level, gray=True)
            prep = clahe_gray(crop) if self.use_clahe else crop
            c = sift_features(prep, nfeatures=self.crop_features)
            iq, ic = mutual_match(q.desc, c.desc, self.ratio)
            if len(iq) < 12:
                break
            src = q.xy[iq].astype(np.float64) + np.array([x0, y0])
            dst = c.xy[ic].astype(np.float64) * s + origin
            res = ransac_scale_translation(src, dst, 1.5, min_inliers=12)
            if res is None:
                break
            a, b, mask, rms = res
            n_inl = int(mask.sum())
            if abs(a / a_in - 1) > 0.05 or np.linalg.norm((a * corners + b) - (a_in * corners + b_in), axis=1).max() > 0.1 * a * max(w, h):
                self.log(f"精配准第 {it + 1} 轮结果与输入不一致, 放弃")
                break
            self.log(f"精配准第 {it + 1} 轮 (L{level}, {crop.shape[1]}x{crop.shape[0]}): 匹配 {len(iq)}, 内点 {n_inl}, a={a:.4f} m/px, rms={rms:.2f}px")
            result = (a, b, n_inl, len(iq), rms)
        return result
