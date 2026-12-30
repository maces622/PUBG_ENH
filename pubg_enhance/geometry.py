"""配准结果的几何表示, 以及「各向同性缩放 + 平移」模型的最小二乘拟合与 RANSAC。"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Registration:
    """屏幕像素 ↔ 世界坐标 (米) 的变换及其诊断信息。

    world_from_px 是 3×3 齐次矩阵: [x, y, w]^T = H @ [u, v, 1]^T。
    PC 端地图正北朝上, 所以实际是 world = a·(u, v) + b; 用齐次形式是为了以后能直接换成
    手机拍照版的单应矩阵。
    """

    map_name: str
    world_from_px: np.ndarray
    method: str = "features"
    inliers: int = 0
    matches: int = 0
    rms_px: float = float("nan")
    grid: dict | None = None
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def m_per_px(self) -> float:
        return float(np.sqrt(abs(np.linalg.det(self.world_from_px[:2, :2]))))

    def world(self, u: float, v: float) -> tuple[float, float]:
        p = self.world_from_px @ np.array([u, v, 1.0])
        return float(p[0] / p[2]), float(p[1] / p[2])

    def px(self, x: float, y: float) -> tuple[float, float]:
        p = np.linalg.inv(self.world_from_px) @ np.array([x, y, 1.0])
        return float(p[0] / p[2]), float(p[1] / p[2])

    def world_many(self, uv: np.ndarray) -> np.ndarray:
        uv = np.asarray(uv, np.float64).reshape(-1, 2)
        hom = np.c_[uv, np.ones(len(uv))] @ self.world_from_px.T
        return hom[:, :2] / hom[:, 2:3]

    @classmethod
    def from_scale_translation(cls, map_name: str, a: float, b: np.ndarray | tuple[float, float], **kw) -> "Registration":
        H = np.array([[a, 0.0, b[0]], [0.0, a, b[1]], [0.0, 0.0, 1.0]])
        return cls(map_name=map_name, world_from_px=H, **kw)


def fit_scale_translation(src: np.ndarray, dst: np.ndarray, mask: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    """最小二乘拟合 dst = a·src + b。"""
    if mask is not None:
        src, dst = src[mask], dst[mask]
    ps, pd = src.mean(0), dst.mean(0)
    pc, dc = src - ps, dst - pd
    denom = float((pc * pc).sum())
    if denom < 1e-12:
        raise ValueError("退化: 匹配点全部重合")
    a = float((pc * dc).sum() / denom)
    return a, pd - a * ps


def ransac_scale_translation(
    src: np.ndarray,
    dst: np.ndarray,
    thresh_px: float,
    *,
    min_inliers: int = 12,
    max_iters: int = 3000,
    conf: float = 0.999,
    seed: int = 0,
) -> tuple[float, np.ndarray, np.ndarray, float] | None:
    """RANSAC 拟合 dst = a·src + b。

    残差按屏幕像素计 (|dst − (a·src + b)| / a < thresh_px), 这样阈值与地图缩放无关。
    返回 (a, b, 内点掩码, 内点残差 RMS[px]); 失败返回 None。
    """
    src = np.asarray(src, np.float64)
    dst = np.asarray(dst, np.float64)
    n = len(src)
    if n < 2:
        return None
    rng = np.random.default_rng(seed)
    best_mask: np.ndarray | None = None
    best_n = 0
    done, batch = 0, 200
    while done < max_iters:
        k = min(batch, max_iters - done)
        done += k
        i = rng.integers(0, n, k)
        j = rng.integers(0, n, k)
        ok = i != j
        i, j = i[ok], j[ok]
        ds, dd = src[j] - src[i], dst[j] - dst[i]
        denom = (ds * ds).sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            a = np.where(denom > 1e-9, (ds * dd).sum(1) / np.maximum(denom, 1e-9), 0.0)
        ok = a > 1e-12
        if not ok.any():
            continue
        a, i = a[ok], i[ok]
        b = dst[i] - a[:, None] * src[i]  # (k, 2)
        err = np.linalg.norm(a[:, None, None] * src[None] + b[:, None, :] - dst[None], axis=2) / a[:, None]
        inl = err < thresh_px
        cnt = inl.sum(1)
        top = int(cnt.argmax())
        if cnt[top] > best_n:
            best_n, best_mask = int(cnt[top]), inl[top]
            w = best_n / n
            need = np.log(1 - conf) / np.log(max(1 - w * w, 1e-12)) if w > 0 else np.inf
            if done >= need:
                break
        batch = 500
    if best_mask is None or best_n < min_inliers:
        return None

    a, b = fit_scale_translation(src, dst, best_mask)
    for _ in range(2):  # 在内点上重拟合, 收紧
        mask = np.linalg.norm(a * src + b - dst, axis=1) / a < thresh_px
        if mask.sum() < min_inliers:
            break
        a, b = fit_scale_translation(src, dst, mask)
    err = np.linalg.norm(a * src + b - dst, axis=1) / a
    mask = err < thresh_px
    if mask.sum() < min_inliers:
        return None
    rms = float(np.sqrt((err[mask] ** 2).mean()))
    return a, b, mask, rms


class RegistrationError(RuntimeError):
    """无法把截图配准到底图。"""
