"""SIFT 特征: 提取、按网格均匀化、ratio-test 匹配, 以及底图特征索引的磁盘缓存。"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

INDEX_VERSION = 1


@dataclass
class FeatureSet:
    xy: np.ndarray  # (N, 2) float32
    size: np.ndarray  # (N,) float32
    angle: np.ndarray  # (N,) float32
    resp: np.ndarray  # (N,) float32
    desc: np.ndarray  # (N, 128) float32

    def __len__(self) -> int:
        return len(self.xy)

    def take(self, idx: np.ndarray) -> "FeatureSet":
        return FeatureSet(self.xy[idx], self.size[idx], self.angle[idx], self.resp[idx], self.desc[idx])

    @classmethod
    def empty(cls) -> "FeatureSet":
        return cls(
            np.zeros((0, 2), np.float32), np.zeros(0, np.float32),
            np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros((0, 128), np.float32),
        )


def clahe_gray(gray: np.ndarray, clip: float = 2.0, grid: int = 8) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(gray)


def sift_features(gray: np.ndarray, nfeatures: int = 0) -> FeatureSet:
    """灰度图 → SIFT 特征。nfeatures=0 表示不设上限。"""
    kps, desc = cv2.SIFT_create(nfeatures=nfeatures).detectAndCompute(gray, None)
    if not kps or desc is None:
        return FeatureSet.empty()
    return FeatureSet(
        xy=np.array([k.pt for k in kps], np.float32),
        size=np.array([k.size for k in kps], np.float32),
        angle=np.array([k.angle for k in kps], np.float32),
        resp=np.array([k.response for k in kps], np.float32),
        desc=np.ascontiguousarray(desc, np.float32),
    )


def select_uniform(fs: FeatureSet, tile_px: float, per_tile: int) -> FeatureSet:
    """每格只保留响应最强的 per_tile 个, 让特征在地图上分布均匀。

    SIFT 天然扎堆在城镇, 海上/野外几乎没有; 均匀化后放大到任意区域都有特征可用。
    """
    if len(fs) == 0:
        return fs
    tx = np.floor(fs.xy[:, 0] / tile_px).astype(np.int64)
    ty = np.floor(fs.xy[:, 1] / tile_px).astype(np.int64)
    key = ty * 1_000_003 + tx
    order = np.lexsort((-fs.resp, key))  # 先按格子, 格内按响应从强到弱
    keys = key[order]
    first = np.r_[True, keys[1:] != keys[:-1]]
    group_start = np.maximum.accumulate(np.where(first, np.arange(len(order)), 0))
    rank = np.arange(len(order)) - group_start
    return fs.take(order[rank < per_tile])


def build_flann(desc: np.ndarray) -> cv2.FlannBasedMatcher:
    m = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=128))
    m.add([np.ascontiguousarray(desc, np.float32)])
    m.train()
    return m


def knn_ratio(
    desc_a: np.ndarray, desc_b: np.ndarray, ratio: float = 0.8, matcher_b: cv2.FlannBasedMatcher | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """a→b 方向的 Lowe ratio test。返回 (idx_a, idx_b, dist)。"""
    if len(desc_a) == 0 or len(desc_b) < 2:  # k=2 的近邻搜索要求索引里至少 2 个特征
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float32)
    if matcher_b is None:
        matcher_b = build_flann(desc_b)
    ia, ib, dd = [], [], []
    for i, pair in enumerate(matcher_b.knnMatch(desc_a, k=2)):
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:
            ia.append(i)
            ib.append(m.trainIdx)
            dd.append(m.distance)
    return np.array(ia, np.int64), np.array(ib, np.int64), np.array(dd, np.float32)


def mutual_match(desc_a: np.ndarray, desc_b: np.ndarray, ratio: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    """双向 ratio test + 互为最近邻。返回 (idx_a, idx_b)。"""
    ia, ib, _ = knn_ratio(desc_a, desc_b, ratio)
    ja, jb, _ = knn_ratio(desc_b, desc_a, ratio)
    back = dict(zip(ja.tolist(), jb.tolist()))  # b 的索引 → 它在 a 里的最佳匹配 (ja 是 b 侧下标, jb 是 a 侧下标)
    keep = [k for k in range(len(ia)) if back.get(int(ib[k])) == int(ia[k])]
    return ia[keep], ib[keep]


@dataclass
class FeatureIndex:
    """底图某一金字塔层级上的特征集合。"""

    level: int
    m_per_px: float
    features: FeatureSet

    def save(self, path: str | Path, fingerprint: str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {"version": INDEX_VERSION, "level": self.level, "m_per_px": self.m_per_px, "fingerprint": fingerprint}
        np.savez_compressed(
            path, meta=json.dumps(meta), xy=self.features.xy, size=self.features.size,
            angle=self.features.angle, resp=self.features.resp, desc=self.features.desc,
        )

    @classmethod
    def load(cls, path: str | Path, fingerprint: str) -> "FeatureIndex | None":
        try:
            with np.load(path, allow_pickle=False) as z:
                meta = json.loads(str(z["meta"]))
                if meta.get("version") != INDEX_VERSION or meta.get("fingerprint") != fingerprint:
                    return None
                fs = FeatureSet(z["xy"], z["size"], z["angle"], z["resp"], z["desc"])
            return cls(level=int(meta["level"]), m_per_px=float(meta["m_per_px"]), features=fs)
        except (OSError, ValueError, KeyError):
            return None


def index_fingerprint(base_sha256: str | None, base_size: int, level: int, max_features: int, tile_px: int) -> str:
    return json.dumps({"sha256": base_sha256, "size": base_size, "level": level,
                       "max_features": max_features, "tile_px": tile_px, "v": INDEX_VERSION}, sort_keys=True)


def load_or_build_index(
    gray: np.ndarray,
    *,
    level: int,
    m_per_px: float,
    cache_path: str | Path,
    fingerprint: str,
    max_features: int,
    tile_px: int,
) -> FeatureIndex:
    cached = FeatureIndex.load(cache_path, fingerprint)
    if cached is not None:
        return cached
    fs = sift_features(gray, nfeatures=0)
    fs = select_uniform(fs, tile_px, per_tile=max(1, int(np.ceil(max_features / (gray.shape[0] / tile_px) ** 2))))
    idx = FeatureIndex(level=level, m_per_px=m_per_px, features=fs)
    idx.save(cache_path, fingerprint)
    return idx
