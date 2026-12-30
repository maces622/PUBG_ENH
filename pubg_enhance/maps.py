"""地图规格与底图: 底图像素 ↔ 世界坐标（米）。

世界坐标系约定: 原点在地图西北角, x 向东, y 向南, 范围 [0, world_size_m]。
底图整张图覆盖整个世界范围, 所以底图 1 px = world_size_m / width 米。
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class AssetSpec:
    path: str  # 相对 assets_dir
    url: str
    sha256: str | None = None
    size: int | None = None


@dataclass(frozen=True)
class MapSpec:
    name: str
    display_name: str
    world_size_m: float
    base_map: AssetSpec
    heightmap: AssetSpec | None = None
    heightmap_meta: AssetSpec | None = None
    grid_origin_m: tuple[float, float] = (0.0, 0.0)
    grid_major_m: float | None = None  # 主格间距; None = 1020 m (实测: 8×8 和 2×2 地图都是 1020 m)
    grid_minor_m: float | None = None  # 细格间距; None = 102 m (尚未验证)

    @property
    def major_spacing(self) -> float:
        return self.grid_major_m if self.grid_major_m else 1020.0

    @property
    def minor_spacing(self) -> float:
        return self.grid_minor_m if self.grid_minor_m else 102.0


def _asset(d: dict | None) -> AssetSpec | None:
    if not d:
        return None
    return AssetSpec(path=d["path"], url=d["url"], sha256=d.get("sha256"), size=d.get("size"))


class MapRegistry:
    """configs/maps.toml 的读取与素材路径解析。"""

    def __init__(self, assets_dir: Path, cache_dir: Path, maps: dict[str, MapSpec]):
        self.assets_dir = assets_dir
        self.cache_dir = cache_dir
        self.maps = maps
        self._bases: dict[str, BaseMap] = {}

    @classmethod
    def load(cls, config: str | Path = "configs/maps.toml") -> "MapRegistry":
        config = Path(config)
        with config.open("rb") as f:
            cfg = tomllib.load(f)
        root = config.resolve().parent.parent  # configs/ 的上一级 = 项目根
        defaults = cfg.get("defaults", {})
        assets_dir = (root / defaults.get("assets_dir", "data")).resolve()
        cache_dir = (root / defaults.get("cache_dir", "data/cache")).resolve()
        maps = {}
        for name, m in cfg.get("maps", {}).items():
            maps[name] = MapSpec(
                name=name,
                display_name=m.get("display_name", name),
                world_size_m=float(m["world_size_m"]),
                base_map=_asset(m["base_map"]),
                heightmap=_asset(m.get("heightmap")),
                heightmap_meta=_asset(m.get("heightmap_meta")),
                grid_origin_m=tuple(float(v) for v in m.get("grid_origin_m", (0.0, 0.0))),
                grid_major_m=float(m["grid_major_m"]) if m.get("grid_major_m") else None,
                grid_minor_m=float(m["grid_minor_m"]) if m.get("grid_minor_m") else None,
            )
        return cls(assets_dir, cache_dir, maps)

    def spec(self, name: str) -> MapSpec:
        try:
            return self.maps[name]
        except KeyError:
            raise KeyError(f"未知地图 {name!r}; 已有: {sorted(self.maps)}") from None

    def asset_path(self, asset: AssetSpec) -> Path:
        return self.assets_dir / asset.path

    def base_map(self, name: str) -> "BaseMap":
        if name not in self._bases:
            self._bases[name] = BaseMap(self.spec(name), self.assets_dir, self.cache_dir / name)
        return self._bases[name]


class BaseMap:
    """参考底图。图像按需加载, 金字塔各层按需生成并缓存。"""

    MAX_LEVEL = 3  # 8192 → 1024

    def __init__(self, spec: MapSpec, assets_dir: Path, cache_dir: Path):
        self.spec = spec
        self.path = assets_dir / spec.base_map.path
        self.cache_dir = cache_dir
        self._bgr: np.ndarray | None = None
        self._color: dict[int, np.ndarray] = {}
        self._gray: dict[int, np.ndarray] = {}

    # ---- 图像 ----
    @property
    def bgr(self) -> np.ndarray:
        if self._bgr is None:
            img = cv2.imread(str(self.path), cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(f"读不到底图: {self.path}（先运行 scripts/fetch_assets.py）")
            if img.shape[0] != img.shape[1]:
                raise ValueError(f"底图必须是正方形: {img.shape}")
            self._bgr = img
        return self._bgr

    @property
    def width(self) -> int:
        return int(self.bgr.shape[1])

    def _level(self, store: dict[int, np.ndarray], level: int, gray: bool) -> np.ndarray:
        if level not in store:
            src = self.bgr if not gray else cv2.cvtColor(self.bgr, cv2.COLOR_BGR2GRAY)
            if level == 0:
                store[0] = src
            else:
                size = self.width >> level
                store[level] = cv2.resize(src, (size, size), interpolation=cv2.INTER_AREA)
        return store[level]

    def gray(self, level: int = 0) -> np.ndarray:
        return self._level(self._gray, level, gray=True)

    def color(self, level: int = 0) -> np.ndarray:
        return self._level(self._color, level, gray=False)

    # ---- 像素 ↔ 世界 ----
    @property
    def m_per_px(self) -> float:
        """最细层 (level 0) 每像素多少米。"""
        return self.spec.world_size_m / self.width

    def level_m_per_px(self, level: int) -> float:
        return self.m_per_px * 2**level

    def level_for(self, m_per_px: float) -> int:
        """分辨率最接近给定 m/px 的金字塔层级。"""
        return int(np.clip(round(np.log2(max(m_per_px, 1e-9) / self.m_per_px)), 0, self.MAX_LEVEL))

    def world_from_level_px(self, uv: np.ndarray, level: int) -> np.ndarray:
        """层级像素坐标 (像素中心) → 世界坐标 (米)。"""
        return (np.asarray(uv, np.float64) + 0.5) * self.level_m_per_px(level)

    def render(
        self,
        world_from_px: np.ndarray,
        size: tuple[int, int],
        *,
        level: int | None = None,
        gray: bool = False,
    ) -> np.ndarray:
        """按 world = A·[u, v, 1] 采样底图, 输出 size=(w, h) 的图。

        用于两处: 合成截图, 以及局部精配准时从底图裁出与截图同分辨率的参考块。
        """
        A = np.asarray(world_from_px, np.float64)[:2]
        a = float(np.sqrt(abs(np.linalg.det(A[:, :2]))))
        if level is None:
            level = self.level_for(a)
        s = self.level_m_per_px(level)
        M = np.array(
            [[A[0, 0] / s, A[0, 1] / s, A[0, 2] / s - 0.5],
             [A[1, 0] / s, A[1, 1] / s, A[1, 2] / s - 0.5]],
            np.float64,
        )
        src = self.gray(level) if gray else self.color(level)
        return cv2.warpAffine(
            src, M, tuple(size),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
