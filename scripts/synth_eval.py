#!/usr/bin/env python
"""合成截图评估: 在不同缩放/位置/干扰下测配准误差 (米 / 像素) 和耗时。

用法:  python scripts/synth_eval.py --map erangel --shots 6
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pubg_enhance import MapRegistry, Registrar  # noqa: E402
from pubg_enhance.registration import RegistrationError  # noqa: E402
from pubg_enhance.synth import make_screenshot, registration_error  # noqa: E402

# 1080p 下地图区域约 1080 px 见方, 1× 缩放整张地图刚好铺满; 之后每档缩放 √2 倍
ZOOMS = [7.6, 5.4, 3.8, 2.7, 1.9, 1.35, 0.95]


def land_sampler(reg, name):
    """返回按陆地均匀采样的函数; 没有高度图时退化为全图均匀采样。"""
    spec = reg.spec(name)
    size = spec.world_size_m
    if spec.heightmap is None or spec.heightmap_meta is None:
        return lambda rng: (rng.uniform(0, size), rng.uniform(0, size))
    hm = cv2.imread(str(reg.asset_path(spec.heightmap)), cv2.IMREAD_UNCHANGED)
    meta = json.loads(reg.asset_path(spec.heightmap_meta).read_text())
    z = meta["min_z_m"] + (hm.astype(np.float64) / 65535.0) * (meta["max_z_m"] - meta["min_z_m"])
    ys, xs = np.nonzero(z > 0)
    m = float(meta["meters_per_pixel"])

    def sample(rng):
        k = int(rng.integers(0, len(xs)))
        return float((xs[k] + 0.5) * m), float((ys[k] + 0.5) * m)

    return sample


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--map", default="erangel")
    ap.add_argument("--shots", type=int, default=6, help="每个缩放档的随机位置数")
    ap.add_argument("--roi", default="1080x1080")
    ap.add_argument("--no-grid", action="store_true", help="合成图不画网格线")
    ap.add_argument("--grid-aa", action="store_true", help="网格线按抗锯齿绘制")
    ap.add_argument("--no-overlay", action="store_true", help="不画标点/箭头/毒圈")
    ap.add_argument("--darken", type=float, default=0.0)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--jpeg", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    reg = MapRegistry.load(ROOT / "configs" / "maps.toml")
    base = reg.base_map(args.map)
    registrar = Registrar(base)
    t0 = time.perf_counter()
    registrar.warm_up()
    print(f"底图 {base.width}px ({base.m_per_px:.4f} m/px), 索引就绪 {time.perf_counter() - t0:.1f}s")

    w, h = (int(v) for v in args.roi.split("x"))
    rng = np.random.default_rng(args.seed)
    sample = land_sampler(reg, args.map)
    overlay = not args.no_overlay
    print(f"{'m/px':>5} {'#':>2} {'方法':<22} {'内点':>5} | {'特征m':>7} {'+网格m':>7} {'折合px':>7} | {'耗时s':>6}")
    summary = []
    for a in ZOOMS:
        errs_f, errs_g, times, fails = [], [], [], 0
        for i in range(args.shots):
            shot = make_screenshot(
                base, center_world=sample(rng), m_per_px=a, roi_size=(w, h),
                grid=not args.no_grid, grid_aa=args.grid_aa, n_markers=6 if overlay else 0,
                player=overlay, zones=overlay, darken=args.darken, noise=args.noise, jpeg_quality=args.jpeg,
                seed=int(rng.integers(0, 2**31)),
            )
            x, y, w_, h_ = shot.roi
            t0 = time.perf_counter()
            try:
                r = registrar.register(shot.image, shot.roi, use_grid=False)
            except RegistrationError as e:
                fails += 1
                print(f"{a:5.2f} {i:2d} 失败: {e}")
                continue
            gray = cv2.cvtColor(shot.image[y : y + h_, x : x + w_], cv2.COLOR_BGR2GRAY)
            g = registrar.apply_grid(gray, r, (x, y))
            times.append(time.perf_counter() - t0)
            ef = registration_error(r, shot.truth, shot.roi)
            eg = registration_error(g, shot.truth, shot.roi)
            errs_f.append(ef["max_m"])
            errs_g.append(eg["max_m"])
            print(f"{a:5.2f} {i:2d} {g.method:<22} {r.inliers:5d} | {ef['max_m']:7.2f} {eg['max_m']:7.2f} {eg['max_px']:7.2f} | {times[-1]:6.2f}")
        if errs_g:
            summary.append((a, fails, float(np.median(errs_f)), float(np.max(errs_f)),
                            float(np.median(errs_g)), float(np.max(errs_g)), float(np.median(times))))
    print(f"\n汇总 (每档 {args.shots} 张):")
    print(f"{'m/px':>5} {'失败':>4} {'特征中位m':>9} {'特征最大m':>9} {'网格中位m':>9} {'网格最大m':>9} {'中位耗时s':>9}")
    for a, fails, mf, xf, mg, xg, t in summary:
        print(f"{a:5.2f} {fails:4d} {mf:9.2f} {xf:9.2f} {mg:9.2f} {xg:9.2f} {t:9.2f}")


if __name__ == "__main__":
    main()
