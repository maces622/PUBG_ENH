#!/usr/bin/env python
"""把一张真实截图配准到底图, 打印结果并输出调试图。

用法:
  python scripts/register_image.py shot.png --map erangel --roi 420,0,1080,1080 --out debug.png

调试图里画出了按配准结果推算的 100 m / 1 km 网格线 (绿色), 用来肉眼核对是否和游戏里的网格贴合。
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--map", default="erangel")
    ap.add_argument("--roi", default=None, help="地图区域 x,y,w,h; 省略则用整张图")
    ap.add_argument("--no-grid", action="store_true", help="不用网格线精修")
    ap.add_argument("--out", default=None, help="保存调试图的路径")
    args = ap.parse_args()

    img = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"读不到图片: {args.image}")
    roi = tuple(int(v) for v in args.roi.split(",")) if args.roi else None

    reg = MapRegistry.load(ROOT / "configs" / "maps.toml")
    registrar = Registrar(reg.base_map(args.map))
    t0 = time.perf_counter()
    try:
        r = registrar.register(img, roi, use_grid=not args.no_grid)
    except RegistrationError as e:
        sys.exit(f"配准失败: {e}")
    x0, y0, w, h = roi or (0, 0, img.shape[1], img.shape[0])
    cx, cy = r.world(x0 + w / 2, y0 + h / 2)
    print(f"方法: {r.method}  内点: {r.inliers}  rms: {r.rms_px:.2f} px  耗时: {time.perf_counter() - t0:.2f} s")
    print(f"缩放: {r.m_per_px:.4f} m/px  ({1 / r.m_per_px:.3f} px/m)")
    print(f"ROI 中心 → 世界坐标: x={cx:.1f} m, y={cy:.1f} m")
    if r.grid:
        print("网格:", json.dumps(r.grid, ensure_ascii=False))

    if args.out:
        vis = img.copy()
        cv2.rectangle(vis, (x0, y0), (x0 + w, y0 + h), (0, 255, 255), 2)
        a = r.m_per_px
        for axis in (0, 1):
            b = r.world_from_px[axis, 2]
            n, off = (w, x0) if axis == 0 else (h, y0)
            lo, hi = sorted((a * off + b, a * (off + n) + b))
            for X in np.arange(np.ceil(lo / 100) * 100, hi, 100):
                u = int(round((X - b) / a))
                col = (0, 255, 0) if X % 1000 == 0 else (0, 150, 0)
                if axis == 0:
                    cv2.line(vis, (u, y0), (u, y0 + h), col, 1)
                else:
                    cv2.line(vis, (x0, u), (x0 + w, u), col, 1)
        cv2.imwrite(args.out, vis)
        print(f"调试图: {args.out}")


if __name__ == "__main__":
    main()
