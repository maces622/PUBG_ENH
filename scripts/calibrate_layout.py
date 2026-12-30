#!/usr/bin/env python
"""从一张 1× 缩放的真实截图标定固定布局, 存成 JSON。

用法:
  python scripts/calibrate_layout.py data/samples/real_20261230_144623.png --map taego

做法: 对截图做一次完整配准 (特征 + 网格线), 由网格线的位置反推世界原点在截图里的像素坐标。
之后 scripts/mortar.py 直接查这张表, 不再逐张配准。换了分辨率、UI 缩放或地图后要重新标定。
"""
import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pubg_enhance import MapRegistry, Registrar  # noqa: E402
from pubg_enhance.layout import Layout  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--map", default="taego")
    ap.add_argument("--out", default=None, help="默认 configs/layouts/<地图>.json")
    args = ap.parse_args()

    img = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"读不到图片: {args.image}")
    H, W = img.shape[:2]
    # 1× 下地图是居中的正方形, 边长 = 屏幕高度
    roi = ((W - H) // 2, 0, H, H) if W > H else None
    reg = MapRegistry.load(ROOT / "configs" / "maps.toml")
    base = reg.base_map(args.map)
    r = Registrar(base).register(img, roi, use_grid=True)
    layout = Layout.calibrate(r, (W, H), base.spec.world_size_m)
    hit, total = layout.verify(img, base.spec.major_spacing)
    out = args.out or str(ROOT / "configs" / "layouts" / f"{args.map}.json")
    layout.save(out)
    print(f"配准: {r.method}, 内点 {r.inliers}, 缩放 {r.m_per_px:.5f} m/px")
    print(f"布局: 屏幕 {layout.screen[0]}x{layout.screen[1]}, 地图区域 {layout.size_px} px 见方, "
          f"{layout.m_per_px:.4f} m/px, 世界原点 (0,0) 在像素 ({layout.origin_px[0]:.1f}, {layout.origin_px[1]:.1f})")
    print(f"校验: 主格线 {hit}/{total} 条在预期位置")
    print(f"已保存: {out}")


if __name__ == "__main__":
    main()
