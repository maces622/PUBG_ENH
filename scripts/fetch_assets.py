#!/usr/bin/env python
"""下载地图素材到 data/ (底图 / 高度图 / meta)。已存在且校验通过的文件会跳过。"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pubg_enhance.assets import download, sha256_file  # noqa: E402
from pubg_enhance.maps import MapRegistry  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "configs" / "maps.toml"))
    ap.add_argument("--map", action="append", help="地图名, 可重复; 默认全部")
    ap.add_argument("--no-heightmap", action="store_true", help="只下载底图")
    args = ap.parse_args()

    reg = MapRegistry.load(args.config)
    for name in args.map or list(reg.maps):
        spec = reg.spec(name)
        print(f"== {spec.display_name} ({name}) ==")
        items = [("底图", spec.base_map)]
        if not args.no_heightmap:
            items += [("高度图", spec.heightmap), ("高度图 meta", spec.heightmap_meta)]
        for label, asset in items:
            if asset is None:
                continue
            path = download(asset.url, reg.asset_path(asset), sha256=asset.sha256, size=asset.size)
            if asset.sha256 is None:  # 配置里没填校验值: 打印出来供回填
                print(f"   sha256={sha256_file(path)} size={path.stat().st_size}")


if __name__ == "__main__":
    main()
