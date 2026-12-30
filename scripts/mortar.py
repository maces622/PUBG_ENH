#!/usr/bin/env python
"""迫击炮辅助: 从一张 1× 缩放的地图截图算出每个标点要拨的距离刻度。

用法:
  python scripts/mortar.py shot.png                       # 自动识别玩家和标点
  python scripts/mortar.py shot.png --player 1448,317     # 手动给玩家像素坐标
  python scripts/mortar.py shot.png --target 1216,513     # 手动给目标像素坐标 (可重复)
  python scripts/mortar.py shot.png --out debug.png       # 顺便存一张标注图

前提: 布局已标定 (scripts/calibrate_layout.py)。弹道参数 M = v0²/g 默认 700 m, 需在训练场实测确认。
"""
import argparse
import math
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pubg_enhance import MapRegistry  # noqa: E402
from pubg_enhance.ballistics import DEFAULT_MAX_RANGE, DEFAULT_MIN_DIAL, m_from_observation, solve_mortar  # noqa: E402
from pubg_enhance.heightmap import HeightMap  # noqa: E402
from pubg_enhance.layout import Layout  # noqa: E402
from pubg_enhance.markers import CN_COLOR, COLOR_CN, Marker, detect_markers  # noqa: E402


def parse_colors(values: list[str] | None) -> set[str] | None:
    """--color 的取值 → 颜色名集合 (None = 全部)。中文名也认 (黄/橙/绿/蓝/白...)。"""
    if not values:
        return None
    out: set[str] = set()
    for v in values:
        for name in v.replace("，", ",").split(","):
            name = name.strip().lower()
            if not name:
                continue
            out.add(CN_COLOR.get(name, name))
    unknown = out - set(COLOR_CN)
    if unknown:
        raise SystemExit(f"不认识的颜色: {sorted(unknown)}; 可选: {', '.join(COLOR_CN)} (或中文 {'/'.join(COLOR_CN.values())})")
    return out


def parse_px(s: str) -> tuple[float, float]:
    u, v = (float(t) for t in s.split(","))
    return u, v


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--map", default="taego", help="用哪张地图的布局 (configs/layouts/<地图>.json)")
    ap.add_argument("--layout", default=None, help="直接指定布局文件 (默认按 --map 取)")
    ap.add_argument("--color", action="append", default=None,
                    help="只算这些颜色的标点, 逗号分隔或重复给: yellow/orange/green/blue/white (也认 黄/橙/绿/蓝/白); 不给 = 全部")
    ap.add_argument("--player-color", default=None, help="玩家圆盘的颜色 (多个实心圆盘时用来区分)")
    ap.add_argument("--player", type=parse_px, default=None, help="玩家像素坐标 u,v (不给则自动识别)")
    ap.add_argument("--target", type=parse_px, action="append", default=None, help="目标像素坐标 u,v (可重复; 不给则自动识别标点)")
    ap.add_argument("--max-range", type=float, default=DEFAULT_MAX_RANGE, help="M = v0²/g: 45° 时的最远射程 (米)")
    ap.add_argument("--min-dial", type=float, default=DEFAULT_MIN_DIAL, help="刻度下限 (米)")
    ap.add_argument("--game-angle", type=float, action="append", default=None,
                    help="游戏里显示的仰角读数 (度)。给了就按每个标点反推 M = v0²/g, 并用反推的 M 重算刻度")
    ap.add_argument("--out", default=None, help="保存标注图的路径")
    args = ap.parse_args()

    layout = Layout.load(args.layout or ROOT / "configs" / "layouts" / f"{args.map}.json")
    img = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"读不到图片: {args.image}")
    if (img.shape[1], img.shape[0]) != tuple(layout.screen):
        sys.exit(f"截图尺寸 {img.shape[1]}x{img.shape[0]} 与布局标定的 {layout.screen[0]}x{layout.screen[1]} 不一致, 请重新标定")

    reg = MapRegistry.load(ROOT / "configs" / "maps.toml")
    spec = reg.spec(layout.map_name)
    hit, total = layout.verify(img, spec.major_spacing)
    print(f"地图 {spec.display_name} · 1× 布局 ({layout.size_px} px, {layout.m_per_px:.4f} m/px) · 主格线校验 {hit}/{total}")
    if total and hit < 0.6 * total:
        print("  警告: 主格线与标定位置吻合度低, 地图可能被挪动/缩放或不是这张地图, 结果不可信")

    x0, y0, x1, y1 = layout.map_rect()
    # 标记是在地图区域里找的, 换算回整图像素坐标
    markers = [Marker(m.kind, m.color, (m.px[0] + x0, m.px[1] + y0), m.area)
               for m in detect_markers(img[y0:y1, x0:x1], scale=layout.size_px / 1080)]
    want = parse_colors(args.color)

    for m in markers:  # 压在 UI 下面的标记识别不可靠, 提示手动指定
        if layout.in_ui(*m.px):
            print(f"  注意: {m.kind}({COLOR_CN[m.color]}) 在 UI 覆盖区 ({m.px[0]:.0f}, {m.px[1]:.0f}), 请确认; 必要时用 --player/--target 手动指定")
    markers = [m for m in markers if not layout.in_ui(*m.px)]
    pings = [m for m in markers if m.kind == "ping"]
    if want is not None:
        have = sorted({m.color for m in pings})
        pings = [m for m in pings if m.color in want]
        print(f"标点颜色: 选 {', '.join(sorted(want))}; 图上检出 {', '.join(have) or '无'}")
    mates = [m for m in markers if m.kind == "mate"]
    dots = [m for m in markers if m.kind == "white_dot"]
    players = sorted((m for m in markers if m.kind == "player"), key=lambda m: -m.area)
    if args.player_color:
        pc = parse_colors([args.player_color])
        players = [m for m in players if m.color in pc] or players
    if len(players) > 1:
        print(f"  注意: 发现 {len(players)} 个实心圆盘, 取面积最大的; 其余 {[tuple(round(c) for c in p.px) for p in players[1:]]}")
    if args.player:
        player_px, player_src = args.player, "手动"
    elif players:
        player_px, player_src = players[0].px, "自动"
    else:
        sys.exit("没找到玩家标记 (黄色实心圆盘), 请用 --player u,v 手动指定像素坐标 (或检查截图是否是 1× 地图)")

    targets = [(m.px, f"标点({COLOR_CN[m.color]})") for m in pings]
    if args.target:
        targets = [(t, "手动") for t in args.target]
    if not targets:
        sys.exit("没找到标点, 请用 --target u,v 手动指定像素坐标" + (" (或换 --color)" if want is not None else ""))

    hm = None
    if spec.heightmap and spec.heightmap_meta:
        hm = HeightMap(reg.asset_path(spec.heightmap), reg.asset_path(spec.heightmap_meta))

    px, py = layout.world(*player_px)
    pz = hm.sample(px, py) if hm else None
    print(f"玩家{player_src}  像素 ({player_px[0]:.1f}, {player_px[1]:.1f})  世界 ({px:.0f}, {py:.0f}) m" + (f"  高度 {pz:.1f} m" if pz is not None else ""))
    angles = args.game_angle or []
    if angles and len(angles) not in (1, len(targets)):
        sys.exit(f"--game-angle 给了 {len(angles)} 个读数, 但图上有 {len(targets)} 个标点; 个数要一致 (或只给一个)")
    for i, ((tu, tv), label) in enumerate(targets):
        tx, ty = layout.world(tu, tv)
        dist = math.hypot(tx - px, ty - py)
        dh = (hm.sample(tx, ty) - pz) if hm else 0.0
        M = args.max_range
        line = f"{label}  像素 ({tu:.1f}, {tv:.1f})  世界 ({tx:.0f}, {ty:.0f}) m"
        if hm:
            line += f"  高度 {hm.sample(tx, ty):.1f} m"
        line += f"\n        水平距离 {dist:.0f} m  高差 {dh:+.1f} m  →  "
        if angles:  # 用游戏的仰角读数反推 M, 再按这个 M 算刻度
            ang = angles[min(i, len(angles) - 1)]
            m_obs = m_from_observation(dist, dh, ang)
            if m_obs is None:
                print(line + f"游戏仰角 {ang:.1f}° 够不着这个点 (L·tanθ ≤ H), 读数或标点有误")
                continue
            line += f"游戏仰角 {ang:.1f}° 反推 M = {m_obs:.0f} m (当前用 {M:.0f} m)"
            M = m_obs
        sol = solve_mortar(dist, dh, M, args.min_dial)
        line += f"  →  刻度 {sol.dial_m:.0f} m (仰角 {sol.angle_deg:.1f}°)" if sol.reachable else f"  →  无解: {sol.note}"
        print(line)
    for m in mates + dots:
        mx, my = layout.world(*m.px)
        print(f"其他标记({m.kind}, {COLOR_CN[m.color]})  像素 ({m.px[0]:.1f}, {m.px[1]:.1f})  世界 ({mx:.0f}, {my:.0f}) m  [不参与计算]")

    if args.out:
        vis = img.copy()
        cv2.circle(vis, (int(round(player_px[0])), int(round(player_px[1]))), 12, (255, 255, 255), 2)
        for (tu, tv), _ in targets:
            cv2.circle(vis, (int(round(tu)), int(round(tv))), 12, (0, 255, 255), 2)
            cv2.line(vis, (int(round(player_px[0])), int(round(player_px[1]))), (int(round(tu)), int(round(tv))), (0, 255, 255), 1)
        cv2.imwrite(args.out, vis)
        print(f"标注图: {args.out}")


if __name__ == "__main__":
    main()
