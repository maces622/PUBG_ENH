"""标记识别 (1× 缩放): 玩家自身、标点、其他白点。

PUBG 地图上的标记 (两张真实截图里核对过):
  - 玩家自身: 实心圆盘, 中心有个白点, 旁边带一条很淡的视野扇形。约 18 px。
  - 标点: 水滴形图钉 (圆环 + 下方尖角), 环内可能有数字。约 15×20 px。
    颜色按队友编号: 1 黄 / 2 橙 / 3 蓝 / 4 绿; 自己放的标点用自己那号的颜色, 环内没有数字。
    落点是**尾尖** (圆环中心下方约 10 px), 不是质心。
  - 其他白点: 白色实心圆点, 约 11 px, 带一条很淡的朝向线 (队友位置一类), 不参与计算。

做法: 按色相分段取"鲜艳色"掩码 (饱和度、亮度都 ≥ 160, 标记远高于这个值, 地形够不着),
在每段掩码上找连通域, 用形状判据分出图钉 / 圆盘, 颜色名就是色相段的名字。
之所以按色相分段而不是用一整张鲜艳色掩码: 训练场那种沙漠地形本身就很鲜艳, 会和标点连成一片。

1× 缩放、地图 1080 px 见方时尺寸固定 (与地图大小无关: 2×2 的训练场也是 1080 px)。
其他分辨率按 size_px / 1080 等比缩放。纯颜色阈值 + 形状判据, 不需要神经网络。
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# OpenCV 的 H (0–179) → 颜色名。边界按色相角 (度 = 2H) 的常见分法取, 整圈覆盖。
HUE_RANGES: tuple[tuple[str, int, int], ...] = (
    ("red", 0, 8), ("orange", 8, 20), ("yellow", 20, 33), ("green", 33, 83),
    ("cyan", 83, 98), ("blue", 98, 128), ("purple", 128, 145), ("magenta", 145, 172), ("red", 172, 180),
)
VIVID_S, VIVID_V = 160, 160  # 标记的饱和度/亮度: 实测约 190~210 / 197~230; 沙漠地形饱和度 ≤ 140
COLOR_CN = {"red": "红", "orange": "橙", "yellow": "黄", "green": "绿", "cyan": "青",
            "blue": "蓝", "purple": "紫", "magenta": "品红", "white": "白"}
CN_COLOR = {v: k for k, v in COLOR_CN.items()}


@dataclass(frozen=True)
class Marker:
    kind: str  # "player" (玩家自身) | "ping" (标点) | "white_dot" (其他白点)
    color: str  # yellow / orange / blue / green / ... / white
    px: tuple[float, float]  # 落点: 图钉取尾尖, 圆盘/白点取中心
    area: int  # 像素数


def _components(mask: np.ndarray):
    """连通域 → [(bbox, 面积, 质心, 孔面积, 最低一行的平均 x)]。"""
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < 12:
            continue
        comp = (lab[y : y + h, x : x + w] == i).astype(np.uint8)
        cnts, hier = cv2.findContours(comp, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        # 只填外轮廓 (没有父轮廓的), 得到"实心"面积; 减去连通域自身的像素数就是孔的面积。
        # 注意不能把孔的轮廓也一起填: 那样孔会被外轮廓的填充盖住, 算出来永远是 0。
        filled = np.zeros_like(comp)
        outer = [c for c, hh in zip(cnts, hier[0]) if hh[3] == -1]
        cv2.drawContours(filled, outer, -1, 1, thickness=cv2.FILLED)
        hole = int(filled.sum()) - area
        last = comp[-1].nonzero()[0]
        out.append(((x, y, w, h), area, (float(cent[i][0]), float(cent[i][1])), hole, float(x + last.mean())))
    return out


def detect_markers(view_bgr: np.ndarray, scale: float = 1.0) -> list[Marker]:
    """识别 view (地图区域) 里的所有标记。scale = 地图边长 / 1080, 用来等比缩放尺寸判据。"""
    hsv = cv2.cvtColor(view_bgr, cv2.COLOR_BGR2HSV)
    s = float(scale)
    masks = [
        (name, cv2.inRange(hsv, np.array((lo, VIVID_S, VIVID_V), np.uint8), np.array((hi - 1, 255, 255), np.uint8)))
        for name, lo, hi in HUE_RANGES
    ]
    masks.append(("white", cv2.inRange(hsv, np.array((0, 0, 225), np.uint8), np.array((179, 40, 255), np.uint8))))
    found: list[Marker] = []
    for color, mask in masks:
        for (x, y, w, h), area, cent, hole, last_x in _components(mask):
            fill = area / (w * h)
            if 11 * s <= w <= 20 * s and 14 * s <= h <= 27 * s and h >= w + 3 * s and hole >= 15 * s * s:
                # 图钉: 圆环 (中间有孔) + 下方尖角, 所以比宽高 3 px 以上; 尾尖在最低一行的下边缘。
                # 不用填充率判别: 两张真实截图里的图钉环粗细不同, 填充率 0.35 / 0.49, 圆盘是 0.73 以上。
                found.append(Marker("ping", color, (last_x, y + h - 0.5), area))
            elif color != "white" and 14 * s <= w <= 22 * s and abs(w - h) <= 2 * s and fill >= 0.62:
                # 实心圆盘 = 玩家自身 (中心白点会形成一个小孔)
                found.append(Marker("player", color, cent, area))
            elif color == "white" and 8 * s <= w <= 15 * s and 8 * s <= h <= 15 * s and 0.62 <= fill <= 0.9 and hole == 0:
                # 白点: 直径 8~15 px 的实心圆 (按 cv2.circle 画法, 圆的填充率在 0.67~0.79 之间)
                found.append(Marker("white_dot", "white", cent, area))
    return found
