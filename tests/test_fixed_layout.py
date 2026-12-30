"""固定布局流程的测试: 弹道、布局标定与校验、标记识别、高度采样。"""
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from pubg_enhance.ballistics import m_from_observation, solve_mortar
from pubg_enhance.geometry import Registration
from pubg_enhance.heightmap import HeightMap
from pubg_enhance.layout import Layout
from pubg_enhance.markers import detect_markers
from pubg_enhance.synth import draw_grid

ROOT = Path(__file__).resolve().parent.parent
TAEGO_HM = ROOT / "data" / "heightmaps" / "Taego_heightmap_16bit.png"
needs_assets = pytest.mark.skipif(not TAEGO_HM.exists(), reason="先运行 scripts/fetch_assets.py")


# ---------------- 弹道 ----------------

@pytest.mark.parametrize("L", [121, 200, 350, 500, 700])
def test_mortar_flat_ground_dial_equals_distance(L):
    sol = solve_mortar(L, 0.0)
    assert sol.reachable
    assert sol.dial_m == pytest.approx(L, abs=1e-6)


def test_mortar_height_correction_direction():
    up, down = solve_mortar(300, 30), solve_mortar(300, -30)
    assert up.reachable and down.reachable
    assert up.dial_m > 300 > down.dial_m  # 目标更高 → 刻度要拨大一些
    assert up.angle_deg > 45 and down.angle_deg > 45  # 迫击炮打高抛


def test_mortar_matches_trajectory_equation():
    """用斜抛方程正算: 按解出的仰角发射, 落点应回到 (L, H)。"""
    L, H, M, g = 420.0, 25.0, 700.0, 9.8
    sol = solve_mortar(L, H)
    v0, th = math.sqrt(M * g), math.radians(sol.angle_deg)
    y = -g / (2 * v0**2 * math.cos(th) ** 2) * L**2 + L * math.tan(th)
    assert y == pytest.approx(H, abs=1e-6)
    assert sol.dial_m == pytest.approx(M * math.sin(2 * th), abs=1e-6)


@pytest.mark.parametrize("L,H,M", [(179, 0.1, 700), (420, 25, 700), (600, -30, 650), (300, 40, 720)])
def test_m_from_observation_roundtrip(L, H, M):
    """用解出的仰角反推 M, 应回到原来的 M (实测标定就是靠这个)。"""
    sol = solve_mortar(L, H, max_range=M)
    assert sol.reachable
    assert m_from_observation(L, H, sol.angle_deg) == pytest.approx(M, rel=1e-9)
    assert m_from_observation(100, 50, 5.0) is None  # 仰角太低 (L·tanθ ≤ H), 够不着


def test_mortar_out_of_range():
    assert not solve_mortar(701, 0).reachable  # 超过最远射程
    assert not solve_mortar(100, 0).reachable  # 太近
    assert not solve_mortar(600, 300).reachable  # 目标太高, 够不着
    assert not solve_mortar(0, 0).reachable


# ---------------- 布局 ----------------

def test_layout_world_px_roundtrip():
    lay = Layout("taego", 8160.0, (1919, 1079), (419.5, -0.5), 1080)
    assert lay.m_per_px == pytest.approx(8160 / 1080)
    assert lay.world(419.5, -0.5) == pytest.approx((0.0, 0.0))
    assert lay.world(1499.5, 1079.5) == pytest.approx((8160.0, 8160.0))
    assert lay.px(*lay.world(1234.0, 567.0)) == pytest.approx((1234.0, 567.0))
    assert lay.map_rect() == (420, 0, 1499, 1079)


def test_layout_calibrate_snaps_origin_to_grid():
    """网格线取整到像素时, 原点应取整到半像素 (真实截图: 419.5, -0.5)。"""
    reg = Registration.from_scale_translation("taego", 7.5554, (-3169.4, 4.1))
    reg.grid = {
        "x": {"pos": [554.51, 689.52, 824.51], "world": [1020.0, 2040.0, 3060.0], "snapped": True},
        "y": {"pos": [134.51, 269.49, 404.5], "world": [1020.0, 2040.0, 3060.0], "snapped": True},
    }
    lay = Layout.calibrate(reg, (1919, 1079), 8160.0)
    assert lay.size_px == 1080
    assert lay.origin_px == (419.5, -0.5)
    assert lay.ui_exclude  # 默认带上 UI 排除区


def test_layout_verify_counts_grid_lines():
    lay = Layout("t", 8160.0, (1100, 1080), (10.0, 0.0), 1080)
    img = np.full((1080, 1100, 3), 120, np.uint8)
    draw_grid(img, lay.registration(), (0, 0), minor=102.0, major=1020.0, minor_alpha=0.0)  # 只画主格线
    hit, total = lay.verify(img, 1020.0)
    assert total == 14 and hit == total
    # 地图被挪动半格 → 吻合数应明显下降
    moved = Layout("t", 8160.0, (1100, 1080), (77.5, 67.5), 1080)
    assert moved.verify(img, 1020.0)[0] <= 2


# ---------------- 标记 ----------------

def _draw_pin(img, tip, color=(40, 200, 230)):
    x, y = int(tip[0]), int(tip[1])
    cv2.circle(img, (x, y - 12), 6, color, 2)  # 环
    cv2.fillPoly(img, [np.array([[x - 5, y - 7], [x + 5, y - 7], [x, y]], np.int32)], color)  # 尾


def test_detect_markers_pin_disc_dot():
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.integers(60, 140, (400, 400, 3)).astype(np.uint8), (0, 0), 2)
    _draw_pin(img, (120.0, 150.0))
    cv2.circle(img, (250, 100), 9, (40, 200, 230), -1)  # 玩家自身: 实心圆盘
    cv2.circle(img, (300, 300), 6, (255, 255, 255), -1)  # 其他白点
    found = {(m.kind, m.color): m for m in detect_markers(img)}
    assert set(found) == {("ping", "yellow"), ("player", "yellow"), ("white_dot", "white")}
    assert found[("ping", "yellow")].px[0] == pytest.approx(120.0, abs=1.0)
    assert found[("ping", "yellow")].px[1] == pytest.approx(150.0, abs=1.5)  # 落点是尾尖, 不是环心 (环心在 138)
    assert found[("player", "yellow")].px == pytest.approx((250.0, 100.0), abs=1.0)
    assert found[("white_dot", "white")].px == pytest.approx((300.0, 300.0), abs=1.0)


@pytest.mark.parametrize("bgr,name", [((30, 140, 255), "orange"), ((60, 220, 80), "green"), ((255, 140, 60), "blue")])
def test_detect_markers_names_colors_by_hue(bgr, name):
    """队友标点按颜色区分 (橙/绿/蓝...): 形状一样, 颜色名按色相给出。"""
    rng = np.random.default_rng(2)
    img = cv2.GaussianBlur(rng.integers(60, 140, (200, 200, 3)).astype(np.uint8), (0, 0), 2)
    _draw_pin(img, (100.0, 120.0), color=bgr)
    assert [m.color for m in detect_markers(img) if m.kind == "ping"] == [name]


def test_detect_markers_ignores_roads_and_text_like_shapes():
    rng = np.random.default_rng(1)
    img = cv2.GaussianBlur(rng.integers(60, 140, (300, 300, 3)).astype(np.uint8), (0, 0), 2)
    cv2.line(img, (20, 40), (280, 60), (255, 255, 255), 3)  # 白色道路
    cv2.circle(img, (150, 150), 120, (255, 255, 255), 3)  # 白色毒圈
    cv2.putText(img, "Won Song", (60, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    assert detect_markers(img) == []


# ---------------- 高度图 ----------------

@needs_assets
def test_heightmap_sample():
    hm = HeightMap(TAEGO_HM, TAEGO_HM.with_name("Taego_meta.json"))
    assert hm.m_per_px == pytest.approx(3.9844, abs=1e-3)
    m = hm.m_per_px
    assert hm.sample((100 + 0.5) * m, (200 + 0.5) * m) == pytest.approx(float(hm.z[200, 100]), abs=1e-3)
    assert -25 < hm.sample(6018.0, 3884.0) < 215
