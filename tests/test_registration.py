"""配准模块的单元测试; 需要底图的用例在素材缺失时自动跳过。"""
from pathlib import Path

import cv2
import numpy as np
import pytest

from pubg_enhance.geometry import Registration, fit_scale_translation, ransac_scale_translation
from pubg_enhance.grid import excess_profile, find_lines, refine_with_grid
from pubg_enhance.synth import draw_grid

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "data" / "maps" / "Erangel_Main_High_Res.png"
needs_assets = pytest.mark.skipif(not BASE.exists(), reason="先运行 scripts/fetch_assets.py")

# Erangel 陆地上的已知地点 (世界坐标, 米)
POCHINKI = (3480.0, 3680.0)
GEORGOPOL = (1790.0, 2440.0)
MYLTA = (6020.0, 4280.0)
SOSNOVKA = (4380.0, 6170.0)


def test_fit_scale_translation_exact():
    rng = np.random.default_rng(0)
    src = rng.uniform(0, 1000, (200, 2))
    a, b = 2.5, np.array([100.0, -50.0])
    a2, b2 = fit_scale_translation(src, a * src + b)
    assert a2 == pytest.approx(a)
    np.testing.assert_allclose(b2, b)


def test_ransac_ignores_outliers():
    rng = np.random.default_rng(1)
    src = rng.uniform(0, 1600, (300, 2))
    a, b = 0.95, np.array([3000.0, 1200.0])
    dst = a * src + b + rng.normal(0, 0.3, src.shape)
    dst[:180] = rng.uniform(0, 8000, (180, 2))  # 60% 离群点
    res = ransac_scale_translation(src, dst, 1.5)
    assert res is not None
    a2, b2, mask, rms = res
    assert a2 == pytest.approx(a, rel=1e-3)
    assert np.linalg.norm(b2 - b) < 1.0
    assert 100 <= mask.sum() <= 130
    assert rms < 1.0


def test_registration_roundtrip():
    reg = Registration.from_scale_translation("t", 3.2, (100.0, 200.0))
    x, y = reg.world(640, 360)
    assert (x, y) == pytest.approx((3.2 * 640 + 100, 3.2 * 360 + 200))
    assert reg.px(x, y) == pytest.approx((640, 360))
    np.testing.assert_allclose(reg.world_many([[0, 0], [10, 20]]), [[100, 200], [132, 264]])


def test_find_lines_subpixel():
    """抗锯齿细线的质心定位误差应远小于 1 px。"""
    rng = np.random.default_rng(2)
    h, w = 400, 600
    img = cv2.GaussianBlur(rng.integers(60, 160, (h, w)).astype(np.uint8), (0, 0), 3).astype(np.float64)
    truth = np.array([50.3, 120.75, 201.0, 333.9, 480.2])
    for u in truth:
        U = u + 0.5
        for k in (int(np.floor(U - 0.5)), int(np.floor(U + 0.5))):
            cov = min(k + 1, U + 0.5) - max(k, U - 0.5)
            if cov > 0:
                img[:, k] = img[:, k] * (1 - 0.3 * cov) + 255 * 0.3 * cov
    gray = np.clip(img, 0, 255).astype(np.uint8)
    e, z, sigma = excess_profile(gray, axis=0)
    idx, pos = find_lines(e, z, truth + rng.uniform(-1.5, 1.5, len(truth)), 3.0, 4.0, sigma)
    assert len(idx) == len(truth)
    np.testing.assert_allclose(pos, truth[idx], atol=0.05)


def test_refine_with_grid_recovers_perturbation():
    """给配准结果加一个已知误差 (缩放 +0.4%, 中心偏移 ~1.5 px), 网格精修应把它拉回来。"""
    rng = np.random.default_rng(3)
    h, w = 900, 1200
    a, b = 2.0, np.array([1500.0, 900.0])
    truth = Registration.from_scale_translation("t", a, b)
    view = cv2.GaussianBlur(rng.integers(40, 200, (h, w, 3)).astype(np.uint8), (0, 0), 2)
    draw_grid(view, truth, (0, 0), aa=True)  # 抗锯齿的线: 位置量得准, 应该采信网格
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    center = np.array([w / 2, h / 2])
    a_bad = a * 1.004
    b_bad = a * center + b + np.array([1.5, -1.2]) * a - a_bad * center
    bad = Registration.from_scale_translation("t", a_bad, b_bad)
    pts = np.array([[0, 0], [w, h], [w / 2, h / 2]], np.float64)
    assert np.abs(bad.world_many(pts) - truth.world_many(pts)).max() > 2.5 * a  # 前提: 确实有误差
    out = refine_with_grid(gray, bad)
    assert out.method.endswith("+grid")
    assert out.grid["x"]["adopted"] and out.grid["y"]["adopted"]
    np.testing.assert_allclose(out.world_many(pts), truth.world_many(pts), atol=0.5 * a)


def test_refine_with_grid_keeps_strong_features_when_lines_are_quantized():
    """线只能取整像素时网格估计噪声大, 不应覆盖本来很准的特征结果。"""
    rng = np.random.default_rng(5)
    h, w = 900, 1200
    a, b = 2.3, np.array([1500.0, 900.0])  # 100 m = 43.5 px, 线只能落在整像素上 → 残差 ~0.3 px
    truth = Registration.from_scale_translation("t", a, b, inliers=900, rms_px=0.3)
    view = cv2.GaussianBlur(rng.integers(40, 200, (h, w, 3)).astype(np.uint8), (0, 0), 2)
    draw_grid(view, truth, (0, 0))  # 不抗锯齿
    out = refine_with_grid(cv2.cvtColor(view, cv2.COLOR_BGR2GRAY), truth)
    assert not out.grid["x"]["adopted"] and not out.grid["y"]["adopted"]
    np.testing.assert_allclose(out.world_from_px, truth.world_from_px)


def test_refine_with_grid_used_as_fallback_when_features_are_weak():
    """特征内点很少时, 网格兜底: 同样的取整像素线也应该被采纳。"""
    rng = np.random.default_rng(6)
    h, w = 900, 1200
    a, b = 2.0, np.array([1500.0, 900.0])
    truth = Registration.from_scale_translation("t", a, b)
    view = cv2.GaussianBlur(rng.integers(40, 200, (h, w, 3)).astype(np.uint8), (0, 0), 2)
    draw_grid(view, truth, (0, 0))
    weak = Registration.from_scale_translation("t", a * 1.001, b + np.array([1.0, -0.8]) * a, inliers=8, rms_px=1.5)
    out = refine_with_grid(cv2.cvtColor(view, cv2.COLOR_BGR2GRAY), weak)
    pts = np.array([[0, 0], [w, h], [w / 2, h / 2]], np.float64)
    assert out.grid["x"]["adopted"] and out.grid["y"]["adopted"]
    np.testing.assert_allclose(out.world_many(pts), truth.world_many(pts), atol=0.6 * a)


def test_refine_with_grid_flags_large_bias():
    """强特征 + 取整像素线, 但网格与特征差 5 px: 判为底图标定偏差, 采信网格。"""
    rng = np.random.default_rng(7)
    h, w = 900, 1200
    a, b = 2.3, np.array([1500.0, 900.0])
    truth = Registration.from_scale_translation("t", a, b)
    view = cv2.GaussianBlur(rng.integers(40, 200, (h, w, 3)).astype(np.uint8), (0, 0), 2)
    draw_grid(view, truth, (0, 0))
    biased = Registration.from_scale_translation("t", a, b + np.array([5.0, -4.0]) * a, inliers=900, rms_px=0.3)
    out = refine_with_grid(cv2.cvtColor(view, cv2.COLOR_BGR2GRAY), biased)
    pts = np.array([[0, 0], [w, h], [w / 2, h / 2]], np.float64)
    assert out.grid["x"]["adopted"] and out.grid["y"]["adopted"]
    np.testing.assert_allclose(out.world_many(pts), truth.world_many(pts), atol=0.8 * a)


def test_refine_with_grid_keeps_result_when_no_grid():
    rng = np.random.default_rng(4)
    view = cv2.GaussianBlur(rng.integers(40, 200, (300, 400, 3)).astype(np.uint8), (0, 0), 2)
    reg = Registration.from_scale_translation("t", 5.0, (1000.0, 1000.0))
    out = refine_with_grid(cv2.cvtColor(view, cv2.COLOR_BGR2GRAY), reg)
    assert out.method == reg.method
    np.testing.assert_allclose(out.world_from_px, reg.world_from_px)


# ---------------- 需要素材的用例 ----------------

@pytest.fixture(scope="module")
def registrar():
    from pubg_enhance import MapRegistry, Registrar

    reg = MapRegistry.load(ROOT / "configs" / "maps.toml")
    return Registrar(reg.base_map("erangel"))


@needs_assets
def test_base_map_render_matches_crop(registrar):
    base = registrar.base
    assert base.width == 8192
    assert base.m_per_px == pytest.approx(8160 / 8192)
    a = base.m_per_px
    img = base.render(np.array([[a, 0.0, 2007.5 * a], [0.0, a, 3007.5 * a]]), (64, 64))
    ref = base.bgr[3007:3071, 2007:2071]
    assert np.abs(img.astype(int) - ref.astype(int)).mean() < 1.0


@needs_assets
@pytest.mark.parametrize("a,center", [(7.6, POCHINKI), (3.8, GEORGOPOL), (1.9, MYLTA), (0.95, SOSNOVKA)])
def test_register_synthetic(registrar, a, center):
    from pubg_enhance.synth import make_screenshot, registration_error

    shot = make_screenshot(registrar.base, center_world=center, m_per_px=a, seed=1)
    r = registrar.register(shot.image, shot.roi)
    err = registration_error(r, shot.truth, shot.roi)
    assert err["max_px"] < 1.5, f"{r.method} {err}"
