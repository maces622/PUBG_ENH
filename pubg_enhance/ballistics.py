"""迫击炮弹道: 水平距离 + 高差 → 迫击炮上要拨的距离刻度。

模型: 斜抛运动, 无空气阻力。记 M = v0²/g (45° 时的最远射程, PUBG 迫击炮约 700 m),
目标在水平距离 L、高差 H (目标高 − 自身高) 处, 发射仰角 θ 满足

    tanθ = (M ± √(M² − 2MH − L²)) / L

迫击炮打高抛 (仰角 45°~85°), 取 "+" 号。游戏里拨的距离刻度是"平地射程"
    R = M·sin2θ = M · 2tanθ / (1 + tan²θ)
平地上 (H = 0) R = L; 目标更高 (H > 0) 时 R > L, 更低时 R < L。

M 需要在训练场实测标定 (量 45° 最远射程), 默认 700 m。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

DEFAULT_MAX_RANGE = 700.0  # M: 45° 时的最远射程
DEFAULT_MIN_DIAL = 121.0  # 仰角上限 (约 85°) 对应的最小刻度


@dataclass(frozen=True)
class MortarSolution:
    distance_m: float  # 水平距离 L
    height_diff_m: float  # H = 目标高 − 自身高
    dial_m: float | None  # 要拨的距离刻度 R; 无解时为 None
    angle_deg: float | None  # 对应的发射仰角 (高抛)
    reachable: bool
    note: str = ""


def m_from_observation(distance_m: float, height_diff_m: float, angle_deg: float) -> float | None:
    """由一次实测反推 M: 水平距离 L、高差 H、游戏里显示的仰角 θ (度) → M = v0²/g。

    由斜抛方程 H = −(L²/2M)(1 + tan²θ) + L·tanθ 解出 M = L²(1 + tan²θ) / (2(L·tanθ − H))。
    仰角太低 (L·tanθ ≤ H, 够不着) 时返回 None。

    精度提示: M 对仰角读数很敏感, 仰角越高越敏感 (82° 附近 0.1° ≈ 3% 的 M, 60° 附近 ≈ 0.7%)。
    标定时尽量取 400–650 m 的点。
    """
    L, H = float(distance_m), float(height_diff_m)
    t = math.tan(math.radians(angle_deg))
    denom = 2 * (L * t - H)
    if L < 1.0 or denom <= 0:
        return None
    return L * L * (1 + t * t) / denom


def solve_mortar(
    distance_m: float,
    height_diff_m: float,
    max_range: float = DEFAULT_MAX_RANGE,
    min_dial: float = DEFAULT_MIN_DIAL,
) -> MortarSolution:
    """水平距离 L、高差 H → 迫击炮刻度。"""
    L, H, M = float(distance_m), float(height_diff_m), float(max_range)
    if L < 1.0:
        return MortarSolution(L, H, None, None, False, "目标与自身重合")
    disc = M * M - 2 * M * H - L * L
    if disc < 0:
        return MortarSolution(L, H, None, None, False, f"超出射程 (最远 {math.sqrt(max(M * M - 2 * M * H, 0)):.0f} m)")
    t = (M + math.sqrt(disc)) / L  # 高抛解的 tanθ
    theta = math.degrees(math.atan(t))
    dial = M * 2 * t / (1 + t * t)
    if dial > M:
        return MortarSolution(L, H, dial, theta, False, f"超出射程 (需刻度 {dial:.0f} m, 上限 {M:.0f} m)")
    if dial < min_dial - 1e-6:  # 留一点浮点余量: 平地 121 m 算出来是 120.99999
        return MortarSolution(L, H, dial, theta, False, f"太近 (需刻度 {dial:.0f} m, 下限 {min_dial:.0f} m)")
    return MortarSolution(L, H, dial, theta, True)
