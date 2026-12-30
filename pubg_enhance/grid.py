"""用游戏地图叠加的网格线精修配准。

特征配准的精度约 0.1~1 px, 锚在参考底图上; 网格线在世界坐标里的位置是精确已知的, 锚在游戏
世界上。量出线的实际像素位置再拟合, 就能得到一个独立于底图的估计, 用来 (1) 发现并修正底图的
标定偏差, (2) 特征匹配很弱时兜底, (3) 顺带把缩放和偏移拉到亚像素。

实测 (Taego, 1× 缩放): 网格是比底色暗的 2 px 线, 位置取整到像素; 主格间距 = 世界边长 / 8 =
1020 m; 1× 下不画细格。

方法: 沿垂直于线的方向把图按行(或列)平均成一条剖面 → 减去局部中值背景 → 得到每条线的
"亮度超出量" → 质心给出亚像素位置 (对 1~3 px 宽、是否抗锯齿的线都无偏) → RANSAC 直线拟合。

什么时候采信网格 (见 refine_with_grid): 网格量得很准 (残差远小于 1 px)、或与特征结果相差
好几像素、或特征本身很弱时才采纳; 否则保留特征结果。原因是取整到像素的线残差天然有
~0.3 px, 网格估计的噪声可能比特征大, 盲目覆盖会把本来很准的结果带偏。
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.ndimage import median_filter

from .geometry import Registration

HQ_RMS = 0.15  # 网格拟合残差低于此值 (px) 才可能算"量得很准"
HQ_SCALE_SE = 1e-4  # 且缩放的相对标准误差要低于此值 (线太少、基线太短时缩放其实定不准)
DECENT_RMS = 0.35  # 低于此值才允许用来判定"底图有标定偏差"
MIN_LINES = 4  # 上面两条都要求至少这么多条线
BIG_SHIFT_PX = 3.0  # 网格与特征相差超过这么多像素, 说明底图有标定偏差
STRONG_INLIERS = 100  # 特征配准内点不少于这么多、rms 不大于 STRONG_RMS 时算"强"
STRONG_RMS = 1.0


@dataclass
class AxisFit:
    """单个轴向 (x 或 y) 的网格拟合结果。"""

    spacing_m: float
    n_lines: int
    accepted: bool
    reason: str = ""
    scale: float | None = None  # m/px; None = 只有一条线, 缩放沿用输入
    offset: float | None = None  # 世界 = scale·像素 + offset
    rms_px: float = float("nan")
    se_scale: float = float("inf")  # 缩放的相对标准误差 (由残差和线的分布算出)
    snapped: bool = False  # 检出位置都落在整/半像素上 → 线被取整到像素, 只携带量化信息
    pos: np.ndarray = field(default_factory=lambda: np.zeros(0))  # 内线的像素位置 (整图坐标)
    world: np.ndarray = field(default_factory=lambda: np.zeros(0))  # 对应的世界坐标

    def as_dict(self) -> dict:
        def num(v: float | None) -> float | None:  # numpy 标量 / nan → 纯 Python, 便于 json 序列化
            return None if v is None or not np.isfinite(v) else float(v)

        return {
            "spacing_m": float(self.spacing_m), "n_lines": int(self.n_lines), "accepted": bool(self.accepted),
            "reason": self.reason, "scale": num(self.scale), "offset": num(self.offset), "rms_px": num(self.rms_px),
            "se_scale": num(self.se_scale), "snapped": bool(self.snapped),
            # 内线的位置与世界坐标 (布局标定要用: 由网格线反推世界原点在截图里的位置)
            "pos": [round(float(v), 2) for v in self.pos], "world": [round(float(v), 1) for v in self.world],
        }


def excess_profile(gray: np.ndarray, axis: int, window: int = 17) -> tuple[np.ndarray, np.ndarray, float]:
    """轴向亮度超出量剖面。

    axis=0 → 竖线 (沿 x 的列剖面); axis=1 → 横线 (沿 y 的行剖面)。
    返回 (超出量, z-score, 噪声尺度 sigma)。
    """
    g = gray.astype(np.float64)
    p = g.mean(axis=0) if axis == 0 else g.mean(axis=1)
    e = p - median_filter(p, size=window, mode="nearest")
    sigma = 1.4826 * np.median(np.abs(e - np.median(e))) + 1e-6
    return e, e / sigma, float(sigma)


def find_lines(
    e: np.ndarray, z: np.ndarray, pred: np.ndarray, search_px: float, min_z: float, sigma: float
) -> tuple[np.ndarray, np.ndarray]:
    """在每个预测位置 ±search_px 内找线。返回 (预测点下标, 亚像素位置)。

    亮线、暗线都认 (PUBG 的网格线比底色暗)。亚像素位置取线所在一侧"亮度超出量"的质心。
    阈值取 max(5% 峰值, 2σ): 太高会把抗锯齿线的小数部分切掉 (质心被吸到整数像素上),
    太低会把邻近噪声算进来。
    """
    n = len(z)
    half = max(1, int(np.ceil(search_px)))
    idx, pos = [], []
    for i, u in enumerate(pred):
        c = int(np.floor(u + 0.5))
        lo, hi = c - half, c + half
        if lo < 1 or hi > n - 2:
            continue
        k = lo + int(np.argmax(np.abs(z[lo : hi + 1])))
        if k <= lo or k >= hi or abs(z[k]) < min_z:
            continue  # 峰在窗口边缘 (可能是相邻线) 或不够显著
        w = e if e[k] > 0 else -e  # 统一成"线的方向为正"
        thr = max(0.05 * w[k], 2.0 * sigma)
        l = r = k
        while l - 1 >= lo - 1 and w[l - 1] > thr:
            l -= 1
        while r + 1 <= hi + 1 and w[r + 1] > thr:
            r += 1
        xs = np.arange(l, r + 1, dtype=np.float64)
        idx.append(i)
        pos.append(float((xs * w[l : r + 1]).sum() / w[l : r + 1].sum()))
    return np.array(idx, np.int64), np.array(pos, np.float64)


def _ransac_line(pos: np.ndarray, X: np.ndarray, tol_min: float = 0.35, tol_max: float = 0.6, seed: int = 0):
    """RANSAC 拟合 X = a·pos + b。返回 (a, b, 内点掩码)。

    比"最小二乘 + MAD 剔除"稳: 误检的线 (毒圈描边、标点文字描边等) 常常集中在一侧, 最小二乘
    会被带偏, 然后剔除步骤把本该纠正它的真线也剔掉; RANSAC 先找互相自洽的线子集再拟合。

    内点阈值自适应: 先用 tol_min 找共识, 共识越松 (线只能取整像素时残差天然 ~0.3 px) 阈值越
    放宽, 最多到 tol_max, 这样量化噪声大的线集不会把一半真线丢在外面。
    """
    n = len(pos)
    rng = np.random.default_rng(seed)
    best_mask: np.ndarray | None = None
    best_n = -1
    for _ in range(max(1, min(300, n * (n - 1) // 2))):
        i, j = rng.integers(0, n, 2)
        if i == j or abs(pos[j] - pos[i]) < 8.0:  # 两点要拉开一点基线
            continue
        a = (X[j] - X[i]) / (pos[j] - pos[i])
        inl = np.abs((a * pos + X[i] - a * pos[i] - X) / a) <= tol_min
        if inl.sum() > best_n:
            best_n, best_mask = int(inl.sum()), inl
    if best_mask is None or best_n < 2:
        a, b = (float(v) for v in np.polyfit(pos, X, 1))
        return a, b, np.ones(n, bool)
    a, b = (float(v) for v in np.polyfit(pos[best_mask], X[best_mask], 1))
    r = (a * pos + b - X) / a
    tol = min(tol_max, max(tol_min, 3 * float(np.sqrt((r[best_mask] ** 2).mean()))))
    inl = np.abs(r) <= tol
    if inl.sum() >= 2:
        a, b = (float(v) for v in np.polyfit(pos[inl], X[inl], 1))
        best_mask = inl
    return a, b, best_mask


def _is_snapped(pos: np.ndarray, tol: float = 0.05) -> bool:
    """检出位置是否绝大多数落在整/半像素上。

    是的话说明线被取整到像素 (PUBG 的网格线就是 2 px、落在整像素上), 每条线的位置只携带
    ±0.5 px 的量化信息, 而且取整误差沿格子呈锯齿状分布: 格子宽度不是整像素时, 误差在视野内
    看起来像一条斜坡, 直线拟合会把它当成缩放误差, 残差却很小。所以这种线不能因为"残差小"
    就当成量得准。
    """
    if len(pos) == 0:
        return False
    d = np.abs(pos * 2 - np.round(pos * 2)) / 2  # 到最近的半像素的距离
    return bool((d <= tol).mean() >= 0.8)


def _fit_axis(
    e: np.ndarray, z: np.ndarray, sigma: float, a: float, b: float, origin: float, n_px: int, off_px: int,
    spacing: float, search_px: float, min_z: float, scale_tol: float, rms_tol: float, max_shift_m: float,
    *,
    major_spacing: float | None = None,
    min_off_major: int = 0,
) -> AxisFit:
    """把当前估计 (世界 = a·像素 + b) 用 spacing 间隔的网格线精修。

    major_spacing / min_off_major: 细格轮用。主格线本来就会落在细格的预测位置上, 所以只统计
    离主格线较远的线; 不足 min_off_major 条就判为"这一轮没有细线", 避免把主格线或零星暗纹理
    当成细线。
    """
    lo_w, hi_w = sorted((a * off_px + b, a * (off_px + n_px) + b))
    k0 = np.ceil((lo_w - origin) / spacing - 0.05)
    k1 = np.floor((hi_w - origin) / spacing + 0.05)
    if k1 < k0:
        return AxisFit(spacing, 0, False, "视野内没有网格线")
    ks = np.arange(k0, k1 + 1)
    pred = (origin + ks * spacing - b) / a - off_px  # 预测位置 (ROI 局部像素)
    hit, pos_local = find_lines(e, z, pred, search_px, min_z, sigma)
    if len(hit) == 0:
        return AxisFit(spacing, 0, False, "未检出网格线")
    pos = pos_local + off_px  # 整图坐标
    X = origin + ks[hit] * spacing
    center = off_px + n_px / 2
    reasons = []

    if len(pos) == 1:  # 一条线只能定偏移
        a_new, b_new = a, float(X[0] - a * pos[0])
    else:
        a_new, b_new, mask = _ransac_line(pos, X)
        pos, X = pos[mask], X[mask]
    n = len(pos)
    r = (a_new * pos + b_new - X) / a_new
    rms = float(np.sqrt((r**2).mean()))
    ss = float(((pos - pos.mean()) ** 2).sum()) if n >= 2 else 0.0
    se_scale = rms / (np.sqrt(ss) * a_new) if ss > 0 else np.inf

    if major_spacing is not None and min_off_major > 0:
        wpos = a_new * pos + b_new
        d_major = np.abs((wpos - origin + major_spacing / 2) % major_spacing - major_spacing / 2) / a_new
        n_off = int((d_major > 0.2 * spacing / a_new).sum())
        if n_off < min_off_major:
            reasons.append(f"不在主格线上的线只有 {n_off} 条")
    if rms > rms_tol:
        reasons.append(f"残差 {rms:.2f} px")
    if abs(a_new / a - 1) > scale_tol:
        reasons.append(f"缩放变化 {a_new / a - 1:+.3%}")
    shift = abs((a_new * center + b_new) - (a * center + b))
    if shift > max_shift_m:
        reasons.append(f"中心偏移 {shift:.1f} m")
    return AxisFit(spacing, n, not reasons, "; ".join(reasons), a_new if n >= 2 else None, b_new, rms, se_scale,
                   _is_snapped(pos), pos, X)


def refine_with_grid(
    gray: np.ndarray,
    reg: Registration,
    offset: tuple[int, int] = (0, 0),
    *,
    origin: tuple[float, float] = (0.0, 0.0),
    spacings: tuple[float, ...] = (1000.0, 100.0),
    search_m: float = 40.0,
    scale_tol: tuple[float, ...] = (0.02, 0.005),
    rms_tol: tuple[float, ...] = (0.6, 0.6),
    min_z: float = 4.0,
    max_shift_m: float = 40.0,
    min_minor_lines: int = 4,
) -> Registration:
    """用网格线精修 reg。没采纳网格时原样返回 (只附带 grid 诊断信息)。

    gray 是 ROI 的灰度图, offset 是 ROI 在整图里的左上角。
    spacings: 依次尝试的网格间距 (米), 常见是 (主格, 细格)。
    search_m: 在预测位置 ±search_m 米内找线 (折成像素后不超过格距的 1/3), 决定能吸收多大的标定偏差。主格通过后再试细格 (细格要同时满足
    "不在主格线上的线够多"和"与主格结果自洽"), 细格不通过就保留主格的结果; 主格不够 (放大后
    视野里没有主格线) 时细格自己定缩放。

    采信规则 (逐轴):
      1. 特征配准弱、且网格拟合本身靠谱 (≥ MIN_LINES 条线, rms ≤ DECENT_RMS) → 采信网格 (兜底);
      2. 网格量得很准 (线没有取整到像素, rms ≤ HQ_RMS, 缩放标准误差 ≤ HQ_SCALE_SE) → 采信;
      3. 网格与特征相差 ≥ BIG_SHIFT_PX 且拟合不太差 → 采信 (底图有标定偏差);
      4. 其余情况保留特征结果, 只在 grid 诊断里记下两者的差。
    取整到像素的线不适用第 2 条: 取整误差呈锯齿状, 视野内的斜坡会被拟合成缩放误差而残差很小。
    """
    H = reg.world_from_px
    a = reg.m_per_px
    if not (abs(H[0, 0] - a) < 1e-4 * a and abs(H[1, 1] - a) < 1e-4 * a
            and abs(H[0, 1]) < 1e-6 and abs(H[1, 0]) < 1e-6):
        return reg  # 含旋转/透视, 网格精修只支持正北朝上的各向同性缩放
    h, w = gray.shape[:2]
    fits: dict[str, AxisFit] = {}
    for axis, b0, org, n_px, off in (("x", H[0, 2], origin[0], w, offset[0]), ("y", H[1, 2], origin[1], h, offset[1])):
        e, z, sigma = excess_profile(gray, axis=0 if axis == "x" else 1)
        a_cur, b_cur = a, b0
        best: AxisFit | None = None
        for i, (spacing, tol, rtol) in enumerate(zip(spacings, scale_tol, rms_tol)):
            minor = i > 0
            # 搜索窗口按"米"给 (要能吸收多大的标定偏差), 再折成像素, 且不超过格距的 1/3
            spx = float(np.clip(search_m / a_cur, 1.5, spacing / a_cur / 3))
            f = _fit_axis(
                e, z, sigma, a_cur, b_cur, org, n_px, off, spacing, spx, min_z, tol, rtol, max_shift_m,
                major_spacing=spacings[0] if minor else None, min_off_major=min_minor_lines if minor else 0,
            )
            if f.accepted:
                best = f
                a_cur = f.scale if f.scale is not None else a_cur
                b_cur = f.offset
            elif best is None or not best.accepted:
                best = f  # 这一轮没通过: 记下原因, 继续试下一轮 (后面的原因会覆盖前面的)
            else:
                break  # 细格不可靠, 保留主格的结果
        fits[axis] = best
    diag: dict = {k: f.as_dict() for k, f in fits.items()}

    feat_strong = reg.inliers >= STRONG_INLIERS and np.isfinite(reg.rms_px) and reg.rms_px <= STRONG_RMS
    adopt: dict[str, bool] = {}
    for axis, b0, n_px, off in (("x", H[0, 2], w, offset[0]), ("y", H[1, 2], h, offset[1])):
        f = fits[axis]
        center = off + n_px / 2
        if not f.accepted:
            adopt[axis], why, shift_px = False, f.reason or "未检出网格", float("nan")
        else:
            shift_px = abs((f.scale if f.scale is not None else a) * center + f.offset - (a * center + b0)) / a
            if not feat_strong and f.n_lines >= MIN_LINES and f.rms_px <= DECENT_RMS:
                adopt[axis], why = True, "特征弱, 网格兜底"
            elif not feat_strong:
                adopt[axis], why = False, f"特征弱, 但网格也不可靠 (n={f.n_lines}, rms {f.rms_px:.2f} px)"
            elif (not f.snapped) and f.rms_px <= HQ_RMS and f.n_lines >= MIN_LINES and f.se_scale <= HQ_SCALE_SE:
                adopt[axis], why = True, "网格量得准 (线未取整到像素)"
            elif f.rms_px <= DECENT_RMS and f.n_lines >= MIN_LINES and shift_px >= BIG_SHIFT_PX:
                adopt[axis], why = True, "与特征相差大, 判为底图标定偏差"
            else:
                adopt[axis], why = False, f"网格噪声大 (rms {f.rms_px:.2f} px, 差 {shift_px:.2f} px), 保留特征结果"
        diag[axis]["adopted"] = adopt[axis]
        diag[axis]["shift_px"] = float(shift_px)
        diag[axis]["decision"] = why
    diag["feature_strong"] = bool(feat_strong)

    # 地图各向同性, 两个轴共用一个缩放: 按各自缩放标准误差的逆方差加权
    sc = [(fits[k].scale, max(fits[k].se_scale, 1e-6)) for k in "xy" if adopt[k] and fits[k].scale is not None]
    if sc:
        ws = [1 / se**2 for _, se in sc]
        a_final = sum(v * wt for (v, _), wt in zip(sc, ws)) / sum(ws)
    else:
        a_final = a
    b_new = {}
    for axis, b0, n_px, off in (("x", H[0, 2], w, offset[0]), ("y", H[1, 2], h, offset[1])):
        f = fits[axis]
        if adopt[axis]:
            b_new[axis] = float(np.median(f.world - a_final * f.pos))
        else:
            b_new[axis] = b0 + (a - a_final) * (off + n_px / 2)  # 保持视野中心不动
    if a_final == a and not any(adopt.values()):
        return replace(reg, grid=diag)
    Hn = np.array([[a_final, 0.0, b_new["x"]], [0.0, a_final, b_new["y"]], [0.0, 0.0, 1.0]])
    return replace(reg, world_from_px=Hn, method=reg.method + "+grid", grid=diag)
