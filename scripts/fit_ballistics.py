#!/usr/bin/env python
"""由若干次实测反推迫击炮弹道参数 M = v0²/g (45° 时的最远射程)。

每次实测三个数: 水平距离 L (米)、高差 H (米, 目标高 − 自身高)、游戏里显示的仰角 θ (度)。
工具给出的 L、H 和仰角都在 `scripts/mortar.py` 的输出里; 仰角是把刻度拨到工具给的值后,
调仰角让弹道预览落在标点上时游戏显示的读数。

用法:
  python scripts/fit_ballistics.py 179,0.1,82.9 420,-15,71.2 600,30,58.0

至少取 3 个点, 距离分散开 (200~650 m), 其中一个放在高地上 (检查高差修正)。仰角越高 M 越敏感,
所以 400~650 m 的点权重最大。算出来的中位数填进 mortar.py 的 --max-range。
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pubg_enhance.ballistics import m_from_observation  # noqa: E402


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    rows = []
    for arg in sys.argv[1:]:
        try:
            L, H, ang = (float(v) for v in arg.split(","))
        except ValueError:
            sys.exit(f"格式应为 L,H,仰角: {arg}")
        m = m_from_observation(L, H, ang)
        rows.append((L, H, ang, m))
    print(f"{'距离 m':>8} {'高差 m':>8} {'仰角 °':>8} {'反推 M':>9}")
    for L, H, ang, m in rows:
        print(f"{L:8.0f} {H:+8.1f} {ang:8.1f} " + (f"{m:9.0f}" if m is not None else "     够不着"))
    ms = np.array([m for *_, m in rows if m is not None])
    if len(ms) == 0:
        sys.exit("没有一个点能反推出 M")
    med = float(np.median(ms))
    spread = float(np.abs(ms - med).max() / med)
    print(f"\nM 的中位数: {med:.0f} m; 各点最大偏离 {spread:.1%}")
    if spread > 0.05:
        print("各点互相不一致 (超过 5%): 检查仰角读数是否看准、标点是否被 UI 挡住, 或高差是否很大 (模型不含空气阻力)")
    else:
        print(f"建议: python scripts/mortar.py shot.png --max-range {med:.0f}")


if __name__ == "__main__":
    main()
