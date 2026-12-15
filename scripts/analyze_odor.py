"""Анализ сигнала обоняния: насколько различимы левое/правое усик."""

import numpy as np

from env.fly_env import ANTENNA_OFFSETS, FLY_RADIUS


def odor(d: float, d0: float = 0.8) -> float:
    return 1.0 / (1.0 + (d / d0) ** 2)


def analyze(d0: float, ant_y: float) -> None:
    print(f"\n=== d0={d0}, расстояние между усиками={2 * ant_y:.2f} м ===")
    print("дист | цель под 45° | Δ(c_left - c_right) | c_left | c_right")
    for dist in (0.5, 1.0, 2.0, 3.0):
        # цель под 45° в плоскости: направление (1, 1, 0)/√2
        dirn = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0])
        target = dirn * dist
        left = np.array([ant_y, 0.0, 0.0])   # левый усик в +Y
        right = np.array([-ant_y, 0.0, 0.0])
        dl = np.linalg.norm(target - left)
        dr = np.linalg.norm(target - right)
        cl = odor(dl, d0)
        cr = odor(dr, d0)
        print(
            "  %.1f |              | %+.5f           | %.4f | %.4f"
            % (dist, cl - cr, cl, cr)
        )


def main() -> None:
    print("текущие параметры: d0=0.8, антенны ±%.2f м" % ANTENNA_OFFSETS[0][1])
    analyze(0.8, 0.03)
    analyze(0.5, 0.05)
    analyze(0.5, 0.08)
    analyze(0.35, 0.08)


if __name__ == "__main__":
    main()
