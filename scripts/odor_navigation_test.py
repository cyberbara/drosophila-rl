"""Навигация «только по запаху»: контроллер, который видит ТОЛЬКО обоняние.

Это ключевая проверка обучаемости: если даже идеальный контроллер, использующий
только сенсоры (без координат цели), не находит цель — значит сигнала в
сенсорах недостаточно, и обучать сеть бессмысленно.
"""

import numpy as np

from env.fly_env import MAX_TILT, DrosophilaFlyEnv


def odor_controller(env, obs):
    """Правило: поворачиваемся к более сильному усику и летим вперёд.

    Знаки проверены скриптом scripts/check_control_signs.py:
      * цель слева  -> c_left > c_right -> нужно рыскание влево (a[1] > 0);
      * a[3] > 0 опускает нос, давая горизонтальную тягу вперёд.
    """
    c_left, c_right, gradient, _danger = obs["olfaction"]

    # асимметрия: положительная — источник ближе к левому усику.
    # По scripts/analyze_odor.py асимметрия монотонна по азимуту:
    # ±0.15 на 30° при 1 м, ±0.046 при 2 м.
    asym = float(c_left - c_right)

    # курс: поворачиваемся в сторону более сильного усика
    a1 = float(np.clip(25.0 * asym, -1.0, 1.0))  # рыскание

    # если запах усиливается — идём вперёд (наклон + тяга)
    forward = float(np.clip(gradient * 2.0 + 0.15, -1.0, 1.0))
    a3 = float(np.clip(3.0 * forward, -1.0, 1.0))  # тангаж

    # тяга: держим высоту, добавляем немного вверх при подъёме
    a0 = float(np.clip(0.3 + 2.0 * forward, -1.0, 1.0))
    a2 = 0.0
    return np.array([a0, a1, a2, a3], dtype=np.float32)


def main() -> None:
    env = DrosophilaFlyEnv(render_mode=None, seed=0)
    total_r = 0.0
    reached = 0
    n_ep = 20
    for ep in range(n_ep):
        obs, _ = env.reset(seed=ep)
        r_total = 0.0
        t = 0
        for t in range(600):
            action = odor_controller(env, obs)
            obs, r, term, trunc, info = env.step(action)
            r_total += r
            if info.get("reached_target"):
                reached += 1
            if term or trunc:
                break
        total_r += r_total
        print(
            "эпизод %2d: reward=%7.2f шагов=%3d фин.дист=%.2f целей=%d"
            % (ep, r_total, t + 1, info.get("distance", -1), reached)
        )
    print(
        "\nЗАПАХОВЫЙ КОНТРОЛЛЕР: средний reward=%.2f, целей %d за %d эпизодов"
        % (total_r / n_ep, reached, n_ep)
    )
    env.close()


if __name__ == "__main__":
    main()
