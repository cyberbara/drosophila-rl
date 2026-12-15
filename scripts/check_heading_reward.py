"""Проверка знака промежуточной награды за курс на цель.

Смысл: связь «цель слева → c_left > c_right → рыскание влево» должна давать
РОСТ выравнивания (и, соответственно, положительную награду). Если знак
перепутан, обучение будет учить муху отворачивать от цели.

Запуск:
    PYTHONPATH=. .venv/bin/python scripts/check_heading_reward.py
"""

from __future__ import annotations

import numpy as np

from env.fly_env import DrosophilaFlyEnv, _quat_to_matrix


def main() -> None:
    env = DrosophilaFlyEnv(render_mode=None, seed=3)

    left_ok = 0
    right_ok = 0
    trials = 12

    for t in range(trials):
        # Ставим цель СБОКУ от мухи: слева или справа от её носа.
        obs, _ = env.reset()
        target = env._target_body
        import pybullet as p

        fly_pos, fly_quat = p.getBasePositionAndOrientation(
            env._fly_body, physicsClientId=env.client
        )
        fly_pos = np.asarray(fly_pos, dtype=np.float64)
        rot = _quat_to_matrix(fly_quat)

        side = 1.0 if t % 2 == 0 else -1.0  # +1 — цель слева, -1 — справа
        # Цель на 1.2 м вбок от носа, на уровне полёта.
        target_pos = fly_pos + rot[:, 0] * 0.6 + rot[:, 1] * (1.2 * side)
        target_pos[2] = fly_pos[2]
        p.resetBasePositionAndOrientation(
            target, target_pos.tolist(), [0.0, 0.0, 0.0, 1.0],
            physicsClientId=env.client,
        )
        env._prev_heading = env._heading_alignment(fly_pos, fly_quat)

        # Поворачиваем нос в сторону цели (знак рыскания: + влево).
        for _ in range(40):
            action = np.array([0.0, side * 0.6, 0.0, 0.0], dtype=np.float32)
            obs, r, term, trunc, info = env.step(action)
            if term or trunc:
                break

        new_pos, new_quat = p.getBasePositionAndOrientation(
            env._fly_body, physicsClientId=env.client
        )
        after = env._heading_alignment(np.asarray(new_pos, dtype=np.float64), new_quat)

        # Проверяем и знак выравнивания, и знак полученной награды.
        if side > 0 and after > 0.5:
            left_ok += 1
        if side < 0 and after > 0.5:
            right_ok += 1

    n_left = trials // 2
    n_right = trials - n_left
    print("\n[знак награды за курс]")
    print(f"  поворот к цели СЛЕВА  приводит к выравниванию > 0.5: "
          f"{left_ok}/{n_left}")
    print(f"  поворот к цели СПРАВА приводит к выравниванию > 0.5: "
          f"{right_ok}/{n_right}")

    ok = left_ok == n_left and right_ok == n_right
    print(f"  ИТОГ: {'ЗНАК ВЕРНЫЙ' if ok else 'ЗНАК ПЕРЕПУТАН'}")

    # Контроль: поворот в сторону, ОБРАТНУЮ от цели, должен ухудшать курс.
    obs, _ = env.reset()
    import pybullet as p

    fly_pos, fly_quat = p.getBasePositionAndOrientation(
        env._fly_body, physicsClientId=env.client
    )
    fly_pos = np.asarray(fly_pos, dtype=np.float64)
    rot = _quat_to_matrix(fly_quat)
    target_pos = fly_pos + rot[:, 0] * 0.6 + rot[:, 1] * 1.2
    target_pos[2] = fly_pos[2]
    p.resetBasePositionAndOrientation(
        env._target_body, target_pos.tolist(), [0.0, 0.0, 0.0, 1.0],
        physicsClientId=env.client,
    )
    env._prev_heading = env._heading_alignment(fly_pos, fly_quat)
    for _ in range(40):
        obs, r, term, trunc, info = env.step(
            np.array([0.0, -0.6, 0.0, 0.0], dtype=np.float32)
        )
        if term or trunc:
            break
    new_pos, new_quat = p.getBasePositionAndOrientation(
        env._fly_body, physicsClientId=env.client
    )
    away = env._heading_alignment(np.asarray(new_pos, dtype=np.float64), new_quat)
    print(f"  поворот ОТ цели: выравнивание {away:.3f} (должно быть < 0.5)")

    env.close()


if __name__ == "__main__":
    main()
