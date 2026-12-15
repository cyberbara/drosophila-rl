"""Oracle-тест: контроллер, который ЗНАЕТ координаты цели.

Цель — отделить проблему среды/физики от проблемы обучения:
если oracle с прямой информацией о цели не набирает положительный reward,
значит чинить надо физику/награду, а не алгоритм.

Семантика действий:
    a[0] — тяга (вверх/вниз)
    a[1] — рыскание (yaw),   a[2] — крен (roll),   a[3] — тангаж (pitch)
Ориентация кинематическая: команды roll/pitch/yaw меняют углы,
тяга вдоль локальной оси «вверх» при наклоне даёт горизонтальное ускорение.
"""

import numpy as np
import pybullet as p

from env.fly_env import MAX_TILT, DrosophilaFlyEnv


def oracle_action(env, target_pos):
    """Пропорциональный контроллер с полным знанием цели."""
    pos, quat = p.getBasePositionAndOrientation(env._fly_body, physicsClientId=env.client)
    pos = np.asarray(pos)

    roll, pitch, yaw = env._attitude
    to_target = target_pos - pos

    # --- желаемый курс: развернуть нос на цель ----------------------------
    desired_yaw = np.arctan2(to_target[1], to_target[0])
    yaw_err = (desired_yaw - yaw + np.pi) % (2 * np.pi) - np.pi
    a1 = float(np.clip(3.0 * yaw_err, -1.0, 1.0))           # рыскание

    # --- желаемый наклон: чем дальше цель по горизонтали, тем сильнее
    #     наклон вперёд (тангаж) — это даёт горизонтальную тягу
    horiz = float(np.hypot(to_target[0], to_target[1]))
    desired_pitch = float(np.clip(0.9 * horiz, -MAX_TILT, MAX_TILT))
    pitch_err = desired_pitch - pitch
    a3 = float(np.clip(8.0 * pitch_err, -1.0, 1.0))          # тангаж

    # --- крен не нужен
    a2 = 0.0

    # --- тяга: управляем вертикальным ускорением к высоте цели
    dz = float(to_target[2])
    a0 = float(np.clip(1.2 * dz, -1.0, 1.0))

    return np.array([a0, a1, a2, a3], dtype=np.float32), float(np.linalg.norm(to_target))


def main() -> None:
    env = DrosophilaFlyEnv(render_mode=None, seed=0)
    total_r = 0.0
    n_ep = 0
    reached_total = 0
    for ep in range(10):
        env.reset(seed=ep)
        r_total = 0.0
        dist = 0.0
        t = 0
        for t in range(600):
            target = np.asarray(
                p.getBasePositionAndOrientation(
                    env._target_body, physicsClientId=env.client
                )[0]
            )
            action, dist = oracle_action(env, target)
            obs, r, term, trunc, info = env.step(action)
            r_total += r
            if info.get("reached_target"):
                reached_total += 1
            if term or trunc:
                break
        total_r += r_total
        n_ep += 1
        print(
            "эпизод %d: reward=%.2f шагов=%d фин.дист=%.2f целей=%d"
            % (ep, r_total, t + 1, dist, reached_total)
        )
    print(
        "\nORACLE: средний reward=%.2f, целей достигнуто %d за %d эпизодов"
        % (total_r / n_ep, reached_total, n_ep)
    )
    env.close()


if __name__ == "__main__":
    main()
