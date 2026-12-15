"""Грубая проверка согласованности знаков в среде.

Три вопроса:
  1) Какой знак у (c_left - c_right), когда цель СЛЕВА / СПРАВА?
  2) Как положительное рыскание (a[1] > 0) поворачивает НОС: к цели
     слева или от неё?
  3) Какой знак имеет награда за heading, если нос направлен к цели
     (должна быть положительной)?

Если (1) и (2) дают противоположные знаки — политика, читающая запах
«естественным» образом (dоворачивая туда, где сильнее пахнет),
будет получать ПРОТИВОПОЛОЖНЫЙ знак награды за heading. Это и есть
причина, по которой PPO выучивает разворот от цели.
"""

from __future__ import annotations

import numpy as np
import pybullet as p

from env.fly_env import DrosophilaFlyEnv


def nose_dir(quat):
    """Продольная ось тела (нос) в мировых координатах."""
    return np.asarray(
        p.getMatrixFromQuaternion(quat, physicsClientId=None)[0:3],
        dtype=np.float64,
    )


def setup(env, azimuth_deg):
    """Ставит муху в начало, цель на заданном азимуте (0 = +X, 90 = +Y)."""
    env.reset()
    a = np.radians(azimuth_deg)
    fly = np.array([0.0, 0.0, 1.4])
    p.resetBasePositionAndOrientation(
        env._fly_body, fly.tolist(), [0.0, 0.0, 0.0, 1.0], physicsClientId=env.client
    )
    tgt = fly + np.array([np.cos(a), np.sin(a), 0.0]) * 2.0
    p.resetBasePositionAndOrientation(
        env._target_body, tgt.tolist(), [0.0, 0.0, 0.0, 1.0], physicsClientId=env.client
    )
    return fly, tgt


def main() -> None:
    env = DrosophilaFlyEnv(render_mode=None, seed=0)
    print("азимут  c_l-c_r      yaw+ -> Δкурс    Δдист    heading_reward")
    for az in (45, 90, -45, -90):
        fly, tgt = setup(env, az)

        # 1) знак асимметрии запаха (левый/правый усик)
        pos, quat = p.getBasePositionAndOrientation(
            env._fly_body, physicsClientId=env.client
        )
        pos = np.asarray(pos, dtype=np.float64)
        rot = np.asarray(
            p.getMatrixFromQuaternion(quat, physicsClientId=env.client),
            dtype=np.float64,
        ).reshape(3, 3)
        cl, cr = env._antenna_response(pos, rot)
        asym = float(cl - cr)

        # 2) эффект положительного рыскания на курс
        h0 = env._heading_alignment(pos, quat)
        q_plus = p.getQuaternionFromEuler([0.0, 0.0, 0.3])
        h1 = env._heading_alignment(pos, q_plus)

        # 3) знак награды за heading, когда нос точно на цели
        to_t = tgt - pos
        to_t[2] = 0.0
        to_t /= np.linalg.norm(to_t)
        yaw_needed = float(np.arctan2(to_t[1], to_t[0]))
        q_ok = p.getQuaternionFromEuler([0.0, 0.0, yaw_needed])
        h_target = env._heading_alignment(pos, q_ok)

        # Куда ведёт «нос в сторону запаха»: в усике сильнее там, где цель.
        toward = "к цели" if h_target > 0.5 else "ОТ цели"
        print(
            "%+5d°  %+8.4f   %+8.4f -> %+.3f   %+6.3f   %+.3f (%s)"
            % (
                az,
                asym,
                h0,
                h1,
                float(np.linalg.norm(tgt - pos)) - 2.0,
                h_target,
                toward,
            )
        )

    env.close()


if __name__ == "__main__":
    main()
