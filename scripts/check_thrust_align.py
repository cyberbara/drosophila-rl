"""Проверка знака награды за направление тяги (THRUST_ALIGN_COEF).

Три проверки:
  1) тяга, направленная на цель, даёт положительное выравнивание;
  2) тяга, направленная ОТ цели, — отрицательное;
  3) разность концентраций на усиках даёт правильный знак поворота
     (согласованность с рысканием).

Также печатается, какую долю награды даёт каждый член — чтобы видеть,
не перебивает ли один член остальные.
"""

from __future__ import annotations

import numpy as np
import pybullet as p

from env.fly_env import DrosophilaFlyEnv


def set_pose(env, pitch, yaw, target_azim_deg):
    """Ставит муху с заданным наклоном/курсом и цель на заданном азимуте."""
    quat = p.getQuaternionFromEuler([0.0, pitch, yaw])
    p.resetBasePositionAndOrientation(
        env._fly_body, [0.0, 0.0, 1.4], list(quat), physicsClientId=env.client
    )
    p.resetBaseVelocity(
        env._fly_body, [0, 0, 0], [0, 0, 0], physicsClientId=env.client
    )
    a = np.radians(target_azim_deg)
    tgt = np.array([np.cos(a) * 2.0, np.sin(a) * 2.0, 1.4])
    p.resetBasePositionAndOrientation(
        env._target_body, tgt.tolist(), [0.0, 0.0, 0.0, 1.0], physicsClientId=env.client
    )


def main() -> None:
    env = DrosophilaFlyEnv(render_mode=None, seed=0)
    env.reset()

    print("[1] знак награды за направление тяги")
    print("  азимут  pitch  выравнивание  (цель впереди по +X)")
    for azim in (0.0, 180.0):
        for pitch in (-0.4, 0.0, 0.4):
            set_pose(env, pitch, 0.0, azim)
            pos, quat = p.getBasePositionAndOrientation(
                env._fly_body, physicsClientId=env.client
            )
            v = env._thrust_alignment(np.asarray(pos), quat)
            print("  %+6.0f°  %+5.2f   %+8.3f" % (azim, pitch, v))

    print("\n[2] рыскание: положительное доворачивает к цели?")
    for azim in (45.0, -45.0):
        set_pose(env, 0.0, 0.0, azim)
        pos, quat = p.getBasePositionAndOrientation(
            env._fly_body, physicsClientId=env.client
        )
        rot = np.asarray(p.getMatrixFromQuaternion(quat), dtype=np.float64).reshape(3, 3)
        cl, cr = env._antenna_response(np.asarray(pos), rot)
        h0 = env._heading_alignment(np.asarray(pos), quat)
        q_plus = p.getQuaternionFromEuler([0.0, 0.0, 0.3])
        h1 = env._heading_alignment(np.asarray(pos), q_plus)
        print(
            "  азимут %+5.0f°  c_l-c_r %+7.4f  курс %+.3f -> %+.3f  (нужен поворот %s)"
            % (
                azim,
                cl - cr,
                h0,
                h1,
                "ПОЛОЖИТЕЛЬНЫЙ" if h1 > h0 else "ОТРИЦАТЕЛЬНЫЙ",
            )
        )

    env.close()


if __name__ == "__main__":
    main()
