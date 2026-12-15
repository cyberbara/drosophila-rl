"""Вертикальный баланс: висит ли муха на месте?

Печатает высоту, вертикальную скорость и up[2] при действии «никакого
управления» (a = 0). Если высота монотонно падает — вертикальная сила не
компенсирует вес, и причина в механике тяги, а не в награде.

Дополнительно печатается вертикальная сила, которую среда считает
«компенсацией веса», и фактическая масса тела в PyBullet.
"""

from __future__ import annotations

import numpy as np
import pybullet as p

from env.fly_env import (
    DrosophilaFlyEnv,
    FLY_MASS,
    GRAVITY,
    _quat_to_matrix,
)


def main() -> None:
    env = DrosophilaFlyEnv(render_mode=None, seed=5)
    obs, _ = env.reset()

    info = p.getDynamicsInfo(env._fly_body, -1, physicsClientId=env.client)
    print("масса в PyBullet: %.8f (задана %.8f)" % (info[0], FLY_MASS))
    print("вес = m*g = %.8f Н" % (FLY_MASS * GRAVITY))

    print("\n  t |     z    |    vz    |  up[2]  | верт.сила | действие")
    for t in range(301):
        if t % 30 == 0:
            pos, quat = p.getBasePositionAndOrientation(
                env._fly_body, physicsClientId=env.client
            )
            vel = p.getBaseVelocity(env._fly_body, physicsClientId=env.client)[0]
            rot = _quat_to_matrix(quat)
            up = rot[:, 2]
            base = (FLY_MASS * GRAVITY) / max(float(np.clip(up[2], 0.30, 1.0)), 1e-6)
            print("%3d | %7.3f | %+7.4f | %7.4f | %9.6f | a=0" % (
                t, pos[2], vel[2], up[2], up[2] * base))
        # никакого управления: только тяга-компенсация веса
        obs, r, term, trunc, _i = env.step(np.zeros(4, dtype=np.float64))
        if term or trunc:
            break

    print("\n--- с командой тяги (a[0]=1) и нулевым наклоном ---")
    env2 = DrosophilaFlyEnv(render_mode=None, seed=5)
    obs, _ = env2.reset()
    for t in range(301):
        if t % 60 == 0:
            pos, quat = p.getBasePositionAndOrientation(
                env2._fly_body, physicsClientId=env2.client
            )
            vel = p.getBaseVelocity(env2._fly_body, physicsClientId=env2.client)[0]
            rot = _quat_to_matrix(quat)
            print("%3d | z=%7.3f | vz=%+7.4f | up[2]=%6.4f" % (
                t, pos[2], vel[2], rot[2, 2]))
        obs, r, term, trunc, _i = env2.step(
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        )
        if term or trunc:
            break
    env.close()
    env2.close()


if __name__ == "__main__":
    main()
