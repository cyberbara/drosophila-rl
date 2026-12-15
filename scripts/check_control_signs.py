"""Проверка знаков управления: как команда рыскания/тангажа поворачивает муху."""

import numpy as np
import pybullet as p

from env.fly_env import DrosophilaFlyEnv


def quat_to_mat(quat):
    x, y, z, w = quat
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def main() -> None:
    env = DrosophilaFlyEnv(render_mode=None, seed=0)
    env.reset(seed=0)

    # 1. Знак рыскания: цель слева (в +Y) — куда повернётся нос?
    p.resetBasePositionAndOrientation(
        env._fly_body, [0, 0, 1.5], [0, 0, 0, 1], physicsClientId=env.client
    )
    env._attitude = np.array([0.0, 0.0, 0.0])
    for _ in range(60):
        env.step(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
    pos, quat = p.getBasePositionAndOrientation(env._fly_body, physicsClientId=env.client)
    fwd = quat_to_mat(quat)[:, 0]
    print("после a[1]=+1: вектор «вперёд» = (%.2f, %.2f, %.2f)" % (fwd[0], fwd[1], fwd[2]))
    print("  => положительное рыскание поворачивает нос в %s"
          % ("+Y (влево от мира)" if fwd[1] > 0 else "-Y (вправо от мира)"))

    # 2. Знак асимметрии запаха: цель слева от мухи
    env.reset(seed=0)
    p.resetBasePositionAndOrientation(
        env._target_body, [0.0, 1.0, 1.5], [0, 0, 0, 1], physicsClientId=env.client
    )
    p.resetBasePositionAndOrientation(
        env._fly_body, [0.0, 0.0, 1.5], [0, 0, 0, 1], physicsClientId=env.client
    )
    o = env._get_obs()
    print("\nцель слева (+Y): olfaction = %s" % np.round(o["olfaction"], 4))
    print("  c_left - c_right = %+.4f  => %s"
          % (o["olfaction"][0] - o["olfaction"][1],
             "источник СЛЕВА" if o["olfaction"][0] > o["olfaction"][1] else "источник СПРАВА"))

    # 3. Знак тангажа: цель выше — куда наклон?
    env.reset(seed=0)
    for _ in range(40):
        env.step(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32))
    pos, quat = p.getBasePositionAndOrientation(env._fly_body, physicsClientId=env.client)
    fwd = quat_to_mat(quat)[:, 0]
    print("\nпосле a[3]=+1: вектор «вперёд» = (%.2f, %.2f, %.2f)" % (fwd[0], fwd[1], fwd[2]))
    print("  => положительный тангаж опускает нос %s"
          % ("ВНИЗ (летим вперёд)" if fwd[2] < 0 else "ВВЕРХ"))

    env.close()


if __name__ == "__main__":
    main()
