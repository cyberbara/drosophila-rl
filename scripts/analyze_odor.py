"""Анализ направляющего сигнала обоняния с учётом лепестков усиков.

Печатает асимметрию (c_left - c_right) для разных азимутов и дистанций:
если азимут не читается однозначно, навигация по запаху невозможна.
"""

import numpy as np
import pybullet as p

from env.fly_env import DrosophilaFlyEnv


def main() -> None:
    env = DrosophilaFlyEnv(render_mode=None, seed=0)
    env.reset(seed=0)

    print("муха стоит в начале координат, смотрит на цель;")
    print("азимут цели относительно носа мухи и асимметрия:\n")
    print("дистанция |  азимут -60° |  -30°  |   0°  |  +30°  |  +60°")
    for dist in (1.0, 2.0, 3.0):
        row = []
        for az_deg in (-60, -30, 0, 30, 60):
            az = np.radians(az_deg)
            target = [dist * np.cos(az), dist * np.sin(az), 1.5]
            p.resetBasePositionAndOrientation(
                env._target_body, target, [0, 0, 0, 1], physicsClientId=env.client
            )
            p.resetBasePositionAndOrientation(
                env._fly_body, [0, 0, 1.5], [0, 0, 0, 1], physicsClientId=env.client
            )
            o = env._get_obs()
            asym = float(o["olfaction"][0] - o["olfaction"][1])
            row.append("%+8.4f" % asym)
        print("  %6.1f   | %s" % (dist, "  ".join(row)))

    print("\n(азимут считается в системе мухи: + = цель слева)")
    env.close()


if __name__ == "__main__":
    main()
