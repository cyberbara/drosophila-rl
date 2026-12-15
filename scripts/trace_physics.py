"""Трассировка физики мухи (новая семантика действий).

a[0]=тяга, a[1]=рыскание, a[2]=крен, a[3]=тангаж.
Ориентация кинематическая: команды меняют углы roll/pitch/yaw.
"""

import numpy as np
import pybullet as p

from env.fly_env import DrosophilaFlyEnv


def trace(env, action, n=40, tag=""):
    print(f"--- {tag}: action={action} ---")
    for i in range(n):
        obs, r, term, trunc, info = env.step(np.array(action, dtype=np.float32))
        pos, quat = p.getBasePositionAndOrientation(env._fly_body, physicsClientId=env.client)
        lv, av = p.getBaseVelocity(env._fly_body, physicsClientId=env.client)
        att = env._attitude
        if i % 8 == 0 or term:
            print(
                "  t=%3d pos=(%.2f,%.2f,%.2f) v=%.2f w=%.2f att=(roll=%.2f,pitch=%.2f,yaw=%.2f) r=%+.3f%s"
                % (i, pos[0], pos[1], pos[2], np.linalg.norm(lv), np.linalg.norm(av),
                   att[0], att[1], att[2], r, " TERM" if term else "")
            )
        if term or trunc:
            print("    причина: wall=%s col=%s threat=%s" % (
                info.get("hit_wall"), info.get("hit_column"), info.get("hit_threat")))
            break


def main() -> None:
    env = DrosophilaFlyEnv(render_mode=None, seed=0)

    env.reset(seed=0)
    trace(env, [0.0, 0.0, 0.0, 0.0], 40, "hover (нулевые действия)")

    env.reset(seed=0)
    trace(env, [1.0, 0.0, 0.0, 0.0], 40, "тяга +1 (вверх)")

    env.reset(seed=0)
    trace(env, [0.0, 0.0, 0.0, 1.0], 60, "тангаж +1 (наклон вперёд)")

    env.reset(seed=0)
    trace(env, [0.0, 1.0, 0.0, 0.0], 40, "рыскание +1")

    env.reset(seed=0)
    trace(env, [0.5, 0.0, 0.0, 1.0], 60, "тяга 0.5 + тангаж 1 (полёт вперёд)")

    env.close()


if __name__ == "__main__":
    main()
