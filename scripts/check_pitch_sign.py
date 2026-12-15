"""Знак тангажа: куда уводит муху положительный и отрицательный pitch.

Тяга направлена вдоль локальной оси «вверх» тела. Чтобы лететь ГОРИЗОНТАЛЬНО
в направлении носа, корпус надо наклонить: тяга наклоняется вместе с ним. Но
при этом ось «вверх» наклоняется ВПЕРЁД (к носу) или НАЗАД — в зависимости от
знака. Если знак перепутан, муха, идеально направляя нос на цель, улетает от
неё: heading большой, а velocity отрицательный.

Скрипт меряет горизонтальное смещение при фиксированном курсе и разных
знаках pitch, и сравнивает его с направлением на цель.
"""

from __future__ import annotations

import numpy as np
import pybullet as p

from env.fly_env import DrosophilaFlyEnv


def probe(env, pitch_action, steps=40):
    """Курс строго по +X, заданный pitch, измеряем горизонтальное смещение."""
    env.reset()
    quat = p.getQuaternionFromEuler([0.0, 0.0, 0.0])
    p.resetBasePositionAndOrientation(
        env._fly_body, [0.0, 0.0, 1.4], list(quat), physicsClientId=env.client
    )
    p.resetBaseVelocity(
        env._fly_body, [0, 0, 0], [0, 0, 0], physicsClientId=env.client
    )
    # Курс строго по +X: нос = +X, ось «вверх» = +Z
    env._attitude = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    pos0 = np.asarray(
        p.getBasePositionAndOrientation(env._fly_body, physicsClientId=env.client)[0],
        dtype=np.float64,
    )
    nose = np.array([1.0, 0.0], dtype=np.float64)

    for _ in range(steps):
        a = np.array([0.6, 0.0, 0.0, pitch_action], dtype=np.float64)
        env.step(a)

    pos1 = np.asarray(
        p.getBasePositionAndOrientation(env._fly_body, physicsClientId=env.client)[0],
        dtype=np.float64,
    )
    move = pos1 - pos0
    horiz = np.array([move[0], move[1]], dtype=np.float64)
    n = float(np.linalg.norm(horiz))
    if n < 1e-9:
        return 0.0, np.array([1.0, 0.0]), 0.0, move[2]
    horiz = horiz / n
    return float(np.dot(horiz, nose)), horiz, n, float(move[2])


def main() -> None:
    env = DrosophilaFlyEnv(render_mode=None, seed=0)
    print("pitch   cos(смещение, нос)   |смещение| m   вертикаль m")
    for pitch in (-1.0, -0.5, 0.0, 0.5, 1.0):
        c, horiz, n, dz = probe(env, pitch)
        print("%+5.1f   %+8.3f          %6.3f        %+6.3f   (x=%+.2f, y=%+.2f)"
              % (pitch, c, n, dz, horiz[0], horiz[1]))
    env.close()


if __name__ == "__main__":
    main()
