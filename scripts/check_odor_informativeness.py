"""Насколько информативна латерализация запаха в текущей постановке?

Для каждого сброса среды измеряется:
  - знак асимметрии (c_left - c_right) против знака нужного рыска;
  - типичный модуль асимметрии (после усиления OLF_ASYM_GAIN);
  - насколько усики «слева/справа» вообще различают цель (контраст).

Если асимметрия почти всегда нулевая или её знак не совпадает с нужным
рыском — задача неразрешима по запаху и учить нечего.
"""

from __future__ import annotations

import numpy as np

from env.fly_env import DrosophilaFlyEnv
from model.drosophila_brain import OLF_ASYM_GAIN


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def main() -> None:
    env = DrosophilaFlyEnv(render_mode=None, seed=23)
    n = 400
    sign_match = 0
    asyms = []
    contrasts = []
    turns = []
    for _ in range(n):
        obs, _ = env.reset()
        olf = obs["olfaction"]
        asym = float(olf[0] - olf[1])
        asyms.append(abs(asym))
        contrasts.append(float(olf[0] + olf[1]))

        import pybullet as p
        quat = p.getBasePositionAndOrientation(
            env._fly_body, physicsClientId=env.client
        )[1]
        rot = np.asarray(p.getMatrixFromQuaternion(quat), dtype=np.float64).reshape(3, 3)
        nose = rot[:, 0]
        theta = float(np.arctan2(nose[1], nose[0]))
        tpos = np.asarray(
            p.getBasePositionAndOrientation(
                env._target_body, physicsClientId=env.client
            )[0],
            dtype=np.float64,
        )
        fpos = np.asarray(
            p.getBasePositionAndOrientation(
                env._fly_body, physicsClientId=env.client
            )[0],
            dtype=np.float64,
        )
        d = tpos - fpos
        phi = float(np.arctan2(d[1], d[0]))
        err = wrap(phi - theta)
        turns.append(abs(err))
        need = float(np.sign(err))
        # цель слева (err > 0) => c_left > c_right => asym > 0
        if abs(err) > 0.15 and np.sign(asym) == need:
            sign_match += 1

    asyms = np.asarray(asyms)
    contrasts = np.asarray(contrasts)
    turns = np.asarray(turns)
    print("сбросов: %d" % n)
    print("|c_left - c_right|: mean %.4f  median %.4f  p90 %.4f" % (
        asyms.mean(), np.median(asyms), np.percentile(asyms, 90)))
    print("после усиления (x%.1f): mean %.4f  p90 %.4f" % (
        OLF_ASYM_GAIN, asyms.mean() * OLF_ASYM_GAIN,
        np.percentile(asyms, 90) * OLF_ASYM_GAIN))
    print("уровень c_left + c_right: mean %.4f" % contrasts.mean())
    print("азимутная ошибка (рад): mean %.3f  max %.3f" % (turns.mean(), turns.max()))
    print("знак асимметрии совпал с нужным рыском: %d/%d (%.1f%%)" % (
        sign_match, n, 100.0 * sign_match / n))
    env.close()


if __name__ == "__main__":
    main()
