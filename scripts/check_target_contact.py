"""Прямая проверка: достигает ли муха цели и что происходит в момент касания.

Печатает по шагам дистанцию до цели и флаг reached_target, чтобы увидеть,
действительно ли цель никогда не достигается или цель достигается, а счётчик
это не фиксирует.

Стратегия «straight»: нос точно на цель (по истинному положению цели),
газ в цель, при близости — торможение.
"""

from __future__ import annotations

import argparse

import numpy as np
import pybullet as p

from env.fly_env import DrosophilaFlyEnv


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--every", type=int, default=10)
    args = ap.parse_args()

    env = DrosophilaFlyEnv(render_mode=None, seed=41)
    for ep in range(args.episodes):
        obs, _ = env.reset()
        total, hits = 0.0, 0
        print("=== эпизод %d ===" % ep)
        for t in range(args.max_steps):
            pos = np.asarray(
                p.getBasePositionAndOrientation(
                    env._fly_body, physicsClientId=env.client
                )[0],
                dtype=np.float64,
            )
            quat = p.getBasePositionAndOrientation(
                env._fly_body, physicsClientId=env.client
            )[1]
            tpos = np.asarray(
                p.getBasePositionAndOrientation(
                    env._target_body, physicsClientId=env.client
                )[0],
                dtype=np.float64,
            )
            d = tpos - pos
            dist = float(np.linalg.norm(d))
            az = float(np.arctan2(d[1], d[0]))
            rot = np.asarray(p.getMatrixFromQuaternion(quat), dtype=np.float64).reshape(3, 3)
            nose = rot[:, 0]
            theta = float(np.arctan2(nose[1], nose[0]))
            err = wrap(az - theta)

            yaw = float(np.clip(2.5 * err, -1.0, 1.0))
            thrust = 1.0 if dist > 0.6 else -0.4
            action = np.array([thrust, yaw, 0.0, 0.45], dtype=np.float64)

            obs, r, term, trunc, info = env.step(action)
            total += r
            if info.get("reached_target"):
                hits += 1
            if t % args.every == 0 or info.get("reached_target"):
                print(
                    "  t=%3d дист=%.3f флаг=%s reward=%+7.3f цели=%d "
                    "(муха %s, цель %s)"
                    % (
                        t, dist, info.get("reached_target"), r, hits,
                        np.round(pos, 2), np.round(tpos, 2),
                    )
                )
            if term or trunc:
                break
        print("  ИТОГ: return=%+.2f касаний=%d" % (total, hits))
    env.close()


if __name__ == "__main__":
    main()
