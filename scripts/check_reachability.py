"""Может ли муха вообще долететь до цели? Перебор по физике среды.

Идеальный оракул (нос точно на цель, газ по направлению к цели) — верхняя
граница достижимого. Если и он не входит в радиус захвата, задача
неразрешима и чинить надо физику/награду, а не обучение.

Перебираются:
  MAX_SPEED      — предел линейной скорости;
  TARGET_REACHED — радиус захвата цели;
и для каждой пары ищется лучший оракул по сетке: коэффициент рыска,
порог торможения и тяга вблизи.

Печатается лучший достижимый min_дист и число достигнутых целей.
"""

from __future__ import annotations

import argparse
import itertools

import numpy as np
import pybullet as p

import env.fly_env as fe
from env.fly_env import DrosophilaFlyEnv


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def oracle_run(env, yaw_gain, brake_dist, near_thrust, far_thrust, max_steps):
    obs, _ = env.reset()
    total, reached = 0.0, 0
    ds = []
    for _ in range(max_steps):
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

        yaw = float(np.clip(yaw_gain * err, -1.0, 1.0))
        thrust = far_thrust if dist > brake_dist else near_thrust
        action = np.array([thrust, yaw, 0.0, 0.45], dtype=np.float64)

        obs, r, term, trunc, info = env.step(action)
        total += r
        ds.append(env._target_distance())
        if info.get("reached_target"):
            reached += 1
        if term or trunc:
            break
    return total, reached, float(np.min(ds)), float(np.mean(ds))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=600)
    args = ap.parse_args()

    grid_yaw = (0.8, 1.5, 2.5, 4.0)
    grid_brake = (0.3, 0.6, 1.0, 1.5)
    grid_thrust = ((1.0, -0.5), (1.0, 0.0), (0.4, -0.6), (0.2, -0.8))

    orig_speed = fe.MAX_SPEED
    orig_reached = fe.TARGET_REACHED

    print("%-8s %-8s %-6s %9s %8s %9s %8s" % (
        "MAX_SPD", "REACHED", "газ", "best_ret", "целей", "min_дист", "ср_дист"))
    for max_speed in (1.6, 1.2, 0.9, 0.6):
        fe.MAX_SPEED = max_speed
        for reached_r in (0.22, 0.30):
            fe.TARGET_REACHED = reached_r
            best = None
            for yaw_gain, brake, (ft, nt) in itertools.product(
                grid_yaw, grid_brake, grid_thrust
            ):
                rets, tgs, mins, means = [], [], [], []
                for _ in range(args.episodes):
                    env = DrosophilaFlyEnv(render_mode=None, seed=41)
                    rt, tg, mn, mean = oracle_run(
                        env, yaw_gain, brake, nt, ft, args.max_steps
                    )
                    env.close()
                    rets.append(rt)
                    tgs.append(tg)
                    mins.append(mn)
                    means.append(mean)
                cand = (
                    float(np.mean(tgs)),
                    -float(np.mean(mins)),
                    float(np.mean(rets)),
                    float(np.mean(mins)),
                    float(np.mean(means)),
                    (yaw_gain, brake, ft, nt),
                )
                if best is None or cand[:2] > best[:2]:
                    best = cand
            print("%-8.1f %-8.2f %-6s %9.2f %8.2f %9.2f %8.2f   %s" % (
                max_speed, reached_r,
                "%.1f/%.1f" % (best[5][2], best[5][3]),
                best[2], best[0], best[3], best[4], best[5],
            ))

    fe.MAX_SPEED = orig_speed
    fe.TARGET_REACHED = orig_reached


if __name__ == "__main__":
    main()
