"""Какая стратегия выгоднее при ТЕКУЩЕЙ награде?

Сравниваются три поведения, каждое использует точное положение цели
(то есть «идеальная» информация — верхняя граница возможного):

  orbit    — нос всегда на цели, постоянный рыск, полный газ. Именно это
             выучила сеть: нос смотрит на цель, а муха летит по касательной.
  straight — нос на цель, тяга к цели, но при близости муха снижает газ
             (тормозит), чтобы не пролететь мимо.
  hover    — подлетает до 0.3 м и зависает, не долетая радиуса захвата.

Если orbit выигрывает — структура награды поощряет пролёт мимо цели, и
политике невыгодно тормозить. Тогда награду надо менять.
"""

from __future__ import annotations

import argparse

import numpy as np
import pybullet as p

from env.fly_env import DrosophilaFlyEnv


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def target_azimuth(env, pos):
    tpos = np.asarray(
        p.getBasePositionAndOrientation(
            env._target_body, physicsClientId=env.client
        )[0],
        dtype=np.float64,
    )
    d = tpos - np.asarray(pos, dtype=np.float64)
    return float(np.arctan2(d[1], d[0])), float(np.linalg.norm(d))


def nose_azimuth(env):
    quat = p.getBasePositionAndOrientation(
        env._fly_body, physicsClientId=env.client
    )[1]
    rot = np.asarray(p.getMatrixFromQuaternion(quat), dtype=np.float64).reshape(3, 3)
    nose = rot[:, 0]
    return float(np.arctan2(nose[1], nose[0]))


def run(env, mode, episodes, max_steps):
    rets, tgts, dists, mins = [], [], [], []
    for _ in range(episodes):
        obs, _ = env.reset()
        total, reached = 0.0, 0
        ds = []
        for t in range(max_steps):
            pos, quat = p.getBasePositionAndOrientation(
                env._fly_body, physicsClientId=env.client
            )
            az, dist = target_azimuth(env, pos)
            err = wrap(az - nose_azimuth(env))

            if mode == "orbit":
                action = np.array([1.0, 0.35, 0.0, 0.45], dtype=np.float64)
            elif mode == "straight":
                yaw = float(np.clip(2.5 * err, -1.0, 1.0))
                # тормозим вблизи цели, иначе пролетаем мимо
                thrust = 1.0 if dist > 0.6 else -0.2
                action = np.array([thrust, yaw, 0.0, 0.45], dtype=np.float64)
            elif mode == "hover":
                yaw = float(np.clip(2.5 * err, -1.0, 1.0))
                thrust = 1.0 if dist > 0.3 else 0.0
                action = np.array([thrust, yaw, 0.0, 0.3], dtype=np.float64)
            else:
                raise ValueError(mode)

            obs, r, term, trunc, info = env.step(action)
            total += r
            ds.append(env._target_distance())
            if info.get("reached_target"):
                reached += 1
            if term or trunc:
                break
        rets.append(total)
        tgts.append(reached)
        dists.append(float(np.mean(ds)))
        mins.append(float(np.min(ds)))
    return {
        "return": float(np.mean(rets)),
        "targets": float(np.mean(tgts)),
        "dist": float(np.mean(dists)),
        "min_dist": float(np.mean(mins)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=600)
    args = ap.parse_args()

    env = DrosophilaFlyEnv(render_mode=None, seed=41)
    print("%-10s %10s %8s %8s %10s" % (
        "стратегия", "return", "целей", "дист", "min_дист"))
    for mode in ("orbit", "straight", "hover"):
        r = run(env, mode, args.episodes, args.max_steps)
        print("%-10s %10.2f %8.2f %8.2f %10.2f" % (
            mode, r["return"], r["targets"], r["dist"], r["min_dist"]))
    env.close()


if __name__ == "__main__":
    main()
