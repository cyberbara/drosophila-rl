"""Не является ли сенсомоторное подкрепление лазейкой?

Сравниваются стратегии, эксплуатирующие подкрепление «рыск в сторону
запаха», но НЕ приближающиеся к цели:

  spin     — крутит носом в сторону запаха, стоя на месте (газ = 0);
  circle   — летит по кругу с постоянным рыском (как выучила сеть);
  straight — летит прямо на цель (эталон).

Если spin или circle набирают сопоставимый с straight reward — подкрепление
льёт воду и сеть будет учиться крутить вместо полёта.
"""

from __future__ import annotations

import argparse

import numpy as np
import pybullet as p

from env.fly_env import DrosophilaFlyEnv


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def run(env, mode, episodes, max_steps):
    rets, tgts, dists = [], [], []
    for _ in range(episodes):
        obs, _ = env.reset()
        total, reached, ds = 0.0, 0, []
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
            rot = np.asarray(p.getMatrixFromQuaternion(quat), dtype=np.float64).reshape(3, 3)
            nose = rot[:, 0]
            theta = float(np.arctan2(nose[1], nose[0]))
            tpos = np.asarray(
                p.getBasePositionAndOrientation(
                    env._target_body, physicsClientId=env.client
                )[0],
                dtype=np.float64,
            )
            d = tpos - pos
            dist = float(np.linalg.norm(d))
            az = float(np.arctan2(d[1], d[0]))
            err = wrap(az - theta)

            if mode == "spin":
                # рулим носом по запаху, но стоим: газ = 0
                action = np.array([0.0, float(np.clip(3.0 * err, -1, 1)), 0.0, 0.0])
            elif mode == "circle":
                # летит, но по кругу: рыск постоянный, нос на цель не удерживаем
                action = np.array([1.0, 0.5, 0.0, 0.45])
            elif mode == "straight":
                action = np.array(
                    [1.0, float(np.clip(2.5 * err, -1, 1)), 0.0, 0.45]
                )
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
    return float(np.mean(rets)), float(np.mean(tgts)), float(np.mean(dists))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=600)
    args = ap.parse_args()

    env = DrosophilaFlyEnv(render_mode=None, seed=41)
    print("%-10s %10s %8s %8s" % ("стратегия", "return", "целей", "ср_дист"))
    res = {}
    for mode in ("spin", "circle", "straight"):
        r = run(env, mode, args.episodes, args.max_steps)
        res[mode] = r
        print("%-10s %10.2f %8.2f %8.2f" % (mode, r[0], r[1], r[2]))
    env.close()

    print()
    straight = res["straight"][0]
    ok = True
    for mode in ("spin", "circle"):
        if res[mode][0] > straight - 50:
            ok = False
            print("ПРОБЛЕМА: %s набирает %.1f против %.1f у straight — лазейка"
                  % (mode, res[mode][0], straight))
    if ok:
        print("ВЕРДИКТ: OK — лазейки нет, лететь к цели выгоднее круга и вращения")


if __name__ == "__main__":
    main()
