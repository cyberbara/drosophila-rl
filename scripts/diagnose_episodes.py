"""Диагностика причин завершения эпизодов и распределения reward.

Проверяем подозрение: муха спавнится внутри колонны или мишени, из-за чего
эпизод обрывается «в первый же шаг» штрафом -5.
"""

import collections

import numpy as np
import pybullet as p

from env.fly_env import COLUMN_HEIGHT, COLUMN_RADIUS, DrosophilaFlyEnv


def main() -> None:
    env = DrosophilaFlyEnv(render_mode=None, seed=0)

    reasons = collections.Counter()
    returns = []
    lens = []
    spawn_in_column = 0
    spawn_in_target = 0

    rng = np.random.default_rng(0)
    for ep in range(60):
        env.reset(seed=ep)
        pos = np.asarray(
            p.getBasePositionAndOrientation(env._fly_body, physicsClientId=env.client)[0]
        )
        # проверка пересечения со стартовой позицией
        for cb in env._column_bodies:
            cpos = np.asarray(
                p.getBasePositionAndOrientation(cb, physicsClientId=env.client)[0]
            )
            if np.linalg.norm(np.array([pos[0] - cpos[0], pos[1] - cpos[1]])) < COLUMN_RADIUS + 0.05:
                spawn_in_column += 1
        tpos = np.asarray(
            p.getBasePositionAndOrientation(env._target_body, physicsClientId=env.client)[0]
        )
        if np.linalg.norm(pos - tpos) < 0.2:
            spawn_in_target += 1

        total = 0.0
        t = 0
        for t in range(600):
            obs, r, term, trunc, info = env.step(rng.uniform(-1, 1, 4).astype(np.float32))
            total += r
            if term or trunc:
                break
        returns.append(total)
        lens.append(t + 1)
        if info.get("hit_wall"):
            reasons["стена/пол"] += 1
        elif info.get("hit_threat"):
            reasons["угроза"] += 1
        elif trunc:
            reasons["таймаут"] += 1
        else:
            reasons["прочее"] += 1

    print("причины завершения:", dict(reasons))
    print("спавн внутри колонны: %d/60, внутри мишени: %d/60" % (spawn_in_column, spawn_in_target))
    print("длина эпизода: средняя %.0f, медиана %.0f, мин %d, макс %d"
          % (np.mean(lens), np.median(lens), min(lens), max(lens)))
    print("reward: средний %.2f, медиана %.2f, мин %.2f, макс %.2f"
          % (np.mean(returns), np.median(returns), min(returns), max(returns)))
    print("гистограмма reward:")
    hist, edges = np.histogram(returns, bins=10)
    for h, e0, e1 in zip(hist, edges[:-1], edges[1:]):
        print("  [%7.2f, %7.2f): %s" % (e0, e1, "#" * int(h)))

    env.close()


if __name__ == "__main__":
    main()
