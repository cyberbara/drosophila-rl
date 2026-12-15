"""Анализ баланса награды: сколько даёт сближение, сколько стоит столкновение."""

import numpy as np
import pybullet as p

from env.fly_env import DrosophilaFlyEnv


def main() -> None:
    env = DrosophilaFlyEnv(render_mode=None, seed=0)
    env.reset(seed=0)

    # 1. Сколькоreward даёт полный пролёт к цели?
    target = np.asarray(
        p.getBasePositionAndOrientation(env._target_body, physicsClientId=env.client)[0]
    )
    print("цель на расстоянии %.2f м" % np.linalg.norm(target))

    # максимум, который можно получить за сближение
    dist = np.linalg.norm(target)
    print("теоретический максимум за сближение (коэф. 3.0): +%.2f" % (3.0 * dist))
    print("штраф за шаг (-0.01) за 600 шагов:               -%.2f" % (0.01 * 600))
    print("штраф за столкновение со стеной:                 -5.00 (эпизод обрывается)")
    print("бонус за достижение цели:                        +10.00")

    # 2. Сколько шагов в среднем до столкновения при случайной политике?
    rng = np.random.default_rng(0)
    lens = []
    for ep in range(20):
        env.reset(seed=ep)
        t = 0
        for t in range(600):
            obs, r, term, trunc, info = env.step(rng.uniform(-1, 1, 4).astype(np.float32))
            if term or trunc:
                break
        lens.append(t + 1)
    print("\nслучайная политика: средняя длина эпизода %.0f шагов" % np.mean(lens))

    # 3. Цена «бездействия»: сколько штрафа за шаг набегает
    print("\nпри 200 шагах без движения набегает штраф: -%.2f" % (0.01 * 200))
    print("а за подлёт на 1 м:                              +%.2f" % (3.0 * 1.0))
    print("=> сближение выгоднее бездействия в %.0f раз" % (3.0 / 0.01))

    env.close()


if __name__ == "__main__":
    main()
