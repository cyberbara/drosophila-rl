"""Проверка баланса награды: «подлететь» должно быть выгоднее, чем «зависнуть».

Сравниваются три стратегии в одинаковых условиях:
  * ЛЕТЕТ  — доворачивает нос на цель и летит к ней (питч вверх по носу);
  * ВИСИТ  — доворачивает нос на цель, но не летит (питч = 0);
  * НАВОДИТСЯ НЕ ТУДА — летит от цели.

Если разница между ЛЕТЕТ и ВИСИТ отрицательна, значит схема награды
учит зависать, и обучение не сможет выучить подлёт.
"""

from __future__ import annotations

import numpy as np
import pybullet as p

from env.fly_env import DrosophilaFlyEnv


def run(env, mode, episodes=4, max_steps=600):
    rng = np.random.default_rng(7)
    returns = []
    targets = 0
    for _ in range(episodes):
        obs, _ = env.reset()
        total = 0.0
        for _ in range(max_steps):
            info = env._info()
            dist = float(info.get("distance", 0.0))
            pos, quat = p.getBasePositionAndOrientation(
                env._fly_body, physicsClientId=env.client
            )
            pos = np.asarray(pos, dtype=np.float64)
            rot = np.asarray(
                p.getMatrixFromQuaternion(quat), dtype=np.float64
            ).reshape(3, 3)
            tgt = np.asarray(
                p.getBasePositionAndOrientation(
                    env._target_body, physicsClientId=env.client
                )[0],
                dtype=np.float64,
            )
            to = tgt - pos
            to[2] = 0.0
            n = np.linalg.norm(to)
            if n < 1e-6:
                to = np.array([1.0, 0.0, 0.0])
            else:
                to = to / n
            to2 = np.array([to[0], to[1]], dtype=np.float64)

            nose = rot[:, 0]
            nose_h = np.array([nose[0], nose[1]], dtype=np.float64)
            nn = np.linalg.norm(nose_h)
            nose_h = nose_h / nn if nn > 1e-6 else np.array([1.0, 0.0])

            # Ошибка по азимуту: >0 — надо повернуть налево (yaw > 0)
            cross = nose_h[0] * to2[1] - nose_h[1] * to2[0]
            dot = float(np.dot(nose_h, to2))
            az_err = float(np.arctan2(cross, dot))
            yaw_cmd = float(np.clip(1.5 * az_err, -1.0, 1.0))

            if mode == "flies":
                pitch_cmd = 0.6
            elif mode == "hovers":
                pitch_cmd = 0.0
            else:
                # ЛЕТИТ ОТ ЦЕЛИ: нос разворачиваем от цели, и тяга (вперёд
                # по носу) уводит прочь. Отрицательный питч тут дал бы
                # движение НАЗАД по носу, то есть к цели — поэтому знак +.
                pitch_cmd = 0.6
                yaw_cmd = float(np.clip(-1.5 * az_err, -1.0, 1.0))

            a = np.array([0.6, yaw_cmd, 0.0, pitch_cmd], dtype=np.float64)
            obs, r, term, trunc, info = env.step(a)
            total += r
            if info.get("reached_target", False):
                targets += 1
            if term or trunc:
                break
        returns.append(total)
    return float(np.mean(returns)), targets


def main() -> None:
    env = DrosophilaFlyEnv(render_mode=None, seed=21)
    res = {}
    for mode in ("flies", "hovers", "away"):
        res[mode] = run(env, mode)
        print("%-7s: reward %+8.2f   целей %d" % (mode, res[mode][0], res[mode][1]))
    env.close()

    diff = res["flies"][0] - res["hovers"][0]
    print("\nразница «летит» − «висит» = %+.2f" % diff)
    print("ВЕРДИКТ:", "OK — лететь выгоднее" if diff > 0 else "ПЛОХО — выгодно зависать")


if __name__ == "__main__":
    main()
