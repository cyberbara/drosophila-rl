"""Проверка градиента промежуточной награды на эталонных контроллерах.

Сравниваем среднюю награду за эпизод для:
  * random      — случайные действия;
  * yaw_to_odor — рулит носом к цели по запаху (a[1] по знаку асимметрии);
  * yaw_to_odor + thrust — то же, но с добавлением тяги к цели.

Если «yaw_to_odor» получает заметно больше, чем random, — градиент
награды рабочий и PPO есть что оптимизировать.

Запуск:
    PYTHONPATH=. .venv/bin/python scripts/check_reward_gradient.py
"""

from __future__ import annotations

import numpy as np

from env.fly_env import DrosophilaFlyEnv


def run(controller, episodes: int = 8, max_steps: int = 600, seed: int = 17) -> dict:
    env = DrosophilaFlyEnv(render_mode=None, seed=seed)
    rng = np.random.default_rng(seed)
    returns = []
    targets = 0
    dists = []
    for _ in range(episodes):
        obs, _ = env.reset()
        total = 0.0
        dsum = []
        for _ in range(max_steps):
            a = controller(obs, env, rng)
            obs, r, term, trunc, info = env.step(a)
            total += r
            dsum.append(float(info.get("distance", 0.0)))
            if info.get("reached_target", False):
                targets += 1
            if term or trunc:
                break
        returns.append(total)
        dists.append(float(np.mean(dsum)))
    env.close()
    return {
        "reward": float(np.mean(returns)),
        "targets": targets,
        "dist": float(np.mean(dists)),
    }


def ctrl_random(obs, env, rng):
    return rng.uniform(-1, 1, size=4).astype(np.float32)


def ctrl_yaw_to_odor(obs, env, rng):
    """Рулит носом к цели по разности концентраций на усиках."""
    c_l = float(obs["olfaction"][0])
    c_r = float(obs["olfaction"][1])
    # При c_left > c_right цель слева — нужно рыскать влево (a[1] > 0).
    yaw = float(np.clip((c_l - c_r) * 12.0, -1.0, 1.0))
    return np.array([0.0, yaw, 0.0, 0.0], dtype=np.float32)


def ctrl_yaw_to_odor_thrust(obs, env, rng):
    """То же, плюс тяга и тангаж в сторону цели (по запаху — направление)."""
    c_l = float(obs["olfaction"][0])
    c_r = float(obs["olfaction"][1])
    yaw = float(np.clip((c_l - c_r) * 12.0, -1.0, 1.0))
    # Уровень запаха: чем он выше, тем ближе цель — значит, тем сильнее
    # нужно толкаться вперёд.
    level = 0.5 * (c_l + c_r)
    thrust = float(np.clip((level - 0.08) * 6.0, -1.0, 1.0))
    pitch = float(np.clip((c_l - c_r) * 8.0, -1.0, 1.0))
    return np.array([thrust, yaw, 0.0, pitch], dtype=np.float32)


def main() -> None:
    print("\n[градиент промежуточной награды]")
    for name, ctrl in (
        ("random", ctrl_random),
        ("yaw_to_odor", ctrl_yaw_to_odor),
        ("yaw_to_odor+thrust", ctrl_yaw_to_odor_thrust),
    ):
        res = run(ctrl)
        print(
            f"  {name:<22} reward={res['reward']:>8.2f}  "
            f"целей={res['targets']:>2d}  ср.дист={res['dist']:.2f}"
        )


if __name__ == "__main__":
    main()
