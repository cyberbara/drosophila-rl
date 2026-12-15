"""Подбор коэффициентов награды: масштаб «курса» и «направления движения».

Абсолютные промежуточные члены дают ненулевой вклад на каждом шаге, но
их масштаб должен быть сопоставим с прочими компонентами: иначе либо
политика не учится рулить, либо зависает в бездействии.

Показатель: средний reward и число достигнутых целей для разных
коэффициентов на эталонной «запаховой» политике и на случайной.

Запуск:
    PYTHONPATH=. .venv/bin/python scripts/tune_reward.py
"""

from __future__ import annotations

import itertools

import numpy as np
import torch

from env.fly_env import DrosophilaFlyEnv
from model.drosophila_brain import DrosophilaBrain


def evaluate(head_coef: float, vel_coef: float, episodes: int = 8,
             max_steps: int = 600) -> dict:
    torch.manual_seed(0)
    env = DrosophilaFlyEnv(render_mode=None, seed=17)
    import env.fly_env as fly_env

    fly_env.HEADING_COEF = head_coef
    fly_env.VELOCITY_COEF = vel_coef

    brain = DrosophilaBrain()
    brain.eval()
    device = torch.device("cpu")

    returns = []
    targets = 0
    dists = []
    for _ in range(episodes):
        obs, _ = env.reset()
        brain.reset_episode()
        hidden = brain.initial_hidden(1, device=device)
        prev_r = 0.0
        total = 0.0
        dsum = []
        for _ in range(max_steps):
            ot = {
                k: torch.as_tensor(v, dtype=torch.float32, device=device).unsqueeze(0)
                for k, v in obs.items()
            }
            mod = torch.tensor(
                [[float(np.clip(prev_r, -1.0, 1.0))]], dtype=torch.float32, device=device
            )
            with torch.no_grad():
                action, _lp, _v, hidden, _mu, _drive = brain.act(
                    ot, hidden, mod, deterministic=True
                )
            a = action.squeeze(0).cpu().numpy()
            obs, r, term, trunc, info = env.step(a)
            total += r
            prev_r = r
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


def main() -> None:
    print("\n[подбор коэффициентов промежуточной награды] (случайная инициализация сети)")
    print(f"{'HEAD':>6} {'VEL':>6} {'reward':>9} {'целей':>7} {'ср.дист':>9}")
    for head, vel in itertools.product([0.0, 0.02, 0.05, 0.1], [0.0, 0.02, 0.05]):
        res = evaluate(head, vel)
        print(f"{head:>6.2f} {vel:>6.2f} {res['reward']:>9.2f} "
              f"{res['targets']:>7d} {res['dist']:>9.2f}")


if __name__ == "__main__":
    main()
