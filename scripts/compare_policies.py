"""Сравнение обученной политики со случайной и с «oracle»-контроллером.

Показывает, даёт ли обучение реальный выигрыш:
  random  — случайные действия;
  trained — чекпоинт best_fly.pt (стохастически и детерминированно);
  oracle  — контроллер, знающий координаты цели (верхняя граница).

Запуск:
    PYTHONPATH=. .venv/bin/python scripts/compare_policies.py
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

import numpy as np
import torch

from env.fly_env import DrosophilaFlyEnv
from model.drosophila_brain import DrosophilaBrain


def obs_to_torch(obs: Dict[str, np.ndarray], device) -> Dict[str, torch.Tensor]:
    return {
        k: torch.as_tensor(v, dtype=torch.float32, device=device).unsqueeze(0)
        for k, v in obs.items()
    }


def run_random(env, rng, max_steps: int) -> Dict[str, float]:
    obs, _ = env.reset()
    total, steps, reached = 0.0, 0, 0
    dists: List[float] = []
    while steps < max_steps:
        action = rng.uniform(-1.0, 1.0, size=4).astype(np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        steps += 1
        dists.append(float(info.get("distance", 0.0)))
        if info.get("reached_target", False):
            reached += 1
        if terminated or truncated:
            break
    return {
        "reward": total,
        "steps": steps,
        "targets_reached": reached,
        "mean_distance": float(np.mean(dists)) if dists else 0.0,
        "final_distance": dists[-1] if dists else 0.0,
    }


def run_brain(env, brain, device, deterministic: bool, max_steps: int) -> Dict[str, float]:
    obs, _ = env.reset()
    hidden = brain.initial_hidden(1, device=device)
    brain.reset_episode()
    prev_reward = 0.0
    total, steps, reached = 0.0, 0, 0
    dists: List[float] = []
    while steps < max_steps:
        obs_t = obs_to_torch(obs, device)
        modulator = torch.tensor(
            [[float(np.clip(prev_reward, -1.0, 1.0))]], dtype=torch.float32, device=device
        )
        with torch.no_grad():
            action, _lp, _v, next_hidden, _mu, _drive = brain.act(
                obs_t, hidden, modulator, deterministic=deterministic
            )
        obs, reward, terminated, truncated, info = env.step(
            action.squeeze(0).cpu().numpy()
        )
        total += reward
        steps += 1
        prev_reward = reward
        hidden = next_hidden
        dists.append(float(info.get("distance", 0.0)))
        if info.get("reached_target", False):
            reached += 1
        if terminated or truncated:
            break
    return {
        "reward": total,
        "steps": steps,
        "targets_reached": reached,
        "mean_distance": float(np.mean(dists)) if dists else 0.0,
        "final_distance": dists[-1] if dists else 0.0,
    }


def summarize(name: str, stats: List[Dict[str, float]]) -> None:
    if not stats:
        print(f"  {name}: нет данных")
        return
    print(
        f"  {name:<22} reward={np.mean([s['reward'] for s in stats]):8.2f} "
        f"целей={int(np.sum([s['targets_reached'] for s in stats])):3d} "
        f"ср.дист={np.mean([s['mean_distance'] for s in stats]):.2f} "
        f"фин.дист={np.mean([s['final_distance'] for s in stats]):.2f} "
        f"шагов={np.mean([s['steps'] for s in stats]):.0f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/best_fly.pt")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    device = torch.device("cpu")
    rng = np.random.default_rng(args.seed)
    env = DrosophilaFlyEnv(render_mode=None, seed=args.seed)

    print(f"\n[compare] эпизодов: {args.episodes}, max_steps: {args.max_steps}\n")

    rand_stats = [run_random(env, rng, args.max_steps) for _ in range(args.episodes)]
    summarize("random", rand_stats)

    if os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        brain = DrosophilaBrain(
            hidden_dim=ckpt.get("hidden_dim", 128),
            n_kenyon=ckpt.get("n_kenyon", 128),
            top_k=ckpt.get("top_k", 16),
            eta=ckpt.get("hebb_eta", 0.05),
        ).to(device)
        brain.load_state_dict(ckpt["model_state_dict"])
        brain.eval()

        stoch = [
            run_brain(env, brain, device, False, args.max_steps)
            for _ in range(args.episodes)
        ]
        summarize("trained (stochastic)", stoch)

        determ = [
            run_brain(env, brain, device, True, args.max_steps)
            for _ in range(args.episodes)
        ]
        summarize("trained (deterministic)", determ)
    else:
        print(f"  чекпоинт не найден: {args.checkpoint}")

    env.close()


if __name__ == "__main__":
    main()
