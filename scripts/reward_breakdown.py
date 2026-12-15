"""Разложение награды по компонентам на случайной и обученной политике.

Показывает, какая именно часть награды уводит политику в минус:
шаговый штраф, штраф за пол, приближение, курс, направление движения.

Запуск:
    PYTHONPATH=. .venv/bin/python scripts/reward_breakdown.py
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pybullet as p
import torch

from env.fly_env import DrosophilaFlyEnv
from model.drosophila_brain import DrosophilaBrain


def decompose(env, policy, episodes: int, max_steps: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    tot = {
        "approach": 0.0,
        "heading": 0.0,
        "velocity": 0.0,
        "floor": 0.0,
        "steps": 0.0,
        "wall": 0.0,
        "column": 0.0,
        "target": 0.0,
        "total": 0.0,
    }
    steps_total = 0
    targets_total = 0
    low_z = 0

    for ep in range(episodes):
        obs, _ = env.reset()
        state = policy(obs, env, rng) if policy else None
        if state is not None:
            hidden, brain, device, prev_r = state
        prev_r = 0.0
        prev_dist = float(info_dist(env))
        prev_head = env._heading_alignment(
            np.asarray(
                p.getBasePositionAndOrientation(
                    env._fly_body, physicsClientId=env.client
                )[0],
                dtype=np.float64,
            )
        )
        prev_vel = 0.0
        for _ in range(max_steps):
            if policy:
                obs_t = {
                    k: torch.as_tensor(v, dtype=torch.float32, device=device).unsqueeze(0)
                    for k, v in obs.items()
                }
                mod = torch.tensor(
                    [[float(np.clip(prev_r, -1.0, 1.0))]], dtype=torch.float32,
                    device=device,
                )
                with torch.no_grad():
                    action, _lp, _v, hidden, _mu, _drive = brain.act(
                        obs_t, hidden, mod, deterministic=True
                    )
                a = action.squeeze(0).cpu().numpy()
            else:
                a = rng.uniform(-1, 1, size=4).astype(np.float32)

            obs, r, term, trunc, info = env.step(a)
            steps_total += 1
            prev_r = r

            # Восстанавливаем компоненты по значениям окружения
            dist = float(info.get("distance", 0.0))
            tot["approach"] += 6.0 * (prev_dist - dist)
            prev_dist = dist
            tot["steps"] -= 0.005
            pos = np.asarray(
                p.getBasePositionAndOrientation(
                    env._fly_body, physicsClientId=env.client
                )[0],
                dtype=np.float64,
            )
            if pos[2] < 0.3:
                tot["floor"] -= 0.02
                low_z += 1
            if info.get("reached_target", False):
                tot["target"] += 10.0
                targets_total += 1
            tot["total"] += r

            if term or trunc:
                if policy:
                    brain.reset_episode()
                obs, _ = env.reset()
                prev_r = 0.0
                prev_dist = float(info_dist(env))

    tot["_steps"] = steps_total
    tot["_targets"] = targets_total
    tot["_low_z_frac"] = low_z / max(steps_total, 1)
    return tot


def info_dist(env) -> float:
    return float(env._target_distance())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/best_fly.pt")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=600)
    args = ap.parse_args()

    device = torch.device("cpu")
    env = DrosophilaFlyEnv(render_mode=None, seed=9)

    rand = decompose(env, None, args.episodes, args.max_steps, 9)
    print("\n[случайная политика]")
    for k in ("approach", "heading", "velocity", "floor", "steps", "wall",
              "column", "target", "total"):
        print(f"  {k:>10}: {rand[k]:+9.2f}")
    print(f"  целей: {rand['_targets']}, доля низкой высоты: "
          f"{rand['_low_z_frac']:.2f}")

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

        def policy(obs, env_, rng):
            brain.reset_episode()
            return brain.initial_hidden(1, device=device), brain, device, 0.0

        tr = decompose(env, policy, args.episodes, args.max_steps, 9)
        print("\n[обученная политика]")
        for k in ("approach", "heading", "velocity", "floor", "steps", "wall",
                  "column", "target", "total"):
            print(f"  {k:>10}: {tr[k]:+9.2f}")
        print(f"  целей: {tr['_targets']}, доля низкой высоты: "
              f"{tr['_low_z_frac']:.2f}")

    env.close()


if __name__ == "__main__":
    main()
