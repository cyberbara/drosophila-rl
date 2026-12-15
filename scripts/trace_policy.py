"""Трассировка поведения обученной политики: что муха делает физически.

Показывает: высоту, скорость, направление движения против направления на
цель, распределение действий и динамику дистанции. Нужен, чтобы понять,
почему политика рулит верно, но не долетает (падает? висит? летит назад?).

Запуск:
    PYTHONPATH=. .venv/bin/python scripts/trace_policy.py
"""

from __future__ import annotations

import argparse
import os
from collections import Counter

import numpy as np
import pybullet as p
import torch

from env.fly_env import DrosophilaFlyEnv
from model.drosophila_brain import DrosophilaBrain


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/best_fly.pt")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=600)
    args = ap.parse_args()

    device = torch.device("cpu")
    env = DrosophilaFlyEnv(render_mode=None, seed=5)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    brain = DrosophilaBrain(
        hidden_dim=ckpt.get("hidden_dim", 128),
        n_kenyon=ckpt.get("n_kenyon", 128),
        top_k=ckpt.get("top_k", 16),
        eta=ckpt.get("hebb_eta", 0.05),
    ).to(device)
    brain.load_state_dict(ckpt["model_state_dict"])
    brain.eval()

    all_z: list[float] = []
    all_speed: list[float] = []
    all_actions: list[np.ndarray] = []
    dist_series: list[list[float]] = []
    align_series: list[list[float]] = []
    progress_toward: list[float] = []

    for _ in range(args.episodes):
        obs, _ = env.reset()
        hidden = brain.initial_hidden(1, device=device)
        brain.reset_episode()
        prev_r = 0.0
        ds: list[float] = []
        als: list[float] = []
        for _ in range(args.max_steps):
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
            prev_r = r

            pos, _q = p.getBasePositionAndOrientation(
                env._fly_body, physicsClientId=env.client
            )
            lin, _ang = p.getBaseVelocity(env._fly_body, physicsClientId=env.client)
            tgt, _ = p.getBasePositionAndOrientation(
                env._target_body, physicsClientId=env.client
            )
            to_t = np.asarray(tgt, dtype=np.float64) - np.asarray(pos, dtype=np.float64)
            norm = np.linalg.norm(to_t)
            v = np.asarray(lin, dtype=np.float64)

            all_z.append(float(pos[2]))
            all_speed.append(float(np.linalg.norm(v)))
            all_actions.append(a)
            ds.append(float(info.get("distance", 0.0)))
            # Насколько движение совпадает с направлением на цель
            if norm > 1e-6 and np.linalg.norm(v) > 1e-3:
                cosang = float(np.dot(v / np.linalg.norm(v), to_t / norm))
                als.append(cosang)
                progress_toward.append(cosang * float(np.linalg.norm(v)))
            if term or trunc:
                break
        dist_series.append(ds)
        align_series.append(als)

    acts = np.array(all_actions)
    print("\n[физика обученной политики]")
    print(f"  высота: средняя={np.mean(all_z):.2f} м, min={np.min(all_z):.2f}, "
          f"max={np.max(all_z):.2f} (комната: 0..3)")
    print(f"  скорость: средняя={np.mean(all_speed):.3f} м/с, "
          f"max={np.max(all_speed):.3f} (предел 1.6)")
    print(f"  доля шагов на полу (z<0.15): {np.mean(np.array(all_z) < 0.15):.2f}")
    print("  средние действия [тяга, yaw, крен, тангаж]: "
          f"{np.mean(acts, axis=0).round(3)}")
    print("  |действия| средние: " + str(np.abs(acts).mean(axis=0).round(3)))

    cos_all = np.array([c for s in align_series for c in s])
    if cos_all.size:
        print(f"  cos(скорость, направление на цель): средний={cos_all.mean():+.3f} "
              f"(+1 = летит к цели, -1 = от цели, 0 = поперёк)")
    pr = np.array(progress_toward)
    if pr.size:
        print(f"  суммарное продвижение к цели: {pr.sum():.2f} м "
              f"(положительное = приближается)")

    for i, ds in enumerate(dist_series):
        print(f"  эпизод {i}: дистанция начало={ds[0]:.2f} → минимум "
              f"{min(ds):.2f} → конец={ds[-1]:.2f}")

    env.close()


if __name__ == "__main__":
    main()
