"""Поведенческая проверка знака у обученной политики.

Ставим цель на известном азимуте (слева / справа / прямо) и смотрим:
  * поворачивает ли муха нос к цели;
  * сокращается ли дистанция;
  * совпадает ли знак рыскания со знаком асимметрии концентраций.

Если знак перепутан, муха будет стабильно отворачиваться от цели — это
и есть причина отрицательной компоненты «приближение» в награде.

Запуск:
    PYTHONPATH=. .venv/bin/python scripts/check_policy_sign.py
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pybullet as p
import torch

from env.fly_env import DrosophilaFlyEnv, _quat_to_matrix
from model.drosophila_brain import DrosophilaBrain


def place_target(env, azimuth_deg: float, dist: float = 1.5) -> None:
    """Ставит цель на заданный азимут относительно текущего курса мухи."""
    fly_pos, fly_quat = p.getBasePositionAndOrientation(
        env._fly_body, physicsClientId=env.client
    )
    fly_pos = np.asarray(fly_pos, dtype=np.float64)
    rot = _quat_to_matrix(fly_quat)
    ang = np.radians(azimuth_deg)
    # азимут 0 — прямо по курсу (+X), +90 — влево (+Y)
    direction = rot[:, 0] * np.cos(ang) + rot[:, 1] * np.sin(ang)
    target_pos = fly_pos + direction * dist
    p.resetBasePositionAndOrientation(
        env._target_body, target_pos.tolist(), [0.0, 0.0, 0.0, 1.0],
        physicsClientId=env.client,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/best_fly.pt")
    ap.add_argument("--steps", type=int, default=120)
    args = ap.parse_args()

    device = torch.device("cpu")
    env = DrosophilaFlyEnv(render_mode=None, seed=13)

    if not os.path.exists(args.checkpoint):
        print("чекпоинт не найден")
        env.close()
        return

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    brain = DrosophilaBrain(
        hidden_dim=ckpt.get("hidden_dim", 128),
        n_kenyon=ckpt.get("n_kenyon", 128),
        top_k=ckpt.get("top_k", 16),
        eta=ckpt.get("hebb_eta", 0.05),
    ).to(device)
    brain.load_state_dict(ckpt["model_state_dict"])
    brain.eval()

    print("\n[знак поведения обученной политики]")
    print(f"{'азимут цели':>12} {'курс к цели':>12} {'Δкурса':>9} "
          f"{'Δдист':>8} {'corr(yaw,asym)':>15}")

    for az in (0.0, 45.0, 90.0, -45.0, -90.0):
        obs, _ = env.reset()
        brain.reset_episode()
        hidden = brain.initial_hidden(1, device=device)
        place_target(env, az)

        d0 = env._target_distance()
        align0 = env._heading_alignment(
            np.asarray(
                p.getBasePositionAndOrientation(
                    env._fly_body, physicsClientId=env.client
                )[0], dtype=np.float64
            )
        )
        prev_r = 0.0
        yaws: list[float] = []
        asyms: list[float] = []
        for _ in range(args.steps):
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
            yaws.append(float(a[1]))
            asyms.append(float(obs["olfaction"][0] - obs["olfaction"][1]))
            obs, r, term, trunc, _info = env.step(a)
            prev_r = r
            if term or trunc:
                break

        d1 = env._target_distance()
        align1 = env._heading_alignment(
            np.asarray(
                p.getBasePositionAndOrientation(
                    env._fly_body, physicsClientId=env.client
                )[0], dtype=np.float64
            )
        )
        y = np.array(yaws)
        s = np.array(asyms)
        corr = float(np.corrcoef(y, s)[0, 1]) if np.std(y) > 1e-8 and np.std(s) > 1e-8 else 0.0
        print(f"{az:>+11.0f}° {align0:>+11.3f} {align1 - align0:>+9.3f} "
              f"{d1 - d0:>+8.2f} {corr:>+15.3f}")

    print("\n  «курс к цели» +1 — нос точно на цель, −1 — точно назад.")
    print("  «Δкурса» > 0 значит, что муха ДОВЕРНУЛАСЬ к цели.")
    env.close()


if __name__ == "__main__":
    main()
