"""Проверка знака латерализации в среде и поведения политики.

Ключевой вопрос: когда цель СЛЕВА, концентрация на левом усике должна быть
больше (c_left > c_right), и правильная реакция — рыск влево. Проверяем
все три звена цепочки по отдельности:

  1. Среда:  цель слева  ⇒  c_left > c_right ?
  2. Среда:  цель слева  ⇒  положительное рыскание (a[1] > 0) доворачивает
             нос к цели ?
  3. Политика: цель слева ⇒ она доворачивает к цели или от неё ?

Запуск:
    PYTHONPATH=. .venv/bin/python scripts/check_lateralization.py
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
    direction = rot[:, 0] * np.cos(ang) + rot[:, 1] * np.sin(ang)
    target_pos = fly_pos + direction * dist
    p.resetBasePositionAndOrientation(
        env._target_body, target_pos.tolist(), [0.0, 0.0, 0.0, 1.0],
        physicsClientId=env.client,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/best_fly.pt")
    ap.add_argument("--steps", type=int, default=100)
    args = ap.parse_args()

    device = torch.device("cpu")
    env = DrosophilaFlyEnv(render_mode=None, seed=13)

    print("\n[1] Среда: знак латерализации")
    print(f"{'азимут':>8} {'c_left':>9} {'c_right':>9} {'c_l-c_r':>9} {'верно?':>8}")
    for az in (0.0, 30.0, 60.0, 90.0, 120.0, -30.0, -60.0, -90.0, -120.0):
        obs, _ = env.reset()
        place_target(env, az)
        # пересчитываем наблюдение после перестановки цели
        obs = env._get_obs()
        c_l = float(obs["olfaction"][0])
        c_r = float(obs["olfaction"][1])
        # при азимуте > 0 цель слева => c_left должна быть больше
        expected = c_l > c_r if az > 0 else (c_r > c_l if az < 0 else None)
        verdict = "—" if expected is None else ("да" if expected else "НЕТ")
        print(f"{az:>+7.0f}° {c_l:>9.4f} {c_r:>9.4f} {c_l - c_r:>+9.4f} {verdict:>8}")

    print("\n[2] Среда: знак рыскания")
    for az, name in ((90.0, "цель СЛЕВА"), (-90.0, "цель СПРАВА")):
        obs, _ = env.reset()
        place_target(env, az)
        a0 = env._heading_alignment(
            np.asarray(
                p.getBasePositionAndOrientation(
                    env._fly_body, physicsClientId=env.client
                )[0], dtype=np.float64
            )
        )
        for _ in range(40):
            obs, r, term, trunc, _i = env.step(
                np.array([0.0, 0.6 if az > 0 else -0.6, 0.0, 0.0], dtype=np.float32)
            )
            if term or trunc:
                break
        a1 = env._heading_alignment(
            np.asarray(
                p.getBasePositionAndOrientation(
                    env._fly_body, physicsClientId=env.client
                )[0], dtype=np.float64
            )
        )
        print(f"  {name}: положительное рыскание по курсу {a0:+.3f} -> {a1:+.3f} "
              f"({'доворачивает к цели' if a1 > a0 else 'УВОДИТ ОТ ЦЕЛИ'})")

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

        print("\n[3] Политика: доворачивает ли к цели")
        print(f"{'азимут':>8} {'c_l-c_r':>9} {'ср.yaw':>8} {'Δкурс':>8} {'Δдист':>8}")
        for az in (0.0, 45.0, 90.0, -45.0, -90.0):
            obs, _ = env.reset()
            brain.reset_episode()
            hidden = brain.initial_hidden(1, device=device)
            place_target(env, az)
            obs = env._get_obs()
            d0 = env._target_distance()
            a0 = env._heading_alignment(
                np.asarray(
                    p.getBasePositionAndOrientation(
                        env._fly_body, physicsClientId=env.client
                    )[0], dtype=np.float64
                )
            )
            prev_r = 0.0
            yaws = []
            for _ in range(args.steps):
                ot = {
                    k: torch.as_tensor(v, dtype=torch.float32, device=device).unsqueeze(0)
                    for k, v in obs.items()
                }
                mod = torch.tensor(
                    [[float(np.clip(prev_r, -1.0, 1.0))]], dtype=torch.float32,
                    device=device,
                )
                with torch.no_grad():
                    action, _lp, _v, hidden, _mu, _drive = brain.act(
                        ot, hidden, mod, deterministic=True
                    )
                a = action.squeeze(0).cpu().numpy()
                yaws.append(float(a[1]))
                obs, r, term, trunc, _i = env.step(a)
                prev_r = r
                if term or trunc:
                    break
            d1 = env._target_distance()
            a1 = env._heading_alignment(
                np.asarray(
                    p.getBasePositionAndOrientation(
                        env._fly_body, physicsClientId=env.client
                    )[0], dtype=np.float64
                )
            )
            asym = float(obs["olfaction"][0] - obs["olfaction"][1])
            print(f"{az:>+7.0f}° {asym:>+9.4f} {np.mean(yaws):>+8.3f} "
                  f"{a1 - a0:>+8.3f} {d1 - d0:>+8.2f}")

    env.close()


if __name__ == "__main__":
    main()
