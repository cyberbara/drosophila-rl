"""Проверка без опоры на конвенцию азимута: правильно ли политика доворачивает.

Конвенция «+90° = цель слева/справа» различается в разных диагностических
скриптах, поэтому по ней судить нельзя. Здесь сравнивается НАПРЯМУЮ: куда
муху надо доворачивать, чтобы приблизиться к цели (это определяется
средой), и куда доворачивает политика.

Для каждого шага вычисляется:
  need  — знак рыскания, который УВЕЛИЧИВАЕТ выравнивание курса на цель
          (определяется самой средой через _heading_alignment);
  got   — знак рыскания, который выдаёт политика.

corr(got, need) > 0  →  политика доворачивает к цели правильно.
corr(got, need) < 0  →  инвертировано.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pybullet as p
import torch

from env.fly_env import DrosophilaFlyEnv
from model.drosophila_brain import DrosophilaBrain


def need_yaw_sign(env, pos, quat):
    """Знак рыскания, который доворачивает нос к цели (из самой среды)."""
    h0 = env._heading_alignment(pos, quat)
    rot = np.asarray(p.getMatrixFromQuaternion(quat), dtype=np.float64).reshape(3, 3)
    yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
    q_plus = p.getQuaternionFromEuler([0.0, 0.0, yaw + 0.2])
    q_minus = p.getQuaternionFromEuler([0.0, 0.0, yaw - 0.2])
    h_plus = env._heading_alignment(pos, q_plus)
    h_minus = env._heading_alignment(pos, q_minus)
    if h_plus > h_minus:
        return +1.0
    if h_minus > h_plus:
        return -1.0
    return 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/best_fly.pt")
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=600)
    args = ap.parse_args()

    device = torch.device("cpu")
    env = DrosophilaFlyEnv(render_mode=None, seed=13)
    brain = None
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

    got, need = [], []
    for _ in range(args.episodes):
        obs, _ = env.reset()
        hidden = brain.initial_hidden(1, device=device) if brain else None
        prev_r = 0.0
        for _ in range(args.max_steps):
            if brain is not None:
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
            else:
                a = np.random.uniform(-1, 1, size=4).astype(np.float32)

            pos, quat = p.getBasePositionAndOrientation(
                env._fly_body, physicsClientId=env.client
            )
            ns = need_yaw_sign(env, np.asarray(pos), quat)
            if ns != 0.0:
                need.append(ns)
                got.append(float(np.sign(a[1])) * ns if abs(a[1]) > 0.15 else 0.0)

            obs, r, term, trunc, info = env.step(a)
            prev_r = r
            if term or trunc:
                if brain is not None:
                    brain.reset_episode()
                break

    got = np.asarray(got)
    need = np.asarray(need)
    agree = float(np.mean(got == need))
    corr = float(np.corrcoef(got, need)[0, 1]) if np.std(got) > 1e-8 else 0.0
    print("шагов с определённым знаком: %d" % len(got))
    print("доля шагов, где рыск направлен к цели: %.3f  (0.5 = случайно)" % agree)
    print("corr(рыск_политики, нужный_рыск) = %+.3f" % corr)
    print("ВЕРДИКТ:", "ПРАВИЛЬНО" if corr > 0.15 else ("ИНВЕРТИРОВАНО" if corr < -0.15 else "НЕТ СИГНАЛА"))
    env.close()


if __name__ == "__main__":
    main()
