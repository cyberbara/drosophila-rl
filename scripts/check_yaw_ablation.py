"""Диагностика вырожденных режимов рыскания у обученной политики.

Проверяет четыре варианта управления на одном и том же checkpoint:

  as_is   — политика как есть;
  yaw0    — рыск зафиксирован на нуле (муха летит прямо, не доворачивая);
  yaw_od  — рыск задаётся эталонным контроллером по запаху
            (то, что политика должна была выучить);
  yaw_inv — рыск задаётся с ОБРАТНЫМ знаком (контроль на инверсию).

Метрики: средний return, число достигнутых целей, средняя дистанция,
средний |yaw|, и корреляция рыска политики с асимметрией запаха.

Если yaw_od резко лучше as_is — сеть не выучила связку «запах → рыск».
Если yaw_inv лучше as_is — в среде перевёрнут знак.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pybullet as p
import torch

from env.fly_env import DrosophilaFlyEnv
from model.drosophila_brain import DrosophilaBrain


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def yaw_toward_target(env, quat):
    """Знак рыскания, доворачивающего нос на цель (+1 = влево/CCW)."""
    rot = np.asarray(p.getMatrixFromQuaternion(quat), dtype=np.float64).reshape(3, 3)
    nose = rot[:, 0]
    theta = float(np.arctan2(nose[1], nose[0]))
    tpos, _ = p.getBasePositionAndOrientation(
        env._target_body, physicsClientId=env.client
    )
    d = np.asarray(tpos, dtype=np.float64) - np.asarray(
        p.getBasePositionAndOrientation(env._fly_body, physicsClientId=env.client)[0],
        dtype=np.float64,
    )
    if float(np.linalg.norm(d[:2])) < 1e-6:
        return 0.0
    phi = float(np.arctan2(d[1], d[0]))
    err = wrap(phi - theta)
    if abs(err) < 0.12:      # уже смотрим на цель — не доворачивать
        return 0.0
    return float(np.sign(err))


def run_variant(env, brain, device, mode, episodes, max_steps):
    returns, targets, dists, yaws, asym_corr = [], [], [], [], []
    for _ in range(episodes):
        obs, _ = env.reset()
        hidden = brain.initial_hidden(1, device=device)
        total = 0.0
        reached = 0
        ep_dists = []
        ep_yaws = []
        ep_asym = []
        for _ in range(max_steps):
            ot = {
                k: torch.as_tensor(v, dtype=torch.float32, device=device).unsqueeze(0)
                for k, v in obs.items()
            }
            with torch.no_grad():
                action, _lp, _v, hidden, _mu, _drive = brain.act(
                    ot, hidden, torch.zeros(1, 1, device=device), deterministic=True
                )
            a = action.squeeze(0).cpu().numpy().copy()

            olf = obs["olfaction"]
            asym = float(olf[0] - olf[1])
            ep_asym.append(asym)
            ep_yaws.append(float(a[1]))

            if mode != "as_is":
                quat = p.getBasePositionAndOrientation(
                    env._fly_body, physicsClientId=env.client
                )[1]
                need = yaw_toward_target(env, quat)
                if mode == "yaw0":
                    a[1] = 0.0
                elif mode == "yaw_od":
                    a[1] = 0.9 * need
                elif mode == "yaw_inv":
                    a[1] = -0.9 * need

            obs, r, term, trunc, info = env.step(a)
            total += r
            ep_dists.append(env._target_distance())
            if info.get("reached_target"):
                reached += 1
            if term or trunc:
                break
        returns.append(total)
        targets.append(reached)
        dists.append(float(np.mean(ep_dists)))
        yaws.append(float(np.mean(np.abs(ep_yaws))))
        if np.std(ep_asym) > 1e-8 and np.std(ep_yaws) > 1e-8:
            asym_corr.append(float(np.corrcoef(ep_asym, ep_yaws)[0, 1]))
    return {
        "return": float(np.mean(returns)),
        "targets": float(np.mean(targets)),
        "dist": float(np.mean(dists)),
        "abs_yaw": float(np.mean(yaws)),
        "corr_asym_yaw": float(np.mean(asym_corr)) if asym_corr else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/best_fly.pt")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=600)
    args = ap.parse_args()

    device = torch.device("cpu")
    env = DrosophilaFlyEnv(render_mode=None, seed=7)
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

    modes = ["as_is", "yaw0", "yaw_od", "yaw_inv"]
    print("%-8s %10s %9s %8s %9s %12s" % (
        "режим", "return", "целей", "дист", "|yaw|", "corr(запах,yaw)"))
    for mode in modes:
        if brain is None:
            break
        r = run_variant(env, brain, device, mode, args.episodes, args.max_steps)
        print("%-8s %10.2f %9.2f %8.2f %9.3f %12.3f" % (
            mode, r["return"], r["targets"], r["dist"], r["abs_yaw"], r["corr_asym_yaw"]))
    env.close()


if __name__ == "__main__":
    main()
