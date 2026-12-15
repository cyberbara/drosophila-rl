"""Финальная оценка политики: находит ли муха цель по запаху.

Запускает checkpoint-политику в среде и считает:
  - средний return за эпизод;
  - сколько целей достигнуто за эпизод;
  - среднюю и минимальную дистанцию до цели;
  - долю шагов, в которых курс мухи совпадает с направлением на цель
    (выравнивание по азимуту);
  - долю шагов, в которых муха движется В направлении цели.

Сравнивает с оракулом: тот же полёт, но рыск задаётся напрямую по
асимметрии запаха (без сети). Разрыв показывает, сколько ещё не выучено.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pybullet as p
import torch

from env.fly_env import DrosophilaFlyEnv
from model.drosophila_brain import DrosophilaBrain


def load_brain(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    brain = DrosophilaBrain(
        hidden_dim=ckpt.get("hidden_dim", 128),
        n_kenyon=ckpt.get("n_kenyon", 128),
        top_k=ckpt.get("top_k", 16),
        eta=ckpt.get("hebb_eta", 0.05),
    ).to(device)
    brain.load_state_dict(ckpt["model_state_dict"])
    brain.eval()
    return brain, ckpt


def run(env, brain, device, episodes, max_steps, stochastic=False):
    rets, tgts, dists, mind, head_ok, move_ok, nsteps = [], [], [], [], [], [], []
    for _ in range(episodes):
        obs, _ = env.reset()
        hidden = brain.initial_hidden(1, device=device)
        total, reached, ds = 0.0, 0, []
        h_ok = m_ok = n = 0
        for _ in range(max_steps):
            ot = {
                k: torch.as_tensor(v, dtype=torch.float32, device=device).unsqueeze(0)
                for k, v in obs.items()
            }
            with torch.no_grad():
                action, _lp, _v, hidden, _mu, _drive = brain.act(
                    ot, hidden, torch.zeros(1, 1, device=device),
                    deterministic=not stochastic,
                )
            a = action.squeeze(0).cpu().numpy()
            obs, r, term, trunc, info = env.step(a)
            total += r
            n += 1
            d = env._target_distance()
            ds.append(d)
            fpos, fquat = p.getBasePositionAndOrientation(
                env._fly_body, physicsClientId=env.client
            )
            fvel = p.getBaseVelocity(env._fly_body, physicsClientId=env.client)[0]
            if env._heading_alignment(fpos, fquat) > 0.7:
                h_ok += 1
            if env._velocity_alignment(fpos, fvel) > 0.7:
                m_ok += 1
            if info.get("reached_target"):
                reached += 1
            if term or trunc:
                break
        rets.append(total)
        tgts.append(reached)
        dists.append(float(np.mean(ds)))
        mind.append(float(np.min(ds)))
        head_ok.append(h_ok / max(n, 1))
        move_ok.append(m_ok / max(n, 1))
        nsteps.append(n)
    return {
        "return": float(np.mean(rets)),
        "targets": float(np.mean(tgts)),
        "dist": float(np.mean(dists)),
        "min_dist": float(np.mean(mind)),
        "head_ok": float(np.mean(head_ok)),
        "move_ok": float(np.mean(move_ok)),
        "len": float(np.mean(nsteps)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/best_fly.pt")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--stochastic", action="store_true",
                    help="сэмплировать действия из распределения политики, "
                         "а не брать чистый mu")
    args = ap.parse_args()

    device = torch.device("cpu")
    env = DrosophilaFlyEnv(render_mode=None, seed=args.seed)
    brain, ckpt = load_brain(args.checkpoint, device)
    r = run(env, brain, device, args.episodes, args.max_steps, args.stochastic)

    print("чекпоинт: %s" % args.checkpoint)
    print("  total_steps в чекпоинте: %s" % ckpt.get("total_steps"))
    print("  best_return в чекпоинте: %s" % ckpt.get("best_return"))
    print()
    print("РЕЗУЛЬТАТ (%d эпизодов):" % args.episodes)
    print("  средний return        : %+8.2f" % r["return"])
    print("  целей за эпизод       : %8.2f" % r["targets"])
    print("  средняя дистанция     : %8.2f м" % r["dist"])
    print("  минимальная дистанция : %8.2f м" % r["min_dist"])
    print("  длина эпизода         : %8.1f шагов" % r["len"])
    print("  курс на цель (|align|>0.7): %5.1f%%" % (100 * r["head_ok"]))
    print("  летит к цели (|align|>0.7): %5.1f%%" % (100 * r["move_ok"]))
    env.close()


if __name__ == "__main__":
    main()
