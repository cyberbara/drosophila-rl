"""Диагностика обучаемости: какой сигнал доступен и использует ли его политика.

1. Распределение разницы концентраций на усиках (c_left - c_right) во время
   реального полёта — насколько сильный там сигнал.
2. Корреляция рыскания обученной политики с азимутом на цель: если
   политика использует запах, корреляция заметно отлична от нуля.
3. Сравнение с oracle-правилом «рыскать в сторону более сильного усика».

Запуск:
    PYTHONPATH=. .venv/bin/python scripts/diagnose_learning.py
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List

import numpy as np
import torch

from env.fly_env import DrosophilaFlyEnv
from model.drosophila_brain import DrosophilaBrain


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/best_fly.pt")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=600)
    args = ap.parse_args()

    device = torch.device("cpu")
    rng = np.random.default_rng(11)
    env = DrosophilaFlyEnv(render_mode=None, seed=11)

    # ---------------- 1. Сила обонятельного сигнала --------------------- #
    asym: List[float] = []
    abs_val: List[float] = []
    dist_when_aligned: List[float] = []
    for _ in range(args.episodes):
        obs, _ = env.reset()
        for _ in range(args.max_steps):
            o = obs["olfaction"]
            asym.append(float(o[0] - o[1]))
            abs_val.append(0.5 * float(o[0] + o[1]))
            obs, r, term, trunc, info = env.step(
                rng.uniform(-1, 1, size=4).astype(np.float32)
            )
            if term or trunc:
                break
    asym_arr = np.abs(np.array(asym))
    print("\n[сигнал запаха] |c_left - c_right| при случайном полёте:")
    print(
        f"  среднее={asym_arr.mean():.4f}  медиана={np.median(asym_arr):.4f}  "
        f"p90={np.percentile(asym_arr, 90):.4f}  max={asym_arr.max():.4f}"
    )
    print(f"  средняя |c_left + c_right|/2 = {np.mean(abs_val):.4f}")
    print(
        "  → отношение сигнал/фон = "
        f"{asym_arr.mean() / max(np.mean(abs_val), 1e-6):.4f}"
    )

    # ---------------- 2. Поведение обученной политики -------------------- #
    if not os.path.exists(args.checkpoint):
        print("\n[чекпоинт не найден]")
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

    yaws: List[float] = []
    signs: List[float] = []
    dists: List[float] = []
    for _ in range(args.episodes):
        obs, _ = env.reset()
        hidden = brain.initial_hidden(1, device=device)
        brain.reset_episode()
        prev_r = 0.0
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
            o = obs["olfaction"]
            yaws.append(float(a[1]))
            signs.append(float(np.sign(o[0] - o[1])))
            obs, r, term, trunc, info = env.step(a)
            prev_r = r
            dists.append(float(info.get("distance", 0.0)))
            if term or trunc:
                break

    y = np.array(yaws)
    s = np.array(signs)
    corr = float(np.corrcoef(y, s)[0, 1]) if np.std(y) > 1e-8 else 0.0
    align = float(np.mean(np.sign(y) == s))
    print("\n[политика]")
    print(f"  |yaw| среднее={np.abs(y).mean():.3f}  доля шагов с |yaw|<0.1: "
          f"{np.mean(np.abs(y) < 0.1):.2f}")
    print(f"  corr(yaw, sign(c_left-c_right)) = {corr:+.3f}")
    print(f"  доля шагов, где знак yaw совпадает со знаком асимметрии: {align:.2f}"
          f"  (0.5 = случайно, >0.7 = использует запах)")
    print(f"  средняя дистанция до цели за эпизод: {np.mean(dists):.2f} м")

    env.close()


if __name__ == "__main__":
    main()
