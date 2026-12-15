"""Подбор параметров Hebbian-пластичности: decay, eta, схема модулятора.

Что проверяем:
  * рост нормы — ассоциации закрепляются (норма растёт);
  * изменение весов — память не «заморожена»;
  * устойчивость — веса не уходят в ноль (схема не разрушает память).

Запуск:
    PYTHONPATH=. .venv/bin/python scripts/tune_hebb.py
"""

from __future__ import annotations

import itertools

import numpy as np
import torch

from env.fly_env import DrosophilaFlyEnv
from model.drosophila_brain import MushroomBodies


def run(
    eta: float,
    decay: float,
    baseline_rate: float,
    mod_scale: float,
    steps: int = 500,
) -> dict:
    """Прогоняет Hebb-память по реальному потоку наград из среды."""
    torch.manual_seed(0)
    np.random.seed(0)
    env = DrosophilaFlyEnv(render_mode=None, seed=4)
    mb = MushroomBodies(input_dim=4, n_kenyon=128, top_k=16, eta=eta, decay=decay)
    mb.baseline_rate = baseline_rate
    mb.mod_scale = mod_scale

    w0 = mb.hebb_weights.detach().clone()

    obs, _ = env.reset()
    norms = [mb.memory_norm()]
    prev_r = 0.0
    for _ in range(steps):
        mod = torch.tensor([[float(np.clip(prev_r, -1.0, 1.0))]], dtype=torch.float32)
        olf = torch.as_tensor(obs["olfaction"], dtype=torch.float32).unsqueeze(0)
        _feat, _drive = mb(olf, mod)
        obs, r, term, trunc, _info = env.step(np.zeros(4, dtype=np.float32))
        prev_r = r
        norms.append(mb.memory_norm())
        if term or trunc:
            obs, _ = env.reset()
            prev_r = 0.0
    env.close()

    norms_arr = np.array(norms)
    w1 = mb.hebb_weights.detach()
    changed = float((w1 - w0).abs().mean())
    return {
        "norm0": float(norms_arr[0]),
        "norm_end": float(norms_arr[-1]),
        "growth": float(norms_arr[-1] - norms_arr[0]),
        "changed": changed,
        "baseline": float(mb.reward_baseline),
    }


def main() -> None:
    print("\n[подбор Hebbian-параметров]")
    print(f"{'eta':>6} {'decay':>8} {'base':>6} {'scale':>6} {'norm0':>7} "
          f"{'normEnd':>8} {'рост':>8} {'Δ|w|':>8} {'baseline':>9}")
    for eta, decay, br, scale in itertools.product(
        [0.05, 0.2],
        [0.9999, 1.0],
        [0.01, 0.05],
        [1.0, 10.0],
    ):
        res = run(eta, decay, br, scale)
        flag = "OK " if res["growth"] > 0.01 else "   "
        print(
            f"{flag}{eta:>5.2f} {decay:>8.4f} {br:>6.2f} {scale:>6.1f} "
            f"{res['norm0']:>7.3f} {res['norm_end']:>8.3f} "
            f"{res['growth']:>+8.3f} {res['changed']:>8.4f} {res['baseline']:>9.4f}"
        )


if __name__ == "__main__":
    main()
