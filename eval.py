"""
eval.py — визуальный просмотр полёта обученной дрозофилы в окне PyBullet.

Загружает `checkpoints/best_fly.pt`, поднимает среду в режиме `render_mode="human"`
(окно PyBullet GUI), ведёт камеру за мухой (`p.resetDebugVisualizerCamera`) и печатает
статистику полёта: расстояние до источника запаха, число достижений цели, длины
эпизодов, скорость.

Запуск:
    python eval.py                                  # 3 эпизода, best_fly.pt
    python eval.py --episodes 10 --checkpoint checkpoints/best_fly.pt
    python eval.py --deterministic                 # без стохастичности (mu)
    python eval.py --headless                       # без окна (для CI)
"""

from __future__ import annotations

import argparse
import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch

from env.fly_env import DrosophilaFlyEnv
from model.drosophila_brain import DrosophilaBrain


def load_brain(path: str, device: torch.device) -> DrosophilaBrain:
    """Загрузка модели из чекпоинта с восстановлением конфигурации."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Чекпоинт не найден: {path}\n"
            "Сначала обучите модель: python train.py --total-steps 200000"
        )
    ckpt = torch.load(path, map_location=device, weights_only=False)
    brain = DrosophilaBrain(
        hidden_dim=ckpt.get("hidden_dim", 128),
        n_kenyon=ckpt.get("n_kenyon", 128),
        top_k=ckpt.get("top_k", 16),
        eta=ckpt.get("hebb_eta", 0.05),
    ).to(device)
    brain.load_state_dict(ckpt["model_state_dict"])
    brain.eval()
    return brain


def obs_to_torch(obs: Dict[str, np.ndarray], device: torch.device) -> Dict[str, torch.Tensor]:
    return {
        k: torch.as_tensor(v, dtype=torch.float32, device=device).unsqueeze(0)
        for k, v in obs.items()
    }


def run_episode(
    env: DrosophilaFlyEnv,
    brain: DrosophilaBrain,
    device: torch.device,
    deterministic: bool,
    max_steps: int,
    render: bool,
) -> Dict[str, float]:
    """Один эпизод полёта. Возвращает статистику."""
    obs, _ = env.reset()
    hidden = brain.initial_hidden(1, device=device)
    brain.reset_episode()
    prev_reward = 0.0

    total_reward = 0.0
    steps = 0
    reached = 0
    distances: List[float] = []
    speeds: List[float] = []

    while steps < max_steps:
        obs_t = obs_to_torch(obs, device)
        modulator = torch.tensor(
            [[float(np.clip(prev_reward, -1.0, 1.0))]],
            dtype=torch.float32,
            device=device,
        )
        with torch.no_grad():
            action, _log_prob, _value, next_hidden, _mu, _drive = brain.act(
                obs_t, hidden, modulator, deterministic=deterministic
            )

        action_np = action.squeeze(0).cpu().numpy()
        obs, reward, terminated, truncated, info = env.step(action_np)

        total_reward += reward
        steps += 1
        prev_reward = reward
        hidden = next_hidden

        distances.append(float(info.get("distance", 0.0)))
        speed = float(np.linalg.norm(obs["proprioception"][:3]))
        speeds.append(speed)
        if info.get("reached_target", False):
            reached += 1

        if render:
            # ограничиваем частоту вывода, чтобы не тормозить симуляцию
            time.sleep(0.005)

        if terminated or truncated:
            break

    return {
        "reward": total_reward,
        "steps": steps,
        "targets_reached": reached,
        "mean_distance": float(np.mean(distances)) if distances else 0.0,
        "final_distance": distances[-1] if distances else 0.0,
        "mean_speed": float(np.mean(speeds)) if speeds else 0.0,
        "max_speed": float(np.max(speeds)) if speeds else 0.0,
        "terminated": bool(terminated),
    }


def main(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    brain = load_brain(args.checkpoint, device)
    render_mode = None if args.headless else "human"
    env = DrosophilaFlyEnv(render_mode=render_mode, seed=args.seed)

    print(
        f"[eval] чекпоинт: {args.checkpoint}\n"
        f"[eval] режим: {'без окна' if args.headless else 'PyBullet GUI'} | "
        f"эпизодов: {args.episodes} | "
        f"действие: {'детерминированное' if args.deterministic else 'стохастическое'}"
    )

    results: List[Dict[str, float]] = []
    try:
        for ep in range(args.episodes):
            stats = run_episode(
                env,
                brain,
                device,
                deterministic=args.deterministic,
                max_steps=args.max_steps,
                render=not args.headless,
            )
            results.append(stats)
            print(
                f"  эпизод {ep + 1:>2}/{args.episodes}: "
                f"reward={stats['reward']:8.2f} "
                f"шагов={stats['steps']:>3} "
                f"целей={stats['targets_reached']} "
                f"ср.дист={stats['mean_distance']:.2f} "
                f"фин.дист={stats['final_distance']:.2f} "
                f"ср.скорость={stats['mean_speed']:.2f} м/с "
                f"{'СТОЛКНОВЕНИЕ' if stats['terminated'] else 'таймаут'}"
            )
    finally:
        env.close()

    if results:
        print("\n[eval] сводка:")
        print(
            f"  средний reward      : {np.mean([r['reward'] for r in results]):.2f}\n"
            f"  средняя длина      : {np.mean([r['steps'] for r in results]):.1f} шагов\n"
            f"  целей достигнуто    : {int(np.sum([r['targets_reached'] for r in results]))}\n"
            f"  средняя дистанция  : {np.mean([r['mean_distance'] for r in results]):.2f} м\n"
            f"  средняя скорость   : {np.mean([r['mean_speed'] for r in results]):.2f} м/с\n"
            f"  коллизий            : {int(np.sum([r['terminated'] for r in results]))}"
            f" / {len(results)}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Просмотр полёта Drosophila-RL")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_fly.pt")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--deterministic", action="store_true",
                        help="использовать mu вместо сэмплирования")
    parser.add_argument("--headless", action="store_true",
                        help="без окна PyBullet")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", type=str, default="cpu")
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
