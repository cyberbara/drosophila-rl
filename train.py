"""
train.py — обучение Drosophila-RL алгоритмом PPO (Proximal Policy Optimization).

Реализация полностью самодостаточная: только PyTorch + NumPy, без сторонних
RL-библиотек (stable-baselines и т.п.).

Ключевые моменты:

* **Скрытое состояние GRU.** Траектория разбивается на последовательности длиной
  не более `seq_len`; границы эпизодов всегда являются границами последовательностей.
  При обновлении каждая последовательность прогоняется заново, начиная со
  сохранённого hidden-состояния на её начале (truncated BPTT). Скрытое состояние
  обнуляется при переходе к новому эпизоду.

* **Пластичность Хебба.** Hebbian-веса — буферы: они обновляются в forward()
  по правилу ΔW = η·(post ⊗ pre)·modulator без градиентов и сбрасываются при
  `done=True`. Чтобы пересчёт лог-вероятностей в фазе обновления был точным,
  «драйв» памяти, посчитанный при сборе траектории, сохраняется на каждом шаге
  и подаётся в сеть явно (`forward_with_memory`).

* **Модулятор Хебба.** `modulator` — награда/штраф с предыдущего шага, обрезанный
  в [-1, 1]: именно он управляет величиной прироста ассоциативной памяти.

Запуск:
    python train.py --total-steps 200000
    python train.py --total-steps 5000            # быстрый тест без GUI
    python train.py --total-steps 50000 --render-mode human   # с окном PyBullet
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from env.fly_env import DrosophilaFlyEnv
from model.drosophila_brain import DrosophilaBrain


# --------------------------------------------------------------------------- #
#  Буфер траектории
# --------------------------------------------------------------------------- #


class RolloutBuffer:
    """Хранит один rollout (n_steps переходов) со всей нужной обвязкой."""

    def __init__(self, n_steps: int, obs_shapes: Dict[str, Tuple[int, ...]],
                 n_actions: int, hidden_dim: int, n_kenyon: int) -> None:
        self.n_steps = n_steps
        self.n_actions = n_actions
        self.hidden_dim = hidden_dim
        self.n_kenyon = n_kenyon

        self.obs: Dict[str, np.ndarray] = {
            k: np.zeros((n_steps, *shape), dtype=np.float32)
            for k, shape in obs_shapes.items()
        }
        self.actions = np.zeros((n_steps, n_actions), dtype=np.float32)
        self.log_probs = np.zeros(n_steps, dtype=np.float32)
        self.values = np.zeros(n_steps, dtype=np.float32)
        self.rewards = np.zeros(n_steps, dtype=np.float32)
        self.terminated = np.zeros(n_steps, dtype=np.float32)
        self.truncated = np.zeros(n_steps, dtype=np.float32)
        # значение финального состояния эпизода (для бутстрапа при truncated)
        self.boot_values = np.zeros(n_steps, dtype=np.float32)
        # hidden-состояние ДО обработки шага (нужно для восстановления RNN)
        self.hidden_states = np.zeros((n_steps, hidden_dim), dtype=np.float32)
        # «драйв» гемисферической памяти на каждом шаге
        self.drives = np.zeros((n_steps, n_kenyon), dtype=np.float32)
        # значение последнего состояния rollout (для бутстрапа GAE)
        self.last_value = 0.0
        self.ptr = 0

    def reset(self) -> None:
        self.ptr = 0
        self.last_value = 0.0

    def add(
        self,
        obs: Dict[str, np.ndarray],
        action: np.ndarray,
        log_prob: float,
        value: float,
        reward: float,
        terminated: bool,
        truncated: bool,
        boot_value: float,
        hidden_state: np.ndarray,
        drive: np.ndarray,
    ) -> None:
        i = self.ptr
        for k in self.obs:
            self.obs[k][i] = obs[k]
        self.actions[i] = action
        self.log_probs[i] = log_prob
        self.values[i] = value
        self.rewards[i] = reward
        self.terminated[i] = float(terminated)
        self.truncated[i] = float(truncated)
        self.boot_values[i] = boot_value
        self.hidden_states[i] = hidden_state
        self.drives[i] = drive
        self.ptr += 1

    # ------------------------------------------------------------------ #

    def compute_gae(
        self, gamma: float, gae_lambda: float, last_value: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generalized Advantage Estimation с корректным учётом done/truncated."""
        n = self.ptr  # фактически собранное число шагов
        advantages = np.zeros(self.n_steps, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(n)):
            if t == n - 1:
                next_value = last_value
            elif self.truncated[t]:
                # эпизод обрезан по лимиту времени: бутстрапим истинным
                # значением финального состояния, а не состоянием нового эпизода
                next_value = self.boot_values[t]
            else:
                next_value = self.values[t + 1]
            # terminated -> бутстрапа нет; truncated -> бутстрап есть
            non_terminal = 1.0 - self.terminated[t]
            delta = self.rewards[t] + gamma * next_value * non_terminal - self.values[t]
            last_gae = delta + gamma * gae_lambda * non_terminal * last_gae
            advantages[t] = last_gae
        returns = advantages + self.values
        return advantages, returns

    def build_sequences(self, seq_len: int) -> List[Tuple[int, int]]:
        """Границы последовательностей: не пересекаем границы эпизодов."""
        n = self.ptr
        sequences: List[Tuple[int, int]] = []
        start = 0
        for t in range(n):
            episode_end = bool(self.terminated[t] or self.truncated[t])
            if episode_end or (t - start + 1) >= seq_len:
                sequences.append((start, t + 1))
                start = t + 1
        if start < n:
            sequences.append((start, n))
        return sequences


# --------------------------------------------------------------------------- #
#  PPO
# --------------------------------------------------------------------------- #


class PPOTrainer:
    """PPO с truncated BPTT по последовательностям и клиппингом по KL."""

    def __init__(
        self,
        brain: DrosophilaBrain,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        clip_coef: float = 0.2,
        value_clip: float = 0.2,
        entropy_coef: float = 0.005,
        value_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        epochs: int = 4,
        minibatches: int = 4,
        target_kl: float = 0.03,
    ) -> None:
        self.brain = brain
        self.optimizer = optimizer
        self.device = device
        self.clip_coef = clip_coef
        self.value_clip = value_clip
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.epochs = epochs
        self.minibatches = minibatches
        self.target_kl = target_kl
        self.base_lr = optimizer.param_groups[0]["lr"]

    # ------------------------------------------------------------------ #

    def update(self, buffer: RolloutBuffer, sequences: List[Tuple[int, int]],
               advantages: np.ndarray, returns: np.ndarray) -> Dict[str, float]:
        self.brain.train()
        total_stats: Dict[str, float] = {}

        # Нормализация преимуществ по всему rollout
        adv_np = advantages.astype(np.float32)
        adv_np = (adv_np - adv_np.mean()) / (adv_np.std() + 1e-8)
        ret_np = returns.astype(np.float32)

        rng = np.random.default_rng()
        for _ in range(self.epochs):
            order = rng.permutation(len(sequences))
            chunks = np.array_split(order, self.minibatches)

            for chunk in chunks:
                if len(chunk) == 0:
                    continue
                stats = self._minibatch_step(
                    buffer, sequences, chunk, adv_np, ret_np
                )
                for k, v in stats.items():
                    total_stats[k] = total_stats.get(k, 0.0) + v

        n_updates = max(self.epochs * self.minibatches, 1)
        return {k: v / n_updates for k, v in total_stats.items()}

    # ------------------------------------------------------------------ #

    def _minibatch_step(
        self,
        buffer: RolloutBuffer,
        sequences: List[Tuple[int, int]],
        chunk: np.ndarray,
        adv_np: np.ndarray,
        ret_np: np.ndarray,
    ) -> Dict[str, float]:
        """Один шаг оптимизации по набору последовательностей (truncated BPTT)."""
        self.optimizer.zero_grad(set_to_none=True)

        # Группируем последовательности по длине, чтобы батчить их вместе
        by_len: Dict[int, List[Tuple[int, int]]] = {}
        for si in chunk:
            s, e = sequences[int(si)]
            by_len.setdefault(e - s, []).append((s, e))

        agg = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "approx_kl": 0.0,
            "ratio": 0.0,
        }
        n_elements = 0
        approx_kl = 0.0
        clip_frac = 0.0

        for length, group in by_len.items():
            B = len(group)
            # (B, L, ...) наблюдения
            obs_t: Dict[str, torch.Tensor] = {}
            for key in buffer.obs:
                arr = np.stack(
                    [buffer.obs[key][s : s + length] for s, _ in group], axis=0
                )
                obs_t[key] = torch.as_tensor(
                    arr, dtype=torch.float32, device=self.device
                )

            def stack_to_tensor(arrays: List[np.ndarray]) -> torch.Tensor:
                return torch.as_tensor(
                    np.stack(arrays, axis=0),
                    dtype=torch.float32,
                    device=self.device,
                )

            actions = stack_to_tensor([buffer.actions[s : s + length] for s, _ in group])
            old_log_probs = stack_to_tensor([buffer.log_probs[s : s + length] for s, _ in group])
            old_values = stack_to_tensor([buffer.values[s : s + length] for s, _ in group])
            drives = stack_to_tensor([buffer.drives[s : s + length] for s, _ in group])
            adv = stack_to_tensor([adv_np[s : s + length] for s, _ in group])
            ret = stack_to_tensor([ret_np[s : s + length] for s, _ in group])

            # hidden-состояние на начале последовательности
            hidden = stack_to_tensor([buffer.hidden_states[s] for s, _ in group])

            # --- прогон последовательности с сохранением градиентов ------
            mus: List[torch.Tensor] = []
            log_stds: List[torch.Tensor] = []
            values: List[torch.Tensor] = []
            h = hidden
            for t in range(length):
                step_obs = {k: v[:, t] for k, v in obs_t.items()}
                mu, log_std, value, h = self.brain.forward_with_memory(
                    step_obs, h, drives[:, t]
                )
                mus.append(mu)
                log_stds.append(log_std)
                values.append(value)

            mu = torch.stack(mus, dim=1)          # (B, L, A)
            log_std = torch.stack(log_stds, dim=1)  # (B, L, A)
            new_values = torch.stack(values, dim=1)  # (B, L)

            dist = DrosophilaBrain.distribution(mu, log_std)
            new_log_probs = dist.log_prob(actions).sum(-1)
            entropy = dist.entropy().sum(-1)

            log_ratio = new_log_probs - old_log_probs
            ratio = log_ratio.exp()

            with torch.no_grad():
                # Оценка KL(p_old || p_new) = E_old[log r - (r - 1)].
                # ВАЖНО: именно такой знак — оценка положительна и совпадает
                # с эталонным KL; обратный знак даёт отрицательные значения
                # и ломает адаптивное снижение lr по порогу target_kl.
                log_approx_kl = ((ratio - 1.0) - log_ratio).mean()
                approx_kl = float(log_approx_kl)
                clip_frac = float(((ratio - 1.0).abs() > self.clip_coef).float().mean())

            surrogate1 = ratio * adv
            surrogate2 = torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef) * adv
            policy_loss = -torch.min(surrogate1, surrogate2).mean()

            # клиппированный value-loss
            v_unclipped = (new_values - ret) ** 2
            v_clipped = old_values + torch.clamp(
                new_values - old_values, -self.value_clip, self.value_clip
            )
            v_clipped_loss = (v_clipped - ret) ** 2
            value_loss = 0.5 * torch.max(v_unclipped, v_clipped_loss).mean()

            entropy_mean = entropy.mean()

            loss = (
                policy_loss
                + self.value_coef * value_loss
                - self.entropy_coef * entropy_mean
            )
            loss.backward()

            weight = B * length
            agg["policy_loss"] += float(policy_loss.detach()) * weight
            agg["value_loss"] += float(value_loss.detach()) * weight
            agg["entropy"] += float(entropy_mean.detach()) * weight
            agg["approx_kl"] += approx_kl * weight
            agg["ratio"] += float(ratio.detach().mean()) * weight
            n_elements += weight

        # адаптивное снижение lr приtoo большом KL (как в Stable-Baselines3)
        if approx_kl > self.target_kl:
            for group in self.optimizer.param_groups:
                group["lr"] = max(group["lr"] * 0.5, self.base_lr * 0.1)

        grad_norm = float(
            nn.utils.clip_grad_norm_(self.brain.parameters(), self.max_grad_norm)
        )
        self.optimizer.step()

        denom = max(n_elements, 1)
        stats = {k: v / denom for k, v in agg.items()}
        stats["clip_frac"] = clip_frac
        stats["grad_norm"] = grad_norm
        return stats


# --------------------------------------------------------------------------- #
#  Обучение
# --------------------------------------------------------------------------- #


def obs_to_torch(obs: Dict[str, np.ndarray], device: torch.device) -> Dict[str, torch.Tensor]:
    return {
        k: torch.as_tensor(v, dtype=torch.float32, device=device).unsqueeze(0)
        for k, v in obs.items()
    }


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    env = DrosophilaFlyEnv(
        render_mode=None if args.render_mode == "none" else args.render_mode,
        seed=args.seed,
    )
    brain = DrosophilaBrain(
        hidden_dim=args.hidden_dim,
        n_kenyon=args.n_kenyon,
        top_k=args.top_k,
        eta=args.hebb_eta,
    ).to(device)
    optimizer = torch.optim.Adam(brain.parameters(), lr=args.lr, eps=1e-5)
    trainer = PPOTrainer(
        brain=brain,
        optimizer=optimizer,
        device=device,
        clip_coef=args.clip_coef,
        entropy_coef=args.entropy_coef,
        value_coef=args.value_coef,
        max_grad_norm=args.max_grad_norm,
        epochs=args.epochs,
        minibatches=args.minibatches,
    )

    obs_shapes = {k: v.shape for k, v in env.observation_space.spaces.items()}
    buffer = RolloutBuffer(
        n_steps=args.n_steps,
        obs_shapes=obs_shapes,
        n_actions=env.action_space.shape[0],
        hidden_dim=args.hidden_dim,
        n_kenyon=args.n_kenyon,
    )

    os.makedirs(os.path.join(args.out_dir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "logs"), exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, "checkpoints", "best_fly.pt")
    log_path = os.path.join(args.out_dir, "logs", "train_log.jsonl")

    obs, _ = env.reset(seed=args.seed)
    hidden = brain.initial_hidden(1, device=device)
    prev_reward = 0.0

    # Продолжение обучения с чекпоинта: подхватываем веса сети и состояние
    # оптимизатора. best_return переносим, иначе новое обучение с нуля
    # затёрло бы лучший результат предыдущего прогона.
    resume_best: Optional[float] = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        brain.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        brain.reset_episode()
        resume_best = float(ckpt.get("best_return", -float("inf")))
        print(f"[train] продолжение с {args.resume} (best_return={resume_best})")

    ep_returns: List[float] = []
    ep_lengths: List[int] = []
    cur_return = 0.0
    cur_len = 0
    total_steps = 0
    best_return = resume_best if resume_best is not None else -float("inf")
    update = 0
    t_start = time.time()
    log_file = open(log_path, "a", encoding="utf-8")

    print(
        f"[train] device={device} steps={args.total_steps} "
        f"n_steps={args.n_steps} hidden={args.hidden_dim} seed={args.seed}"
    )

    try:
        while total_steps < args.total_steps:
            buffer.reset()
            ep_reached = 0
            hebb_norm_start = brain.mushroom_bodies.memory_norm()

            # ---------------- сбор траектории ----------------
            for _ in range(args.n_steps):
                obs_t = obs_to_torch(obs, device)
                modulator = torch.tensor(
                    [[float(np.clip(prev_reward, -1.0, 1.0))]],
                    dtype=torch.float32,
                    device=device,
                )
                with torch.no_grad():
                    action, log_prob, value, next_hidden, _mu, drive = brain.act(
                        obs_t, hidden, modulator
                    )
                action_np = action.squeeze(0).cpu().numpy()
                log_prob_v = float(log_prob.item())
                value_v = float(value.item())
                drive_np = drive.squeeze(0).cpu().numpy()
                hidden_in = hidden.squeeze(0).cpu().numpy().copy()

                next_obs, reward, terminated, truncated, info = env.step(action_np)

                # Цель засчитывается в шаге касания, а эпизод обычно длится
                # сотни шагов. Считать достижения можно только здесь — в
                # последнем шаге эпизода info["reached_target"] уже не несёт
                # факт касания (цель телепортировалась), поэтому счётчик
                # накапливается по всем шагам, а не в момент завершения.
                if info.get("reached_target", False):
                    ep_reached += 1

                # Для truncated-шага нужен истинный бутстрап по финальному состоянию
                boot_value = 0.0
                if truncated and not terminated:
                    with torch.no_grad():
                        next_obs_t = obs_to_torch(next_obs, device)
                        boot_value = float(
                            brain.value_estimate(next_obs_t, next_hidden).item()
                        )

                buffer.add(
                    obs, action_np, log_prob_v, value_v, reward,
                    terminated, truncated, boot_value, hidden_in, drive_np,
                )

                total_steps += 1
                cur_return += reward
                cur_len += 1
                prev_reward = reward
                hidden = next_hidden

                if terminated or truncated:
                    ep_returns.append(cur_return)
                    ep_lengths.append(cur_len)
                    cur_return = 0.0
                    cur_len = 0
                    # --- новая серия: сброс hidden и хеббовской памяти ---
                    hidden = brain.initial_hidden(1, device=device)
                    brain.reset_episode()
                    prev_reward = 0.0
                    obs, _ = env.reset()
                else:
                    obs = next_obs

                if total_steps >= args.total_steps:
                    break

            # ---------------- bootstrap значения ----------------
            with torch.no_grad():
                obs_t = obs_to_torch(obs, device)
                modulator = torch.tensor(
                    [[float(np.clip(prev_reward, -1.0, 1.0))]],
                    dtype=torch.float32,
                    device=device,
                )
                last_value = float(
                    brain.value_estimate(obs_t, hidden).item()
                )
            buffer.last_value = last_value

            # ---------------- GAE и обновление ----------------
            advantages, returns = buffer.compute_gae(
                args.gamma, args.gae_lambda, buffer.last_value
            )
            sequences = buffer.build_sequences(args.seq_len)
            stats = trainer.update(buffer, sequences, advantages, returns)

            update += 1
            hebb_norm_end = brain.mushroom_bodies.memory_norm()
            mean_return = float(np.mean(ep_returns[-20:])) if ep_returns else 0.0
            mean_len = float(np.mean(ep_lengths[-20:])) if ep_lengths else 0.0

            if ep_returns and mean_return > best_return:
                best_return = mean_return
                torch.save(
                    {
                        "model_state_dict": brain.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "hidden_dim": args.hidden_dim,
                        "n_kenyon": args.n_kenyon,
                        "top_k": args.top_k,
                        "hebb_eta": args.hebb_eta,
                        "total_steps": total_steps,
                        "best_return": best_return,
                        "args": vars(args),
                    },
                    ckpt_path,
                )

            record = {
                "update": update,
                "total_steps": total_steps,
                "mean_return_20": mean_return,
                "mean_len_20": mean_len,
                "episodes": len(ep_returns),
                "targets_reached": ep_reached,
                "hebb_norm": hebb_norm_end,
                "hebb_delta": hebb_norm_end - hebb_norm_start,
                "elapsed_s": round(time.time() - t_start, 1),
                **{k: round(float(v), 5) for k, v in stats.items()},
            }
            log_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            log_file.flush()

            print(
                f"[{total_steps:>7}/{args.total_steps}] upd={update} "
                f"ret={mean_return:7.2f} len={mean_len:5.1f} "
                f"ploss={stats.get('policy_loss', 0):+.4f} "
                f"vloss={stats.get('value_loss', 0):.4f} "
                f"ent={stats.get('entropy', 0):+.3f} "
                f"kl={stats.get('approx_kl', 0):.5f} "
                f"gn={stats.get('grad_norm', 0):.3f} "
                f"hebb={hebb_norm_end:.3f} "
                f"({record['elapsed_s']:.0f}s)"
            )

            if args.log_interval and update % args.log_interval == 0:
                print(
                    f"    episodes={len(ep_returns)} "
                    f"targets_reached_last_update={ep_reached} "
                    f"best_return={best_return:.2f}"
                )
    finally:
        log_file.close()
        env.close()

    print(
        f"[train] готово: {total_steps} шагов, {len(ep_returns)} эпизодов, "
        f"best_return={best_return:.2f}, чекпоинт: {ckpt_path}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Обучение Drosophila-RL (PPO)")
    parser.add_argument("--total-steps", type=int, default=200_000)
    parser.add_argument("--n-steps", type=int, default=1024,
                        help="длина rollout между обновлениями")
    parser.add_argument("--seq-len", type=int, default=32,
                        help="макс. длина последовательности для truncated BPTT")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--n-kenyon", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--hebb-eta", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--entropy-coef", type=float, default=0.001)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatches", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--render-mode", type=str, default="none",
                        choices=["none", "human"])
    parser.add_argument("--out-dir", type=str, default=".")
    parser.add_argument("--resume", type=str, default="",
                        help="путь к чекпоинту: продолжить обучение с него "
                             "(веса сети и оптимизатора)")
    parser.add_argument("--log-interval", type=int, default=10)
    return parser


if __name__ == "__main__":
    train(build_parser().parse_args())
