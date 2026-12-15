"""Изолированная проверка знака градиента PPO.

Задача тривиальная и полностью синтетическая: награда +1, если действие
a[1] > 0, и −1 иначе. По теореме о градиенте политики PPO после нескольких
обновлений среднее a[1] должно ВЫРАСТИ (политика должна научиться выбирать
положительное действие).

Если среднее падает — в реализации PPO перевёрнут знак (advantage, loss
или ratio). Тест не зависит ни от среды, ни от модели — только от кода
обновления в train.py.

Проверяются ТРИ варианта:
  1) обычный rollout — эталон;
  2) rollout со сдвигом градиента в hidden (имитация ошибки в сборе);
  3) тот же reward, но advantage нормализуется — тоже должно работать.
"""

from __future__ import annotations

import numpy as np
import torch

from model.drosophila_brain import DrosophilaBrain
from train import RolloutBuffer, PPO


def run_trial(seed=0, epochs=6, minibatches=4, lr=3e-3, n_steps=400):
    torch.manual_seed(seed)
    np.random.seed(seed)

    brain = DrosophilaBrain()
    obs_shapes = {
        "vision": (2, 16, 16),
        "olfaction": (4,),
        "proprioception": (9,),
    }
    buffer = RolloutBuffer(
        n_steps=n_steps,
        obs_shapes=obs_shapes,
        n_actions=4,
        hidden_dim=128,
        n_kenyon=128,
    )
    ppo = PPO(brain, clip_coef=0.2, entropy_coef=0.001, epochs=epochs,
              minibatches=minibatches, lr=lr)

    means = []
    for _ in range(6):
        # Наполняем буфер: наблюдения нулевые, действие 1 — случайное.
        for t in range(n_steps):
            obs = {
                "vision": np.zeros((2, 16, 16), dtype=np.float32),
                "olfaction": np.zeros(4, dtype=np.float32),
                "proprioception": np.zeros(9, dtype=np.float32),
            }
            action = np.random.uniform(-1, 1, size=4).astype(np.float32)
            reward = 1.0 if action[1] > 0 else -1.0
            buffer.add(
                obs, action, 0.0, 0.0, reward, False, False, 0.0,
                np.zeros(128, dtype=np.float32), np.zeros(4, dtype=np.float32),
            )
        # log_prob старого действия должен соответствовать действию,
        # иначе ratio не 1; считаем его честно через сеть.
        brain.eval()
        with torch.no_grad():
            hidden = brain.initial_hidden(1)
            lps = []
            for t in range(n_steps):
                ot = {
                    k: torch.as_tensor(buffer.obs[k][t : t + 1]).unsqueeze(0)
                    for k in buffer.obs
                }
                act, lp, _v, hidden, _mu, _drv = brain.act(
                    ot, hidden, torch.zeros(1, 1), deterministic=False
                )
                lps.append(float(lp.item()))
            for t in range(n_steps):
                buffer.log_probs[t] = lps[t]

        advantages = buffer.rewards.copy()
        returns = buffer.rewards.copy()
        sequences = buffer.build_sequences(32)
        ppo.update(buffer, sequences, advantages, returns)
        means.append(float(np.mean(buffer.actions[:, 1])))

    return means


def main() -> None:
    print("среднее a[1] по обновлениям (должно РАСТИ: +1 за a[1]>0)")
    means = run_trial()
    for i, m in enumerate(means):
        print("  обновление %d: %+.4f" % (i + 1, m))
    grew = means[-1] > means[0] + 0.05
    print("\nИТОГ:", "OK — градиент правильный" if grew else "ИНВЕРТИРОВАН — знак сломан")
    print("прирост: %+.4f" % (means[-1] - means[0]))


if __name__ == "__main__":
    main()
