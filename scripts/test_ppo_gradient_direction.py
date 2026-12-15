"""Изолированная проверка знака градиента PPO (без среды и без PyBullet).

Задача тривиальная и полностью синтетическая: наблюдение нулевое, награда
+1, если действие a[1] > 0, и −1 иначе. По теореме о градиенте политики
PPO после нескольких обновлений среднее MU[1] должно ВЫРАСТИ: политика
должна научиться выбирать положительное действие.

Если MU[1] падает — в реализации PPO перевёрнут знак (advantage, loss
или ratio). Тест изолирует код обновления из train.py: подменяются только
окружение и наблюдения, модель и PPO — настоящие.

Модель используется с замороженной Hebbian-памятью: вход обоняния нулевой,
поэтому прибавка весов равна нулю и память не «плывёт» между сбором
траектории и пересчётом.
"""

from __future__ import annotations

import numpy as np
import torch

from model.drosophila_brain import DrosophilaBrain
from train import RolloutBuffer, PPOTrainer


def zero_obs():
    return {
        "vision": np.zeros((2, 16, 16), dtype=np.float32),
        "olfaction": np.zeros(4, dtype=np.float32),
        "proprioception": np.zeros(9, dtype=np.float32),
    }


def policy_mu1(brain, device):
    """Среднее mu[1] текущей политики на нулевом наблюдении."""
    brain.eval()
    with torch.no_grad():
        ot = {
            k: torch.as_tensor(v, dtype=torch.float32, device=device).unsqueeze(0)
            for k, v in zero_obs().items()
        }
        h = brain.initial_hidden(1, device=device)
        mu, _ls, _v, _h = brain.forward_with_memory(
            ot, h, torch.zeros(1, brain.n_kenyon, device=device)
        )
    brain.train()
    return float(mu[0, 1].item())


def main() -> None:
    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device("cpu")

    brain = DrosophilaBrain().to(device)
    optimizer = torch.optim.Adam(brain.parameters(), lr=3e-3, eps=1e-5)
    ppo = PPOTrainer(
        brain,
        optimizer,
        device,
        clip_coef=0.2,
        entropy_coef=0.001,
        value_coef=0.5,
        max_grad_norm=0.5,
        epochs=4,
        minibatches=4,
        target_kl=0.03,
    )

    n_steps = 400

    def make_buffer():
        return RolloutBuffer(
            n_steps=n_steps,
            obs_shapes={"vision": (2, 16, 16), "olfaction": (4,), "proprioception": (9,)},
            n_actions=4,
            hidden_dim=128,
            n_kenyon=128,
        )

    mus = []
    for _ in range(8):
        mus.append(policy_mu1(brain, device))
        buffer = make_buffer()

        hidden = brain.initial_hidden(1, device=device)
        for _ in range(n_steps):
            h_prev = hidden.squeeze(0).cpu().numpy().copy()
            ot = {
                k: torch.as_tensor(v, dtype=torch.float32, device=device).unsqueeze(0)
                for k, v in zero_obs().items()
            }
            with torch.no_grad():
                action, logp, value, hidden, _mu, drive = brain.act(
                    ot, hidden, torch.zeros(1, 1, device=device), deterministic=False
                )
            a = action.squeeze(0).cpu().numpy()
            reward = 1.0 if a[1] > 0 else -1.0
            buffer.add(
                zero_obs(),
                a,
                float(logp.item()),
                float(value.item()),
                reward,
                False,
                False,
                0.0,
                h_prev,
                drive.squeeze(0).cpu().numpy().copy(),
            )

        advantages = buffer.rewards.copy()
        returns = buffer.rewards.copy()
        sequences = buffer.build_sequences(32)
        ppo.update(buffer, sequences, advantages, returns)

    mus.append(policy_mu1(brain, device))

    print("mu[1] (среднее значение a[1] политики) по обновлениям:")
    for i, m in enumerate(mus):
        print("  обновление %d: %+.5f" % (i, m))
    grew = mus[-1] > mus[0] + 0.05
    print("\nприрост: %+.5f" % (mus[-1] - mus[0]))
    print("ИТОГ:", "OK — градиент правильный" if grew else "ИНВЕРТИРОВАН — знак сломан")


if __name__ == "__main__":
    main()
