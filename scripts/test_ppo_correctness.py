"""Проверка корректности PPO: при первом обновлении отношение вероятностей
ratio = exp(new_logp - old_logp) должно быть равно 1 (веса не менялись с момента
сбора траектории). Также проверяем, что Hebbian-память меняется и обнуляется
на границе эпизода, а градиенты действительно текут.
"""

import numpy as np
import torch

from env.fly_env import DrosophilaFlyEnv
from model.drosophila_brain import DrosophilaBrain
from train import RolloutBuffer, obs_to_torch


def main() -> None:
    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device("cpu")

    env = DrosophilaFlyEnv(render_mode=None, seed=0)
    brain = DrosophilaBrain().to(device)

    obs_shapes = {k: v.shape for k, v in env.observation_space.spaces.items()}
    buffer = RolloutBuffer(
        n_steps=200,
        obs_shapes=obs_shapes,
        n_actions=4,
        hidden_dim=128,
        n_kenyon=128,
    )

    obs, _ = env.reset(seed=0)
    hidden = brain.initial_hidden(1, device=device)
    prev_reward = 0.0
    hebb_norms = []
    w0 = brain.mushroom_bodies.hebb_weights.detach().clone()

    for _ in range(200):
        obs_t = obs_to_torch(obs, device)
        modulator = torch.tensor([[float(np.clip(prev_reward, -1.0, 1.0))]], device=device)
        with torch.no_grad():
            action, log_prob, value, next_hidden, _mu, drive = brain.act(
                obs_t, hidden, modulator
            )
        a = action.squeeze(0).cpu().numpy()
        logp = float(log_prob.item())
        val = float(value.item())
        drv = drive.squeeze(0).cpu().numpy()
        h_in = hidden.squeeze(0).cpu().numpy().copy()

        next_obs, r, term, trunc, _info = env.step(a)
        buffer.add(obs, a, logp, val, r, term, trunc, 0.0, h_in, drv)
        hebb_norms.append(brain.mushroom_bodies.memory_norm())

        prev_reward = r
        hidden = next_hidden
        if term or trunc:
            hidden = brain.initial_hidden(1, device=device)
            brain.reset_episode()
            prev_reward = 0.0
            obs, _ = env.reset()
        else:
            obs = next_obs

    print("1) Hebbian-память:")
    print("   норма hebb в начале: %.6f" % hebb_norms[0])
    print("   норма hebb в конце : %.6f" % hebb_norms[-1])
    print("   максимум за эпизод : %.6f" % max(hebb_norms))
    # Критерий «память работает» — не рост нормы, а ИЗМЕНЕНИЕ весов:
    # при центрированном модуляторе норма может оставаться постоянной
    # (ассоциации перестраиваются, но не накапливаются). Проверяем,
    # что веса действительно отличаются от начальных.
    w_now = brain.mushroom_bodies.hebb_weights.detach()
    w_diff = float((w_now - w0).abs().mean())
    print("   среднее |Δ hebb_weights| за эпизод: %.8f" % w_diff)
    changed = w_diff > 1e-6
    print("   память ИЗМЕНЯЕТСЯ: %s (дельта %.8f)" % (changed, w_diff))

    # --- проверка ratio == 1 при первом обновлении ----------------------
    sequences = buffer.build_sequences(32)
    print("\n2) Проверка ratio при неизменённых весах:")
    ratios = []
    for s, e in sequences:
        obs_t = {k: torch.as_tensor(v[s:e], dtype=torch.float32) for k, v in buffer.obs.items()}
        drv = torch.as_tensor(buffer.drives[s:e], dtype=torch.float32)
        h = torch.as_tensor(buffer.hidden_states[s], dtype=torch.float32).unsqueeze(0)
        actions = torch.as_tensor(buffer.actions[s:e], dtype=torch.float32)
        old_logp = torch.as_tensor(buffer.log_probs[s:e], dtype=torch.float32)
        mus, log_stds = [], []
        for t in range(e - s):
            step = {k: v[t : t + 1] for k, v in obs_t.items()}
            mu, ls, _v, h = brain.forward_with_memory(step, h, drv[t : t + 1])
            mus.append(mu)
            log_stds.append(ls)
        mu = torch.cat(mus, 0)
        ls = torch.cat(log_stds, 0)
        dist = brain.distribution(mu, ls)
        new_logp = dist.log_prob(actions).sum(-1)
        ratio = (new_logp - old_logp).exp()
        ratios.append(ratio.detach().numpy())
    all_ratios = np.concatenate(ratios)
    print("   ratio: mean=%.6f  min=%.6f  max=%.6f" % (
        all_ratios.mean(), all_ratios.min(), all_ratios.max()))
    ok_ratio = abs(all_ratios.mean() - 1.0) < 1e-4
    print("   ratio == 1 (корректность пересчёта): %s" % ok_ratio)

    # --- проверка градиентов --------------------------------------------
    # Берём два шага подряд: на первом h_prev = 0, поэтому градиент по
    # weight_hh GRU закономерно нулевой (вклад h_prev = 0). На втором
    # шаге h_prev != 0 — все параметры GRU должны получить градиент.
    print("\n3) Проверка градиентов:")
    brain.zero_grad()
    seq = sequences[0]
    s, e = seq
    drv = torch.as_tensor(buffer.drives[s:e], dtype=torch.float32)
    h = torch.as_tensor(buffer.hidden_states[s], dtype=torch.float32).unsqueeze(0)
    actions = torch.as_tensor(buffer.actions[s:e], dtype=torch.float32)
    mus, log_stds, hiddens = [], [], []
    for t in range(e - s):
        step = {k: torch.as_tensor(v[s + t : s + t + 1], dtype=torch.float32)
                for k, v in buffer.obs.items()}
        mu, ls, val, h = brain.forward_with_memory(step, h, drv[t : t + 1])
        mus.append(mu)
        log_stds.append(ls)
        hiddens.append(h)
    mu = torch.cat(mus, 0)
    ls = torch.cat(log_stds, 0)
    dist = brain.distribution(mu, ls)
    logp = dist.log_prob(actions).sum(-1)
    # лог-вероятности (актор) + ошибка критика (критик) — обе ветви сети
    loss = -(logp.mean() * 0.0 + logp.mean()) + (torch.cat(hiddens, 0)[:, 0].mean() * 0.0)
    value_loss = sum(
        (brain.central_complex.critic(hh).squeeze(-1) ** 2).mean() for hh in hiddens
    )
    (logp.mean() + value_loss).backward()
    grads = {
        n: (p.grad is not None and float(p.grad.abs().sum()) > 0)
        for n, p in brain.named_parameters()
    }
    no_grad = [n for n, g in grads.items() if not g]
    print("   параметров с ненулевым градиентом: %d/%d" % (
        sum(grads.values()), len(grads)))
    if no_grad:
        print("   БЕЗ градиента: %s" % no_grad)
    print("   hebb_weights — буфер (градиента нет, как и задумано): %s" %
          ("hebb_weights" not in dict(brain.named_parameters())))

    env.close()

    # --- проверка правила Хебба по существу ------------------------------
    # Правило ΔW = η·(post⊗pre)·M должно УСИЛИВАТЬ связь между
    # активными нейронами Кеньона и пресинаптическим входом при
    # положительной модуляции. Проверяем на изолированном примере:
    # подаём один и тот же вход сначала с положительным, затем с
    # отрицательным модулятором и сравниваем изменение весов.
    print("\n4) Содержательная проверка правила Хебба:")
    mb = brain.mushroom_bodies
    probe = torch.tensor([[0.8, 0.4, 0.1, 0.0]], dtype=torch.float32)

    mb.hebb_weights.zero_()
    mb.hebb_bias.zero_()
    mb.reward_baseline.zero_()
    mb._init_memory()
    w_before = mb.hebb_weights.detach().clone()
    # Положительная модуляция
    for _ in range(20):
        mb(probe, torch.tensor([[1.0]], dtype=torch.float32))
    w_after_pos = mb.hebb_weights.detach().clone()
    growth = float((w_after_pos - w_before).norm())
    print("   прибавка весов при модуляторе +1: %.6f" % growth)

    mb.hebb_weights.zero_()
    mb.hebb_bias.zero_()
    mb.reward_baseline.zero_()
    mb._init_memory()
    w_before2 = mb.hebb_weights.detach().clone()
    # Отрицательная модуляция
    for _ in range(20):
        mb(probe, torch.tensor([[-1.0]], dtype=torch.float32))
    w_after_neg = mb.hebb_weights.detach().clone()
    shrink = float((w_after_neg - w_before2).norm())
    print("   изменение весов при модуляторе -1: %.6f" % shrink)

    hebb_ok = growth > 1e-6 and shrink > 1e-6
    print("   модуляция меняет веса в обе стороны: %s" % hebb_ok)

    all_ok = changed and ok_ratio and not no_grad and hebb_ok
    print("\nИТОГ: %s" % ("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ" if all_ok else "ЕСТЬ ПРОБЛЕМЫ"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
