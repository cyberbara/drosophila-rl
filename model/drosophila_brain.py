"""
DrosophilaBrain — гибридная архитектура мозга дрозофилы (CNN + Хебб + GRU).

Три отдела:

1. **Optic Lobe (зрительная доля)** — CNN по стереопотоку (2, 16, 16).
   Выделяет контуры препятствий и оценку движения.

2. **Mushroom Bodies (грибовидные тела)** — ассоциативная память Кеньона.
   Вход — обоняние. 128 нейронов Кеньона, разреженная активация (Top-K).
   Пластичность по Хеббу реализована **прямо в forward()** и без градиентов:

       ΔW = η · (pre ⊗ post) · modulator

   где `pre` — вход (обоняние), `post` — активность нейронов Кеньона,
   `modulator` — сигнал награды/штрафа с предыдущего шага.
   Матрица `hebb_weights` живёт как состояние эпизода и сбрасывается при `done`.

   Разделение ролей (важно для корректности PPO):
     * `hebb_weights` — «быстрые» веса: учатся по Хеббу в онлайне, без градиентов;
     * `input_proj` — «медленные» веса: обычная обучаемая проекция обоняния,
       по которой в PPO идёт градиент.
   Чтобы пересчёт лог-вероятностей в фазе обновления был точным, «драйв» памяти
   (`drive`), посчитанный при сборе траектории, сохраняется и подаётся явно:
   `forward_with_memory()` не трогает Hebbian-веса и даёт тот же вход в GRU.

3. **Central Complex (центральный комплекс)** — рекуррентный `nn.GRUCell`,
   объединяет выходы CNN, грибовидных тел и проприоцепцию, удерживает
   скрытое состояние между шагами, выдаёт `mu`, `log_std` (Actor) и `value` (Critic).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_STD_MIN = -5.0
LOG_STD_MAX = 0.0  # верхняя граница: std <= 1 рад/с, иначе энтропийный бонус
                   # раздувает стоимость и политика «размывается»

# Масштабы каналов латерализации. Разность концентраций на усиках
# по величине ~0.1, темп-градиент — ~1.0: без выравнивания масштабов
# сигнал азимута тонет в шуме градиента и сеть его не выделяет.
OLF_ASYM_GAIN = 8.0
OLF_LEVEL_GAIN = 3.0


class OpticLobe(nn.Module):
    """Зрительная доля: CNN по стереопотоку (2, 16, 16) -> вектор признаков."""

    def __init__(self, out_dim: int = 64) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=3, stride=2, padding=1),  # 16 -> 8
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # 8 -> 4
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),  # 4 -> 2
            nn.ReLU(),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(32 * 2 * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.Tanh(),
        )
        self.out_dim = out_dim

    def forward(self, vision: torch.Tensor) -> torch.Tensor:
        return self.head(self.conv(vision))


class MushroomBodies(nn.Module):
    """Грибовидные тела: разреженная ассоциативная память с пластичностью Хебба.

    Состояние `hebb_weights` (128 x 4) и `hebb_bias` (128) — буферы, обновляются
    в forward() без градиентов. Сбрасываются при завершении эпизода.
    """

    def __init__(
        self,
        input_dim: int = 4,
        n_kenyon: int = 128,
        top_k: int = 16,
        eta: float = 0.05,
        decay: float = 1.0,
        init_scale: float = 0.25,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.n_kenyon = n_kenyon
        self.top_k = top_k
        self.eta = eta
        self.decay = decay
        self.init_scale = init_scale

        # Ассоциативная память (обучается только по правилу Хебба).
        # Инициализация — НЕ нулевая: при нулевых весах «драйв» памяти
        # тождественно нулевой, пост-синаптическая активность равна нулю и
        # правило ΔW = η·(pre⊗post)·mod никогда не срабатывает (мёртвая
        # память). Небольшие случайные синапсы — естественная точка отсчёта
        # для ассоциативного обучения.
        self.register_buffer("hebb_weights", torch.zeros(n_kenyon, input_dim))
        self.register_buffer("hebb_bias", torch.zeros(n_kenyon))

        # Усиление обонятельного входа. Концентрации у усиков порядка
        # 0.05-0.3, тогда как зрение и проприоцепция дают величины порядка 1.
        # Без усиления обонятельный канал тонет в шуме остальных входов, и
        # сеть не выделяет разность концентраций — сигнал азимута.
        self.register_buffer("olfaction_gain", torch.tensor(5.0))

        # Скользящий baseline награды для центрирования модулятора
        # reward-modulated Hebbian learning.
        self.register_buffer("reward_baseline", torch.tensor(0.0))
        self.baseline_rate = 0.01
        # Масштаб модулятора: прибавка за достижение цели (10.0) должна
        # давать заметный вклад в Hebbian-обновление, а штраф за шаг
        # (0.005) — пренебрежимо малый. Один и тот же коэффициент для
        # обеих величин не работает: либо награда за цель тонет в шуме,
        # либо штраф за шаг перевешивает всё остальное.
        self.mod_scale = 10.0

        self._init_memory()

        # Проекция для градиентного пути (обычная обучаемая матрица)
        self.input_proj = nn.Linear(input_dim, n_kenyon)

    # ------------------------------------------------------------------ #

    def _init_memory(self) -> None:
        """Случайная инициализация синапсов гемисферической памяти."""
        with torch.no_grad():
            self.hebb_weights.normal_(0.0, self.init_scale)
            self.hebb_bias.normal_(0.0, self.init_scale * 0.5)
            self.reward_baseline.zero_()

    def reset_memory(self) -> None:
        """Сброс ассоциативной памяти (новый эпизод).

        Память обнуляется не в нули, а переинициализируется случайными
        синапсами: иначе после сброса «драйв» памяти тождественно нулевой
        и Hebbian-обновление в новом эпизоде невозможно.
        """
        self._init_memory()

    def memory_norm(self) -> float:
        """Норма Hebbian-весов — для диагностики пластичности."""
        return float(self.hebb_weights.detach().norm())

    # ------------------------------------------------------------------ #

    def forward(
        self, olfaction: torch.Tensor, modulator: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Онлайн-шаг: чтение памяти + Hebbian-обновление.

        olfaction: (B, input_dim)
        modulator: (B,) — сигнал (награда/штраф) с предыдущего шага.

        Возвращает (memory_feat, drive):
          memory_feat — выход в центральный комплекс (128);
          drive       — «драйв» памяти (128), сохраняется при сборе траектории,
                        чтобы в фазе обновления PPO пересчёт был точным.
        """
        olfaction = olfaction * self.olfaction_gain
        # Снимок памяти для дифференцируемого пути: in-place правка буферов ниже
        # не должна ломать граф вычислений (иначе autograd ругается).
        w = self.hebb_weights.detach().clone()
        b = self.hebb_bias.detach().clone()

        drive = F.linear(olfaction, w, b)
        # Пост-синаптическая активность памяти (не зависит от медленных весов,
        # поэтому траектория Hebbian-обновления воспроизводима).
        post = self._sparsify(torch.relu(drive))

        # Выход в центральный комплекс: разреженная активность Кеньонов +
        # плотная градиентная ветвь. Разреживание (Top-K) применяется ТОЛЬКО
        # к кеноновской ветви: иначе оно обнуляет почти весь градиент по
        # обучаемой проекции обоняния и сеть почти не учится.
        memory_feat = post + torch.relu(self.input_proj(olfaction))

        # --- Hebbian plasticity, без градиентов --------------------------
        # Модулятор центрируется по скользящему среднему награды:
        #   M = r − E[r]
        # Это классическая схема reward-modulated Hebbian learning: ассоциация
        # усиливается, когда результат ЛУЧШЕ среднего, и ослабевает, когда
        # хуже. Без центрирования модулятор почти всегда отрицателен (штраф
        # за каждый шаг, за пол, за стену), и правило Хебба превращается в
        # анти-Хебба: нормы hebb-весов падали с 5.6 до 2.1 за эпизод, то
        # есть память стиралась быстрее, чем decay её сохранял.
        #
        # ВАЖНО: умножение на decay=1.0 (то есть его отсутствие) сделано
        # намеренно. Пост-синаптическая активность `post` вычисляется из
        # самих hebb-весов, поэтому любое их затухание запускает
        # «смертельную спираль»: веса → 0 ⇒ drive → 0 ⇒ post → 0 ⇒
        # Hebbian-обновление прекращается ⇒ память уже не восстановится.
        # Стабильность обеспечивается clamp(-1, 1), а «забывание» —
        # отрицательной модуляцией, а не множителем decay.
        with torch.no_grad():
            pre = olfaction.detach()
            raw_mod = modulator.detach().view(-1, 1) * self.mod_scale
            # Скользящее среднее (экспоненциальное) — baseline награды
            self.reward_baseline = (
                (1.0 - self.baseline_rate) * self.reward_baseline
                + self.baseline_rate * raw_mod.mean()
            )
            mod = (raw_mod - self.reward_baseline).clamp(-1.0, 1.0).view(-1, 1, 1)
            # ΔW = η · (post ⊗ pre) · modulator
            delta = self.eta * post.unsqueeze(-1) * pre.unsqueeze(1) * mod
            # сворачиваем батч-ось: память общая для всей «серии»
            delta = delta.sum(dim=0)
            self.hebb_weights.mul_(self.decay).add_(delta)
            # смещение: Δb = η · post · modulator
            db = self.eta * (post * mod.view(-1, 1)).sum(dim=0)
            self.hebb_bias.mul_(self.decay).add_(db)
            # нормировка, чтобы веса не разрастались
            self.hebb_weights.clamp_(-1.0, 1.0)
            self.hebb_bias.clamp_(-1.0, 1.0)

        return memory_feat, drive

    def read_drive(self, olfaction: torch.Tensor) -> torch.Tensor:
        """Прочитать «драйв» памяти БЕЗ Hebbian-обновления (read-only режим)."""
        olfaction = olfaction * self.olfaction_gain
        w = self.hebb_weights.detach().clone()
        b = self.hebb_bias.detach().clone()
        return F.linear(olfaction, w, b)

    def forward_with_memory(
        self,
        olfaction: torch.Tensor,
        drive: torch.Tensor,
    ) -> torch.Tensor:
        """Пересчёт по сохранённому состоянию памяти (без Hebbian-обновления).

        olfaction: (..., input_dim), drive: (..., n_kenyon) — драйв памяти,
        зафиксированный при сборе траектории.
        """
        olfaction = olfaction * self.olfaction_gain
        memory_feat = self._sparsify(torch.relu(drive)) + torch.relu(
            self.input_proj(olfaction)
        )
        return memory_feat

    def _sparsify(self, activation: torch.Tensor) -> torch.Tensor:
        """Top-K разреживание: оставляем только K самых активных нейронов."""
        if self.top_k >= self.n_kenyon:
            return activation
        values, indices = activation.topk(self.top_k, dim=-1)
        sparse = torch.zeros_like(activation)
        sparse.scatter_(-1, indices, values)
        return sparse


class CentralComplex(nn.Module):
    """Центральный комплекс: GRU + «головы» актора и критика."""

    def __init__(
        self, input_dim: int, hidden_dim: int = 128, n_actions: int = 4
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_actions = n_actions
        self.gru = nn.GRUCell(input_dim, hidden_dim)
        self.actor_mean = nn.Linear(hidden_dim, n_actions)
        self.actor_log_std = nn.Parameter(torch.full((n_actions,), -0.8))
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(
        self, features: torch.Tensor, hidden: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self.gru(features, hidden)
        mu = self.actor_mean(hidden)
        log_std = self.actor_log_std.expand_as(mu).clamp(LOG_STD_MIN, LOG_STD_MAX)
        value = self.critic(hidden).squeeze(-1)
        return mu, log_std, value, hidden


class DrosophilaBrain(nn.Module):
    """Полная модель: Actor-Critic с гибридной био-инспирированной архитектурой.

    forward(obs, hidden, modulator) -> mu, log_std, value, hidden
    """

    def __init__(
        self,
        vision_shape: Tuple[int, int, int] = (2, 16, 16),
        olfaction_dim: int = 4,
        proprio_dim: int = 9,
        n_actions: int = 4,
        hidden_dim: int = 128,
        optic_dim: int = 64,
        n_kenyon: int = 128,
        top_k: int = 16,
        eta: float = 0.05,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_actions = n_actions
        self.olfaction_dim = olfaction_dim
        self.n_kenyon = n_kenyon

        self.optic_lobe = OpticLobe(out_dim=optic_dim)
        self.mushroom_bodies = MushroomBodies(
            input_dim=olfaction_dim, n_kenyon=n_kenyon, top_k=top_k, eta=eta
        )
        # Латерализация обоняния: разность концентраций на усиках — это
        # азимут на источник, и сумма — общий уровень (близость). Биологически
        # это работа антеннальной лобусы: сравнение сигналов двух усиков
        # до подачи в грибовидные тела. Математически сеть получает готовую
        # разность вместо того, чтобы выводить её из двух отдельных входов.
        #
        # Каналы масштабируются по отдельности: разность концентраций —
        # величина порядка 0.1, а темп-градиент — порядка 1.0. Без
        # масштабирования сигнал азимута тонет в шуме градиента, и сеть
        # не выделяет его из входа.
        self.lateralization = nn.Sequential(
            nn.Linear(3, 16), nn.LayerNorm(16), nn.Tanh()
        )
        self.proprio_proj = nn.Sequential(
            nn.Linear(proprio_dim, 32), nn.LayerNorm(32), nn.Tanh()
        )
        self.central_complex = CentralComplex(
            input_dim=optic_dim + n_kenyon + 32 + 16,
            hidden_dim=hidden_dim,
            n_actions=n_actions,
        )

    # ------------------------------------------------------------------ #

    def initial_hidden(
        self, batch_size: int = 1, device: Optional[torch.device] = None
    ) -> torch.Tensor:
        return torch.zeros(batch_size, self.hidden_dim, device=device)

    def reset_episode(self) -> None:
        """Сброс хеббовской памяти при завершении эпизода."""
        self.mushroom_bodies.reset_memory()

    def features(
        self,
        obs: Dict[str, torch.Tensor],
        modulator: Optional[torch.Tensor] = None,
        drive: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Сборка входа центрального комплекса.

        drive=None  -> чтение «живой» памяти с Hebbian-обновлением (онлайн);
        drive!=None -> точный пересчёт по сохранённому состоянию (обучение).
        """
        olf = obs["olfaction"]
        if drive is None:
            if modulator is None:
                modulator = torch.zeros(
                    obs["olfaction"].shape[0], device=obs["olfaction"].device
                )
            memory_feat, _ = self.mushroom_bodies(olf, modulator)
        else:
            memory_feat = self.mushroom_bodies.forward_with_memory(olf, drive)

        return self._assemble_features(
            obs,
            memory_feat=memory_feat,
        )

    def forward(
        self,
        obs: Dict[str, torch.Tensor],
        hidden: torch.Tensor,
        modulator: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.features(obs, modulator=modulator)
        return self.central_complex(features, hidden)

    def forward_with_memory(
        self,
        obs: Dict[str, torch.Tensor],
        hidden: torch.Tensor,
        drive: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Пересчёт с явно заданным состоянием ассоциативной памяти."""
        features = self.features(obs, drive=drive)
        return self.central_complex(features, hidden)

    def value_estimate(
        self, obs: Dict[str, torch.Tensor], hidden: torch.Tensor
    ) -> torch.Tensor:
        """Оценка состояния без изменения Hebbian-памяти (для бутстрапа GAE)."""
        drive = self.mushroom_bodies.read_drive(obs["olfaction"])
        _, _, value, _ = self.forward_with_memory(obs, hidden, drive)
        return value

    # ------------------------------------------------------------------ #
    #  Утилиты для обучения
    # ------------------------------------------------------------------ #

    @staticmethod
    def distribution(
        mu: torch.Tensor, log_std: torch.Tensor
    ) -> torch.distributions.Normal:
        return torch.distributions.Normal(mu, log_std.exp())

    @staticmethod
    def evaluate_actions(
        mu: torch.Tensor,
        log_std: torch.Tensor,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Возвращает (log_prob, entropy) для действий."""
        dist = DrosophilaBrain.distribution(mu, log_std)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy

    def act(
        self,
        obs: Dict[str, torch.Tensor],
        hidden: torch.Tensor,
        modulator: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        """
        Сэмплирование действия с возвратом скрытого состояния и драйва памяти.

        Returns: action, log_prob, value, hidden, mu, drive
        """
        # ВАЖНО: сбор признаков обязан идти ТЕМ ЖЕ кодом, что и пересчёт
        # в PPO (features() -> forward_with_memory). Иначе сеть получает на
        # обучении другой вход, чем на сборе траектории, и отношение
        # вероятностей ratio != 1 даже при неизменённых весах.
        # Поэтому латерализация и сборка признаков вынесены в общий
        # метод _assemble_features().
        memory_feat, drive = self.mushroom_bodies(obs["olfaction"], modulator)
        features = self._assemble_features(
            obs,
            memory_feat=memory_feat,
        )
        mu, log_std, value, hidden = self.central_complex(features, hidden)

        if deterministic:
            action = mu
        else:
            action = DrosophilaBrain.distribution(mu, log_std).sample()
        log_prob, _ = DrosophilaBrain.evaluate_actions(mu, log_std, action)
        return action, log_prob, value, hidden, mu, drive

    def _assemble_features(
        self,
        obs: Dict[str, torch.Tensor],
        memory_feat: torch.Tensor,
    ) -> torch.Tensor:
        """Единая сборка признаков центрального комплекса.

        Используется и при сборе траектории (act), и при пересчёте
        (features) — чтобы вход сети был идентичен в обоих случаях.
        """
        vision_feat = self.optic_lobe(obs["vision"])
        proprio_feat = self.proprio_proj(obs["proprioception"])
        olf = obs["olfaction"]

        # Латерализация: (c_left - c_right, c_left + c_right, градиент).
        # Разность кодирует азимут на источник, сумма — близость к нему.
        # Каналы приводятся к сопоставимому масштабу: разность концентраций
        # по величине ~0.1, темп-градиент — ~1.0, и без выравнивания
        # масштабов сигнал азимута тонет в шуме градиента.
        c_left = olf[..., 0:1]
        c_right = olf[..., 1:2]
        lat_feat = self.lateralization(
            torch.cat(
                [
                    (c_left - c_right) * OLF_ASYM_GAIN,
                    (c_left + c_right) * OLF_LEVEL_GAIN,
                    olf[..., 2:3],
                ],
                dim=-1,
            )
        )
        return torch.cat([vision_feat, memory_feat, proprio_feat, lat_feat], dim=-1)
