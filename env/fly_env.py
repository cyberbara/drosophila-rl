"""
DrosophilaFlyEnv — лёгкая 3D-среда для полёта дрозофилы на PyBullet.

Био-инспирированные сенсоры:
  * vision        — стереопоток с двух фасеточных глаз (2 x 16 x 16), RGB -> яркость, [0, 1];
  * olfaction     — 4 числа: концентрация запаха на левом/правом усике,
                    временной градиент запаха, индикатор опасности (падающая сфера);
  * proprioception— 9 чисел: линейная скорость (3), угловая скорость (3),
                    вектор гравитации в локальной системе координат мухи (3).

Управление (4 непрерывных значения в [-1, 1]):
    a[0] — тяга (вверх/вниз);
    a[1] — рыскание (yaw);
    a[2] — крен (roll);
    a[3] — тангаж (pitch).

Физика полёта (облегчённая, «вектор тяги»):
  * Тяга прикладывается вдоль локальной оси «вверх» тела. Её величина
    автоматически компенсирует вес при наклоне (T = m·g / cos θ), поэтому
    наклон корпуса не роняет муху, а разворачивает тягу в горизонталь —
    ровно как у настоящей дрозофилы.
  * Ориентация тела не «плавает» в физике: roll/pitch/yaw задаются
    кинематически (команды мускулов), а PyBullet-тело держит заданную
    ориентацию сервоприводом (управление скоростью вращения). Это убирает
    «переворачивание» корпуса и делает управление обучаемым, при этом
    поступательное движение, гравитация, столкновения и демпфирование
    остаются полностью физическими.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
import pybullet as p
import pybullet_data

# --------------------------------------------------------------------------- #
#  Константы мира
# --------------------------------------------------------------------------- #

ROOM_X = 4.0          # размер комнаты по X, м
ROOM_Y = 4.0          # размер комнаты по Y, м
ROOM_Z = 3.0          # высота комнаты (пол -> потолок), м
WALL_THICKNESS = 0.1  # толщина стен, м

FLY_RADIUS = 0.02     # радиус «тела» мухи (коллизия), м
FLY_VISUAL_RADIUS = 0.010  # визуальный радиус тела — меньше, чтобы камера
                          # глаза не оказалась внутри собственного тела
FLY_MASS = 0.0015     # масса мухи, кг (по-настоящему лёгкая)

GRAVITY = 9.81        # м/с²
THRUST_SPAN = 0.006   # диапазон управляемой тяги (вверх/вниз), Н
MAX_THRUST = 0.040    # предел полной тяги, Н
RATE_SCALE = 3.5      # максимальная угловая скорость от команды, рад/с
MAX_TILT = 0.45       # предел наклона корпуса, рад (~26°)
SERVO_GAIN = 30.0     # усиление сервопривода ориентации, 1/с
MAX_SPEED = 1.6       # предел линейной скорости, м/с
MAX_SPIN = 12.0       # предел угловой скорости, рад/с

# Поле запаха: концентрация C(d) = 1 / (1 + (d / ODOR_D0)^2).
# ODOR_D0 подобран так, чтобы перепад между левым и правым усиком
# уверенно читался на дистанциях 1-3 м (см. scripts/analyze_odor.py):
# без этого направляющего сигнала «запах» не даёт направления к цели.
ODOR_D0 = 0.60        # радиус «запахового пятна», м

TARGET_RADIUS = 0.12      # радиус мишени (источника запаха), м
TARGET_VISUAL_RADIUS = 0.26  # визуальный радиус: в кадре 16x16 мишень должна
                            # занимать несколько пикселей, иначе её не видно
TARGET_REACHED = 0.22     # дистанция, на которой цель считается достигнутой
TARGET_MIN_DIST = 1.0     # ближе не ставим: цель должна быть «впереди»
TARGET_MAX_DIST = 3.0     # дальше не ставим: бонус обесценивается дисконтом
# Сектор передней полусферы, в котором ставится цель (± градусы от
# текущего курса мухи). Источник всегда там, где усики различают его
# сторону: сзади разность концентраций равна нулю, и навигация по запаху
# становится невозможной в принципе.
TARGET_FRONT_ARC_DEG = 75.0
COLUMN_COUNT = 4          # количество статичных колонн
COLUMN_RADIUS = 0.18
COLUMN_HEIGHT = 2.6

THREAT_RADIUS = 0.10      # радиус падающей «мухобойки», м
THREAT_INTERVAL = 90      # через сколько шагов падает очередная угроза
THREAT_MASS = 0.05

MAX_EPISODE_STEPS = 600

# --- Коэффициенты награды -------------------------------------------------
APPROACH_COEF = 6.0    # вес награды за сокращение дистанции (за метр)
# Вес награды за совпадение КУРСА (направления носа) с направлением на
# цель. Это ОСНОВНОЙ сигнал, который учит рыскать: он единственный прямо
# штрафует за доворачивание НЕ в ту сторону. Слишком малый вес (0.005)
# топит этот сигнал в шуме члена за скорость (SPEED_COEF = 0.8): разница
# между «повернул к цели» и «повернул от цели» становится в десятки раз
# меньше шума, и PPO не находит связку «запах → рыск» — политика
# схлопывается в постоянное рыскание (наблюдалось: yaw = -0.53
# постоянно, corr(рыск, нужный рыск) = -1.000).
# Зависание при этом не становится выгодным: набранная скорость к цели
# (SPEED_COEF) на порядок больше, и она обнуляется, если муха стоит.
HEADING_COEF = 0.03
# Вес сенсомоторного подкрепления «запах → руль»: награда за рыск в ту
# сторону, где концентрация запаха выше. Это прямой сигнал за связь,
# которую PPO иначе не находит через длинную цепочку последствий.
LATERAL_COEF = 0.05
VELOCITY_COEF = 0.02   # вес награды за совпадение направления движения с курсом
# Вес награды за САМУ скорость в направлении цели (м/с). Это главный
# сигнал «лететь к цели»: без него выгодно навести нос и зависнуть.
SPEED_COEF = 0.8
# Вес награды за совпадение направления ТЯГИ с направлением на цель.
# Тяга направлена вдоль локальной оси «вверх» тела, поэтому горизонтальное
# движение муха создаёт наклоном корпуса (тангажем). Награда за курс
# (HEADING_COEF) измеряет направление НОСА, а наклон корпуса на нос не
# влияет: муха может идеально направлять нос на цель и при этом лететь
# назад. Без отдельного сигнала за направление тяги навык «наклонить
# корпус к цели» не выучивается, и скорость по цели остаётся нулевой.
THRUST_ALIGN_COEF = 0.02
STEP_PENALTY = 0.01    # расход энергии за шаг
TARGET_BONUS = 10.0    # бонус за достижение цели
FLOOR_PENALTY = 0.02   # штраф за полёт ниже 0.3 м (муха не должна падать)

VISION_SIZE = 16          # разрешение камеры (16x16 на глаз)
CAMERA_FOV = 100.0
CAMERA_NEAR = 0.01
CAMERA_FAR = 12.0

# Локальные смещения «глаз» относительно центра тела (X — вперёд, Y — влево, Z — вверх).
# Смещения вынесены за пределы тела мухи, иначе камера оказывается внутри
# собственной геометрии и видит одноцветную кашу вместо сцены.
LEFT_EYE_OFFSET = np.array([0.055, 0.030, 0.012], dtype=np.float64)
RIGHT_EYE_OFFSET = np.array([0.055, -0.030, 0.012], dtype=np.float64)
# Усики разнесены широко, как у дрозофилы, и имеют направленные лепестки
# чувствительности: источник слева «обдувает» левое усико сильнее.
# Именно эта асимметрия и даёт мухе направление к источнику запаха.
ANTENNA_OFFSETS = (np.array([0.03, 0.15, 0.0]), np.array([0.03, -0.15, 0.0]))
ANTENNA_GAIN = 1.4       # глубина направленного отклика усика
ANTENNA_BASELINE = 0.05  # «фон» отклика, чтобы лепесток не обнулялся


def _quat_to_matrix(quat: Tuple[float, float, float, float]) -> np.ndarray:
    """Кватернион PyBullet (x, y, z, w) -> матрица поворота 3x3."""
    x, y, z, w = quat
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _quat_mul(
    a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]
) -> Tuple[float, float, float, float]:
    """Произведение кватернионов (x, y, z, w)."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _quat_conj(q: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
    return (-q[0], -q[1], -q[2], q[3])


def _quat_error_vector(
    target: Tuple[float, float, float, float], current: Tuple[float, float, float, float]
) -> np.ndarray:
    """Вектор осевого угла (мировые оси), который поворачивает current в target."""
    q = _quat_mul(target, _quat_conj(current))
    x, y, z, w = q
    if w < 0.0:  # выбираем кратчайшую дугу
        x, y, z, w = -x, -y, -z, -w
    vec = np.array([x, y, z], dtype=np.float64)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-9:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * math.atan2(norm, float(np.clip(w, -1.0, 1.0)))
    return vec / norm * angle


class DrosophilaFlyEnv(gym.Env):
    """3D-среда полёта дрозофилы.

    Режимы:
        render_mode="human" — окно PyBullet GUI (p.GUI), визуальное наблюдение;
        render_mode=None     — p.DIRECT, без окна (быстрое обучение на CPU).
    """

    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(
        self,
        render_mode: Optional[str] = None,
        seed: Optional[int] = None,
        max_steps: int = MAX_EPISODE_STEPS,
    ) -> None:
        super().__init__()

        if render_mode not in (None, "human"):
            raise ValueError(f"Неподдерживаемый render_mode: {render_mode!r}")

        self.render_mode = render_mode
        self.max_steps = max_steps
        self._seed = seed

        self.observation_space = gym.spaces.Dict(
            {
                "vision": gym.spaces.Box(
                    low=0.0, high=1.0, shape=(2, VISION_SIZE, VISION_SIZE), dtype=np.float32
                ),
                "olfaction": gym.spaces.Box(low=-2.0, high=2.0, shape=(4,), dtype=np.float32),
                "proprioception": gym.spaces.Box(low=-5.0, high=5.0, shape=(9,), dtype=np.float32),
            }
        )
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)

        self.client: int = -1
        self._steps = 0
        self._prev_distance: float = 0.0
        self._prev_odor: float = 0.0
        self._threat_timer: int = 0
        self._threat_body: Optional[int] = None
        # флаг «уже получили штраф за касание колонны» (сбрасывается при отрыве)
        self._column_touched: bool = False
        # флаг «уже получили штраф за касание стены» (сбрасывается при отрыве)
        self._wall_touched: bool = False
        # предыдущие значения потенциальных функций (курс, направление скорости)
        self._prev_heading: float = 0.0
        self._prev_vel_align: float = 0.0

        # Идентификаторы тел
        self._fly_body: int = -1
        self._target_body: int = -1
        self._wall_bodies: list[int] = []
        self._column_bodies: list[int] = []

        # Кинематическая ориентация: roll, pitch, yaw (рад)
        self._attitude = np.zeros(3, dtype=np.float64)

        self._connect()

    # ------------------------------------------------------------------ #
    #  PyBullet: подключение и построение мира
    # ------------------------------------------------------------------ #

    def _connect(self) -> None:
        if self.render_mode == "human":
            self.client = p.connect(p.GUI)
        else:
            self.client = p.connect(p.DIRECT)

        p.resetSimulation(physicsClientId=self.client)
        p.setAdditionalSearchPath(
            pybullet_data.getDataPath(), physicsClientId=self.client
        )
        p.setGravity(0.0, 0.0, -GRAVITY, physicsClientId=self.client)
        p.setPhysicsEngineParameter(
            fixedTimeStep=1.0 / 120.0,
            numSubSteps=2,
            deterministicOverlappingPairs=1,
            physicsClientId=self.client,
        )

        self._build_room()
        self._build_columns()
        self._build_target()
        self._build_fly()

        if self.render_mode == "human":
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=self.client)
            p.resetDebugVisualizerCamera(
                distance=4.0,
                yaw=45.0,
                pitch=-20.0,
                target=[0.0, 0.0, 1.0],
                physicsClientId=self.client,
            )

    def _add_box(self, half_extents: Tuple[float, float, float], position: Tuple[float, float, float],
                 rgba: Tuple[float, float, float, float]) -> int:
        shape = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=half_extents,
            physicsClientId=self.client,
        )
        visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=half_extents,
            rgbaColor=rgba,
            physicsClientId=self.client,
        )
        body = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=shape,
            baseVisualShapeIndex=visual,
            basePosition=position,
            physicsClientId=self.client,
        )
        return body

    def _build_room(self) -> None:
        hx, hy, hz = ROOM_X / 2.0, ROOM_Y / 2.0, ROOM_Z / 2.0
        t = WALL_THICKNESS / 2.0

        # Пол
        self._wall_bodies.append(
            self._add_box((hx + t, hy + t, t), (0.0, 0.0, -t), (0.35, 0.32, 0.30, 1.0))
        )
        # Потолок
        self._wall_bodies.append(
            self._add_box((hx + t, hy + t, t), (0.0, 0.0, ROOM_Z + t), (0.30, 0.28, 0.30, 1.0))
        )
        # Стены X
        self._wall_bodies.append(
            self._add_box((t, hy + t, hz + t), (-hx - t, 0.0, hz), (0.32, 0.30, 0.28, 1.0))
        )
        self._wall_bodies.append(
            self._add_box((t, hy + t, hz + t), (hx + t, 0.0, hz), (0.32, 0.30, 0.28, 1.0))
        )
        # Стены Y
        self._wall_bodies.append(
            self._add_box((hx + t, t, hz + t), (0.0, -hy - t, hz), (0.28, 0.32, 0.30, 1.0))
        )
        self._wall_bodies.append(
            self._add_box((hx + t, t, hz + t), (0.0, hy + t, hz), (0.28, 0.32, 0.30, 1.0))
        )

    def _build_columns(self) -> None:
        rng = self._rng()
        for i in range(COLUMN_COUNT):
            angle = 2.0 * math.pi * i / COLUMN_COUNT + rng.uniform(-0.25, 0.25)
            radius = rng.uniform(1.0, 1.5)
            x = radius * math.cos(angle)
            y = radius * math.sin(angle)
            shape = p.createCollisionShape(
                p.GEOM_CYLINDER, radius=COLUMN_RADIUS, height=COLUMN_HEIGHT,
                physicsClientId=self.client,
            )
            visual = p.createVisualShape(
                p.GEOM_CYLINDER, radius=COLUMN_RADIUS, length=COLUMN_HEIGHT,
                rgbaColor=(0.45, 0.42, 0.55, 1.0),
                physicsClientId=self.client,
            )
            body = p.createMultiBody(
                baseMass=0.0,
                baseCollisionShapeIndex=shape,
                baseVisualShapeIndex=visual,
                basePosition=[x, y, COLUMN_HEIGHT / 2.0],
                physicsClientId=self.client,
            )
            self._column_bodies.append(body)

    def _build_target(self) -> None:
        shape = p.createCollisionShape(
            p.GEOM_SPHERE, radius=TARGET_RADIUS, physicsClientId=self.client
        )
        visual = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=TARGET_VISUAL_RADIUS,
            rgbaColor=(0.20, 1.00, 0.30, 1.0),
            physicsClientId=self.client,
        )
        self._target_body = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=shape,
            baseVisualShapeIndex=visual,
            basePosition=[0.0, 0.0, 1.0],
            physicsClientId=self.client,
        )

    def _build_fly(self) -> None:
        shape = p.createCollisionShape(
            p.GEOM_SPHERE, radius=FLY_RADIUS, physicsClientId=self.client
        )
        visual = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=FLY_VISUAL_RADIUS,
            rgbaColor=(0.85, 0.25, 0.35, 1.0),
            physicsClientId=self.client,
        )
        self._fly_body = p.createMultiBody(
            baseMass=FLY_MASS,
            baseCollisionShapeIndex=shape,
            baseVisualShapeIndex=visual,
            basePosition=[0.0, 0.0, 1.0],
            physicsClientId=self.client,
        )
        p.changeDynamics(
            self._fly_body,
            -1,
            linearDamping=0.35,
            angularDamping=0.90,
            restitution=0.0,
            physicsClientId=self.client,
        )

    # ------------------------------------------------------------------ #
    #  RNG
    # ------------------------------------------------------------------ #

    def _rng(self) -> np.random.Generator:
        if not hasattr(self, "_np_rng"):
            self._np_rng = np.random.default_rng(self._seed)
        return self._np_rng

    # ------------------------------------------------------------------ #
    #  Ориентация: кинематические команды + сервопривод
    # ------------------------------------------------------------------ #

    def _target_quaternion(self) -> Tuple[float, float, float, float]:
        """Кватернион из commanded roll/pitch/yaw (XYZ-интринсивный порядок)."""
        roll, pitch, yaw = self._attitude
        return p.getQuaternionFromEuler([roll, pitch, yaw])

    def _apply_attitude_servo(self) -> None:
        """Держим тело в заданной ориентации, задавая угловую скорость.

        Так корпус не «переворачивается» от случайных возмущений, а управление
        остаётся предсказуемым; при этом столкновения и поступательное
        движение считаются штатной физикой PyBullet.
        """
        pos, quat = p.getBasePositionAndOrientation(
            self._fly_body, physicsClientId=self.client
        )
        lin_vel, _ang_vel = p.getBaseVelocity(self._fly_body, physicsClientId=self.client)
        err = _quat_error_vector(self._target_quaternion(), quat)
        omega = err * SERVO_GAIN
        spin = float(np.linalg.norm(omega))
        if spin > MAX_SPIN:
            omega = omega * (MAX_SPIN / spin)
        p.resetBaseVelocity(
            self._fly_body,
            list(lin_vel),
            list(omega),
            physicsClientId=self.client,
        )

    # ------------------------------------------------------------------ #
    #  Gym API
    # ------------------------------------------------------------------ #

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        if seed is not None:
            super().reset(seed=seed)
            self._seed = seed
            self._np_rng = np.random.default_rng(seed)

        rng = self._rng()

        # Позиция мухи (не ближе 0.45 м к колоннам, иначе спавн внутри
        # колонны даёт мгновенный штраф и обрыв эпизода)
        pos = np.zeros(3, dtype=np.float64)
        for _ in range(200):
            pos = np.array(
                [rng.uniform(-1.2, 1.2), rng.uniform(-1.2, 1.2), rng.uniform(0.8, 2.0)]
            )
            if not self._too_close_to_column(pos):
                break
        # Начальный наклон небольшой (корпус почти горизонтален).
        #
        # Курс СЛУЧАЙНЫЙ, а не «сразу к цели». Если развернуть муху носом
        # к цели, то на старте эпизода: а) разность концентраций на усиках
        # почти нулевая (источник прямо по носу) — запах не даёт никакого
        # указания, куда поворачивать; б) награда за курс уже близка к
        # максимуму, и учиться её улучшать не на чем. Политика в такой
        # постановке не может связать запах с рысканием и выучивает
        # постоянный рыск в одну сторону вместо реакции на источник.
        # Случайный курс оставляет обучающий сигнал: цель всегда впереди
        # (см. _place_target), и выигрыш даёт поворот к более сильному
        # запаху.
        self._attitude = np.array(
            [
                rng.uniform(-0.08, 0.08),
                rng.uniform(-0.08, 0.08),
                rng.uniform(-math.pi, math.pi),
            ],
            dtype=np.float64,
        )

        # Сначала переносим муху в новую точку, и только потом ставим цель:
        # иначе цель рассчитывается относительно СТАРОЙ позиции мухи и
        # расстояние «цель — муха» получается случайным (вплоть до 8 м),
        # что выходит за горизонт дисконтирования.
        quat = self._target_quaternion()
        p.resetBasePositionAndOrientation(
            self._fly_body, pos.tolist(), list(quat), physicsClientId=self.client
        )
        p.resetBaseVelocity(
            self._fly_body,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            physicsClientId=self.client,
        )

        # Новая цель (учитывает позицию мухи — не ближе TARGET_MIN_DIST
        # и не вплотную к колонне). Цель ставится в передней полусфере
        # относительно текущего курса (см. _place_target).
        self._place_target()

        quat = self._target_quaternion()
        p.resetBasePositionAndOrientation(
            self._fly_body, pos.tolist(), list(quat), physicsClientId=self.client
        )
        p.resetBaseVelocity(
            self._fly_body,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            physicsClientId=self.client,
        )

        # Сброс угроз
        self._remove_threat()
        self._threat_timer = THREAT_INTERVAL

        self._steps = 0
        self._prev_distance = self._target_distance()
        self._prev_odor = self._odor_at(pos)
        self._prev_heading = self._heading_alignment(pos)
        self._prev_vel_align = self._velocity_alignment(pos, [0.0, 0.0, 0.0])
        self._column_touched = False
        self._wall_touched = False
        obs = self._get_obs()
        return obs, self._info()

    def step(
        self, action: np.ndarray
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        action = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), -1.0, 1.0)

        # --- 1. Обновляем кинематическую ориентацию -----------------------
        # a[1] — рыскание, a[2] — крен, a[3] — тангаж (рад/с)
        self._attitude[2] += action[1] * RATE_SCALE / 120.0
        self._attitude[0] = float(np.clip(
            self._attitude[0] + action[2] * RATE_SCALE / 120.0, -MAX_TILT, MAX_TILT
        ))
        self._attitude[1] = float(np.clip(
            self._attitude[1] + action[3] * RATE_SCALE / 120.0, -MAX_TILT, MAX_TILT
        ))

        pos, quat = p.getBasePositionAndOrientation(
            self._fly_body, physicsClientId=self.client
        )
        rot = _quat_to_matrix(quat)

        # --- 2. Тяга ------------------------------------------------------
        # Тяга направлена вдоль локальной оси «вверх»; её величина сама
        # компенсирует вес при наклоне, поэтому наклон даёт горизонтальную
        # тягу вместо падения.
        up = rot[:, 2]
        cos_tilt = float(np.clip(up[2], 0.30, 1.0))
        weight = FLY_MASS * GRAVITY
        # Базовая тяга компенсирует вес: её вертикальная составляющая
        # равна ровно весу (up[2] * weight/cos_tilt = weight), а
        # горизонтальная — за счёт наклона корпуса — разгоняет муху.
        base_thrust = min(weight / cos_tilt, MAX_THRUST)
        force = up * base_thrust
        # Команда тяги добавляет ТОЛЬКО горизонтальное усилие.
        #
        # Раньше она добавлялась вдоль оси «вверх» тела целиком, и её
        # вертикальная часть (до 37% веса при полном газе) ничем не
        # компенсировалась. Муха набирала высоту и в итоге зависала НАД
        # целью: направляющие члены награды (курс, скорость, направление
        # тяги) считаются только в горизонтальной плоскости, поэтому
        # снижаться было не за что, и цель становилась физически
        # недостижимой (см. scripts/check_target_contact.py).
        horiz = np.array([up[0], up[1], 0.0], dtype=np.float64)
        hnorm = float(np.linalg.norm(horiz))
        if hnorm > 1e-6:
            force = force + (horiz / hnorm) * (action[0] * THRUST_SPAN)
        # ВАЖНО: при WORLD_FRAME точка приложения задаётся в мировых
        # координатах. Если указать [0,0,0], сила «приложится» к мировому
        # началу координат и создаст чудовищный момент: тело начнёт вращаться
        # и летать по кругу. Прикладываем силу в центре тела.
        p.applyExternalForce(
            self._fly_body,
            -1,
            forceObj=force.tolist(),
            posObj=list(pos),
            flags=p.WORLD_FRAME,
            physicsClientId=self.client,
        )

        # --- 3. Лёгкий «ветер» (шумовая сила) ----------------------------
        rng = self._rng()
        wind = rng.normal(0.0, 0.0004, size=3)
        p.applyExternalForce(
            self._fly_body,
            -1,
            forceObj=wind.tolist(),
            posObj=list(pos),
            flags=p.WORLD_FRAME,
            physicsClientId=self.client,
        )

        # --- 3b. Мягкое отталкивание от стен ------------------------------
        # Муха не должна застревать в углу: близко к границе комнаты
        # добавляем небольшую силу вглубь. Это не «чит» — награда за
        # столкновение остаётся, отталкивание лишь не даёт телу
        # бесконечно скользить вдоль стены.
        #
        # ВАЖНО: границы берутся из РЕАЛЬНОЙ геометрии комнаты. Пол лежит
        # на z = 0, потолок — на z = ROOM_Z. Раньше по вертикали
        # использовалось ROOM_Z / 2 = 1.5 м, то есть СЕРЕДИНА комнаты:
        # муха летает на высоте 1.5-1.7 м и потому постоянно получала
        # отталкивание вниз (до 12% веса), засаживалась на 1.15 м, а цель
        # оставалась на исходной высоте — и становилась недостижимой.
        margin = 0.35
        push = np.zeros(3, dtype=np.float64)
        push[0] = (
            (abs(pos[0]) - (ROOM_X / 2 - margin)) * np.sign(pos[0]) if abs(pos[0]) > ROOM_X / 2 - margin else 0.0
        )
        push[1] = (
            (abs(pos[1]) - (ROOM_Y / 2 - margin)) * np.sign(pos[1]) if abs(pos[1]) > ROOM_Y / 2 - margin else 0.0
        )
        # пол: выталкиваем вверх; потолок: вниз
        if pos[2] < margin:
            push[2] = (margin - pos[2])
        elif pos[2] > ROOM_Z - margin:
            push[2] = (pos[2] - (ROOM_Z - margin))
        if np.any(push != 0.0):
            p.applyExternalForce(
                self._fly_body,
                -1,
                forceObj=(-push * 0.004).tolist(),
                posObj=list(pos),
                flags=p.WORLD_FRAME,
                physicsClientId=self.client,
            )

        # --- 4. Сервопривод ориентации + шаг физики -----------------------
        self._apply_attitude_servo()
        p.stepSimulation(physicsClientId=self.client)

        # Ограничение энергии: не даём мухе разогнаться настолько, чтобы
        # проскочить сквозь стену (защита от туннелирования).
        lin_vel, ang_vel = p.getBaseVelocity(self._fly_body, physicsClientId=self.client)
        new_lin_vel = np.asarray(lin_vel, dtype=np.float64)
        lin = new_lin_vel
        ang = np.asarray(ang_vel, dtype=np.float64)
        speed = float(np.linalg.norm(lin))
        if speed > MAX_SPEED:
            lin = lin * (MAX_SPEED / speed)
        spin = float(np.linalg.norm(ang))
        if spin > MAX_SPIN:
            ang = ang * (MAX_SPIN / spin)
        p.resetBaseVelocity(
            self._fly_body, lin.tolist(), ang.tolist(), physicsClientId=self.client
        )

        self._steps += 1

        # --- 5. Угроза ----------------------------------------------------
        self._threat_timer -= 1
        if self._threat_timer <= 0:
            self._spawn_threat()
        self._update_threat()

        # --- 6. Контакты --------------------------------------------------
        hit_wall = self._check_wall_collision()
        hit_column = self._check_column_collision()
        hit_threat = self._check_threat_collision()

        new_pos, new_quat = p.getBasePositionAndOrientation(
            self._fly_body, physicsClientId=self.client
        )
        new_pos = np.asarray(new_pos, dtype=np.float64)

        # --- 7. Награда ----------------------------------------------------
        distance = self._target_distance()
        approach = self._prev_distance - distance
        reward = APPROACH_COEF * approach

        # Промежуточная награда за КУРС на цель: чем ближе продольная ось
        # мухи (нос) к направлению на цель, тем больше награда. Без этого
        # члена связь «разность концентраций на усиках → рыскание» не
        # обучается: награда за приближение зависит от дистанции, а муха
        # может её сокращать в любую сторону, и обучающий сигнал за
        # правильный поворот отсутствует.
        #
        # Важно: берётся САМО выравнивание, а не его изменение. Потенциальная
        # (Δ-формы) схема телескопируется за эпизод и даёт нулевой
        # суммарный вклад: политика может «доворачивать» сколько угодно,
        # но награда за это в сумме равна нулю, и градиент исчезает.
        # Абсолютная форма даёт ненулевой сигнал на каждом шаге.
        heading = self._heading_alignment(new_pos, new_quat)
        reward += HEADING_COEF * heading

        # Сенсомоторное подкрепление «запах → руль».
        #
        # Награда за курс (HEADING_COEF) даёт связь между результатом и
        # действием только через длинную цепочку «повернул → полетел
        # быстрее → ближе → бонус». По распределению наград такой градиент
        # слишком слаб, чтобы PPO его нашёл: у политики курс почти как у
        # случайной (см. scripts/analyze_flight.py).
        #
        # Этот член даёт ПРЯМОЙ сигнал за ту связь, которую сеть вообще
        # не выучила: рыск должен идти в ту сторону, где концентрация
        # запаха выше. Используются только данные собственных усиков мухи,
        # никакой информации о положении цели.
        #
        # Знак согласован со средой: c_left > c_right означает, что источник
        # слева, и доворачивать нужно влево (положительное рыскание).
        # Проверяется скриптом scripts/check_lateralization.py.
        smell_asym = self._odor_asymmetry(new_pos, new_quat)
        if abs(smell_asym) > 1e-4:
            reward += LATERAL_COEF * float(np.sign(smell_asym)) * float(action[1])

        # Награда за совпадение НАПРАВЛЕНИЯ ДВИЖЕНИЯ с курсом на цель.
        # Без неё муха идеально рулит носом по запаху, но летит
        # перпендикулярно цели: развернуть корпус можно, а направить тягу —
        # это уже другой навык (тангаж), и без отдельного сигнала он не
        # выучивается.
        vel_align = self._velocity_alignment(new_pos, new_lin_vel)
        reward += VELOCITY_COEF * vel_align

        # Награда за СКОРОСТЬ в направлении цели (м/с). Это главный сигнал
        # «лететь к цели»: направление и курс можно удерживать стоя на
        # месте, и без этого члена выгодно навести нос и зависнуть, ни разу
        # не приблизившись. Проекция скорости на направление к цели
        # положительна, когда муха именно ЛЕТИТ к цели, и отрицательна,
        # когда улетает от неё.
        to_target_vec = np.asarray(
            p.getBasePositionAndOrientation(
                self._target_body, physicsClientId=self.client
            )[0],
            dtype=np.float64,
        ) - np.asarray(new_pos, dtype=np.float64)
        tnorm = float(np.linalg.norm(to_target_vec))
        if tnorm > 1e-6:
            speed_vec = np.asarray(new_lin_vel, dtype=np.float64)
            speed_mag = float(np.linalg.norm(speed_vec))
            if speed_mag > 1e-6:
                toward_speed = float(
                    np.dot(speed_vec / speed_mag, to_target_vec / tnorm)
                ) * speed_mag
                reward += SPEED_COEF * toward_speed

        # Награда за направление ТЯГИ к цели. Тяга направлена вдоль локальной
        # оси «вверх» тела, поэтому горизонтальное движение муха создаёт
        # наклоном корпуса (тангажем). Награда за курс измеряет направление
        # НОСА, а наклон корпуса горизонтальную проекцию носа не меняет —
        # муха может идеально направлять нос на цель и одновременно лететь
        # назад. Этот член даёт прямой обучающий сигнал за навык «наклонить
        # корпус в сторону цели», без которого скорость по цели нулевая.
        thrust_align = self._thrust_alignment(new_pos, new_quat)
        reward += THRUST_ALIGN_COEF * thrust_align

        # Муха не должна падать на пол: ниже 0.3 м — штраф.
        if new_pos[2] < 0.3:
            reward -= FLOOR_PENALTY

        reached = False
        if distance < TARGET_REACHED:
            reward += TARGET_BONUS
            reached = True
            self._place_target()
            distance = self._target_distance()

        reward -= STEP_PENALTY  # расход энергии на каждый шаг

        terminated = False
        if hit_wall:
            # Столкновение со стеной/полом — штраф, но НЕ обрыв эпизода.
            # Строгий вариант (-5 и terminated) делает задачу невыгодной:
            # политика выучивает, что выгоднее не рисковать вообще, и
            # зависает на месте. Мягкий штраф учит держаться от стен,
            # оставляя возможность долететь до цели.
            if not self._wall_touched:
                reward -= 1.0
                self._wall_touched = True
        else:
            self._wall_touched = False
        if hit_threat:
            reward -= 5.0
            terminated = True
        if hit_column and not self._column_touched:
            # штраф за касание колонны — РАЗОВЫЙ: если взирать в колонну
            # много шагов подряд, набегает -0.5 на каждом шаге и reward
            # уходит в минус сотни. Касание засчитывается один раз до
            # отрыва от колонны.
            reward -= 0.5
            self._column_touched = True
        elif not hit_column:
            self._column_touched = False

        truncated = self._steps >= self.max_steps

        self._prev_distance = distance

        # Наблюдение считаем ДО обновления _prev_odor: иначе «градиент запаха»
        # всегда был бы нулём (сравнение с самим собой).
        obs = self._get_obs()
        self._prev_odor = self._odor_at(new_pos)

        info = self._info()
        info.update(
            {
                "distance": distance,
                "reached_target": reached,
                "hit_wall": hit_wall,
                "hit_column": hit_column,
                "hit_threat": hit_threat,
            }
        )

        if self.render_mode == "human":
            self._update_debug_camera(new_pos)

        return obs, float(reward), bool(terminated), bool(truncated), info

    # ------------------------------------------------------------------ #
    #  Наблюдения
    # ------------------------------------------------------------------ #

    def _get_obs(self) -> Dict[str, np.ndarray]:
        pos, quat = p.getBasePositionAndOrientation(
            self._fly_body, physicsClientId=self.client
        )
        pos = np.asarray(pos, dtype=np.float64)
        rot = _quat_to_matrix(quat)

        vision = self._render_stereo(pos, rot)
        olfaction = self._olfaction(pos, rot)
        proprio = self._proprioception(pos, rot)
        return {
            "vision": vision.astype(np.float32),
            "olfaction": olfaction.astype(np.float32),
            "proprioception": proprio.astype(np.float32),
        }

    def _render_stereo(self, pos: np.ndarray, rot: np.ndarray) -> np.ndarray:
        """Два кадра 16x16 с левого и правого глаза -> (2, 16, 16) в [0, 1]."""
        renderer = (
            p.ER_BULLET_HARDWARE_OPENGL
            if self.render_mode == "human"
            else p.ER_TINY_RENDERER
        )
        frames = []
        for offset in (LEFT_EYE_OFFSET, RIGHT_EYE_OFFSET):
            eye = pos + rot @ offset
            forward = rot[:, 0]
            target = eye + forward * 1.0
            up = rot[:, 2]
            view = p.computeViewMatrix(eye.tolist(), target.tolist(), up.tolist())
            proj = p.computeProjectionMatrixFOV(
                fov=CAMERA_FOV, aspect=1.0, nearVal=CAMERA_NEAR, farVal=CAMERA_FAR
            )
            _, _, rgba, _, _ = p.getCameraImage(
                width=VISION_SIZE,
                height=VISION_SIZE,
                viewMatrix=view,
                projectionMatrix=proj,
                renderer=renderer,
                lightDirection=[1.0, 1.0, 1.0],
                physicsClientId=self.client,
            )
            img = np.asarray(rgba, dtype=np.float32).reshape(VISION_SIZE, VISION_SIZE, 4)
            gray = img[..., :3].mean(axis=2) / 255.0
            frames.append(gray)
        return np.stack(frames, axis=0)

    def _odor_at(self, pos: np.ndarray) -> float:
        """Концентрация запаха в точке: 1/(1 + (d/d0)^2), нормированная."""
        target = np.asarray(
            p.getBasePositionAndOrientation(self._target_body, physicsClientId=self.client)[0],
            dtype=np.float64,
        )
        d = float(np.linalg.norm(target - pos))
        return 1.0 / (1.0 + (d / ODOR_D0) ** 2)

    def _antenna_response(self, pos: np.ndarray, rot: np.ndarray) -> Tuple[float, float]:
        """Отклик левого и правого усика с учётом направленного лепестка.

        Усик «слышит» источник тем сильнее, чем ближе направление на цель
        к направлению усика. Именно эта разница и кодирует азимут на цель.
        """
        target = np.asarray(
            p.getBasePositionAndOrientation(self._target_body, physicsClientId=self.client)[0],
            dtype=np.float64,
        )
        responses = []
        for i, offset in enumerate(ANTENNA_OFFSETS):
            ant = pos + rot @ offset
            to_target = target - ant
            dist = float(np.linalg.norm(to_target))
            conc = 1.0 / (1.0 + (dist / ODOR_D0) ** 2)
            if dist > 1e-6:
                direction = to_target / dist
            else:
                direction = rot[:, 0]
            # ось усика: влево (+Y базы) для левого, вправо (-Y) для правого
            axis = rot[:, 1] if i == 0 else -rot[:, 1]
            cos_a = float(np.clip(np.dot(direction, axis), -1.0, 1.0))
            gain = ANTENNA_BASELINE + (1.0 - ANTENNA_BASELINE) * (
                0.5 * (1.0 + cos_a)
            ) ** ANTENNA_GAIN
            responses.append(conc * gain)
        return responses[0], responses[1]

    def _odor_asymmetry(self, pos: np.ndarray, quat) -> float:
        """Разность концентраций на усиках: c_left − c_right.

        Положительна, когда источник слева от мухи. Используется для
        сенсомоторного подкрепления «запах → руль» (см. step()).
        """
        if quat is None:
            quat = p.getBasePositionAndOrientation(
                self._fly_body, physicsClientId=self.client
            )[1]
        rot = _quat_to_matrix(quat)
        c_left, c_right = self._antenna_response(
            np.asarray(pos, dtype=np.float64), rot
        )
        return float(c_left - c_right)

    def _olfaction(self, pos: np.ndarray, rot: np.ndarray) -> np.ndarray:
        c_left, c_right = self._antenna_response(pos, rot)

        c_center = self._odor_at(pos)
        # темп-градиент запаха: положительный — источник ближе
        gradient = (c_center - self._prev_odor) * 8.0
        gradient = float(np.clip(gradient, -1.0, 1.0))

        danger = 0.0
        if self._threat_body is not None:
            tpos, _ = p.getBasePositionAndOrientation(
                self._threat_body, physicsClientId=self.client
            )
            d = float(np.linalg.norm(np.asarray(tpos) - pos))
            danger = float(np.clip(1.5 - d / 0.8, 0.0, 1.0))

        # 4-й компонент по ТЗ — индикатор опасности (падающая сфера).
        # Направление к источнику сеть выводит сама из разницы концентраций
        # на левом и правом усике — это линейная комбинация двух входов.
        return np.array([c_left, c_right, gradient, danger], dtype=np.float64)

    def _proprioception(self, pos: np.ndarray, rot: np.ndarray) -> np.ndarray:
        lin_vel, ang_vel = p.getBaseVelocity(
            self._fly_body, physicsClientId=self.client
        )
        lin = np.asarray(lin_vel, dtype=np.float64)
        ang = np.asarray(ang_vel, dtype=np.float64)

        rot_T = rot.T
        # Всё приводится к диапазону [-1, 1]: скорости нормируются на
        # предельные, гравитация даётся единичным вектором в базе мухи.
        lin_local = rot_T @ lin / MAX_SPEED
        ang_local = rot_T @ ang / MAX_SPIN
        gravity_local = rot_T @ np.array([0.0, 0.0, -1.0])

        return np.concatenate([lin_local, ang_local, gravity_local])

    # ------------------------------------------------------------------ #
    #  Вспомогательная логика мира
    # ------------------------------------------------------------------ #

    def _heading_alignment(self, pos: np.ndarray, quat=None) -> float:
        """Косинус азимутальной ошибки: насколько нос мухи совпадает с
        направлением на цель ПО КУРСУ (в горизонтальной плоскости).

        Значение в [-1, 1]: +1 — цель точно по курсу, -1 — точно сзади.
        Используется как промежуточная награда, задающая градиент по углу
        рыскания (то есть по направлению разности концентраций на усиках).

        Азимут, а не полный 3D-угол: иначе муха штрафуется за наклон корпуса
        (тангаж/крен), который необходим для разгона к цели, и задача
        становится противоречивой. Усики мухи реагируют именно на азимут.
        """
        target = np.asarray(
            p.getBasePositionAndOrientation(self._target_body, physicsClientId=self.client)[0],
            dtype=np.float64,
        )
        to_target = target - np.asarray(pos, dtype=np.float64)
        # Горизонтальная проекция направления на цель
        planar = np.array([to_target[0], to_target[1]], dtype=np.float64)
        planar_norm = float(np.linalg.norm(planar))
        if planar_norm < 1e-6:
            return 1.0
        planar /= planar_norm

        # Продольная ось тела (нос) в мировых координатах. Берём реальную
        # ориентацию тела, а не команду: сервопривод отрабатывает с задержкой,
        # и по команде выравнивание завышалось бы.
        if quat is None:
            quat = p.getBasePositionAndOrientation(
                self._fly_body, physicsClientId=self.client
            )[1]
        rot = _quat_to_matrix(quat)
        nose = np.array([rot[0, 0], rot[1, 0]], dtype=np.float64)
        nose_norm = float(np.linalg.norm(nose))
        if nose_norm < 1e-6:
            return 0.0
        nose /= nose_norm
        return float(np.clip(np.dot(nose, planar), -1.0, 1.0))

    def _velocity_alignment(self, pos: np.ndarray, lin_vel) -> float:
        """Косинус угла между направлением движения и направлением на цель.

        Значение в [-1, 1]: +1 — летит прямо на цель, -1 — прямо от цели.
        Если скорость близка к нулю, выравнивание не определено — берём 0,
        чтобы не поощрять «шумное» поведение на месте.
        """
        target = np.asarray(
            p.getBasePositionAndOrientation(self._target_body, physicsClientId=self.client)[0],
            dtype=np.float64,
        )
        to_target = target - np.asarray(pos, dtype=np.float64)
        norm = float(np.linalg.norm(to_target))
        if norm < 1e-6:
            return 1.0
        to_target /= norm

        v = np.asarray(lin_vel, dtype=np.float64)
        speed = float(np.linalg.norm(v))
        if speed < 0.05:
            return 0.0
        return float(np.clip(np.dot(v / speed, to_target), -1.0, 1.0))

    def _thrust_alignment(self, pos: np.ndarray, quat=None) -> float:
        """Косинус угла между горизонтальной составляющей ТЯГИ и целью.

        Тяга направлена вдоль локальной оси «вверх» тела. Если корпус
        наклонён, у тяги появляется горизонтальная составляющая — именно
        она двигает муху по горизонтали. Возвращает значение в [-1, 1]:
        +1 — тяга направлена точно на цель, -1 — точно от неё.

        Если корпус почти не наклонён, горизонтальная составляющая тяги
        близка к нулю и направление не определено — берём 0.
        """
        target = np.asarray(
            p.getBasePositionAndOrientation(self._target_body, physicsClientId=self.client)[0],
            dtype=np.float64,
        )
        to_target = target - np.asarray(pos, dtype=np.float64)
        planar = np.array([to_target[0], to_target[1]], dtype=np.float64)
        norm = float(np.linalg.norm(planar))
        if norm < 1e-6:
            return 0.0
        planar /= norm

        if quat is None:
            quat = p.getBasePositionAndOrientation(
                self._fly_body, physicsClientId=self.client
            )[1]
        rot = _quat_to_matrix(quat)
        up = rot[:, 2]
        horiz = np.array([up[0], up[1]], dtype=np.float64)
        hnorm = float(np.linalg.norm(horiz))
        if hnorm < 0.05:
            # корпус почти горизонтален — тяга не даёт горизонтального
            # движения, направление не определено
            return 0.0
        horiz /= hnorm
        return float(np.clip(np.dot(horiz, planar), -1.0, 1.0))

    def _target_distance(self) -> float:
        pos = np.asarray(
            p.getBasePositionAndOrientation(self._fly_body, physicsClientId=self.client)[0],
            dtype=np.float64,
        )
        target = np.asarray(
            p.getBasePositionAndOrientation(self._target_body, physicsClientId=self.client)[0],
            dtype=np.float64,
        )
        return float(np.linalg.norm(target - pos))

    def _place_target(self) -> None:
        rng = self._rng()
        fly_pos = np.asarray(
            p.getBasePositionAndOrientation(self._fly_body, physicsClientId=self.client)[0],
            dtype=np.float64,
        )
        # Текущий курс мухи: цель ставим В ПЕРЕДНЕЙ полусфере, иначе
        # источник окажется за спиной, где разность концентраций на усиках
        # равна нулю — по запаху нельзя понять, в какую сторону поворачивать,
        # и навигация невозможна в принципе.
        cur_quat = p.getBasePositionAndOrientation(
            self._fly_body, physicsClientId=self.client
        )[1]
        rot = _quat_to_matrix(cur_quat)
        nose = np.array([rot[0, 0], rot[1, 0]], dtype=np.float64)
        yaw_now = float(math.atan2(nose[1], nose[0]))

        pos = np.array([0.0, 0.0, 1.0])
        for _ in range(300):
            # Азимут цели относительно текущего курса: ±TARGET_FRONT_ARC_DEG.
            # Источник всегда в секторе, где усики различают его сторону.
            azim = yaw_now + math.radians(
                rng.uniform(-TARGET_FRONT_ARC_DEG, TARGET_FRONT_ARC_DEG)
            )
            dist = rng.uniform(TARGET_MIN_DIST, TARGET_MAX_DIST)
            # Источник запаха — на уровне полёта мухи (как феромонный след
            # вблизи поверхности): так азимут, который дают усики, однозначно
            # определяет направление, и навигация по запаху становится
            # разрешимой задачей. Высота мухи над целью остаётся свободной
            # — её задаёт вертикальная составляющая управления.
            #
            # Дистанция ограничена TARGET_MAX_DIST: при гамме 0.99 горизонт
            # дисконтирования составляет ~100 шагов, а бонус за достижение
            # цели дальше этого расстояния обесценивается практически в ноль
            # (10 * 0.99^300 ≈ 0.05) и не даёт обучающего сигнала.
            pos = np.array(
                [
                    float(np.clip(fly_pos[0] + math.cos(azim) * dist,
                                  -ROOM_X / 2 + 0.4, ROOM_X / 2 - 0.4)),
                    float(np.clip(fly_pos[1] + math.sin(azim) * dist,
                                  -ROOM_Y / 2 + 0.4, ROOM_Y / 2 - 0.4)),
                    # Цель на ТОМ ЖЕ уровне, что и муха. Иначе муха должна
                    # одновременно учиться управлять высотой и лететь
                    # горизонтально — задача распадается на два независимых
                    # навыка, и PPO не выучивает ни один из них. Привязка
                    # цели к высоте мухи оставляет одну задачу: навигация в
                    # горизонтальной плоскости (как у настоящей дрозофилы,
                    # которая выбирает высоту полета, а цель ищет по запаху).
                    float(np.clip(fly_pos[2], 0.4, ROOM_Z - 0.4)),
                ]
            )
            real_dist = float(np.linalg.norm(pos - fly_pos))
            if (
                TARGET_MIN_DIST * 0.6 <= real_dist <= TARGET_MAX_DIST
                and not self._too_close_to_column(pos)
            ):
                break
        p.resetBasePositionAndOrientation(
            self._target_body, pos.tolist(), [0.0, 0.0, 0.0, 1.0],
            physicsClientId=self.client,
        )

    def _too_close_to_column(self, pos: np.ndarray, margin: float = 0.45) -> bool:
        """Есть ли колонна рядом с точкой (нельзя ставить цель внутрь колонны)."""
        for cb in self._column_bodies:
            cpos, _ = p.getBasePositionAndOrientation(cb, physicsClientId=self.client)
            d = float(np.linalg.norm(np.array([pos[0] - cpos[0], pos[1] - cpos[1]])))
            if d < COLUMN_RADIUS + margin:
                return True
        return False

    def _spawn_threat(self) -> None:
        self._remove_threat()
        rng = self._rng()
        fly_pos, _ = p.getBasePositionAndOrientation(
            self._fly_body, physicsClientId=self.client
        )
        x = float(np.clip(rng.normal(fly_pos[0], 0.7), -ROOM_X / 2 + 0.3, ROOM_X / 2 - 0.3))
        y = float(np.clip(rng.normal(fly_pos[1], 0.7), -ROOM_Y / 2 + 0.3, ROOM_Y / 2 - 0.3))
        z = ROOM_Z - 0.25

        shape = p.createCollisionShape(
            p.GEOM_SPHERE, radius=THREAT_RADIUS, physicsClientId=self.client
        )
        visual = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=THREAT_RADIUS,
            rgbaColor=(0.08, 0.08, 0.10, 1.0),
            physicsClientId=self.client,
        )
        self._threat_body = p.createMultiBody(
            baseMass=THREAT_MASS,
            baseCollisionShapeIndex=shape,
            baseVisualShapeIndex=visual,
            basePosition=[x, y, z],
            physicsClientId=self.client,
        )
        p.resetBaseVelocity(
            self._threat_body, [0.0, 0.0, -0.5], [0.0, 0.0, 0.0],
            physicsClientId=self.client,
        )
        self._threat_timer = THREAT_INTERVAL

    def _remove_threat(self) -> None:
        if self._threat_body is not None:
            p.removeBody(self._threat_body, physicsClientId=self.client)
            self._threat_body = None

    def _update_threat(self) -> None:
        if self._threat_body is None:
            return
        z = p.getBasePositionAndOrientation(
            self._threat_body, physicsClientId=self.client
        )[0][2]
        if z < -0.2:
            self._remove_threat()

    def _check_wall_collision(self) -> bool:
        contacts = p.getContactPoints(
            bodyA=self._fly_body, physicsClientId=self.client
        )
        wall_ids = set(self._wall_bodies)
        for c in contacts:
            other = c[2] if c[1] == self._fly_body else c[1]
            if other in wall_ids:
                return True
        return False

    def _check_column_collision(self) -> bool:
        contacts = p.getContactPoints(
            bodyA=self._fly_body, physicsClientId=self.client
        )
        col_ids = set(self._column_bodies)
        for c in contacts:
            other = c[2] if c[1] == self._fly_body else c[1]
            if other in col_ids:
                return True
        return False

    def _check_threat_collision(self) -> bool:
        if self._threat_body is None:
            return False
        contacts = p.getContactPoints(
            bodyA=self._fly_body, physicsClientId=self.client
        )
        for c in contacts:
            other = c[2] if c[1] == self._fly_body else c[1]
            if other == self._threat_body:
                return True
        return False

    def _update_debug_camera(self, pos: np.ndarray) -> None:
        p.resetDebugVisualizerCamera(
            distance=3.0,
            yaw=45.0,
            pitch=-15.0,
            target=pos.tolist(),
            physicsClientId=self.client,
        )

    def _info(self) -> Dict[str, Any]:
        return {
            "steps": self._steps,
            "distance": self._target_distance(),
        }

    # ------------------------------------------------------------------ #
    #  Закрытие
    # ------------------------------------------------------------------ #

    def close(self) -> None:
        if self.client >= 0:
            try:
                p.disconnect(physicsClientId=self.client)
            except Exception:  # pragma: no cover - PyBullet иногда падает на двойном close
                pass
            self.client = -1

    def __del__(self) -> None:  # pragma: no cover
        try:
            self.close()
        except Exception:
            pass
