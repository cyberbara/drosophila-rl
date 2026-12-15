"""
DrosophilaFlyEnv — лёгкая 3D-среда для полёта дрозофилы на PyBullet.

Био-инспирированные сенсоры:
  * vision        — стереопоток с двух фасеточных глаз (2 x 16 x 16), RGB -> яркость, [0, 1];
  * olfaction     — 4 числа: концентрация запаха на левом/правом усике,
                    временной градиент запаха, индикатор опасности (падающая сфера);
  * proprioception— 9 чисел: линейная скорость (3), угловая скорость (3),
                    вектор гравитации в локальной системе координат мухи (3).

Управление (4 непрерывных значения в [-1, 1]):
    a[0] — тяга вдоль локальной оси «вверх» (позволяет лететь вперёд, наклоняя корпус);
    a[1] — момент рыскания (yaw);
    a[2] — момент крена (roll);
    a[3] — момент тангажа (pitch).

Физика специально облегчена: вместо взмахов крыльев используется вектор тяги,
линейное/угловое демпфирование имитирует сопротивление воздуха.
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

FLY_RADIUS = 0.02     # радиус «тела» мухи, м
FLY_MASS = 0.0015     # масса мухи, кг (по-настоящему лёгкая)
THRUST_SCALE = 0.045  # максимальная сила тяги, Н
TORQUE_SCALE = 6.0e-6 # максимальный момент, Н·м

TARGET_RADIUS = 0.12      # радиус мишени (источника запаха), м
TARGET_REACHED = 0.22     # дистанция, на которой цель считается достигнутой
COLUMN_COUNT = 4          # количество статичных колонн
COLUMN_RADIUS = 0.18
COLUMN_HEIGHT = 2.6

THREAT_RADIUS = 0.10      # радиус падающей «мухобойки», м
THREAT_INTERVAL = 90      # через сколько шагов падает очередная угроза
THREAT_MASS = 0.05

MAX_EPISODE_STEPS = 600

VISION_SIZE = 16          # разрешение камеры (16x16 на глаз)
CAMERA_FOV = 100.0
CAMERA_NEAR = 0.01
CAMERA_FAR = 12.0

# Локальные смещения «глаз» относительно центра тела (X — вперёд, Y — влево, Z — вверх)
LEFT_EYE_OFFSET = np.array([0.020, 0.012, 0.008], dtype=np.float64)
RIGHT_EYE_OFFSET = np.array([0.020, -0.012, 0.008], dtype=np.float64)
ANTENNA_OFFSETS = (np.array([0.02, 0.02, 0.0]), np.array([0.02, -0.02, 0.0]))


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
                "olfaction": gym.spaces.Box(low=-10.0, high=10.0, shape=(4,), dtype=np.float32),
                "proprioception": gym.spaces.Box(low=-50.0, high=50.0, shape=(9,), dtype=np.float32),
            }
        )
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)

        self.client: int = -1
        self._steps = 0
        self._prev_distance: float = 0.0
        self._prev_odor: float = 0.0
        self._threat_timer: int = 0
        self._threat_body: Optional[int] = None

        # Идентификаторы тел
        self._fly_body: int = -1
        self._target_body: int = -1
        self._wall_bodies: list[int] = []
        self._column_bodies: list[int] = []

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
        p.setGravity(0.0, 0.0, -9.81, physicsClientId=self.client)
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
            radius=TARGET_RADIUS,
            rgbaColor=(0.15, 0.9, 0.25, 1.0),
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
            radius=FLY_RADIUS,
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
            linearDamping=0.45,
            angularDamping=0.85,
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

        # Позиция мухи
        pos = np.array(
            [rng.uniform(-1.2, 1.2), rng.uniform(-1.2, 1.2), rng.uniform(0.8, 2.0)]
        )
        quat = p.getQuaternionFromEuler(
            [rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), rng.uniform(-math.pi, math.pi)]
        )
        p.resetBasePositionAndOrientation(
            self._fly_body, pos.tolist(), list(quat), physicsClientId=self.client
        )
        p.resetBaseVelocity(
            self._fly_body,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            physicsClientId=self.client,
        )

        # Новая цель
        self._place_target()

        # Сброс угроз
        self._remove_threat()
        self._threat_timer = THREAT_INTERVAL

        self._steps = 0
        self._prev_distance = self._target_distance()
        self._prev_odor = self._odor_at(pos)

        obs = self._get_obs()
        return obs, self._info()

    def step(
        self, action: np.ndarray
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        action = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), -1.0, 1.0)

        pos, quat = p.getBasePositionAndOrientation(
            self._fly_body, physicsClientId=self.client
        )
        rot = _quat_to_matrix(quat)

        # --- тяга вдоль локальной оси «вверх» ------------------------------
        thrust_dir = rot[:, 2]  # локальный Z в мировых координатах
        force = thrust_dir * (action[0] * THRUST_SCALE)
        p.applyExternalForce(
            self._fly_body,
            -1,
            forceObj=force.tolist(),
            posObj=[0.0, 0.0, 0.0],
            flags=p.LINK_FRAME,
            physicsClientId=self.client,
        )

        # --- моменты: yaw (Y), roll (X), pitch (Z) в локальной системе -----
        torque = np.array(
            [action[2] * TORQUE_SCALE, action[1] * TORQUE_SCALE, action[3] * TORQUE_SCALE],
            dtype=np.float64,
        )
        p.applyExternalTorque(
            self._fly_body,
            -1,
            torqueObj=torque.tolist(),
            flags=p.LINK_FRAME,
            physicsClientId=self.client,
        )

        # --- лёгкий «ветер» (шумовая сила) --------------------------------
        rng = self._rng()
        wind = rng.normal(0.0, 0.0006, size=3)
        p.applyExternalForce(
            self._fly_body,
            -1,
            forceObj=wind.tolist(),
            posObj=[0.0, 0.0, 0.0],
            flags=p.LINK_FRAME,
            physicsClientId=self.client,
        )

        p.stepSimulation(physicsClientId=self.client)
        self._steps += 1

        # --- угроза --------------------------------------------------------
        self._threat_timer -= 1
        if self._threat_timer <= 0:
            self._spawn_threat()
        self._update_threat()

        # --- контакты ------------------------------------------------------
        hit_wall = self._check_wall_collision()
        hit_column = self._check_column_collision()
        hit_threat = self._check_threat_collision()

        new_pos, new_quat = p.getBasePositionAndOrientation(
            self._fly_body, physicsClientId=self.client
        )
        new_pos = np.asarray(new_pos, dtype=np.float64)

        # --- награда -------------------------------------------------------
        distance = self._target_distance()
        approach = self._prev_distance - distance
        reward = 1.2 * approach

        reached = False
        if distance < TARGET_REACHED:
            reward += 10.0
            reached = True
            self._place_target()
            distance = self._target_distance()

        reward -= 0.02  # расход энергии на каждый шаг

        terminated = False
        if hit_wall:
            reward -= 5.0
            terminated = True
        if hit_threat:
            reward -= 5.0
            terminated = True
        if hit_column:
            reward -= 0.5

        truncated = self._steps >= self.max_steps

        self._prev_distance = distance
        self._prev_odor = self._odor_at(new_pos)

        obs = self._get_obs()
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
        return 1.0 / (1.0 + (d / 0.8) ** 2)

    def _olfaction(self, pos: np.ndarray, rot: np.ndarray) -> np.ndarray:
        left_ant = pos + rot @ ANTENNA_OFFSETS[0]
        right_ant = pos + rot @ ANTENNA_OFFSETS[1]
        c_left = self._odor_at(left_ant)
        c_right = self._odor_at(right_ant)

        c_center = self._odor_at(pos)
        gradient = (c_center - self._prev_odor) * 50.0
        gradient = float(np.clip(gradient, -5.0, 5.0))

        danger = 0.0
        if self._threat_body is not None:
            tpos, _ = p.getBasePositionAndOrientation(
                self._threat_body, physicsClientId=self.client
            )
            d = float(np.linalg.norm(np.asarray(tpos) - pos))
            danger = float(np.clip(1.5 - d / 0.8, 0.0, 1.0))

        return np.array([c_left, c_right, gradient, danger], dtype=np.float64)

    def _proprioception(self, pos: np.ndarray, rot: np.ndarray) -> np.ndarray:
        lin_vel, ang_vel = p.getBaseVelocity(
            self._fly_body, physicsClientId=self.client
        )
        lin = np.asarray(lin_vel, dtype=np.float64)
        ang = np.asarray(ang_vel, dtype=np.float64)

        rot_T = rot.T
        lin_local = rot_T @ lin
        ang_local = rot_T @ ang
        gravity_local = rot_T @ np.array([0.0, 0.0, -9.81])

        return np.concatenate([lin_local, ang_local, gravity_local])

    # ------------------------------------------------------------------ #
    #  Вспомогательная логика мира
    # ------------------------------------------------------------------ #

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
        for _ in range(50):
            pos = np.array(
                [
                    rng.uniform(-ROOM_X / 2 + 0.4, ROOM_X / 2 - 0.4),
                    rng.uniform(-ROOM_Y / 2 + 0.4, ROOM_Y / 2 - 0.4),
                    rng.uniform(0.4, ROOM_Z - 0.4),
                ]
            )
            fly_pos = np.asarray(
                p.getBasePositionAndOrientation(self._fly_body, physicsClientId=self.client)[0],
                dtype=np.float64,
            )
            if np.linalg.norm(pos - fly_pos) > 0.8:
                break
        p.resetBasePositionAndOrientation(
            self._target_body, pos.tolist(), [0.0, 0.0, 0.0, 1.0],
            physicsClientId=self.client,
        )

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
