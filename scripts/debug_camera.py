"""Диагностика камеры: что реально попадает в 16x16 кадр (ASCII-визуализация)."""

import numpy as np
import pybullet as p

from env.fly_env import (
    CAMERA_FAR,
    CAMERA_FOV,
    CAMERA_NEAR,
    LEFT_EYE_OFFSET,
    RIGHT_EYE_OFFSET,
    DrosophilaFlyEnv,
)

RAMP = " .:-=+*#%@"


def show(img: np.ndarray, title: str) -> None:
    print(f"--- {title} ---")
    gray = img.mean(axis=2) / 255.0
    for row in gray:
        print("".join(RAMP[min(int(v * 10), 9)] for v in row))
    rgb = img[..., :3].reshape(-1, 3).mean(axis=0)
    print(f"mean RGB: {rgb.round(1)}  min={img[...,:3].min()} max={img[...,:3].max()}")


def main() -> None:
    env = DrosophilaFlyEnv(render_mode=None, seed=3)
    env.reset(seed=3)

    def render(fly_pos, fly_euler, target_pos, renderer, tag):
        quat = p.getQuaternionFromEuler(list(fly_euler))
        p.resetBasePositionAndOrientation(
            env._fly_body, list(fly_pos), list(quat), physicsClientId=env.client
        )
        p.resetBasePositionAndOrientation(
            env._target_body, list(target_pos), [0, 0, 0, 1], physicsClientId=env.client
        )
        rot = np.array(
            [
                [1 - 2 * (quat[1] ** 2 + quat[2] ** 2), 2 * (quat[0] * quat[1] - quat[2] * quat[3]), 2 * (quat[0] * quat[2] + quat[1] * quat[3])],
                [2 * (quat[0] * quat[1] + quat[2] * quat[3]), 1 - 2 * (quat[0] ** 2 + quat[2] ** 2), 2 * (quat[1] * quat[2] - quat[0] * quat[3])],
                [2 * (quat[0] * quat[2] - quat[1] * quat[3]), 2 * (quat[1] * quat[2] + quat[0] * quat[3]), 1 - 2 * (quat[0] ** 2 + quat[1] ** 2)],
            ]
        )
        offset = LEFT_EYE_OFFSET
        eye = np.array(fly_pos) + rot @ offset
        view = p.computeViewMatrix(
            eye.tolist(), (eye + rot[:, 0]).tolist(), rot[:, 2].tolist()
        )
        proj = p.computeProjectionMatrixFOV(
            fov=CAMERA_FOV, aspect=1, nearVal=CAMERA_NEAR, farVal=CAMERA_FAR
        )
        _, _, rgba, _, _ = p.getCameraImage(
            width=16, height=16, viewMatrix=view, projectionMatrix=proj,
            renderer=renderer, physicsClientId=env.client,
        )
        img = np.asarray(rgba).reshape(16, 16, 4).astype(int)
        show(img, f"{tag} renderer={renderer} fly={fly_pos} euler={fly_euler}")
        return img

    for renderer, name in [(p.ER_TINY_RENDERER, "tiny"), (p.ER_BULLET_HARDWARE_OPENGL, "gl")]:
        a = render([0, 0, 1.5], [0, 0, 0], [1.0, 0.0, 1.5], renderer, f"{name} цель прямо")
        b = render([0, 0, 1.5], [0, 0, np.pi / 2], [1.0, 0.0, 1.5], renderer, f"{name} поворот 90")
        print("mean |diff| между кадрами: %.5f\n" % np.abs(a - b).mean())

    env.close()


if __name__ == "__main__":
    main()
