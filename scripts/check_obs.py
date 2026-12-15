"""Проверка информативности наблюдений: зелёная мишень в кадре, обоняние, различение
поз. Кадры рисуются ASCII, чтобы видеть, что вообще попадает в сенсор."""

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


def quat_to_mat(quat):
    x, y, z, w = quat
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def render(env, fly_pos, fly_euler, target_pos, tag):
    quat = p.getQuaternionFromEuler(list(fly_euler))
    p.resetBasePositionAndOrientation(
        env._fly_body, list(fly_pos), list(quat), physicsClientId=env.client
    )
    p.resetBasePositionAndOrientation(
        env._target_body, list(target_pos), [0, 0, 0, 1], physicsClientId=env.client
    )
    rot = quat_to_mat(quat)
    eye = np.array(fly_pos) + rot @ LEFT_EYE_OFFSET
    view = p.computeViewMatrix(
        eye.tolist(), (eye + rot[:, 0]).tolist(), rot[:, 2].tolist()
    )
    proj = p.computeProjectionMatrixFOV(
        fov=CAMERA_FOV, aspect=1, nearVal=CAMERA_NEAR, farVal=CAMERA_FAR
    )
    _, _, rgba, _, _ = p.getCameraImage(
        width=16, height=16, viewMatrix=view, projectionMatrix=proj,
        renderer=p.ER_TINY_RENDERER, physicsClientId=env.client,
    )
    img = np.asarray(rgba).reshape(16, 16, 4).astype(int)
    green = ((img[..., 1] > img[..., 0] + 15) & (img[..., 1] > 45)).sum()
    print(f"--- {tag}: зелёных пикселей (мишень) = {green} ---")
    gray = img[..., :3].mean(axis=2)
    for row in gray:
        print("".join(RAMP[min(int(v / 256 * 10), 9)] for v in row))
    return img


def main() -> None:
    env = DrosophilaFlyEnv(render_mode=None, seed=3)
    env.reset(seed=3)

    print("### мишень прямо перед мухой, дистанции 0.5 / 1.5 / 3.0 м")
    for d in (0.5, 1.5, 3.0):
        render(env, [0, 0, 1.5], [0, 0, 0], [d, 0, 1.5], f"дистанция {d}")
        print()

    print("### обоняние: близко / далеко")
    for dist, label in [(0.3, "близко"), (1.5, "средне"), (3.5, "далеко")]:
        p.resetBasePositionAndOrientation(
            env._target_body, [dist, 0, 1.5], [0, 0, 0, 1], physicsClientId=env.client
        )
        p.resetBasePositionAndOrientation(
            env._fly_body, [0, 0, 1.5], [0, 0, 0, 1], physicsClientId=env.client
        )
        o = env._get_obs()
        print(f"  {label:7s} olfaction={np.round(o['olfaction'], 4)}")

    env.close()
    print("OBS CHECK DONE")


if __name__ == "__main__":
    main()
