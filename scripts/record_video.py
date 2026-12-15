"""Запись превью-видео полёта обученной мухи с внешней камеры.

Как работает:
  * камера стоит в центре комнаты и смотрит на муху — сцена всегда
    в кадре (камера «сзади» упиралась в стену комнаты 4×4×3 м);
  * на время съёмки кадра создаётся «маячок» — тело без физики и без
    столкновений, визуально копирующее муху (жёлтый шар). Реальный
    радиус мухи 2 см, на таком расстоянии это точка в пиксель;
  * осветление сцены применяется только на время кадра и сразу
    откатывается: цвета стен видны и самой мухе (её камеры 16×16),
    поэтому постоянная смена цвета изменила бы вход CNN;
  * HUD поверх кадра: награда, дистанция до цели, число целей.

Запуск:
    PYTHONPATH=. .venv/bin/python scripts/record_video.py --episodes 3
Результат:
    ~/Hermes/drosophila-rl/preview/flight.mp4
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
import pybullet as p
import torch

from env.fly_env import DrosophilaFlyEnv
from model.drosophila_brain import DrosophilaBrain

WIDTH, HEIGHT = 960, 600
FPS = 30

# Мини-шрифт 5x7 для каждого символа ASCII.
FONT = {
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    "3": ["11111", "00010", "00100", "00010", "00001", "10001", "01110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
    ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
    "-": ["00000", "00000", "00000", "01110", "00000", "00000", "00000"],
    "+": ["00000", "00100", "00100", "11111", "00100", "00100", "00000"],
    ":": ["00000", "01100", "01100", "00000", "01100", "01100", "00000"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
    "=": ["00000", "00000", "11111", "00000", "11111", "00000", "00000"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "r": ["00000", "00000", "01110", "10000", "10000", "10000", "10000"],
    "e": ["00000", "00000", "01110", "10001", "11111", "10000", "01110"],
    "w": ["00000", "00000", "10001", "10101", "10101", "11011", "10001"],
    "d": ["00001", "00001", "01111", "10001", "10001", "10001", "01111"],
    "i": ["00100", "00000", "01100", "00100", "00100", "00100", "01110"],
    "t": ["01000", "11111", "01000", "01000", "01000", "01001", "00110"],
    "s": ["00000", "00000", "01111", "10000", "01110", "00001", "11110"],
    "l": ["01100", "00100", "00100", "00100", "00100", "00100", "01110"],
    "n": ["00000", "00000", "01110", "10001", "10001", "10001", "10001"],
    "a": ["00000", "00000", "01110", "00001", "01111", "10001", "01111"],
    "c": ["00000", "00000", "01110", "10001", "10000", "10001", "01110"],
    "o": ["00000", "00000", "01110", "10001", "10001", "10001", "01110"],
    "m": ["00000", "00000", "11010", "10101", "10101", "10101", "10101"],
    "p": ["00000", "00000", "11110", "10001", "11110", "10000", "10000"],
    "u": ["00000", "00000", "10001", "10001", "10001", "10011", "01101"],
    "g": ["00000", "00000", "01111", "10001", "01111", "00001", "01110"],
    "h": ["00000", "00000", "10001", "11110", "10001", "10001", "10001"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "y": ["00000", "00000", "10001", "10001", "01111", "00001", "01110"],
    "f": ["00110", "01000", "11111", "01000", "01000", "01000", "01000"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "b": ["10000", "10000", "10000", "11110", "10001", "10001", "11110"],
    "v": ["00000", "00000", "10001", "10001", "10001", "01010", "00100"],
    "k": ["10000", "10010", "10100", "11000", "10100", "10010", "10001"],
    "j": ["00100", "00000", "01100", "00100", "00100", "10100", "01000"],
    "x": ["00000", "00000", "10001", "01010", "00100", "01010", "10001"],
    "z": ["00000", "00000", "11111", "00010", "00100", "01000", "11111"],
    "(": ["00010", "00100", "01000", "01000", "01000", "00100", "00010"],
    ")": ["01000", "00100", "00010", "00010", "00010", "00100", "01000"],
    "C": ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
    "N": ["10001", "11001", "11001", "10101", "10011", "10011", "10001"],
    "G": ["01110", "10001", "10000", "10111", "10001", "10001", "01111"],
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
}


def draw_text(img: np.ndarray, lines, x: int, y: int) -> None:
    """Текст (bitmap 5x7) с тёмной обводкой — читается на любом фоне."""
    # Тёмная полупрозрачная подложка: на освещённой стене белый текст с
    # обводкой терялся, цифры HUD было не разобрать.
    panel_h = 9 * len(lines) + 8
    panel_w = 6 * max((len(ch) for ch in lines), default=0) + 8
    region = img[y : y + panel_h, x : x + panel_w].astype(np.float32)
    region *= 0.35
    img[y : y + panel_h, x : x + panel_w] = region.astype(np.uint8)

    for dx, dy, color in ((-1, -1, (25, 25, 25)), (1, 1, (25, 25, 25)),
                          (0, 0, (255, 255, 255))):
        cy = y + dy
        for ch in lines:
            cx = x + dx
            for c in ch:
                glyph = FONT.get(c, FONT[" "])
                for ry, row in enumerate(glyph):
                    for rx, bit in enumerate(row):
                        if bit == "1":
                            py, px = cy + ry, cx + rx
                            if 0 <= py < img.shape[0] and 0 <= px < img.shape[1]:
                                img[py, px] = color
                cx += 6
            cy += 9


def brighten_scene(env):
    """Временное осветление сцены; возвращает функцию отката."""
    original = []

    def recolor(body, rgba):
        info = p.getVisualShapeData(body, physicsClientId=env.client)
        orig = list(info[0][-1]) if info and info[0] else [1, 1, 1, 1]
        original.append((body, orig))
        p.changeVisualShape(body, -1, rgbaColor=rgba, physicsClientId=env.client)

    for body in env._wall_bodies:
        recolor(body, [0.60, 0.58, 0.56, 1.0])
    for body in env._column_bodies:
        recolor(body, [0.22, 0.32, 0.72, 1.0])
    recolor(env._target_body, [0.05, 1.00, 0.15, 1.0])

    def restore() -> None:
        for body, rgba in original:
            p.changeVisualShape(body, -1, rgbaColor=rgba,
                                physicsClientId=env.client)

    return restore


def make_marker(env):
    """Создаёт «маячок» — визуальный шар без физики, копирующий муху."""
    shape = p.createCollisionShape(
        p.GEOM_SPHERE, radius=0.001, physicsClientId=env.client
    )
    visual = p.createVisualShape(
        p.GEOM_SPHERE, radius=0.10, rgbaColor=[1.0, 0.82, 0.10, 1.0],
        physicsClientId=env.client,
    )
    return p.createMultiBody(
        baseMass=0.0,
        baseCollisionShapeIndex=shape,
        baseVisualShapeIndex=visual,
        basePosition=[0.0, 0.0, -10.0],
        physicsClientId=env.client,
    )


def camera_view(target: np.ndarray, goal: np.ndarray | None = None):
    """Камера в центре комнаты, смотрит на муху (сцена всегда в кадре).

    Если известна цель, камера наводится на точку МЕЖДУ мухой и целью и
    берёт широкий угол обзора: иначе зелёная цель уходит за край кадра,
    и в превью не видно, к чему муха летит.
    """
    if goal is not None:
        # точка фокуса — середина отрезка «муха → цель»
        focus = 0.5 * (np.asarray(target) + np.asarray(goal))
        # камера сбоку-сверху относительно направления на цель
        d = np.asarray(goal) - np.asarray(target)
        d[2] = 0.0
        norm = float(np.linalg.norm(d))
        if norm > 1e-6:
            d = d / norm
        else:
            d = np.array([1.0, 0.0, 0.0])
        side = np.array([-d[1], d[0], 0.0])
        eye = focus + side * 1.55 + np.array([0.0, 0.0, 1.05])
    else:
        focus = np.asarray(target, dtype=np.float64)
        eye = np.array(
            [focus[0] * 0.30 + 1.30, focus[1] * 0.30 - 1.30, 2.60],
            dtype=np.float64,
        )
    eye = np.asarray(eye, dtype=np.float64)
    eye[0] = float(np.clip(eye[0], -1.55, 1.55))
    eye[1] = float(np.clip(eye[1], -1.55, 1.55))
    view = p.computeViewMatrix(
        cameraEyePosition=eye.tolist(),
        cameraTargetPosition=np.asarray(focus, dtype=np.float64).tolist(),
        cameraUpVector=[0.0, 0.0, 1.0],
    )
    proj = p.computeProjectionMatrixFOV(
        fov=95.0, aspect=WIDTH / HEIGHT, nearVal=0.05, farVal=20.0
    )
    return view, proj


def shoot(env, marker: int, fly_pos: np.ndarray,
          goal_pos: np.ndarray | None = None) -> np.ndarray:
    """Один кадр: маячок на месте мухи, осветление, рендер, откат."""
    p.resetBasePositionAndOrientation(
        marker, fly_pos.tolist(), [0.0, 0.0, 0.0, 1.0],
        physicsClientId=env.client,
    )
    restore = brighten_scene(env)
    view, proj = camera_view(fly_pos, goal_pos)
    _, _, rgba, _, _ = p.getCameraImage(
        width=WIDTH,
        height=HEIGHT,
        viewMatrix=view,
        projectionMatrix=proj,
        renderer=p.ER_BULLET_HARDWARE_OPENGL,
    )
    restore()
    frame = np.asarray(rgba, dtype=np.uint8)[:, :, :3].copy()
    return frame


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/best_fly.pt")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--out", default="preview/flight.mp4")
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()

    device = torch.device("cpu")
    env = DrosophilaFlyEnv(render_mode=None, seed=args.seed)

    if not os.path.exists(args.checkpoint):
        print("Чекпоинт не найден:", args.checkpoint)
        sys.exit(1)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    brain = DrosophilaBrain(
        hidden_dim=ckpt.get("hidden_dim", 128),
        n_kenyon=ckpt.get("n_kenyon", 128),
        top_k=ckpt.get("top_k", 16),
        eta=ckpt.get("hebb_eta", 0.05),
    ).to(device)
    brain.load_state_dict(ckpt["model_state_dict"])
    brain.eval()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tmpdir = tempfile.mkdtemp(prefix="flyframes_")
    frame_paths = []
    frame_no = 0
    marker = make_marker(env)

    for ep in range(args.episodes):
        obs, _ = env.reset()
        brain.reset_episode()
        hidden = brain.initial_hidden(1, device=device)
        prev_r = 0.0
        total = 0.0
        reached = 0
        for _ in range(args.max_steps):
            ot = {
                k: torch.as_tensor(v, dtype=torch.float32, device=device).unsqueeze(0)
                for k, v in obs.items()
            }
            mod = torch.tensor(
                [[float(np.clip(prev_r, -1.0, 1.0))]], dtype=torch.float32, device=device
            )
            with torch.no_grad():
                action, _lp, _v, hidden, _mu, _drive = brain.act(
                    ot, hidden, mod, deterministic=True
                )
            a = action.squeeze(0).cpu().numpy()
            obs, r, term, trunc, info = env.step(a)
            prev_r = r
            total += r
            if info.get("reached_target", False):
                reached += 1

            pos = np.asarray(
                p.getBasePositionAndOrientation(
                    env._fly_body, physicsClientId=env.client
                )[0],
                dtype=np.float64,
            )
            goal_pos = np.asarray(
                p.getBasePositionAndOrientation(
                    env._target_body, physicsClientId=env.client
                )[0],
                dtype=np.float64,
            )
            frame = shoot(env, marker, pos, goal_pos)

            draw_text(
                frame,
                [
                    "reward: %+7.2f" % total,
                    "dist: %5.2f m" % float(info.get("distance", 0.0)),
                    "targets: %d   ep: %d/%d"
                    % (reached, ep + 1, args.episodes),
                    "Drosophila-RL   CNN + Hebb + GRU   PPO",
                ],
                x=14,
                y=14,
            )
            path = os.path.join(tmpdir, "f%05d.png" % frame_no)
            frame_no += 1
            from PIL import Image  # noqa: E402

            Image.fromarray(frame).save(path)
            frame_paths.append(path)

            if term or trunc:
                break

    env.close()

    print("Склеиваем %d кадров..." % len(frame_paths))
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", str(FPS),
            "-i", os.path.join(tmpdir, "f%05d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            args.out,
        ],
        check=True,
        capture_output=True,
    )
    print("Готово:", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
