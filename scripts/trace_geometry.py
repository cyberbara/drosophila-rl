"""Пошаговая траектория обученной политики: где именно ломается полёт.

Печатает по шагам: курс (nose → цель), скорость (vel → цель), тяга
(горизонтальная составляющая → цель), а также pitch/roll/yaw и дистанцию.
Позволяет увидеть, какой именно компонент управления не соответствует
цели: нос смотрит на цель, а муха летит вбок.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pybullet as p
import torch

from env.fly_env import DrosophilaFlyEnv, _quat_to_matrix
from model.drosophila_brain import DrosophilaBrain


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/best_fly.pt")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--every", type=int, default=25)
    args = ap.parse_args()

    device = torch.device("cpu")
    env = DrosophilaFlyEnv(render_mode=None, seed=31)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    brain = DrosophilaBrain(
        hidden_dim=ckpt.get("hidden_dim", 128),
        n_kenyon=ckpt.get("n_kenyon", 128),
        top_k=ckpt.get("top_k", 16),
        eta=ckpt.get("hebb_eta", 0.05),
    ).to(device)
    brain.load_state_dict(ckpt["model_state_dict"])
    brain.eval()

    for ep in range(args.episodes):
        obs, _ = env.reset()
        hidden = brain.initial_hidden(1, device=device)
        print("=== эпизод %d ===" % ep)
        print(" step |  nose→цель  vel→цель  тяга→цель | pitch  roll  yaw  |"
              " скорость  дист")
        for t in range(args.max_steps):
            ot = {
                k: torch.as_tensor(v, dtype=torch.float32, device=device).unsqueeze(0)
                for k, v in obs.items()
            }
            with torch.no_grad():
                action, _lp, _v, hidden, _mu, _drive = brain.act(
                    ot, hidden, torch.zeros(1, 1, device=device), deterministic=True
                )
            a = action.squeeze(0).cpu().numpy()
            obs, r, term, trunc, info = env.step(a)

            if t % args.every == 0 or t == args.max_steps - 1:
                pos, quat = p.getBasePositionAndOrientation(
                    env._fly_body, physicsClientId=env.client
                )
                vel = p.getBaseVelocity(env._fly_body, physicsClientId=env.client)[0]
                rot = _quat_to_matrix(quat)
                att = env._attitude
                spd = float(np.linalg.norm(vel))
                print(
                    "%5d | %+9.3f %+9.3f %+10.3f | %+5.2f %+5.2f %+5.2f |"
                    " %7.2f %6.2f"
                    % (
                        t,
                        env._heading_alignment(pos, quat),
                        env._velocity_alignment(pos, vel),
                        env._thrust_alignment(pos, quat),
                        att[1], att[0], att[2],
                        spd, env._target_distance(),
                    )
                )
            if term or trunc:
                break
    env.close()


if __name__ == "__main__":
    main()
