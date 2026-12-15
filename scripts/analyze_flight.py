"""Что именно делает политика во время полёта: курс, скорость, подлёт.

Считает по каждому шагу средние значения, которые реально формируют
награду: выравнивание курса (heading), выравнивание скорости (velocity),
скорость, дистанцию до цели. Сравнивает random и обученную политику.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from env.fly_env import DrosophilaFlyEnv
from model.drosophila_brain import DrosophilaBrain


def run(env, policy, episodes, max_steps, device):
    stats = {
        "heading": [], "velocity": [], "speed": [],
        "dist": [], "yaw": [], "pitch": [], "thrust": [],
    }
    targets = 0
    for _ in range(episodes):
        obs, _ = env.reset()
        hidden = None
        brain = None
        prev_r = 0.0
        if policy is not None:
            brain = policy
            hidden = brain.initial_hidden(1, device=device)
        for _ in range(max_steps):
            if brain is not None:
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
            else:
                a = np.random.uniform(-1, 1, size=4).astype(np.float32)

            obs, r, term, trunc, info = env.step(a)
            prev_r = r
            if info.get("reached_target", False):
                targets += 1
            stats["dist"].append(float(info.get("distance", 0.0)))
            pos_now, quat_now = __import__("pybullet").getBasePositionAndOrientation(
                env._fly_body, physicsClientId=env.client
            )
            lv, _av = __import__("pybullet").getBaseVelocity(
                env._fly_body, physicsClientId=env.client
            )
            stats["heading"].append(
                env._heading_alignment(np.asarray(pos_now), quat_now))
            stats["velocity"].append(
                env._velocity_alignment(np.asarray(pos_now), lv))
            stats["speed"].append(float(np.linalg.norm(lv)))
            stats["yaw"].append(float(a[1]))
            stats["pitch"].append(float(a[3]))
            stats["thrust"].append(float(a[0]))
            if term or trunc:
                if brain is not None:
                    brain.reset_episode()
                break
    return {k: float(np.mean(v)) if v else 0.0 for k, v in stats.items()}, targets


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/best_fly.pt")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=600)
    args = ap.parse_args()

    device = torch.device("cpu")
    env = DrosophilaFlyEnv(render_mode=None, seed=11)

    print("== random ==")
    rnd, t = run(env, None, args.episodes, args.max_steps, device)
    print("  heading %+.3f  velocity %+.3f  скорость %.3f  дист %.2f"
          % (rnd["heading"], rnd["velocity"], rnd["speed"], rnd["dist"]))

    if os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        brain = DrosophilaBrain(
            hidden_dim=ckpt.get("hidden_dim", 128),
            n_kenyon=ckpt.get("n_kenyon", 128),
            top_k=ckpt.get("top_k", 16),
            eta=ckpt.get("hebb_eta", 0.05),
        ).to(device)
        brain.load_state_dict(ckpt["model_state_dict"])
        brain.eval()
        print("== trained ==")
        tr, t = run(env, brain, args.episodes, args.max_steps, device)
        print("  heading %+.3f  velocity %+.3f  скорость %.3f  дист %.2f  целей %d"
              % (tr["heading"], tr["velocity"], tr["speed"], tr["dist"], t))
        print("  yaw %+.3f  pitch %+.3f  тяга %+.3f"
              % (tr["yaw"], tr["pitch"], tr["thrust"]))

    env.close()


if __name__ == "__main__":
    main()
