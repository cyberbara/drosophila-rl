"""Быстрый смоук-тест среды: проверка наблюдений, шагов, наград, коллизий."""

import numpy as np

from env.fly_env import DrosophilaFlyEnv


def main() -> None:
    env = DrosophilaFlyEnv(render_mode=None, seed=0)
    obs, _ = env.reset(seed=0)
    print("obs shapes:", {k: v.shape for k, v in obs.items()})
    print(
        "vision range: [%.3f, %.3f] nonzero_frac=%.3f"
        % (obs["vision"].min(), obs["vision"].max(), (obs["vision"] > 0.01).mean())
    )
    print("olfaction:", np.round(obs["olfaction"], 4))
    print("proprioception:", np.round(obs["proprioception"], 3))

    rng = np.random.default_rng(0)
    total = 0.0
    terminated_count = 0
    truncated_count = 0
    reached = 0
    episodes = 0
    for i in range(300):
        action = rng.uniform(-1.0, 1.0, size=4).astype(np.float32)
        obs, r, term, trunc, info = env.step(action)
        total += r
        if info.get("reached_target"):
            reached += 1
        if term or trunc:
            terminated_count += int(term)
            truncated_count += int(trunc)
            episodes += 1
            env.reset()
        if i < 3 or (term or trunc) and episodes <= 3:
            print(
                "step %3d r=%+.3f term=%s trunc=%s dist=%.2f"
                % (i, r, term, trunc, info.get("distance", -1))
            )
    print(
        "300 random steps: total_reward=%.2f episodes=%d terminated=%d truncated=%d reached=%d"
        % (total, episodes, terminated_count, truncated_count, reached)
    )
    env.close()
    print("SMOKE OK")


if __name__ == "__main__":
    main()
