import numpy as np

from environment.environment_setup import MouseCheeseEnv


def run_demo(headless: bool = False, steps: int = 60, seed: int = 0,
             size: int = 20, n_cheese: int = 6, max_steps: int = 100,
             frame_dir: str = "junk_temp"):
    """
    Run one episode with a random mouse and return the env so you can
    inspect it afterwards (env.grid, env.agent_pos, env.energy, ...).

    headless  : if True, don't open a window; save first/middle/last frames as PNGs
    steps     : how many random actions to take at most
    seed      : seeds both the cheese placement and the random actions
    """
    env = MouseCheeseEnv(size=size, n_cheese=n_cheese, max_steps=max_steps,
                         render_mode="rgb_array" if headless else "human")
    obs, info = env.reset(seed=seed)
    rng = np.random.default_rng(seed)

    print(f"grid: {env.width}x{env.height}, agent view: {obs['image'].shape}")

    frames = []
    for t in range(steps):
        action = rng.integers(0, 3)  # 0=left, 1=right, 2=forward
        obs, reward, terminated, truncated, info = env.step(action)

        if reward > 0:
            print(f"step {t:3d}: ate cheese!  energy={info['energy']:.1f}")

        if headless:
            frames.append(env.render())
        else:
            env.render()

        if terminated or truncated:
            print(f"episode over at step {t} (energy={info['energy']:.1f})")
            break

    print(f"final energy: {env.energy:.1f}")
    env.close()

    if headless and frames:
        import pygame
        for i in (0, len(frames) // 2, len(frames) - 1):
            surf = pygame.surfarray.make_surface(np.transpose(frames[i], (1, 0, 2)))
            path = f"{frame_dir}/frame_{i:03d}.png"
            pygame.image.save(surf, path)
            print("saved", path)

    return env


if __name__ == "__main__":
    run_demo()
