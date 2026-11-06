import time

import minigrid
import numpy as np
from minigrid.wrappers import ImgObsWrapper

from environment.environment_setup import MouseCheeseEnv

# One character per object-type code (see minigrid.core.constants.OBJECT_TO_IDX)
SYMBOLS = {0: "?", 1: ".", 2: "#", 6: "C"}   # unseen, empty, wall, cheese (ball)


def show_view(image: np.ndarray, direction: int) -> None:
    """
    Method Written by Claude Code
    """
    """
    Print the mouse's 7x7 field of view as a little ASCII picture.

    image is obs["image"], indexed [x, y, channel]. x runs left->right across
    the view, y runs top->bottom with the mouse at the bottom-center cell
    (x=3, y=6) facing "up". We loop y then x so the printout matches the
    rendered window instead of appearing rotated.
    """
    types = image[:, :, 0]
    width, height = types.shape
    facing = ["east", "south", "west", "north"][direction]
    print(f"view (facing {facing}), '^' is the mouse, 'C' is cheese, '#' is wall:")
    for y in range(height):
        row = []
        for x in range(width):
            if x == width // 2 and y == height - 1:
                row.append("^")
            else:
                row.append(SYMBOLS.get(int(types[x, y]), str(types[x, y])))
        print("   " + " ".join(row))
    print()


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

        # Split full view into left, center, right eyes
        # obs["image"] is automatically rotated by MiniGrid and is from the mouses point of view
        # layers are type, color, state. Type is type of object, i.e Ball or Wall
        # anything other than type can be discarded
        types = obs["image"][:, :, 0]

        # shape is correct, think of printing an image column by column
        left_eye = types[0:3]
        center_eye = types[3]
        right_eye = types[4:7]

        show_view(obs["image"], obs["direction"])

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
