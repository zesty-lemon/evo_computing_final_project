import time

import minigrid
import numpy as np
from minigrid.wrappers import ImgObsWrapper
from numpy._typing import NDArray

from config.environment_constants import CHEESE_TYPE_CODE, WALL_TYPE_CODE
from config.individual_constants import N_VISION, LEFT_CHEESE, CENTER_CHEESE, CENTER_WALL, LEFT_WALL, RIGHT_CHEESE, \
    RIGHT_WALL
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


def get_sensor_signal_values(obs: dict) -> NDArray[np.float64]:
    """
    Convert one MiniGrid observation into the mouse's vision input vector.

    obs is the dict returned by env.reset() / env.step()

    The view is split into three vertical strips, left / center / right, and
    each strip is reduced to two scalars by eye_to_wall_cheese_signal():
    how close the nearest cheese is and how close the nearest wall is, each
    in [0, 1] with 0 = nothing seen and larger = closer.

    Returns a float array of length N_VISION ordered by the index constants
    in config.individual_constants (LEFT_CHEESE, LEFT_WALL, CENTER_CHEESE,
    CENTER_WALL, RIGHT_CHEESE, RIGHT_WALL).
    """
    types = obs["image"][:, :, 0]

    # shape is correct, think of printing an image column by column
    left_eye = types[0:3]
    center_eye = types[3]
    right_eye = types[4:7]

    left_eye_signals = eye_to_wall_cheese_signal(left_eye)
    center_eye_signals = eye_to_wall_cheese_signal(center_eye)
    right_eye_signals = eye_to_wall_cheese_signal(right_eye)

    signals = np.zeros(N_VISION)

    signals[LEFT_CHEESE] = left_eye_signals[0]
    signals[LEFT_WALL] = left_eye_signals[1]
    signals[CENTER_CHEESE] = center_eye_signals[0]
    signals[CENTER_WALL] = center_eye_signals[1]
    signals[RIGHT_CHEESE] = right_eye_signals[0]
    signals[RIGHT_WALL] = right_eye_signals[1]

    return signals

def eye_to_wall_cheese_signal(eye: NDArray[np.integer]) -> tuple[float, float]:
    """
    Turn one eye strip into two scalar signals: (cheese, wall).

    Each signal is in [0, 1]: 0 means nothing seen, and the signal grows
    as the nearest matching cell gets closer (1.0 = in the mouse's row).
    Accepts a 1-D center eye (one column) as well as a 2-D strip.
    """
    eye_arr = np.atleast_2d(eye) # (1, depth) for a 1-D center eye
    n_depth = eye_arr.shape[1]
    cheese_depth = -1
    wall_depth = -1

    # Find the closest cheese and closest wall across all columns of this eye
    for column in eye_arr:
        for depth in range(n_depth):
            if column[depth] == CHEESE_TYPE_CODE and depth > cheese_depth:
                cheese_depth = depth
            if column[depth] == WALL_TYPE_CODE and depth > wall_depth:
                wall_depth = depth

    closest_cheese_signal = 0.0
    closest_wall_signal = 0.0

    if cheese_depth > -1:
        closest_cheese_signal = (cheese_depth + 1) / n_depth
    if wall_depth > -1:
        closest_wall_signal = (wall_depth + 1) / n_depth

    return closest_cheese_signal, closest_wall_signal

if __name__ == "__main__":
    run_demo()
