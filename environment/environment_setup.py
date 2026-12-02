import argparse

import numpy as np
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Ball
from minigrid.minigrid_env import MiniGridEnv
from numpy._typing import NDArray

from config.environment_constants import (
    MAX_STEPS, N_CHEESE, REWARD_ENERGY,
    MIN_ENERGY_CAPACITY, CAPACITY_PER_SIZE,
    METABOLIC_COST, MOVE_COST, SIZE_COST_OFFSET,
    CHEESE_TYPE_CODE, WALL_TYPE_CODE,
)
from config.individual_constants import N_VISION, LEFT_CHEESE, LEFT_WALL, CENTER_WALL, CENTER_CHEESE, RIGHT_CHEESE, \
    RIGHT_WALL

"""
This class is a wrapper that sits around the MiniGrid environment

Much of the MiniGrid functionality is not used in this project, this wrapper
provides a simplistic interface with which to interact with the simulation

"""
class Cheese(Ball):
    """A yellow ball the mouse is allowed to walk onto"""

    def __init__(self):
        super().__init__("yellow")

    def can_overlap(self):
        # built - in Ball blocks movement
        # overrides method to always return True
        return True


class MouseCheeseEnv(MiniGridEnv):
    """Mouse + randomly placed cheese."""

    def __init__(self, env_grid_size=20, n_cheese=N_CHEESE, max_steps=MAX_STEPS, **kwargs):
        self.n_cheese = n_cheese
        self.individuals_energy = 0.0
        self.body_size = 0.5
        self.energy_capacity = energy_capacity(self.body_size)
        self.cells_moved = 0    # steps this episode where the mouse changed cells
        self.cheese_eaten = 0

        # Environment Setup
        super().__init__(
            mission_space=MissionSpace(mission_func=lambda: "eat the cheese"),
            grid_size=env_grid_size,
            max_steps=max_steps,
            see_through_walls=True,
            **kwargs,
        )

    def _gen_grid(self, width, height):
        self.grid = Grid(width, height)
        self.grid.wall_rect(0, 0, width, height)

        # Mouse starts in the top-left corner, facing right.
        self.agent_pos = np.array((1, 1))
        self.agent_dir = 0

        # Scatter cheese on random empty cells.
        for _ in range(self.n_cheese):
            self.place_obj(Cheese())

        self.mission = "eat the cheese"

    def reset(self, *, body_size: float = 0.5, **kwargs):
        """
        Start a new episode for a mouse of the given body size (in [0, 1]).

        The mouse starts at full energy, and its capacity and costs for the
        whole episode are set from body_size. Always pass the individual's
        body size; the 0.5 default exists only for quick demos.

        The cheese is also reset during this process automatically
        """
        self.body_size = body_size
        self.energy_capacity = energy_capacity(body_size)
        self.individuals_energy = self.energy_capacity
        self.cells_moved = 0
        self.cheese_eaten = 0

        return super().reset(**kwargs)

    def step(self, action):
        # Only allow turn left / turn right / forward (actions 0, 1, 2).
        # super().step(action) runs the action command through MiniGrid environment

        """
        Actions:
        0: Turn Left
        1: Turn Right
        2: Go Forward
        3: Pick Up
        4: Drop
        5: Toggle
        6: Done
        3,4,5,6 are not used here
        """

        position_before = tuple(self.agent_pos)
        obs, reward, terminated, truncated, info = super().step(action)
        moved = tuple(self.agent_pos) != position_before

        # basal cost of existing for one step
        self.individuals_energy -= basal_cost(self.body_size)

        # extra cost only when the mouse actually changed cells
        # (walking into a wall or turning is free beyond the basal cost)
        if moved:
            self.individuals_energy -= move_cost(self.body_size)
            self.cells_moved += 1

        # If the mouse is standing on cheese, eat it.
        cell = self.grid.get(*self.agent_pos)
        if isinstance(cell, Cheese):
            # replace current cell with nothing and add energy to mouse ("Eat" it)
            self.grid.set(*self.agent_pos, None)
            # energy can't go above the mouse's capacity; any excess is wasted
            self.individuals_energy = min(self.individuals_energy + REWARD_ENERGY,
                                          self.energy_capacity)
            self.cheese_eaten = self.cheese_eaten+1

            # built-in reward flag only used for logging
            reward = 1.0

        if self.individuals_energy <= 0:
            terminated = True

        info["energy"] = self.individuals_energy
        return obs, reward, terminated, truncated, info

    def sense(self) -> tuple[float, NDArray[np.float64]]:
        """
        What the mouse perceives right now: (energy, vision).

        Builds a fresh observation from the current grid, so it never reflects
        a stale view. energy is the raw current energy; vision is the length
        N_VISION float array ordered by the index constants in
        config.individual_constants (LEFT_CHEESE, LEFT_WALL, ..., RIGHT_WALL).
        """
        obs = self.gen_obs()
        sensor_signals = get_sensor_signal_values(obs)
        return self.individuals_energy, sensor_signals


# ----- Body Size Effects -----
# Shared by the environment (costs, capacity) and Individual (energy sensor).

def size_cost_factor(body_size: float) -> float:
    """Cost multiplier for a mouse of this size: 0.5 at size 0, 1.5 at size 1."""
    return SIZE_COST_OFFSET + body_size

def energy_capacity(body_size: float) -> float:
    """Maximum (and starting) energy for a mouse of this size."""
    return MIN_ENERGY_CAPACITY + CAPACITY_PER_SIZE * body_size

def basal_cost(body_size: float) -> float:
    """Energy lost every step just for being alive."""
    return METABOLIC_COST * size_cost_factor(body_size)

def move_cost(body_size: float) -> float:
    """Extra energy lost on a step where the mouse actually changes cells."""
    return MOVE_COST * size_cost_factor(body_size)


# ----- Helper Methods -----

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