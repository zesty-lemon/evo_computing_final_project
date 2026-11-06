import argparse

import numpy as np
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Ball
from minigrid.minigrid_env import MiniGridEnv

from config.environment_constants import STARTING_ENERGY, METABOLIC_COST, REWARD_ENERGY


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

    def __init__(self, size=20, n_cheese=6, max_steps=100, **kwargs):
        self.n_cheese = n_cheese
        self.energy = 0.0

        # Environment Setup
        super().__init__(
            mission_space=MissionSpace(mission_func=lambda: "eat the cheese"),
            grid_size=size,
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

    def reset(self, **kwargs):
        self.energy = STARTING_ENERGY
        return super().reset(**kwargs)

    def step(self, action):
        # Only allow turn left / turn right / forward (actions 0, 1, 2).
        # super().step(action) runs the action command through MiniGrid environment
        obs, reward, terminated, truncated, info = super().step(action)

        self.energy -= METABOLIC_COST  # basal cost of existing for one step

        # If the mouse is standing on cheese, eat it.
        cell = self.grid.get(*self.agent_pos)
        if isinstance(cell, Cheese):
            # replace current cell with nothing and add energy to mouse ("Eat" it)
            self.grid.set(*self.agent_pos, None)
            self.energy += REWARD_ENERGY

            # built-in reward flag only used for logging
            reward = 1.0

        if self.energy <= 0:
            terminated = True

        info["energy"] = self.energy
        return obs, reward, terminated, truncated, info

