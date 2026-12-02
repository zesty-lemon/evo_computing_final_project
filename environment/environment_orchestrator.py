from typing import List

import pygame
from tqdm import tqdm

from config.environment_constants import MAX_STEPS, N_CHEESE, GRID_SIZE
from environment.environment_setup import MouseCheeseEnv
from representations.individual import Individual

def compute_fitness(env: MouseCheeseEnv) -> float:
    """
    Fitness of the episode that just ended in env:

        steps_survived + final_energy / energy_capacity

    Survival dominates. The energy fraction is in [0, 1], so it only breaks
    ties between mice that survived equally long, and it doesn't reward big
    mice just for having a bigger energy store.
    """
    steps_survived = env.step_count
    energy_fraction = max(env.individuals_energy, 0.0) / env.energy_capacity
    return steps_survived + energy_fraction


def compute_speed(env: MouseCheeseEnv) -> float:
    """
    Speed descriptor of the episode that just ended in env, in [0, 1]:

        cells actually moved / steps survived

    Only real movement counts: turning, or pressing forward into a wall,
    is not "fast". Dividing by steps survived (not max_steps) keeps speed
    about how the mouse moves rather than how long it lived.
    """
    return env.cells_moved / env.step_count


def compute_descriptors(individual: Individual, env: MouseCheeseEnv) -> tuple[float, float]:
    """MAP-Elites behavior descriptors: (body_size, speed), each in [0, 1]."""
    return individual.get_body_size(), compute_speed(env)


def run_simulation_for_individual(individual: Individual,
                                  env: MouseCheeseEnv):
    """
    Run one episode on a new random map until the mouse starves or
    env.max_steps is reached, then store the episode's fitness and descriptors on the individual.
    Resets the environment before running
    """
    env.reset(body_size=individual.get_body_size())

    # At each step feed environment info into individual and get next action
    while True:
        # sense current environment
        energy, sensor_values = env.sense()

        # get next action based on input from sensors
        action = individual.get_next_action(energy, sensor_values)

        # take action in the environment
        obs, reward, terminated, truncated, info = env.step(action)

        # stop if the mouse dies or simulation cut short
        if terminated or truncated:
            break

    individual.fitness = compute_fitness(env)
    individual.descriptors = compute_descriptors(individual, env)

    return env


def run_simulation_on_population(population: List[Individual], env: MouseCheeseEnv):

    for individual in tqdm(population, desc="Simulating population", unit="individuals"):
        run_simulation_for_individual(individual=individual,
                                      env=env)



def run_demo_simulation_for_single_individual(individual: Individual = None,
                                              size: int = GRID_SIZE,
                                              n_cheese: int = N_CHEESE,
                                              max_steps: int = MAX_STEPS,
                                              window_caption: str = None):
    """
    Run an end to end demo of an individual inside a new environment with random cheese placement

    If no individual specified, create a new random one and simulate its behavior
    :param individual:
    :param size:
    :param n_cheese:
    :param max_steps:
    :return:
    """
    if individual is None:
        individual = Individual()

    # Setup a blank environment
    env = MouseCheeseEnv(env_grid_size=size, n_cheese=n_cheese, max_steps=max_steps,
                         render_mode="human")
    env.reset(body_size=individual.get_body_size())

    # At each step feed environment info into individual and get next action
    while True:
        # sense current environment
        energy, sensor_values = env.sense()

        # get next action based on input from sensors
        action = individual.get_next_action(energy, sensor_values)

        # take action in the environment
        obs, reward, terminated, truncated, info = env.step(action)

        env.render()

        # optionally caption the window
        if window_caption is not None:
            pygame.display.set_caption(window_caption)

        if terminated or truncated:
            break

    individual.fitness = compute_fitness(env)
    individual.descriptors = compute_descriptors(individual, env)

    print(f"body size: {individual.get_body_size():.2f}, "
          f"speed: {individual.descriptors[1]:.2f}, "
          f"steps survived: {env.step_count}, "
          f"final energy: {env.individuals_energy:.1f} / {env.energy_capacity:.1f}, "
          f"fitness: {individual.fitness:.2f}")
    env.close()