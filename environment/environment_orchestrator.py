from typing import List

import numpy as np
from tqdm import tqdm

from environment.environment_setup import MouseCheeseEnv
from representations.individual import Individual

def run_simulation_for_individual(individual: Individual,
                                  env: MouseCheeseEnv,
                                  seed: int = 0,
                                  steps: int = 60):

    obs, info = env.reset(seed=seed)

    print(f"grid: {env.width}x{env.height}, agent view: {obs['image'].shape}")

    frames = []
    # At each step feed environment info into individual and get next action
    for t in range(steps):
        # sense current environment
        energy, sensor_values = env.sense()

        # get next action based on input from sensors
        action = individual.get_next_action(energy, sensor_values)

        # take action in the environment
        obs, reward, terminated, truncated, info = env.step(action)

        # stop if the mouse dies or simulation cut short
        if terminated or truncated:
            break

    # refresh sensors & store fitness in the individual
    individual.fitness = env.individuals_energy

    return env


def run_simulation_on_population(population: List[Individual], env: MouseCheeseEnv,
                                 seed: int = 0,
                                 steps: int = 60):

    for individual in tqdm(population, desc="Simulating population", unit="individuals"):
        run_simulation_for_individual(individual=individual,
                                      env=env,
                                      seed=seed,
                                      steps=steps)



def run_demo_simulation_for_single_individual(individual: Individual,
                                              steps: int = 60,
                                              size: int = 20,
                                              n_cheese: int = 30,
                                              max_steps: int = 100):

    # Setup a blank environment
    env = MouseCheeseEnv(size=size, n_cheese=n_cheese, max_steps=max_steps,
                         render_mode="human")
    env.reset()

    # At each step feed environment info into individual and get next action
    for t in range(steps):
        # sense current environment
        energy, sensor_values = env.sense()

        # get next action based on input from sensors
        action = individual.get_next_action(energy, sensor_values)

        # take action in the environment
        obs, reward, terminated, truncated, info = env.step(action)

        env.render()

        if terminated or truncated:
            break

    # refresh sensors
    individual.fitness = env.individuals_energy

    print(f"final energy: {individual.fitness:.1f}")
    env.close()