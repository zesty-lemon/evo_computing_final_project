from typing import List

import numpy as np
from tqdm import tqdm

from environment.environment_setup import MouseCheeseEnv
from representations.individual import Individual

def run_simulation_for_individual(individual: Individual,
                                  env: MouseCheeseEnv,
                                  headless: bool = False,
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

        if reward > 0:
            print(f"step {t:3d}: ate cheese!  energy={info['energy']:.1f}")

        if headless:
            frames.append(env.render())
        else:
            env.render()

        if terminated or truncated:
            print(f"episode over at step {t} (energy={info['energy']:.1f})")

            break

    # refresh sensors & store fitness in the individual
    individual.fitness = env.individuals_energy

    print(f"final energy: {individual.fitness:.1f}")
    env.close()

    return env


def run_simulation_on_population(population: List[Individual], env: MouseCheeseEnv,
                                 headless: bool = False,
                                 seed: int = 0,
                                 steps: int = 60):

    for individual in tqdm(population, desc="Simulating population", unit="individuals"):
        run_simulation_for_individual(individual=individual,
                                      env=env,
                                      headless=headless,
                                      seed=seed,
                                      steps=steps)


def run_simulation(headless: bool = False, steps: int = 60, seed: int = 0,
                   size: int = 20, n_cheese: int = 30, max_steps: int = 100,
                   frame_dir: str = "junk_temp"):
    """
    Run one episode with a random mouse and return the env so you can
    inspect it afterwards (env.grid, env.agent_pos, env.energy, ...).

    headless  : if True, don't open a window; save first/middle/last frames as PNGs
    steps     : how many random actions to take at most
    seed      : seeds both the cheese placement and the random actions
    """

    # Make an Individual
    individual = Individual(fitness_function=fitness_function)

    # Setup a blank environment
    env = MouseCheeseEnv(size=size, n_cheese=n_cheese, max_steps=max_steps,
                         render_mode="rgb_array" if headless else "human")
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

        if reward > 0:
            print(f"step {t:3d}: ate cheese!  energy={info['energy']:.1f}")

        if headless:
            frames.append(env.render())
        else:
            env.render()

        if terminated or truncated:
            print(f"episode over at step {t} (energy={info['energy']:.1f})")

            break

    # refresh sensors
    individual.fitness = env.individuals_energy

    print(f"final energy: {individual.fitness:.1f}")
    env.close()

    if headless and frames:
        import pygame
        for i in (0, len(frames) // 2, len(frames) - 1):
            surf = pygame.surfarray.make_surface(np.transpose(frames[i], (1, 0, 2)))
            path = f"{frame_dir}/frame_{i:03d}.png"
            pygame.image.save(surf, path)
            print("saved", path)

    return env


def fitness_function(genome: np.ndarray) -> float:
    """Placeholder. """
    return 0.0

if __name__ == "__main__":
    run_simulation()
