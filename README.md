# Evolving Mice with MAP-Elites

A quality-diversity experiment: mice controlled by small neural networks are evolved with **MAP-Elites** to forage for cheese in a [MiniGrid](https://minigrid.farama.org/) world. The project asks whether evolution picks a different **body size** when the food supply changes.

## How it works

- **Environment:** a 20×20 walled grid with cheese scattered at random. Each step costs energy, and moving costs extra. A mouse dies when its energy hits zero, or the episode ends at 1,000 steps.
- **Body size trade-off:** each mouse carries a heritable size gene `s ∈ [0, 1]`. Bigger mice store more energy (capacity 5 → 20), but every action costs up to 3× more.
- **Brain:** a feed-forward network (8 inputs → 4 hidden → 2 outputs, tanh). Three "eyes" (left, center, right) report how close the nearest cheese and wall are. The network also senses its own energy level and body size, and outputs *turn* and *forward* signals.
- **Genome:** a flat 47-value vector holding the network's weights and biases plus the size gene.
- **Fitness:** steps survived, plus the fraction of energy left at the end, which breaks ties.
- **MAP-Elites archive:** a 10×10 grid over the behaviour descriptors *(body size, speed)*, where speed = cells moved ÷ steps survived. Each cell keeps the fittest mouse found for it. Children come from uniformly chosen elites by Gaussian mutation, with a 20,000-evaluation budget.

## Results

**Hyperparameter grid search** (27 combinations of `sigma`, `p_mutate` and `size_sigma`, ranked by QD-score). The best setting was `sigma=0.3, p_mutate=0.5, size_sigma=0.1`, with a QD-score of 38,373. The worst, the smallest value of all three, scored 16,980. Larger mutation rates helped across the board, and the weight mutation step (`sigma`) had the biggest effect: its average QD-score was 25.0k at 0.03 and 34.8k at 0.3.

**Changing the environment.** Both scenarios offer the same 90 total energy of food:

| Scenario | Cheese | Archive coverage | Best fitness | Mean elite fitness | QD-score | Body size of best mouse |
|---|---|---|---|---|---|---|
| A: many small | 30 × 3 energy | 100% | 960 | 386 | 38,556 | 0.08 |
| B: few large | 6 × 15 energy | 100% | 407 | 242 | 24,195 | 0.29 |

With plentiful small cheeses, **small mice clearly win**: the best fitness falls steadily from 960 in the smallest size bin to 320 in the largest. With scarce large cheeses the advantage disappears. Best fitness is roughly flat across sizes (≈270–410), because a big energy store helps a mouse bridge the long gaps between meals.

| Scenario A: best fitness per size | Scenario B: best fitness per size |
|---|---|
| ![](results/plots/Scenario_A_Smaller_Cheeses_best_fitness_per_size.png) | ![](results/plots/Scenario_B_Larger_Cheeses_best_fitness_per_size.png) |

More plots (archive heat maps, fitness vs. speed, and metrics over time) are in [`results/plots/`](results/plots/). The raw archives are pickled in [`results/`](results/).

## Running it

Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

Run each command from the repository root, as a module, so the package imports resolve:

```bash
# Single MAP-Elites run: prints the archive, shows a pygame demo of a random
# mouse and then the best mouse, and saves results/map_elites_<timestamp>.pkl
python -m evolutionary_algorithms.map_elites_algorithm

# Scenario A vs. B experiment (saves plots to results/plots/)
python -m experiments.changing_environment

# Hyperparameter grid search (saves results/grid_search_results/)
python -m experiments.grid_search_map_elites
```

Environment and network settings are in `config/environment_constants.py` and `config/individual_constants.py`.

## Layout

```
config/                   environment + genome/network constants
environment/              MiniGrid wrapper (energy, vision sensors) and episode runner
representations/          Individual: genome + neural-network controller
evolutionary_algorithms/  MAP-Elites implementation
experiments/              scenario comparison and grid search
utility/                  plotting
results/                  saved archives, grid search and plots
project_documents/        proposal and pitch slides
```
