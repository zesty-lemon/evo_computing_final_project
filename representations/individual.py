from typing import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from config.environment_constants import WALL_TYPE_CODE, CHEESE_TYPE_CODE
from config.individual_constants import (
    N_VISION, N_INPUTS, N_HIDDEN, N_OUTPUTS,
    ENERGY_INPUT, BODY_SIZE_INPUT,
    W1_START, B1_START, W2_START, B2_START, SIZE_START,
    GENOME_LENGTH,
)


class Individual:
    def __init__(self, fitness_function: Callable[[NDArray[np.float64]], float]) -> None:
        self.fitness: float | None = None
        self.fitness_function = fitness_function

        # Random neural network weights and biases
        self.genome: NDArray[np.float64] = np.random.normal(0, 0.5, GENOME_LENGTH)

        # Last gene represents body size (0 to 1)
        self.genome[SIZE_START] = np.random.uniform(0, 1)

    def eval_fitness(self) -> None:
        self.fitness = self.fitness_function(self.genome)

    def get_next_action(self,
                        left_eye: NDArray[np.integer],
                        center_eye: NDArray[np.integer],
                        right_eye: NDArray[np.integer]):

    # 3 possible actions
    # 0=rotate left, 1=rotate right, 2=go forward
        pass

