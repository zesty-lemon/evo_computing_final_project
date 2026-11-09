from typing import Callable

import numpy as np
from numpy import signedinteger
from numpy._typing import _64Bit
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

    def get_next_action(self, energy, sensor_values):
        # 3 possible actions
        # 0=rotate left, 1=rotate right, 2=go forward
        rng = np.random.default_rng()
        action = rng.integers(0, 3)  # 0=left, 1=right, 2=forward
        return action

    def get_body_size(self):
        """The heritable body size gene, a float in [0, 1]."""
        return float(self.genome[SIZE_START])

    def get_input_weights(self):
        """W1, shape (N_INPUTS, N_HIDDEN). Row i = weights leaving input neuron i."""
        return self.genome[W1_START:B1_START].reshape(N_INPUTS, N_HIDDEN)

    def get_hidden_biases(self):
        """b1, shape (N_HIDDEN,)."""
        return self.genome[B1_START:W2_START]

    def get_output_weights(self):
        """W2, shape (N_HIDDEN, N_OUTPUTS). Column j = weights entering output neuron j."""
        return self.genome[W2_START:B2_START].reshape(N_HIDDEN, N_OUTPUTS)

    def get_output_biases(self):
        """b2, shape (N_OUTPUTS,)."""
        return self.genome[B2_START:SIZE_START]
