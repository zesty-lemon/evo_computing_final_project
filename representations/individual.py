import copy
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
from environment.environment_setup import energy_capacity


class Individual:
    def __init__(self) -> None:
        self.fitness: float | None = None

        # MAP-Elites behavior descriptors (body_size, speed), each in [0, 1].
        # Set by the evaluator after an episode; None until evaluated.
        self.descriptors: tuple[float, float] | None = None

        # Random neural network weights and biases
        self.genome: NDArray[np.float64] = np.random.normal(0, 0.5, GENOME_LENGTH)

        # Last gene represents body size (0 to 1)
        self.genome[SIZE_START] = np.random.uniform(0, 1)

    def deep_copy(self) -> "Individual":
        """
        Return a new Individual with every attribute deep-copied, sharing no
        references (e.g. the genome array) with the original.

        Built with __new__ so __init__ never runs: no throwaway random genome
        is generated and the global NumPy random state is not advanced.
        Copies the whole instance __dict__, so attributes added later
        (e.g. descriptors) are included automatically.
        """
        new_individual = Individual.__new__(Individual)
        new_individual.__dict__ = copy.deepcopy(self.__dict__)
        return new_individual

    def get_next_action(self, energy: float, sensor_values: NDArray[np.float64]):
        # ------ Neural Network Calculations ------
        # Input vector is 6 sensor values + normalized energy + body size
        input_vector = np.append(sensor_values, [self.normalize_energy(energy), self.get_body_size()])
        W1 = self.get_input_weights()
        b1 = self.get_hidden_biases()
        hidden_layer = np.tanh(input_vector @ W1 + b1)

        W2 = self.get_output_weights()
        b2 = self.get_output_biases()
        output = np.tanh(hidden_layer @ W2 + b2)

        # 3 possible actions
        # 0=rotate left, 1=rotate right, 2=go forward
        turn = output[0]
        forward = output[1]

        # turn the output layers turn and forward signal into resulting action
        # only one can be performed at a time, so the stronger signal wins
        action = 0
        if abs(turn) > forward: # if the turn signal is stronger than the forward signal
            # even low confidence should still result in an action
            if turn < 0:
                action = 0 # turn left
            elif turn >= 0:
                action = 1 # turn right
        else: # if forward signal is strongest
            action = 2

        return action

    def get_body_size(self):
        """The heritable body size gene, a float in [0, 1]."""
        return float(self.genome[SIZE_START])

    def normalize_energy(self, raw_energy: float) -> float:
        """How full the mouse is, in [0, 1]: current energy / this mouse's capacity."""
        energy = max(raw_energy, 0.0)
        return min(energy / energy_capacity(self.get_body_size()), 1.0)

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


