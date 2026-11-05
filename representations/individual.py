from typing import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from config.individual_constants import (
    N_VISION, N_INPUTS, N_HIDDEN, N_OUTPUTS,
    ENERGY_INPUT, BODY_SIZE_INPUT,
    W1_START, B1_START, W2_START, B2_START, SIZE_START,
    GENOME_LENGTH,
)


class Individual:
    """
    A mouse. Its genome is one flat numpy array that encodes a small
    feed forward neural network plus a single body size gene:

        genome = [ W1 | b1 | W2 | b2 | s ]

    Network shape (see config/individual_constants.py for the exact numbers):

        inputs (N_INPUTS)                hidden (N_HIDDEN)      outputs (N_OUTPUTS)
        -----------------                -----------------      -------------------
        vision left    ─┐
        vision center   ├── W1, b1 ──>   h_0 ... h_{H-1}  ── W2, b2 ──>   turn
        vision right    │                                                 forward
        energy         ─┤
        body size      ─┘

    Segment layout in the flat genome:

        W1  shape (N_INPUTS, N_HIDDEN)   row i = weights leaving input neuron i
        b1  shape (N_HIDDEN,)            hidden biases
        W2  shape (N_HIDDEN, N_OUTPUTS)  column j = weights entering output neuron j
        b2  shape (N_OUTPUTS,)           output biases
        s   scalar                       body size gene in [0, 1]

    All getters below return numpy *views* into self.genome, so writing into
    the returned array (e.g. ``ind.get_hidden_biases()[:] = 0``) mutates the
    genome in place. The setters are a convenience that do the same thing.
    """

    def __init__(self, fitness_function: Callable[[NDArray[np.float64]], float]) -> None:
        self.fitness: float | None = None
        self.fitness_function = fitness_function

        # Random neural network weights and biases
        self.genome: NDArray[np.float64] = np.random.normal(0, 0.5, GENOME_LENGTH)

        # Last gene represents body size (0 to 1)
        self.genome[SIZE_START] = np.random.uniform(0, 1)

    def eval_fitness(self) -> None:
        self.fitness = self.fitness_function(self.genome)

    # ------------------------------------------------------------------
    # Get/Set Whole layers
    # ------------------------------------------------------------------

    def get_input_weights(self) -> NDArray[np.float64]:
        """W1, shape (N_INPUTS, N_HIDDEN). Row i = weights leaving input neuron i."""
        return self.genome[W1_START:B1_START].reshape(N_INPUTS, N_HIDDEN)

    def set_input_weights(self, w: ArrayLike) -> None:
        self.get_input_weights()[...] = w

    def get_hidden_biases(self) -> NDArray[np.float64]:
        """b1, shape (N_HIDDEN,)."""
        return self.genome[B1_START:W2_START]

    def set_hidden_biases(self, b: ArrayLike) -> None:
        self.get_hidden_biases()[...] = b

    def get_output_weights(self) -> NDArray[np.float64]:
        """W2, shape (N_HIDDEN, N_OUTPUTS). Column j = weights entering output neuron j."""
        return self.genome[W2_START:B2_START].reshape(N_HIDDEN, N_OUTPUTS)

    def set_output_weights(self, w: ArrayLike) -> None:
        self.get_output_weights()[...] = w

    def get_output_biases(self) -> NDArray[np.float64]:
        """b2, shape (N_OUTPUTS,)."""
        return self.genome[B2_START:SIZE_START]

    def set_output_biases(self, b: ArrayLike) -> None:
        self.get_output_biases()[...] = b

    # ------------------------------------------------------------------
    # Get/Set Named groups of input neurons (rows of W1)
    # ------------------------------------------------------------------

    def get_vision_neurons(self) -> NDArray[np.float64]:
        """Weights leaving the three vision inputs, shape (N_VISION, N_HIDDEN).
        Row 0 = left, 1 = center, 2 = right."""
        return self.get_input_weights()[:N_VISION]

    def set_vision_neurons(self, w: ArrayLike) -> None:
        self.get_vision_neurons()[...] = w

    def get_energy_neuron(self) -> NDArray[np.float64]:
        """Weights leaving the energy input, shape (N_HIDDEN,)."""
        return self.get_input_weights()[ENERGY_INPUT]

    def set_energy_neuron(self, w: ArrayLike) -> None:
        self.get_energy_neuron()[...] = w

    def get_body_size_neuron(self) -> NDArray[np.float64]:
        """Weights leaving the body size input, shape (N_HIDDEN,)."""
        return self.get_input_weights()[BODY_SIZE_INPUT]

    def set_body_size_neuron(self, w: ArrayLike) -> None:
        self.get_body_size_neuron()[...] = w

    # ------------------------------------------------------------------
    # Motor (output) neurons: weights entering them plus their bias
    # ------------------------------------------------------------------

    def get_motor_neurons(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Everything feeding the motor neurons: (W2, b2).
        W2 shape (N_HIDDEN, N_OUTPUTS), column 0 = turn, column 1 = forward."""
        return self.get_output_weights(), self.get_output_biases()

    def set_motor_neurons(self, w: ArrayLike, b: ArrayLike) -> None:
        self.set_output_weights(w)
        self.set_output_biases(b)

    # ------------------------------------------------------------------
    # Body size gene
    # ------------------------------------------------------------------

    def get_body_size(self) -> float:
        """The heritable body size gene s, a float in [0, 1]."""
        return float(self.genome[SIZE_START])

    def set_body_size(self, s: float) -> None:
        self.genome[SIZE_START] = np.clip(s, 0.0, 1.0)
