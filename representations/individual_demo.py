import numpy as np

from representations.individual import Individual


def fitness_function(genome: np.ndarray) -> float:
    """Placeholder. """
    return 0.0


def run_demo():
    individual = Individual(fitness_function=fitness_function)

    print("genome length:", individual.genome.shape)
    # print("body size gene:", individual.get_body_size())
    # print("input weights W1, shape", individual.get_input_weights().shape)
    # print(individual.get_input_weights())
    # print("hidden biases b1:", individual.get_hidden_biases())
    # print("output weights W2, shape", individual.get_output_weights().shape)
    # print(individual.get_output_weights())
    # print("output biases b2:", individual.get_output_biases())

    individual.eval_fitness()
    print("fitness:", individual.fitness)

    # ------------------------------------------------------------------
    # Dummy left-eye strip for debugging eye_to_wall_cheese().
    # Same layout as obs["image"][0:3, :, 0]: indexed [column, row],
    # 3 columns wide, 7 rows deep. Row 6 is the mouse's own row, row 0 is
    # farthest ahead. Type codes: 1 empty, 2 wall, 6 cheese.
    #
    # Drawn as the picture looks (mouse's row at the bottom):
    #        col0 col1 col2
    # row0     2    2    2     <- wall 6 cells ahead
    # row1     1    1    1
    # row2     1    6    1     <- far cheese, 4 cells ahead
    # row3     1    1    1
    # row4     1    1    6     <- near cheese, 2 cells ahead
    # row5     1    1    1
    # row6     1    1    1
    # ------------------------------------------------------------------
    dummy_left_eye = np.array([
        [2, 1, 1, 1, 1, 1, 1],   # column 0, rows 0..6
        [2, 1, 6, 1, 1, 1, 1],   # column 1
        [2, 1, 1, 1, 6, 1, 1],   # column 2
    ], dtype=np.uint8)

    print("dummy left eye, printed as the picture looks (transposed):")
    print(dummy_left_eye.T)
    print("expected: nearest cheese 2 ahead (row 4), nearest wall 6 ahead (row 0)")
    print("eye_to_wall_cheese ->", individual.eye_to_wall_cheese_signal(dummy_left_eye))

    return individual


if __name__ == "__main__":
    run_demo()
