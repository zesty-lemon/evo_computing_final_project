# =========================
# NEURAL NETWORK SHAPE
# =========================
# The mouse controller is a single-hidden-layer feed forward network:
#
#   inputs (N_INPUTS) -> hidden (N_HIDDEN) -> outputs (N_OUTPUTS)
#
# Input neurons, in order:
#   0  vision left     (food signal in the left visual field)
#   1  vision center   (food signal in the center visual field)
#   2  vision right    (food signal in the right visual field)
#   3  energy level    (current energy, normalized)
#   4  body size       (the heritable size gene, so the brain can "feel" its body)
#
# Output (motor) neurons, in order:
#   0  turn            (negative = left, positive = right)
#   1  forward         (how hard to move forward)

N_VISION = 3
N_INPUTS = N_VISION + 2 # vision + energy + body size
N_HIDDEN = 4
N_OUTPUTS = 2

# Index of each non-vision input neuron
ENERGY_INPUT = N_VISION          # 3
BODY_SIZE_INPUT = N_VISION + 1   # 4

# Index of each motor neuron
TURN_OUTPUT = 0
FORWARD_OUTPUT = 1

# =========================
# GENOME LAYOUT
# =========================
# The genome is one flat numpy array. Segments, in order:
#
#   [ W1 | b1 | W2 | b2 | s ]
#
#   W1  N_INPUTS * N_HIDDEN   input -> hidden weights, row i = weights leaving input neuron i
#   b1  N_HIDDEN              hidden biases
#   W2  N_HIDDEN * N_OUTPUTS  hidden -> output weights, column j = weights entering output neuron j
#   b2  N_OUTPUTS             output biases
#   s   1                     body size gene, in [0, 1]

N_W1 = N_INPUTS * N_HIDDEN
N_B1 = N_HIDDEN
N_W2 = N_HIDDEN * N_OUTPUTS
N_B2 = N_OUTPUTS
N_SIZE = 1

# Start offset of each segment in the flat genome
W1_START = 0
B1_START = W1_START + N_W1
W2_START = B1_START + N_B1
B2_START = W2_START + N_W2
SIZE_START = B2_START + N_B2

GENOME_LENGTH = SIZE_START + N_SIZE   # 5*4 + 4 + 4*2 + 2 + 1 = 35
