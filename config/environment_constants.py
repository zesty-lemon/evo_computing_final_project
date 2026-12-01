# Initial Environement Settings

# =========================
# EPISODE
# =========================
# Every episode runs until the mouse starves or MAX_STEPS is reached.
# Long enough that a mouse which never eats starves partway through.
MAX_STEPS = 1000

# cheese pieces scattered at the start of each episode
N_CHEESE = 30

# size of grid, grid_size x grid_size
GRID_SIZE = 20

# energy gained per cheese (capped at the mouse's energy capacity)
REWARD_ENERGY = 3.0

# =========================
# BODY SIZE EFFECTS
# =========================
# All size effects are linear in body size s, where s is in [0, 1].
# See the helper functions in environment/environment_setup.py.
#
# Benefit of being big: a larger energy store.
#   capacity(s) = MIN_ENERGY_CAPACITY + CAPACITY_PER_SIZE * s     -> [5, 20]
# Each episode starts with the mouse at full capacity.
MIN_ENERGY_CAPACITY = 5.0
CAPACITY_PER_SIZE = 15.0

# Cost of being big: everything costs more.
#   basal cost per step      = METABOLIC_COST * size_cost_factor(s)
#   extra cost per real move = MOVE_COST      * size_cost_factor(s)
#   size_cost_factor(s)      = SIZE_COST_OFFSET + s                -> [0.5, 1.5]
# so a size-1.0 mouse pays 3x what a size-0.0 mouse pays.
METABOLIC_COST = 0.15
MOVE_COST = 0.1
SIZE_COST_OFFSET = 0.5

# Rough survival with no food (steps until starving):
#   size   capacity   never moves   moves every step
#   0.0      5.0         67              40
#   0.5     12.5         83              50
#   1.0     20.0         89              53
# A cheese (3 energy) is worth 24 steps of running to a size-0.0 mouse
# but only 8 steps to a size-1.0 mouse.

# MiniGrid index for the custom cheese object
CHEESE_TYPE_CODE = 6
WALL_TYPE_CODE = 2
