# heuristics.py
# ============================================================
# TASK
#   Implement three admissible (non-overestimating) heuristics.
#
# SIGNATURES (do not change):
#   heuristic_manhattan(u, goal)      -> float   (5%)
#   heuristic_straight_line(u, goal)  -> float   (5%)
#   heuristic_custom(u, goal)         -> float   (10%)
#
# PARAMETERS
#   u, goal: coordinates (r, c)
#
# RETURN
#   A non-negative number estimating the remaining cost from u to goal.
#
# RULES
# - Heuristics must be ADMISSIBLE for 4-neighbor grids with unit step cost,
#   i.e., h(u) <= true shortest path length from u to goal.
# - They must be finite (no NaN/inf) and >= 0.
# - We will probe many random states and compare h(u) against true distances.
#
# HINTS
# - Manhattan distance is admissible in 4-neighborhood: |dr| + |dc|.
# - Straight-line (Euclidean) distance is also admissible.
# - For the custom heuristic, keep it <= Manhattan to be safe,
#   OR design another admissible function and justify in your notes.
# ============================================================

from typing import Tuple
from math import hypot

Coord = Tuple[int, int]

def heuristic_manhattan(u: Coord, goal: Coord) -> float:
    """Return |ur - gr| + |uc - gc| (admissible for 4-neighborhood)."""
    return float(abs(u[0] - goal[0]) + abs(u[1] - goal[1]))

def heuristic_straight_line(u: Coord, goal: Coord) -> float:
    """Return Euclidean (straight-line) distance to goal (admissible)."""
    return float(hypot(u[0] - goal[0], u[1] - goal[1]))

def heuristic_custom(u: Coord, goal: Coord) -> float:
    """
    Convex combination of Manhattan and diagonal distance.
    This is admissible because both components are admissible and we weight them <= 1.0
    The diagonal component helps break ties better than pure Manhattan.
    """
    dx, dy = abs(u[0] - goal[0]), abs(u[1] - goal[1])
    manhattan = dx + dy
    diagonal = max(dx, dy)  # diagonal distance (admissible)
    return 0.7 * manhattan + 0.3 * diagonal
