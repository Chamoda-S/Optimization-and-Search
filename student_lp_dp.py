from __future__ import annotations
from typing import List, Tuple, Optional
from functools import lru_cache
import math

# ---------- LP (12.5% of total grade) ----------
Constraint = Tuple[float, float, float]  # a1, a2, b  meaning  a1*x + a2*y <= b
EPS = 1e-9

def _intersect(c1: Constraint, c2: Constraint) -> Optional[Tuple[float, float]]:
    a1, b1, c1_rhs = c1
    a2, b2, c2_rhs = c2

    det = a1 * b2 - a2 * b1
    if abs(det) < EPS:
        return None  # Lines are parallel or ill-conditioned

    x = (c1_rhs * b2 - c2_rhs * b1) / det
    y = (a1 * c2_rhs - a2 * c1_rhs) / det
    return (x, y)

def _is_feasible(pt: Tuple[float, float], constraints: List[Constraint]) -> bool:
    x, y = pt
    for a1, a2, b in constraints:
        if a1 * x + a2 * y > b + EPS:
            return False
    return True

def feasible_vertices(constraints: List[Constraint]) -> List[Tuple[float, float]]:
    extended = constraints + [
        (-1.0, 0.0, 0.0),  # x >= 0 → -x <= 0
        (0.0, -1.0, 0.0),  # y >= 0 → -y <= 0
    ]

    candidates = set()
    n = len(extended)
    for i in range(n):
        for j in range(i + 1, n):
            pt = _intersect(extended[i], extended[j])
            if pt and _is_feasible(pt, extended):
                rounded = (round(pt[0], 6), round(pt[1], 6))
                candidates.add(rounded)

    candidates.add((0.0, 0.0))  # Include origin
    return list(candidates)

def maximize_objective(vertices: List[Tuple[float, float]], c1: float, c2: float) -> Tuple[Tuple[float, float], float]:
    if not vertices:
        return (0.0, 0.0), 0.0

    best_pt = vertices[0]
    best_val = c1 * best_pt[0] + c2 * best_pt[1]

    for pt in vertices[1:]:
        val = c1 * pt[0] + c2 * pt[1]
        if val > best_val + EPS:
            best_pt, best_val = pt, val
        elif abs(val - best_val) <= EPS:
            if pt[0] > best_pt[0] or (pt[0] == best_pt[0] and pt[1] > best_pt[1]):
                best_pt = pt
                best_val = val

    return best_pt, best_val

# ---------- DP (12.5% of total grade) ----------
def knapsack_bottom_up(values: List[int], weights: List[int], capacity: int) -> int:
    n = len(values)
    if n != len(weights) or capacity < 0:
        return 0

    dp = [[0] * (capacity + 1) for _ in range(n + 1)]

    for i in range(n - 1, -1, -1):
        for cap in range(capacity + 1):
            skip = dp[i + 1][cap]
            take = 0
            if weights[i] <= cap:
                take = values[i] + dp[i + 1][cap - weights[i]]
            dp[i][cap] = max(skip, take)

    return dp[0][capacity]

def knapsack_top_down(values: List[int], weights: List[int], capacity: int) -> int:
    n = len(values)
    if n != len(weights) or capacity < 0:
        return 0

    @lru_cache(maxsize=None)
    def f(i: int, cap: int) -> int:
        if i == n or cap == 0:
            return 0
        if weights[i] > cap:
            return f(i + 1, cap)
        return max(f(i + 1, cap), values[i] + f(i + 1, cap - weights[i]))

    return f(0, capacity)
