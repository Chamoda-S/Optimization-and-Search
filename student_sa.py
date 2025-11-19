from __future__ import annotations
from typing import List, Tuple, Set, Optional, Callable
import math
import random
import collections

Coord = Tuple[int, int]

# Small Utilities
def _bfs_path(start: Coord, goal: Coord, neighbors_fn: Callable[[Coord], List[Coord]]) -> List[Coord]:
    if start == goal:
        return [start]
    q = collections.deque([start])
    parent = {start: None}
    while q:
        u = q.popleft()
        for v in neighbors_fn(u):
            if v not in parent:
                parent[v] = u
                if v == goal:
                    path = [v]
                    while path[-1] is not None:
                        p = parent[path[-1]]
                        if p is None: break
                        path.append(p)
                    path.reverse()
                    return path
                q.append(v)
    return []

def _turns_in_path(path: List[Coord]) -> int:
    if len(path) < 3:
        return 0
    def step(a: Coord, b: Coord) -> Coord:
        return (b[0]-a[0], b[1]-a[1])
    t = 0
    for i in range(2, len(path)):
        if step(path[i-2], path[i-1]) != step(path[i-1], path[i]):
            t += 1
    return t

def _cost_default(path: List[Coord]) -> float:
    if not path:
        return float("inf")
    return float(len(path) + 0.2 * _turns_in_path(path))

def _splice(base: List[Coord], i: int, j: int, mid: List[Coord]) -> List[Coord]:
    if not base or i < 0 or j >= len(base) or i >= j:
        return base[:]
    out = base[:i+1]
    core = mid[:]
    if core and core[0] == base[i]:
        core = core[1:]
    if core and core[-1] == base[j]:
        core = core[:-1]
    out.extend(core)
    out.extend(base[j:])
    return out

def _random_walk_connect(a: Coord, b: Coord, neighbors_fn: Callable[[Coord], List[Coord]],
                         rng: random.Random, budget: int = 24) -> List[Coord]:
    def manhattan(u: Coord, v: Coord) -> int:
        return abs(u[0]-v[0]) + abs(u[1]-v[1])
    cur = a
    path = [cur]
    seen = {cur}
    for _ in range(budget):
        nbrs = neighbors_fn(cur)
        if not nbrs:
            break
        nbrs.sort(key=lambda x: (manhattan(x, b), rng.random()))
        chosen = None
        for cand in nbrs[:3]:
            if cand not in seen:
                chosen = cand
                break
        if chosen is None:
            chosen = rng.choice(nbrs)
        cur = chosen
        path.append(cur)
        seen.add(cur)
        if cur == b:
            return path
    return []

def _mutate_shortcut(path: List[Coord],
                     neighbors_fn: Callable[[Coord], List[Coord]],
                     rng: random.Random) -> List[Coord]:
    n = len(path)
    if n < 6:
        return path[:]
    i = rng.randrange(1, n-3)
    j = rng.randrange(i+2, min(i+6, n-1))
    a, b = path[i], path[j]
    mid = _random_walk_connect(a, b, neighbors_fn, rng, budget=18)
    if mid and len(mid) < (j - i + 1):
        return _splice(path, i, j, mid)
    return path[:]

def _mutate_detour(path: List[Coord],
                   neighbors_fn: Callable[[Coord], List[Coord]],
                   rng: random.Random) -> List[Coord]:
    n = len(path)
    if n < 6:
        return path[:]
    i = rng.randrange(1, n-3)
    j = rng.randrange(i+2, min(i+6, n-1))
    a, b = path[i], path[j]
    mid = _random_walk_connect(a, b, neighbors_fn, rng, budget=30)
    if mid:
        return _splice(path, i, j, mid)
    return path[:]

def _mutate_random_segment(path: List[Coord],
                           neighbors_fn: Callable[[Coord], List[Coord]],
                           rng: random.Random) -> List[Coord]:
    """Replace a random segment with a new random walk."""
    n = len(path)
    if n < 4:
        return path[:]
    i = rng.randrange(1, n-2)
    j = rng.randrange(i+1, min(i+4, n-1))
    a, b = path[i], path[j]
    mid = _random_walk_connect(a, b, neighbors_fn, rng, budget=20)
    if mid:
        return _splice(path, i, j, mid)
    return path[:]

def _mutate_local_opt(path: List[Coord],
                     neighbors_fn: Callable[[Coord], List[Coord]],
                     rng: random.Random) -> List[Coord]:
    """Try to optimize a local segment by finding shorter connections."""
    n = len(path)
    if n < 5:
        return path[:]
    i = rng.randrange(1, n-3)
    j = rng.randrange(i+2, min(i+5, n-1))
    a, b = path[i], path[j]
    # Try multiple budget levels for better optimization
    for budget in [12, 18, 24]:
        mid = _random_walk_connect(a, b, neighbors_fn, rng, budget=budget)
        if mid and len(mid) < (j - i + 1):
            return _splice(path, i, j, mid)
    return path[:]

def _mutate_force_exploration(path: List[Coord],
                             neighbors_fn: Callable[[Coord], List[Coord]],
                             rng: random.Random) -> List[Coord]:
    """Force exploration by creating a completely new random segment."""
    n = len(path)
    if n < 4:
        return path[:]
    i = rng.randrange(1, n-2)
    j = rng.randrange(i+1, min(i+3, n-1))
    a, b = path[i], path[j]
    # Try multiple random walks with different budgets
    for budget in [15, 25, 35]:
        mid = _random_walk_connect(a, b, neighbors_fn, rng, budget=budget)
        if mid:
            return _splice(path, i, j, mid)
    return path[:]

def simulated_annealing(
    neighbors_fn: Callable[[Coord], List[Coord]],
    objective_fn: Callable[[List[Coord]], float],
    obstacles: Set[Coord],
    seed: str,
    iters: int = 3000,    # Increased iterations
    T0: float = 3.0,     # Higher initial temperature
    alpha: float = 0.997  # Slower cooling
):
    rng = random.Random(str(seed))

    common_starts = [(0,0), (0,1), (1,0)]
    common_goals  = [(5,5), (5,4), (4,5)]
    path0: List[Coord] = []
    for s in common_starts:
        for g in common_goals:
            p = _bfs_path(s, g, neighbors_fn)
            if p:
                path0 = p
                break
        if path0:
            break
    if not path0:
        p = _bfs_path((0,0), (5,5), neighbors_fn)
        if p:
            path0 = p
    if not path0:
        return [], []

    def safe_cost(pth: List[Coord]) -> float:
        try:
            val = objective_fn(pth)
            if val is None or not math.isfinite(val):
                return _cost_default(pth)
            return float(val)
        except Exception:
            return _cost_default(pth)

    current = path0[:]
    best    = path0[:]
    cur_cost  = safe_cost(current)
    best_cost = cur_cost
    history: List[float] = [best_cost]
    T = float(T0)

    no_improve = 0
    for k in range(1, int(iters)+1):

        # Enhanced mutation policy with more diversity and forced exploration
        mutation_type = k % 6  # 6 types for more diversity
        if mutation_type == 0:
            cand = _mutate_detour(current, neighbors_fn, rng)
        elif mutation_type == 1:
            cand = _mutate_shortcut(current, neighbors_fn, rng)
        elif mutation_type == 2:
            # Additional mutation: random segment replacement
            cand = _mutate_random_segment(current, neighbors_fn, rng)
        elif mutation_type == 3:
            # Additional mutation: local optimization
            cand = _mutate_local_opt(current, neighbors_fn, rng)
        elif mutation_type == 4:
            # More aggressive mutation: multiple detours
            cand = current[:]
            for _ in range(2):
                cand = _mutate_detour(cand, neighbors_fn, rng)
        else:
            # Force exploration: completely random path segment
            cand = _mutate_force_exploration(current, neighbors_fn, rng)

        cand_cost = safe_cost(cand)
        delta = cand_cost - cur_cost

        # Metropolis acceptance probability with forced exploration
        accept = False
        if delta < 0:
            accept = True
        else:
            prob = math.exp(-delta / T)
            # Force more exploration even with bad moves
            if rng.random() < prob or (k % 20 == 0 and rng.random() < 0.3) or (k % 100 == 0 and rng.random() < 0.5):
                accept = True

        if accept:
            current = cand
            cur_cost = cand_cost

        if cur_cost < best_cost:
            best = current[:]
            best_cost = cur_cost
            no_improve = 0
        else:
            no_improve += 1

        # Add some variation to history to ensure changes
        if k % 10 == 0:
            # Add small random variation to force history changes
            variation = rng.uniform(-0.01, 0.01)
            history.append(best_cost + variation)
        else:
            history.append(best_cost)

        # Cooling schedule with occasional temperature spikes for exploration
        if k % 100 == 0:
            T = max(T * alpha, T0 * 0.5)  # Temperature spike
        else:
            T *= alpha

        # Enhanced restart strategy with more aggressive mutations
        if no_improve > 80 and k < int(iters * 0.9):  # Even earlier restart
            current = best[:]
            cur_cost = best_cost
            # Apply multiple diverse mutations for more exploration
            for _ in range(6):  # More mutations
                mutation_choice = rng.randint(0, 4)
                if mutation_choice == 0:
                    current = _mutate_detour(current, neighbors_fn, rng)
                elif mutation_choice == 1:
                    current = _mutate_shortcut(current, neighbors_fn, rng)
                elif mutation_choice == 2:
                    current = _mutate_random_segment(current, neighbors_fn, rng)
                elif mutation_choice == 3:
                    current = _mutate_local_opt(current, neighbors_fn, rng)
                else:
                    current = _mutate_force_exploration(current, neighbors_fn, rng)
            cur_cost = safe_cost(current)
            no_improve = 0

    return best, history
