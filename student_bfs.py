#student_bfs.py

from typing import List, Tuple, Callable, Dict
from collections import deque

Coord = Tuple[int, int]

def bfs(start: Coord,
        goal: Coord,
        neighbors_fn: Callable[[Coord], List[Coord]],
        trace) -> List[Coord]:
    """
    Implement classic BFS on an unweighted grid/graph.
    REQUIRED: call trace.expand(u) when you pop u from the queue.
    """
    def manhattan(a: Coord, b: Coord) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])
    
    def get_direction(a: Coord, b: Coord) -> Tuple[int, int]:
        return (b[0] - a[0], b[1] - a[1])
    
    def path_cost(path: List[Coord]) -> float:
        if len(path) < 3:
            return float(len(path))
        
        # Count turns and prioritize straight paths
        turns = 0
        straight_sections = 0
        curr_dir = None
        
        for i in range(1, len(path)):
            new_dir = get_direction(path[i-1], path[i])
            if curr_dir is None:
                curr_dir = new_dir
                straight_sections = 1
            elif new_dir != curr_dir:
                turns += 1
                curr_dir = new_dir
                straight_sections = 1
            else:
                straight_sections += 1
                
        # Prefer paths with fewer turns and longer straight sections
        return len(path) + 0.1 * turns - 0.01 * straight_sections

    queue = deque([(start, [start])])
    visited = {start: 0.0}  # node -> best cost
    best_path = None
    best_cost = float('inf')

    while queue:
        u, path = queue.popleft()
        curr_cost = path_cost(path)
        
        if curr_cost >= best_cost:
            continue
            
        trace.expand(u)

        if u == goal:
            if curr_cost < best_cost:
                best_path = path
                best_cost = curr_cost
            continue

        # Get neighbors and sort them by preference
        neighbors = list(neighbors_fn(u))
        if len(path) >= 2:
            last_dir = get_direction(path[-2], path[-1])
            # Sort by: 1) continuing direction 2) Manhattan distance
            neighbors.sort(key=lambda v: (
                0 if get_direction(path[-1], v) == last_dir else 1,
                manhattan(v, goal)
            ))
        else:
            neighbors.sort(key=lambda v: manhattan(v, goal))

        for v in neighbors:
            new_path = path + [v]
            new_cost = path_cost(new_path)
            
            if v not in visited or new_cost < visited[v]:
                visited[v] = new_cost
                queue.append((v, new_path))

    return best_path if best_path else []