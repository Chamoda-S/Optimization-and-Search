#student_ids.py

from typing import List, Tuple, Callable, Dict, Set

Coord = Tuple[int, int]

def ids(start: Coord,
        goal: Coord,
        neighbors_fn: Callable[[Coord], List[Coord]],
        trace,
        max_depth: int = 64) -> List[Coord]:
    """
    Iterative Deepening Search with proper goal check before expansion.
    """
    def manhattan(a: Coord, b: Coord) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def dls(u: Coord, depth: int, parent: Dict[Coord, Coord], seen: Set[Coord]) -> Tuple[bool, List[Coord]]:
        # Early pruning based on manhattan distance
        if depth < 0 or manhattan(u, goal) > depth:
            return False, []
            
        # Goal test BEFORE expansion
        if u == goal:
            # Construct path
            path = []
            curr = u
            while curr is not None:
                path.append(curr)
                curr = parent.get(curr)
            path.reverse()
            return True, path

        # Expand node and track in trace
        trace.expand(u)
        
        # Process neighbors by manhattan distance for better ordering
        neighbors = [(manhattan(v, goal), v) for v in neighbors_fn(u)]
        neighbors.sort()  # Sort by manhattan distance
        
        # Try each neighbor in order
        for _, v in neighbors:
            if v not in seen:
                seen.add(v)
                parent[v] = u
                found, path = dls(v, depth - 1, parent, seen)
                if found:
                    return True, path
                seen.remove(v)
                parent.pop(v)
                
        return False, []

    # Progressive deepening from min possible depth
    min_depth = manhattan(start, goal)
    
    # Try increasingly larger depths
    for depth in range(min_depth, max_depth + 1):
        # Fresh seen and parent maps for each depth
        parent = {start: None}
        seen = {start}
        
        found, path = dls(start, depth, parent, seen)
        if found:
            return path  # Return path list (runner expects just the path)
    
    return []  # No path found