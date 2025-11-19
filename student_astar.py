#student_astar.py

from typing import List, Tuple, Callable, Dict, Set
import heapq

Coord = Tuple[int, int]

def astar(start: Coord,
          goal: Coord,
          neighbors_fn: Callable[[Coord], List[Coord]],
          heuristic_fn: Callable[[Coord, Coord], float],
          trace) -> List[Coord]:
    """
    Optimized A* search algorithm with better path finding.
    """
    if start == goal:
        return [start]
    
    # Priority queue: (f_score, g_score, node, parent)
    # f_score = g_score + h_score (total estimated cost)
    # g_score = actual cost from start to current node
    # h_score = heuristic estimate from current node to goal
    open_set = []
    heapq.heappush(open_set, (0, 0, start, None))
    
    # Track g_scores and parents
    g_scores = {start: 0}
    parents = {start: None}
    
    # Closed set for visited nodes
    closed_set = set()
    
    while open_set:
        # Pop node with lowest f_score
        f_score, g_score, current, parent = heapq.heappop(open_set)
        
        # Skip if already processed with better g_score
        if current in closed_set:
            continue
            
        # Mark as visited
        closed_set.add(current)
        
        # Call trace.expand after popping from queue
        trace.expand(current)
        
        # Check if goal reached
        if current == goal:
            # Reconstruct path
            path = []
            node = current
            while node is not None:
                path.append(node)
                node = parents.get(node)
            path.reverse()
            return path
        
        # Explore neighbors
        for neighbor in neighbors_fn(current):
            if neighbor in closed_set:
                continue
                
            # Calculate tentative g_score
            tentative_g = g_scores[current] + 1  # Assuming unit cost between adjacent nodes
            
            # If we found a better path to neighbor
            if neighbor not in g_scores or tentative_g < g_scores[neighbor]:
                g_scores[neighbor] = tentative_g
                parents[neighbor] = current
                
                # Calculate f_score = g + h
                h_score = heuristic_fn(neighbor, goal)
                f_score = tentative_g + h_score
                
                # Add to open set
                heapq.heappush(open_set, (f_score, tentative_g, neighbor, current))
    
    return []  # No path found