# Optimization & Search Assignment

This repository contains implementations of classical and advanced search/optimization algorithms developed as part of an academic assignment. Each algorithm is tested on grid/pathfinding or optimization problems, with performance metrics documented.

## Contents
- **Breadth-First Search (BFS)** – shortest path in unweighted grids  
- **A\*** – optimal pathfinding with admissible heuristics  
- **Iterative Deepening Search (IDS)** – DFS space efficiency + BFS completeness  
- **Simulated Annealing (SA)** – stochastic optimization with annealing history  
- **Heuristics** – Manhattan, Euclidean, and custom admissible heuristics  
- **Linear Programming (LP)** – graphical corner-point method  
- **Dynamic Programming (DP)** – 0/1 Knapsack solved via bottom-up & top-down approaches  

## Features
- Pathfinding and optimization examples with trace integration  
- Efficiency analysis (expansions, path length, improvements, optimal values)  
- Validation checks for correctness, admissibility, and consistency  

## Results
- BFS: near-optimal path (11/12)  
- A\*: 26 expansions, path length 11  
- IDS: 12 expansions, path length 11  
- SA: improvement ratio 1.20  
- LP: optimum Z\* = 28  
- DP: knapsack value = 29  
