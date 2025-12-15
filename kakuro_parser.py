# kakuro_parser.py
import itertools
from collections import defaultdict

# Pre-compute sum combinations to speed up domain calculation
SUM_COMBINATIONS = {}

def precompute_sums():
    for length in range(2, 10):
        for total_sum in range(3, 46):
            combinations = []
            for combo in itertools.combinations(range(1, 10), length):
                if sum(combo) == total_sum:
                    combinations.append(set(combo))
            if combinations:
                SUM_COMBINATIONS[(total_sum, length)] = combinations

precompute_sums()

class KakuroParser:
    def __init__(self, puzzle_grid):
        self.grid = puzzle_grid
        self.height = len(puzzle_grid)
        self.width = len(puzzle_grid[0])
        self.variables = self._find_variables()
        self.runs = self._find_runs()
        self.constraints = self._build_constraints()
        self.var_to_runs = self._map_vars_to_runs()

    def _find_variables(self):
        variables = []
        for r in range(self.height):
            for c in range(self.width):
                if self.grid[r][c] == 0:
                    variables.append((r, c))
        return variables

    def _find_runs(self):
        runs = []
        # Find horizontal runs
        for r in range(self.height):
            for c in range(self.width):
                if isinstance(self.grid[r][c], tuple) and self.grid[r][c][1] > 0:
                    across_sum = self.grid[r][c][1]
                    run_cells = []
                    for c2 in range(c + 1, self.width):
                        if self.grid[r][c2] == 0:
                            run_cells.append((r, c2))
                        else:
                            break
                    if run_cells:
                        runs.append({'sum': across_sum, 'cells': run_cells, 'type': 'across'})
        
        # Find vertical runs
        for r in range(self.height):
            for c in range(self.width):
                if isinstance(self.grid[r][c], tuple) and self.grid[r][c][0] > 0:
                    down_sum = self.grid[r][c][0]
                    run_cells = []
                    for r2 in range(r + 1, self.height):
                        if self.grid[r2][c] == 0:
                            run_cells.append((r2, c))
                        else:
                            break
                    if run_cells:
                         runs.append({'sum': down_sum, 'cells': run_cells, 'type': 'down'})
        return runs

    def _build_constraints(self):
        constraints = {}
        for var in self.variables:
            constraints[var] = []
        
        for run in self.runs:
            for cell1 in run['cells']:
                for cell2 in run['cells']:
                    if cell1 != cell2:
                        constraints[cell1].append(cell2)
        return constraints

    def _map_vars_to_runs(self):
        var_to_runs = defaultdict(list)
        for i, run in enumerate(self.runs):
            for cell in run['cells']:
                var_to_runs[cell].append(i)
        return var_to_runs

    def get_initial_domains(self):
        domains = {}
        for var in self.variables:
            possible_values = set(range(1, 10))
            run_indices = self.var_to_runs[var]
            
            for run_idx in run_indices:
                run = self.runs[run_idx]
                key = (run['sum'], len(run['cells']))
                
                if key in SUM_COMBINATIONS:
                    run_possible_values = set.union(*SUM_COMBINATIONS[key])
                    possible_values &= run_possible_values
            
            domains[var] = list(possible_values)
        return domains