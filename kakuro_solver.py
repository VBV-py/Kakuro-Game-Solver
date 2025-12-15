# kakuro_solver.py
import time
import heapq
import random
import numpy as np
import itertools

from kakuro_parser import KakuroParser, SUM_COMBINATIONS
import heuristics as h
from collections import defaultdict

class KakuroSolver:
    """Base class for solvers."""
    
    def solve(self, kakuro_problem):
        """
        Fast mode: Runs the generator to completion immediately.
        Used by the Benchmark.
        """
        generator = self.solve_generator(kakuro_problem)
        last_step = None
        try:
            for step in generator:
                last_step = step
        except StopIteration:
            pass
            
        if last_step and last_step.get("action") == "result":
            return last_step["solution"], last_step["time"], last_step["iterations"]
        return None, 0, 0

    def solve_generator(self, kakuro_problem):
        """
        Interactive mode: Yields steps for visualization.
        Used by the UI Single Solve.
        """
        self.parser = kakuro_problem
        self.variables = self.parser.variables
        self.domains = self.parser.get_initial_domains()
        self.runs = self.parser.runs
        self.var_to_runs = self.parser.var_to_runs
        self.sum_combinations = SUM_COMBINATIONS
        self.iterations = 0
        
        return self._solve_gen()

    def _solve_gen(self):
        raise NotImplementedError

class BacktrackingSolver(KakuroSolver):
    """ A configurable backtracking solver for Kakuro. """
    def __init__(self, config=None):
        self.config = config if config is not None else {}

    def _solve_gen(self):
        initial_assignment = {}
        initial_domains = {k: list(v) for k, v in self.domains.items()}
        
        start_time = time.time()
        # yield from allows us to pass visual steps up to the UI
        solution = yield from self.backtrack(initial_assignment, initial_domains)
        end_time = time.time()
        
        exec_time = end_time - start_time
        yield {"action": "result", "solution": solution, "time": exec_time, "iterations": self.iterations}

    def backtrack(self, assignment, domains):
        self.iterations += 1
        
        if len(assignment) == len(self.variables):
            yield {"action": "found_solution", "solution": assignment.copy()}
            return assignment

        var = self.select_unassigned_variable(assignment, domains)
        if var is None: return None

        for value in domains.get(var, []):
            # Visualization step: Making a guess
            yield {"action": "GUESS", "cell": var, "value": value, "iteration": self.iterations}
            
            if h.is_consistent(var, value, assignment, self.runs, self.var_to_runs):
                new_assignment = assignment.copy()
                new_assignment[var] = value
                
                new_domains = {k: list(v) for k, v in domains.items()}
                inferences_ok = True
                
                if self.config.get('fc'):
                    new_domains = h.forward_check(new_domains, var, value, self.runs, self.var_to_runs)
                    if any(not d for k, d in new_domains.items() if k not in new_assignment):
                         inferences_ok = False
                
                if inferences_ok and self.config.get('prp'):
                    run_indices = self.var_to_runs.get(var, [])
                    for run_idx in run_indices:
                        if not h.projected_run_pruning_check(new_assignment, self.runs[run_idx]):
                            inferences_ok = False
                            break
                
                if inferences_ok:
                    result = yield from self.backtrack(new_assignment, new_domains)
                    if result is not None:
                        return result
            
            # Visualization step: Backtracking
            yield {"action": "BACKTRACK", "cell": var, "value": value, "iteration": self.iterations}
            
        return None

    def select_unassigned_variable(self, assignment, domains):
        if self.config.get('mrv'):
            return h.select_unassigned_variable_mrv(assignment, self.variables, domains)
        elif self.config.get('cell_ordering'):
            return h.select_unassigned_variable_cell_ordering(assignment, self.variables, domains, self.runs, self.var_to_runs, self.sum_combinations)
        else:
            return h.select_unassigned_variable_default(assignment, self.variables)

class AStarSolver(KakuroSolver):
    def __init__(self, **kwargs): pass
    
    def _solve_gen(self):
        start_time = time.time()
        tie_breaker = itertools.count()
        start_node = (0, next(tie_breaker), {}, self.domains)
        open_set = [start_node]
        heapq.heapify(open_set)
        closed_set = set()
        solution = None
        
        while open_set:
            self.iterations += 1
            _, _, current_assignment, current_domains = heapq.heappop(open_set)
            
            # Visualization step: A* jumps around, so we show the full current state
            yield {"action": "EXPLORE", "assignment": current_assignment, "iteration": self.iterations}

            assignment_tuple = tuple(sorted(current_assignment.items()))
            if assignment_tuple in closed_set: continue
            closed_set.add(assignment_tuple)
            
            if len(current_assignment) == len(self.variables):
                solution = current_assignment
                yield {"action": "found_solution", "solution": solution.copy()}
                break

            var = h.select_unassigned_variable_mrv(current_assignment, self.variables, current_domains)
            if var is None: continue
            
            for value in current_domains.get(var, []):
                if h.is_consistent(var, value, current_assignment, self.runs, self.var_to_runs):
                    new_assignment = current_assignment.copy()
                    new_assignment[var] = value
                    new_domains = h.forward_check(current_domains, var, value, self.runs, self.var_to_runs)
                    if any(not d for k,d in new_domains.items() if k not in new_assignment):
                        continue
                    g_cost = h.a_star_cost(new_assignment)
                    h_cost = h.a_star_heuristic(new_assignment, self.variables, new_domains)
                    new_f_cost = g_cost + h_cost
                    heapq.heappush(open_set, (new_f_cost, next(tie_breaker), new_assignment, new_domains))
        
        end_time = time.time()
        exec_time = end_time - start_time
        yield {"action": "result", "solution": solution, "time": exec_time, "iterations": self.iterations}