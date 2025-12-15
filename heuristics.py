# heuristics.py

import itertools
from collections import defaultdict


# --- Variable Selection Heuristics ---

def select_unassigned_variable_default(assignment, variables):
    """
    Default variable selection: simply returns the next unassigned variable in order.
    """
    for var in variables:
        if var not in assignment:
            return var
    return None

def select_unassigned_variable_mrv(assignment, variables, domains):
    """
    Selects the unassigned variable with the Minimum Remaining Values (MRV).
    This heuristic chooses the most constrained variable, which often leads to
    earlier pruning of the search tree.
    """
    unassigned_vars = [v for v in variables if v not in assignment]
    if not unassigned_vars:
        return None
    
    # Find the variable with the smallest domain size
    min_domain_size = float('inf')
    best_var = None
    for var in unassigned_vars:
        if len(domains[var]) < min_domain_size:
            min_domain_size = len(domains[var])
            best_var = var
    return best_var

def select_unassigned_variable_cell_ordering(assignment, variables, domains, runs, var_to_runs, sum_combinations):
    """
    Selects the unassigned variable based on the 'Cell Ordering' heuristic.
    It prioritizes cells that belong to the most constrained runs.
    A run's constraint level is measured by how few unique number combinations satisfy it.
    """
    unassigned_vars = [v for v in variables if v not in assignment]
    if not unassigned_vars:
        return None

    # Calculate a "constraint score" for each variable
    var_scores = {}
    for var in unassigned_vars:
        # The score is the minimum number of combinations of any run it's in.
        # A lower score means more constrained.
        min_combinations = float('inf')
        run_indices = var_to_runs[var]
        
        for run_idx in run_indices:
            run = runs[run_idx]
            key = (run['sum'], len(run['cells']))
            
            # Count combinations, considering already assigned values in the run
            assigned_in_run = {cell: assignment[cell] for cell in run['cells'] if cell in assignment}
            
            num_combinations = 0
            if key in sum_combinations:
                for combo in sum_combinations[key]:
                    # Check if this combination is still possible with current assignments
                    is_possible = True
                    assigned_vals = set(assigned_in_run.values())
                    if not assigned_vals.issubset(combo):
                        is_possible = False
                    if is_possible:
                       num_combinations += 1

            if num_combinations < min_combinations:
                min_combinations = num_combinations
        
        var_scores[var] = min_combinations

    # Return the variable with the lowest score (most constrained)
    return min(unassigned_vars, key=lambda var: var_scores.get(var, float('inf')))


# --- Consistency and Pruning Heuristics ---

def is_consistent(var, value, assignment, runs, var_to_runs):
    """
    Checks if assigning 'value' to 'var' is consistent with the current assignment.
    It checks for two things:
    1. Uniqueness: The value is not already present in any of its runs.
    2. Sum check: If this assignment completes a run, does the sum match the clue?
    """
    run_indices = var_to_runs[var]
    for run_idx in run_indices:
        run = runs[run_idx]
        
        # 1. Uniqueness check
        for cell in run['cells']:
            if cell in assignment and assignment[cell] == value:
                return False # Duplicate value in the same run

        # 2. Sum check if run is now complete
        run_values = [assignment.get(cell) for cell in run['cells'] if cell != var]
        run_values.append(value)
        
        if all(v is not None for v in run_values): # Run is complete
            if sum(run_values) != run['sum']:
                return False # Sum does not match the clue
                
    return True

def forward_check(domains, var, value, runs, var_to_runs):
    """
    Performs Forward Checking. After assigning 'value' to 'var', it removes
    'value' from the domains of all unassigned neighbors in the same runs.
    Returns a new copy of domains. If an inconsistency is found (a domain becomes empty),
    it can return None, but typical implementations let the main loop handle that.
    """
    new_domains = {k: list(v) for k, v in domains.items()}
    run_indices = var_to_runs[var]
    
    for run_idx in run_indices:
        run = runs[run_idx]
        for neighbor in run['cells']:
            if neighbor != var and value in new_domains[neighbor]:
                new_domains[neighbor].remove(value)
                if not new_domains[neighbor]:
                    # This branch leads to a failure, but we let the main solver
                    # detect this when it selects the next variable.
                    pass 
    return new_domains

def projected_run_pruning_check(assignment, run):
    """
    Performs the Projected Run Pruning check for a single run.
    It checks if the target sum is still achievable given the current partial assignment.
    Returns True if the run is still viable, False otherwise.
    """
    assigned_vals = {assignment[cell] for cell in run['cells'] if cell in assignment}
    unassigned_cells = [cell for cell in run['cells'] if cell not in assignment]

    if not unassigned_cells:
        return True # Run is complete, main consistency check handles it

    current_sum = sum(assigned_vals)
    remaining_sum_needed = run['sum'] - current_sum

    # Available numbers are {1..9} minus what's already used in this run
    available_numbers = list(set(range(1, 10)) - assigned_vals)
    
    if len(available_numbers) < len(unassigned_cells):
        return False # Not enough unique numbers left to fill the run

    # Check minimum possible sum
    min_possible_sum = sum(sorted(available_numbers)[:len(unassigned_cells)])
    if current_sum + min_possible_sum > run['sum']:
        return False # The smallest possible numbers already overshoot the sum

    # Check maximum possible sum
    max_possible_sum = sum(sorted(available_numbers, reverse=True)[:len(unassigned_cells)])
    if current_sum + max_possible_sum < run['sum']:
        return False # Even the largest possible numbers won't reach the sum

    return True

# --- Heuristics for A* Search ---

def a_star_cost(state):
    """
    The cost function g(n) for the A* search.
    It's the cost of the path from the start node to the current node 'n'.
    For Kakuro, this is simply the number of variables that have been assigned a value.
    'state' is the current assignment dictionary.
    """
    return len(state)

def a_star_heuristic(state, variables, domains):
    """
    CONSTRAINT TIGHTNESS HEURISTIC (Admissible)
    
    Idea: Count remaining unassigned cells, but scale by how constrained we are.
    
    Formula: h(n) = (unassigned_cells) × (min_domain_size / 9)
    
    Intuition:
    - If min_domain = 9 (maximum flexibility): h(n) = k × 1.0 = k (full cost)
    - If min_domain = 1 (forced move exists): h(n) = k × 0.11 ≈ 0.11k (low cost)
    
    Why this works:
    When the smallest domain is very small (1 or 2), it signals that we're
    highly constrained - either close to a solution or about to fail quickly.
    Either way, the effective remaining work is less than the raw cell count.
    
    Admissibility proof:
    - Best case: min_domain = 1 → h(n) = k/9 = 0.11k < k ✓
    - Worst case: min_domain = 9 → h(n) = k = actual cost ✓
    - Always: h(n) ≤ k (actual cost)
    
    This is theoretically sound (admissible) while being more informative
    than simply counting remaining cells.
    
    Args:
        state: Current assignment dictionary
        variables: List of all variables (cells)
        domains: Current domain dictionary
    
    Returns:
        float: Estimated cost to reach goal (admissible heuristic)
    """
    # Goal state reached
    if len(state) == len(variables):
        return 0
    
    unassigned_count = 0
    min_domain_size = 9  # Initialize to maximum possible (Kakuro uses 1-9)
    
    # Scan all unassigned variables
    for var in variables:
        if var not in state:
            unassigned_count += 1
            domain_size = len(domains.get(var, []))
            
            # Empty domain = impossible state (dead end)
            if domain_size == 0:
                return float('inf')
            
            # Track the smallest domain (most constrained cell)
            if domain_size < min_domain_size:
                min_domain_size = domain_size
    
    # Calculate flexibility ratio (ranges from 1/9 to 9/9)
    # - Small min_domain → small ratio → low h(n) → high priority
    # - Large min_domain → large ratio → high h(n) → low priority
    flexibility_ratio = min_domain_size / 9.0
    
    # Return scaled cell count
    # This is admissible because flexibility_ratio ≤ 1, so h(n) ≤ unassigned_count
    return unassigned_count * flexibility_ratio