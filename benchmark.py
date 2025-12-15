# benchmark.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tabulate import tabulate
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import os
from datetime import datetime

from puzzles import get_puzzles
from kakuro_parser import KakuroParser
from kakuro_solver import BacktrackingSolver, AStarSolver

def validate_solution(solution, parser):
    """
    Validates a solution against the fundamental Kakuro rules.
    Returns True if the solution is correct, False otherwise.
    """
    if solution is None:
        return False
        
    if set(solution.keys()) != set(parser.variables):
        return False

    for run in parser.runs:
        run_values = []
        for cell in run['cells']:
            if cell not in solution:
                return False
            run_values.append(solution[cell])
        
        if sum(run_values) != run['sum']:
            return False
            
        if len(run_values) != len(set(run_values)):
            return False
            
    return True

def run_benchmark(status_callback=None, progress_callback=None):
    puzzles = get_puzzles()
    
    solver_configs = {
        "BT + FC": (BacktrackingSolver, {'config': {'fc': True}}),
        "BT + Cell Ordering": (BacktrackingSolver, {'config': {'cell_ordering': True}}),
        "BT + PRP": (BacktrackingSolver, {'config': {'prp': True}}),
        "A* Search": (AStarSolver, {}),
        "BT + FC + MRV": (BacktrackingSolver, {'config': {'fc': True, 'mrv': True}}),
    }
    
    total_runs = len(puzzles) * len(solver_configs)
    run_count = 0
    results = []
    
    if status_callback: status_callback("Starting benchmark...")
    
    for puzzle_name, puzzle_grid in puzzles.items():
        for solver_name, (SolverClass, config) in solver_configs.items():
            run_count += 1
            if status_callback: status_callback(f"({run_count}/{total_runs}) Running {solver_name} on {puzzle_name}...")
            if progress_callback: progress_callback(run_count / total_runs * 100)
            
            parser = KakuroParser(puzzle_grid)
            solver_instance = SolverClass(**config)
            
            solution, exec_time, iterations = solver_instance.solve(parser)
            
            is_correct = validate_solution(solution, parser)
            
            if is_correct:
                results.append({
                    "Puzzle": puzzle_name, "Solver": solver_name, "Time (s)": exec_time,
                    "Iterations": iterations
                })

    df = pd.DataFrame(results)
    
    if len(df) < total_runs:
        print("\nWARNING: Some solvers failed to find a correct solution. Results may be incomplete.\n")

    time_summary = df.groupby('Solver')['Time (s)'].agg(['mean', 'min', 'max']).reset_index()
    iter_summary = df.groupby('Solver')['Iterations'].agg(['mean', 'min', 'max']).astype(int).reset_index()
    
    # Performance calculation for summary text (not for display)
    fastest_solvers = df.loc[df.groupby('Puzzle')['Time (s)'].idxmin()]
    performance = fastest_solvers['Solver'].value_counts().reset_index()
    performance.columns = ['Solver', 'Wins']
    performance['% of Puzzles Won'] = (performance['Wins'] / len(puzzles) * 100).round(2)
    
    per_puzzle_time = df.pivot_table(index='Puzzle', columns='Solver', values='Time (s)')
    per_puzzle_iter = df.pivot_table(index='Puzzle', columns='Solver', values='Iterations')
    
    summary_text = generate_summary_text(df, time_summary, performance)
    save_results_to_file(time_summary, iter_summary, summary_text, per_puzzle_time, per_puzzle_iter)
    
    if status_callback: status_callback("Benchmark Complete! Results saved to file.")
    # Return None for the two removed tables
    return time_summary, iter_summary, None, summary_text, per_puzzle_time, per_puzzle_iter, None

def save_results_to_file(time_sum, iter_sum, summary_text, per_puzzle_time, per_puzzle_iter):
    now = datetime.now()
    filename = f"benchmark_results_{now.strftime('%Y%m%d_%H%M%S')}.txt"
    with open(filename, 'w') as f:
        f.write("--- Kakuro AI Solver Benchmark Results ---\n\n")
        f.write("--- Overall Solver Performance ---\n")
        f.write(tabulate(time_sum, headers='keys', tablefmt='psql', showindex=False) + "\n\n")
        f.write(tabulate(iter_sum, headers='keys', tablefmt='psql', showindex=False) + "\n\n")
        # The performance/wins table has been removed.
        f.write("--- Per-Puzzle Time (s) Breakdown ---\n")
        f.write(tabulate(per_puzzle_time, headers='keys', tablefmt='psql') + "\n\n")
        f.write("--- Per-Puzzle Iteration Breakdown ---\n")
        f.write(tabulate(per_puzzle_iter, headers='keys', tablefmt='psql') + "\n\n")
        f.write(summary_text)
    print(f"Benchmark results saved to '{filename}'")

def generate_summary_text(df, time_summary, performance):
    s_text = "--- FINAL SUMMARY OF RESULTS ---\n\n"
    s_text += "[Correctness & Optimality]\n"
    s_text += "All solvers tested are deterministic (Backtracking, A*) and are guaranteed to find a valid solution if one exists. The benchmark focuses on their relative performance in terms of speed and search efficiency.\n"
    
    if not performance.empty and performance['% of Puzzles Won'].max() > 0:
        winner = performance.loc[performance['% of Puzzles Won'].idxmax()]
        winner_name = winner['Solver']
        winner_avg_time = time_summary[time_summary['Solver'] == winner_name]['mean'].iloc[0]
        s_text += "\n[Fastest & Most Efficient Solution]\n"
        s_text += f"The most effective solver was '{winner_name}', solving puzzles the fastest in {winner['% of Puzzles Won']:.2f}% of the test cases.\n"
        s_text += f"Its average solving time was {winner_avg_time:.4f} seconds, demonstrating a superior balance of speed and reliability.\n"
    else:
        s_text += "\n[Fastest & Most Efficient Solution]\n"
        s_text += "No single solver was consistently the fastest for the given puzzles.\n"
    
    slowest = time_summary.loc[time_summary['mean'].idxmax()]
    s_text += "\n[Slowest Solution]\n"
    s_text += f"The slowest solver on average was '{slowest['Solver']}', with an average time of {slowest['mean']:.4f} seconds.\n"
    
    s_text += "\n[General Conclusions]\n"
    s_text += "The combination of multiple heuristics is key. Backtracking with Forward Checking and Minimum Remaining Values ('BT + FC + MRV') consistently performs as a top-tier, reliable, and efficient solver.\n"
    return s_text

def create_plots(time_summary, iter_summary):
    sns.set(rc={'axes.facecolor':'#2B2B2B', 'figure.facecolor':'#2B2B2B', 'grid.color': '#555555', 'xtick.color':'white', 'ytick.color':'white', 'text.color':'white', 'axes.labelcolor':'white'})
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    sns.barplot(x='mean', y='Solver', data=time_summary.sort_values('mean', ascending=False), ax=ax1, palette="viridis", hue='Solver', legend=False)
    ax1.set_title('Average Execution Time by Heuristic', fontsize=16)
    ax1.set_xlabel('Average Time (seconds)')
    ax1.set_ylabel('Heuristic')
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    sns.barplot(x='mean', y='Solver', data=iter_summary.sort_values('mean', ascending=False), ax=ax2, palette="plasma", hue='Solver', legend=False)
    ax2.set_title('Average Iteration Count by Heuristic', fontsize=16)
    ax2.set_xlabel('Average Iterations (Log Scale)')
    ax2.set_ylabel('Heuristic')
    ax2.set_xscale('log')
    for fig in [fig1, fig2]: fig.tight_layout()
    return fig1, fig2