# ui.py
import customtkinter as ctk
from tkinter import messagebox, font
import threading
from tabulate import tabulate
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from puzzles import get_puzzles
from kakuro_parser import KakuroParser
from kakuro_solver import BacktrackingSolver, AStarSolver
from benchmark import run_benchmark, create_plots

class KakuroApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Kakuro AI Solver")
        self.geometry("950x850")

        ctk.set_appearance_mode("System")
        ctk.set_default_color_theme("blue")

        self.puzzles = get_puzzles()
        self.solver_configs = {
            "BT + FC": (BacktrackingSolver, {'config': {'fc': True}}),
            "BT + Cell Ordering": (BacktrackingSolver, {'config': {'cell_ordering': True}}),
            "BT + PRP": (BacktrackingSolver, {'config': {'prp': True}}),
            "A* Search": (AStarSolver, {}),
            "BT + FC + MRV": (BacktrackingSolver, {'config': {'fc': True, 'mrv': True}}),
        }
        
        # Animation state
        self.solver_generator = None
        self.is_animating = False
        self.current_assignment = {}

        container = ctk.CTkFrame(self)
        container.pack(fill="both", expand=True, padx=10, pady=10)
        self.notebook = ctk.CTkTabview(container, height=750)
        self.notebook.pack(fill="both", expand=True)
        self.tab_single = self.notebook.add("Single Puzzle Solver")
        self.tab_benchmark = self.notebook.add("Benchmark")

        self.create_single_solve_widgets()
        self.create_benchmark_widgets()

    def create_single_solve_widgets(self):
        # 1. Puzzle & Heuristic Selection
        controls_frame = ctk.CTkFrame(self.tab_single)
        controls_frame.pack(pady=10, padx=10, fill="x")
        
        ctk.CTkLabel(controls_frame, text="Puzzle:").pack(side="left", padx=(10, 5))
        self.puzzle_var = ctk.StringVar()
        self.puzzle_menu = ctk.CTkComboBox(controls_frame, variable=self.puzzle_var, values=list(self.puzzles.keys()), command=self.on_puzzle_select)
        self.puzzle_menu.pack(side="left", padx=5)
        
        ctk.CTkLabel(controls_frame, text="Heuristic:").pack(side="left", padx=(20, 5))
        self.heuristic_var = ctk.StringVar()
        self.heuristic_menu = ctk.CTkComboBox(controls_frame, variable=self.heuristic_var, values=list(self.solver_configs.keys()))
        self.heuristic_menu.pack(side="left", padx=5, expand=True)
        
        # 2. Visualization Switch & Solve Button
        action_frame = ctk.CTkFrame(self.tab_single)
        action_frame.pack(pady=5, padx=10, fill="x")
        
        self.visualize_var = ctk.BooleanVar(value=False)
        self.vis_switch = ctk.CTkSwitch(action_frame, text="Visualize Steps", variable=self.visualize_var, command=self.toggle_vis_controls)
        self.vis_switch.pack(side="left", padx=20)
        
        self.solve_button = ctk.CTkButton(action_frame, text="Solve", command=self.solve_single_puzzle, font=("Arial", 14, "bold"))
        self.solve_button.pack(side="left", padx=20, fill="x", expand=True)

        # 3. Animation Controls (Play/Step/Speed)
        self.anim_controls_frame = ctk.CTkFrame(self.tab_single)
        self.anim_controls_frame.pack(pady=5, padx=10, fill="x")
        
        self.play_pause_button = ctk.CTkButton(self.anim_controls_frame, text="Play", command=self.toggle_animation, state="disabled", width=80)
        self.play_pause_button.pack(side="left", padx=10)
        
        self.step_button = ctk.CTkButton(self.anim_controls_frame, text="Step", command=self.step_animation, state="disabled", width=80)
        self.step_button.pack(side="left", padx=10)
        
        ctk.CTkLabel(self.anim_controls_frame, text="Speed:").pack(side="left", padx=(20, 5))
        self.speed_slider = ctk.CTkSlider(self.anim_controls_frame, from_=1, to=700)
        self.speed_slider.set(100)
        self.speed_slider.pack(side="left", padx=5, expand=True)

        # 4. Canvas
        self.canvas = ctk.CTkCanvas(self.tab_single, bg="#2B2B2B", width=500, height=500, highlightthickness=0)
        self.canvas.pack(pady=10, expand=True)
        
        # 5. Status
        self.stats_label = ctk.CTkLabel(self.tab_single, text="Select a puzzle to begin.", font=("Arial", 16))
        self.stats_label.pack(pady=10)
        
        self.toggle_vis_controls()

    def toggle_vis_controls(self):
        if not self.visualize_var.get():
             self.play_pause_button.configure(state="disabled")
             self.step_button.configure(state="disabled")
             self.speed_slider.configure(state="disabled")
        else:
             self.speed_slider.configure(state="normal")

    def solve_single_puzzle(self):
        puzzle_name = self.puzzle_var.get()
        heuristic_name = self.heuristic_var.get()
        if not puzzle_name or not heuristic_name:
            messagebox.showerror("Error", "Please select a puzzle and a heuristic.")
            return

        # Disable selection menus to prevent changing config mid-run
        self.puzzle_menu.configure(state="disabled")
        self.heuristic_menu.configure(state="disabled")
        
        self.current_assignment = {}
        self.draw_grid(self.puzzles[puzzle_name])

        parser = KakuroParser(self.puzzles[puzzle_name])
        SolverClass, config = self.solver_configs[heuristic_name]
        solver = SolverClass(**config)

        if self.visualize_var.get():
            # INTERACTIVE MODE
            self.stats_label.configure(text=f"Initializing visualization for {heuristic_name}...")
            self.solver_generator = solver.solve_generator(parser)
            self.is_animating = False
            self.play_pause_button.configure(state="normal", text="Play")
            self.step_button.configure(state="normal")
            
            # --- FIX: Ensure 'Reset' button stays active ---
            self.solve_button.configure(text="Reset", state="normal") 
        else:
            # FAST MODE (Threaded)
            self.solve_button.configure(state="disabled", text="Solving...")
            self.stats_label.configure(text=f"Solving with {heuristic_name} (Fast Mode)...")
            def task():
                solution, exec_time, iterations = solver.solve(parser)
                self.after(0, self.update_single_solve_ui, self.puzzles[puzzle_name], solution, exec_time, iterations)
            threading.Thread(target=task, daemon=True).start()

    # --- Animation Logic ---
    def toggle_animation(self):
        if self.is_animating:
            # PAUSE ACTION
            self.is_animating = False
            self.play_pause_button.configure(text="Play")
            # Step button enabled when paused
            self.step_button.configure(state="normal")
        else:
            # PLAY ACTION
            self.is_animating = True
            self.play_pause_button.configure(text="Pause")
            # Step button disabled when playing
            self.step_button.configure(state="disabled")
            self.animate_loop()

    def step_animation(self):
        self.is_animating = False
        self.play_pause_button.configure(text="Play")
        self.step_button.configure(state="normal")
        self.process_next_step()

    def animate_loop(self):
        if self.is_animating:
            success = self.process_next_step()
            if success and self.is_animating:
                delay = max(1, 501 - int(self.speed_slider.get()))
                self.after(delay, self.animate_loop)

    def process_next_step(self):
        if self.solver_generator is None: return False
        try:
            step = next(self.solver_generator)
            self.draw_step(step)
            
            if step.get("action") == "result":
                self.finish_animation(step)
                return False
            return True
        except StopIteration:
            self.finish_animation(None)
            return False

    def draw_step(self, step):
        action = step.get("action")
        puzzle_grid = self.puzzles[self.puzzle_var.get()]
        iter_num = step.get("iteration", "")

        if action == "GUESS":
            cell, value = step["cell"], step["value"]
            self.current_assignment[cell] = value
            self.draw_grid(puzzle_grid, self.current_assignment, {cell: "cyan"})
            self.stats_label.configure(text=f"Iter: {iter_num} | Trying {value} at {cell}")
        
        elif action == "BACKTRACK":
            cell = step["cell"]
            if cell in self.current_assignment:
                del self.current_assignment[cell]
            self.draw_grid(puzzle_grid, self.current_assignment, {cell: "red"})
            self.stats_label.configure(text=f"Iter: {iter_num} | Backtracking from {cell}")
        
        elif action == "EXPLORE": # A*
            self.current_assignment = step["assignment"]
            self.draw_grid(puzzle_grid, self.current_assignment)
            self.stats_label.configure(text=f"Iter: {iter_num} | Exploring node (Cost: {len(self.current_assignment)})")
            
        elif action == "found_solution":
            self.draw_grid(puzzle_grid, step["solution"])
            self.stats_label.configure(text="Solution Found! Finalizing...")

    def finish_animation(self, result_step):
        self.is_animating = False
        self.solver_generator = None
        self.play_pause_button.configure(state="disabled", text="Play")
        self.step_button.configure(state="disabled")
        self.solve_button.configure(state="normal", text="Solve")
        self.puzzle_menu.configure(state="normal")
        self.heuristic_menu.configure(state="normal")
        
        if result_step and result_step["solution"]:
             self.draw_grid(self.puzzles[self.puzzle_var.get()], result_step["solution"])
             self.stats_label.configure(text=f"Solved! Time: {result_step['time']:.4f}s | Iters: {result_step['iterations']}")
        else:
             self.stats_label.configure(text="Failed to find a solution.")

    # --- Standard UI Methods ---
    def update_single_solve_ui(self, grid, solution, exec_time, iterations):
        if solution:
            self.draw_grid(grid, solution)
            stats_text = f"Solved!  |  Time: {exec_time:.4f} s  |  Iterations: {iterations}"
        else:
            stats_text = f"Failed to find a solution.  |  Time: {exec_time:.4f} s  |  Iterations: {iterations}"
        self.stats_label.configure(text=stats_text)
        self.solve_button.configure(state="normal", text="Solve")
        self.puzzle_menu.configure(state="normal")
        self.heuristic_menu.configure(state="normal")

    def draw_grid(self, grid, solution=None, highlights=None):
        self.canvas.delete("all")
        if not grid: return
        solution = solution or {}
        highlights = highlights or {}
        rows, cols = len(grid), len(grid[0])
        canvas_size = 500
        cell_size = min((canvas_size-20) // cols, (canvas_size-20) // rows)
        grid_width, grid_height = cols * cell_size, rows * cell_size
        x_offset, y_offset = (canvas_size - grid_width) / 2, (canvas_size - grid_height) / 2
        for r in range(rows):
            for c in range(cols):
                x1, y1 = c * cell_size + x_offset, r * cell_size + y_offset
                x2, y2 = x1 + cell_size, y1 + cell_size
                cell_value = grid[r][c]
                if isinstance(cell_value, int) and cell_value == -1:
                    self.canvas.create_rectangle(x1, y1, x2, y2, fill="#1c1c1c", outline="#3c3c3c")
                elif isinstance(cell_value, tuple):
                    self.canvas.create_rectangle(x1, y1, x2, y2, fill="#1c1c1c", outline="#3c3c3c")
                    self.canvas.create_line(x1, y1, x2, y2, fill="white", width=1.5)
                    down, across = cell_value
                    text_font = ("Arial", int(cell_size * 0.3))
                    if down > 0: self.canvas.create_text(x1 + cell_size/4, y2 - cell_size/4, text=str(down), fill="white", font=text_font)
                    if across > 0: self.canvas.create_text(x2 - cell_size/4, y1 + cell_size/4, text=str(across), fill="white", font=text_font)
                else:
                    fill_color = "#343638"
                    if (r,c) in highlights: fill_color = highlights[(r,c)]
                    self.canvas.create_rectangle(x1, y1, x2, y2, fill=fill_color, outline="#565b5e")
                    if solution and (r,c) in solution:
                        sol_font = ("Arial", int(cell_size * 0.5), "bold")
                        text_color = "cyan"
                        if (r,c) in highlights and highlights[(r,c)] == "cyan": text_color = "blue"
                        self.canvas.create_text(x1 + cell_size/2, y1 + cell_size/2, text=str(solution[(r,c)]), fill=text_color, font=sol_font)

    def on_puzzle_select(self, choice):
        if choice:
            self.draw_grid(self.puzzles[choice])
            self.stats_label.configure(text="Ready to solve.")

    # --- Benchmark UI Methods ---
    def create_benchmark_widgets(self):
        self.benchmark_run_button = ctk.CTkButton(self.tab_benchmark, text="Run Full Benchmark", command=self.run_benchmark_threaded)
        self.benchmark_run_button.pack(pady=20)
        self.benchmark_status_label = ctk.CTkLabel(self.tab_benchmark, text="Click the button to start the benchmark test.")
        self.benchmark_status_label.pack(pady=5)
        self.benchmark_progress = ctk.CTkProgressBar(self.tab_benchmark)
        self.benchmark_progress.set(0)
        self.benchmark_progress.pack(pady=10, fill="x", padx=20)
        self.results_frame = ctk.CTkScrollableFrame(self.tab_benchmark, label_text="Benchmark Results")
        self.results_frame.pack(pady=10, padx=10, fill="both", expand=True)

    def run_benchmark_threaded(self):
        self.benchmark_run_button.configure(state="disabled", text="Running...")
        for widget in self.results_frame.winfo_children(): widget.destroy()
        def update_status(text): self.benchmark_status_label.configure(text=text)
        def update_progress(value): self.benchmark_progress.set(value / 100)
        def task():
            results = run_benchmark(status_callback=update_status, progress_callback=update_progress)
            self.after(0, self.display_benchmark_results, results)
        threading.Thread(target=task, daemon=True).start()

    def display_benchmark_results(self, results):
        time_sum, iter_sum, _, summary_text, per_puzzle_time, per_puzzle_iter, _ = results
        font_mono = ("Courier", 10)
        font_header = ("Arial", 16, "bold")
        
        ctk.CTkLabel(self.results_frame, text="--- Overall Solver Performance ---", font=font_header).pack(pady=(10,5))
        ctk.CTkLabel(self.results_frame, text=tabulate(time_sum, headers='keys', tablefmt='grid'), justify="left", font=font_mono).pack(pady=5, padx=10)
        ctk.CTkLabel(self.results_frame, text=tabulate(iter_sum, headers='keys', tablefmt='grid'), justify="left", font=font_mono).pack(pady=5, padx=10)
        
        ctk.CTkLabel(self.results_frame, text="--- Per-Puzzle Time (s) Breakdown ---", font=font_header).pack(pady=(20,5))
        ctk.CTkLabel(self.results_frame, text=tabulate(per_puzzle_time, headers='keys', tablefmt='grid'), justify="left", font=font_mono).pack(pady=5, padx=10)
        ctk.CTkLabel(self.results_frame, text="--- Per-Puzzle Iteration Breakdown ---", font=font_header).pack(pady=(20,5))
        ctk.CTkLabel(self.results_frame, text=tabulate(per_puzzle_iter, headers='keys', tablefmt='grid'), justify="left", font=font_mono).pack(pady=5, padx=10)
        
        ctk.CTkLabel(self.results_frame, text="--- Final Summary ---", font=font_header).pack(pady=(20,5))
        ctk.CTkLabel(self.results_frame, text=summary_text, justify="left", wraplength=700).pack(pady=5, padx=10)

        fig1, fig2 = create_plots(time_sum, iter_sum)
        ctk.CTkLabel(self.results_frame, text="--- Graphs ---", font=font_header).pack(pady=(20,5))
        FigureCanvasTkAgg(fig1, master=self.results_frame).get_tk_widget().pack(pady=10, fill="x", expand=True)
        FigureCanvasTkAgg(fig2, master=self.results_frame).get_tk_widget().pack(pady=10, fill="x", expand=True)

        self.benchmark_run_button.configure(state="normal", text="Run Full Benchmark")

if __name__ == "__main__":
    app = KakuroApp()
    app.mainloop()