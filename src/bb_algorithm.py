"""
Branch-and-Bound Algorithm Implementation.

"""

import numpy as np
import time
from typing import Tuple, Optional

from .mps_loader import MIProblem
from .bb_node import BBNode, NodeQueue


class BranchAndBoundSolver:
    """
    Branch-and-Bound solver using best-first approach with HiGHS.
    
    Solves mixed-integer programming problems:
        min c^T x
        s.t. A_eq @ x = b_eq
             A_ub @ x <= b_ub
             col_lower <= x <= col_upper
             x_i ∈ {0,1} for integer variables
    """
    
    def __init__(self, problem: MIProblem, verbose: bool = True):

        self.problem = problem
        self.verbose = verbose
        
        # Algorithm tracking
        self.nodes_explored = 0
        self.incumbent = float('inf')  # Best solution found
        self.incumbent_solution = None
        self.best_bound = -float('inf')  # Best lower bound
        
        # Tolerances
        self.int_tol = 1e-5  # Integrality tolerance
        self.gap_tol = 1e-6
        
        # Detect minimization/maximization
        self.is_minimization = problem.sense == 'minimize'
    
    def solve_lp_relaxation(self, col_lower: np.ndarray, col_upper: np.ndarray) -> Tuple[float, Optional[np.ndarray], str]:

        try:
            from scipy.optimize import milp, LinearConstraint, Bounds
            
            # Build bounds object
            bounds = Bounds(col_lower, col_upper)
            
            # Build constraints - use b_lower and b_upper
            constraints = []
            if self.problem.A is not None:
                constraints.append(
                    LinearConstraint(self.problem.A, self.problem.b_lower, self.problem.b_upper)
                )
            
            # Set all variables to continuous for LP relaxation
            integrality = np.zeros(self.problem.num_variables)
            
            # Solve
            result = milp(
                c=self.problem.c,
                constraints=constraints,
                bounds=bounds,
                integrality=integrality,
                options={'disp': False}
            )
            
            if result.success:
                return result.fun, result.x, "optimal"
            else:
                return float('inf'), None, "infeasible"
                
        except Exception as e:
            if self.verbose:
                print(f"LP solver error: {e}")
            return float('inf'), None, "error"
    
    def find_branching_variable(self, solution: np.ndarray) -> Optional[int]:
        """
        Find first fractional integer variable to branch on.
        
        Args:
            solution: Current LP solution
            
        Returns:
            Index of variable to branch, or None if all integer variables are integral
        """
        for i in range(self.problem.num_variables):
            if self.problem.integrality[i] in ['I', 'B']:  # Integer or binary
                frac = abs(solution[i] - round(solution[i]))
                if frac > self.int_tol:
                    return i
        return None
    
    def is_integer_feasible(self, solution: np.ndarray) -> bool:
        """Check if solution satisfies integrality constraints."""
        for i in range(self.problem.num_variables):
            if self.problem.integrality[i] in ['I', 'B']:
                frac = abs(solution[i] - round(solution[i]))
                if frac > self.int_tol:
                    return False
        return True
    
    def update_incumbent(self, obj_value: float, solution: np.ndarray):
        """Update best solution found."""
        if obj_value < self.incumbent:
            self.incumbent = obj_value
            self.incumbent_solution = solution.copy()
            if self.verbose:
                print(f"  → New incumbent: {obj_value:.6f}")
    
    def solve(self, max_nodes: Optional[int] = None, time_limit: Optional[float] = None) -> Tuple[float, np.ndarray, float, int, float]:
        """
        Solve the MIP using Branch-and-Bound with best-first search.
        
        Args:
            max_nodes: Maximum number of nodes to explore (None = no limit)
            time_limit: Maximum time in seconds (None = no limit). Returns best-so-far if exceeded.
            
        Returns:
            (incumbent_value, best_solution, gap, nodes_explored, runtime)
        """
        start_time = time.time()
        
        if self.verbose:
            print(f"\n{'='*70}")
            print(f"Branch-and-Bound Solver")
            print(f"{'='*70}")
            print(f"Problem: {self.problem.name}")
            print(f"Variables: {self.problem.num_variables}")
            print(f"Constraints: {self.problem.num_constraints}")
            if time_limit:
                print(f"Time Limit: {time_limit:.2f}s")
            print(f"{'='*70}\n")
        
        # Initialize: solve root relaxation
        obj, sol, status = self.solve_lp_relaxation(
            self.problem.col_lower.copy(),
            self.problem.col_upper.copy()
        )
        
        if status == "infeasible":
            if self.verbose:
                print("❌ Problem is infeasible!")
            return float('inf'), None, float('inf'), 0, time.time() - start_time
        
        # Create root node
        root = BBNode(
            depth=0,
            lower_bound=obj,
            col_lower=self.problem.col_lower.copy(),
            col_upper=self.problem.col_upper.copy(),
            solution=sol
        )
        
        queue = NodeQueue()
        queue.push(root)
        self.best_bound = obj
        
        # B&B main loop
        while not queue.is_empty():
            # Check time limit
            if time_limit:
                elapsed = time.time() - start_time
                if elapsed > time_limit:
                    if self.verbose:
                        print(f"\n⏱ Time limit ({time_limit:.2f}s) reached. Returning best-so-far.")
                    break
            
            if max_nodes and self.nodes_explored >= max_nodes:
                if self.verbose:
                    print(f"⏹ Max nodes limit reached")
                break
            
            # Get best node
            node = queue.pop()
            self.nodes_explored += 1
            
            # Pruning: if node's lower bound >= incumbent, skip
            if node.lower_bound >= self.incumbent - self.gap_tol:
                continue
            
            # Update global best bound
            self.best_bound = node.lower_bound
            
            if self.verbose and self.nodes_explored % 100 == 0:
                gap = ((self.incumbent - self.best_bound) / abs(self.best_bound) * 100 
                       if self.best_bound != 0 else float('inf'))
                print(f"[Node {self.nodes_explored:6d}] LB: {self.best_bound:12.2f} | "
                      f"Incumbent: {self.incumbent:12.2f} | Gap: {gap:6.2f}% | "
                      f"Queue: {queue.size():6d}")
            
            # Solve LP at this node
            obj, sol, status = self.solve_lp_relaxation(node.col_lower, node.col_upper)
            
            if status == "infeasible":
                continue  # Prune this node
            
            # Check for integer feasibility
            if self.is_integer_feasible(sol):
                # Found integer solution
                self.update_incumbent(obj, sol)
                continue
            
            # Branch: find fractional variable
            branch_var = self.find_branching_variable(sol)
            if branch_var is None:
                # Should have been caught above, but just in case
                self.update_incumbent(obj, sol)
                continue
            
            # Create two child nodes
            frac_value = sol[branch_var]
            
            # Left child: x_i <= floor(x_i)
            left = node.copy()
            left.depth = node.depth + 1
            left.col_upper[branch_var] = np.floor(frac_value)
            left.branching_variable = branch_var
            left.branching_value = frac_value
            left.lower_bound = obj
            
            # Right child: x_i >= ceil(x_i)
            right = node.copy()
            right.depth = node.depth + 1
            right.col_lower[branch_var] = np.ceil(frac_value)
            right.branching_variable = branch_var
            right.branching_value = frac_value
            right.lower_bound = obj
            
            # Add to queue
            queue.push(left)
            queue.push(right)
        
        runtime = time.time() - start_time
        
        # Calculate gap
        if self.incumbent == float('inf'):
            gap = float('inf')
        elif self.best_bound == -float('inf'):
            gap = float('inf')
        else:
            gap = ((self.incumbent - self.best_bound) / abs(self.best_bound) * 100 
                   if self.best_bound != 0 else 0)
        
        if self.verbose:
            print(f"\n{'='*70}")
            print(f"✅ Solve Complete")
            print(f"{'='*70}")
            print(f"Incumbent: {self.incumbent:.6f}")
            print(f"Best Bound: {self.best_bound:.6f}")
            print(f"Gap: {gap:.2f}%")
            print(f"Nodes Explored: {self.nodes_explored}")
            print(f"Runtime: {runtime:.2f}s")
            print(f"{'='*70}\n")
        
        return self.incumbent, self.incumbent_solution, gap, self.nodes_explored, runtime
