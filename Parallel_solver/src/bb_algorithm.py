import numpy as np
import time
from typing import Tuple, Optional, Dict, List
from tqdm import tqdm

from .mps_loader import MIProblem
from .bb_node import BBNode, NodeQueue, StrongBranchResult, BoundChange


class BranchAndBoundSolver:
    
    def __init__(
        self,
        problem: MIProblem,
        verbose: bool = True,
        strong_branching_depth: int = 2,
        strong_branching_max_candidates: int = 5
    ):

        self.problem = problem
        self.verbose = verbose
        self.strong_branching_depth = max(0, strong_branching_depth)
        self.strong_branching_max_candidates = max(1, strong_branching_max_candidates)
        
        # Algorithm tracking
        self.nodes_explored = 0
        self.incumbent = float('inf')
        self.incumbent_solution = None
        self.has_incumbent = False

        # Branch-and-bound statistics
        self.pruned_infeasible = 0
        self.pruned_by_bound = 0
        self.integer_feasible_nodes = 0
        self.incumbent_updates = 0
        self.total_depth = 0
        self.lp_solve_time_total = 0.0
        self.lp_solve_count = 0

        # Pseudo-cost branching data
        self.pc_down_sum = np.zeros(problem.num_variables)
        self.pc_down_count = np.zeros(problem.num_variables, dtype=int)
        self.pc_up_sum = np.zeros(problem.num_variables)
        self.pc_up_count = np.zeros(problem.num_variables, dtype=int)
        
        # Reliability branching: observation counts for up/down
        self.reliability_obs_down = np.zeros(problem.num_variables, dtype=int)
        self.reliability_obs_up = np.zeros(problem.num_variables, dtype=int)
        self.reliability_threshold = 8  # observations needed for reliable pseudo-cost
        
        # Reduced-cost fixing tracking
        self.reduced_costs_cache = None
        self.basis_status_cache = None
        
        # Adaptive node selection state
        self.incumbent_stagnation_count = 0
        self.gap_stagnation_count = 0
        self.last_gap = float('inf')
        self.dfs_phase = False  # Use Best-First search throughout (pure B&B)
        self.nodes_until_switch = float('inf')  # Disabled: never switch
        self.incumbent_threshold = float('inf')  # Disabled: never switch
        self.found_incumbents = 0
        
        # Configurable tolerances
        max_coeff = 1.0
        if problem.c is not None and len(problem.c) > 0:
            nonzero_c = problem.c[problem.c != 0]
            if len(nonzero_c) > 0:
                max_coeff = np.max(np.abs(nonzero_c))
        
        self.int_tol = 1e-6  # Integrality tolerance
        self.primal_feas_tol = 1e-7  # Primal feasibility
        self.bound_feas_tol = 1e-8  # Bound feasibility
        self.abs_gap_tol = 1e-6  # Absolute gap
        self.rel_gap_tol = 1e-4  # Relative gap
        self.adaptive_int_tol = max(1e-4, 1e-7 * max_coeff)
        
        # HiGHS LP solver integration
        self.highs_solver = None
        self.root_basis = None
        self._initialize_highs_solver()
        
        # Detect minimization/maximization
        self.is_minimization = problem.sense == 'minimize'
    
    def _initialize_highs_solver(self):
        """Initialize persistent HiGHS LP solver for this problem."""
        try:
            from highspy import Highs
            if self.problem.highs_instance is not None:
                self.highs_solver = self.problem.highs_instance
            else:
                self.highs_solver = Highs()
                self.highs_solver.setOptionValue("log_to_console", False)
                self.highs_solver.setOptionValue("dual_feasibility_tolerance", self.primal_feas_tol)
                self.highs_solver.setOptionValue("primal_feasibility_tolerance", self.primal_feas_tol)
        except ImportError:
            self.highs_solver = None
            if self.verbose:
                print("Warning: HiGHS not available, using scipy.optimize.milp")
    
    def _solve_lp_highs(self, col_lower: np.ndarray, col_upper: np.ndarray,
                        basis: Optional[object] = None) -> Tuple[float, Optional[np.ndarray], str, Optional[object]]:
        """Solve LP using HiGHS with optional warm-start basis."""
        if self.highs_solver is None:
            return self.solve_lp_relaxation(col_lower, col_upper)
        
        try:
            # Update variable bounds
            for i in range(len(col_lower)):
                self.highs_solver.changeColBounds(i, col_lower[i], col_upper[i])
            
            # Warm-start with basis if available
            if basis is not None:
                try:
                    self.highs_solver.setBasis(basis)
                except:
                    pass  # If basis restoration fails, continue without it
            
            # Solve relaxation (all variables continuous)
            self.highs_solver.changeIntegrality(np.zeros(len(col_lower), dtype=int))
            self.highs_solver.run()
            
            info = self.highs_solver.getInfo()
            if self.highs_solver.getModelStatus().name == 'OPTIMAL':
                solution = np.array(self.highs_solver.getSolution().col_value)
                obj_value = info.objective_function_value
                basis_out = self.highs_solver.getBasis()
                return obj_value, solution, "optimal", basis_out
            else:
                return float('inf'), None, "infeasible", None
        except Exception as e:
            if self.verbose:
                print(f"HiGHS solver error: {e}")
            return float('inf'), None, "error", None
    
    def validate_incumbent_independent(self, solution: np.ndarray) -> Tuple[bool, bool, str]:
        """
        Independent incumbent validation.
        Returns: (is_feasible, is_integer_feasible, violation_message)
        """
        message = ""
        
        # Check bound feasibility
        if np.any(solution < self.problem.col_lower - self.bound_feas_tol):
            return False, False, "Violates lower variable bounds"
        if np.any(solution > self.problem.col_upper + self.bound_feas_tol):
            return False, False, "Violates upper variable bounds"
        
        # Check constraint feasibility
        if self.problem.A is not None:
            Ax = self.problem.A @ solution
            if np.any(Ax < self.problem.b_lower - self.primal_feas_tol):
                return False, False, "Violates constraint lower bounds"
            if np.any(Ax > self.problem.b_upper + self.primal_feas_tol):
                return False, False, "Violates constraint upper bounds"
        
        # Check integrality
        is_integer_feas = True
        for i in range(self.problem.num_variables):
            if self.problem.integrality[i] in ['I', 'B']:
                frac = abs(solution[i] - round(solution[i]))
                if frac > self.int_tol:
                    is_integer_feas = False
                    break
        
        return True, is_integer_feas, "Feasible"
    
    def solve_lp_relaxation(self, col_lower: np.ndarray, col_upper: np.ndarray) -> Tuple[float, Optional[np.ndarray], str]:

        try:
            from scipy.optimize import milp, LinearConstraint, Bounds
            
            # Build bounds object
            bounds = Bounds(col_lower, col_upper)
            

            constraints = []
            if self.problem.A is not None:
                constraints.append(
                    LinearConstraint(self.problem.A, self.problem.b_lower, self.problem.b_upper)
                )
            

            integrality = np.zeros(self.problem.num_variables)
            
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
    
    def apply_reduced_cost_fixing(self, col_lower: np.ndarray, col_upper: np.ndarray,
                                   obj_value: float, solution: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
        """
        Apply reduced-cost fixing: fix variables that cannot improve incumbent.
        Returns: (new_col_lower, new_col_upper, num_fixed)
        """
        if self.incumbent == float('inf'):
            return col_lower, col_upper, 0
        
        if self.reduced_costs_cache is None or solution is None:
            return col_lower, col_upper, 0
        
        col_lower_new = col_lower.copy()
        col_upper_new = col_upper.copy()
        num_fixed = 0
        
        try:
            reduced_costs = self.reduced_costs_cache
            
            for i in range(self.problem.num_variables):
                if self.problem.integrality[i] not in ['I', 'B']:
                    continue
                
                # Check if at lower bound and reduced cost is positive (minimization)
                if abs(solution[i] - col_lower[i]) < self.bound_feas_tol and reduced_costs[i] > 0:
                    next_int_val = np.ceil(col_lower[i])
                    required_move = next_int_val - col_lower[i]
                    gap_room = self.incumbent - obj_value
                    if required_move > 0 and reduced_costs[i] * required_move >= gap_room - self.abs_gap_tol:
                        col_lower_new[i] = col_lower[i]
                        col_upper_new[i] = col_lower[i]
                        num_fixed += 1
        except:
            pass  # Continue without reduced-cost fixing if it fails
        
        return col_lower_new, col_upper_new, num_fixed
    
    def find_branching_variable(self, node: BBNode) -> Optional[int]:
        """Find branching variable using strong branching or reliability pseudo-cost scoring."""
        if node.depth < self.strong_branching_depth:
            strong_var = self._strong_branching_variable(node)
            if strong_var is not None:
                return strong_var

        solution = node.solution
        if solution is None:
            return None

        fallback = []
        candidates = []
        avg_down = self._avg_pseudocost(self.pc_down_sum, self.pc_down_count)
        avg_up = self._avg_pseudocost(self.pc_up_sum, self.pc_up_count)

        for i in range(self.problem.num_variables):
            if self.problem.integrality[i] not in ['I', 'B']:
                continue

            frac_part = solution[i] - np.floor(solution[i])
            if frac_part <= self.int_tol or (1.0 - frac_part) <= self.int_tol:
                continue

            delta_down = frac_part
            delta_up = 1.0 - frac_part

            # Reliability branching: check if observations are reliable
            is_down_reliable = self.reliability_obs_down[i] >= self.reliability_threshold
            is_up_reliable = self.reliability_obs_up[i] >= self.reliability_threshold
            
            pc_down = self._get_pseudocost(self.pc_down_sum, self.pc_down_count, i, avg_down)
            pc_up = self._get_pseudocost(self.pc_up_sum, self.pc_up_count, i, avg_up)

            if pc_down is not None or pc_up is not None:
                down_score = (pc_down or 0.0) * delta_down
                up_score = (pc_up or 0.0) * delta_up
                
                # Reliability branching score with hybrid approach
                if is_down_reliable and is_up_reliable:
                    mu = 0.1  # Hybrid parameter
                    score = (1.0 - mu) * min(down_score, up_score) + mu * max(down_score, up_score)
                elif is_down_reliable or is_up_reliable:
                    score = max(down_score, up_score)
                else:
                    if pc_down is not None and pc_up is not None:
                        score = min(down_score, up_score)
                    else:
                        score = max(down_score, up_score)
                
                candidates.append((score, i))

            # Most-infeasible fallback (closest to 0.5)
            fallback.append((abs(frac_part - 0.5), i))

        if candidates:
            candidates.sort(key=lambda item: item[0], reverse=True)
            return candidates[0][1]

        if fallback:
            fallback.sort(key=lambda item: item[0])
            return fallback[0][1]

        return None
    
    def is_integer_feasible(self, solution: np.ndarray) -> bool:
        for i in range(self.problem.num_variables):
            if self.problem.integrality[i] in ['I', 'B']:
                frac = abs(solution[i] - round(solution[i]))
                if frac > self.int_tol:
                    return False
        return True

    def check_constraint_feasibility(self, solution: np.ndarray) -> bool:
        """Check if solution satisfies all constraints and bounds."""
        tol = 1e-8

        if np.any(solution < self.problem.col_lower - tol) or np.any(solution > self.problem.col_upper + tol):
            return False

        if self.problem.A is not None:
            Ax = self.problem.A @ solution
            if np.any(Ax < self.problem.b_lower - tol) or np.any(Ax > self.problem.b_upper + tol):
                return False

        return True

    def _bounds_valid(self, col_lower: np.ndarray, col_upper: np.ndarray) -> bool:
        return not np.any(col_lower > col_upper)

    def _propagate_bounds(
        self,
        col_lower: np.ndarray,
        col_upper: np.ndarray,
        max_rounds: int = 3,
        tol: float = 1e-9
    ) -> Tuple[bool, np.ndarray, np.ndarray]:
        """
        Event-driven incremental propagation with proper handling of infinity.
        Queues only affected rows after bound changes.
        """
        if self.problem.A is None:
            return True, col_lower, col_upper

        A = self.problem.A
        b_lower = self.problem.b_lower
        b_upper = self.problem.b_upper

        # Precompute variable-to-row adjacency (CSC for efficiency)
        var_to_rows = [[] for _ in range(self.problem.num_variables)]
        for row_idx in range(A.shape[0]):
            for var_idx in A.indices[A.indptr[row_idx]:A.indptr[row_idx + 1]]:
                var_to_rows[var_idx].append(row_idx)

        # Queue of rows to process (event-driven)
        row_queue = set(range(A.shape[0]))
        changed_vars = set()

        for iteration in range(max_rounds):
            if not row_queue:
                break

            new_changed_vars = set()

            for row_idx in row_queue:
                start = A.indptr[row_idx]
                end = A.indptr[row_idx + 1]
                if start == end:
                    continue

                row_indices = A.indices[start:end]
                row_data = A.data[start:end]

                row_lb = b_lower[row_idx]
                row_ub = b_upper[row_idx]
                if not np.isfinite(row_lb) and not np.isfinite(row_ub):
                    continue

                # Compute finite row activities
                min_activity = 0.0
                max_activity = 0.0
                min_contrib = {}
                max_contrib = {}
                has_infinite = False

                for col_idx, coef in zip(row_indices, row_data):
                    if coef == 0:
                        continue

                    lb = col_lower[col_idx]
                    ub = col_upper[col_idx]

                    if coef > 0:
                        if not np.isfinite(lb) or not np.isfinite(ub):
                            has_infinite = True
                        else:
                            min_val = coef * lb
                            max_val = coef * ub
                            min_activity += min_val
                            max_activity += max_val
                            min_contrib[col_idx] = min_val
                            max_contrib[col_idx] = max_val
                    else:
                        if not np.isfinite(lb) or not np.isfinite(ub):
                            has_infinite = True
                        else:
                            min_val = coef * ub
                            max_val = coef * lb
                            min_activity += min_val
                            max_activity += max_val
                            min_contrib[col_idx] = min_val
                            max_contrib[col_idx] = max_val

                if has_infinite:
                    continue

                # Check infeasibility
                if np.isfinite(row_ub) and min_activity > row_ub + tol:
                    return False, col_lower, col_upper
                if np.isfinite(row_lb) and max_activity < row_lb - tol:
                    return False, col_lower, col_upper

                # Tighten variable bounds
                for col_idx, coef in zip(row_indices, row_data):
                    if coef == 0:
                        continue

                    lb = col_lower[col_idx]
                    ub = col_upper[col_idx]
                    new_lb = lb
                    new_ub = ub

                    min_without = min_activity - min_contrib.get(col_idx, 0)
                    max_without = max_activity - max_contrib.get(col_idx, 0)

                    if coef > 0:
                        if np.isfinite(row_ub):
                            new_ub_cand = (row_ub - min_without) / coef
                            new_ub = min(new_ub, new_ub_cand)
                        if np.isfinite(row_lb):
                            new_lb_cand = (row_lb - max_without) / coef
                            new_lb = max(new_lb, new_lb_cand)
                    else:
                        if np.isfinite(row_ub):
                            new_lb_cand = (row_ub - min_without) / coef
                            new_lb = max(new_lb, new_lb_cand)
                        if np.isfinite(row_lb):
                            new_ub_cand = (row_lb - max_without) / coef
                            new_ub = min(new_ub, new_ub_cand)

                    if new_lb > new_ub + tol:
                        return False, col_lower, col_upper

                    # Integer rounding for integer variables
                    if self.problem.integrality[col_idx] in ['I', 'B']:
                        new_lb = np.ceil(new_lb - tol)
                        new_ub = np.floor(new_ub + tol)

                    # Detect bound changes
                    if abs(new_lb - lb) > tol or abs(new_ub - ub) > tol:
                        col_lower[col_idx] = new_lb
                        col_upper[col_idx] = new_ub
                        new_changed_vars.add(col_idx)

            # Enqueue affected rows for next iteration
            row_queue = set()
            for var_idx in new_changed_vars:
                row_queue.update(var_to_rows[var_idx])

            if not new_changed_vars:
                break

        return True, col_lower, col_upper

    def _avg_pseudocost(self, pc_sum: np.ndarray, pc_count: np.ndarray) -> Optional[float]:
        total_count = int(np.sum(pc_count))
        if total_count == 0:
            return None
        return float(np.sum(pc_sum) / total_count)

    def _get_pseudocost(
        self,
        pc_sum: np.ndarray,
        pc_count: np.ndarray,
        index: int,
        fallback_avg: Optional[float]
    ) -> Optional[float]:
        if pc_count[index] > 0:
            return float(pc_sum[index] / pc_count[index])
        return fallback_avg

    def _update_pseudocost(self, index: int, direction: str, parent_obj: float, child_obj: float, frac_value: float) -> None:
        """Update pseudo-cost with observation, tracking reliability."""
        if direction == "down":
            delta = frac_value - np.floor(frac_value)
            pc_sum = self.pc_down_sum
            pc_count = self.pc_down_count
            self.reliability_obs_down[index] += 1
        else:
            delta = np.ceil(frac_value) - frac_value
            pc_sum = self.pc_up_sum
            pc_count = self.pc_up_count
            self.reliability_obs_up[index] += 1

        if delta <= 0:
            return

        degradation = child_obj - parent_obj
        if degradation < 0:
            degradation = 0.0

        pc_sum[index] += degradation / delta
        pc_count[index] += 1

    def _branch_improvement(self, parent_obj: float, child_obj: float) -> float:
        if child_obj == float('inf'):
            return float('inf')
        return max(0.0, child_obj - parent_obj)

    def _evaluate_strong_branch(self, node: BBNode, branch_var: int, direction: str) -> Tuple[float, Optional[np.ndarray], str]:
        """Evaluate strong branch with early stopping."""
        col_lower = node.col_lower.copy()
        col_upper = node.col_upper.copy()

        frac_value = node.solution[branch_var]
        if direction == "down":
            col_upper[branch_var] = np.floor(frac_value)
        else:
            col_lower[branch_var] = np.ceil(frac_value)

        if not self._bounds_valid(col_lower, col_upper):
            return float('inf'), None, "infeasible"

        feasible, col_lower, col_upper = self._propagate_bounds(col_lower, col_upper)
        if not feasible or not self._bounds_valid(col_lower, col_upper):
            return float('inf'), None, "infeasible"

        obj, sol, status = self._solve_lp_with_stats(col_lower, col_upper)
        if status != "optimal" or sol is None:
            return float('inf'), None, status

        # Early stopping: if child cannot beat incumbent, stop probing
        if obj >= self.incumbent - self.abs_gap_tol:
            return float('inf'), None, "pruned"

        self._update_pseudocost(branch_var, direction, node.lower_bound, obj, frac_value)
        return obj, sol, status

    def _strong_branching_variable(self, node: BBNode) -> Optional[int]:
        """Strong branching with result caching and intelligent probing."""
        solution = node.solution
        if solution is None:
            return None

        # Check cache first
        if node.node_id is not None and node.strong_branch_result is not None:
            sb_result = node.strong_branch_result
            # Use cached result to create both children
            return sb_result.variable

        candidates = []
        for i in range(self.problem.num_variables):
            if self.problem.integrality[i] not in ['I', 'B']:
                continue

            frac_part = solution[i] - np.floor(solution[i])
            if frac_part <= self.int_tol or (1.0 - frac_part) <= self.int_tol:
                continue

            candidates.append((abs(frac_part - 0.5), i))

        if not candidates:
            return None

        candidates.sort(key=lambda item: item[0])
        candidates = candidates[:self.strong_branching_max_candidates]

        best_var = None
        best_score = -float('inf')
        best_down_obj = float('inf')
        best_up_obj = float('inf')
        best_down_sol = None
        best_up_sol = None
        
        for _, idx in candidates:
            # Probe more promising direction first (estimated by pseudo-cost)
            down_obj, down_sol, down_status = self._evaluate_strong_branch(node, idx, "down")
            
            # One-sided infeasibility: if down is infeasible, tighten opposite bound
            if down_status == "infeasible":
                self._one_sided_infeasibility_fix(node, idx, "down")
                up_obj, up_sol, up_status = float('inf'), None, "infeasible"
            else:
                up_obj, up_sol, up_status = self._evaluate_strong_branch(node, idx, "up")

            down_imp = self._branch_improvement(node.lower_bound, down_obj)
            up_imp = self._branch_improvement(node.lower_bound, up_obj)
            score = min(down_imp, up_imp)

            if score > best_score:
                best_score = score
                best_var = idx
                best_down_obj = down_obj
                best_up_obj = up_obj
                best_down_sol = down_sol
                best_up_sol = up_sol

        if best_var is not None and node.node_id is not None:
            # Cache the result
            sb_result = StrongBranchResult(
                variable=best_var,
                down_objective=best_down_obj,
                down_solution=best_down_sol,
                down_status="optimal" if best_down_obj < float('inf') else "infeasible",
                down_bounds=(node.col_lower.copy(), node.col_upper.copy()),
                up_objective=best_up_obj,
                up_solution=best_up_sol,
                up_status="optimal" if best_up_obj < float('inf') else "infeasible",
                up_bounds=(node.col_lower.copy(), node.col_upper.copy())
            )
            node.strong_branch_result = sb_result

        return best_var
    
    def _one_sided_infeasibility_fix(self, node: BBNode, branch_var: int, direction: str):
        """Handle one-sided infeasibility: tighten opposite bound."""
        frac_value = node.solution[branch_var]
        if direction == "down":
            # Down branch is infeasible: x >= ceil(x*) must hold
            node.col_lower[branch_var] = np.ceil(frac_value)
        else:
            # Up branch is infeasible: x <= floor(x*) must hold
            node.col_upper[branch_var] = np.floor(frac_value)

    def try_repair_heuristic(self, solution: np.ndarray) -> bool:
        """Round and greedily repair constraint violations to get a feasible integer solution."""
        if solution is None:
            return False

        candidate = solution.copy()

        for i in range(self.problem.num_variables):
            if self.problem.integrality[i] in ['I', 'B']:
                candidate[i] = np.round(candidate[i])

        candidate = np.minimum(np.maximum(candidate, self.problem.col_lower), self.problem.col_upper)

        if self.is_integer_feasible(candidate) and self.check_constraint_feasibility(candidate):
            rounded_obj = self.problem.c @ candidate
            return self.update_incumbent(rounded_obj, candidate)

        if self.problem.A is None:
            return False

        max_steps = max(10, 5 * self.problem.num_constraints)
        for _ in range(max_steps):
            Ax = self.problem.A @ candidate
            lower_violation = self.problem.b_lower - Ax
            upper_violation = Ax - self.problem.b_upper

            max_lower = float(np.max(lower_violation)) if len(lower_violation) else 0.0
            max_upper = float(np.max(upper_violation)) if len(upper_violation) else 0.0

            if max_lower <= 1e-8 and max_upper <= 1e-8:
                if self.is_integer_feasible(candidate) and self.check_constraint_feasibility(candidate):
                    repaired_obj = self.problem.c @ candidate
                    return self.update_incumbent(repaired_obj, candidate)
                return False

            if max_lower >= max_upper:
                row_idx = int(np.argmax(lower_violation))
                direction = "increase"
                violation = max_lower
            else:
                row_idx = int(np.argmax(upper_violation))
                direction = "decrease"
                violation = max_upper

            if not self._repair_constraint(candidate, row_idx, direction, violation):
                break

        return False

    def _repair_constraint(self, candidate: np.ndarray, row_idx: int, direction: str, violation: float) -> bool:
        if self.problem.A is None:
            return False

        row = self.problem.A.getrow(row_idx)
        indices = row.indices
        data = row.data

        best_index = None
        best_value = None
        best_impact = 0.0

        for index, coef in zip(indices, data):
            if coef == 0:
                continue

            is_integer = self.problem.integrality[index] in ['I', 'B']
            if direction == "increase":
                if coef > 0:
                    capacity = self.problem.col_upper[index] - candidate[index]
                    if is_integer and capacity < 1:
                        continue
                    step = 1.0 if is_integer else min(violation / abs(coef), capacity)
                    step = min(step, capacity)
                    impact = coef * step
                    new_value = candidate[index] + step
                else:
                    capacity = candidate[index] - self.problem.col_lower[index]
                    if is_integer and capacity < 1:
                        continue
                    step = 1.0 if is_integer else min(violation / abs(coef), capacity)
                    step = min(step, capacity)
                    impact = (-coef) * step
                    new_value = candidate[index] - step
            else:
                if coef > 0:
                    capacity = candidate[index] - self.problem.col_lower[index]
                    if is_integer and capacity < 1:
                        continue
                    step = 1.0 if is_integer else min(violation / abs(coef), capacity)
                    step = min(step, capacity)
                    impact = coef * step
                    new_value = candidate[index] - step
                else:
                    capacity = self.problem.col_upper[index] - candidate[index]
                    if is_integer and capacity < 1:
                        continue
                    step = 1.0 if is_integer else min(violation / abs(coef), capacity)
                    step = min(step, capacity)
                    impact = (-coef) * step
                    new_value = candidate[index] + step

            if step <= 0:
                continue

            if impact > best_impact:
                best_impact = impact
                best_index = index
                best_value = new_value

        if best_index is None:
            return False

        candidate[best_index] = best_value
        if self.problem.integrality[best_index] in ['I', 'B']:
            candidate[best_index] = np.round(candidate[best_index])

        return True
    
    def update_incumbent(self, obj_value: float, solution: np.ndarray) -> bool:
        """Update incumbent if better. Returns True if updated."""
        if obj_value < self.incumbent:
            self.incumbent = obj_value
            self.incumbent_solution = solution.copy()
            self.incumbent_updates += 1
            self.has_incumbent = True
            if self.verbose:
                print(f"  → New incumbent: {obj_value:.6f}")
            return True
        return False

    def _solve_lp_with_stats(self, col_lower: np.ndarray, col_upper: np.ndarray) -> Tuple[float, Optional[np.ndarray], str]:
        start_time = time.time()
        obj, sol, status = self.solve_lp_relaxation(col_lower, col_upper)
        self.lp_solve_time_total += time.time() - start_time
        self.lp_solve_count += 1
        return obj, sol, status

    def _create_node(
        self,
        col_lower: np.ndarray,
        col_upper: np.ndarray,
        depth: int,
        branching_variable: Optional[int] = None,
        branching_value: Optional[float] = None
    ) -> Optional[BBNode]:
        if not self._bounds_valid(col_lower, col_upper):
            self.pruned_infeasible += 1
            return None

        feasible, col_lower, col_upper = self._propagate_bounds(col_lower, col_upper)
        if not feasible or not self._bounds_valid(col_lower, col_upper):
            self.pruned_infeasible += 1
            return None

        obj, sol, status = self._solve_lp_with_stats(col_lower, col_upper)
        if status != "optimal" or sol is None:
            self.pruned_infeasible += 1
            return None

        if obj >= self.incumbent - self.abs_gap_tol:
            self.pruned_by_bound += 1
            return None

        return BBNode(
            depth=depth,
            lower_bound=obj,
            col_lower=col_lower,
            col_upper=col_upper,
            branching_variable=branching_variable,
            branching_value=branching_value,
            solution=sol
        )

    def _create_child_node(self, parent: BBNode, branch_var: int, direction: str) -> Optional[BBNode]:
        col_lower = parent.col_lower.copy()
        col_upper = parent.col_upper.copy()

        frac_value = parent.solution[branch_var]
        if direction == "down":
            col_upper[branch_var] = np.floor(frac_value)
        else:
            col_lower[branch_var] = np.ceil(frac_value)

        if not self._bounds_valid(col_lower, col_upper):
            self.pruned_infeasible += 1
            return None

        feasible, col_lower, col_upper = self._propagate_bounds(col_lower, col_upper)
        if not feasible or not self._bounds_valid(col_lower, col_upper):
            self.pruned_infeasible += 1
            return None

        obj, sol, status = self._solve_lp_with_stats(col_lower, col_upper)
        if status != "optimal" or sol is None:
            self.pruned_infeasible += 1
            return None

        self._update_pseudocost(branch_var, direction, parent.lower_bound, obj, frac_value)

        if obj >= self.incumbent - self.abs_gap_tol:
            self.pruned_by_bound += 1
            return None

        # Store bound change for compact representation
        bound_change = BoundChange(
            variable_index=branch_var,
            is_upper=(direction == "down"),
            new_value=col_upper[branch_var] if direction == "down" else col_lower[branch_var]
        )

        return BBNode(
            depth=parent.depth + 1,
            lower_bound=obj,
            col_lower=col_lower,
            col_upper=col_upper,
            branching_variable=branch_var,
            branching_value=frac_value,
            solution=sol,
            parent_id=parent.node_id,
            bound_change=bound_change
        )
    
    def _order_children_smartly(self, parent: BBNode, branch_var: int) -> Tuple[str, str]:
        """
        Determine child exploration order.
        Returns: (primary_direction, secondary_direction)
        Prefers child with better bound/fewer fractional vars/more propagation.
        """
        # If strong branching was performed, use its results
        if parent.strong_branch_result is not None and parent.strong_branch_result.variable == branch_var:
            sb = parent.strong_branch_result
            if sb.down_objective < sb.up_objective:
                return "down", "up"
            else:
                return "up", "down"
        
        # Default: pseudo-cost based ordering
        solution = parent.solution
        frac_value = solution[branch_var]
        
        pc_down = self._get_pseudocost(self.pc_down_sum, self.pc_down_count, branch_var, None)
        pc_up = self._get_pseudocost(self.pc_up_sum, self.pc_up_count, branch_var, None)
        
        if pc_down is not None and pc_up is not None:
            delta_down = frac_value - np.floor(frac_value)
            delta_up = 1.0 - delta_down
            
            down_score = pc_down * delta_down
            up_score = pc_up * delta_up
            
            if down_score < up_score:
                return "down", "up"
        
        return "up", "down"

    def _compute_global_lower_bound(self, current_node: BBNode, queue: NodeQueue) -> float:
       queue_min = queue.get_min_bound() if not queue.is_empty() else float('inf')
       return min(current_node.lower_bound, queue_min)

    def solve_step(self, queue: NodeQueue) -> Optional[Tuple[float, str]]:
        """
        Executes a single step of the Branch-and-Bound search tree.
        Pops a node from the queue, processes it, and pushes any children back.
        Returns: Tuple of (popped_node_lower_bound, status) or None if queue is empty.
        Status values: 'pruned_by_bound', 'integer_feasible', 'branched'
        """
        if queue.is_empty():
            return None

        node = queue.pop()
        self.nodes_explored += 1
        self.total_depth += node.depth

        if node.lower_bound >= self.incumbent - self.abs_gap_tol:
            self.pruned_by_bound += 1
            return node.lower_bound, 'pruned_by_bound'

        sol = node.solution
        obj = node.lower_bound

        # Try repair heuristic to find feasible integer solution
        updated = self.try_repair_heuristic(sol)

        if self.is_integer_feasible(sol):
            self.integer_feasible_nodes += 1
            if self.update_incumbent(obj, sol):
                self.found_incumbents += 1
            return obj, 'integer_feasible'

        branch_var = self.find_branching_variable(node)
        if branch_var is None:
            self.integer_feasible_nodes += 1
            if self.update_incumbent(obj, sol):
                self.found_incumbents += 1
            return obj, 'integer_feasible'

        # Intelligent child ordering (down vs up first)
        primary_dir, secondary_dir = self._order_children_smartly(node, branch_var)

        # Create children in order
        for direction in [primary_dir, secondary_dir]:
            child = self._create_child_node(node, branch_var, direction)
            if child is not None:
                queue.push(child)

        return obj, 'branched'
      
    def solve(self, max_nodes: Optional[int] = None, time_limit: Optional[float] = None) -> Tuple[float, np.ndarray, float, int, float]:

        start_time = time.time()

        if self.verbose:
            print(f"\n{'='*70}")
            print(f"Branch-and-Bound Solver")
            print(f"{'='*70}")
            print(f"Problem: {self.problem.name}")
            print(f"Variables: {self.problem.num_variables}")
            print(f"Constraints: {self.problem.num_constraints}")

            int_count = sum(1 for t in self.problem.integrality if t == 'I')
            bin_count = sum(1 for t in self.problem.integrality if t == 'B')
            cont_count = sum(1 for t in self.problem.integrality if t == 'C')
            print(f"Integer variables: {int_count}, Binary: {bin_count}, Continuous: {cont_count}")
            print(f"Integrality tolerance: {self.int_tol:.2e}")
            print("Node selection: Best-First (BFS)")

            if time_limit:
                print(f"Time Limit: {time_limit:.2f}s")
            print(f"{'='*70}\n")

        root = self._create_node(
            self.problem.col_lower.copy(),
            self.problem.col_upper.copy(),
            depth=0
        )

        if root is None:
            if self.verbose:
                print(" Problem is infeasible!")
            return float('inf'), None, float('inf'), 0, time.time() - start_time

        queue = NodeQueue(use_dfs=False)  # Pure Best-First search (Best-Bound strategy)
        queue.push(root)

        if self.verbose:
            frac_vars = []
            for i in range(len(root.solution)):
                if self.problem.integrality[i] in ['I', 'B']:
                    frac = abs(root.solution[i] - round(root.solution[i]))
                    if frac > self.int_tol:
                        frac_vars.append((i, root.solution[i], frac))

            print("Root LP Analysis:")
            print(f"  Objective value: {root.lower_bound:.6f}")
            print(f"  Fractional integer variables: {len(frac_vars)} / {sum(1 for t in self.problem.integrality if t in ['I','B'])}")
            if len(frac_vars) > 0:
                print("  First 10 fractional vars (index, value, distance_to_integer):")
                for idx, val, frac in frac_vars[:10]:
                    print(f"    x[{idx}] = {val:.8f}, frac_dist = {frac:.6f} (tol={self.int_tol:.2e})")
            print()

        pbar = tqdm(desc="B&B Search", unit=" nodes", disable=not self.verbose)

        while not queue.is_empty():
            pbar.update(1)

            if time_limit:
                elapsed = time.time() - start_time
                if elapsed > time_limit:
                    pbar.close()
                    if self.verbose:
                        print(f"\n Time limit ({time_limit:.2f}s) reached. Returning best-so-far.")
                    break

            # Pure Best-First search: no strategy switching (use best LP bound throughout)

            node = queue.pop()
            self.nodes_explored += 1
            self.total_depth += node.depth

            if max_nodes is not None and self.nodes_explored >= max_nodes:
               pbar.close()
               if self.verbose:
                   print(" Max nodes limit reached")
               break

            if node.lower_bound >= self.incumbent - self.abs_gap_tol:
                self.pruned_by_bound += 1
                if self.nodes_explored % 10 == 0:
                    global_bound = self._compute_global_lower_bound(node, queue)
                    if self.incumbent == float('inf') or global_bound == float('inf'):
                        gap = float('inf')
                    elif self.problem.sense == 'maximize':
                        gap = ((global_bound - self.incumbent) / abs(self.incumbent) * 100
                               if self.incumbent != 0 else 0)
                    else:
                        gap = ((self.incumbent - global_bound) / abs(global_bound) * 100
                               if global_bound != 0 else 0)
                    pbar.set_description(
                        f"Nodes: {self.nodes_explored:5d} | "
                        f"LB: {global_bound:10.2f} | "
                        f"UB: {self.incumbent:10.2f} | "
                        f"Gap: {gap:6.2f}% | Q: {queue.size():5d}"
                    )
                continue

            if self.nodes_explored % 10 == 0:
                global_bound = self._compute_global_lower_bound(node, queue)
                if self.incumbent == float('inf') or global_bound == float('inf'):
                    gap = float('inf')
                elif self.problem.sense == 'maximize':
                    gap = ((global_bound - self.incumbent) / abs(self.incumbent) * 100
                           if self.incumbent != 0 else 0)
                else:
                    gap = ((self.incumbent - global_bound) / abs(global_bound) * 100
                           if global_bound != 0 else 0)
                pbar.set_description(
                    f"Nodes: {self.nodes_explored:5d} | "
                    f"LB: {global_bound:10.2f} | "
                    f"UB: {self.incumbent:10.2f} | "
                    f"Gap: {gap:6.2f}% | Q: {queue.size():5d}"
                )

            sol = node.solution
            obj = node.lower_bound

            # Try repair heuristic to find feasible integer solution
            updated = self.try_repair_heuristic(sol)

            if self.is_integer_feasible(sol):
                self.integer_feasible_nodes += 1
                if self.update_incumbent(obj, sol):
                    self.found_incumbents += 1
                continue

            branch_var = self.find_branching_variable(node)
            if branch_var is None:
                self.integer_feasible_nodes += 1
                if self.update_incumbent(obj, sol):
                    self.found_incumbents += 1
                continue

            # Intelligent child ordering (down vs up first)
            primary_dir, secondary_dir = self._order_children_smartly(node, branch_var)

            # Create children in order
            for direction in [primary_dir, secondary_dir]:
                child = self._create_child_node(node, branch_var, direction)
                if child is not None:
                    queue.push(child)

        pbar.close()

        runtime = time.time() - start_time

        if queue.is_empty():
            global_bound = self.incumbent if self.incumbent != float('inf') else float('inf')
        else:
            global_bound = queue.get_min_bound()

        if hasattr(self.problem, 'is_objective_negated') and self.problem.is_objective_negated:
            if self.incumbent != float('inf'):
                self.incumbent = -self.incumbent
            if global_bound != float('inf'):
                global_bound = -global_bound

        if self.incumbent == float('inf'):
            gap = float('inf')
        elif global_bound == float('inf'):
            gap = float('inf')
        else:
            if self.problem.sense == 'maximize':
                gap = ((global_bound - self.incumbent) / abs(self.incumbent) * 100
                       if self.incumbent != 0 else 0)
            else:
                gap = ((self.incumbent - global_bound) / abs(global_bound) * 100
                       if global_bound != 0 else 0)

        if self.verbose:
            avg_depth = (self.total_depth / self.nodes_explored) if self.nodes_explored > 0 else 0.0
            avg_lp_time = (self.lp_solve_time_total / self.lp_solve_count) if self.lp_solve_count > 0 else 0.0

            print(f"\n{'='*70}")
            print(" Solve Complete")
            print(f"{'='*70}")
            print(f"Incumbent: {self.incumbent:.6f}")
            print(f"Global Bound: {global_bound:.6f}")
            print(f"Gap: {gap:.2f}%")
            print(f"Nodes Explored: {self.nodes_explored}")
            print(f"Runtime: {runtime:.2f}s")
            print("\nStatistics")
            print(f"  Infeasibility prunes: {self.pruned_infeasible}")
            print(f"  Bound prunes: {self.pruned_by_bound}")
            print(f"  Integer-feasible nodes: {self.integer_feasible_nodes}")
            print(f"  Incumbent improvements: {self.incumbent_updates}")
            print(f"  Average node depth: {avg_depth:.2f}")
            print(f"  Average LP solve time: {avg_lp_time:.6f}s")
            print(f"{'='*70}\n")

        return self.incumbent, self.incumbent_solution, gap, self.nodes_explored, runtime
