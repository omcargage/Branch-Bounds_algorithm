

import os
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
from scipy.sparse import csr_matrix
import gzip


@dataclass
class MIProblem:

    name: str
    c: np.ndarray                          # Objective coefficients
    A: csr_matrix                          # Constraint matrix (both eq and ineq)
    b_lower: np.ndarray                    # Constraint lower bounds
    b_upper: np.ndarray                    # Constraint upper bounds
    col_lower: np.ndarray                  # Variable lower bounds
    col_upper: np.ndarray                  # Variable upper bounds
    integrality: List[str]                 # Variable types: 'C', 'I', 'B'
    sense: str                             # 'minimize' or 'maximize'
    num_variables: int
    num_constraints: int
    is_objective_negated: bool = False     # True if coefficients were negated for conversion
    
    # HiGHS integration (added for persistent solver)
    highs_instance: Optional[object] = None    # Persistent HiGHS instance
    presolve_mapping: Optional[dict] = None    # Presolve variable/constraint mapping
    is_presolved: bool = False                 # Whether presolve was applied


def parse_mps_gz(filepath: str) -> MIProblem:

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    
    # Read and decompress
    with gzip.open(filepath, 'rb') as f:
        lines = f.read().decode('utf-8').strip().split('\n')
    
    name = Path(filepath).stem
    

    obj_name = None
    variable_names = []
    constraint_names = []
    constraint_types = {}  # E=equality, L=<=, G=>=
    
    objective_coeffs = {}
    constraint_matrix = {}  # (constraint_idx, var_idx) -> coefficient
    constraint_rhs = {}
    var_bounds = {}
    integer_vars = set()  # Track which variables are declared as integer
    in_integer_section = False  # Track if we're in INTORG...INTEND section
    
    section = None
    
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        

        if not line.strip() or line.startswith('*'):
            continue

        if line.startswith('NAME'):
            name = line.split()[1] if len(line.split()) > 1 else name
            continue
        
        if line.startswith('ROWS'):
            section = 'ROWS'
            continue
        elif line.startswith('COLUMNS'):
            section = 'COLUMNS'
            continue
        elif line.startswith('RHS'):
            section = 'RHS'
            continue
        elif line.startswith('BOUNDS'):
            section = 'BOUNDS'
            continue
        elif line.startswith('ENDATA'):
            break
        

        if section == 'ROWS':
            parts = line.split()
            if len(parts) >= 2:
                row_type = parts[0]
                row_name = parts[1]
                if row_type == 'N':
                    obj_name = row_name
                else:
                    constraint_names.append(row_name)
                    constraint_types[row_name] = row_type
        
        elif section == 'COLUMNS':
            parts = line.split()
            

            if len(parts) >= 2 and 'MARKER' in parts[1]:
                if len(parts) >= 3:
                    if 'INTORG' in parts[2]:
                        in_integer_section = True
                    elif 'INTEND' in parts[2]:
                        in_integer_section = False
                continue
            
            if len(parts) >= 3:
                var_name = parts[0]
                if var_name not in variable_names:
                    variable_names.append(var_name)
                    var_bounds[var_name] = (0, float('inf'))
                
                # Track if this variable appears in integer section
                # (even if it was seen before, mark it as integer if we're in INTORG)
                if in_integer_section:
                    integer_vars.add(var_name)
                

                for j in range(1, len(parts), 2):
                    if j + 1 < len(parts):
                        try:
                            constr = parts[j]
                            coeff = float(parts[j+1])
                            
                            if constr == obj_name:
                                objective_coeffs[var_name] = coeff
                            else:
                                constr_idx = constraint_names.index(constr) if constr in constraint_names else -1
                                var_idx = variable_names.index(var_name)
                                if constr_idx >= 0:
                                    constraint_matrix[(constr_idx, var_idx)] = coeff
                        except (ValueError, IndexError):
                            continue
        
        elif section == 'RHS':
            parts = line.split()
            if len(parts) >= 3:
                # Parse RHS pairs
                for j in range(1, len(parts), 2):
                    if j + 1 < len(parts):
                        constr = parts[j]
                        rhs_val = float(parts[j+1])
                        if constr in constraint_names:
                            constraint_rhs[constr] = rhs_val
        
        elif section == 'BOUNDS':
            parts = line.split()
            if len(parts) >= 3:
                bound_type = parts[0]
                var_name = parts[2]
                
                if var_name not in var_bounds:
                    var_bounds[var_name] = (0, float('inf'))
                
                if bound_type == 'LO':  # Lower bound
                    val = float(parts[3]) if len(parts) > 3 else 0
                    lower, upper = var_bounds[var_name]
                    var_bounds[var_name] = (val, upper)
                elif bound_type == 'UP':  # Upper bound
                    val = float(parts[3]) if len(parts) > 3 else float('inf')
                    lower, upper = var_bounds[var_name]
                    var_bounds[var_name] = (lower, val)
                elif bound_type == 'FX':  # Fixed
                    val = float(parts[3]) if len(parts) > 3 else 0
                    var_bounds[var_name] = (val, val)
    

    num_vars = len(variable_names)
    num_constraints = len(constraint_names)
    
    # Objective
    c = np.zeros(num_vars)
    for i, var in enumerate(variable_names):
        c[i] = objective_coeffs.get(var, 0)
    
    # Variable bounds
    col_lower = np.zeros(num_vars)
    col_upper = np.full(num_vars, float('inf'))
    for i, var in enumerate(variable_names):
        lower, upper = var_bounds.get(var, (0, float('inf')))
        col_lower[i] = lower
        col_upper[i] = upper if upper != float('inf') else 1e20  # Cap infinity
    
    # Constraint bounds
    b_lower = np.zeros(num_constraints)
    b_upper = np.zeros(num_constraints)
    for i, constr in enumerate(constraint_names):
        ctype = constraint_types.get(constr, 'L')
        rhs = constraint_rhs.get(constr, 0)
        
        if ctype == 'E':  # Equality
            b_lower[i] = rhs
            b_upper[i] = rhs
        elif ctype == 'L':  # <=
            b_lower[i] = -1e20
            b_upper[i] = rhs
        elif ctype == 'G':  # >=
            b_lower[i] = rhs
            b_upper[i] = 1e20
    
    # Build constraint matrix
    row_indices = []
    col_indices = []
    data = []
    
    for (row, col), val in constraint_matrix.items():
        row_indices.append(row)
        col_indices.append(col)
        data.append(val)
    
    A = csr_matrix((data, (row_indices, col_indices)), shape=(num_constraints, num_vars))
    
   
    integrality = []
    for i, var in enumerate(variable_names):
        # Check integer declaration FIRST (from MARKER INTORG...INTEND)
        # This takes precedence over inferred binary status from bounds
        if var in integer_vars:
            integrality.append('I')  # Integer (explicitly declared in MPS)
        elif col_lower[i] == col_upper[i]:
            integrality.append('C')  # Fixed (no type info, assume continuous)
        elif col_lower[i] == 0 and col_upper[i] == 1:
            integrality.append('B')  # Binary (inferred from bounds)
        else:
            integrality.append('C')  # Continuous (default)
    
    # Ensure integrality is a proper list, not array
    integrality = list(integrality)
    
    # Initialize persistent HiGHS instance for this problem
    highs_h = None
    try:
        from highspy import Highs
        highs_h = Highs()
        highs_h.setOptionValue("log_to_console", False)
        highs_h.readModel(filepath)
        # Enable basis information for warm starts
        highs_h.setOptionValue("presolve", "on")
    except Exception as e:
        pass  # Continue without HiGHS if unavailable
    
    problem = MIProblem(
        name=name,
        c=c,
        A=A,
        b_lower=b_lower,
        b_upper=b_upper,
        col_lower=col_lower,
        col_upper=col_upper,
        integrality=integrality,
        sense='minimize',
        num_variables=num_vars,
        num_constraints=num_constraints,
        is_objective_negated=False,
        highs_instance=highs_h,
        presolve_mapping=None,
        is_presolved=False
    )
    
    return problem


if __name__ == "__main__":
    benchmark_dir = Path(__file__).parent.parent / "benchmark"
    mps_file = list(benchmark_dir.glob("*.mps.gz"))[0]
    
    print(f"Parsing: {mps_file.name}")
    problem = parse_mps_gz(str(mps_file))
    
    print(f"\n Problem: {problem.name}")
    print(f"  Variables: {problem.num_variables}")
    print(f"  Constraints: {problem.num_constraints}")
    print(f"  Objective sense: {problem.sense}")
    print(f"  Variable types: {set(problem.integrality)}")
    print(f"  Binary variables: {sum(1 for t in problem.integrality if t == 'B')}")
    print(f"  Continuous variables: {sum(1 for t in problem.integrality if t == 'C')}")
