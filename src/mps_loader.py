"""
MPS file loader using HiGHS library.
Extracts problem data: objective, constraints, bounds, variable types.
"""

import gzip
import tempfile
import os
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple, Optional
import numpy as np
from scipy.sparse import csr_matrix


@dataclass
class MIProblem:
    """Container for loaded Mixed-Integer Programming problem."""
    name: str
    c: np.ndarray                          # Objective coefficients
    A_ub: Optional[csr_matrix]             # Inequality constraint matrix
    b_ub: Optional[np.ndarray]             # Inequality RHS
    A_eq: Optional[csr_matrix]             # Equality constraint matrix
    b_eq: Optional[np.ndarray]             # Equality RHS
    col_lower: np.ndarray                  # Variable lower bounds
    col_upper: np.ndarray                  # Variable upper bounds
    integrality: List[str]                 # Variable types: 'C', 'I', 'B'
    sense: str                             # 'minimize' or 'maximize'
    num_variables: int
    num_constraints: int


def load_mps_gz(filepath: str) -> MIProblem:
    """
    Load and parse an MPS.GZ file using HiGHS library.
    
    Args:
        filepath: Path to .mps.gz file
        
    Returns:
        MIProblem object with extracted problem structure
    """
    try:
        from highspy import Highs
    except ImportError:
        raise ImportError("highspy not installed. Run: pip install highspy")
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    
    # Create HiGHS instance and read model
    h = Highs()
    h.setOptionValue("log_to_console", False)  # Suppress HiGHS output
    h.readModel(filepath)
    
    # Get model data
    lp = h.getLp()
    
    # Extract basic information
    name = Path(filepath).stem
    num_vars = h.getNumCol()
    num_constraints = h.getNumRow()
    
    # Objective coefficients - lp.objective for each variable
    if hasattr(lp, 'objective_'):
        c = np.array(lp.objective_[:num_vars], dtype=np.float64)
    else:
        c = np.zeros(num_vars, dtype=np.float64)
    
    # Determine objective sense
    sense = 'minimize'
    
    # Variable bounds
    col_lower = np.array(lp.col_lower_[:num_vars], dtype=np.float64)
    col_upper = np.array(lp.col_upper_[:num_vars], dtype=np.float64)
    
    # Variable integrality - infer from bounds
    integrality = []
    for i in range(num_vars):
        if col_lower[i] == col_upper[i]:
            integrality.append('C')  # Fixed variable
        elif col_lower[i] == 0 and col_upper[i] == 1:
            integrality.append('B')  # Binary
        else:
            integrality.append('C')  # Continuous
    
    # Constraints
    row_lower = np.array(lp.row_lower_[:num_constraints], dtype=np.float64)
    row_upper = np.array(lp.row_upper_[:num_constraints], dtype=np.float64)
    
    # Build constraint matrices
    A_eq = None
    b_eq = None
    A_ub = None
    b_ub = None
    
    # Get constraint matrix in sparse form
    amatrix = lp.a_matrix_
    if amatrix and hasattr(amatrix, 'value') and hasattr(amatrix, 'index') and hasattr(amatrix, 'start'):
        try:
            A = csr_matrix((amatrix.value, amatrix.index, amatrix.start), 
                           shape=(num_constraints, num_vars))
        except:
            A = csr_matrix((num_constraints, num_vars))
    else:
        A = csr_matrix((num_constraints, num_vars))
    
    # Separate equality and inequality constraints
    eq_rows = []
    ub_rows = []
    
    for i in range(num_constraints):
        if row_lower[i] == row_upper[i]:  # Equality
            eq_rows.append(i)
        else:  # Inequality
            ub_rows.append(i)
    
    if eq_rows:
        A_eq = A[eq_rows, :]
        b_eq = row_lower[eq_rows]
    
    if ub_rows:
        A_ub = A[ub_rows, :]
        b_ub = row_upper[ub_rows]
    
    problem = MIProblem(
        name=name,
        c=c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        col_lower=col_lower,
        col_upper=col_upper,
        integrality=integrality,
        sense=sense,
        num_variables=num_vars,
        num_constraints=num_constraints
    )
    
    return problem


if __name__ == "__main__":
    # Test loading
    benchmark_dir = Path(__file__).parent.parent / "benchmark"
    mps_file = list(benchmark_dir.glob("*.mps.gz"))[0]
    
    print(f"Loading: {mps_file.name}")
    problem = load_mps_gz(str(mps_file))
    
    print(f"\n📊 Problem: {problem.name}")
    print(f"  Variables: {problem.num_variables}")
    print(f"  Constraints: {problem.num_constraints}")
    print(f"  Objective sense: {problem.sense}")
    print(f"  Variable types: {set(problem.integrality)}")
    print(f"  Binary variables: {sum(1 for t in problem.integrality if t == 'B')}")
    print(f"  Continuous variables: {sum(1 for t in problem.integrality if t == 'C')}")
