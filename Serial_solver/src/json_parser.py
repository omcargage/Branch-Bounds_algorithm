"""
JSON Problem Parser - Convert JSON format to MIProblem
"""

import json
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional
import numpy as np
from scipy.sparse import csr_matrix, lil_matrix


@dataclass
class MIProblem:
    """Container for problem parameters."""
    name: str
    c: np.ndarray                          # Objective coefficients
    A: csr_matrix                          # Combined constraint matrix (sparse)
    b_lower: np.ndarray                    # Constraint lower bounds
    b_upper: np.ndarray                    # Constraint upper bounds
    col_lower: np.ndarray                  # Variable lower bounds
    col_upper: np.ndarray                  # Variable upper bounds
    integrality: np.ndarray                # Variable types: 'C', 'I', 'B'
    sense: str                             # 'minimize' or 'maximize' (original from JSON)
    num_variables: int
    num_constraints: int
    is_objective_negated: bool = False     # True if coefficients were negated for conversion


def parse_json_problem(filepath: str) -> MIProblem:
    """    
    JSON Format:
    {
      "name": "problem_name",
      "sense": "minimize",
      "num_variables": 3,
      "num_constraints": 2,
      "objective": [1.0, 2.0, 3.0],
      "variables": [
        {"name": "x[0]", "lower": 0, "upper": 100, "type": "continuous"},
        {"name": "x[1]", "lower": 0, "upper": 50, "type": "integer"},
        {"name": "x[2]", "lower": 0, "upper": 1, "type": "binary"}
      ],
      "constraints": [
        {"name": "C1", "type": "<=", "coefficients": [1, 2, 1], "rhs": 10},
        {"name": "C2", "type": ">=", "coefficients": [3, 1, 0], "rhs": 5}
      ]
    }
    """
    
    if not Path(filepath).exists():
        raise FileNotFoundError(f"File not found: {filepath}")
    
    with open(filepath, 'r') as f:
        data = json.load(f)
    
    # Extract basic info
    name = data.get('name', 'unknown')
    sense = data.get('sense', 'minimize').lower()
    num_variables = data.get('num_variables', 0)
    num_constraints = data.get('num_constraints', 0)
    
    if num_variables <= 0 or num_constraints <= 0:
        raise ValueError("num_variables and num_constraints must be positive")
    
    # Objective coefficients
    c = np.array(data.get('objective', []), dtype=np.float64)
    if len(c) != num_variables:
        raise ValueError(f"Objective has {len(c)} coefficients but {num_variables} variables expected")
    
    # Track if we negate for conversion
    is_objective_negated = False
    
    # Converting maximize to minimize by negating coefficients
    # because SciPy's milp() only supports minimization
    if sense == 'maximize':
        c = -c  
        is_objective_negated = True
    
    # Variable bounds and types
    col_lower = np.zeros(num_variables, dtype=np.float64)
    col_upper = np.full(num_variables, 1e20, dtype=np.float64)
    integrality = np.array(['C'] * num_variables, dtype=object)
    
    variables = data.get('variables', [])
    if len(variables) != num_variables:
        raise ValueError(f"Expected {num_variables} variables, got {len(variables)}")
    
    for idx, var in enumerate(variables):
        col_lower[idx] = float(var.get('lower', 0))
        col_upper[idx] = float(var.get('upper', 1e20))
        var_type = var.get('type', 'continuous').lower()
        
        if var_type == 'continuous':
            integrality[idx] = 'C'
        elif var_type == 'integer':
            integrality[idx] = 'I'
        elif var_type == 'binary':
            integrality[idx] = 'B'
        else:
            raise ValueError(f"Unknown variable type: {var_type}")
    
    # Constraint matrix
    A = lil_matrix((num_constraints, num_variables), dtype=np.float64)
    b_lower = np.full(num_constraints, -1e20, dtype=np.float64)
    b_upper = np.full(num_constraints, 1e20, dtype=np.float64)
    
    constraints = data.get('constraints', [])
    if len(constraints) != num_constraints:
        raise ValueError(f"Expected {num_constraints} constraints, got {len(constraints)}")
    
    for idx, constraint in enumerate(constraints):
        constraint_type = constraint.get('type', '<=').strip()
        coefficients = constraint.get('coefficients', [])
        rhs = float(constraint.get('rhs', 0))
        
        if len(coefficients) != num_variables:
            raise ValueError(f"Constraint {idx} has {len(coefficients)} coefficients but {num_variables} expected")
        
        # Set coefficients
        for j, coeff in enumerate(coefficients):
            A[idx, j] = float(coeff)
        
        # Set bounds based on constraint type
        if constraint_type == '<=':
            b_lower[idx] = -1e20
            b_upper[idx] = rhs
        elif constraint_type == '>=':
            b_lower[idx] = rhs
            b_upper[idx] = 1e20
        elif constraint_type == '=':
            b_lower[idx] = rhs
            b_upper[idx] = rhs
        else:
            raise ValueError(f"Unknown constraint type: {constraint_type}")
    
    # Convert to CSR format
    A = A.tocsr()
    
    # Create problem object
    problem = MIProblem(
        name=name,
        c=c,
        A=A,
        b_lower=b_lower,
        b_upper=b_upper,
        col_lower=col_lower,
        col_upper=col_upper,
        integrality=integrality,
        sense=sense,
        num_variables=num_variables,
        num_constraints=num_constraints,
        is_objective_negated=is_objective_negated
    )
    
    return problem
