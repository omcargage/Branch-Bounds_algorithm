# JSON Problem Format Guide

## Overview
The JSON format allows you to define Mixed Integer Programming (MIP) problems directly without using MPS files.

## File Structure

Place your JSON problem files in the `json/` folder. Each file represents one optimization problem.

## JSON Format Specification

### Basic Structure
```json
{
  "name": "Problem Name",
  "sense": "minimize",
  "num_variables": 3,
  "num_constraints": 2,
  "objective": [...],
  "variables": [...],
  "constraints": [...]
}
```

### Field Descriptions

#### 1. **Top-Level Fields**
- **name** (string): Problem identifier
- **sense** (string): "minimize" or "maximize"
- **num_variables** (integer): Total number of decision variables
- **num_constraints** (integer): Total number of constraints

#### 2. **Objective** (Array of floats)
Coefficients for the objective function.

Example for minimizing `2.5*x[0] + 3.2*x[1] + 4.1*x[2]`:
```json
"objective": [2.5, 3.2, 4.1]
```

#### 3. **Variables** (Array of objects)
Definition of each decision variable.

```json
"variables": [
  {
    "name": "x[0]",
    "lower": 0,
    "upper": 100,
    "type": "continuous"
  },
  {
    "name": "x[1]",
    "lower": 0,
    "upper": 50,
    "type": "integer"
  },
  {
    "name": "x[2]",
    "lower": 0,
    "upper": 1,
    "type": "binary"
  }
]
```

**Variable Types:**
- `"continuous"` - Any real number
- `"integer"` - Whole numbers only
- `"binary"` - Either 0 or 1

#### 4. **Constraints** (Array of objects)
Each constraint definition.

```json
"constraints": [
  {
    "name": "C1",
    "type": "<=",
    "coefficients": [1.0, 2.0, 1.0],
    "rhs": 10.0
  },
  {
    "name": "C2",
    "type": ">=",
    "coefficients": [3.0, 1.0, 0.0],
    "rhs": 5.0
  },
  {
    "name": "C3",
    "type": "=",
    "coefficients": [1.0, 0.0, -1.0],
    "rhs": 3.0
  }
]
```

**Constraint Types:**
- `"<="` or `"≤"`: Less than or equal
- `">="` or `"≥"`: Greater than or equal  
- `"="`: Equality

## Example Problem

See `example_problem.json` for a complete working example.

## How to Use

### Step 1: Create Your Problem File
Create a `.json` file in the `json/` folder with your problem definition.

### Step 2: Run the Solver
```bash
python main_json.py
```

### Step 3: Select Your Problem
The script will show a list of available JSON files. Select the one you want to solve.

### Step 4: Set Time Limit
Choose a time limit (optional):
1. No time limit
2. 60 seconds
3. Custom time in seconds

### Step 5: View Results
Solutions are saved to the `solutions/` folder with:
- Problem summary (optimal value, gap, nodes, time)
- Optimal decision variable values (x[0], x[1], ...)
- Binary solution file (.npy)

## Mathematical Notation

For this JSON problem:
```json
{
  "objective": [2.5, 3.2, 4.1],
  "constraints": [
    {"type": "<=", "coefficients": [1, 2, 1], "rhs": 10}
  ]
}
```

The mathematical formulation is:
```
Minimize: 2.5*x[0] + 3.2*x[1] + 4.1*x[2]

Subject to:
  x[0] + 2*x[1] + x[2] <= 10
  0 <= x[0] <= 100 (continuous)
  0 <= x[1] <= 50 (integer)
  0 <= x[2] <= 1 (binary)
```

## How to Create Problems with ChatGPT

Ask ChatGPT to generate JSON following this format:

**Prompt Example:**
```
Create a JSON optimization problem with:
- 4 decision variables (2 continuous, 2 integer)
- 3 constraints
- Minimize total cost

Follow this format:
{
  "name": "...",
  "sense": "minimize",
  "num_variables": 4,
  "num_constraints": 3,
  "objective": [c1, c2, c3, c4],
  "variables": [
    {"name": "x[0]", "lower": 0, "upper": 100, "type": "continuous"},
    ...
  ],
  "constraints": [
    {"name": "C1", "type": "<=", "coefficients": [...], "rhs": value},
    ...
  ]
}
```

## Notes

- Array indices must match: `len(objective) == num_variables`
- Each constraint must have `len(coefficients) == num_variables`
- Lower bounds default to 0 if omitted
- Upper bounds default to 1e20 (essentially unlimited) if omitted
- Numbers can be integers or decimals (both work)
- Constraint RHS values can be negative
