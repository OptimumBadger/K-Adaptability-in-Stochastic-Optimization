# Candidate Selection via Stochastic IP

Solves K-adaptable two-stage stochastic integer programs for three problem classes: Knapsack (KS/MK, with and without recourse), Facility Location (FL) and Transmission Switching (TS).

## Algorithms

| Folder | Contents |
|---|---|
| `CCG/` | Exact column-and-constraint generation: assignment formulation (`CG_AF_*.jl`, MIP or branch-and-bound pricing) and subset formulation (`CG_SF_*.jl`). Shared core: `ColumnGenerationCore.jl`, `BranchAndBound*.jl`. See `CCG/README.md`. |
| `Compact/` | Compact (extensive) formulations solved directly by Gurobi. |
| `Knapsack/`, `Facility_Location/`, `Transmission_Switching/` | Problem instances, generators and the scenario-based heuristic (`Heuristic/`: candidate generation → assignment → evaluation). |
| `Samples/` | Scenarios, binary-vector pools and initial subsets fed to the algorithms. |

