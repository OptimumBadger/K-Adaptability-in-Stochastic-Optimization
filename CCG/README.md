# CCG/ — column (and constraint) generation solvers

Run every entry point **from the repository root**, e.g.
`julia CCG/CG_AF_Knapsack.jl KS <instance> <K> <L> <pool_file> <work_budget> [BB]`.
Each entry point prints its full argument list when run without arguments.
Set `CCG_RESULTS_DIR=<dir>` to write result JSONs somewhere other than the default
`Results/...` tree (use this for test runs so paper results are not overwritten).

## Entry points (what you run)

| Problem | Assignment formulation (CCG-MIP / CCG-BB) | Subset formulation (Subset CG) |
|---|---|---|
| Knapsack, no recourse (NR) | `CG_AF_Knapsack.jl` | `CG_SF_Knapsack.jl` |
| Knapsack, with recourse (R) | `CG_AF_KnapsackRecourse.jl` | `CG_SF_KnapsackRecourse.jl` |
| Facility location | `CG_AF_FL.jl` | `CG_SF_FL.jl` |
| Transmission switching | `CG_AF_TS.jl` | `CG_SF_TS.jl` |

AF pricing mode is chosen by an optional argument: omitted → MIP pricing (`std`),
`BB` / `BB_F` / `BB_P` / `BB_FA` → specialised branch-and-bound pricing.
AF initial columns = first `L` vectors of `pool_file` (+ an all-zeros column).
SF initial columns = the initial-subsets file built by `Create_Partitions_*`.

## Shared core

| File | Role |
|---|---|
| `ColumnGenerationCore.jl` | CG loop for AF (`column_generation_algorithm`) and SF (`sf_column_generation_algorithm`): master, pricing, work/time budgets, iteration logs |
| `AssignmentFormulation.jl` | AF restricted master (problem independent) |
| `SubsetFormulation.jl` | SF restricted master (problem independent) |
| `BranchAndBoundCore.jl` | Generic B&B for AF pricing |

## Problem-specific files

| Problem | Files |
|---|---|
| Knapsack NR | `KnapsackAF.jl`, `KnapsackSF.jl`, `BranchAndBoundKnapsack.jl` |
| Knapsack R | `KnapsackRecourseAF.jl`, `KnapsackRecourseSF.jl`, `BranchAndBoundKnapsackRecourse.jl` |
| Knapsack SF inputs | `Create_Partitions_Knapsack.jl`, `Create_Partitions_Knapsack_Recourse.jl` (build SF initial subsets) |
| Facility location | `FacilityLocationAF.jl` (AF pricing + the pricing dispatcher `build_pricing_model_AF_FL`), `FacilityLocationSF.jl`, `BranchAndBoundFL.jl`, `BranchAndBound.jl` (shim: includes Core + FL) |
| Transmission switching | `TransmissionSwitchingAF.jl`, `TransmissionSwitchingSF.jl` |
| FL/TS file readers | `CGUtilities.jl` (includes `Samples/FL/FLUtilities.jl`, `Samples/TS/TSUtilities.jl`) |

Compact formulations live in `../Compact/`.

## Archived (2026-12-11) → `../archive/CCG/`

- Unreferenced experiments: standalone Lagrangian pricing, FL partition builders,
  old TS CG, subproblem benchmark, BB first-iteration diagnostic.
- FL pricing variants not used in the paper: decomposition pricing modes 1–7
  (`FacilityLocationAFDecomposition.jl`, Cuts 32/33/34) and grouped / Lagrangian /
  partition B&B (`GroupBranchAndBound.jl`, `LagrangianBranchAndBound.jl`,
  `LagrangianPartitionBranchAndBound.jl`). `CG_AF_FL.jl` now accepts only standard
  MIP or `BB`/`BB_F`/`BB_P` pricing. To restore a variant, move its file back and
  re-add its `include` + dispatcher branch (the old dispatcher is at the end of
  `archive/CCG/FacilityLocationAFDecomposition.jl`).
