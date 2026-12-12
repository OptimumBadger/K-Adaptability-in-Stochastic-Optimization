# run_experiments_recourse.jl
# Batch runner: Assignment Phase Recourse + Evaluation Phase Recourse for all NEW KS and MK instances.
#
# Grid (same as run_experiments.jl):
#   N            ∈ {10, 20, 30, 40, 50}
#   S            ∈ {25, 50, 100}
#   base inst    : n=10→1, n=20→2, n=30/40/50→3
#   K            ∈ {2, 3, 4, 5}
#   L            = 100
#   T_POOL       = 10
#
# Paths:
#   Instance file     : Knapsack/new_instances/{KS,MK}/<prefix>.txt
#   Pool (recourse)   : Samples/Knapsack/Binary_vectors/Heuristic_solution_pool_recourse/<type>_n<n>_<inst>_S300.txt
#   WS binary (eval)  : Samples/Knapsack/Binary_vectors/{KS,MK}_Recourse/<prefix>.txt
#   Selected policies : Samples/Knapsack/Selected_Candidates_Recourse/{KS,MK}/<prefix>_K<K>_L<L>.txt
#                       (written by Assignment_Phase_Recourse.jl)
#
# Usage (from Knapsack/Heuristic/ or project root):
#   julia run_experiments_recourse.jl           # both KS and MK
#   julia run_experiments_recourse.jl KS        # KS only
#   julia run_experiments_recourse.jl MK        # MK only

include("Evaluation_Phase_Recourse.jl")   # pulls in Assignment_Phase_Recourse.jl too

const K_VALUES = [2, 3, 4, 5, 10, 15]
const L_VALUES = [100, 200, 300]
const N_VALUES = [10, 20, 30, 40, 50]
const S_VALUES = [25, 50, 100]
const T_POOL   = 10

const INSTANCES_PER_N = Dict(10 => 1, 20 => 2, 30 => 3, 40 => 3, 50 => 3)

const PROJECT_ROOT = dirname(dirname(dirname(@__FILE__)))
const _LOW = get(ENV, "KS_LOW", "") == "1"

function instance_paths_r(problem_type::Symbol, n::Int, S::Int, inst::Int)
    type_str  = string(problem_type)
    prefix    = "$(type_str)_n$(n)_S$(S)_$(inst)"
    inst_dir  = _LOW ? "$(type_str)_low"                : type_str
    ws_dir    = _LOW ? "$(type_str)_low_Recourse"       : "$(type_str)_Recourse"
    inst_file = joinpath(PROJECT_ROOT, "Knapsack", "new_instances", inst_dir, "$(prefix).txt")
    ws_file   = joinpath(PROJECT_ROOT, "Samples", "Knapsack", "Binary_vectors",
                         ws_dir, "$(prefix).txt")
    return inst_file, ws_file, prefix
end

function pool_file_path_r(problem_type::Symbol, n::Int, inst::Int)
    type_str = string(problem_type)
    pool_dir = _LOW ? "Heuristic_solution_pool_low_recourse" : "Heuristic_solution_pool_recourse"
    return joinpath(PROJECT_ROOT, "Samples", "Knapsack", "Binary_vectors",
                    pool_dir,
                    "$(type_str)_n$(n)_$(inst)_S300.txt")
end

function selected_policies_path_r(problem_type::Symbol, prefix::String, K::Int, L::Int)
    type_str = string(problem_type)
    sel_root = _LOW ? "Selected_Candidates_Recourse_low" : "Selected_Candidates_Recourse"
    return joinpath(PROJECT_ROOT, "Samples", "Knapsack", sel_root,
                    type_str, "$(prefix)_K$(K)_L$(L).txt")
end

function run_for_type_r(problem_type::Symbol)
    println("\n" * "#"^70)
    println("# PROBLEM TYPE (recourse): $problem_type")
    println("#"^70)

    total = sum(INSTANCES_PER_N[n] for n in N_VALUES) *
            length(S_VALUES) * length(K_VALUES) * length(L_VALUES)
    done   = 0
    failed = String[]

    for n in N_VALUES
        for inst in 1:INSTANCES_PER_N[n], S in S_VALUES
            inst_file, ws_file, prefix = instance_paths_r(problem_type, n, S, inst)
            pool_file = pool_file_path_r(problem_type, n, inst)

            if !isfile(inst_file)
                push!(failed, "MISSING instance: $inst_file"); continue
            end
            if !isfile(ws_file)
                push!(failed, "MISSING WS file: $ws_file");  continue
            end
            if !isfile(pool_file)
                push!(failed, "MISSING pool file: $pool_file"); continue
            end

            for K in K_VALUES, L in L_VALUES
                done += 1
                println("\n[$done/$total]  $(prefix)  K=$K  L=$L")

                sel_path = selected_policies_path_r(problem_type, prefix, K, L)

                # ── Assignment Phase Recourse ────────────────────────────────
                local assign_result
                try
                    assign_result = assignment_phase_recourse(inst_file, pool_file, K, L, problem_type; T=T_POOL)
                catch e
                    msg = "Assignment failed: $(prefix) K=$K L=$L — $e"
                    println("  ERROR: $msg"); push!(failed, msg); continue
                end

                if get(assign_result, "infeasible", false)
                    println("  REF infeasible — skipping evaluation phase.")
                    continue
                end

                # ── Evaluation Phase Recourse ────────────────────────────────
                if !isfile(sel_path)
                    msg = "Selected policies file not found after assignment: $sel_path"
                    println("  ERROR: $msg"); push!(failed, msg); continue
                end

                try
                    evaluation_phase_recourse(inst_file, ws_file, sel_path, K, L, problem_type)
                catch e
                    msg = "Evaluation failed: $(prefix) K=$K L=$L — $e"
                    println("  ERROR: $msg"); push!(failed, msg)
                end
            end
        end
    end

    println("\n" * "="^70)
    println("$(problem_type) recourse complete.  Failed: $(length(failed))")
    for f in failed; println("  ✗ $f"); end
end

# ── Entry point ───────────────────────────────────────────────────────────────

arg1 = length(ARGS) >= 1 ? uppercase(ARGS[1]) : ""

types_to_run = if arg1 == ""
    [:KS, :MK]
elseif arg1 == "KS"
    [:KS]
elseif arg1 == "MK"
    [:MK]
else
    println("Unknown argument '$(ARGS[1])'. Use KS, MK, or no argument.")
    exit(1)
end

for pt in types_to_run
    run_for_type_r(pt)
end

println("\nAll done.")
