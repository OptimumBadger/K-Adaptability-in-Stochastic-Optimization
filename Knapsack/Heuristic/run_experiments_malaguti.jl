# run_experiments_malaguti.jl
# Batch runner: Assignment Phase + Evaluation Phase for the MALAGUTI Knapsack
# instances (KS small, MK small, KS_Large).
#
# Sets ENV["KS_MALAGUTI"]="1" so Assignment_Phase / Evaluation_Phase redirect
# output files into Samples/Knapsack/instances/... rather than the outer
# Samples/Knapsack/... paths (which hold new_instances-era outputs).
#
# Grid (all classes use 3 instances each: inst ∈ {1, 2, 3}):
#   KS small : n ∈ {10, 15},               S ∈ {10, 15, 20},     K ∈ {2, 3, 4, 5}
#   MK small : n ∈ {10, 15},               S ∈ {10, 15, 20, 25}, K ∈ {2, 3, 4, 5}
#   KS_Large : n ∈ {15, 20, 25, 30, 50},   S ∈ {25, 30},         K ∈ {2, 5, 10}
#   L = 100, T = 10.
#
# Paths (Malaguti):
#   Instance : Knapsack/instances/{KS,MK,KS_Large}/<prefix>.txt
#   WS       : Samples/Knapsack/instances/Binary_vectors/{KS,MK,KS_Large}/<prefix>.txt
#   Pool     : Samples/Knapsack/instances/Binary_vectors/Heuristic_solution_pool/{KS,MK}_n<n>_S100.txt
#              (Malaguti convention — one pool per (type, n), no instance number)
#
# Outputs (written by Assignment/Evaluation with KS_MALAGUTI=1 set):
#   Samples/Knapsack/instances/Selected_Candidates/<type>/<prefix>_K<K>_L<L>.txt
#   Samples/Knapsack/instances/Feasible_Solutions/<type>/<prefix>_K<K>_L<L>_T<T>.txt
#   Results/Knapsack/Malaguti/<type>/<prefix>_K<K>_L<L>.json
#
# Usage (from Knapsack/Heuristic/ or project root):
#   julia run_experiments_malaguti.jl               # all three classes
#   julia run_experiments_malaguti.jl KS_small
#   julia run_experiments_malaguti.jl MK_small
#   julia run_experiments_malaguti.jl KS_Large

ENV["KS_MALAGUTI"] = "1"

include("Evaluation_Phase.jl")   # pulls in Assignment_Phase.jl too

const L_VALUES = [20, 50, 100]
const T_POOL   = 10
const INSTS    = 1:3

const PROJECT_ROOT  = dirname(dirname(dirname(@__FILE__)))
const SAMPLES_INNER = joinpath(PROJECT_ROOT, "Samples", "Knapsack", "instances")

# Class descriptors: label → (problem_type, ns, Ss, Ks, instance_dir, ws_subdir)
const CLASSES = [
    (label = "KS_small",
     ptype = :KS,
     ns    = [10, 15],
     Ss    = [10, 15, 20],
     Ks    = [2, 3, 4, 5],
     inst_dir  = "KS",
     ws_subdir = "KS"),

    (label = "MK_small",
     ptype = :MK,
     ns    = [10, 15],
     Ss    = [10, 15, 20, 25],
     Ks    = [2, 3, 4, 5],
     inst_dir  = "MK",
     ws_subdir = "MK"),

    (label = "KS_Large",
     ptype = :KS,
     ns    = [15, 20, 25, 30, 50],
     Ss    = [25, 30],
     Ks    = [2, 5, 10],
     inst_dir  = "KS_Large",
     ws_subdir = "KS_Large"),
]


function instance_paths(cls, n, S, inst)
    prefix    = "$(string(cls.ptype))_n$(n)_S$(S)_$(inst)"
    inst_file = joinpath(PROJECT_ROOT, "Knapsack", "instances", cls.inst_dir, "$(prefix).txt")
    ws_file   = joinpath(SAMPLES_INNER, "Binary_vectors", cls.ws_subdir, "$(prefix).txt")
    return inst_file, ws_file, prefix
end

function pool_file_path(cls, n)
    # Malaguti pool convention: one pool per (type, n), no instance number.
    type_str = string(cls.ptype)
    return joinpath(SAMPLES_INNER, "Binary_vectors", "Heuristic_solution_pool",
                    "$(type_str)_n$(n)_S100.txt")
end

function selected_policies_path(cls, prefix, K, L)
    # Output written by assignment_phase (with KS_MALAGUTI=1) under instances/...
    type_str = string(cls.ptype)
    return joinpath(SAMPLES_INNER, "Selected_Candidates", type_str,
                    "$(prefix)_K$(K)_L$(L).txt")
end


function feasible_out_path(cls, prefix, K, L, T)
    type_str = string(cls.ptype)
    return joinpath(SAMPLES_INNER, "Feasible_Solutions", type_str,
                    "$(prefix)_K$(K)_L$(L)_T$(T).txt")
end

function results_json_path(cls, prefix, K, L)
    type_str = string(cls.ptype)
    return joinpath(PROJECT_ROOT, "Results", "Knapsack", "Malaguti", type_str,
                    "$(prefix)_K$(K)_L$(L).json")
end


function run_for_class(cls)
    println("\n" * "#"^70)
    println("# CLASS: $(cls.label)   ptype=$(cls.ptype)")
    println("#"^70)

    total   = length(cls.ns) * length(cls.Ss) * length(INSTS) * length(cls.Ks) * length(L_VALUES)
    done    = 0
    skipped = 0
    failed  = String[]

    for n in cls.ns
        for S in cls.Ss, inst in INSTS
            inst_file, ws_file, prefix = instance_paths(cls, n, S, inst)
            pool_file = pool_file_path(cls, n)

            check_ok = true
            for (fpath, ftype) in [(inst_file, "instance"), (ws_file, "WS"), (pool_file, "pool")]
                if !isfile(fpath)
                    msg = "MISSING $ftype: $fpath"
                    println("  $msg"); push!(failed, msg)
                    check_ok = false
                end
            end
            if !check_ok
                done += length(cls.Ks) * length(L_VALUES)
                continue
            end

            for K in cls.Ks, L in L_VALUES
                done += 1
                # Skip if both outputs (Feasible_Solutions and JSON) already exist.
                fs_out   = feasible_out_path(cls, prefix, K, L, T_POOL)
                json_out = results_json_path(cls, prefix, K, L)
                if isfile(fs_out) && isfile(json_out)
                    println("[$done/$total]  SKIP  $(prefix)  K=$K  L=$L (both outputs exist)")
                    skipped += 1
                    continue
                end

                println("\n[$done/$total]  $(cls.label)  $(prefix)  K=$K  L=$L")

                sel_path = selected_policies_path(cls, prefix, K, L)

                local assign_result
                try
                    assign_result = assignment_phase(inst_file, pool_file, K, L, cls.ptype; T=T_POOL)
                catch e
                    msg = "Assignment failed: $(prefix) K=$K L=$L — $e"
                    println("  ERROR: $msg"); push!(failed, msg); continue
                end

                if get(assign_result, "infeasible", false)
                    println("  REF infeasible — skipping evaluation phase.")
                    continue
                end

                if !isfile(sel_path)
                    msg = "Selected file not found after assignment: $sel_path"
                    println("  ERROR: $msg"); push!(failed, msg)
                    continue
                end

                try
                    evaluation_phase(inst_file, ws_file, sel_path, K, L, cls.ptype)
                catch e
                    msg = "Evaluation failed: $(prefix) K=$K L=$L — $e"
                    println("  ERROR: $msg"); push!(failed, msg)
                end
            end
        end
    end

    println("\n" * "="^70)
    println("$(cls.label) complete.  Skipped: $skipped, Failed: $(length(failed))")
    for f in failed
        println("  ✗ $f")
    end
end


# ── Entry point ───────────────────────────────────────────────────────────────

arg1 = length(ARGS) >= 1 ? ARGS[1] : ""

classes_to_run = if arg1 == ""
    CLASSES
else
    matches = filter(c -> c.label == arg1, CLASSES)
    if isempty(matches)
        println("Unknown class '$arg1'. Options: KS_small, MK_small, KS_Large, or no argument.")
        exit(1)
    end
    matches
end

for cls in classes_to_run
    run_for_class(cls)
end

println("\nAll Malaguti runs done.")
