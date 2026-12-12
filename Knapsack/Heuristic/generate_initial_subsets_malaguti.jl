# generate_initial_subsets_malaguti.jl
# Batch: create InitialSubsets files for all 258 Malaguti combos by wrapping
# CCG/Create_Partitions_Knapsack.jl.
#
# Behavior per combo (type, n, S, K, inst):
#   - If Feasible_Solutions/<type>/<prefix>_K{K}_L100_T10.txt EXISTS →
#         call Create_Partitions_Knapsack with that as input → produces T·K subsets.
#   - If it DOES NOT exist (Assignment REF was infeasible) →
#         call Create_Partitions_Knapsack with "none" → produces a single
#         full-set membership vector [1,1,…,1] of length S.
#
# Output goes to Samples/Knapsack/instances/InitialSubsets/<type>/<prefix>_K{K}.txt.
#
# Usage:
#   julia Knapsack/Heuristic/generate_initial_subsets_malaguti.jl               # all
#   julia Knapsack/Heuristic/generate_initial_subsets_malaguti.jl KS_small
#   julia Knapsack/Heuristic/generate_initial_subsets_malaguti.jl MK_small
#   julia Knapsack/Heuristic/generate_initial_subsets_malaguti.jl KS_Large

const PROJECT_ROOT = dirname(dirname(dirname(@__FILE__)))
const SAMPLES_INNER = joinpath(PROJECT_ROOT, "Samples", "Knapsack", "instances")
const CP_SCRIPT     = joinpath(PROJECT_ROOT, "CCG", "Create_Partitions_Knapsack.jl")

const L      = 100
const T_POOL = 10
const INSTS  = 1:3

const CLASSES = [
    (label = "KS_small",
     ptype_str = "KS",
     ns    = [10, 15],
     Ss    = [10, 15, 20],
     Ks    = [2, 3, 4, 5],
     inst_dir  = "KS",
     type_folder = "KS"),

    (label = "MK_small",
     ptype_str = "MK",
     ns    = [10, 15],
     Ss    = [10, 15, 20, 25],
     Ks    = [2, 3, 4, 5],
     inst_dir  = "MK",
     type_folder = "MK"),

    (label = "KS_Large",
     ptype_str = "KS",
     ns    = [15, 20, 25, 30, 50],
     Ss    = [25, 30],
     Ks    = [2, 5, 10],
     inst_dir  = "KS_Large",
     type_folder = "KS"),
]


function paths(cls, n, S, K, inst)
    prefix    = "$(cls.ptype_str)_n$(n)_S$(S)_$(inst)"
    inst_file = joinpath(PROJECT_ROOT, "Knapsack", "instances", cls.inst_dir, "$(prefix).txt")
    fs_file   = joinpath(SAMPLES_INNER, "Feasible_Solutions", cls.type_folder,
                         "$(prefix)_K$(K)_L$(L)_T$(T_POOL).txt")
    is_file   = joinpath(SAMPLES_INNER, "InitialSubsets", cls.type_folder,
                         "$(prefix)_K$(K).txt")
    return prefix, inst_file, fs_file, is_file
end


function process_class(cls)
    println("\n" * "#"^70)
    println("# CLASS: $(cls.label)   ptype_str=$(cls.ptype_str)")
    println("#"^70)

    total   = length(cls.ns) * length(cls.Ss) * length(cls.Ks) * length(INSTS)
    done    = 0
    from_fs = 0   # generated from real Feasible_Solutions
    fallback = 0  # generated as full-set-only (Feasible_Solutions missing)
    failed  = String[]

    for n in cls.ns, S in cls.Ss, K in cls.Ks, inst in INSTS
        done += 1
        prefix, inst_file, fs_file, is_file = paths(cls, n, S, K, inst)

        if !isfile(inst_file)
            msg = "MISSING instance: $inst_file"
            println("[$done/$total] $msg"); push!(failed, msg); continue
        end

        mkpath(dirname(is_file))

        input_for_cp = isfile(fs_file) ? fs_file : "none"
        tag = input_for_cp == "none" ? "fallback (full-set only)" : "from Feasible_Solutions"
        if input_for_cp == "none"
            fallback += 1
        else
            from_fs += 1
        end

        println("[$done/$total] $(prefix)  K=$K  →  $tag")

        cmd = `julia --startup-file=no $CP_SCRIPT $(cls.ptype_str) $inst_file $input_for_cp $K $is_file`
        try
            run(pipeline(cmd, stdout=devnull, stderr=devnull))
        catch e
            msg = "Create_Partitions failed for $prefix K=$K: $e"
            println("  ERROR: $msg"); push!(failed, msg); continue
        end

        if !isfile(is_file)
            msg = "InitialSubsets file not produced: $is_file"
            println("  ERROR: $msg"); push!(failed, msg)
        end
    end

    println("\n" * "="^70)
    println("$(cls.label) done.  From FS: $from_fs, fallback: $fallback, failed: $(length(failed))")
    for f in failed; println("  ✗ $f"); end
end


arg1 = length(ARGS) >= 1 ? ARGS[1] : ""

to_run = if arg1 == ""
    CLASSES
else
    matches = filter(c -> c.label == arg1, CLASSES)
    if isempty(matches)
        println("Unknown class '$arg1'. Options: KS_small, MK_small, KS_Large, or no argument.")
        exit(1)
    end
    matches
end

for cls in to_run
    process_class(cls)
end

println("\nAll InitialSubsets generation done.")
