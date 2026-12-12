# Assignment_Phase_Recourse.jl
# Phase 2 with recourse: capacity violations are allowed and penalized.
# Every solution is feasible for every scenario; profit is net of α * violation,
# where α is per-instance (see Knapsack/RecoursePenalty.jl).

include("Assignment_Phase.jl")

include(joinpath(@__DIR__, "..", "RecoursePenalty.jl"))

# =============================================================================
# RECOURSE EXTENSIVE FORM CALCULATIONS
# =============================================================================

function Calculations_For_Extensive_Form_KS_Recourse(n::Int, S::Int,
                                                      profits::Vector{Vector{Float64}},
                                                      weights::Vector{Vector{Float64}},
                                                      capacities::Vector{Float64},
                                                      xsolutions::Matrix{Int},
                                                      α::Float64)
    l = size(xsolutions, 1)
    obj_value = zeros(S, l)
    X_s = [collect(1:l) for _ in 1:S]   # all solutions active under recourse
    for s in 1:S
        cap = capacities[s]
        for j in 1:l
            x      = xsolutions[j, :]
            gross  = sum(profits[s][i] * x[i] for i in 1:n)
            excess = max(0.0, sum(weights[s][i] * x[i] for i in 1:n) - cap)
            obj_value[s, j] = gross - α * excess
        end
    end
    return obj_value, X_s
end

function Calculations_For_Extensive_Form_MK_Recourse(n::Int, S::Int,
                                                      profits::Vector{Vector{Float64}},
                                                      weights::Vector{Array{Float64,2}},
                                                      capacities::Vector{Vector{Float64}},
                                                      xsolutions::Matrix{Int},
                                                      α::Float64)
    l = size(xsolutions, 1)
    obj_value = zeros(S, l)
    X_s = [collect(1:l) for _ in 1:S]
    for s in 1:S
        for j in 1:l
            x     = xsolutions[j, :]
            gross = sum(profits[s][i] * x[i] for i in 1:n)
            pen   = sum(
                max(0.0, sum(weights[s][d, i] * x[i] for i in 1:n) - capacities[s][d])
                for d in 1:MK_DIMS
            )
            obj_value[s, j] = gross - α * pen
        end
    end
    return obj_value, X_s
end

# =============================================================================
# MAIN ASSIGNMENT PHASE (RECOURSE)
# =============================================================================

function assignment_phase_recourse(instance_file::String, binary_vectors_file::String,
                                    K::Int, L::Int, problem_type::Symbol; T::Int=10)
    α = get_alpha_for_file(problem_type, basename(instance_file))
    println("="^70)
    println("ASSIGNMENT PHASE (RECOURSE, α=$(round(α, digits=4))) — $(problem_type)")
    println("Instance : $(basename(instance_file))")
    println("K = $K   L = $L   T = $T")
    println("="^70)

    all_vectors = load_binary_vectors(binary_vectors_file)
    isempty(all_vectors) && error("No binary vectors loaded from $binary_vectors_file")
    all_vectors = all_vectors[1:min(L, length(all_vectors))]
    l = length(all_vectors)
    println("Using first $l vectors from pool (L=$L requested)")

    n_check    = length(all_vectors[1])
    xsolutions = zeros(Int, l, n_check)
    for (j, v) in enumerate(all_vectors); xsolutions[j, :] = v; end

    println("\nStep 1: Computing recourse extensive form matrix ($l solutions)...")
    local obj_value, X_s, n, S, profits, weights, capacities
    if problem_type == :KS
        n, S, profits, weights, capacities = read_ks_instance(instance_file)
        obj_value, X_s = Calculations_For_Extensive_Form_KS_Recourse(
            n, S, profits, weights, capacities, xsolutions, α)
    elseif problem_type == :MK
        n, S, profits, weights, capacities = read_mk_instance(instance_file)
        obj_value, X_s = Calculations_For_Extensive_Form_MK_Recourse(
            n, S, profits, weights, capacities, xsolutions, α)
    else
        error("Unknown problem_type: $problem_type. Use :KS or :MK.")
    end
    println("  Matrix size : $(size(obj_value))   (all $(S*l) pairs active under recourse)")

    println("\nStep 2: Solving reformulated extensive form (K=$K)...")
    ref_status, opt_obj, opt_sigma, feasible_solutions, work_units =
        Reformulated_Extensive_Form(S, l, K, obj_value, X_s; T=T)

    println("  Optimal obj    : $(round(opt_obj, digits=4))")
    println("  Solutions found: $(length(feasible_solutions))")
    println("  Work units     : $(round(work_units, digits=2))")

    project_root = dirname(dirname(dirname(@__FILE__)))
    inst_tag     = splitext(basename(instance_file))[1]
    type_str     = string(problem_type)

    _low_ap = get(ENV, "KS_LOW", "") == "1"
    sel_root  = _low_ap ? "Selected_Candidates_Recourse_low" : "Selected_Candidates_Recourse"
    feas_root = _low_ap ? "Feasible_Solutions_Recourse_low"  : "Feasible_Solutions_Recourse"

    out_dir = joinpath(project_root, "Samples", "Knapsack", sel_root, type_str)
    mkpath(out_dir)
    selected_indices = findall(x -> x > 0.5, opt_sigma)
    selected_vectors = [all_vectors[i] for i in selected_indices]
    save_selected_vectors(selected_vectors, joinpath(out_dir, "$(inst_tag)_K$(K)_L$(L).txt"))

    feasible_dir = joinpath(project_root, "Samples", "Knapsack", feas_root, type_str)
    mkpath(feasible_dir)
    save_feasible_solutions(feasible_solutions, all_vectors, K,
        joinpath(feasible_dir, "$(inst_tag)_K$(K)_L$(L)_T$(T).txt"))

    println("\nAssignment phase (recourse) complete.")
    return Dict(
        "obj_value"          => obj_value,
        "X_s"                => X_s,
        "opt_sigma"          => opt_sigma,
        "feasible_solutions" => feasible_solutions,
        "reformulated_obj"   => opt_obj,
        "work_units"         => work_units
    )
end

# =============================================================================
# COMMAND-LINE INTERFACE
# =============================================================================

if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) < 5
        println("Usage: julia Assignment_Phase_Recourse.jl <problem_type> <instance_file> <binary_vectors_file> <K> <L> [T]")
        println("  problem_type        : KS or MK")
        println("  instance_file       : path to instance txt")
        println("  binary_vectors_file : path to solution pool binary vectors txt")
        println("  K                   : number of policies to select")
        println("  L                   : use first L vectors from the pool")
        println("  T                   : REF solution pool size (default: 10)")
        println("\nExample:")
        println("  julia Knapsack/Heuristic/Assignment_Phase_Recourse.jl KS \\")
        println("    Knapsack/instances/KS/KS_n10_S10_1.txt \\")
        println("    \"Samples/Knapsack/instances/Binary_vectors/Heuristic_solution_pool/KS_n10_S100.txt\" \\")
        println("    2 20")
        exit(1)
    end

    problem_type        = Symbol(ARGS[1])
    instance_file       = ARGS[2]
    binary_vectors_file = ARGS[3]
    K                   = parse(Int, ARGS[4])
    L                   = parse(Int, ARGS[5])
    T                   = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 10

    results = assignment_phase_recourse(instance_file, binary_vectors_file, K, L, problem_type; T=T)

    println("\n" * "="^70)
    @printf("Reformulated objective: %.4f\n", results["reformulated_obj"])
    @printf("Work units:            %.2f\n",  results["work_units"])
end
