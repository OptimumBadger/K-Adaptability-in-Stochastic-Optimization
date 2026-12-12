# Assignment_Phase.jl
# Phase 2: Assignment Phase for Knapsack (KS) and Multidimensional Knapsack (MK)
# This file handles:
#   - Loading binary vectors from Samples/Knapsack/instances/Binary_vectors/
#   - Computing extensive form matrix: profit of each (scenario, solution) pair
#   - Solving reformulated extensive form to select K policies
#   - Saving selected policies to file

using JuMP, Gurobi
using MathOptInterface
const MOI = MathOptInterface
using Printf
using Dates
using Statistics

const MK_DIMS = 5

# =============================================================================
# JSON HELPERS  (used by both Assignment and Evaluation phases)
# =============================================================================

function json_escape_ev(value::String)
    escaped = replace(value, "\\" => "\\\\", "\"" => "\\\"", "\n" => "\\n", "\t" => "\\t")
    return "\"" * escaped * "\""
end

function json_value_ev(value)
    if value === nothing;   return "null"
    elseif value isa Bool;  return value ? "true" : "false"
    elseif value isa String; return json_escape_ev(value)
    elseif value isa Number; return string(value)
    elseif value isa Vector
        return "[" * join(json_value_ev.(value), ", ") * "]"
    elseif value isa Dict
        entries = [json_escape_ev(string(k)) * ": " * json_value_ev(value[k])
                   for k in sort(collect(keys(value)))]
        return "{" * join(entries, ", ") * "}"
    else
        return json_escape_ev(string(value))
    end
end

function write_json_ev(path::String, data::Dict)
    mkpath(dirname(path))
    open(path, "w") do f; println(f, json_value_ev(data)); end
end

# =============================================================================
# INSTANCE READERS
# =============================================================================

function read_ks_instance(path::String)
    n, S = 0, 0
    profits    = Vector{Vector{Float64}}()
    weights    = Vector{Vector{Float64}}()
    capacities = Vector{Float64}()

    open(path) do f
        header = readline(f)
        n = parse(Int, match(r"n=(\d+)", header).captures[1])
        S = parse(Int, match(r"S=(\d+)", header).captures[1])
        for _ in 1:S
            readline(f)   # "# scenario s"
            push!(profits,    parse.(Float64, split(split(readline(f), ": ")[2])))
            push!(weights,    parse.(Float64, split(split(readline(f), ": ")[2])))
            push!(capacities, parse(Float64,       split(readline(f), ": ")[2]))
        end
    end
    return n, S, profits, weights, capacities
end

function read_mk_instance(path::String)
    n, S = 0, 0
    profits    = Vector{Vector{Float64}}()
    weights    = Vector{Array{Float64,2}}()   # dims x items per scenario
    capacities = Vector{Vector{Float64}}()

    open(path) do f
        header = readline(f)
        n = parse(Int, match(r"n=(\d+)", header).captures[1])
        S = parse(Int, match(r"S=(\d+)", header).captures[1])
        for _ in 1:S
            readline(f)   # "# scenario s"
            push!(profits, parse.(Float64, split(split(readline(f), ": ")[2])))
            w_mat = zeros(MK_DIMS, n)
            for d in 1:MK_DIMS
                w_mat[d, :] = parse.(Float64, split(split(readline(f), ": ")[2]))
            end
            push!(weights, w_mat)
            caps = zeros(MK_DIMS)
            for d in 1:MK_DIMS
                caps[d] = parse(Float64, split(readline(f), ": ")[2])
            end
            push!(capacities, caps)
        end
    end
    return n, S, profits, weights, capacities
end

# =============================================================================
# BINARY VECTOR IO
# =============================================================================

function load_binary_vectors(path::String)
    vectors = Vector{Vector{Int}}()
    open(path) do f
        readline(f)   # header line (n=... S=...)
        for line in eachline(f)
            line = strip(line)
            if startswith(line, "# scenario")
                continue
            elseif startswith(line, "solution: ")
                push!(vectors, parse.(Int, split(split(line, "solution: ")[2])))
            end
        end
    end
    println("Loaded $(length(vectors)) binary vectors from $path")
    return vectors
end

function save_selected_vectors(vectors::Vector{Vector{Int}}, path::String)
    mkpath(dirname(path))
    open(path, "w") do f
        for v in vectors
            println(f, join(v, " "))
        end
    end
    println("Selected binary vectors saved to: $path")
end

function save_feasible_solutions(feasible_solutions::Vector{Vector{Float64}},
                                  all_vectors::Vector{Vector{Int}}, K::Int, path::String)
    isempty(feasible_solutions) && return
    mkpath(dirname(path))
    open(path, "w") do f
        for (idx, z) in enumerate(feasible_solutions)
            println(f, "Solution $idx")
            for i in findall(x -> x > 0.5, z)
                println(f, join(all_vectors[i], " "))
            end
        end
    end
    println("Feasible solutions saved to: $path  ($(length(feasible_solutions)) solutions)")
end

# =============================================================================
# EXTENSIVE FORM CALCULATIONS
# =============================================================================

function Calculations_For_Extensive_Form_KS(n::Int, S::Int,
                                              profits::Vector{Vector{Float64}},
                                              weights::Vector{Vector{Float64}},
                                              capacities::Vector{Float64},
                                              xsolutions::Matrix{Int})
    l = size(xsolutions, 1)
    obj_value = zeros(S, l)
    X_s = [Int[] for _ in 1:S]

    for s in 1:S
        for j in 1:l
            x = xsolutions[j, :]
            if sum(weights[s][i] * x[i] for i in 1:n) <= capacities[s] + 1e-6
                obj_value[s, j] = sum(profits[s][i] * x[i] for i in 1:n)
                push!(X_s[s], j)
            end
        end
    end
    return obj_value, X_s
end

function Calculations_For_Extensive_Form_MK(n::Int, S::Int,
                                              profits::Vector{Vector{Float64}},
                                              weights::Vector{Array{Float64,2}},
                                              capacities::Vector{Vector{Float64}},
                                              xsolutions::Matrix{Int})
    """Compute profit of each (scenario, solution) pair for MK.

    Returns (S x l profit matrix, X_s) where X_s[s] = feasible solution indices for scenario s.
    """
    l = size(xsolutions, 1)
    obj_value = zeros(S, l)
    X_s = [Int[] for _ in 1:S]

    for s in 1:S
        for j in 1:l
            x = xsolutions[j, :]
            feasible = all(
                sum(weights[s][d, i] * x[i] for i in 1:n) <= capacities[s][d] + 1e-6
                for d in 1:MK_DIMS
            )
            if feasible
                obj_value[s, j] = sum(profits[s][i] * x[i] for i in 1:n)
                push!(X_s[s], j)
            end
        end
    end
    return obj_value, X_s
end

# =============================================================================
# REFORMULATED EXTENSIVE FORM
# =============================================================================

function Reformulated_Extensive_Form(S::Int, l::Int, K::Int,
                                      obj_value::Matrix{Float64},
                                      X_s::Vector{Vector{Int}};
                                      T::Int=10)
    """Select K solutions maximising average profit across scenarios.

    Variables:
        sigma[v] ∈ {0,1}   — whether solution v is selected  (∀v ∈ [l])
        rho[s,v] ∈ {0,1}   — scenario s assigned to solution v  (∀s, ∀v ∈ X_s[s])

    Constraints:
        Σ_{v ∈ X_s[s]} rho[s,v] = 1     ∀s         (6b)
        rho[s,v] ≤ sigma[v]              ∀s, v∈X_s  (6c)
        Σ_v sigma[v] ≤ K                             (6d)

    Returns (opt_obj, sigma_opt, feasible_solutions, work_units).
    """
    # Check: every scenario must have at least one feasible solution in the pool
    infeasible_s = [s for s in 1:S if isempty(X_s[s])]
    if !isempty(infeasible_s)
        println("REF infeasible: scenarios $infeasible_s have no feasible solution in the pool.")
        return :infeasible, 0.0, Float64[], Vector{Vector{Float64}}(), 0.0
    end

    model = Model(Gurobi.Optimizer)
    set_silent(model)
    set_optimizer_attribute(model, "PoolSearchMode", 2)
    set_optimizer_attribute(model, "PoolSolutions",  T)

    @variable(model, sigma[1:l], Bin)

    # rho[s,v] defined only for v ∈ X_s[s]
    rho = Dict{Tuple{Int,Int}, VariableRef}()
    for s in 1:S, v in X_s[s]
        rho[(s, v)] = @variable(model, binary = true)
    end

    # (6b) each scenario assigned to exactly one feasible solution
    for s in 1:S
        @constraint(model, sum(rho[(s, v)] for v in X_s[s]) == 1)
    end

    # (6c) assignment only to selected solutions
    for s in 1:S, v in X_s[s]
        @constraint(model, rho[(s, v)] <= sigma[v])
    end

    # (6d) select at most K solutions
    @constraint(model, sum(sigma[v] for v in 1:l) <= K)

    # Maximise average profit (equivalent to minimising avg cost)
    @objective(model, Max,
        sum(obj_value[s, v] * rho[(s, v)] for s in 1:S for v in X_s[s]) / S)

    optimize!(model)

    if termination_status(model) != MOI.OPTIMAL
        println("Reformulated EF did not solve to optimality: $(termination_status(model))")
        return :infeasible, 0.0, Float64[], Vector{Vector{Float64}}(), 0.0
    end

    work_units = 0.0
    try
        work_units = MOI.get(backend(model), Gurobi.ModelAttribute("Work"))
    catch; end

    opt_sigma = value.(sigma)

    # Collect solution pool (indexed by sigma)
    feasible_solutions = Vector{Vector{Float64}}()
    opt = backend(model)
    try
        solcount = MOI.get(opt, Gurobi.ModelAttribute("SolCount"))
        for k in 0:min(T, solcount)-1
            MOI.set(opt, MOI.RawOptimizerAttribute("SolutionNumber"), k)
            sigma_k = [MOI.get(opt, Gurobi.VariableAttribute("Xn"), JuMP.index(sigma[v])) for v in 1:l]
            if !any(all(abs.(sigma_k .- existing) .< 1e-6) for existing in feasible_solutions)
                push!(feasible_solutions, sigma_k)
            end
        end
    catch e
        println("Warning: could not access solution pool: $e")
        push!(feasible_solutions, opt_sigma)
    end

    return :optimal, objective_value(model), opt_sigma, feasible_solutions, work_units
end

# =============================================================================
# MAIN ASSIGNMENT PHASE
# =============================================================================

function assignment_phase(instance_file::String, binary_vectors_file::String,
                           K::Int, L::Int, problem_type::Symbol; T::Int=10)
    println("="^70)
    println("ASSIGNMENT PHASE — $(problem_type)")
    println("Instance : $(basename(instance_file))")
    println("K = $K   L = $L   T = $T")
    println("="^70)

    # Load binary vectors and take first L
    all_vectors = load_binary_vectors(binary_vectors_file)
    if isempty(all_vectors)
        error("No binary vectors loaded from $binary_vectors_file")
    end
    all_vectors = all_vectors[1:min(L, length(all_vectors))]
    l = length(all_vectors)
    println("Using first $l vectors from pool (L=$L requested)")

    # Build solution matrix (l x n)
    n_check = length(all_vectors[1])
    xsolutions = zeros(Int, l, n_check)
    for (j, v) in enumerate(all_vectors)
        xsolutions[j, :] = v
    end

    # Compute extensive form matrix and feasible sets X_s
    println("\nStep 1: Computing extensive form matrix ($l solutions)...")
    local obj_value, X_s, n, S, profits, weights, capacities
    if problem_type == :KS
        n, S, profits, weights, capacities = read_ks_instance(instance_file)
        obj_value, X_s = Calculations_For_Extensive_Form_KS(n, S, profits, weights, capacities, xsolutions)
    elseif problem_type == :MK
        n, S, profits, weights, capacities = read_mk_instance(instance_file)
        obj_value, X_s = Calculations_For_Extensive_Form_MK(n, S, profits, weights, capacities, xsolutions)
    else
        error("Unknown problem_type: $problem_type. Use :KS or :MK.")
    end

    total_feasible = sum(length(X_s[s]) for s in 1:S)
    println("  Matrix size         : $(size(obj_value))")
    println("  Feasible pairs      : $total_feasible / $(S * l)")
    println("  Avg feasible per s  : $(round(total_feasible / S, digits=1))")

    # Solve reformulated extensive form
    println("\nStep 2: Solving reformulated extensive form (K=$K)...")
    ref_status, opt_obj, opt_sigma, feasible_solutions, work_units = Reformulated_Extensive_Form(S, l, K, obj_value, X_s; T=T)

    if ref_status == :infeasible
        println("\nREF is infeasible for K=$K — cannot cover all scenarios with this many policies.")

        project_root = dirname(dirname(dirname(@__FILE__)))
        inst_tag     = splitext(basename(instance_file))[1]
        type_str     = string(problem_type)
        _low_inf     = get(ENV, "KS_LOW", "") == "1"
        _mal_inf     = get(ENV, "KS_MALAGUTI", "") == "1"
        res_type_dir = _low_inf ? "$(type_str)_low" :
                       _mal_inf ? joinpath("Malaguti", type_str) : type_str
        results_dir  = joinpath(project_root, "Results", "Knapsack", res_type_dir)
        json_path    = joinpath(results_dir, "$(inst_tag)_K$(K)_L$(L).json")
        write_json_ev(json_path, Dict(
            "instance"         => basename(instance_file),
            "problem_type"     => type_str,
            "n"                => n,
            "S"                => S,
            "K"                => K,
            "L"                => L,
            "infeasible"       => true,
            "avg_ws_profit"    => nothing,
            "avg_model_profit" => nothing,
            "gap_pct"          => nothing
        ))
        println("Infeasible result saved to: $json_path")
        return Dict("infeasible" => true)
    end

    println("  Optimal obj    : $(round(opt_obj, digits=4))")
    println("  Solutions found: $(length(feasible_solutions))")
    println("  Work units     : $(round(work_units, digits=2))")

    # Save selected candidates
    project_root  = dirname(dirname(dirname(@__FILE__)))
    inst_tag      = splitext(basename(instance_file))[1]
    type_str      = string(problem_type)
    _low_ap       = get(ENV, "KS_LOW", "") == "1"
    _mal_ap       = get(ENV, "KS_MALAGUTI", "") == "1"
    sel_root      = _low_ap ? "Selected_Candidates_low" : "Selected_Candidates"
    feas_root     = _low_ap ? "Feasible_Solutions_low"  : "Feasible_Solutions"
    # Malaguti mode: redirect outputs into Samples/Knapsack/instances/... so that
    # new_instances-era files at the outer path are not overwritten.
    samples_base  = _mal_ap ? joinpath(project_root, "Samples", "Knapsack", "instances") :
                              joinpath(project_root, "Samples", "Knapsack")
    out_dir       = joinpath(samples_base, sel_root, type_str)
    mkpath(out_dir)

    selected_indices = findall(x -> x > 0.5, opt_sigma)
    selected_vectors = [all_vectors[i] for i in selected_indices]
    save_selected_vectors(selected_vectors,
        joinpath(out_dir, "$(inst_tag)_K$(K)_L$(L).txt"))

    feasible_dir = joinpath(samples_base, feas_root, type_str)
    mkpath(feasible_dir)
    save_feasible_solutions(feasible_solutions, all_vectors, K,
        joinpath(feasible_dir, "$(inst_tag)_K$(K)_L$(L)_T$(T).txt"))

    println("\nAssignment phase complete.")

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
        println("Usage: julia Assignment_Phase.jl <problem_type> <instance_file> <binary_vectors_file> <K> <L> [T]")
        println("  problem_type        : KS or MK")
        println("  instance_file       : path to instance txt")
        println("  binary_vectors_file : path to solution pool binary vectors txt")
        println("  K                   : number of policies to select")
        println("  L                   : use first L vectors from the pool")
        println("  T                   : REF solution pool size (default: 10)")
        println("\nExample:")
        println("  julia Knapsack/Heuristic/Assignment_Phase.jl KS \\")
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

    results = assignment_phase(instance_file, binary_vectors_file, K, L, problem_type; T=T)

    println("\n" * "="^70)
    if get(results, "infeasible", false)
        println("REF INFEASIBLE — no solution for K=$K")
    else
        @printf("Reformulated objective: %.4f\n", results["reformulated_obj"])
        @printf("Work units:            %.2f\n",  results["work_units"])
    end
end
