# ColumnGenerationCore.jl
# Core Column Generation Algorithm - Problem Independent
# This file contains the general column generation framework that works for any problem class and formulation

using JuMP, Gurobi
using MathOptInterface
const MOI = MathOptInterface
using Printf
using Statistics
using Dates

# =============================================================================
# CONSTANTS
# =============================================================================

const DEFAULT_OPT_WORKLIMIT = 300.0

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

function sanitize_cost(c::Float64)
    """Replace non-finite costs with a large finite penalty"""
    return isfinite(c) ? c : 1.0e12
end

# =============================================================================
# UTILITY FUNCTIONS FOR SOLUTION POOL
# =============================================================================

function collect_pool_rc_cap10(model, x, dual_mu, use_solution_pool, formulation_type="AF"; rc_tol::Float64=1.0, max_solutions::Int=10)
    """Collect up to `max_solutions` solutions from pool that satisfy reduced cost condition

    Args:
        model: JuMP model
        x: Variable reference (for AF) or pi (for SF)
        dual_mu: Dual value from K constraint
        use_solution_pool: Whether to use solution pool
        formulation_type: "AF" or "SF" - determines reduced cost calculation
        max_solutions: Max number of solutions to collect (default 10)
    """
    if !use_solution_pool
        return Vector{Vector{Float64}}(), Float64[]
    end

    opt = backend(model)
    kept_solutions = Vector{Vector{Float64}}()
    kept_objs = Float64[]

    try
        solcount = MOI.get(opt, Gurobi.ModelAttribute("SolCount"))
        max_solutions = min(max_solutions, solcount)
        
        for k in 0:max_solutions-1
            MOI.set(opt, MOI.RawOptimizerAttribute("SolutionNumber"), k)
            pool_obj = MOI.get(opt, Gurobi.ModelAttribute("PoolObjVal"))
            x_k = [MOI.get(opt, Gurobi.VariableAttribute("Xn"), JuMP.index(x[i])) for i in 1:length(x)]
            
            # Reduced cost calculation depends on formulation
            if formulation_type == "AF"
                rc_k = pool_obj + dual_mu  # For AF: rc = obj_pricing + μ
                if rc_k > rc_tol  # Positive reduced cost (improving)
                    push!(kept_solutions, x_k)
                    push!(kept_objs, pool_obj)
                end
            else  # SF
                rc_k = pool_obj  # For SF: pricing objective IS the reduced cost
                if rc_k < -0.01  # Negative reduced cost (improving)
                    push!(kept_solutions, x_k)
                    push!(kept_objs, pool_obj)
                end
            end
        end
    catch e
        println("  Warning: solution pool access failed: $e")
    end
    
    if isempty(kept_solutions)
        return Vector{Vector{Float64}}(), Float64[]
    end
    
    return kept_solutions, kept_objs
end

function return_pricing_payload(kept_solutions, kept_objs, pricing_work_units, return_nodes, model; analysis::Union{Dict, Nothing}=nothing)
    """Return pricing results in the correct format.

    When an `analysis` dict is provided, this helper attempts to populate
    `analysis[:pricing_ub]` with Gurobi's `ObjBound` (the solver's dual bound
    on the pricing objective) if the caller has not already set it. This is
    the valid `bar g` for the Farley/Lasdon LP bound: an upper bound on a max
    pricing subproblem, and a lower bound on a min pricing subproblem.
    """
    if analysis !== nothing && !haskey(analysis, :pricing_ub)
        try
            analysis[:pricing_ub] = MOI.get(backend(model), Gurobi.ModelAttribute("ObjBound"))
        catch
        end
    end
    # Auto-fill pricing wall-time via Gurobi's Runtime attribute (cumulative
    # since model creation). Only when caller hasn't already set it — e.g.
    # KnapsackAF.jl accumulates phase-by-phase solve_time() manually, so we
    # leave its value alone. FL/SF pricing paths that don't track runtime
    # explicitly get a valid approximation via this fallback.
    if analysis !== nothing && !haskey(analysis, :runtime)
        try
            analysis[:runtime] = MOI.get(backend(model), Gurobi.ModelAttribute("Runtime"))
        catch
        end
    end
    if return_nodes
        nodes = 0
        try
            nodes = MOI.get(backend(model), Gurobi.ModelAttribute("NodeCount"))
        catch
        end
        if analysis === nothing
            return kept_solutions, kept_objs, pricing_work_units, nodes
        end
        return kept_solutions, kept_objs, pricing_work_units, nodes, analysis
    else
        if analysis === nothing
            return kept_solutions, kept_objs, pricing_work_units
        end
        return kept_solutions, kept_objs, pricing_work_units, analysis
    end
end

# Note: solve_assignment_formulation and build_cost_matrix have been moved to AssignmentFormulation.jl
# Include AssignmentFormulation.jl when using AF formulation

# =============================================================================
# COLUMN GENERATION ALGORITHM - ASSIGNMENT FORMULATION
# =============================================================================

function build_iteration_dict(
    iteration, master_work_units, pricing_work_units, update_work_units,
    total_work_units, pricing_nodes, phase1_optimal, went_phase2,
    solutions_added, pricing_analysis;
    master_runtime::Float64=0.0,
    pricing_runtime::Float64=0.0,
    update_runtime::Float64=0.0,
    total_runtime::Float64=0.0,
    # Farley/Lasdon LP-bound inputs per iteration (paper eq:ccg-lp-bound).
    # `master_objective` is Gurobi's LP obj at CG-core (minimization) convention,
    # BEFORE the driver negates to get avg_profit_lp. `dual_mu` is the dual of the
    # K-cardinality constraint from this iter's master. `pricing_ub` is Gurobi's
    # ObjBound on the pricing max (MIP path) or BB's UB_final (BB path) from this
    # iter's pricing solve. `nothing` when pricing did not run in this iter
    # (i.e., the budget-exhausted-at-top-of-iter branch).
    master_objective=nothing,
    dual_mu=nothing,
    pricing_ub=nothing,
    K::Union{Int,Nothing}=nothing,
)
    # Farley LP bound (paper eq:ccg-lp-bound, AF sign convention):
    #   LB = z_RMP - K · max(0, bar_g + μ*)
    #   gap% = K · max(0, bar_g + μ*) / |z_RMP| · 100
    # Emitted per-iter so downstream analysis can read the bound trajectory
    # directly from the iterations JSON without re-deriving it.
    lp_lb = nothing; lp_gap_pct = nothing
    if K !== nothing && master_objective !== nothing && dual_mu !== nothing && pricing_ub !== nothing
        _shift = max(0.0, Float64(pricing_ub) + Float64(dual_mu))
        lp_lb = Float64(master_objective) - K * _shift
        lp_gap_pct = abs(master_objective) > 1e-12 ?
                     K * _shift / abs(Float64(master_objective)) * 100.0 :
                     NaN
    end
    base = Dict{String, Any}(
        "iteration"          => iteration,
        "solutions_added"    => solutions_added,
        "master_work_units"  => master_work_units,
        "pricing_work_units" => pricing_work_units,
        "update_work_units"  => update_work_units,
        "total_work_units"   => total_work_units,
        "master_runtime"     => master_runtime,
        "pricing_runtime"    => pricing_runtime,
        "update_runtime"     => update_runtime,
        "total_runtime"      => total_runtime,
        "master_objective"   => master_objective,
        "dual_mu"            => dual_mu,
        "pricing_ub"         => pricing_ub,
        "lp_lb"              => lp_lb,
        "lp_gap_pct"         => lp_gap_pct,
    )
    if haskey(pricing_analysis, :decomp_iterations)
        # Decomposition mode
        merge!(base, Dict{String, Any}(
            "decomp_iterations"   => pricing_analysis[:decomp_iterations],
            "cut34_added"         => get(pricing_analysis, :cut34_added, 0),
            "cuts_preloaded"      => get(pricing_analysis, :cuts_preloaded, 0),
            "ub"                  => get(pricing_analysis, :ub, nothing),
            "lb"                  => get(pricing_analysis, :lb, nothing),
            "gap"                 => get(pricing_analysis, :gap, nothing),
        ))
    elseif haskey(pricing_analysis, :bb_lb)
        # Branch-and-bound mode
        merge!(base, Dict{String, Any}(
            "bb_nodes_processed" => get(pricing_analysis, :bb_nodes_processed, 0),
            "bb_cache_hit_rate"  => get(pricing_analysis, :bb_cache_hit_rate, 0.0),
            "bb_lb"              => get(pricing_analysis, :bb_lb, nothing),
            "bb_ub"              => get(pricing_analysis, :bb_ub, nothing),
            "bb_gap"             => get(pricing_analysis, :bb_gap, nothing),
            # Branching diagnostics. Counters are raw so a run-level rate is
            # sum(tied)/sum(decisions) across iterations, not a mean of means.
            "bb_branch_decisions" => get(pricing_analysis, :bb_branch_decisions, nothing),
            "bb_tied_decisions"   => get(pricing_analysis, :bb_tied_decisions, nothing),
            "bb_active_sum"       => get(pricing_analysis, :bb_active_sum, nothing),
            "bb_min_active"       => get(pricing_analysis, :bb_min_active, nothing),
            "bb_tie_pct"          => get(pricing_analysis, :bb_tie_pct, nothing),
            "bb_mean_active"      => get(pricing_analysis, :bb_mean_active, nothing),
        ))
    else
        # Standard MIP mode
        merge!(base, Dict{String, Any}(
            "branch_and_bound_nodes" => pricing_nodes,
            "phase1_status"          => phase1_optimal === nothing ? "unknown" : (phase1_optimal ? "optimal" : "non_optimal"),
            "phase2"                 => went_phase2 === nothing ? "unknown" : (went_phase2 ? "yes" : "no"),
        ))
    end
    return base
end

# =============================================================================
# MAIN COLUMN GENERATION ALGORITHM
# =============================================================================

function column_generation_algorithm(
    scenarios::Vector{Vector{Float64}},
    initial_binary_vectors::Vector{Vector{Int}},
    problem_data,
    K::Int,
    max_iterations::Int;
    # Problem-specific functions:
    evaluate_cost::Function,              # (solution, scenario, problem_data) -> (cost, work_units)
    build_pricing_model::Function,         # (scenarios, dual_lambda, dual_mu, problem_data, pricing_type, work_limit) -> (solutions, objectives, work_units)
    calculate_m_values::Function,          # (scenarios, dual_lambda, problem_data) -> m_values (for Type 1 pricing)
    # Optional batch evaluation function (for optimization):
    evaluate_cost_batch::Union{Function, Nothing}=nothing,  # (solutions, scenarios, problem_data) -> (cost_matrix, total_work_units)
    # Algorithm parameters:
    pricing_type::Int=2,
    use_solution_pool::Bool=true,
    total_work_budget::Float64=30000.0,
    opt_worklimit::Float64=DEFAULT_OPT_WORKLIMIT,
    # Time-budget mode: :work_units (default) uses total_work_budget / opt_worklimit;
    # :time_seconds uses total_time_budget_s / opt_time_limit_s and terminates ONLY on
    # wall-clock time (work units are still tracked and reported but don't trigger stop).
    budget_type::Symbol=:work_units,
    total_time_budget_s::Float64=Inf,
    opt_time_limit_s::Float64=1800.0,
    master_log_file::Union{String, Nothing}=nothing,
    pricing_log_file::Union{String, Nothing}=nothing,
    convergence_tol::Float64=1.0
)
    """
    Main Column Generation Algorithm - Problem Independent
    
    Args:
        scenarios: List of S scenarios (loaded from file)
        initial_binary_vectors: List of l initial binary vectors (loaded from file)
        problem_data: Problem-specific data structure
        K: Number of solutions to select
        max_iterations: Maximum number of iterations
        evaluate_cost: Function to compute r_s(x)
        build_pricing_model: Function to build and solve pricing subproblem
        calculate_m_values: Function to calculate m^s values (for Type 1 pricing)
        pricing_type: 1 or 2
        use_solution_pool: Whether to use solution pool
        total_work_budget: Global work budget
        opt_worklimit: Work limit for Phase 1 of pricing
        master_log_file: Optional log file for master problem
        pricing_log_file: Optional log file for pricing subproblem
    
    Returns:
        results: Dictionary with all results
    """
    nscen = length(scenarios)
    
    println("="^80)
    println("COLUMN GENERATION ALGORITHM")
    println("="^80)
    println("Parameters: nscen=$nscen, nsol=$(length(initial_binary_vectors)), K=$K, max_iter=$max_iterations")
    println("Pricing Type: $pricing_type")
    println("Use Solution Pool: $use_solution_pool")
    println()
    
    # Global work budget tracker
    total_master_work_units = 0.0
    total_pricing_work_units = 0.0
    total_update_work_units = 0.0
    last_master_work_cumulative = 0.0

    # Runtime trackers (analogous to work units, in seconds reported by Gurobi).
    # master_runtime here equals master_work_units because the master "work units"
    # are currently captured via solve_time(model) — see AssignmentFormulation.jl.
    total_master_runtime  = 0.0
    total_pricing_runtime = 0.0
    total_update_runtime  = 0.0
    last_master_runtime_cumulative = 0.0

    # Tracking data
    iteration_master_data = []
    iteration_pricing_data = []
    iteration_columns_data = []
    pricing_iteration_analysis = []
    iteration_details = Vector{Dict{String, Any}}()
    phase2_iterations = 0
    actual_iterations = 0
    termination_iteration = 0
    total_solutions_added = 0

    # Stage 1: Initialization (NO solving from scratch - vectors already loaded!)
    println("Stage 1: Initialization")
    println("  Loaded $(length(initial_binary_vectors)) initial binary vectors from file")
    println("  Loaded $nscen scenarios from file")

    binary_vectors = copy(initial_binary_vectors)  # Will be extended with new solutions

    # Always include the all-zeros vector to guarantee master feasibility (K≥1, any problem)
    zero_vec = zeros(Int, length(binary_vectors[1]))
    if !any(v == zero_vec for v in binary_vectors)
        pushfirst!(binary_vectors, zero_vec)
        println("  Prepended all-zeros vector to initial pool (master feasibility guarantee)")
    end

    nsol = length(binary_vectors)

    # Build initial cost matrix
    _init_cost_result = build_cost_matrix(
        scenarios, binary_vectors, evaluate_cost, problem_data;
        evaluate_cost_batch=evaluate_cost_batch
    )
    cost_matrix = _init_cost_result[1]
    X_s         = _init_cost_result[2]
    initial_matrix_work_units = _init_cost_result[3]
    initial_matrix_runtime    = length(_init_cost_result) >= 4 ? _init_cost_result[4] : 0.0
    total_update_work_units += initial_matrix_work_units
    total_update_runtime    += initial_matrix_runtime

    # Check that every scenario has at least one feasible solution
    empty_scenarios = [s for s in 1:nscen if isempty(X_s[s])]
    if !isempty(empty_scenarios)
        println("❌ Error: No feasible solution for scenarios: $empty_scenarios")
        return Dict(
            "status" => "FAILED",
            "final_objective" => Inf,
            "iterations" => 0,
            "total_master_work_units" => 0.0,
            "total_pricing_work_units" => 0.0,
            "total_update_work_units" => 0.0,
            "total_master_runtime"  => 0.0,
            "total_pricing_runtime" => 0.0,
            "total_update_runtime"  => 0.0,
            "total_runtime"         => 0.0,
            "total_solutions_added" => 0,
            "phase2_iterations" => 0,
            "iteration_details" => Vector{Dict{String, Any}}()
        )
    end

    # Initialize master problem
    model, sigma, rho, master_obj, assignment_constraints, k_constraint, master_work =
        solve_assignment_formulation(cost_matrix, X_s, K; log_file=master_log_file, iteration=0)

    if master_obj == Inf
        println("❌ Error: Initial master problem is infeasible!")
        return Dict(
            "status" => "FAILED",
            "final_objective" => Inf,
            "iterations" => 0,
            "total_master_work_units" => 0.0,
            "total_pricing_work_units" => 0.0,
            "total_update_work_units" => 0.0,
            "total_master_runtime"  => 0.0,
            "total_pricing_runtime" => 0.0,
            "total_update_runtime"  => 0.0,
            "total_runtime"         => 0.0,
            "total_solutions_added" => 0,
            "phase2_iterations" => 0,
            "iteration_details" => Vector{Dict{String, Any}}()
        )
    end

    total_master_work_units += master_work
    last_master_work_cumulative = master_work
    # master_work is solve_time(model) — mirror it into the runtime accumulator
    total_master_runtime += master_work
    last_master_runtime_cumulative = master_work
    println("  Initial master problem objective: $(round(master_obj, digits=2))")
    println()

    work_limit_hit = false
    time_limit_hit = false
    cg_start_time  = time()

    # Column Generation Loop
    for iteration in 1:max_iterations
        actual_iterations = iteration
        println("\033[34m================ ITERATION $iteration ===================\033[0m")

        # Track both budgets each iteration; only the mode-selected one actually
        # triggers termination (see budget_type below).
        used_work        = total_master_work_units + total_pricing_work_units + total_update_work_units
        available_work   = max(0.0, total_work_budget - used_work)
        elapsed_time_s   = time() - cg_start_time
        available_time_s = max(0.0, total_time_budget_s - elapsed_time_s)
        if budget_type == :time_seconds
            println("Available time: $(round(available_time_s, digits=1)) s / $(round(total_time_budget_s, digits=1)) s  (work used: $(round(used_work, digits=2)))")
        else
            println("Available work units: $(round(available_work, digits=2)) / $total_work_budget")
        end
        
        # Stage 2: Master Problem Solution
        println("Stage 2: Solving Master Problem")
        
        # Add iteration marker to master log file before solving
        if master_log_file !== nothing
            open(master_log_file, "a") do file
                println(file, "\n" * "="^80)
                println(file, "MASTER PROBLEM - ITERATION $iteration")
                println(file, "="^80)
                println(file, "Timestamp: $(now())")
                println(file, "Problem size: $nscen scenarios, $nsol solutions, K=$K")
                println(file, "Type: LINEAR RELAXATION")
                println(file, "="^80)
            end
        end
        
        master_work_units = 0.0
        master_runtime    = 0.0
        try
            optimize!(model)
            current_master_work = solve_time(model)
            master_work_units = max(0.0, current_master_work - last_master_work_cumulative)
            total_master_work_units += master_work_units
            last_master_work_cumulative = current_master_work
            # Mirror into runtime accumulator (master "work units" already = solve_time)
            master_runtime = master_work_units
            total_master_runtime += master_runtime
            last_master_runtime_cumulative = current_master_work
        catch e
            println("Error getting master work units: $e")
        end

        if termination_status(model) != MOI.OPTIMAL
            println("❌ Master problem failed to solve")
            # Add failure note to log file
            if master_log_file !== nothing
                open(master_log_file, "a") do file
                    println(file, "\nMaster Problem Results:")
                    println(file, "  Status: FAILED")
                    println(file, "="^80)
                end
            end
            break
        end

        master_obj = objective_value(model)
        println("  Master objective: $(round(master_obj, digits=2))")
        println("  Master work units: $(round(master_work_units, digits=2))")
        println("  Master runtime (s): $(round(master_runtime, digits=4))")
        
        # Add summary to master log file
        if master_log_file !== nothing
            open(master_log_file, "a") do file
                println(file, "\nMaster Problem Results:")
                println(file, "  Objective: $(round(master_obj, digits=2))")
                println(file, "  Work units: $(round(master_work_units, digits=2))")
                println(file, "="^80)
            end
        end
        
        push!(iteration_master_data, (iteration=iteration, master_obj=master_obj))
        
        # Stage 3: Dual Extraction
        println("Stage 3: Extracting Dual Solutions")
        
        dual_lambda = dual.(assignment_constraints)  # Extract duals from assignment constraints
        dual_mu = dual(k_constraint)  # Extract dual from K constraint

        println("  Dual μ value: $(round(dual_mu, digits=6))")

        # Dump dual_lambda to file for B&B testing (standard MIP mode only)
        if !get(problem_data, "use_decomp", false)
            S_val = get(problem_data, "S", "unknown")
            K_val = get(problem_data, "K", "unknown")
            inst_name = splitext(basename(get(problem_data, "instance", "unknown")))[1]
            dual_lambda_dir = joinpath(@__DIR__, "dual_lambda")
            isdir(dual_lambda_dir) || mkpath(dual_lambda_dir)
            dual_file = joinpath(dual_lambda_dir, "CG_dual_lambda_S$(S_val)_K$(K_val)_$(inst_name).txt")
            file_mode = iteration == 1 ? "w" : "a"
            open(dual_file, file_mode) do f
                println(f, "iteration=$iteration")
                println(f, join(dual_lambda, " "))
            end
        end
        
        # Stage 4: Pricing Subproblem
        println("Stage 4: Solving Pricing Subproblem")
        
        # Initialize pricing metrics in case we early-exit
        pricing_work_units = 0.0
        pricing_runtime    = 0.0
        pricing_nodes = 0
        pricing_analysis = Dict{Symbol,Any}()
        decomp_iterations = nothing
        decomp_work_units = nothing
        use_partial_cuts = nothing

        # Compute remaining budget in both units (only mode-selected one triggers stop)
        used_work        = total_master_work_units + total_pricing_work_units + total_update_work_units
        remaining_work   = max(0.0, total_work_budget - used_work)
        elapsed_time_s   = time() - cg_start_time
        remaining_time_s = max(0.0, total_time_budget_s - elapsed_time_s)
        if budget_type == :time_seconds
            println("  Remaining time budget: $(round(remaining_time_s, digits=1)) s")
        else
            println("  Remaining work budget: $(round(remaining_work, digits=2))")
        end

        budget_exhausted = budget_type == :time_seconds ? (remaining_time_s <= 0.0) : (remaining_work <= 0.0)
        if budget_exhausted
            if budget_type == :time_seconds
                println("  Global time budget exhausted. Terminating.")
                time_limit_hit = true
            else
                println("  Global work budget exhausted. Terminating.")
                work_limit_hit = true
            end
            termination_iteration = iteration
            iteration_total_work    = master_work_units + pricing_work_units
            iteration_total_runtime = master_runtime + pricing_runtime
            push!(iteration_details, build_iteration_dict(
                iteration, master_work_units, pricing_work_units, 0.0,
                iteration_total_work, pricing_nodes, nothing, nothing, 0, pricing_analysis;
                master_runtime=master_runtime, pricing_runtime=pricing_runtime,
                update_runtime=0.0, total_runtime=iteration_total_runtime,
                master_objective=master_obj, dual_mu=dual_mu, pricing_ub=nothing, K=K,
            ))
            break
        end

        # Solve pricing subproblem using specified pricing type.
        # Stash time-mode limits in problem_data so pricing (KS type-2 and BB)
        # can read them and set Gurobi TimeLimit instead of WorkLimit. Pricing
        # backends that don't care will simply ignore these keys.
        if budget_type == :time_seconds
            problem_data["cg_time_limit"]     = remaining_time_s
            problem_data["cg_opt_time_limit"] = opt_time_limit_s
        else
            problem_data["cg_time_limit"]     = Inf
            problem_data["cg_opt_time_limit"] = -1.0
        end
        new_solutions = Vector{Vector{Float64}}()
        pool_objs = Float64[]

        try
            pricing_result = build_pricing_model(
                scenarios, dual_lambda, dual_mu, problem_data, pricing_type,
                remaining_work, opt_worklimit, use_solution_pool, true, pricing_log_file, iteration
            )
            if length(pricing_result) == 5
                new_solutions, pool_objs, pricing_work_units, pricing_nodes, pricing_analysis = pricing_result
            elseif length(pricing_result) == 4
                # Could be (solutions, objs, wu, nodes) or (solutions, objs, wu, analysis).
                # Disambiguate by type of the 4th element.
                if pricing_result[4] isa Dict
                    new_solutions, pool_objs, pricing_work_units, pricing_analysis = pricing_result
                else
                    new_solutions, pool_objs, pricing_work_units, pricing_nodes = pricing_result
                end
            else
                new_solutions, pool_objs, pricing_work_units = pricing_result
            end

            # Pull Gurobi runtime out of the analysis dict (set by pricing fns).
            pricing_runtime = Float64(get(pricing_analysis, :runtime, 0.0))

            total_pricing_work_units += pricing_work_units
            total_pricing_runtime    += pricing_runtime
            println("  Pricing work units: $(round(pricing_work_units, digits=2))")
            println("  Pricing runtime (s): $(round(pricing_runtime, digits=4))")

        catch e
            println("❌ Error in pricing subproblem: $e")
            break
        end
        
        phase1_optimal = get(pricing_analysis, :phase1_optimal, nothing)
        went_phase2 = get(pricing_analysis, :went_phase2, nothing)
        if went_phase2 === true
            phase2_iterations += 1
        end
        
        # Terminate if pricing found no improving solutions
        if isempty(new_solutions)
            pricing_proven_optimal = get(pricing_analysis, :pricing_proven_optimal, true)
            if pricing_proven_optimal
                println("  No improving solutions from pricing (proven optimal). Terminating algorithm.")
            else
                println("  No improving solutions from pricing, but optimality NOT proven (work limit hit). Terminating as WORK_LIMIT.")
                work_limit_hit = true
            end
            # Per-iter Farley LP bound for the terminating iteration.
            _pub_term = Float64(get(pricing_analysis, :pricing_ub,
                        isempty(pool_objs) ? NaN : minimum(pool_objs)))
            _shift_term = max(0.0, _pub_term + dual_mu)
            _lb_term    = master_obj - K * _shift_term
            _gap_term   = abs(master_obj) > 1e-12 ? K * _shift_term / abs(master_obj) * 100.0 : NaN
            println("  LP bound (Farley): UB=$(round(master_obj, digits=4))  LB=$(round(_lb_term, digits=4))  gap=$(round(_gap_term, digits=4))%")
            termination_iteration = iteration
            iteration_total_work    = master_work_units + pricing_work_units
            iteration_total_runtime = master_runtime + pricing_runtime
            push!(iteration_details, build_iteration_dict(
                iteration, master_work_units, pricing_work_units, 0.0,
                iteration_total_work, pricing_nodes, phase1_optimal, went_phase2, 0, pricing_analysis;
                master_runtime=master_runtime, pricing_runtime=pricing_runtime,
                update_runtime=0.0, total_runtime=iteration_total_runtime,
                master_objective=master_obj, dual_mu=dual_mu,
                pricing_ub=get(pricing_analysis, :pricing_ub, nothing), K=K,
            ))
            break
        end

        # Filter by reduced-cost condition and cap to 10
        rc_ok_indices = [idx for idx in 1:length(pool_objs) if pool_objs[idx] + dual_mu > convergence_tol]
        if isempty(rc_ok_indices)
            pricing_proven_optimal = get(pricing_analysis, :pricing_proven_optimal, true)
            if pricing_proven_optimal
                println("  No RC-improving solutions from pricing (proven optimal). Terminating algorithm.")
            else
                println("  No RC-improving solutions from pricing, but optimality NOT proven (work limit hit). Terminating as WORK_LIMIT.")
                work_limit_hit = true
            end
            # Per-iter Farley LP bound for the terminating iteration.
            _pub_term = Float64(get(pricing_analysis, :pricing_ub,
                        isempty(pool_objs) ? NaN : minimum(pool_objs)))
            _shift_term = max(0.0, _pub_term + dual_mu)
            _lb_term    = master_obj - K * _shift_term
            _gap_term   = abs(master_obj) > 1e-12 ? K * _shift_term / abs(master_obj) * 100.0 : NaN
            println("  LP bound (Farley): UB=$(round(master_obj, digits=4))  LB=$(round(_lb_term, digits=4))  gap=$(round(_gap_term, digits=4))%")
            termination_iteration = iteration
            iteration_total_work    = master_work_units + pricing_work_units
            iteration_total_runtime = master_runtime + pricing_runtime
            push!(iteration_details, build_iteration_dict(
                iteration, master_work_units, pricing_work_units, 0.0,
                iteration_total_work, pricing_nodes, phase1_optimal, went_phase2, 0, pricing_analysis;
                master_runtime=master_runtime, pricing_runtime=pricing_runtime,
                update_runtime=0.0, total_runtime=iteration_total_runtime,
                master_objective=master_obj, dual_mu=dual_mu,
                pricing_ub=get(pricing_analysis, :pricing_ub, nothing), K=K,
            ))
            break
        end

        keep = rc_ok_indices[1:min(10, length(rc_ok_indices))]
        new_solutions = new_solutions[keep]
        pool_objs = pool_objs[keep]
        
        println("  Will add $(length(new_solutions)) columns (rank, obj, rc):")
        for (rank, idx) in enumerate(keep)
            objv = pool_objs[rank]
            rcv = objv + dual_mu
            println("    $rank) obj=$(round(objv, digits=6))\trc=$(round(rcv, digits=6))")
        end
        
        # Stage 5: Convergence Check & Master Problem Update
        println("Stage 5: Convergence Check & Master Problem Update")
        
        obj_pricing = minimum(pool_objs)
        reduced_cost = obj_pricing + dual_mu
        println("  Pricing objective: $(round(obj_pricing, digits=6))")
        println("  Reduced cost (obj_pricing + μ): $(round(reduced_cost, digits=6))")
        
        # pricing_ub = Gurobi's ObjBound on the pricing max (or BB's UB); a valid
        # $\bar g$ for the Farley LP bound in the paper (eq:ccg-lp-bound).
        pricing_ub_iter = Float64(get(pricing_analysis, :pricing_ub, obj_pricing))

        # ── Per-iter Farley LP bound (paper eq:ccg-lp-bound) ──
        # UB = z_RMP = master_obj (min convention).  LB = z_RMP - K·max(0, bar_g + μ*).
        # gap% = K·max(0, bar_g + μ*) / |z_RMP| · 100.
        _shift_iter = max(0.0, pricing_ub_iter + dual_mu)
        _lb_iter    = master_obj - K * _shift_iter
        _gap_iter   = abs(master_obj) > 1e-12 ? K * _shift_iter / abs(master_obj) * 100.0 : NaN
        println("  LP bound (Farley): UB=$(round(master_obj, digits=4))  LB=$(round(_lb_iter, digits=4))  gap=$(round(_gap_iter, digits=4))%")

        push!(iteration_pricing_data, (
            iteration=iteration,
            obj_pricing=obj_pricing,
            pricing_ub=pricing_ub_iter,
            dual_mu=dual_mu,
            obj_pricing_plus_dual_mu=reduced_cost,
        ))
        
        if reduced_cost < convergence_tol  # Convergence tolerance
            println("✅ Algorithm converged! Reduced cost < 0")
            push!(iteration_columns_data, (iteration=iteration, num_added=0))
            termination_iteration = iteration
            iteration_total_work    = master_work_units + pricing_work_units
            iteration_total_runtime = master_runtime + pricing_runtime
            push!(iteration_details, build_iteration_dict(
                iteration, master_work_units, pricing_work_units, 0.0,
                iteration_total_work, pricing_nodes, phase1_optimal, went_phase2, 0, pricing_analysis;
                master_runtime=master_runtime, pricing_runtime=pricing_runtime,
                update_runtime=0.0, total_runtime=iteration_total_runtime,
                master_objective=master_obj, dual_mu=dual_mu, pricing_ub=pricing_ub_iter, K=K,
            ))
            break
        else
            # Add new columns to master problem
            println("  Adding $(length(new_solutions)) column(s) to master problem")
            local_added = 0
            local_update_work_units = 0.0
            local_update_runtime    = 0.0

            # Convert all solutions to Int vectors
            all_new_solutions_int = [round.(Int, x_new) for x_new in new_solutions]

            # Use batch evaluation if available, otherwise use individual evaluation
            if evaluate_cost_batch !== nothing
                println("  Using batch cost evaluation (template model optimization)")
                _bres_iter = evaluate_cost_batch(all_new_solutions_int, scenarios, problem_data)
                new_column_costs_matrix = _bres_iter[1]
                local_update_work_units = _bres_iter[2]
                local_update_runtime    = length(_bres_iter) >= 3 ? _bres_iter[3] : 0.0

                for (sol_idx, x_new_int) in enumerate(all_new_solutions_int)
                    new_column_costs = new_column_costs_matrix[:, sol_idx]
                    v_new = nsol + 1  # index of new column

                    new_sigma = @variable(model, lower_bound = 0)
                    push!(sigma, new_sigma)
                    set_normalized_coefficient(k_constraint, new_sigma, 1.0)

                    for s in 1:nscen
                        if isfinite(new_column_costs[s])
                            new_rho_sv = @variable(model, lower_bound = 0)
                            rho[s][v_new] = new_rho_sv
                            push!(X_s[s], v_new)
                            set_objective_coefficient(model, new_rho_sv, new_column_costs[s])
                            set_normalized_coefficient(assignment_constraints[s], new_rho_sv, 1.0)
                            @constraint(model, new_rho_sv <= new_sigma)
                        end
                    end

                    cost_matrix = hcat(cost_matrix, new_column_costs)
                    push!(binary_vectors, x_new_int)
                    nsol += 1
                    local_added += 1
                end
            else
                # FALLBACK: Individual evaluation
                for x_new_int in all_new_solutions_int
                    new_column_costs = fill(Inf, nscen)
                    for s in 1:nscen
                        _eres_iter = evaluate_cost(x_new_int, scenarios[s], problem_data)
                        new_column_costs[s] = _eres_iter[1]
                        local_update_work_units += _eres_iter[2]
                        local_update_runtime    += length(_eres_iter) >= 3 ? _eres_iter[3] : 0.0
                    end

                    v_new = nsol + 1

                    new_sigma = @variable(model, lower_bound = 0)
                    push!(sigma, new_sigma)
                    set_normalized_coefficient(k_constraint, new_sigma, 1.0)

                    for s in 1:nscen
                        if isfinite(new_column_costs[s])
                            new_rho_sv = @variable(model, lower_bound = 0)
                            rho[s][v_new] = new_rho_sv
                            push!(X_s[s], v_new)
                            set_objective_coefficient(model, new_rho_sv, new_column_costs[s])
                            set_normalized_coefficient(assignment_constraints[s], new_rho_sv, 1.0)
                            @constraint(model, new_rho_sv <= new_sigma)
                        end
                    end

                    cost_matrix = hcat(cost_matrix, new_column_costs)
                    push!(binary_vectors, x_new_int)
                    nsol += 1
                    local_added += 1
                end
            end
            
            total_update_work_units += local_update_work_units
            total_update_runtime    += local_update_runtime
            total_solutions_added += local_added
            println("  Total solutions: $nsol")
            println("  Update work units: $(round(local_update_work_units, digits=2))")
            println("  Update runtime (s): $(round(local_update_runtime, digits=4))")
            push!(iteration_columns_data, (iteration=iteration, num_added=local_added))
            iteration_total_work    = master_work_units + pricing_work_units + local_update_work_units
            iteration_total_runtime = master_runtime    + pricing_runtime    + local_update_runtime
            push!(iteration_details, build_iteration_dict(
                iteration, master_work_units, pricing_work_units, local_update_work_units,
                iteration_total_work, pricing_nodes, phase1_optimal, went_phase2, local_added, pricing_analysis;
                master_runtime=master_runtime, pricing_runtime=pricing_runtime,
                update_runtime=local_update_runtime, total_runtime=iteration_total_runtime,
                master_objective=master_obj, dual_mu=dual_mu, pricing_ub=pricing_ub_iter, K=K,
            ))
        end

        println()
    end
    
    # Final solution
    println("="^80)
    println("FINALIZING COLUMN GENERATION")
    println("="^80)

    # Farley/Lasdon LP bound inputs (see paper eq:ccg-lp-bound):
    # final_dual_mu    = mu*  (dual of the K-cardinality constraint at the terminating iter)
    # final_pricing_ub = bar g (upper bound on the pricing max at the terminating iter)
    final_dual_mu    = isempty(iteration_pricing_data) ? NaN : iteration_pricing_data[end].dual_mu
    final_pricing_ub = isempty(iteration_pricing_data) ? Inf : iteration_pricing_data[end].pricing_ub
    
    optimize!(model)
    
    if termination_status(model) == MOI.OPTIMAL
        final_sigma_values = value.(sigma)
        final_objective_lp_total = objective_value(model)
        # Divide by nscen to get average cost per scenario
        final_objective_lp = final_objective_lp_total / nscen
        
        # Find selected solutions (LP relaxation)
        selected_solutions_lp = findall(x -> x > 1e-6, final_sigma_values)
        
        println("  Final Results (Linear Relaxation):")
        println("  Iterations: $actual_iterations")
        println("  Final objective (LP, total): $(round(final_objective_lp_total, digits=2))")
        println("  Final objective (LP, average): $(round(final_objective_lp, digits=2))")
        println("  Selected solutions (LP): $selected_solutions_lp")
        
        # Solve integer version of the master problem
        println("\n=== Solving Integer Master Problem ===")
        integer_model, integer_sigma, integer_rho, integer_obj_total, integer_assignment_constraints, integer_k_constraint, integer_work =
            solve_assignment_formulation(cost_matrix, X_s, K; integer_vars=true, log_file=master_log_file, iteration="FINAL_IP")
        
        if termination_status(integer_model) == MOI.OPTIMAL
            integer_sigma_values = value.(integer_sigma)
            integer_selected_solutions = findall(x -> x > 1e-6, integer_sigma_values)
            # Divide by nscen to get average cost per scenario
            integer_obj = integer_obj_total / nscen

            println("  Integer Master Problem Results:")
            println("  Integer objective (IP, total): $(round(integer_obj_total, digits=2))")
            println("  Integer objective (IP, average): $(round(integer_obj, digits=2))")
            println("  Selected solutions (IP): $integer_selected_solutions")
            if final_objective_lp != Inf && integer_obj != Inf
                gap = integer_obj - final_objective_lp
                gap_percent = (gap / final_objective_lp) * 100
                println("  Gap (IP - LP): $(round(gap, digits=2))")
                println("  Gap percentage: $(round(gap_percent, digits=2))%")
            end

            # Return integer selected solutions
            total_work_units = total_master_work_units + total_pricing_work_units + total_update_work_units
            total_runtime    = total_master_runtime    + total_pricing_runtime    + total_update_runtime
            return Dict(
                "status" => time_limit_hit ? "TIME_LIMIT" : (work_limit_hit ? "WORK_LIMIT" : "OPTIMAL"),
                "final_objective_lp" => final_objective_lp,
                "final_objective_ip" => integer_obj,
                "final_dual_mu"    => final_dual_mu,
                "final_pricing_ub" => final_pricing_ub,
                "iterations" => actual_iterations,
                "selected_solutions" => integer_selected_solutions,
                "binary_vectors" => binary_vectors,
                "cost_matrix" => cost_matrix,
                "total_master_work_units" => total_master_work_units,
                "total_pricing_work_units" => total_pricing_work_units,
                "total_update_work_units" => total_update_work_units,
                "total_work_units" => total_work_units,
                "total_master_runtime"  => total_master_runtime,
                "total_pricing_runtime" => total_pricing_runtime,
                "total_update_runtime"  => total_update_runtime,
                "total_runtime"         => total_runtime,
                "total_solutions_added" => total_solutions_added,
                "termination_iteration" => termination_iteration,
                "phase2_iterations" => phase2_iterations,
                "iteration_master_data" => iteration_master_data,
                "iteration_pricing_data" => iteration_pricing_data,
                "iteration_columns_data" => iteration_columns_data,
                "iteration_details" => iteration_details
            )
        else
            println("  Integer master problem failed to solve")
            integer_obj = Inf
            total_work_units = total_master_work_units + total_pricing_work_units + total_update_work_units
            total_runtime    = total_master_runtime    + total_pricing_runtime    + total_update_runtime
            return Dict(
                "status" => time_limit_hit ? "TIME_LIMIT" : (work_limit_hit ? "WORK_LIMIT" : "OPTIMAL"),
                "final_objective_lp" => final_objective_lp,
                "final_objective_ip" => integer_obj,
                "final_dual_mu"    => final_dual_mu,
                "final_pricing_ub" => final_pricing_ub,
                "iterations" => actual_iterations,
                "selected_solutions" => selected_solutions_lp,
                "binary_vectors" => binary_vectors,
                "cost_matrix" => cost_matrix,
                "total_master_work_units" => total_master_work_units,
                "total_pricing_work_units" => total_pricing_work_units,
                "total_update_work_units" => total_update_work_units,
                "total_work_units" => total_work_units,
                "total_master_runtime"  => total_master_runtime,
                "total_pricing_runtime" => total_pricing_runtime,
                "total_update_runtime"  => total_update_runtime,
                "total_runtime"         => total_runtime,
                "total_solutions_added" => total_solutions_added,
                "termination_iteration" => termination_iteration,
                "phase2_iterations" => phase2_iterations,
                "iteration_master_data" => iteration_master_data,
                "iteration_pricing_data" => iteration_pricing_data,
                "iteration_columns_data" => iteration_columns_data,
                "iteration_details" => iteration_details
            )
        end
    else
        println("❌ Final master problem failed to solve")
        return Dict(
            "status" => "FAILED",
            "final_objective_lp" => Inf,
            "final_objective_ip" => Inf,
            "iterations" => actual_iterations,
            "selected_solutions" => Int[],
            "binary_vectors" => binary_vectors,
            "cost_matrix" => cost_matrix,
            "total_master_work_units" => total_master_work_units,
            "total_pricing_work_units" => total_pricing_work_units,
            "total_update_work_units" => total_update_work_units,
            "total_master_runtime"  => total_master_runtime,
            "total_pricing_runtime" => total_pricing_runtime,
            "total_update_runtime"  => total_update_runtime,
            "total_runtime"         => total_master_runtime + total_pricing_runtime + total_update_runtime,
            "total_solutions_added" => total_solutions_added,
            "iteration_master_data" => iteration_master_data,
            "iteration_pricing_data" => iteration_pricing_data,
            "iteration_columns_data" => iteration_columns_data,
            "type1_metrics" => type1_metrics,
            "type2_metrics" => type2_metrics
        )
    end
end

# =============================================================================
# SF COLUMN GENERATION ALGORITHM
# =============================================================================

function sf_column_generation_algorithm(
    scenarios::Vector{Vector{Float64}},
    initial_subsets::Vector{Vector{Int}},  # Initial π vectors (scenario selection vectors)
    problem_data,
    K::Int,
    max_iterations::Int;
    # Problem-specific functions:
    evaluate_subset_cost::Function,        # (subset_vector, scenarios, problem_data) -> (cost, work_units)
    evaluate_subset_cost_batch::Union{Function,Nothing}=nothing,  # (subset_vectors, scenarios, problem_data) -> (costs, work_units)
    build_pricing_model::Function,         # (scenarios, dual_lambda, dual_mu, problem_data, pricing_type, work_limit, opt_worklimit, use_solution_pool, return_nodes, log_file, iteration) -> (solutions, objectives, work_units)
    # Algorithm parameters:
    pricing_type::Int=2,
    use_solution_pool::Bool=true,
    total_work_budget::Float64=30000.0,
    opt_worklimit::Float64=DEFAULT_OPT_WORKLIMIT,
    # Time-budget mode: see column_generation_algorithm (AF variant) for semantics.
    budget_type::Symbol=:work_units,
    total_time_budget_s::Float64=Inf,
    opt_time_limit_s::Float64=1800.0,
    master_log_file::Union{String, Nothing}=nothing,
    pricing_log_file::Union{String, Nothing}=nothing,
    # CG convergence tolerance, in absolute objective units. SF pricing is a
    # minimisation, so a column is improving when its reduced cost is below
    # -convergence_tol, and the algorithm stops once none is. Default 0.01
    # matches the AF knapsack drivers; CG_SF_FL.jl overrides it.
    convergence_tol::Float64=0.01
)
    """Main SF Column Generation Algorithm - Problem Independent
    
    Args:
        scenarios: List of S scenarios (loaded from file)
        initial_subsets: List of initial subset vectors (π vectors) - can be empty if init_type is used
        problem_data: Problem-specific data structure
        K: Number of subsets to select
        max_iterations: Maximum number of iterations
        evaluate_subset_cost: Function to compute f(A)
        build_pricing_model: Function to build and solve pricing subproblem
        pricing_type: 1 or 2
        use_solution_pool: Whether to use solution pool
        total_work_budget: Global work budget
        opt_worklimit: Work limit for Phase 1 of pricing
        master_log_file: Optional log file for master problem
        pricing_log_file: Optional log file for pricing subproblem
    
    Returns:
        results: Dictionary with all results
    """
    nscen = length(scenarios)
    
    println("="^80)
    println("SF COLUMN GENERATION ALGORITHM")
    println("="^80)
    println("Parameters: nscen=$nscen, nsubsets=$(length(initial_subsets)), K=$K, max_iter=$max_iterations")
    println("Pricing Type: $pricing_type")
    println("Use Solution Pool: $use_solution_pool")
    println()
    
    # Global work budget tracker
    total_master_work_units = 0.0
    total_pricing_work_units = 0.0
    total_update_work_units = 0.0
    last_master_work_cumulative = 0.0

    # Runtime trackers (analogous to work units).
    total_master_runtime  = 0.0
    total_pricing_runtime = 0.0
    total_update_runtime  = 0.0
    last_master_runtime_cumulative = 0.0

    # Tracking data
    iteration_master_data = []
    iteration_pricing_data = []
    iteration_columns_data = []
    pricing_iteration_analysis = []
    actual_iterations = 0
    total_subsets_added = 0
    phase2_iterations = 0

    # Stage 1: Initialization
    println("Stage 1: Initialization")

    # Use provided initial_subsets (must be loaded from file)
    if isempty(initial_subsets)
        error("Initial subsets must be provided (loaded from file). The initial_subsets parameter cannot be empty.")
    end

    println("  Using provided initial subsets from file...")
    println("  Loaded $(length(initial_subsets)) initial subsets")
    println("  Loaded $nscen scenarios from file")

    # Build initial cost vector and z_matrix
    _init_sf_result = build_cost_vector(
        scenarios, initial_subsets, evaluate_subset_cost, problem_data;
        evaluate_subset_cost_batch=evaluate_subset_cost_batch
    )
    cost_vector              = _init_sf_result[1]
    z_matrix                 = _init_sf_result[2]
    initial_matrix_work_units = _init_sf_result[3]
    initial_matrix_runtime    = length(_init_sf_result) >= 4 ? _init_sf_result[4] : 0.0
    total_update_work_units += initial_matrix_work_units
    total_update_runtime    += initial_matrix_runtime

    nsubsets = length(cost_vector)

    # Initialize master problem
    model, v_variables, master_obj, partition_constraints, k_constraint, master_work =
        solve_sf_master_problem(cost_vector, z_matrix, K; log_file=master_log_file, iteration=0)

    if master_obj == Inf
        println("❌ Error: Initial master problem is infeasible!")
        return Dict(
            "status" => "FAILED",
            "final_objective_lp" => Inf,
            "final_objective_ip" => Inf,
            "iterations" => 0,
            "total_master_work_units" => 0.0,
            "total_pricing_work_units" => 0.0,
            "total_update_work_units" => 0.0,
            "total_master_runtime"  => 0.0,
            "total_pricing_runtime" => 0.0,
            "total_update_runtime"  => 0.0,
            "total_runtime"         => 0.0,
            "total_subsets_added" => 0
        )
    end

    total_master_work_units += master_work
    last_master_work_cumulative = master_work
    total_master_runtime += master_work
    last_master_runtime_cumulative = master_work
    println("  Initial master problem objective: $(round(master_obj, digits=2))")
    println()

    work_limit_hit = false
    time_limit_hit = false
    cg_start_time  = time()

    # Column Generation Loop
    for iteration in 1:max_iterations
        println("\033[34m================ ITERATION $iteration ===================\033[0m")

        # Track both budgets each iteration; only the mode-selected one triggers stop.
        used_work        = total_master_work_units + total_pricing_work_units + total_update_work_units
        available_work   = max(0.0, total_work_budget - used_work)
        elapsed_time_s   = time() - cg_start_time
        available_time_s = max(0.0, total_time_budget_s - elapsed_time_s)
        if budget_type == :time_seconds
            println("Available time: $(round(available_time_s, digits=1)) s / $(round(total_time_budget_s, digits=1)) s  (work used: $(round(used_work, digits=2)))")
        else
            println("Available work units: $(round(available_work, digits=2)) / $total_work_budget")
        end

        # Stage 2: Master Problem Solution
        println("Stage 2: Solving Master Problem")
        
        # Add iteration marker to master log file
        if master_log_file !== nothing
            open(master_log_file, "a") do file
                println(file, "\n" * "="^80)
                println(file, "MASTER PROBLEM - ITERATION $iteration")
                println(file, "="^80)
                println(file, "Timestamp: $(now())")
                println(file, "Problem size: $nscen scenarios, $nsubsets subsets, K=$K")
                println(file, "Type: LINEAR RELAXATION")
                println(file, "="^80)
            end
        end
        
        master_work_units = 0.0
        master_runtime    = 0.0
        try
            optimize!(model)
            current_master_work = solve_time(model)
            master_work_units = max(0.0, current_master_work - last_master_work_cumulative)
            total_master_work_units += master_work_units
            last_master_work_cumulative = current_master_work
            master_runtime = master_work_units
            total_master_runtime += master_runtime
            last_master_runtime_cumulative = current_master_work
        catch e
            println("Error getting master work units: $e")
        end

        if termination_status(model) != MOI.OPTIMAL
            println("❌ Master problem failed to solve")
            break
        end

        master_obj = objective_value(model)
        println("  Master objective: $(round(master_obj, digits=2))")
        println("  Master work units: $(round(master_work_units, digits=2))")
        println("  Master runtime (s): $(round(master_runtime, digits=4))")
        push!(iteration_master_data, (
            iteration=iteration,
            master_obj=master_obj,
            master_work_units=master_work_units,
            master_runtime=master_runtime,
        ))

        # Stage 3: Dual Extraction
        println("Stage 3: Extracting Dual Solutions")

        dual_lambda = dual.(partition_constraints)  # Extract duals from partition constraints
        dual_mu = dual(k_constraint)  # Extract dual from K constraint
        
        println("  Dual μ value: $(round(dual_mu, digits=6))")
        
        # Stage 4: Pricing Subproblem
        println("Stage 4: Solving Pricing Subproblem")

        # Compute remaining budget in both units (mode-selected one triggers stop)
        used_work        = total_master_work_units + total_pricing_work_units + total_update_work_units
        remaining_work   = max(0.0, total_work_budget - used_work)
        elapsed_time_s   = time() - cg_start_time
        remaining_time_s = max(0.0, total_time_budget_s - elapsed_time_s)
        if budget_type == :time_seconds
            println("  Remaining time budget: $(round(remaining_time_s, digits=1)) s")
        else
            println("  Remaining work budget: $(round(remaining_work, digits=2))")
        end

        budget_exhausted = budget_type == :time_seconds ? (remaining_time_s <= 0.0) : (remaining_work <= 0.0)
        if budget_exhausted
            if budget_type == :time_seconds
                println("  Global time budget exhausted. Terminating.")
                time_limit_hit = true
            else
                println("  Global work budget exhausted. Terminating.")
                work_limit_hit = true
            end
            break
        end

        # Stash time-mode limits in problem_data for pricing to pick up.
        if budget_type == :time_seconds
            problem_data["cg_time_limit"]     = remaining_time_s
            problem_data["cg_opt_time_limit"] = opt_time_limit_s
        else
            problem_data["cg_time_limit"]     = Inf
            problem_data["cg_opt_time_limit"] = -1.0
        end

        # Solve pricing subproblem
        new_subsets = Vector{Vector{Float64}}()
        pool_objs = Float64[]
        pricing_work_units = 0.0
        pricing_runtime    = 0.0
        pricing_nodes      = 0
        pricing_analysis = Dict{Symbol,Any}()

        try
            pricing_result = build_pricing_model(scenarios, dual_lambda, dual_mu, problem_data, pricing_type,
                                 remaining_work, opt_worklimit, use_solution_pool, true, pricing_log_file, iteration)
            new_subsets = pricing_result[1]
            pool_objs = pricing_result[2]
            pricing_work_units = pricing_result[3]
            # With return_nodes=true, return_pricing_payload yields either
            # (kept, kept_objs, wu, nodes, analysis) [5-tuple] or (kept, kept_objs, wu, nodes) [4-tuple].
            # Older callers may still hand back (kept, kept_objs, wu, analysis) [4-tuple, no nodes] —
            # discriminate on element type to stay robust.
            if length(pricing_result) >= 5
                pricing_nodes    = pricing_result[4]
                pricing_analysis = pricing_result[5]
            elseif length(pricing_result) == 4
                fourth = pricing_result[4]
                if fourth isa Dict
                    pricing_analysis = fourth
                else
                    pricing_nodes = fourth
                end
            end

            pricing_runtime = Float64(get(pricing_analysis, :runtime, 0.0))

            total_pricing_work_units += pricing_work_units
            total_pricing_runtime    += pricing_runtime
            println("  Pricing work units: $(round(pricing_work_units, digits=2))")
            println("  Pricing runtime (s): $(round(pricing_runtime, digits=4))")

            # Report phase info
            went_phase2 = get(pricing_analysis, :went_phase2, nothing)
            if went_phase2 === true
                phase2_iterations += 1
                println("  Phase 2 entered this iteration")
            elseif went_phase2 === false
                println("  Phase 1 sufficient (no Phase 2 needed)")
            end

        catch e
            println("❌ Error in pricing subproblem: $e")
            break
        end

        # ── Per-iteration pricing accounting (recorded up-front so it is
        # captured even when the loop breaks below on a "no improving column"
        # or "no RC-improving column" exit — otherwise total_pricing_work_units
        # would exceed the sum of per-iter pricing_work_units for that run.
        obj_pricing_iter = isempty(pool_objs) ? NaN : minimum(pool_objs)
        phase1_optimal_iter = get(pricing_analysis, :phase1_optimal, nothing)
        went_phase2_iter    = get(pricing_analysis, :went_phase2, nothing)
        pricing_ub_iter     = Float64(get(pricing_analysis, :pricing_ub, obj_pricing_iter))

        # ── Per-iter Farley LP bound (paper eq:ccg-lp-bound-sf) ──
        # SF pricing is a MIN, so `pricing_ub` here is Gurobi's ObjBound = a valid
        # LOWER bound on the pricing min (a valid $\bar g$ in the SF formula).
        # LB = z_RMP - K·max(0, -bar_g);  gap% = K·max(0, -bar_g) / |z_RMP| · 100.
        _shift_sf = max(0.0, -pricing_ub_iter)
        _lb_sf    = master_obj - K * _shift_sf
        _gap_sf   = abs(master_obj) > 1e-12 ? K * _shift_sf / abs(master_obj) * 100.0 : NaN
        println("  LP bound (Farley): UB=$(round(master_obj, digits=4))  LB=$(round(_lb_sf, digits=4))  gap=$(round(_gap_sf, digits=4))%")

        push!(iteration_pricing_data, (
            iteration=iteration,
            obj_pricing=obj_pricing_iter,
            pricing_ub=pricing_ub_iter,
            dual_lambda=collect(Float64, dual_lambda),
            dual_mu=dual_mu,
            reduced_cost=obj_pricing_iter,
            phase1_status=phase1_optimal_iter === nothing ? "unknown" : (phase1_optimal_iter ? "optimal" : "non_optimal"),
            phase2=went_phase2_iter === nothing ? "unknown" : (went_phase2_iter ? "yes" : "no"),
            pricing_work_units=pricing_work_units,
            pricing_runtime=pricing_runtime,
            pricing_nodes=pricing_nodes,
            lp_lb=_lb_sf,
            lp_gap_pct=_gap_sf,
        ))

        # Terminate if pricing found no improving solutions
        if isempty(new_subsets)
            pricing_proven_optimal = get(pricing_analysis, :pricing_proven_optimal, true)
            if pricing_proven_optimal
                println("  No improving solutions from pricing (proven optimal). Terminating algorithm.")
            else
                println("  No improving solutions from pricing, but optimality NOT proven (work limit hit). Terminating as WORK_LIMIT.")
                work_limit_hit = true
            end
            break
        end

        # Filter by reduced-cost condition and cap to 10
        # For SF: pricing objective IS the reduced cost (negative is improving)
        rc_ok_indices = [idx for idx in 1:length(pool_objs) if pool_objs[idx] < -convergence_tol]
        if isempty(rc_ok_indices)
            pricing_proven_optimal = get(pricing_analysis, :pricing_proven_optimal, true)
            if pricing_proven_optimal
                println("  No RC-improving solutions from pricing (proven optimal). Terminating algorithm.")
            else
                println("  No RC-improving solutions from pricing, but optimality NOT proven (work limit hit). Terminating as WORK_LIMIT.")
                work_limit_hit = true
            end
            break
        end
        
        keep = rc_ok_indices[1:min(10, length(rc_ok_indices))]
        new_subsets = new_subsets[keep]
        pool_objs = pool_objs[keep]
        
        println("  Will add $(length(new_subsets)) columns (rank, obj, rc):")
        for (rank, idx) in enumerate(keep)
            objv = pool_objs[rank]
            rcv = objv  # For SF: pricing objective IS the reduced cost
            println("    $rank) obj=$(round(objv, digits=6))\trc=$(round(rcv, digits=6))")
        end
        
        # Stage 5: Convergence Check & Master Problem Update
        println("Stage 5: Convergence Check & Master Problem Update")
        
        obj_pricing = minimum(pool_objs)
        reduced_cost = obj_pricing  # For SF: pricing objective IS the reduced cost
        println("  Pricing objective (reduced cost): $(round(obj_pricing, digits=6))")

        if reduced_cost >= -convergence_tol  # Convergence tolerance
            println("✅ Algorithm converged! Reduced cost >= 0")
            push!(iteration_columns_data, (
                iteration=iteration,
                num_added=0,
                update_work_units=0.0,
                update_runtime=0.0,
            ))
            break
        else
            # Add new columns to master problem
            println("  Adding $(length(new_subsets)) column(s) to master problem")
            local_added = 0
            local_update_work_units = 0.0
            local_update_runtime    = 0.0

            if evaluate_subset_cost_batch !== nothing
                all_new_subsets_int = [round.(Int, pi_new) for pi_new in new_subsets]
                _bres_sf = evaluate_subset_cost_batch(all_new_subsets_int, scenarios, problem_data)
                new_costs   = _bres_sf[1]
                work_units  = _bres_sf[2]
                rt_batch    = length(_bres_sf) >= 3 ? _bres_sf[3] : 0.0
                local_update_work_units += work_units
                local_update_runtime    += rt_batch

                for (idx, pi_new_int) in enumerate(all_new_subsets_int)
                    new_cost = sanitize_cost(new_costs[idx])
                    push!(cost_vector, new_cost)

                    # Update z_matrix with new column
                    z_matrix = hcat(z_matrix, pi_new_int)
                    nsubsets += 1

                    # Add new v_A variable to master problem
                    new_v = @variable(model, lower_bound = 0, upper_bound = 1)
                    push!(v_variables, new_v)

                    # Update objective: set coefficient for new v_A variable
                    set_objective_coefficient(model, new_v, new_cost)

                    # Update the constraint matrix entries
                    for s in 1:nscen
                        set_normalized_coefficient(partition_constraints[s], new_v, pi_new_int[s])
                    end
                    set_normalized_coefficient(k_constraint, new_v, 1.0)

                    local_added += 1
                end
            else
                for pi_new in new_subsets
                    # Convert to Int vector
                    pi_new_int = round.(Int, pi_new)

                    # Calculate cost for this subset
                    _eres_sf = evaluate_subset_cost(pi_new_int, scenarios, problem_data)
                    new_cost   = _eres_sf[1]
                    work_units = _eres_sf[2]
                    rt_eval    = length(_eres_sf) >= 3 ? _eres_sf[3] : 0.0
                    local_update_work_units += work_units
                    local_update_runtime    += rt_eval

                    # Sanitize cost
                    new_cost = sanitize_cost(new_cost)
                    push!(cost_vector, new_cost)

                    # Update z_matrix with new column
                    z_matrix = hcat(z_matrix, pi_new_int)
                    nsubsets += 1

                    # Add new v_A variable to master problem
                    new_v = @variable(model, lower_bound = 0, upper_bound = 1)
                    push!(v_variables, new_v)

                    # Update objective: set coefficient for new v_A variable
                    set_objective_coefficient(model, new_v, new_cost)

                    # Update the constraint matrix entries
                    for s in 1:nscen
                        set_normalized_coefficient(partition_constraints[s], new_v, pi_new_int[s])
                    end
                    set_normalized_coefficient(k_constraint, new_v, 1.0)

                    local_added += 1
                end
            end
            
            total_update_work_units += local_update_work_units
            total_update_runtime    += local_update_runtime
            total_subsets_added += local_added
            println("  Total subsets: $nsubsets")
            println("  Update work units: $(round(local_update_work_units, digits=2))")
            println("  Update runtime (s): $(round(local_update_runtime, digits=4))")
            push!(iteration_columns_data, (
                iteration=iteration,
                num_added=local_added,
                update_work_units=local_update_work_units,
                update_runtime=local_update_runtime,
            ))
        end
        
        actual_iterations = iteration
        println()
    end
    
    # Final solution
    println("="^80)
    println("FINALIZING COLUMN GENERATION")
    println("="^80)

    # Farley/Lasdon LP bound inputs (see paper eq:ccg-lp-bound):
    # final_dual_mu    = mu*  (dual of the K-cardinality constraint at the terminating iter)
    # final_pricing_ub = bar g (upper bound on the pricing max at the terminating iter)
    final_dual_mu    = isempty(iteration_pricing_data) ? NaN : iteration_pricing_data[end].dual_mu
    final_pricing_ub = isempty(iteration_pricing_data) ? Inf : iteration_pricing_data[end].pricing_ub
    
    optimize!(model)
    
    if termination_status(model) == MOI.OPTIMAL
        final_v_values = value.(v_variables)
        final_objective_lp = objective_value(model)
        
        # Find selected subsets (LP relaxation)
        selected_subsets_lp = findall(x -> x > 1e-6, final_v_values)
        
        println("  Final Results (Linear Relaxation):")
        println("  Iterations: $actual_iterations")
        println("  Final objective (LP): $(round(final_objective_lp, digits=2))")
        println("  Selected subsets (LP): $selected_subsets_lp")
        
        # Solve integer version of the master problem
        println("\n=== Solving Integer Master Problem ===")
        integer_model, integer_v_variables, integer_obj, integer_partition_constraints, integer_k_constraint, integer_work = 
            solve_sf_master_problem(cost_vector, z_matrix, K; integer_vars=true, log_file=master_log_file, iteration="FINAL_IP")
        
        if termination_status(integer_model) == MOI.OPTIMAL
            integer_v_values = value.(integer_v_variables)
            integer_selected_subsets = findall(x -> x > 0.5, integer_v_values)
            
            println("  Integer Master Problem Results:")
            println("  Integer objective (IP): $(round(integer_obj, digits=2))")
            println("  Selected subsets (IP): $integer_selected_subsets")
            if final_objective_lp != Inf && integer_obj != Inf
                gap = integer_obj - final_objective_lp
                gap_percent = (gap / final_objective_lp) * 100
                println("  Gap (IP - LP): $(round(gap, digits=2))")
                println("  Gap percentage: $(round(gap_percent, digits=2))%")
            end
            
            return Dict(
                "status" => time_limit_hit ? "TIME_LIMIT" : (work_limit_hit ? "WORK_LIMIT" : "OPTIMAL"),
                "final_objective_lp" => final_objective_lp,
                "final_objective_ip" => integer_obj,
                "final_dual_mu"    => final_dual_mu,
                "final_pricing_ub" => final_pricing_ub,
                "iterations" => actual_iterations,
                "selected_subsets" => integer_selected_subsets,
                "cost_vector" => cost_vector,
                "z_matrix" => z_matrix,
                "total_master_work_units" => total_master_work_units,
                "total_pricing_work_units" => total_pricing_work_units,
                "total_update_work_units" => total_update_work_units,
                "total_master_runtime"  => total_master_runtime,
                "total_pricing_runtime" => total_pricing_runtime,
                "total_update_runtime"  => total_update_runtime,
                "total_runtime"         => total_master_runtime + total_pricing_runtime + total_update_runtime,
                "total_subsets_added" => total_subsets_added,
                "phase2_iterations" => phase2_iterations,
                "iteration_master_data" => iteration_master_data,
                "iteration_pricing_data" => iteration_pricing_data,
                "iteration_columns_data" => iteration_columns_data
            )
        else
            println("  Integer master problem failed to solve")
            integer_obj = Inf
            return Dict(
                "status" => time_limit_hit ? "TIME_LIMIT" : (work_limit_hit ? "WORK_LIMIT" : "OPTIMAL"),
                "final_objective_lp" => final_objective_lp,
                "final_objective_ip" => integer_obj,
                "final_dual_mu"    => final_dual_mu,
                "final_pricing_ub" => final_pricing_ub,
                "iterations" => actual_iterations,
                "selected_subsets" => selected_subsets_lp,
                "cost_vector" => cost_vector,
                "z_matrix" => z_matrix,
                "total_master_work_units" => total_master_work_units,
                "total_pricing_work_units" => total_pricing_work_units,
                "total_update_work_units" => total_update_work_units,
                "total_master_runtime"  => total_master_runtime,
                "total_pricing_runtime" => total_pricing_runtime,
                "total_update_runtime"  => total_update_runtime,
                "total_runtime"         => total_master_runtime + total_pricing_runtime + total_update_runtime,
                "total_subsets_added" => total_subsets_added,
                "phase2_iterations" => phase2_iterations,
                "iteration_master_data" => iteration_master_data,
                "iteration_pricing_data" => iteration_pricing_data,
                "iteration_columns_data" => iteration_columns_data
            )
        end
    else
        println("❌ Final master problem failed to solve")
        return Dict(
            "status" => "FAILED",
            "final_objective_lp" => Inf,
            "final_objective_ip" => Inf,
            "iterations" => actual_iterations,
            "selected_subsets" => Int[],
            "cost_vector" => cost_vector,
            "z_matrix" => z_matrix,
            "total_master_work_units" => total_master_work_units,
            "total_pricing_work_units" => total_pricing_work_units,
            "total_update_work_units" => total_update_work_units,
            "total_master_runtime"  => total_master_runtime,
            "total_pricing_runtime" => total_pricing_runtime,
            "total_update_runtime"  => total_update_runtime,
            "total_runtime"         => total_master_runtime + total_pricing_runtime + total_update_runtime,
            "total_subsets_added" => total_subsets_added,
            "phase2_iterations" => phase2_iterations,
            "iteration_master_data" => iteration_master_data,
            "iteration_pricing_data" => iteration_pricing_data,
            "iteration_columns_data" => iteration_columns_data
        )
    end
end

