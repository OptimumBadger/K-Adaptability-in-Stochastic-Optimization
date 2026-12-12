using Random

# =============================================================================
# Test-scenario generator for the value-of-recourse experiment.
#
# Uses the same perturbation model as `generate_perturbed_instances.jl` but with
# a HIGHER σ range (0.2, 0.3) than training and DIFFERENT seeds, so the test
# set never coincides with any training scenario.
#
# Reads:  Knapsack/new_instances/mean_instances/{KS,MK}_n10.txt
# Writes: Samples/Knapsack/Test_Scenarios/{KS,MK}_n10_S100.txt
#
# Reuses the mean-file parsers and instance writers from the existing
# generator (single include, no code duplication).
# =============================================================================

include("generate_perturbed_instances.jl")

const TEST_SIGMA_LO = 0.2
const TEST_SIGMA_HI = 0.3
const TEST_POS_EPS  = 1e-3
const TEST_S        = 1000
const TEST_NS       = [10]

_test_unif_sigma(rng, dims...) =
    TEST_SIGMA_LO .+ (TEST_SIGMA_HI - TEST_SIGMA_LO) .* rand(rng, dims...)

# Perturbation formula matches perturb_ks / perturb_mk exactly; only the σ
# distribution changes (and it's drawn from the local rng, so seeding controls
# both the σ draws and the ω noise draws).

function perturb_ks_test(mean::KSMean, S::Int, rng::AbstractRNG)
    n   = mean.n
    σ_c = _test_unif_sigma(rng, n)
    σ_a = _test_unif_sigma(rng, n)
    σ_b = first(_test_unif_sigma(rng, 1))

    profits    = Matrix{Float64}(undef, S, n)
    weights    = Matrix{Float64}(undef, S, n)
    capacities = Vector{Float64}(undef, S)

    for s in 1:S
        w0c, w0a, w0b = randn(rng), randn(rng), randn(rng)
        for i in 1:n
            w1c = randn(rng); w1a = randn(rng)
            profits[s, i] = max(mean.profits[i] * (1 + σ_c[i]*w1c + σ_c[i]*w0c), TEST_POS_EPS)
            weights[s, i] = max(mean.weights[i] * (1 + σ_a[i]*w1a + σ_a[i]*w0a), TEST_POS_EPS)
        end
        capacities[s] = max(mean.capacity * (1 + σ_b*w0b), TEST_POS_EPS)
    end
    return profits, weights, capacities
end

function perturb_mk_test(mean::MKMean, S::Int, rng::AbstractRNG)
    n, D = mean.n, mean.dims
    σ_c  = _test_unif_sigma(rng, n)
    σ_a  = _test_unif_sigma(rng, D, n)
    σ_b  = _test_unif_sigma(rng, D)

    profits    = Matrix{Float64}(undef, S, n)
    weights    = Array{Float64}(undef, S, D, n)
    capacities = Matrix{Float64}(undef, S, D)

    for s in 1:S
        w0c = randn(rng)
        for i in 1:n
            w1c = randn(rng)
            profits[s, i] = max(mean.profits[i] * (1 + σ_c[i]*w1c + σ_c[i]*w0c), TEST_POS_EPS)
        end
        for d in 1:D
            w0a = randn(rng); w0b = randn(rng)
            for i in 1:n
                w1a = randn(rng)
                weights[s, d, i] = max(mean.weights[d, i] * (1 + σ_a[d, i]*w1a + σ_a[d, i]*w0a), TEST_POS_EPS)
            end
            capacities[s, d] = max(mean.capacities[d] * (1 + σ_b[d]*w0b), TEST_POS_EPS)
        end
    end
    return profits, weights, capacities
end

let
    project_root = dirname(@__DIR__)
    mean_dir     = joinpath(@__DIR__, "new_instances", "mean_instances")
    out_dir      = joinpath(project_root, "Samples", "Knapsack", "Test_Scenarios")
    mkpath(out_dir)

    println("="^70)
    println("Test-scenario generation for value-of-recourse experiment")
    println("Mean dir : $mean_dir")
    println("Output   : $out_dir")
    println("Grid     : n ∈ $TEST_NS, S = $TEST_S,  σ ∈ [$TEST_SIGMA_LO, $TEST_SIGMA_HI]")
    println("="^70)

    for n in TEST_NS
        ks_mean_file = joinpath(mean_dir, "KS_n$(n).txt")
        if isfile(ks_mean_file)
            bases = read_ks_means(ks_mean_file)
            for (k, base) in enumerate(bases)
                rng = MersenneTwister(hash((:test_scenarios, :KS, n, TEST_S, k)))
                profits, weights, capacities = perturb_ks_test(base, TEST_S, rng)
                out = joinpath(out_dir, "KS_n$(n)_S$(TEST_S).txt")
                write_ks_instance(out, n, TEST_S, profits, weights, capacities)
                println("  wrote $out")
            end
        else
            println("  MISS $ks_mean_file")
        end

        mk_mean_file = joinpath(mean_dir, "MK_n$(n).txt")
        if isfile(mk_mean_file)
            bases = read_mk_means(mk_mean_file)
            for (k, base) in enumerate(bases)
                rng = MersenneTwister(hash((:test_scenarios, :MK, n, TEST_S, k)))
                profits, weights, capacities = perturb_mk_test(base, TEST_S, rng)
                out = joinpath(out_dir, "MK_n$(n)_S$(TEST_S).txt")
                write_mk_instance(out, n, TEST_S, base.dims, profits, weights, capacities)
                println("  wrote $out")
            end
        else
            println("  MISS $mk_mean_file")
        end
    end
    println("="^70)
end
