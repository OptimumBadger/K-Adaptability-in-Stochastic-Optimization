using Random

const S_VALUES = [10, 15, 20]   # ℓ in Malaguti paper
const N_VALUES = [10, 15]
const NUM_INSTANCES = 10
const MK_DIMS = 5

function generate_knapsack_instance(n::Int, S::Int, rng::AbstractRNG)
    profits = [round(rand(rng), digits=3) for s in 1:S, i in 1:n]
    weights = [round(rand(rng), digits=3) for s in 1:S, i in 1:n]
    capacities = [round(0.75 * sum(weights[s, :]), digits=3) for s in 1:S]
    return profits, weights, capacities
end

function generate_mk_instance(n::Int, S::Int, rng::AbstractRNG)
    profits  = [round(rand(rng), digits=3) for s in 1:S, i in 1:n]
    weights  = [round(rand(rng), digits=3) for s in 1:S, d in 1:MK_DIMS, i in 1:n]
    capacities = [round(0.75 * sum(weights[s, d, :]), digits=3) for s in 1:S, d in 1:MK_DIMS]
    return profits, weights, capacities
end

function write_knapsack_instance(path::String, n::Int, S::Int,
                                  profits, weights, capacities)
    open(path, "w") do f
        println(f, "n=$n S=$S")
        for s in 1:S
            println(f, "# scenario $s")
            println(f, "profits: ", join(profits[s, :], " "))
            println(f, "weights: ", join(weights[s, :], " "))
            println(f, "capacity: $(capacities[s])")
        end
    end
end

function write_mk_instance(path::String, n::Int, S::Int,
                            profits, weights, capacities)
    open(path, "w") do f
        println(f, "n=$n S=$S dims=$MK_DIMS")
        for s in 1:S
            println(f, "# scenario $s")
            println(f, "profits: ", join(profits[s, :], " "))
            for d in 1:MK_DIMS
                println(f, "weights_$d: ", join(weights[s, d, :], " "))
            end
            for d in 1:MK_DIMS
                println(f, "capacity_$d: $(capacities[s, d])")
            end
        end
    end
end

function generate_all(output_dir::String)
    ks_dir = joinpath(output_dir, "KS")
    mk_dir = joinpath(output_dir, "MK")
    mkpath(ks_dir)
    mkpath(mk_dir)

    total = length(S_VALUES) * length(N_VALUES) * NUM_INSTANCES
    println("Generating $total knapsack instances and $total MK instances...")

    count = 0
    for S in S_VALUES, n in N_VALUES
        for inst in 1:NUM_INSTANCES
            seed = hash((S, n, inst))
            rng = MersenneTwister(seed)

            # Knapsack
            profits, weights, capacities = generate_knapsack_instance(n, S, rng)
            ks_path = joinpath(ks_dir, "KS_n$(n)_S$(S)_$(inst).txt")
            write_knapsack_instance(ks_path, n, S, profits, weights, capacities)

            # MK (fresh rng with different seed to keep independence)
            rng_mk = MersenneTwister(hash((S, n, inst, :mk)))
            profits_mk, weights_mk, capacities_mk = generate_mk_instance(n, S, rng_mk)
            mk_path = joinpath(mk_dir, "MK_n$(n)_S$(S)_$(inst).txt")
            write_mk_instance(mk_path, n, S, profits_mk, weights_mk, capacities_mk)

            count += 1
        end
    end
    println("Done. Generated $(count) KS + $(count) MK instances in $output_dir")
end

generate_all(joinpath(@__DIR__, "instances"))
