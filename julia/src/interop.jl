module Interop

using ..CCS64
using ..CCS64: Problem, Solution, load_problem, load_agatz, load_tsp, evaluate
using ..CCS: instance, default_budget, problem_kind

problem(coords, dist, profits, weights, W, v_max, v_min, v_D, R, ED, WD) =
    Problem(size(coords, 1) - 2, coords, dist, profits, weights, W, v_max, v_min, v_D, R, ED, WD)

function problem_fields(P, node_ids=nothing)
    Dict{String,Any}("coords" => copy(P.coords), "dist" => copy(P.dist), "profits" => copy(P.profits),
        "weights" => copy(P.weights), "capacity" => P.W, "v_max" => P.v_max, "v_min" => P.v_min,
        "v_drone" => P.v_D, "rent" => P.R, "endurance" => P.ED, "drone_capacity" => P.WD,
        "node_ids" => node_ids === nothing ? nothing : collect(node_ids))
end

load_tsp_file(path, speed) = problem_fields(load_tsp(path; speed=speed))
load_tsp_d_file(path, endurance) = problem_fields(CCS64.load_tsp_d(path; endurance=endurance))
load_ttp_file(path) = problem_fields(CCS64._load_ttp(path)...)
function load_ttp_d_file(path, drone_speed_factor, drone_capacity, endurance)
    P, ids = load_problem(path, drone_speed_factor, drone_capacity)
    problem_fields(endurance === nothing ? P : CCS64.replace_problem(P; ED=endurance), ids)
end

function build(kind, nodes, columns, profits, weights, capacity, E, drone_speed, rent)
    problem_fields(instance(Symbol(kind), _table(nodes, columns), profits, weights; capacity, E, drone_speed, rent))
end

function _table(nodes, columns)
    isempty(columns) || return NamedTuple{Tuple(Symbol.(split(columns, ',')))}(Tuple(collect(c) for c in eachcol(nodes)))
    nodes isa AbstractArray ? Matrix{Float64}(nodes) : String(nodes)
end

kind(nodes, columns, given_items, drone, given_drone_options) = string(problem_kind(_table(nodes, columns), given_items, drone, given_drone_options))

solution(truck, sorties, z) = Solution(Tuple(Int.(truck)), [Tuple(Int.(row)) for row in eachrow(sorties)], Tuple(Int.(z)))

solution_fields(s) = Dict{String,Any}("truck" => collect(s.truck), "sorties" => collect(s.sorties), "packing" => collect(s.z))

function evaluation(P, s)
    e = evaluate(P, s)
    Dict{String,Any}("objective" => e.objective, "makespan" => e.time, "profit" => e.profit,
        "load" => e.W_dep, "arrival" => e.tau_arr, "departure" => e.tau_dep)
end

operator_fields(P) = Dict{String,Any}(string(k) => v for (k, v) in pairs(CCS64.operators(P)))
variant_name(P) = string(CCS64.variant(P))

function run(P, seed, budget, initializer, lkh_binary, progress=nothing; chainlet_size=8, packing_window=12, time_limit=Inf, log=false, must_collect=())
    required = must_collect isa AbstractString ? String(must_collect) : Int.(collect(must_collect))
    timed = @timed CCS64.solve(P; seed=seed, failure_limit=budget, initializer=initializer, lkh_binary=lkh_binary, compile_kernels=false,
        progress=progress, chainlet_size=chainlet_size, packing_window=packing_window, time_limit=time_limit, log=log, must_collect=required)
    r = timed.value
    Dict{String,Any}("solution" => solution_fields(r.solution), "objective" => r.objective, "makespan" => r.time,
        "profit" => r.profit, "initial_objective" => r.initial_objective, "seconds" => timed.time - timed.compile_time,
        "compile_seconds" => timed.compile_time, "time_to_best" => r.time_to_best, "descent_passes" => r.iterations,
        "escapes" => r.stats["perturbations"], "initializer" => r.initializer, "seed" => r.seed,
        "stats" => r.stats, "trace" => r.trace)
end

end
