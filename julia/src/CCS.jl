module CCS

using CSV
using PrecompileTools: @compile_workload
using Tables

include("solver/CCS64.jl")
using .CCS64
using .CCS64: Problem, Solution, Evaluation, Result, Ring, evaluate, try_evaluate, solve, load_problem, load_agatz,
    tsp_problem, tspd_problem, ttp_problem, ttpd_problem, load_tsp, load_tsp_d, load_ttp, load_ttp_d,
    variant, has_drone, has_items, operators

export ccs, tsp, tspd, ttp, ttpd, Plan,
    Model, set_param!, get_param, optimize!, objective_value, solve_time, termination_status,
    Problem, Solution, Evaluation, Result, Ring, evaluate, try_evaluate, solve, load_problem, load_agatz,
    tsp_problem, tspd_problem, ttp_problem, ttpd_problem, load_tsp, load_tsp_d, load_ttp, load_ttp_d,
    variant, has_drone, has_items, operators

include("simple.jl")
include("model.jl")
include("interop.jl")

@compile_workload begin
    points = [0.0 0.0; 3.0 1.0; 1.0 4.0; 5.0 2.0; 2.0 6.0; 6.0 5.0; 4.0 7.0; 7.0 3.0; 8.0 6.0]
    profits, weights = Float64.(5:12), ones(8)
    for P in (tsp_problem(points), tspd_problem(points; drone_speed=2.0),
              ttp_problem(points; profits, weights, capacity=8.0, min_speed=0.5),
              ttpd_problem(points; profits, weights, capacity=8.0, min_speed=0.5, drone_speed=2.0))
        Interop.run(P, 0, 2, "nn", nothing)
    end
end

end
