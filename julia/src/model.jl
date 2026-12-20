const DEFAULTS = ("B" => 64, "E" => nothing, "Seed" => 0, "TimeLimit" => Inf, "ChainletSize" => 8,
                  "PackingWindow" => 12, "Initializer" => "lkh", "MustCollect" => (), "OutputFlag" => 1)

mutable struct Model
    base::Problem
    parameters::Dict{String,Any}
    result::Union{Nothing,Result}
end
Model(problem::Problem) = Model(problem, Dict{String,Any}(DEFAULTS...), nothing)

function _parameter(name)
    index = findfirst(pair -> lowercase(first(pair)) == lowercase(String(name)), DEFAULTS)
    index === nothing && throw(ArgumentError("Unknown parameter $name; choose from $(join(first.(DEFAULTS), ", "))"))
    first(DEFAULTS[index])
end

set_param!(m::Model, name, value) = (m.parameters[_parameter(name)] = value; m)
get_param(m::Model, name) = m.parameters[_parameter(name)]

function problem(m::Model)
    endurance = m.parameters["E"]
    endurance === nothing ? m.base : CCS64.replace_problem(m.base; ED=endurance)
end

function optimize!(m::Model)
    p = m.parameters
    m.result = solve(problem(m); B=p["B"], seed=p["Seed"], time_limit=p["TimeLimit"], chainlet_size=p["ChainletSize"],
        packing_window=p["PackingWindow"], initializer=p["Initializer"], must_collect=p["MustCollect"],
        log=p["OutputFlag"] != 0, compile_kernels=false)
end

_result(m::Model) = m.result === nothing ? throw(ArgumentError("Call optimize! first")) : m.result

objective_value(m::Model) = _result(m).objective
solve_time(m::Model) = _result(m).seconds
solution(m::Model) = _result(m).solution

termination_status(m::Model) = _result(m).stats["termination_reason"] == "time_limit" ? :time_limit : :budget
