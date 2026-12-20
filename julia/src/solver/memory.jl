mutable struct DescentMemory
    problem::Problem
    limit::Int
    endpoints::OrderedDict{Any,Any}
    joint_fixed::OrderedDict{Any,Any}
    chainlets::OrderedDict{Any,Any}
    chainlet_size::Int
    packing_window::Int
end
DescentMemory(P, limit=16384; chainlet_size=8, packing_window=12) =
    DescentMemory(P, limit, OrderedDict{Any,Any}(), OrderedDict{Any,Any}(), OrderedDict{Any,Any}(), chainlet_size, packing_window)

memory_key(solution, strict=true, deep=true) = (strict, deep, solution.truck, Tuple(sort(collect(solution.sorties))), solution.z)
joint_key(solution) = (solution.truck, Tuple(sort(collect(solution.sorties))), solution.z)

function lookup(memory, P, solution, strict=true, deep=true, stats=nothing)
    P === memory.problem || throw(ArgumentError("Descent memory belongs to a different problem"))
    key = memory_key(solution, strict, deep)
    result = get(memory.endpoints, key, nothing)
    if result !== nothing
        touch!(memory.endpoints, key)
        _count(stats, "descent_cache_hits")
    end
    result
end

function remember!(memory, path, result, strict=true, deep=true)
    for state in path
        key = memory_key(state, strict, deep)
        cacheput!(memory.endpoints, key, result, memory.limit)
        touch!(memory.endpoints, key)
    end
end
