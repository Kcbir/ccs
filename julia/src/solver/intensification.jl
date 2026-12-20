function joint_polish(P, solution, stats=nothing, cache=nothing, memory=nothing, record=nothing)
    stats = stats === nothing ? Dict{String,Any}() : stats
    cache = cache === nothing ? OrderedDict{Any,Any}() : cache
    if memory !== nothing && haskey(memory.joint_fixed, joint_key(solution))
        touch!(memory.joint_fixed, joint_key(solution))
        _count(stats, "joint_certificate_hits")
        return solution
    end
    current = descend(P, solution, stats, cache, record; memory=memory)
    while true
        candidate = joint_window_step(P, current, stats, cache; max_flips=2, limit=memory === nothing ? 8 : memory.chainlet_size)
        if evaluate(P, candidate).objective <= evaluate(P, current).objective + EPS
            if memory !== nothing
                key = joint_key(current)
                cacheput!(memory.joint_fixed, key, nothing, memory.limit)
                touch!(memory.joint_fixed, key)
            end
            return current
        end
        record !== nothing && record(candidate)
        current = descend(P, candidate, stats, cache, record; memory=memory)
    end
end
