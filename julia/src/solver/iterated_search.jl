signature(s) = (s.truck, Tuple(sort(collect(s.sorties))), s.z)

function sequences(s)
    pos = _positions(s)
    s.truck, Tuple(k for (a, k, b) in sort(collect(s.sorties); by=f -> pos[f[1]]))
end

const BufferedMove = Tuple{Vector{Int},Vector{Int},Vector{Int},String}

function _buffered_neighbors(truck::Vector{Int}, drone::Vector{Int})
    result = BufferedMove[]
    for (role, order) in enumerate((truck, drone))
        with(changed, nodes, kind) = role == 1 ? (changed, drone, nodes, "truck_" * kind) : (truck, changed, nodes, "drone_" * kind)
        for (i, node) in enumerate(order)
            rest = vcat(order[1:i-1], order[i+1:end])
            for j in 1:length(order)
                j == i && continue
                push!(result, with(vcat(rest[1:j-1], node, rest[j:end]), [node], "insert"))
            end
            for j in i+1:length(order)
                push!(result, with(vcat(order[1:i-1], order[j], order[i+1:j-1], node, order[j+1:end]), [node, order[j]], "swap"))
                j > i + 1 && push!(result, with(vcat(order[1:i-1], reverse(order[i:j]), order[j+1:end]), Int[], "reverse"))
            end
        end
    end
    for (i, node) in enumerate(truck)
        rest = vcat(truck[1:i-1], truck[i+1:end])
        if length(drone) + 1 <= length(rest) + 1
            for j in 1:length(drone)+1
                push!(result, (rest, vcat(drone[1:j-1], node, drone[j:end]), [node], "promotion"))
            end
        end
        for (j, target) in enumerate(drone)
            push!(result, (vcat(truck[1:i-1], target, truck[i+1:end]), vcat(drone[1:j-1], node, drone[j+1:end]), [node, target], "role_swap"))
        end
    end
    for (i, node) in enumerate(drone)
        rest = vcat(drone[1:i-1], drone[i+1:end])
        for j in 1:length(truck)+1
            push!(result, (vcat(truck[1:j-1], node, truck[j:end]), rest, [node], "demotion"))
        end
    end
    result
end

function descend(P, solution, stats=nothing, cache=nothing, record=nothing; memory=nothing)
    cache = cache === nothing ? OrderedDict{Any,Any}() : cache
    chainlet_size, packing_window = memory === nothing ? (8, 12) : (memory.chainlet_size, memory.packing_window)
    families = (("typed", s -> typed_step(P, s, stats)),
                ("micro", s -> micro_optimize(P, s, nothing, stats; cache=cache)),
                ("macro", s -> macro_optimize(P, s, nothing, nothing, stats; strict=true,
                                              cache=memory === nothing ? nothing : memory.chainlets)),
                ("adaptive", s -> adaptive_step(P, s, stats, cache; limit=chainlet_size)),
                ("packing", s -> packing_audit_step(P, s; window=packing_window)))
    enabled = operators(P)
    current = solution
    path = Solution[]
    while true
        if memory !== nothing
            found = lookup(memory, P, current, true, true, stats)
            if found !== nothing
                remember!(memory, path, found, true, true)
                record !== nothing && record(found)
                return found
            end
        end
        push!(path, current)
        before = evaluate(P, current).objective
        _count(stats, "descent_passes")
        improved = false
        for (name, family) in families
            get(enabled, Symbol(name), true) || continue
            started = clock()
            candidate = family(current)
            after = evaluate(P, candidate).objective
            if stats !== nothing
                timing = get!(get!(stats, "families", Dict{String,Any}()), name,
                              Dict{String,Any}("calls" => 0, "seconds" => 0.0, "improving_calls" => 0, "gain" => 0.0))
                timing["calls"] += 1
                timing["seconds"] += clock() - started
                timing["improving_calls"] += Int(after > before + EPS)
                timing["gain"] += after - before
            end
            after < before - tolerance(before) && error("CCS descent worsened its input")
            current = candidate
            record !== nothing && record(current)
            if after > before + EPS
                improved = true
                break
            end
        end
        if !improved
            memory !== nothing && remember!(memory, path, current, true, true)
            return current
        end
    end
end

function _log_start(P, budget, seed, initializer, chainlet_size, packing_window, time_limit)
    name = Dict(:tsp => "TSP", :tsp_d => "TSP-D", :ttp => "TTP", :ttp_d => "TTP-D")[variant(P)]
    println("CCS: $name with $(P.n) customers")
    println("Parameters: B=$budget Seed=$seed Initializer=$initializer ChainletSize=$chainlet_size PackingWindow=$packing_window TimeLimit=$time_limit\n")
    println("  Escape  Failed  Strength       Incumbent      Time")
    flush(stdout)
end

function _log_row(escape, failed, strength, incumbent, seconds, improved)
    println(improved ? "* " : "  ", lpad(escape, 6), lpad(failed, 8), lpad(strength, 10), lpad(round(incumbent; digits=2), 16),
            lpad(string(round(seconds; digits=1), "s"), 10))
    flush(stdout)
end

function _log_end(final, escapes, seconds, reason, offset)
    why = reason == "time_limit" ? "time limit reached" : "failure budget reached"
    println("\nStopped: $why after $escapes escapes in $(round(seconds; digits=1))s")
    println("Best objective $(round(final.objective - offset; digits=2)), makespan $(round(final.time; digits=2)), profit $(round(final.profit - offset; digits=2))")
    flush(stdout)
end

function solve_iterated(P; seed=0, initializer="lkh", lkh_binary=nothing, compile_kernels=true, failure_limit=64,
                        progress=nothing, chainlet_size=8, packing_window=12, time_limit=Inf, log=false, log_offset=0.0)
    seed isa Integer && !(seed isa Bool) && 0 <= seed < 2147483647 || throw(ArgumentError("Seed must be an integer in [0, 2147483647)"))
    failure_limit isa Integer && !(failure_limit isa Bool) && failure_limit >= 0 || throw(ArgumentError("The failure budget must be a nonnegative integer"))
    chainlet_size isa Integer && 1 <= chainlet_size <= 8 || throw(ArgumentError("chainlet_size must be an integer in 1:8"))
    packing_window isa Integer && 1 <= packing_window <= 12 || throw(ArgumentError("packing_window must be an integer in 1:12"))
    !isnan(time_limit) && time_limit >= 0 || throw(ArgumentError("time_limit must be nonnegative"))
    initializer in ("lkh", "nn") || throw(ArgumentError("Initializer must be lkh or nn"))
    log && _log_start(P, failure_limit, seed, initializer, chainlet_size, packing_window, time_limit)
    setup = clock()
    compile_kernels && warmup()
    setup_seconds = clock() - setup
    started = clock()
    stats = Dict{String,Any}(
        "algorithm" => "CCS", "stopping_rule" => "ccs_iterated_search",
        "failure_limit" => Int(failure_limit), "converged" => false,
        "typed_acceptance" => "best", "packing_window_limit" => Int(packing_window), "packing_window_stride" => max(1, packing_window ÷ 2),
        "joint_window_limit" => Int(chainlet_size), "joint_max_flips" => 2,
        "escape_strength_schedule" => "min(3, consecutive_failed_escapes)")
    tour = initializer == "lkh" ? lkh_tour(P, seed, lkh_binary; timeout=nothing) : nearest_tour(P)
    seeds = Solution[]
    initial = initialize(P, tour; stats=stats, candidate_sink=seeds)
    best, best_value = initial, evaluate(P, initial).objective
    initial_value = best_value
    best_time = clock() - started
    trace = [(best_time, best_value)]
    cache = OrderedDict{Any,Any}()
    elite = Solution[]
    visited = Set{Any}()
    joint_checked = Set{Any}()
    memory = DescentMemory(P; chainlet_size=chainlet_size, packing_window=packing_window)
    rng = PCG64(seed)

    function record(s)
        score = evaluate(P, s).objective
        if score > best_value + EPS
            best, best_value = s, score
            best_time = clock() - started
            push!(trace, (best_time, best_value))
        end
        score
    end
    function add_elite(s)
        key = signature(s)
        any(signature(v) == key for v in elite) && return
        push!(elite, s)
        sort!(elite; by=v -> -evaluate(P, v).objective, alg=MergeSort)
        if length(elite) > 8
            chosen, pool = elite[1:4], elite[5:end]
            function distance(a, b)
                ta, da = sequences(a)
                tb, db = sequences(b)
                ea = Set(zip((0, ta...), (ta..., P.sink)))
                eb = Set(zip((0, tb...), (tb..., P.sink)))
                length(symdiff(ea, eb)) + length(symdiff(Set(da), Set(db))) + sum(x != y for (x, y) in zip(a.z, b.z))
            end
            while length(chosen) < 8
                scores = [minimum(distance(item, v) for v in chosen) for item in pool]
                push!(chosen, popat!(pool, argmax(scores)))
            end
            empty!(elite)
            append!(elite, chosen)
        end
    end
    function local_search(s, phase, strength=0)
        incoming = evaluate(P, s).objective
        hits = get(stats, "descent_cache_hits", 0)
        result = descend(P, s, stats, cache, record; memory=memory)
        score = record(result)
        unique = !(signature(result) in visited)
        push!(visited, signature(result))
        add_elite(result)
        push!(get!(stats, "basin_log", Any[]), Dict(
            "phase" => phase, "strength" => strength, "start_objective" => incoming,
            "objective" => score, "incumbent" => best_value, "unique" => unique,
            "cached" => get(stats, "descent_cache_hits", 0) > hits, "seconds" => clock() - started))
        result
    end
    function polish(phase)
        before = best_value
        started_polish = clock()
        result = joint_polish(P, best, stats, cache, memory, record)
        record(result)
        add_elite(result)
        push!(joint_checked, signature(result))
        push!(get!(stats, "joint_log", Any[]), Dict(
            "phase" => phase, "before" => before, "objective" => best_value, "gain" => best_value - before,
            "seconds" => clock() - started_polish, "elapsed" => clock() - started))
        result
    end

    graph = precompute(P, 20)
    baseline = initial
    while true
        before = evaluate(P, baseline).objective
        baseline = micro_optimize(P, baseline, nothing, stats; cache=cache)
        baseline = macro_optimize(P, baseline, graph.candidates, nothing, stats)
        record(baseline) <= before + EPS && break
    end
    stats["initial_routing_floor"] = evaluate(P, baseline).objective
    current = local_search(baseline, "baseline")
    seen = Set{Any}([signature(baseline)])
    for s in seeds
        signature(s) in seen && continue
        current = local_search(s, "initialization")
        push!(seen, signature(s))
    end
    current = polish("initialization")
    log && _log_row(0, 0, "-", best_value - log_offset, clock() - started, false)

    failed = kicks = 0
    while failed < failure_limit && clock() - started < time_limit
        old_best = best_value
        strength = min(3, failed)
        source = kicks % 4 == 0 ? best : kicks % 4 == 1 ? current : elite[_randint(rng, length(elite))+1]
        if kicks % 3 == 0 && strength < 2
            proposal = perturb(P, source, nothing, rng, (kicks ÷ 3) % 3, nothing)
            signature(proposal) == signature(source) && (proposal = strong_restart(P, source, rng, 0.1 + 0.1 * strength; stats=stats))
        else
            proposal = strong_restart(P, source, rng, 0.1 + 0.1 * strength; stats=stats)
        end
        current = local_search(proposal, "shake", strength)
        kicks += 1
        best_value > old_best + EPS && (current = polish("new_incumbent"))
        failed = best_value > old_best + EPS ? 0 : failed + 1
        stats["basin_log"][end]["incumbent"] = best_value
        progress !== nothing && progress(stats["basin_log"][end])
        log && (failed == 0 || kicks % 16 == 0) && _log_row(kicks, failed, strength, best_value - log_offset, clock() - started, failed == 0)
    end

    (signature(best) in joint_checked && haskey(memory.joint_fixed, joint_key(best))) ||
        error("CCS stopped without its incumbent's joint certificate")
    endpoint = get(memory.endpoints, memory_key(best, true, true), nothing)
    (endpoint !== nothing && evaluate(P, endpoint).objective <= best_value + EPS) ||
        error("CCS stopped without its incumbent's descent certificate")
    merge!(stats, Dict("converged" => failed >= failure_limit, "final_descent_gain" => 0.0, "perturbations" => kicks,
        "failed_escapes" => failed, "unique_basins" => length(visited),
        "termination_reason" => failed >= failure_limit ? "failed_escapes_at_ccs_fixed_point" : "time_limit",
        "joint_intensification" => true))
    final = evaluate(P, best)
    log && _log_end(final, kicks, clock() - started, stats["termination_reason"], log_offset)
    Result(best, final.objective, initial_value, final.time, final.profit, clock() - started,
        setup_seconds, best_time, get(stats, "descent_passes", 0), initializer, Int(seed), stats, trace)
end
