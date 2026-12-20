include("initialization_kernels.jl")

function split(P, tour, z)
    tour, z = Tuple(tour), Tuple(z)
    evaluate(P, Solution(tour[2:end-1], (), z))
    !isempty(tour) && tour[1] == 0 && tour[end] == P.sink || throw(ArgumentError("Giant tour must have source and sink endpoints"))
    duration, parent, target = _split_kernel(Int[tour...], Int[z...], P.dist, P.weights, P.W, P.v_max, P.v_min, P.v_D, P.ED, P.WD)
    sorties = NTuple{3,Int}[]
    removed = Set{Int}()
    j = length(tour) - 1
    while j != 0
        i, k = parent[j+1], target[j+1]
        if k >= 0
            push!(sorties, (tour[i+1], tour[k+1], tour[j+1]))
            push!(removed, tour[k+1])
        end
        j = i
    end
    solution = Solution(Tuple(n for n in tour[2:end-1] if !(n in removed)), reverse(sorties), z)
    isclose(evaluate(P, solution).time, duration) || error("Split DP reconstruction disagrees with exact prefixes")
    solution
end

symmetric(P) = all(isclose(P.dist[i, j], P.dist[j, i]; rtol=1e-5) for i in axes(P.dist, 1), j in axes(P.dist, 2))

function nearest_tour(P)
    remaining = Set(1:P.n)
    route = [0]
    while !isempty(remaining)
        node = first(sort(collect(remaining); by=j -> (dist(P, route[end], j), j)))
        delete!(remaining, node)
        push!(route, node)
    end
    push!(route, P.sink)
    is_symmetric = symmetric(P)
    improved = true
    while improved
        improved = false
        for i in 1:length(route)-3
            for j in i+1:length(route)-2
                before = dist(P, route[i], route[i+1]) + dist(P, route[j+1], route[j+2])
                after = dist(P, route[i], route[j+1]) + dist(P, route[i+1], route[j+2])
                if !is_symmetric
                    before += sum(dist(P, route[k+1], route[k+2]) for k in i:j-1)
                    after += sum(dist(P, route[k+2], route[k+1]) for k in i:j-1)
                end
                if after < before - 1e-9
                    reverse!(route, i + 1, j + 1)
                    improved = true
                    break
                end
            end
        end
    end
    Tuple(route)
end

function _find_lkh()
    something(get(ENV, "CCS_LKH_BINARY", nothing), Sys.which("LKH"), Some(nothing))
end

function _lkh_binary(binary)
    found = something(binary, _find_lkh(), Some(nothing))
    found !== nothing && isfile(found) ||
        throw(ArgumentError("LKH not found: pass lkh_binary=, set CCS_LKH_BINARY, add LKH to the path, or use initializer=\"nn\""))
    realpath(found)
end

function lkh_tour(P, seed=0, binary=nothing; timeout=30.0)
    P.n < 2 && return (0, Tuple(1:P.n)..., P.sink)
    binary = _lkh_binary(binary)
    metadata = joinpath(dirname(binary), "provenance.csv")
    if isfile(metadata)
        expected = String(first(CSV.File(metadata)).binary_sha256)
        isempty(expected) || bytes2hex(sha256(read(binary))) == expected ||
            throw(ArgumentError("LKH binary checksum does not match its provenance"))
    end
    symmetric(P) || throw(ArgumentError("LKH initialization requires symmetric distances"))
    matrix = round.(Int, P.dist[1:end-1, 1:end-1] .* 1000)
    maximum(matrix; init=0) * 200 <= typemax(Int32) || throw(ArgumentError("LKH scaled costs exceed safe integer range"))
    tour = mktempdir(; prefix="ccs_lkh_") do folder
        rows = join((join(matrix[i, :], " ") for i in axes(matrix, 1)), "\n")
        write(joinpath(folder, "problem.tsp"), "NAME: ccs\nTYPE: TSP\nDIMENSION: $(P.n + 1)\nEDGE_WEIGHT_TYPE: EXPLICIT\n" *
            "EDGE_WEIGHT_FORMAT: FULL_MATRIX\nEDGE_WEIGHT_SECTION\n$rows\nEOF\n")
        write(joinpath(folder, "solve.par"), "PROBLEM_FILE = problem.tsp\nTOUR_FILE = result.tour\nRUNS = 1\n" *
            "MAX_TRIALS = $(P.n + 1)\nSEED = $(seed + 1)\nTRACE_LEVEL = 0\n")
        output = IOBuffer()
        process = run(pipeline(Cmd(Cmd([binary, "solve.par"]); dir=folder); stdout=output, stderr=output); wait=false)
        if timeout === nothing
            wait(process)
        else
            finish = clock() + timeout
            while process_running(process) && clock() < finish
                sleep(0.01)
            end
            if process_running(process)
                kill(process)
                wait(process)
                error("LKH timed out")
            end
        end
        success(process) || error("LKH failed: " * String(take!(output)))
        tokens = Base.split(Base.split(read(joinpath(folder, "result.tour"), String), "TOUR_SECTION"; limit=2)[2])
        [parse(Int, t) - 1 for t in tokens[1:findfirst(==("-1"), tokens)-1]]
    end
    length(tour) == P.n + 1 && Set(tour) == Set(0:P.n) || throw(ArgumentError("LKH returned an invalid tour"))
    start = findfirst(==(0), tour)
    Tuple(vcat(tour[start:end], tour[1:start-1], P.sink))
end

function pack_iterative(P, solution, alpha=1.0, deadline=Inf)
    route = solution.route
    pos = _pickup_positions(solution)
    remaining = zeros(length(route))
    for i in length(route)-1:-1:1
        remaining[i] = remaining[i+1] + dist(P, route[i], route[i+1])
    end
    order = sort(collect(1:P.n); by=i -> (-P.profits[i+1] / max(1e-12, P.weights[i+1] * remaining[pos[i]+1])^alpha, i))
    current = Solution(solution.truck, solution.sorties, ntuple(_ -> 0, P.n + 2))
    ev = evaluate(P, current)
    for node in order
        clock() >= deadline && break
        z = collect(current.z)
        z[node+1] = 1
        candidate = Solution(current.truck, current.sorties, z)
        trial = try_evaluate(P, candidate, ev, pos[node])
        trial !== nothing && trial.objective > ev.objective + 1e-9 && ((current, ev) = (candidate, trial))
    end
    current
end

function initialize(P, tour, deadline=Inf; passes=3, include_unloaded_seed=true, stats=nothing, candidate_sink=nothing)
    best = Solution(tour[2:end-1], (), ntuple(_ -> 0, P.n + 2))
    best_value = evaluate(P, best).objective
    started = clock()
    stats !== nothing && (stats["initialization_candidates"] = Any[])
    function consider(candidate, kind, orientation)
        score = evaluate(P, candidate)
        candidate_sink !== nothing && push!(candidate_sink, candidate)
        stats !== nothing && push!(stats["initialization_candidates"], Dict("kind" => kind, "orientation" => orientation,
            "objective" => score.objective, "profit" => score.profit, "seconds" => clock() - started))
        score.objective > best_value + 1e-9 && ((best, best_value) = (candidate, score.objective))
    end
    orientations = (Tuple(tour), (0, reverse(tour[2:end-1])..., P.sink))
    clock() >= deadline && return best
    if include_unloaded_seed
        proxy = replace_problem(P; weights=zeros(P.n + 2), profits=zeros(P.n + 2), v_min=P.v_max, R=1.0)
        no_items = ntuple(_ -> 0, P.n + 2)
        for (orientation, oriented) in enumerate(orientations)
            unloaded = split(proxy, oriented, no_items)
            consider(post_pack(P, unloaded, Inf), "unloaded_split_post_pack", orientation - 1)
            seed_stats = Dict{String,Any}("chainlet_calls" => 0, "chainlet_moves" => 0, "routing_converged" => false)
            vanilla = optimize_routing(proxy, unloaded, Inf, seed_stats)
            consider(post_pack(P, vanilla, Inf), "vanilla_icp_post_pack", orientation - 1)
            _count(stats, "seed_chainlet_calls", seed_stats["chainlet_calls"])
        end
        stats !== nothing && (stats["route_first_floor"] = best_value)
        neutral(P) && return best
    end
    for (orientation, oriented) in enumerate(orientations)
        current = Solution(oriented[2:end-1], (), ntuple(_ -> 0, P.n + 2))
        for iteration in 0:passes-1
            clock() >= deadline && return best
            current = pack_iterative(P, current, (1.0, 0.5, 2.0)[iteration%3+1], deadline)
            current = split(P, oriented, current.z)
            consider(current, "load_aware_pass_$(iteration + 1)", orientation - 1)
        end
    end
    best
end
