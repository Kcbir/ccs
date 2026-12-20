struct ReadOnlyArray{T,N} <: AbstractArray{T,N}
    data::Array{T,N}
end
Base.size(a::ReadOnlyArray) = size(a.data)
Base.IndexStyle(::Type{<:ReadOnlyArray}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(a::ReadOnlyArray, indices...) = getindex(a.data, indices...)
Base.setindex!(a::ReadOnlyArray, args...) = throw(ArgumentError("Problem arrays are read-only"))
Base.copy(a::ReadOnlyArray) = copy(a.data)

struct Problem
    n::Int
    coords::ReadOnlyArray{Float64,2}
    dist::ReadOnlyArray{Float64,2}
    profits::ReadOnlyArray{Float64,1}
    weights::ReadOnlyArray{Float64,1}
    W::Float64
    v_max::Float64
    v_min::Float64
    v_D::Float64
    R::Float64
    ED::Float64
    WD::Float64
    function Problem(n, coords, dist, profits, weights, W, v_max, v_min, v_D, R, ED=Inf, WD=nothing)
        n isa Integer || throw(ArgumentError("Node count must be an integer"))
        xy, ds, ps, ws = Matrix{Float64}(coords), Matrix{Float64}(dist), Vector{Float64}(profits), Vector{Float64}(weights)
        all(a -> all(isfinite, a), (xy, ds, ps, ws)) || throw(ArgumentError("Problem arrays must be finite"))
        count = n + 2
        n >= 0 && size(ds) == (count, count) && size(xy) == (count, 2) || throw(ArgumentError("Invalid node count or distance/coordinate shape"))
        length(ws) == count && length(ps) == count || throw(ArgumentError("Invalid item array shape"))
        all(>=(0), ws) && all(>=(0), ds) || throw(ArgumentError("Weights and distances must be nonnegative"))
        all(iszero, (ws[1], ws[end], ps[1], ps[end])) || throw(ArgumentError("Depot weights and profits must be zero"))
        all(isfinite, (W, v_min, v_max, v_D, R)) || throw(ArgumentError("Capacity, speeds, and rent must be finite"))
        W > 0 && 0 < v_min <= v_max && v_D >= 0 && R >= 0 || throw(ArgumentError("Invalid capacity, speeds, or rental rate"))
        ed = ED === nothing ? Inf : Float64(ED)
        wd = WD === nothing ? maximum(ws) : Float64(WD)
        !isnan(ed) && ed >= 0 && !isnan(wd) && wd >= 0 || throw(ArgumentError("Endurance and drone capacity must be nonnegative"))
        new(n, ReadOnlyArray(xy), ReadOnlyArray(ds), ReadOnlyArray(ps), ReadOnlyArray(ws), W, v_max, v_min, v_D, R, ed, wd)
    end
end
Base.getproperty(P::Problem, s::Symbol) = s === :sink ? getfield(P, :n) + 1 : getfield(P, s)

function from_instance(inst, drone_capacity=nothing)
    ED = hasproperty(inst, :ED) ? inst.ED : nothing
    WD = drone_capacity !== nothing ? drone_capacity : hasproperty(inst, :WD) ? inst.WD : nothing
    Problem(inst.n, inst.coords, inst.dist, inst.profits, inst.weights, inst.W, inst.v_max, inst.v_min, inst.v_D, inst.R, ED, WD)
end

function replace_problem(P; n=P.n, coords=P.coords, dist=P.dist, profits=P.profits, weights=P.weights,
                         W=P.W, v_max=P.v_max, v_min=P.v_min, v_D=P.v_D, R=P.R, ED=P.ED, WD=P.WD)
    Problem(n, coords, dist, profits, weights, W, v_max, v_min, v_D, R, ED, WD)
end

struct Solution
    truck::Tuple
    sorties::Tuple
    z::Tuple
    Solution(truck, sorties, z) = new(Tuple(truck), Tuple(Tuple(s) for s in sorties), Tuple(z))
end
Base.getproperty(s::Solution, k::Symbol) =
    k === :route ? (0, getfield(s, :truck)..., length(getfield(s, :z)) - 1) : getfield(s, k)

struct Ring
    truck::Tuple
    target::Int
    function Ring(truck, target=-1)
        length(truck) >= 2 || throw(ArgumentError("A ring needs two distinct route positions"))
        new(Tuple(truck), target)
    end
end
function Base.getproperty(r::Ring, k::Symbol)
    k === :start && return getfield(r, :truck)[1]
    k === :end && return getfield(r, :truck)[end]
    k === :customers && return (getfield(r, :truck)[2:end-1]..., (getfield(r, :target) >= 0 ? (getfield(r, :target),) : ())...)
    getfield(r, k)
end

struct Evaluation
    objective::Float64
    time::Float64
    profit::Float64
    W_dep::Vector{Float64}
    tau_arr::Vector{Float64}
    tau_dep::Vector{Float64}
    sortie_launch_at::Vector{Int}
    sortie_land_at::Vector{Int}
    solution::Solution
    problem::Problem
end

include("model_kernels.jl")

function evaluate(P, solution, previous=nothing, start=0)
    length(solution.z) == P.n + 2 && all(in((0, 1)), solution.z) || throw(ArgumentError("Packing vector must contain n+2 binary entries"))
    iszero(solution.z[1]) && iszero(solution.z[end]) || throw(ArgumentError("Depot packing bits must be zero"))
    all(s -> length(s) == 3, solution.sorties) || throw(ArgumentError("Each sortie must have three nodes"))
    all(node isa Integer for s in solution.sorties for node in s) || throw(ArgumentError("Sortie node IDs must be integers"))
    !isempty(solution.sorties) && P.v_D == 0 && throw(ArgumentError("Drone is disabled at zero speed"))
    served = (solution.truck..., (s[2] for s in solution.sorties)...)
    all(node -> node isa Integer, served) || throw(ArgumentError("Node IDs must be integers"))
    length(served) == P.n && Set(served) == Set(1:P.n) || throw(ArgumentError("Truck and drone must partition all customers exactly once"))
    z = Int[solution.z...]
    dotsum(P.weights, z) <= P.W + EPS || throw(ArgumentError("Truck capacity exceeded"))

    route = Int[solution.route...]
    pos = Dict(node => p - 1 for (p, node) in enumerate(route))
    launch = fill(-1, length(route))
    land = copy(launch)
    landing_launch = copy(launch)
    intervals = NTuple{3,Int}[]
    for (l, k, j) in solution.sorties
        haskey(pos, l) && haskey(pos, j) || throw(ArgumentError("Sortie anchors must be on the truck route"))
        a, b = pos[l], pos[j]
        a < b || throw(ArgumentError("Sortie must launch strictly before landing"))
        dist(P, l, k) + dist(P, k, j) <= P.ED + EPS || throw(ArgumentError("Drone endurance exceeded"))
        pickup(P, z, k) <= P.WD + EPS || throw(ArgumentError("Drone payload capacity exceeded"))
        push!(intervals, (a, b, k))
    end
    airborne_until = 0
    for (a, b, k) in sort(intervals)
        a >= airborne_until || throw(ArgumentError("Strictly overlapping airborne intervals"))
        airborne_until = b
        launch[a+1], land[b+1], landing_launch[b+1] = k, k, a
    end

    W_dep, tau_arr, tau_dep = zeros(length(route)), zeros(length(route)), zeros(length(route))
    start = clamp(Int(start), 0, length(route) - 1)
    if previous !== nothing && start != 0
        old = previous.solution
        if previous.problem !== P || old.truck != solution.truck || old.sorties != solution.sorties
            start = 0
        else
            pickup_pos = copy(pos)
            for (_, b, k) in intervals
                pickup_pos[k] = b
            end
            any(old.z[i+1] != z[i+1] && pickup_pos[i] < start for i in 1:P.n) && (start = 0)
        end
        if start != 0
            W_dep[1:start] = previous.W_dep[1:start]
            tau_dep[1:start] = previous.tau_dep[1:start]
            tau_arr[1:start+1] = previous.tau_arr[1:start+1]
        end
    else
        start = 0
    end
    _prefix_kernel(route, z, P.dist, P.weights, P.v_max, speed_slope(P), P.v_D, land, landing_launch, W_dep, tau_arr, tau_dep, start)
    profit = Float64(dotsum(P.profits, z))
    Evaluation(profit - P.R * tau_dep[end], tau_dep[end], profit, W_dep, tau_arr, tau_dep, launch, land, solution, P)
end

function try_evaluate(P, solution, previous=nothing, start=0)
    try
        evaluate(P, solution, previous, start)
    catch e
        e isa ArgumentError || rethrow()
        nothing
    end
end

function rings_from_solution(P, solution)
    evaluate(P, solution)
    route = solution.route
    pos = Dict(node => p - 1 for (p, node) in enumerate(route))
    outgoing = Dict(l => (k, j) for (l, k, j) in solution.sorties)
    rings = Ring[]
    i = 0
    while i < length(route) - 1
        if haskey(outgoing, route[i+1])
            k, endpoint = outgoing[route[i+1]]
            j = pos[endpoint]
            push!(rings, Ring(route[i+1:j+1], k))
        else
            j = i + 1
            push!(rings, Ring(route[i+1:j+1]))
        end
        i = j
    end
    rings
end

function solution_from_rings(rings, z)
    route = Int[]
    sorties = NTuple{3,Int}[]
    for ring in rings
        isempty(route) || route[end] == ring.start || throw(ArgumentError("Rings must share consecutive synchronization boundaries"))
        append!(route, isempty(route) ? ring.truck : ring.truck[2:end])
        ring.target >= 0 && push!(sorties, (ring.start, ring.target, ring.end))
    end
    !isempty(route) && route[1] == 0 && route[end] == length(z) - 1 || throw(ArgumentError("Rings must run from source to sink"))
    Solution(route[2:end-1], sorties, z)
end
