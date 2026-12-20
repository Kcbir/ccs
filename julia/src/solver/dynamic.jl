include("dynamic_kernels.jl")

function _packing(P, z)
    z = Tuple(z)
    length(z) == P.n + 2 && all(in((0, 1)), z) || throw(ArgumentError("Packing must contain one binary entry per node"))
    iszero(z[1]) && iszero(z[end]) || throw(ArgumentError("Depot packing entries must be zero"))
    Tuple(Int(bit) for bit in z)
end

function solve_chainlet(P, start, endpoint, customers, z, entering_load; max_sorties=2, max_customers=8)
    customers = Tuple(customers)
    all(node -> node isa Integer, (customers..., start, endpoint)) || throw(ArgumentError("Chainlet node IDs must be integers"))
    customers = Tuple(Int(node) for node in customers)
    z = _packing(P, z)
    max_customers == 8 || throw(ArgumentError("CCS chainlets support at most eight interior customers"))
    length(customers) <= max_customers || throw(ArgumentError("Too many interior customers"))
    max_sorties isa Integer && 0 <= max_sorties <= max_customers ÷ 2 || throw(ArgumentError("max_sorties exceeds the supported chainlet limit"))
    (start != endpoint && 0 <= start <= P.sink && 0 <= endpoint <= P.sink && !(start in customers) && !(endpoint in customers) &&
        allunique(customers) && all(node -> 1 <= node <= P.n, customers)) ||
        throw(ArgumentError("Chainlet boundaries and interior customers must be distinct valid nodes"))
    isfinite(entering_load) && entering_load >= 0 || throw(ArgumentError("Entering load must be finite and nonnegative"))
    pickups = Float64[pickup(P, z, node) for node in customers]
    entering_load + sum(pickups) + pickup(P, z, endpoint) > P.W + EPS && return nothing
    nodes = (customers..., start, endpoint)
    indices = collect(nodes) .+ 1
    optimum, paths, lengths, targets, count = _chainlet_kernel(P.dist[indices, indices], pickups, Float64(entering_load),
        P.v_max, speed_slope(P), P.v_D, P.ED, P.WD, Int(max_sorties))
    isfinite(optimum) || return nothing
    [Ring(Tuple(nodes[paths[r, i]+1] for i in 1:lengths[r]), targets[r] < 0 ? -1 : nodes[targets[r]+1]) for r in count:-1:1]
end

function schedule_ordered(P, truck, targets, z)
    truck, targets = Tuple(truck), Tuple(targets)
    z = _packing(P, z)
    all(node -> node isa Integer, (truck..., targets...)) || throw(ArgumentError("Truck and target node IDs must be integers"))
    (allunique(truck) && allunique(targets) && isdisjoint(truck, targets) && union(Set(truck), Set(targets)) == Set(1:P.n)) ||
        throw(ArgumentError("Truck and ordered targets must partition all customers"))
    (length(targets) > length(truck) + 1 || (!isempty(targets) && P.v_D <= 0)) && return nothing
    pickups = P.weights .* Float64[z...]
    sum(pickups) > P.W + EPS && return nothing
    route = Int[0, truck..., P.sink]
    optimum, parent_position, parent_count = _ordered_kernel(P.dist, route, Int[targets...], pickups,
        P.v_max, speed_slope(P), P.v_D, P.ED, P.WD)
    isfinite(optimum) || return nothing
    sorties = NTuple{3,Int}[]
    served, position = length(targets), length(route) - 1
    while position != 0
        launch = parent_position[served+1, position+1]
        previous = parent_count[served+1, position+1]
        previous != served && push!(sorties, (route[launch+1], targets[previous+1], route[position+1]))
        position, served = launch, previous
    end
    result = Solution(truck, reverse(sorties), z)
    verified = try_evaluate(P, result)
    verified === nothing && return nothing
    isapprox(verified.time, optimum; rtol=1e-9, atol=1e-8) || error("Ordered scheduling DP disagrees with exact prefix evaluation")
    result
end
