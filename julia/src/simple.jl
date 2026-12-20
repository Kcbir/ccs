const X_NAMES = ("x", "lon", "lng", "long", "longitude")
const Y_NAMES = ("y", "lat", "latitude")
const GEOGRAPHIC = ("lat", "latitude")
const PROFIT_NAMES = ("profit", "profits", "value")
const WEIGHT_NAMES = ("weight", "weights")

struct Plan
    kind::Symbol
    route::Vector{Int}
    flights::Vector{NTuple{3,Int}}
    items::Vector{Int}
    objective::Float64
    time::Float64
    profit::Float64
    seconds::Float64
    result::Result
    problem::Problem
end

function Base.show(io::IO, plan::Plan)
    name = Dict(:tsp => "TSP", :tsp_d => "TSP-D", :ttp => "TTP", :ttp_d => "TTP-D")[plan.kind]
    print(io, "$name plan: time $(round(plan.time; digits=2)), profit $(round(plan.profit; digits=2)), ",
          "$(length(plan.flights)) drone flights, $(length(plan.items)) items, solved in $(round(plan.seconds; digits=1))s")
end

default_budget(n) = n <= 75 ? 64 : 8

function default_rent(distances, profits)
    tour = CCS64.nearest_length(distances)
    tour > 0 ? 0.5 * sum(profits) / tour : 1.0
end

function great_circle_km(points)
    λ, φ = deg2rad.(points[:, 1]), deg2rad.(points[:, 2])
    haversine(i, j) = sin((φ[i] - φ[j]) / 2)^2 + cos(φ[i]) * cos(φ[j]) * sin((λ[i] - λ[j]) / 2)^2
    [2 * 6371.0 * asin(min(1.0, sqrt(haversine(i, j)))) for i in eachindex(φ), j in eachindex(φ)]
end

function _from_matrix(matrix)
    size(matrix, 2) in (2, 4) || throw(ArgumentError("Give two columns (x, y) or four (x, y, profit, weight)"))
    wide = size(matrix, 2) == 4
    (; points=Float64.(matrix[:, 1:2]), profits=wide ? matrix[:, 3] : nothing, weights=wide ? matrix[:, 4] : nothing, distances=nothing)
end

function _from_table(table)
    columns = Tables.columns(table)
    names = collect(string.(Tables.columnnames(columns)))
    find(options) = findfirst(name -> lowercase(strip(name)) in options, names)
    column(i) = i === nothing ? nothing : Float64.(Tables.getcolumn(columns, Symbol(names[i])))
    x, y = find(X_NAMES), find(Y_NAMES)
    (x === nothing || y === nothing) && return _from_matrix(reduce(hcat, column.(eachindex(names))))
    points = hcat(column(x), column(y))
    geographic = lowercase(strip(names[y])) in GEOGRAPHIC
    (; points, profits=column(find(PROFIT_NAMES)), weights=column(find(WEIGHT_NAMES)), distances=geographic ? great_circle_km(points) : nothing)
end

_is_agatz(path) = startswith(lstrip(read(path, String)), r"/\*|#MAXFLY")
_has_items(path) = occursin(r"ITEMS[ _]SECTION", read(path, String))

read_nodes(nodes::AbstractMatrix) = _from_matrix(nodes)
read_nodes(nodes::AbstractVector) = _from_matrix([point[k] for point in nodes, k in eachindex(first(nodes))])
read_nodes(nodes) = _from_table(nodes)
function read_nodes(path::AbstractString)
    if endswith(lowercase(path), ".csv")
        return _from_table(CSV.File(path; header=occursin(r"[A-Za-z]", first(eachline(path))) ? 1 : false))
    end
    P = _is_agatz(path) ? load_agatz(path) : load_tsp(path)
    (; points=P.coords[1:end-1, :], profits=nothing, weights=nothing, distances=_is_agatz(path) ? nothing : P.dist[1:end-1, 1:end-1])
end

function _customers(values, n, name)
    length(values) == n + 1 && return Float64.(collect(values))[2:end]
    length(values) == n && return Float64.(collect(values))
    throw(ArgumentError("$name must have one entry per customer"))
end

function instance(kind, nodes, profits=nothing, weights=nothing; capacity=nothing, E=nothing, drone_speed=nothing, rent=nothing)
    if nodes isa AbstractString && profits === nothing && !endswith(lowercase(nodes), ".csv")
        kind === :tspd && _is_agatz(nodes) && return load_tsp_d(nodes; endurance=E)
        if _has_items(nodes)
            kind === :ttp && return load_ttp(nodes)
            kind === :ttpd && return load_ttp_d(nodes; drone_speed_factor=something(drone_speed, 2.0), endurance=E)
        end
    end
    data = read_nodes(nodes)
    points, distances = data.points, data.distances
    n = size(points, 1) - 1
    kind === :tsp && return tsp_problem(points; distances)
    speed, endurance = something(drone_speed, 2.0), something(E, Inf)
    kind === :tspd && return tspd_problem(points; drone_speed=speed, endurance, distances)
    given_profits, given_weights = something(profits, data.profits, Some(nothing)), something(weights, data.weights, Some(nothing))
    (given_profits === nothing || given_weights === nothing) && throw(ArgumentError("This problem needs profits and weights"))
    p, w = _customers(given_profits, n, "Profits"), _customers(given_weights, n, "Weights")
    capacity = something(capacity, sum(w) / 2)
    rate = something(rent, default_rent(something(distances, CCS64._closed(points, nothing)[2][1:end-1, 1:end-1]), p))
    kind === :ttp && return ttp_problem(points; profits=p, weights=w, capacity, rent=rate, distances)
    ttpd_problem(points; profits=p, weights=w, capacity, rent=rate, drone_speed=speed, endurance, distances)
end

function default_initializer(P)
    usable = CCS64._find_lkh() !== nothing && CCS64.symmetric(P) &&
             maximum(round.(Int, P.dist .* 1000); init=0) * 200 <= typemax(Int32)
    usable ? "lkh" : "nn"
end

function _plan(kind, nodes, profits=nothing, weights=nothing; capacity=nothing, E=nothing, drone_speed=nothing, rent=nothing,
               B=nothing, seed=0, time_limit=Inf, log=false, chainlet_size=8, packing_window=12, must_collect=())
    P = instance(kind, nodes, profits, weights; capacity, E, drone_speed, rent)
    r = solve(P; B=something(B, default_budget(P.n)), seed, time_limit, log, chainlet_size, packing_window, must_collect,
              initializer=default_initializer(P), compile_kernels=false)
    depot(node) = node == P.sink ? 0 : node
    Plan(variant(P), depot.(collect(r.solution.route)), [(a, k, depot(b)) for (a, k, b) in r.solution.sorties],
         [node for node in 1:P.n if r.solution.z[node+1] == 1], r.objective, r.time, r.profit, r.seconds, r, P)
end

function problem_kind(nodes, given_items=false, drone=nothing, given_drone_options=false)
    file = nodes isa AbstractString && !endswith(lowercase(nodes), ".csv")
    items = given_items || (file ? _has_items(nodes) : read_nodes(nodes).profits !== nothing)
    implied = given_drone_options || (file && (_is_agatz(nodes) || occursin("DRONE ENDURANCE", read(nodes, String))))
    flying = something(drone, implied)
    flying ? (items ? :ttpd : :tspd) : (items ? :ttp : :tsp)
end

function ccs(nodes, profits=nothing, weights=nothing; drone=nothing, E=nothing, drone_speed=nothing, options...)
    kind = problem_kind(nodes, profits !== nothing || weights !== nothing, drone, E !== nothing || drone_speed !== nothing)
    _plan(kind, nodes, profits, weights; E, drone_speed, options...)
end

tsp(nodes; options...) = _plan(:tsp, nodes; options...)

tspd(nodes; options...) = _plan(:tspd, nodes; options...)

ttp(nodes, profits=nothing, weights=nothing; options...) = _plan(:ttp, nodes, profits, weights; options...)

ttpd(nodes, profits=nothing, weights=nothing; options...) = _plan(:ttpd, nodes, profits, weights; options...)
