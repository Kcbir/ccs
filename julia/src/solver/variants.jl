has_drone(P) = P.v_D > 0
has_items(P) = !neutral(P)

variant(P) = has_drone(P) ? (has_items(P) ? :ttp_d : :tsp_d) : (has_items(P) ? :ttp : :tsp)

function operators(P)
    drone, items = has_drone(P), has_items(P)
    (; load_aware_seeds=items,
       typed_truck=true, typed_drone=drone, typed_packing=items,
       micro=drone,
       routes=true, relocation=drone, scheduling=drone, coordinated_flips=items, packing_exchanges=items,
       adaptive=true, packing=items, joint=items,
       spatial_ruin=true, double_bridge=true, heavy_shift=items || drone,
       strong_restart=drone, route_restart=!drone)
end

function nearest_length(distances)
    left = collect(2:size(distances, 1))
    at, total = 1, 0.0
    while !isempty(left)
        index = argmin([distances[at, node] for node in left])
        total += distances[at, left[index]]
        at = popat!(left, index)
    end
    total + distances[at, 1]
end

function _closed(points, distances)
    xy = Matrix{Float64}(points)
    size(xy, 1) >= 1 && size(xy, 2) == 2 || throw(ArgumentError("Points must be an (n + 1) × 2 matrix with the depot first"))
    closed = [axes(xy, 1); 1]
    distances === nothing && return xy[closed, :], [sqrt((xy[i, 1] - xy[j, 1])^2 + (xy[i, 2] - xy[j, 2])^2) for i in closed, j in closed]
    size(distances) == (size(xy, 1), size(xy, 1)) || throw(ArgumentError("Distances must have one row and column per point"))
    xy[closed, :], Matrix{Float64}(distances)[closed, closed]
end

function _per_node(values, n, name)
    length(values) == n || throw(ArgumentError("$name must have one entry per customer"))
    Float64[0.0; values; 0.0]
end

function _positive_drone(speed)
    speed > 0 || throw(ArgumentError("A drone problem needs a positive drone speed"))
    Float64(speed)
end

function tsp_problem(points; speed=1.0, distances=nothing)
    coords, d = _closed(points, distances)
    n = size(coords, 1) - 2
    Problem(n, coords, d, zeros(n + 2), zeros(n + 2), 1.0, speed, speed, 0.0, 1.0, Inf, 0.0)
end

function tspd_problem(points; truck_speed=1.0, drone_speed=2.0, endurance=Inf, distances=nothing)
    coords, d = _closed(points, distances)
    n = size(coords, 1) - 2
    Problem(n, coords, d, zeros(n + 2), zeros(n + 2), 1.0, truck_speed, truck_speed, _positive_drone(drone_speed), 1.0, endurance, 0.0)
end

function ttp_problem(points; profits, weights, capacity, max_speed=1.0, min_speed=0.1, rent=1.0, distances=nothing)
    coords, d = _closed(points, distances)
    n = size(coords, 1) - 2
    Problem(n, coords, d, _per_node(profits, n, "Profits"), _per_node(weights, n, "Weights"), capacity, max_speed, min_speed, 0.0, rent, Inf, nothing)
end

function ttpd_problem(points; profits, weights, capacity, max_speed=1.0, min_speed=0.1, drone_speed=2.0,
               rent=1.0, endurance=Inf, drone_capacity=nothing, distances=nothing)
    coords, d = _closed(points, distances)
    n = size(coords, 1) - 2
    Problem(n, coords, d, _per_node(profits, n, "Profits"), _per_node(weights, n, "Weights"), capacity, max_speed, min_speed,
            _positive_drone(drone_speed), rent, endurance, drone_capacity)
end

function load_tsp(path; speed=1.0)
    edge_type = "EUC_2D"
    coords = Dict{Int,Tuple{Float64,Float64}}()
    in_coords = false
    for raw in eachline(path)
        line = strip(raw)
        if startswith(line, "NODE_COORD_SECTION")
            in_coords = true
        elseif isempty(line) || line == "EOF" || startswith(line, "ITEMS")
            in_coords = false
        elseif in_coords
            node, x, y = Base.split(line)
            coords[parse(Int, node)] = (parse(Float64, x), parse(Float64, y))
        elseif startswith(line, "EDGE_WEIGHT_TYPE")
            edge_type = String(strip(Base.split(line, ':'; limit=2)[2]))
        end
    end
    isempty(coords) && throw(ArgumentError("Instance contains no coordinates"))
    rounding = edge_type == "CEIL_2D" ? ceil : edge_type == "EUC_2D" ? (d -> floor(d + 0.5)) :
               throw(ArgumentError("Unsupported EDGE_WEIGHT_TYPE: $edge_type"))
    ids = sort(collect(keys(coords)))
    points = [coords[i][k] for i in ids, k in 1:2]
    raw_dist = [sqrt((points[i, 1] - points[j, 1])^2 + (points[i, 2] - points[j, 2])^2) for i in eachindex(ids), j in eachindex(ids)]
    tsp_problem(points; speed=speed, distances=rounding.(raw_dist))
end

load_tsp_d(path; endurance=nothing) = endurance === nothing ? load_agatz(path) : replace_problem(load_agatz(path); ED=endurance)

load_ttp(path) = first(_load_ttp(path))

function _load_ttp(path)
    P, ids = load_problem(path, 0.0)
    listed = match(r"NUMBER OF ITEMS:\s*(\d+)", read(path, String))
    listed !== nothing && parse(Int, listed[1]) > P.n &&
        @warn "$(basename(path)) lists $(listed[1]) items for $(P.n) customers; keeping one item per customer"
    P, ids
end

function load_ttp_d(path; drone_speed_factor=2.0, drone_capacity=nothing, endurance=nothing)
    P = first(load_problem(path, drone_speed_factor, drone_capacity))
    endurance === nothing ? P : replace_problem(P; ED=endurance)
end
