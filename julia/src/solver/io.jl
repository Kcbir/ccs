function load_problem(path, drone_speed_factor=2.0, drone_capacity=nothing)
    headers = Dict{String,String}()
    coords = Dict{Int,Tuple{Float64,Float64}}()
    items = Dict{Int,Tuple{Float64,Float64}}()
    section = nothing
    for raw in eachline(path)
        line = strip(raw)
        (isempty(line) || line == "EOF") && continue
        if startswith(line, "NODE_COORD_SECTION")
            section = :coords
        elseif startswith(line, "ITEMS SECTION") || startswith(line, "ITEMS_SECTION")
            section = :items
        elseif section === :coords
            node, x, y = Base.split(line)
            coords[parse(Int, node)] = (parse(Float64, x), parse(Float64, y))
        elseif section === :items
            _, profit, weight, node = Base.split(line)
            item, id = (parse(Float64, profit), parse(Float64, weight)), parse(Int, node)
            (!haskey(items, id) || (item[1], -item[2]) > (items[id][1], -items[id][2])) && (items[id] = item)
        elseif occursin(':', line)
            key, v = Base.split(line, ':'; limit=2)
            headers[strip(key)] = strip(v)
        end
    end
    isempty(coords) && throw(ArgumentError("Instance contains no coordinates"))
    parse(Int, get(headers, "DIMENSION", string(length(coords)))) == length(coords) || throw(ArgumentError("DIMENSION does not match coordinates"))
    isempty(setdiff(Set(keys(items)), Set(keys(coords)))) || throw(ArgumentError("Item references a missing coordinate"))
    depot = minimum(keys(coords))
    ids = (depot, sort([i for i in keys(coords) if i != depot])..., depot)
    xy = reduce(vcat, permutedims.([collect(coords[i]) for i in ids]))
    profits = Float64[0.0, (get(items, i, (0.0, 0.0))[1] for i in ids[2:end-1])..., 0.0]
    weights = Float64[0.0, (get(items, i, (0.0, 0.0))[2] for i in ids[2:end-1])..., 0.0]
    raw_dist = [sqrt((xy[i, 1] - xy[j, 1])^2 + (xy[i, 2] - xy[j, 2])^2) for i in eachindex(ids), j in eachindex(ids)]
    edge_type = get(headers, "EDGE_WEIGHT_TYPE", "CEIL_2D")
    distances = edge_type == "CEIL_2D" ? ceil.(raw_dist) : edge_type == "EUC_2D" ? floor.(raw_dist .+ 0.5) :
                throw(ArgumentError("Unsupported EDGE_WEIGHT_TYPE: $edge_type"))
    vmax = parse(Float64, headers["MAX SPEED"])
    P = Problem(length(ids) - 2, xy, distances, profits, weights, parse(Float64, headers["CAPACITY OF KNAPSACK"]), vmax,
        parse(Float64, headers["MIN SPEED"]), vmax * drone_speed_factor, parse(Float64, headers["RENTING RATIO"]),
        parse(Float64, get(headers, "DRONE ENDURANCE", "Inf")), drone_capacity)
    P, ids
end

function load_agatz(path)
    raw = read(path, String)
    maxfly = match(r"^#MAXFLY\s+(\S+)"m, raw)
    text = replace(replace(raw, r"^#MAXFLY.*$"m => ""), r"/\*.*?\*/"s => " ")
    occursin('#', text) && throw(ArgumentError("Unsupported directive in Agatz input"))
    tokens = Base.split(text)
    length(tokens) >= 3 || throw(ArgumentError("Incomplete Agatz header"))
    truck, drone, nodes = parse(Float64, tokens[1]), parse(Float64, tokens[2]), parse(Int, tokens[3])
    nodes >= 2 && length(tokens) == 3 + 3nodes || throw(ArgumentError("Invalid Agatz location count"))
    all(v -> isfinite(v) && v > 0, (truck, drone)) || throw(ArgumentError("Agatz travel factors must be finite and positive"))
    xy = [parse(Float64, tokens[3i+k]) for i in 1:nodes, k in 1:2]
    names = tokens[6:3:end]
    all(isfinite, xy) && length(Set(names)) == nodes || throw(ArgumentError("Invalid Agatz coordinates or duplicate identifiers"))
    xy = vcat(xy, xy[1:1, :])
    distances = [sqrt((xy[i, 1] - xy[j, 1])^2 + (xy[i, 2] - xy[j, 2])^2) for i in 1:nodes+1, j in 1:nodes+1]
    P = Problem(nodes - 1, xy, distances, zeros(nodes + 1), zeros(nodes + 1), 1.0, 1 / truck, 1 / truck, 1 / drone, 1.0, Inf, 0.0)
    maxfly === nothing ? P : replace_problem(P; ED=parse(Float64, maxfly[1]) * P.v_D)
end
