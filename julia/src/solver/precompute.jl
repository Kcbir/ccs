using MiniQhull

struct Precomputed
    candidates::Tuple
end
function precompute(P, k=20)
    k >= 0 || throw(ArgumentError("Candidate K must be nonnegative"))
    count = P.n + 2
    neighbors = [Set{Int}() for _ in 1:count]
    for i in 0:count-1
        order = sort([j for j in 0:count-1 if j != i]; by=j -> (dist(P, i, j), j))
        for j in order[1:min(k, length(order))]
            push!(neighbors[i+1], j)
            push!(neighbors[j+1], i)
        end
    end
    points = sort(unique([(P.coords[i, 1], P.coords[i, 2]) for i in 1:count]))
    if length(points) >= 3
        groups = [findall(i -> (P.coords[i, 1], P.coords[i, 2]) == pt, 1:count) for pt in points]
        try
            triangles = MiniQhull.delaunay(points, "qhull d Qbb Qc Qz Q12 Qt")
            for triangle in eachcol(triangles), a in triangle, b in triangle
                a == b && continue
                for i in groups[a]
                    union!(neighbors[i], (j - 1 for j in groups[b]))
                end
            end
        catch e
            e isa ErrorException && startswith(e.msg, "Failure on delaunay_init_and_compute function:") || rethrow()
        end
    end
    Precomputed(Tuple(sort(collect(s); by=j -> (dist(P, i - 1, j), j)) for (i, s) in enumerate(neighbors)))
end
