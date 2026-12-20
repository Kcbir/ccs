import math
from pathlib import Path

DRONE_SPEED_FACTOR = 2.0


def read_instance(path):
    header, coords, items, section = {}, {}, {}, None
    for raw in Path(path).read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("NODE_COORD_SECTION"):
            section = "coords"
        elif line.startswith("ITEMS SECTION"):
            section = "items"
        elif section == "coords":
            node, x, y = line.split()
            coords[int(node)] = (float(x), float(y))
        elif section == "items":
            _, profit, weight, node = line.split()
            profit, weight, node = float(profit), float(weight), int(node)
            if node not in items or (profit, -weight) > (items[node][0], -items[node][1]):
                items[node] = (profit, weight)
        elif ":" in line:
            key, value = line.split(":", 1)
            header[key.strip()] = value.strip()
    depot = min(coords)
    customers = sorted(c for c in coords if c != depot)
    ids = [depot] + customers + [depot]
    return dict(xy=[coords[i] for i in ids],
                profit=[0.0] + [items.get(c, (0.0, 0.0))[0] for c in customers] + [0.0],
                weight=[0.0] + [items.get(c, (0.0, 0.0))[1] for c in customers] + [0.0],
                capacity=float(header["CAPACITY OF KNAPSACK"]), vmax=float(header["MAX SPEED"]), vmin=float(header["MIN SPEED"]),
                rent=float(header["RENTING RATIO"]), endurance=float(header.get("DRONE ENDURANCE", "inf")))


def replay(run, inst):
    xy, sink = inst["xy"], len(inst["xy"]) - 1
    d = lambda a, b: math.ceil(math.dist(xy[a], xy[b]))
    route = [0] + run["truck"] + [sink]
    sorties, z = run["sortie_list"], run["packing"]
    position = {v: i for i, v in enumerate(route)}
    assert len(position) == len(route), "truck visits a node twice"
    assert sorted(run["truck"] + [k for _, k, _ in sorties]) == list(range(1, sink)), "customers are not served exactly once"
    assert len(z) == sink + 1 and set(z) <= {0, 1} and z[0] == 0 and z[sink] == 0, "bad packing vector"
    assert sum(w * b for w, b in zip(inst["weight"], z)) <= inst["capacity"] + 1e-9, "knapsack capacity exceeded"
    vd = inst["vmax"] * DRONE_SPEED_FACTOR
    landing, spans = {}, []
    for launch, customer, land in sorties:
        assert launch in position and land in position and customer not in position, "sortie endpoints are not on the route"
        assert position[launch] < position[land], "sortie lands before it launches"
        assert d(launch, customer) + d(customer, land) <= inst["endurance"] + 1e-9, "endurance exceeded"
        assert land not in landing, "two sorties land at one node"
        landing[land] = (launch, customer)
        spans.append((position[launch], position[land]))
    spans.sort()
    assert all(spans[i][1] <= spans[i + 1][0] for i in range(len(spans) - 1)), "sorties overlap"
    slope = (inst["vmax"] - inst["vmin"]) / inst["capacity"]
    depart, load, now = {}, 0.0, 0.0
    for i, node in enumerate(route):
        if i:
            now = depart[route[i - 1]] + d(route[i - 1], node) / (inst["vmax"] - slope * load)
        if node in landing:
            launch, customer = landing[node]
            now = max(now, depart[launch] + (d(launch, customer) + d(customer, node)) / vd)
            load += inst["weight"][customer] * z[customer]
        load += inst["weight"][node] * z[node]
        depart[node] = now
    return sum(p * b for p, b in zip(inst["profit"], z)) - inst["rent"] * now
