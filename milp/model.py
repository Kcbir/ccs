import json
import math
import sys
import time
from pathlib import Path

import gurobipy as gp
from gurobipy import GRB

from replay import DRONE_SPEED_FACTOR, read_instance, replay

K = 10


def build(inst, env, with_valid_inequalities=True, relax=False, indicators=False, K=K, drone_capacity=None, phi=DRONE_SPEED_FACTOR):
    xy = inst["xy"]
    n = len(xy) - 2
    src, snk = 0, n + 1
    N = list(range(1, n + 1))
    V = list(range(n + 2))
    d = {(i, j): math.ceil(math.dist(xy[i], xy[j])) for i in V for j in V if i != j}
    assert all(d[i, j] > 0 for i in V for j in V if i != j and {i, j} != {src, snk}), "two nodes share a location"
    p, w = inst["profit"], inst["weight"]
    W, vmax, vmin, R, ED = inst["capacity"], inst["vmax"], inst["vmin"], inst["rent"], inst["endurance"]
    vD = phi * vmax
    assert vD >= vmax and R > 0
    WD = max(w) if drone_capacity is None else drone_capacity
    wtot = sum(w)
    wbar = min(W, wtot)
    dv = vmax - vmin
    speed = lambda load: vmax - load * dv / W
    wbp = [b * wbar / K for b in range(K + 1)]
    psibp = [1.0 / speed(x) for x in wbp]

    A = [(i, j) for i in V for j in V if i != j and i != snk and j != src]
    dmax = max(d.values())
    route, at = [src], src
    left = set(N)
    while left:
        at = min(left, key=lambda j: d[at, j])
        route.append(at)
        left.remove(at)
    route.append(snk)
    dNN = sum(d[a, b] for a, b in zip(route, route[1:]))
    tau_bar = sum(p) / R + dNN / vmax
    MW, MT, MD = wtot, tau_bar + dmax / speed(wbar), tau_bar + dmax / vD

    m = gp.Model(env=env)
    m.ModelSense = GRB.MAXIMIZE
    vt = GRB.CONTINUOUS if relax else GRB.BINARY
    xT = m.addVars(A, vtype=vt, ub=1, name="xT")
    xD = m.addVars(A, vtype=vt, ub=1, name="xD")
    yT = m.addVars(N, vtype=vt, ub=1, name="yT")
    yD = m.addVars(N, vtype=vt, ub=1, name="yD")
    yC = m.addVars(N, vtype=vt, ub=1, name="yC")
    z = m.addVars(N, vtype=vt, ub=1, name="z")
    lam = m.addVars([(k, j) for k, j in A if k in N], ub=1, name="lam")
    Wv = m.addVars(V, ub=W, name="W")
    tau = m.addVars(V, ub=tau_bar, name="tau")
    psi = m.addVars(V, name="psi")
    mu = m.addVars([(i, b) for i in V for b in range(K + 1)], ub=1, name="mu")
    yc = lambda i: 1 if i in (src, snk) else yC[i]

    m.setObjective(gp.quicksum(p[i] * z[i] for i in N) - R * tau[snk])
    m.addConstrs(yT[i] + yD[i] + yC[i] == 1 for i in N)
    m.addConstr(xT.sum(src, "*") == 1)
    m.addConstr(xT.sum("*", snk) == 1)
    m.addConstrs(xT.sum(i, "*") == xT.sum("*", i) for i in N)
    m.addConstrs(xT.sum(i, "*") == yT[i] + yC[i] for i in N)
    m.addConstr(xD.sum(src, "*") == 1)
    m.addConstr(xD.sum("*", snk) == 1)
    m.addConstrs(xD.sum("*", i) == yD[i] + yC[i] for i in N)
    m.addConstrs(xD.sum(i, "*") == yD[i] + yC[i] for i in N)
    m.addConstrs(xD[i, j] <= yc(i) + yc(j) for i, j in A)
    if math.isfinite(ED):
        for k in N:
            for l in V:
                if (l, k) not in xD:
                    continue
                far = [j for j in V if j not in (l, k) and (k, j) in xD and d[l, k] + d[k, j] > ED]
                if far:
                    m.addConstr(xD[l, k] + gp.quicksum(xD[k, j] for j in far) <= 1 + yC[k])

    m.addConstrs(w[i] * z[i] <= WD + MW * (1 - yD[i]) for i in N)
    for k, j in lam:
        m.addConstr(lam[k, j] >= z[k] + xD[k, j] + yD[k] - 2)
        m.addConstr(lam[k, j] <= z[k])
        m.addConstr(lam[k, j] <= xD[k, j])
        m.addConstr(lam[k, j] <= yD[k])
    m.addConstr(Wv[src] == 0)
    for i, j in A:
        gain = (w[j] * z[j] if j in N else 0) + gp.quicksum(lam[k, j] * w[k] for k in N if (k, j) in lam)
        if indicators and not relax:
            m.addGenConstrIndicator(xT[i, j], True, Wv[j] - Wv[i] - gain, GRB.EQUAL, 0.0)
        else:
            m.addConstr(Wv[j] >= Wv[i] + gain - MW * (1 - xT[i, j]))
            m.addConstr(Wv[j] <= Wv[i] + gain + MW * (1 - xT[i, j]))

    for i in V:
        m.addConstr(Wv[i] == gp.quicksum(mu[i, b] * wbp[b] for b in range(K + 1)))
        m.addConstr(psi[i] == gp.quicksum(mu[i, b] * psibp[b] for b in range(K + 1)))
        m.addConstr(mu.sum(i, "*") == 1)
        if not relax:
            m.addSOS(GRB.SOS_TYPE2, [mu[i, b] for b in range(K + 1)], list(range(1, K + 2)))
    for i, j in A:
        if indicators and not relax:
            m.addGenConstrIndicator(xT[i, j], True, tau[j] - tau[i] - d[i, j] * psi[i], GRB.GREATER_EQUAL, 0.0)
        else:
            m.addConstr(tau[i] + d[i, j] * psi[i] <= tau[j] + MT * (1 - xT[i, j]))
        m.addConstr(tau[i] + d[i, j] / vD <= tau[j] + MD * (1 - xD[i, j] + xT[i, j]))

    if with_valid_inequalities:
        m.addConstr(tau[snk] >= gp.quicksum(d[a] * xT[a] for a in A) / vmax)
        m.addConstr(tau[snk] >= gp.quicksum(d[a] * xD[a] for a in A) / vD)
        m.addConstrs(tau[snk] >= (d[src, i] + d[i, snk]) * ((yT[i] + yC[i]) / vmax + yD[i] / vD) for i in N)

    if not relax:
        for a in A:
            xT[a].Start = 1.0 if a in set(zip(route, route[1:])) else 0.0
            xD[a].Start = 1.0 if a == (src, snk) else 0.0
        for i in N:
            yT[i].Start, yD[i].Start, yC[i].Start, z[i].Start = 1.0, 0.0, 0.0, 0.0
    return m, dict(xT=xT, xD=xD, yD=yD, z=z, A=A, n=n)


def plan(var):
    n, A = var["n"], var["A"]
    src, snk = 0, n + 1
    nxt = {i: j for i, j in A if var["xT"][i, j].X > 0.5}
    truck, at = [], nxt[src]
    while at != snk:
        truck.append(at)
        at = nxt[at]
    into = {j: i for i, j in A if var["xD"][i, j].X > 0.5}
    out = {i: j for i, j in A if var["xD"][i, j].X > 0.5}
    sorties = [[into[k], k, out[k]] for k in range(1, n + 1) if var["yD"][k].X > 0.5]
    sorties.sort(key=lambda s: ([src] + truck + [snk]).index(s[0]))
    packing = [0] + [int(var["z"][i].X > 0.5) for i in range(1, n + 1)] + [0]
    return dict(truck=truck, sortie_list=sorties, packing=packing)


def solve(path, env, hours=24.0, gap=1e-6, valid_inequalities=True, K=K, drone_capacity=None):
    inst = read_instance(path)
    built = time.perf_counter()
    m, var = build(inst, env, with_valid_inequalities=valid_inequalities, K=K, drone_capacity=drone_capacity)
    m.Params.TimeLimit = hours * 3600
    m.Params.MIPGap = gap
    m.optimize()
    out = dict(instance=Path(path).stem, status={GRB.OPTIMAL: "optimal", GRB.TIME_LIMIT: "time_limit"}.get(m.Status, str(m.Status)),
               seconds=m.Runtime, total_seconds=time.perf_counter() - built, model_objective=m.ObjVal if m.SolCount else None,
               bound=m.ObjBound, gap=m.MIPGap if m.SolCount else None, nodes=m.NodeCount)
    if m.SolCount:
        run = plan(var)
        out.update(run)
        out["exact_objective"] = replay(run, inst)
        WD = max(inst["weight"]) if drone_capacity is None else drone_capacity
        assert all(inst["weight"][k] * run["packing"][k] <= WD + 1e-9 for _, k, _ in run["sortie_list"]), "drone payload exceeded"
    return out


def root_bounds(path, env, K=K, drone_capacity=None):
    inst = read_instance(path)
    bounds = {}
    for vi in (False, True):
        m, _ = build(inst, env, with_valid_inequalities=vi, relax=True, K=K, drone_capacity=drone_capacity)
        m.optimize()
        bounds[vi] = m.ObjVal
    return bounds


if __name__ == "__main__":
    env = gp.Env(params={"OutputFlag": 0})
    print(json.dumps(solve(sys.argv[1], env), indent=1))
