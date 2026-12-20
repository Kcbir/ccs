<div align="center">

# Coordinated Chainlet Search

*for the Travelling Thief Problem with Drone*

Kabir Murjani and Abhay Sobhanan · Indian Institute of Management Bangalore

[![julia](https://img.shields.io/badge/julia-1.10%2B-9558B2?logo=julia&logoColor=white)](https://julialang.org)
[![python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org)
[![licence](https://img.shields.io/badge/licence-MIT-555555)](LICENSE)

</div>

---

Reference implementation of Coordinated Chainlet Search (CCS) for the Travelling Thief Problem with Drone (TTP-D), with the instances and plans of the accompanying paper.

A truck and a drone serve every customer from a common depot, and each customer offers one item for collection. The truck's speed decreases with the weight it carries, whereas an item collected by the drone joins the truck's load only at the rendezvous node. The objective is the profit of the collected items net of a rental cost proportional to the time at which both vehicles have returned to the depot,

$$G = \sum_{i} p_i z_i - R\,\tau.$$

CCS decomposes a plan at its rendezvous nodes into overlapping chainlets, re-optimises each chainlet by an exact dynamic programme, and evaluates every routing move together with the corresponding change in the packing. Without items it solves the TSP with Drone, without the drone the Travelling Thief Problem, and without either the TSP.

## Usage

```julia
using Pkg
Pkg.add(url="https://github.com/Kcbir/ccs", subdir="julia")

using CCS
plan = ccs("instances/ttd300/ttd300_n20_L1_f050.txt"; drone=true)
```

```python
# pip install "git+https://github.com/Kcbir/ccs#subdirectory=python"
from ccs import ccs
plan = ccs("instances/ttd300/ttd300_n20_L1_f050.txt", drone=True)
```

Giant tours are computed by LKH-3 when it is found on the path or through `CCS_LKH_BINARY`, and by the nearest-neighbour rule otherwise. The mixed-integer linear programme requires Gurobi:

```sh
python milp/model.py instances/ttd300/ttd300_n10_L1.txt
```

## Contents

```text
julia/       CCS.jl
python/      Python interface to CCS.jl
milp/        Mixed-integer linear programme and an independent replay of plans
instances/   ttd300, the binding knapsack set, the TTP benchmark, and TSP-D Sets A and B
results/     Plan of every run in the comparisons of the paper, one run per row
```

In `results/`, the depot is node 0, customers are numbered from 1 in the order of the instance file, and the return to the depot is node n + 1. Each customer offers the most profitable item listed for it. A sortie `l-k-r` is launched at `l`, serves `k`, and rejoins the truck at `r`, and `items` lists the customers whose items are collected.

## Citation

```bibtex
@unpublished{murjani2026ccs,
  title  = {Coordinated Chainlet Search for the Travelling Thief Problem with Drone},
  author = {Murjani, Kabir and Sobhanan, Abhay},
  year   = {2026},
  note   = {Manuscript under review}
}
```
