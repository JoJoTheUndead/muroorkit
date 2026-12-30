"""Hard tests for muroorkit.network: textbook shortest paths, Yen vs
brute-force simple-path enumeration, Dijkstra vs Floyd-Warshall,
hand-computed assignment / incremental loading, analytic Wardrop
equilibria, the Braess paradox (65 -> 80 min), Brandes betweenness on
known graphs, validation, and seeded fuzz invariants."""
import itertools
import math
import random

import pytest

from muroorkit.network import (
    adjacency_from_edges,
    all_or_nothing,
    betweenness_centrality,
    bpr_travel_time,
    braess_network,
    braess_paradox_demo,
    dijkstra,
    incremental_assignment,
    k_shortest_paths,
    link_travel_time,
    link_travel_times,
    path_cost,
    shortest_path,
    wardrop_equilibrium_msa,
    wardrop_gap,
)


# ------------------------------------------------------------------ Dijkstra
def test_known_shortest_path():
    # A-B 1, A-C 4, B-C 2, B-D 5, C-D 1  ->  A-B-C-D = 1+2+1 = 4.
    adj = adjacency_from_edges(
        [("A", "B", 1), ("A", "C", 4), ("B", "C", 2),
         ("B", "D", 5), ("C", "D", 1)])
    path, cost = shortest_path(adj, "A", "D")
    assert path == ["A", "B", "C", "D"]
    assert cost == pytest.approx(4.0)
    dist, prev = dijkstra(adj, "A")
    assert dist == {"A": 0.0, "B": 1.0, "C": 3.0, "D": 4.0}
    assert prev["A"] is None and prev["D"] == "C"


def test_dijkstra_directed_and_undirected():
    edges = [("A", "B", 2), ("B", "C", 3)]
    directed = adjacency_from_edges(edges)
    assert shortest_path(directed, "C", "A") == ([], math.inf)
    undirected = adjacency_from_edges(edges, directed=False)
    path, cost = shortest_path(undirected, "C", "A")
    assert path == ["C", "B", "A"] and cost == pytest.approx(5.0)


def test_shortest_path_edge_cases():
    adj = adjacency_from_edges([("A", "B", 1), ("C", "D", 1)])
    assert shortest_path(adj, "A", "A") == (["A"], 0.0)
    assert shortest_path(adj, "A", "D") == ([], math.inf)
    dist, prev = dijkstra(adj, "A")
    assert math.isinf(dist["D"]) and prev["D"] is None
    with pytest.raises(ValueError):
        shortest_path(adj, "A", "Z")
    with pytest.raises(ValueError):
        dijkstra(adj, "Z")
    with pytest.raises(ValueError):
        adjacency_from_edges([("A", "B", -1)])
    with pytest.raises(ValueError):
        adjacency_from_edges([("A", "B", math.nan)])
    with pytest.raises(ValueError):
        path_cost(adj, ["A", "D"])          # no such edge
    assert path_cost(adj, ["A"]) == 0.0
    assert path_cost(adj, ["A", "B"]) == pytest.approx(1.0)


def _floyd_warshall(nodes, edges):
    dist = {u: {v: (0.0 if u == v else math.inf) for v in nodes} for u in nodes}
    for u, v, w in edges:
        dist[u][v] = min(dist[u][v], w)
    for k, i, j in itertools.product(nodes, repeat=3):
        if dist[i][k] + dist[k][j] < dist[i][j]:
            dist[i][j] = dist[i][k] + dist[k][j]
    return dist


def test_dijkstra_matches_floyd_warshall_fuzz():
    rng = random.Random(20261224)
    for _ in range(40):
        n = rng.randint(2, 8)
        nodes = list(range(n))
        edges = [(u, v, rng.randint(1, 20))
                 for u in nodes for v in nodes
                 if u != v and rng.random() < 0.35]
        adj = adjacency_from_edges(edges)
        for node in nodes:
            adj.setdefault(node, [])
        expected = _floyd_warshall(nodes, edges)
        for source in nodes:
            dist, prev = dijkstra(adj, source)
            for target in nodes:
                assert dist[target] == pytest.approx(expected[source][target])
                if math.isfinite(dist[target]) and target != source:
                    # Reconstructed path really costs dist[target].
                    path, cost = shortest_path(adj, source, target)
                    assert path[0] == source and path[-1] == target
                    assert cost == pytest.approx(dist[target])
                    assert path_cost(adj, path) == pytest.approx(dist[target])


# ----------------------------------------------------------------------- Yen
def test_k_shortest_known_order():
    # Simple A->D paths: A-B-C-D 4, A-C-D 5, A-B-D 6.  Exactly three.
    adj = adjacency_from_edges(
        [("A", "B", 1), ("A", "C", 4), ("B", "C", 2),
         ("B", "D", 5), ("C", "D", 1)])
    result = k_shortest_paths(adj, "A", "D", 5)
    assert [p for p, _ in result] == [["A", "B", "C", "D"],
                                      ["A", "C", "D"],
                                      ["A", "B", "D"]]
    assert [c for _, c in result] == pytest.approx([4.0, 5.0, 6.0])
    assert k_shortest_paths(adj, "A", "D", 1) == [(["A", "B", "C", "D"], 4.0)]
    assert k_shortest_paths(adj, "D", "A", 3) == []
    assert k_shortest_paths(adj, "A", "A", 3) == [(["A"], 0.0)]
    with pytest.raises(ValueError):
        k_shortest_paths(adj, "A", "D", 0)


def _all_simple_paths(adj, source, target):
    found = []

    def dfs(node, path, cost):
        if node == target:
            found.append((list(path), cost))
            return
        for nbr, w in adj.get(node, []):
            if nbr not in path:
                dfs(nbr, path + [nbr], cost + w)

    dfs(source, [source], 0.0)
    return sorted(found, key=lambda pc: pc[1])


def test_yen_matches_brute_force_enumeration_fuzz():
    rng = random.Random(7)
    for _ in range(30):
        n = 7
        edges = [(u, v, rng.randint(1, 9))
                 for u in range(n) for v in range(n)
                 if u < v and rng.random() < 0.45]   # DAG: u -> v only
        adj = adjacency_from_edges(edges)
        for node in range(n):
            adj.setdefault(node, [])
        brute = _all_simple_paths(adj, 0, n - 1)
        result = k_shortest_paths(adj, 0, n - 1, 6)
        assert len(result) == min(6, len(brute))
        # Costs must match the brute-force ranking exactly (paths may
        # differ among equal-cost ties, so compare cost multisets and
        # verify each returned path is simple and correctly priced).
        assert [c for _, c in result] == pytest.approx(
            [c for _, c in brute[:len(result)]])
        assert len({tuple(p) for p, _ in result}) == len(result)
        for path, cost in result:
            assert len(set(path)) == len(path)
            assert path_cost(adj, path) == pytest.approx(cost)


# ------------------------------------------------------------------------ BPR
def test_bpr_known_values():
    assert bpr_travel_time(10, 0, 1000) == pytest.approx(10.0)
    # At capacity: 10 * (1 + 0.15) = 11.5.
    assert bpr_travel_time(10, 1000, 1000) == pytest.approx(11.5)
    # At twice capacity: 10 * (1 + 0.15 * 16) = 34.
    assert bpr_travel_time(10, 2000, 1000) == pytest.approx(34.0)
    # Custom alpha/beta: 10 * (1 + 1 * 0.5) = 15.
    assert bpr_travel_time(10, 500, 1000, alpha=1.0, beta=1.0) == pytest.approx(15.0)
    with pytest.raises(ValueError):
        bpr_travel_time(10, 100, 0)
    with pytest.raises(ValueError):
        bpr_travel_time(-1, 100, 1000)
    with pytest.raises(ValueError):
        bpr_travel_time(10, -5, 1000)


def test_link_forms_agree():
    assert link_travel_time(("A", "B", 10, 1000), 1000) == pytest.approx(11.5)
    assert link_travel_time(
        {"from": "A", "to": "B", "t0": 10, "capacity": 1000}, 1000) == pytest.approx(11.5)
    assert link_travel_time(
        {"from": "A", "to": "B", "intercept": 5, "slope": 0.01}, 1000) == pytest.approx(15.0)
    times = link_travel_times([("A", "B", 10, 1000), ("B", "C", 20, 500)], [0, 500])
    assert times == pytest.approx([10.0, 23.0])
    with pytest.raises(ValueError):
        link_travel_times([("A", "B", 10, 1000)], [1, 2])
    with pytest.raises(ValueError):
        link_travel_time({"from": "A", "to": "B", "t0": 10}, 100)  # no capacity


# ------------------------------------------------------------- all-or-nothing
# Diamond: O-A-D free-flow 5+5=10, O-B-D 6+6=12, plus direct O-D 15.
DIAMOND = [("O", "A", 5, 1000), ("A", "D", 5, 1000),
           ("O", "B", 6, 1000), ("B", "D", 6, 1000),
           ("O", "D", 15, 1000)]


def test_all_or_nothing_loads_shortest_route_only():
    r = all_or_nothing(DIAMOND, {("O", "D"): 800})
    assert r["flows"] == pytest.approx([800, 800, 0, 0, 0])
    assert r["assignments"][0]["path"] == ["O", "A", "D"]
    assert r["assignments"][0]["cost"] == pytest.approx(10.0)
    assert r["total_system_travel_time"] == pytest.approx(8000.0)
    assert r["average_travel_time"] == pytest.approx(10.0)
    assert r["volume_capacity"][0] == pytest.approx(0.8)


def test_all_or_nothing_respects_supplied_times_and_multiple_od():
    # Congested times make O-B-D (6+6) beat O-A-D (9+9).
    r = all_or_nothing(DIAMOND, {("O", "D"): 100, ("O", "A"): 50},
                       travel_times=[9, 9, 6, 6, 15])
    assert r["flows"] == pytest.approx([50, 0, 100, 100, 0])
    # Duplicate OD entries in list form are summed.
    r2 = all_or_nothing(DIAMOND, [("O", "D", 30), ("O", "D", 70)])
    assert r2["total_demand"] == pytest.approx(100.0)
    assert r2["flows"][0] == pytest.approx(100.0)


def test_all_or_nothing_parallel_links_and_unreachable():
    parallel = [("O", "D", 20, 1000), ("O", "D", 10, 1000)]
    r = all_or_nothing(parallel, {("O", "D"): 300})
    assert r["flows"] == pytest.approx([0, 300])   # cheaper parallel link
    assert r["assignments"][0]["link_indices"] == [1]
    with pytest.raises(ValueError):
        all_or_nothing(DIAMOND, {("D", "O"): 10})  # no path back
    # Zero demand on an unreachable OD is allowed and drops nothing.
    r0 = all_or_nothing(DIAMOND, {("D", "O"): 0, ("O", "D"): 10})
    assert r0["total_demand"] == pytest.approx(10.0)
    with pytest.raises(ValueError):
        all_or_nothing(DIAMOND, {("O", "D"): -1})
    with pytest.raises(ValueError):
        all_or_nothing([], {("O", "D"): 1})


# --------------------------------------------------------------- incremental
def test_incremental_assignment_hand_computed():
    # alpha=beta=1: t = t0(1+v/c).  Link1 10/cap500, link2 15/cap500.
    # First half (500) -> link1 (10 < 15); then t1 = 20 > 15, so the
    # second half -> link2.  Final times 20 and 15*(1+1) = 30.
    links = [("O", "D", 10, 500, 1.0, 1.0), ("O", "D", 15, 500, 1.0, 1.0)]
    r = incremental_assignment(links, {("O", "D"): 1000}, fractions=(0.5, 0.5))
    assert r["flows"] == pytest.approx([500, 500])
    assert r["travel_times"] == pytest.approx([20.0, 30.0])
    assert r["stage_flows"][0] == pytest.approx([500, 0])
    assert r["total_system_travel_time"] == pytest.approx(500 * 20 + 500 * 30)


def test_incremental_single_fraction_is_all_or_nothing():
    r = incremental_assignment(DIAMOND, {("O", "D"): 800}, fractions=(1.0,))
    assert r["flows"] == pytest.approx([800, 800, 0, 0, 0])
    # ...but final times are BPR at those flows: 5*(1+0.15*0.8**4).
    assert r["travel_times"][0] == pytest.approx(5 * (1 + 0.15 * 0.8 ** 4))


def test_incremental_validation_and_conservation():
    with pytest.raises(ValueError):
        incremental_assignment(DIAMOND, {("O", "D"): 1}, fractions=(0.5, 0.4))
    with pytest.raises(ValueError):
        incremental_assignment(DIAMOND, {("O", "D"): 1}, fractions=())
    r = incremental_assignment(DIAMOND, {("O", "D"): 3000})
    # Every traveller crosses exactly one O-outgoing link.
    assert r["flows"][0] + r["flows"][2] + r["flows"][4] == pytest.approx(3000.0)
    assert all(f >= 0 for f in r["flows"])
    # Heavy demand spreads onto the slower routes under default fractions.
    assert r["flows"][2] > 0


# ---------------------------------------------------------------- equilibrium
def test_equilibrium_symmetric_parallel_links_split_evenly():
    links = [("O", "D", 10, 1000), ("O", "D", 10, 1000)]
    r = wardrop_equilibrium_msa(links, {("O", "D"): 1000})
    assert r["flows"] == pytest.approx([500, 500])
    assert r["converged"] and r["relative_gap"] <= 1e-6
    assert r["travel_times"][0] == pytest.approx(r["travel_times"][1])


def test_equilibrium_affine_analytic_solution():
    # t1 = 10 + 0.01 x, t2 = 20 + 0.01 (2000 - x); equal at x = 1500, t = 25.
    links = [{"from": "O", "to": "D", "intercept": 10, "slope": 0.01},
             {"from": "O", "to": "D", "intercept": 20, "slope": 0.01}]
    r = wardrop_equilibrium_msa(links, {("O", "D"): 2000},
                                max_iter=2000, tolerance=1e-9)
    assert r["flows"] == pytest.approx([1500, 500], abs=1.0)
    assert r["travel_times"] == pytest.approx([25.0, 25.0], abs=0.05)
    assert r["converged"]


def test_equilibrium_bpr_two_links_equalises_used_times():
    links = [("O", "D", 10, 1000), ("O", "D", 15, 1000)]
    r = wardrop_equilibrium_msa(links, {("O", "D"): 2000},
                                max_iter=5000, tolerance=1e-5)
    assert r["converged"] and r["relative_gap"] <= 1e-5
    assert sum(r["flows"]) == pytest.approx(2000.0)
    assert r["flows"][0] > r["flows"][1] > 0       # faster link carries more
    assert r["travel_times"][0] == pytest.approx(r["travel_times"][1], abs=0.01)
    # Equilibrium beats the free-flow all-or-nothing loading's true cost:
    aon = all_or_nothing(links, {("O", "D"): 2000})
    aon_true = wardrop_gap(links, {("O", "D"): 2000}, aon["flows"])
    assert r["total_system_travel_time"] < aon_true["total_system_travel_time"]
    assert aon_true["relative_gap"] > 0.05         # AoN is far from equilibrium


def test_equilibrium_diamond_wardrop_conditions():
    # Demand high enough that both diamond routes are used, direct is not:
    # used-route times equal, unused route no faster.
    r = wardrop_equilibrium_msa(DIAMOND, {("O", "D"): 4000},
                                max_iter=5000, tolerance=1e-5)
    assert r["converged"]
    t = r["travel_times"]
    assert r["flows"][0] > 0 and r["flows"][2] > 0
    assert t[0] + t[1] == pytest.approx(t[2] + t[3], abs=0.05)
    assert t[4] >= t[0] + t[1] - 0.05
    assert r["flows"][0] == pytest.approx(r["flows"][1])   # series links
    assert r["flows"][0] + r["flows"][2] + r["flows"][4] == pytest.approx(4000.0)


def test_wardrop_gap_zero_at_optimum_positive_elsewhere():
    links = [{"from": "O", "to": "D", "intercept": 10, "slope": 0.01},
             {"from": "O", "to": "D", "intercept": 20, "slope": 0.01}]
    demand = {("O", "D"): 2000}
    optimum = wardrop_gap(links, demand, [1500, 500])
    assert optimum["relative_gap"] == pytest.approx(0.0, abs=1e-12)
    assert optimum["total_system_travel_time"] == pytest.approx(2000 * 25.0)
    skewed = wardrop_gap(links, demand, [2000, 0])
    # TSTT = 2000*30; shortest at those times is link2 at 20 -> gap 1/3.
    assert skewed["relative_gap"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        wardrop_gap(links, demand, [100])


def test_equilibrium_iteration_cap_and_zero_demand():
    links = [("O", "D", 10, 1000), ("O", "D", 15, 1000)]
    r = wardrop_equilibrium_msa(links, {("O", "D"): 2000}, max_iter=1)
    assert r["iterations"] == 1 and not r["converged"]
    assert r["flows"] == pytest.approx([2000, 0])  # free-flow AoN only
    zero = wardrop_equilibrium_msa(links, {("O", "D"): 0})
    assert zero["flows"] == [0.0, 0.0] and zero["converged"]
    assert zero["average_travel_time"] == 0.0
    with pytest.raises(ValueError):
        wardrop_equilibrium_msa(links, {("O", "D"): 1}, max_iter=0)
    with pytest.raises(ValueError):
        wardrop_equilibrium_msa(links, {("O", "D"): 1}, tolerance=1.0)


def test_equilibrium_gap_shrinks_with_iterations():
    # Three parallel BPR links, uneven: more MSA iterations, smaller gap.
    links = [("O", "D", 8, 800), ("O", "D", 10, 1200), ("O", "D", 14, 600)]
    demand = {("O", "D"): 3000}
    few = wardrop_equilibrium_msa(links, demand, max_iter=5, tolerance=0.0)
    many = wardrop_equilibrium_msa(links, demand, max_iter=3000, tolerance=0.0)
    assert many["relative_gap"] < few["relative_gap"]
    assert many["relative_gap"] < 1e-3
    assert sum(many["flows"]) == pytest.approx(3000.0)


# ------------------------------------------------------------------ Braess
def test_braess_network_structure():
    net = braess_network(with_cross_link=True)
    assert len(net["links"]) == 5
    assert net["demands"] == {("S", "T"): 4000.0}
    assert len(braess_network(with_cross_link=False)["links"]) == 4
    with pytest.raises(ValueError):
        braess_network(demand=-1)


def test_braess_paradox_textbook_numbers():
    demo = braess_paradox_demo()
    # Without cross link: 2000/2000 split, 20 + 45 = 65 min.
    assert demo["travel_time_without_cross_link_min"] == pytest.approx(65.0, abs=0.1)
    # With it: everyone takes S-A-B-T, 40 + 0 + 40 = 80 min.
    assert demo["travel_time_with_cross_link_min"] == pytest.approx(80.0, abs=0.1)
    assert demo["paradox"] is True
    assert demo["increase_min"] == pytest.approx(15.0, abs=0.2)
    with_flows = demo["with_cross_link"]["flows"]
    assert with_flows[4] == pytest.approx(4000.0)      # all on cross link
    assert with_flows[1] == pytest.approx(0.0)         # A->T abandoned
    assert with_flows[2] == pytest.approx(0.0)         # S->B abandoned
    without_flows = demo["without_cross_link"]["flows"]
    assert without_flows == pytest.approx([2000, 2000, 2000, 2000], abs=1.0)
    assert demo["with_cross_link"]["converged"]
    assert demo["without_cross_link"]["converged"]


def test_braess_no_paradox_at_low_demand():
    # Demand 1000: without cross link 5 + 45 = 50; with it 10 + 10 = 20.
    demo = braess_paradox_demo(demand=1000)
    assert demo["travel_time_without_cross_link_min"] == pytest.approx(50.0, abs=0.1)
    assert demo["travel_time_with_cross_link_min"] == pytest.approx(20.0, abs=0.1)
    assert demo["paradox"] is False


# ----------------------------------------------------------------- betweenness
def test_betweenness_path_graph():
    # Directed path 1->2->3->4: node 2 serves (1,3),(1,4); node 3 serves
    # (1,4),(2,4).  Raw 2 each; normalised by (4-1)(4-2)=6.
    adj = adjacency_from_edges([(1, 2, 1), (2, 3, 1), (3, 4, 1)])
    raw = betweenness_centrality(adj, normalized=False)
    assert raw == pytest.approx({1: 0.0, 2: 2.0, 3: 2.0, 4: 0.0})
    norm = betweenness_centrality(adj)
    assert norm[2] == pytest.approx(1 / 3)
    assert norm[3] == pytest.approx(1 / 3)


def test_betweenness_star_and_diamond_ties():
    # Undirected star with centre 0 and 4 leaves: centre serves all
    # C(4,2)=6 leaf pairs -> normalised 1.
    adj = adjacency_from_edges([(0, i, 1) for i in range(1, 5)], directed=False)
    bc = betweenness_centrality(adj, directed=False)
    assert bc[0] == pytest.approx(1.0)
    assert all(bc[i] == pytest.approx(0.0) for i in range(1, 5))
    # Diamond A->{B,C}->D: two equal shortest paths split the credit.
    diamond = adjacency_from_edges(
        [("A", "B", 1), ("A", "C", 1), ("B", "D", 1), ("C", "D", 1)])
    bc2 = betweenness_centrality(diamond, normalized=False)
    assert bc2["B"] == pytest.approx(0.5)
    assert bc2["C"] == pytest.approx(0.5)
    assert bc2["A"] == bc2["D"] == 0.0


def test_betweenness_weighted_prefers_cheap_route():
    # A-B-D costs 2, A-C-D costs 20: B takes all the A->D credit, and
    # also A->... pairs: raw B = 1 (only ordered pair A,D passes through).
    adj = adjacency_from_edges(
        [("A", "B", 1), ("B", "D", 1), ("A", "C", 10), ("C", "D", 10)])
    bc = betweenness_centrality(adj, normalized=False)
    assert bc["B"] == pytest.approx(1.0)
    assert bc["C"] == pytest.approx(0.0)
    with pytest.raises(ValueError):
        betweenness_centrality(adjacency_from_edges([("A", "B", 0)]))


def test_betweenness_undirected_path():
    # Undirected 1-2-3: node 2 serves the single pair {1,3} -> 1.0.
    adj = adjacency_from_edges([(1, 2, 1), (2, 3, 1)], directed=False)
    bc = betweenness_centrality(adj, directed=False)
    assert bc[2] == pytest.approx(1.0)
    assert bc[1] == bc[3] == 0.0


# ---------------------------------------------------------------------- fuzz
def test_assignment_fuzz_invariants():
    rng = random.Random(99)
    for _ in range(25):
        n = 6
        links = []
        for u in range(n):
            for v in range(n):
                if u < v and rng.random() < 0.5:
                    links.append((u, v, rng.uniform(2, 15), rng.uniform(400, 2000)))
        # Guarantee a spanning chain so 0 -> n-1 is reachable.
        links += [(i, i + 1, 10.0, 1000.0) for i in range(n - 1)]
        demand = {(0, n - 1): rng.uniform(500, 5000)}
        for result in (incremental_assignment(links, demand),
                       wardrop_equilibrium_msa(links, demand,
                                               max_iter=800, tolerance=1e-4)):
            flows, times = result["flows"], result["travel_times"]
            assert all(f >= 0 for f in flows)
            assert all(math.isfinite(t) for t in times)
            # Flow conservation at intermediate nodes.
            for node in range(1, n - 1):
                inflow = sum(f for (u, v, *_), f in zip(links, flows) if v == node)
                outflow = sum(f for (u, v, *_), f in zip(links, flows) if u == node)
                assert inflow == pytest.approx(outflow, abs=1e-6)
            # Origin outflow equals demand; TSTT is consistent.
            outflow0 = sum(f for (u, v, *_), f in zip(links, flows) if u == 0)
            assert outflow0 == pytest.approx(demand[(0, n - 1)], abs=1e-6)
            assert result["total_system_travel_time"] == pytest.approx(
                sum(f * t for f, t in zip(flows, times)))
        eq = wardrop_equilibrium_msa(links, demand, max_iter=800, tolerance=1e-4)
        assert eq["relative_gap"] >= 0.0
        # Equilibrium gap no worse than the incremental loading's gap.
        inc = incremental_assignment(links, demand)
        assert eq["relative_gap"] <= wardrop_gap(
            links, demand, inc["flows"])["relative_gap"] + 1e-9
