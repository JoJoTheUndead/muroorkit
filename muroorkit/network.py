"""Road-network graph and traffic-assignment screens -- preliminary.

Pure standard library.  Small, transparent tools for the network step of
a four-step style screening model:

* Dijkstra shortest paths on a directed weighted graph;
* Yen's algorithm for the ``k`` shortest *simple* (loopless) paths;
* all-or-nothing assignment of an OD demand matrix to shortest paths;
* incremental assignment under a BPR volume-delay function;
* Wardrop user equilibrium by the method of successive averages (MSA);
* weighted betweenness centrality (Brandes' algorithm);
* the classic Braess-paradox network, solved with the same equilibrium
  routine, as a worked demonstration that adding a link can make every
  traveller worse off.

Everything here is a *preliminary screening* model, in the spirit of the
rest of MuroorKit.  The algorithms are exact (Dijkstra, Yen, Brandes) or
convergent (MSA) **for the stated model**; the model itself is static,
deterministic and single-class: fixed demand, homogeneous travellers who
all minimise their own travel time, separable link costs (a link's time
depends only on its own flow), no queue spillback, no junction turning
penalties unless folded into link times, and no departure-time choice.
MSA is intended for small networks and teaching/screening use; large
networks want a proper assignment package (conjugate Frank-Wolfe,
origin-based algorithms, ...) and locally calibrated demand and
volume-delay functions before any design decision.

Representations
---------------
Generic graph: an adjacency mapping ``{node: [(neighbour, weight), ...]}``
(weights >= 0), built by hand or with :func:`adjacency_from_edges`.
Nodes may be any hashable (ints, strings, tuples, ...).

Assignment network: a list of *links*.  Each link is either a tuple
``(u, v, free_flow_time, capacity)`` (optionally ``+ (alpha, beta)``) or
a dict ``{"from": u, "to": v, "t0": ..., "capacity": ...}`` using the BPR
function ``t = t0 * (1 + alpha * (volume/capacity)**beta)`` with the
classic defaults ``alpha=0.15``, ``beta=4``.  A dict with ``intercept``
and ``slope`` instead gives an affine latency ``t = intercept +
slope * volume`` (used by the Braess demo, whose textbook form is
affine).  Parallel links between the same nodes are supported; flows are
returned as a list aligned with the input link order.

Demand: a mapping ``{(origin, destination): trips}`` or an iterable of
``(origin, destination, trips)`` triples; duplicate OD pairs are summed.

Units are whatever the caller uses consistently (e.g. minutes and
veh/h); names say ``_time`` / ``_trips`` rather than fixing a unit.
Invalid inputs raise ``ValueError``; an OD pair with positive demand but
no connecting path raises ``ValueError`` in assignment (demand is never
silently dropped).
"""
import heapq
import math

__all__ = [
    "adjacency_from_edges",
    "dijkstra",
    "shortest_path",
    "path_cost",
    "k_shortest_paths",
    "bpr_travel_time",
    "link_travel_time",
    "link_travel_times",
    "all_or_nothing",
    "incremental_assignment",
    "wardrop_gap",
    "wardrop_equilibrium_msa",
    "betweenness_centrality",
    "braess_network",
    "braess_paradox_demo",
]

_EPS = 1e-12


# ------------------------------------------------------------------ helpers
def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(name, value):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool)
             and math.isfinite(value), f"{name} must be a finite number")
    return float(value)


def _nonnegative(name, value):
    number = _finite(name, value)
    _require(number >= 0, f"{name} must be >= 0")
    return number


def _positive(name, value):
    number = _finite(name, value)
    _require(number > 0, f"{name} must be > 0")
    return number


def _count(name, value):
    _require(isinstance(value, int) and not isinstance(value, bool)
             and value >= 1, f"{name} must be an integer >= 1")
    return value


# ------------------------------------------------------------- generic graph
def adjacency_from_edges(edges, directed=True):
    """Build ``{node: [(neighbour, weight), ...]}`` from ``(u, v, w)`` edges.

    Every endpoint appears as a key (sinks map to ``[]``).  With
    ``directed=False`` each edge is added in both directions.  Weights
    must be finite and >= 0 (Dijkstra's requirement).
    """
    adj = {}
    for edge in edges:
        try:
            u, v, w = edge
        except (TypeError, ValueError):
            raise ValueError("each edge must be a (u, v, weight) triple") from None
        weight = _nonnegative("edge weight", w)
        adj.setdefault(u, []).append((v, weight))
        adj.setdefault(v, [])
        if not directed:
            adj[v].append((u, weight))
    return adj


def _validate_adjacency(adj):
    _require(hasattr(adj, "items"), "adjacency must be a mapping node -> [(neighbour, weight), ...]")
    graph = {}
    for node, neighbours in adj.items():
        entries = []
        for item in neighbours:
            try:
                neighbour, weight = item
            except (TypeError, ValueError):
                raise ValueError("adjacency entries must be (neighbour, weight) pairs") from None
            entries.append((neighbour, _nonnegative("edge weight", weight)))
        graph[node] = entries
    for entries in list(graph.values()):
        for neighbour, _ in entries:
            graph.setdefault(neighbour, [])
    return graph


def dijkstra(adj, source):
    """Shortest distances from ``source``: ``(dist, prev)`` dicts.

    ``dist`` covers every node in the graph (``math.inf`` if unreachable);
    ``prev[node]`` is the previous node on one shortest path (``None`` for
    the source and for unreachable nodes).  Ties are broken by adjacency
    order, so results are deterministic for a given input ordering.
    """
    graph = _validate_adjacency(adj)
    _require(source in graph, f"source {source!r} is not in the graph")
    dist = {node: math.inf for node in graph}
    prev = {node: None for node in graph}
    dist[source] = 0.0
    counter = 0
    heap = [(0.0, counter, source)]
    settled = set()
    while heap:
        d, _, node = heapq.heappop(heap)
        if node in settled:
            continue
        settled.add(node)
        for neighbour, weight in graph[node]:
            nd = d + weight
            if nd < dist[neighbour] - _EPS:
                dist[neighbour] = nd
                prev[neighbour] = node
                counter += 1
                heapq.heappush(heap, (nd, counter, neighbour))
    return dist, prev


def _reconstruct(prev, source, target):
    path = [target]
    while path[-1] != source:
        node = prev[path[-1]]
        if node is None:
            return []
        path.append(node)
    path.reverse()
    return path


def shortest_path(adj, source, target):
    """``(path, cost)`` for one shortest directed path source -> target.

    ``path`` includes both endpoints.  Unreachable: ``([], math.inf)``.
    ``source == target``: ``([source], 0.0)``.
    """
    graph = _validate_adjacency(adj)
    _require(source in graph, f"source {source!r} is not in the graph")
    _require(target in graph, f"target {target!r} is not in the graph")
    if source == target:
        return [source], 0.0
    dist, prev = dijkstra(graph, source)
    if math.isinf(dist[target]):
        return [], math.inf
    return _reconstruct(prev, source, target), dist[target]


def path_cost(adj, path):
    """Total weight of ``path`` (cheapest parallel edge per step).

    Raises ``ValueError`` if a consecutive pair has no connecting edge.
    A single-node path costs 0.
    """
    graph = _validate_adjacency(adj)
    path = list(path)
    _require(len(path) >= 1, "path must contain at least one node")
    total = 0.0
    for u, v in zip(path, path[1:]):
        weights = [w for nbr, w in graph.get(u, []) if nbr == v]
        _require(weights, f"no edge {u!r} -> {v!r} in the graph")
        total += min(weights)
    return total


def k_shortest_paths(adj, source, target, k):
    """Yen's algorithm: up to ``k`` shortest simple paths, cheapest first.

    Returns a list of ``(path, cost)`` with distinct node sequences in
    non-decreasing cost order; fewer than ``k`` if the graph has fewer
    simple source-target paths, ``[]`` if unreachable.  Assumes a simple
    graph (with parallel edges the cheapest is used, via :func:`path_cost`,
    and removing an edge removes all parallels for that step).
    """
    _count("k", k)
    graph = _validate_adjacency(adj)
    _require(source in graph, f"source {source!r} is not in the graph")
    _require(target in graph, f"target {target!r} is not in the graph")
    if source == target:
        return [([source], 0.0)]
    first_path, first_cost = shortest_path(graph, source, target)
    if not first_path:
        return []
    accepted = [(first_path, first_cost)]
    accepted_set = {tuple(first_path)}
    candidates = []          # heap of (cost, counter, path)
    candidate_set = set()
    counter = 0
    for _ in range(k - 1):
        prev_path = accepted[-1][0]
        for i in range(len(prev_path) - 1):
            root = prev_path[:i + 1]
            spur = prev_path[i]
            removed_edges = set()
            for path, _cost in accepted:
                if len(path) > i + 1 and path[:i + 1] == root:
                    removed_edges.add((path[i], path[i + 1]))
            removed_nodes = set(root[:-1])
            filtered = {
                node: [(nbr, w) for nbr, w in entries
                       if nbr not in removed_nodes
                       and (node, nbr) not in removed_edges]
                for node, entries in graph.items() if node not in removed_nodes
            }
            spur_path, _spur_cost = shortest_path(filtered, spur, target)
            if not spur_path:
                continue
            total_path = root[:-1] + spur_path
            key = tuple(total_path)
            if key in accepted_set or key in candidate_set:
                continue
            counter += 1
            heapq.heappush(candidates, (path_cost(graph, total_path), counter, total_path))
            candidate_set.add(key)
        if not candidates:
            break
        cost, _, path = heapq.heappop(candidates)
        candidate_set.discard(tuple(path))
        accepted.append((path, cost))
        accepted_set.add(tuple(path))
    return accepted


# --------------------------------------------------------------------- links
def bpr_travel_time(free_flow_time, volume, capacity, alpha=0.15, beta=4.0):
    """BPR volume-delay: ``t0 * (1 + alpha * (volume/capacity)**beta)``."""
    t0 = _nonnegative("free_flow_time", free_flow_time)
    v = _nonnegative("volume", volume)
    c = _positive("capacity", capacity)
    a = _nonnegative("alpha", alpha)
    b = _positive("beta", beta)
    return t0 * (1.0 + a * (v / c) ** b)


def _pick(mapping, names, default=None, required=False, what="value"):
    for name in names:
        if name in mapping:
            return mapping[name]
    if required:
        raise ValueError(f"link dict is missing {what} (one of {names})")
    return default


def _normalize_link(link):
    """Return a dict with u, v, kind ('bpr'/'affine') and its parameters."""
    if isinstance(link, dict):
        u = _pick(link, ("from", "u", "origin"), required=True, what="origin node")
        v = _pick(link, ("to", "v", "destination"), required=True, what="destination node")
        if "slope" in link or "intercept" in link:
            return {"u": u, "v": v, "kind": "affine",
                    "intercept": _nonnegative("intercept", link.get("intercept", 0.0)),
                    "slope": _nonnegative("slope", link.get("slope", 0.0)),
                    "capacity": math.inf}
        return {"u": u, "v": v, "kind": "bpr",
                "t0": _nonnegative("t0", _pick(
                    link, ("t0", "free_flow_time", "free_flow_time_min"),
                    required=True, what="free-flow time")),
                "capacity": _positive("capacity", _pick(
                    link, ("capacity", "capacity_veh_per_h"),
                    required=True, what="capacity")),
                "alpha": _nonnegative("alpha", link.get("alpha", 0.15)),
                "beta": _positive("beta", link.get("beta", 4.0))}
    try:
        items = tuple(link)
    except TypeError:
        raise ValueError("each link must be a tuple or a dict") from None
    _require(len(items) in (4, 6),
             "link tuples must be (u, v, free_flow_time, capacity[, alpha, beta])")
    u, v, t0, capacity = items[:4]
    alpha, beta = items[4:] if len(items) == 6 else (0.15, 4.0)
    return {"u": u, "v": v, "kind": "bpr",
            "t0": _nonnegative("free_flow_time", t0),
            "capacity": _positive("capacity", capacity),
            "alpha": _nonnegative("alpha", alpha),
            "beta": _positive("beta", beta)}


def _normalize_links(links):
    links = list(links)
    _require(len(links) >= 1, "at least one link is required")
    return [_normalize_link(link) for link in links]


def _time_of(link, volume):
    if link["kind"] == "affine":
        return link["intercept"] + link["slope"] * volume
    return bpr_travel_time(link["t0"], volume, link["capacity"],
                           link["alpha"], link["beta"])


def _free_flow_time(link):
    return link["intercept"] if link["kind"] == "affine" else link["t0"]


def link_travel_time(link, volume):
    """Travel time of one link (tuple or dict form) at ``volume``."""
    return _time_of(_normalize_link(link), _nonnegative("volume", volume))


def link_travel_times(links, flows):
    """Travel time of every link at the given flows (aligned lists)."""
    norm = _normalize_links(links)
    flows = list(flows)
    _require(len(flows) == len(norm), "flows must align with links")
    return [_time_of(link, _nonnegative("flow", f)) for link, f in zip(norm, flows)]


def _normalize_demands(demands):
    """Return [(origin, destination, trips), ...] with duplicates summed."""
    if hasattr(demands, "items"):
        items = []
        for key, trips in demands.items():
            try:
                origin, destination = key
            except (TypeError, ValueError):
                raise ValueError("demand keys must be (origin, destination)") from None
            items.append((origin, destination, trips))
    else:
        items = []
        for entry in demands:
            try:
                origin, destination, trips = entry
            except (TypeError, ValueError):
                raise ValueError("demands must be (origin, destination, trips)") from None
            items.append((origin, destination, trips))
    merged = {}
    order = []
    for origin, destination, trips in items:
        trips = _nonnegative("demand trips", trips)
        key = (origin, destination)
        if key not in merged:
            merged[key] = 0.0
            order.append(key)
        merged[key] += trips
    return [(o, d, merged[(o, d)]) for o, d in order]


# ---------------------------------------------------------------- assignment
def _aon(norm_links, demand_list, times):
    """All-or-nothing loading at fixed link ``times``.

    Returns (flows, assignments).  Dijkstra runs on the link graph so
    parallel links stay distinct; ties go to the earliest-listed link.
    """
    adjacency = {}
    for idx, link in enumerate(norm_links):
        adjacency.setdefault(link["u"], []).append((link["v"], times[idx], idx))
        adjacency.setdefault(link["v"], [])
    flows = [0.0] * len(norm_links)
    assignments = []
    # Cache one Dijkstra tree per origin.
    trees = {}
    for origin, destination, trips in demand_list:
        if origin == destination:
            assignments.append({"origin": origin, "destination": destination,
                                "demand": trips, "path": [origin],
                                "link_indices": [], "cost": 0.0})
            continue
        if origin not in trees:
            dist = {node: math.inf for node in adjacency}
            prev = {}            # node -> (previous node, link index)
            if origin in adjacency:
                dist[origin] = 0.0
                counter = 0
                heap = [(0.0, counter, origin)]
                settled = set()
                while heap:
                    d, _, node = heapq.heappop(heap)
                    if node in settled:
                        continue
                    settled.add(node)
                    for neighbour, weight, idx in adjacency[node]:
                        nd = d + weight
                        if nd < dist[neighbour] - _EPS:
                            dist[neighbour] = nd
                            prev[neighbour] = (node, idx)
                            counter += 1
                            heapq.heappush(heap, (nd, counter, neighbour))
            trees[origin] = (dist, prev)
        dist, prev = trees[origin]
        cost = dist.get(destination, math.inf)
        if math.isinf(cost):
            _require(trips == 0,
                     f"no path {origin!r} -> {destination!r} for demand {trips}")
            assignments.append({"origin": origin, "destination": destination,
                                "demand": trips, "path": [],
                                "link_indices": [], "cost": math.inf})
            continue
        path = [destination]
        link_indices = []
        while path[-1] != origin:
            previous, idx = prev[path[-1]]
            link_indices.append(idx)
            path.append(previous)
        path.reverse()
        link_indices.reverse()
        for idx in link_indices:
            flows[idx] += trips
        assignments.append({"origin": origin, "destination": destination,
                            "demand": trips, "path": path,
                            "link_indices": link_indices, "cost": cost})
    return flows, assignments


def _result(norm_links, flows, times, demand_list, assignments, method, extra=None):
    total_demand = sum(trips for _, _, trips in demand_list)
    tstt = sum(f * t for f, t in zip(flows, times))
    result = {
        "method": method,
        "flows": list(flows),
        "travel_times": list(times),
        "volume_capacity": [
            (f / link["capacity"]) if math.isfinite(link["capacity"]) else None
            for f, link in zip(flows, norm_links)],
        "assignments": assignments,
        "total_demand": total_demand,
        "total_system_travel_time": tstt,
        "average_travel_time": (tstt / total_demand) if total_demand > 0 else 0.0,
    }
    if extra:
        result.update(extra)
    return result


def all_or_nothing(links, demands, travel_times=None):
    """Assign every OD demand entirely to its shortest path.

    Shortest paths use ``travel_times`` if given (aligned with ``links``),
    else free-flow times.  ``total_system_travel_time`` is evaluated at
    those same times.  Returns flows, times, v/c, per-OD assignments
    (path + link indices + cost) and totals.
    """
    norm = _normalize_links(links)
    demand_list = _normalize_demands(demands)
    if travel_times is None:
        times = [_free_flow_time(link) for link in norm]
    else:
        times = [_nonnegative("travel_time", t) for t in travel_times]
        _require(len(times) == len(norm), "travel_times must align with links")
    flows, assignments = _aon(norm, demand_list, times)
    return _result(norm, flows, times, demand_list, assignments, "all_or_nothing")


def incremental_assignment(links, demands, fractions=(0.4, 0.3, 0.2, 0.1)):
    """Incremental assignment: load demand in fixed fractions.

    Each increment is loaded all-or-nothing at the travel times produced
    by the flow accumulated so far (BPR / affine), then added in.
    ``fractions`` must be non-negative and sum to 1.  Final travel times
    and totals are evaluated at the final flows.  The result also carries
    ``stage_flows``: the cumulative flow snapshot after each increment.
    """
    norm = _normalize_links(links)
    demand_list = _normalize_demands(demands)
    fractions = [_nonnegative("fraction", f) for f in fractions]
    _require(len(fractions) >= 1, "at least one increment is required")
    _require(abs(sum(fractions) - 1.0) <= 1e-9, "fractions must sum to 1")
    flows = [0.0] * len(norm)
    stage_flows = []
    assignments = []
    for fraction in fractions:
        times = [_time_of(link, f) for link, f in zip(norm, flows)]
        scaled = [(o, d, trips * fraction) for o, d, trips in demand_list]
        increment, assignments = _aon(norm, scaled, times)
        flows = [f + inc for f, inc in zip(flows, increment)]
        stage_flows.append(list(flows))
    final_times = [_time_of(link, f) for link, f in zip(norm, flows)]
    return _result(norm, flows, final_times, demand_list, assignments,
                   "incremental",
                   {"fractions": list(fractions), "stage_flows": stage_flows})


def _gap(norm, demand_list, flows):
    """(relative gap, tstt, shortest-path total, times, assignments)."""
    times = [_time_of(link, f) for link, f in zip(norm, flows)]
    _aux, assignments = _aon(norm, demand_list, times)
    tstt = sum(f * t for f, t in zip(flows, times))
    shortest_total = sum(a["demand"] * a["cost"] for a in assignments
                         if a["demand"] > 0)
    if tstt <= 0:
        gap = 0.0
    else:
        gap = max(0.0, (tstt - shortest_total) / tstt)
    return gap, tstt, shortest_total, times, assignments


def wardrop_gap(links, demands, flows):
    """How far ``flows`` are from Wardrop equilibrium (relative gap).

    ``relative_gap = (TSTT - sum over OD of demand * shortest time) / TSTT``
    at the times implied by ``flows``; 0 at equilibrium.  Also returns the
    two totals and the excess (total time travellers could save by all
    switching to today's shortest paths -- an upper bound on disequilibrium,
    not an achievable saving, since switching changes the times).
    """
    norm = _normalize_links(links)
    demand_list = _normalize_demands(demands)
    flows = [_nonnegative("flow", f) for f in flows]
    _require(len(flows) == len(norm), "flows must align with links")
    gap, tstt, shortest_total, times, _assignments = _gap(norm, demand_list, flows)
    return {"relative_gap": gap,
            "total_system_travel_time": tstt,
            "shortest_path_total": shortest_total,
            "excess_travel_time": tstt - shortest_total,
            "travel_times": times}


def wardrop_equilibrium_msa(links, demands, max_iter=1000, tolerance=1e-6):
    """Wardrop user equilibrium by the method of successive averages.

    Starts from the free-flow all-or-nothing loading; each iteration
    computes travel times at the current flows, loads an auxiliary
    all-or-nothing solution at those times, and moves the flows a step
    ``1/(iteration+1)`` toward it.  Stops when the relative gap (see
    :func:`wardrop_gap`) is <= ``tolerance`` or after ``max_iter``
    all-or-nothing evaluations; ``converged`` says which happened --
    check it, MSA's gap decays slowly (roughly like 1/iterations).
    Intended for small networks.
    """
    _count("max_iter", max_iter)
    tolerance = _nonnegative("tolerance", tolerance)
    _require(tolerance < 1, "tolerance must be < 1")
    norm = _normalize_links(links)
    demand_list = _normalize_demands(demands)
    free_times = [_free_flow_time(link) for link in norm]
    flows, _assignments = _aon(norm, demand_list, free_times)
    gap = math.inf
    times = free_times
    assignments = _assignments
    converged = False
    iteration = 0
    for iteration in range(1, max_iter + 1):
        gap, _tstt, _shortest, times, assignments = _gap(norm, demand_list, flows)
        if gap <= tolerance:
            converged = True
            break
        if iteration == max_iter:
            break
        aux, _aux_assignments = _aon(norm, demand_list, times)
        step = 1.0 / (iteration + 1)
        flows = [f + step * (a - f) for f, a in zip(flows, aux)]
    return _result(norm, flows, times, demand_list, assignments,
                   "wardrop_msa",
                   {"iterations": iteration, "converged": converged,
                    "relative_gap": gap, "tolerance": tolerance})


# --------------------------------------------------------------- centrality
def betweenness_centrality(adj, normalized=True, directed=True):
    """Weighted betweenness centrality (Brandes), endpoints excluded.

    For each node, the sum over ordered pairs (s, t), s != node != t, of
    the fraction of shortest s->t paths passing through the node.  The
    adjacency is taken as directed arcs; for an undirected network pass
    both directions (see ``adjacency_from_edges(..., directed=False)``)
    and ``directed=False``, which halves the raw count and uses the
    undirected normalisation.  Normalised values divide by
    ``(n-1)(n-2)`` (directed) so a directed star centre scores 1.
    Edge weights must be > 0 (zero-weight ties make path counting
    ill-defined here).
    """
    graph = _validate_adjacency(adj)
    for entries in graph.values():
        for _nbr, weight in entries:
            _require(weight > 0, "betweenness requires strictly positive weights")
    centrality = {node: 0.0 for node in graph}
    for source in graph:
        # Dijkstra recording predecessor lists and shortest-path counts.
        dist = {node: math.inf for node in graph}
        sigma = {node: 0.0 for node in graph}
        pred = {node: [] for node in graph}
        dist[source] = 0.0
        sigma[source] = 1.0
        counter = 0
        heap = [(0.0, counter, source)]
        stack = []
        settled = set()
        while heap:
            d, _, node = heapq.heappop(heap)
            if node in settled:
                continue
            settled.add(node)
            stack.append(node)
            for neighbour, weight in graph[node]:
                nd = d + weight
                if nd < dist[neighbour] - _EPS:
                    dist[neighbour] = nd
                    sigma[neighbour] = sigma[node]
                    pred[neighbour] = [node]
                    counter += 1
                    heapq.heappush(heap, (nd, counter, neighbour))
                elif abs(nd - dist[neighbour]) <= _EPS and neighbour not in settled:
                    sigma[neighbour] += sigma[node]
                    pred[neighbour].append(node)
        delta = {node: 0.0 for node in graph}
        for node in reversed(stack):
            for predecessor in pred[node]:
                if sigma[node] > 0:
                    delta[predecessor] += (sigma[predecessor] / sigma[node]) * (1.0 + delta[node])
            if node != source:
                centrality[node] += delta[node]
    if not directed:
        centrality = {node: value / 2.0 for node, value in centrality.items()}
    if normalized:
        n = len(graph)
        if n > 2:
            scale = (n - 1) * (n - 2)
            if not directed:
                scale /= 2.0
            centrality = {node: value / scale for node, value in centrality.items()}
    return centrality


# -------------------------------------------------------------------- Braess
def braess_network(with_cross_link=True, demand=4000.0):
    """The classic Braess network (times in minutes, demand in veh/h).

    ``S -> A`` and ``B -> T`` take ``volume/100`` minutes; ``S -> B`` and
    ``A -> T`` take a constant 45; the optional cross link ``A -> B``
    takes 0.  At the textbook demand of 4000 the equilibrium travel time
    is 65 min without the cross link and 80 min with it.
    """
    demand = _nonnegative("demand", demand)
    links = [
        {"from": "S", "to": "A", "intercept": 0.0, "slope": 0.01},
        {"from": "A", "to": "T", "intercept": 45.0, "slope": 0.0},
        {"from": "S", "to": "B", "intercept": 45.0, "slope": 0.0},
        {"from": "B", "to": "T", "intercept": 0.0, "slope": 0.01},
    ]
    if with_cross_link:
        links.append({"from": "A", "to": "B", "intercept": 0.0, "slope": 0.0})
    return {"links": links, "demands": {("S", "T"): demand},
            "origin": "S", "destination": "T",
            "with_cross_link": bool(with_cross_link)}


def braess_paradox_demo(demand=4000.0, max_iter=10000, tolerance=1e-7):
    """Solve the Braess network with and without the cross link.

    Returns both equilibrium results plus the equilibrium travel time in
    each case, the increase caused by the extra link, and ``paradox``:
    whether adding the link made travellers worse off.  At the textbook
    demand 4000: 65 -> 80 min (paradox).  At low demand there is no
    paradox -- the cross link genuinely helps -- which the demo also
    shows honestly if called with a small ``demand``.
    """
    results = {}
    for label, with_cross in (("without_cross_link", False),
                              ("with_cross_link", True)):
        net = braess_network(with_cross_link=with_cross, demand=demand)
        results[label] = wardrop_equilibrium_msa(
            net["links"], net["demands"], max_iter=max_iter, tolerance=tolerance)
    without = results["without_cross_link"]["average_travel_time"]
    with_ = results["with_cross_link"]["average_travel_time"]
    return {
        "demand": _nonnegative("demand", demand),
        "travel_time_without_cross_link_min": without,
        "travel_time_with_cross_link_min": with_,
        "increase_min": with_ - without,
        "paradox": with_ > without + 1e-9,
        "without_cross_link": results["without_cross_link"],
        "with_cross_link": results["with_cross_link"],
    }
