"""Hard tests for muroorkit.gis_tools: exact spherical values, inverses,
monotonicity, boundary conventions and seeded fuzz invariants."""
import math
import random

import pytest

from muroorkit import gis_tools as g

R = g.EARTH_RADIUS_M
DEG_M = R * math.pi / 180.0  # metres per degree on the sphere
RIYADH = (24.7136, 46.6753)
JEDDAH = (21.4858, 39.1925)


# --------------------------------------------------------------- haversine
def test_haversine_exact_cases():
    assert g.haversine_distance_m(24.7, 46.7, 24.7, 46.7) == 0.0
    # One degree along the equator / along a meridian.
    assert g.haversine_distance_m(0, 0, 0, 1) == pytest.approx(DEG_M)
    assert g.haversine_distance_m(0, 0, 1, 0) == pytest.approx(DEG_M)
    assert g.haversine_distance_m(60, 10, 61, 10) == pytest.approx(DEG_M)
    # A degree of longitude shrinks with cos(lat): at 60N it is ~half.
    d60 = g.haversine_distance_m(60, 0, 60, 1)
    assert d60 == pytest.approx(DEG_M * math.cos(math.radians(60)),
                                rel=1e-4)
    # Antipodes and quarter circumference.
    assert g.haversine_distance_m(0, 0, 0, 180) == pytest.approx(math.pi * R)
    assert g.haversine_distance_m(90, 0, -90, 0) == pytest.approx(math.pi * R)
    assert g.haversine_distance_m(0, 0, 90, 0) == pytest.approx(
        math.pi * R / 2)
    # Symmetry and km wrapper.
    d = g.haversine_distance_m(*RIYADH, *JEDDAH)
    assert d == pytest.approx(g.haversine_distance_m(*JEDDAH, *RIYADH))
    assert g.haversine_distance_km(*RIYADH, *JEDDAH) == pytest.approx(d / 1000)
    # Riyadh-Jeddah crow-flies is roughly 845 km on this sphere.
    assert 830_000 < d < 860_000
    # Custom radius scales linearly.
    assert g.haversine_distance_m(0, 0, 0, 1, earth_radius_m=1000) \
        == pytest.approx(1000 * math.pi / 180)


def test_haversine_validation():
    for bad in [(91, 0, 0, 0), (0, 181, 0, 0), (0, 0, -90.1, 0),
                (float("nan"), 0, 0, 0), (0, 0, 0, float("inf")),
                (True, 0, 0, 0), ("24", 0, 0, 0)]:
        with pytest.raises(ValueError):
            g.haversine_distance_m(*bad)
    with pytest.raises(ValueError):
        g.haversine_distance_m(0, 0, 0, 1, earth_radius_m=0)


# ----------------------------------------------------------------- bearing
def test_bearing_cardinal_and_known():
    assert g.initial_bearing_deg(0, 0, 1, 0) == pytest.approx(0.0)
    assert g.initial_bearing_deg(0, 0, 0, 1) == pytest.approx(90.0)
    assert g.initial_bearing_deg(0, 0, -1, 0) == pytest.approx(180.0)
    assert g.initial_bearing_deg(0, 0, 0, -1) == pytest.approx(270.0)
    # Riyadh -> Jeddah heads west-southwest.
    b = g.initial_bearing_deg(*RIYADH, *JEDDAH)
    assert 240 < b < 255
    # Along the equator eastbound, initial == final bearing.
    assert g.final_bearing_deg(0, 0, 0, 10) == pytest.approx(90.0)
    # Off the equator they differ, and final(1->2) is reverse of
    # initial(2->1) by construction.
    assert g.final_bearing_deg(*RIYADH, *JEDDAH) == pytest.approx(
        (g.initial_bearing_deg(*JEDDAH, *RIYADH) + 180) % 360)
    assert g.final_bearing_deg(*RIYADH, *JEDDAH) != pytest.approx(b, abs=0.1)
    with pytest.raises(ValueError):
        g.initial_bearing_deg(24.7, 46.7, 24.7, 46.7)


def test_destination_and_midpoint_inverses():
    dest = g.destination_point(*RIYADH, 246.38, 845_102)
    assert g.haversine_distance_m(*RIYADH, dest["lat"], dest["lon"]) \
        == pytest.approx(845_102, rel=1e-9)
    assert g.initial_bearing_deg(*RIYADH, dest["lat"], dest["lon"]) \
        == pytest.approx(246.38, abs=1e-6)
    # One degree east along the equator; zero distance stays put;
    # bearing wraps.
    d = g.destination_point(0, 0, 90, DEG_M)
    assert d["lat"] == pytest.approx(0.0, abs=1e-9)
    assert d["lon"] == pytest.approx(1.0)
    d0 = g.destination_point(*RIYADH, 450, 0)
    assert d0["lat"] == pytest.approx(RIYADH[0])
    assert d0["lon"] == pytest.approx(RIYADH[1])
    assert d0["bearing_deg"] == 90.0
    # Crossing the antimeridian normalises longitude.
    d = g.destination_point(0, 179.5, 90, DEG_M)
    assert d["lon"] == pytest.approx(-179.5)
    with pytest.raises(ValueError):
        g.destination_point(0, 0, 90, -1)

    mid = g.midpoint(0, 0, 0, 2)
    assert mid["lat"] == pytest.approx(0.0) and mid["lon"] == pytest.approx(1.0)
    # Antimeridian midpoint lands near +/-180, not near 0.
    mid = g.midpoint(0, 179, 0, -179)
    assert abs(mid["lon"]) == pytest.approx(180.0)
    # Midpoint is equidistant from both ends.
    mid = g.midpoint(*RIYADH, *JEDDAH)
    assert g.haversine_distance_m(*RIYADH, mid["lat"], mid["lon"]) \
        == pytest.approx(
            g.haversine_distance_m(*JEDDAH, mid["lat"], mid["lon"]),
            rel=1e-9)


def test_cross_track_and_point_to_segment():
    # Point 1 degree north of an eastbound equatorial path: left of
    # travel, so negative, magnitude one degree.
    assert g.cross_track_distance_m(1, 1, 0, 0, 0, 2) \
        == pytest.approx(-DEG_M, rel=1e-6)
    assert g.cross_track_distance_m(-1, 1, 0, 0, 0, 2) \
        == pytest.approx(DEG_M, rel=1e-6)
    assert g.cross_track_distance_m(0, 1, 0, 0, 0, 2) == pytest.approx(0.0)
    assert g.cross_track_distance_m(0, 0, 0, 0, 0, 2) == 0.0

    # Midpoint of a segment: zero distance, fraction 1/2.
    r = g.point_to_segment_distance_m(24.72, 46.68,
                                      24.71, 46.67, 24.73, 46.69)
    assert r["distance_m"] == pytest.approx(0.0, abs=1e-6)
    assert r["fraction_along_segment"] == pytest.approx(0.5)
    # Beyond the end: clamps to the endpoint.
    r = g.point_to_segment_distance_m(0, 3, 0, 0, 0, 1)
    assert r["fraction_along_segment"] == 1.0
    assert r["distance_m"] == pytest.approx(2 * DEG_M, rel=1e-6)
    assert r["closest_lon"] == pytest.approx(1.0)
    # Perpendicular offset from an equatorial segment.
    r = g.point_to_segment_distance_m(1, 0.5, 0, 0, 0, 1)
    assert r["distance_m"] == pytest.approx(DEG_M, rel=1e-6)
    # Degenerate segment behaves like a point.
    r = g.point_to_segment_distance_m(0, 1, 0, 0, 0, 0)
    assert r["distance_m"] == pytest.approx(DEG_M, rel=1e-6)
    assert r["fraction_along_segment"] == 0.0


# ------------------------------------------------------------------ buffer
def test_buffer_area_approx():
    r = g.buffer_area_approx(500)
    assert r["planar_area_m2"] == pytest.approx(math.pi * 500 ** 2)
    # Spherical cap is slightly SMALLER than flat pi r^2, negligibly so
    # at walk-catchment scale.
    assert r["spherical_cap_area_m2"] < r["planar_area_m2"]
    assert r["planar_relative_error"] < 1e-6
    assert r["area_km2"] == pytest.approx(
        r["spherical_cap_area_m2"] / 1e6)
    assert r["circumference_m"] == pytest.approx(2 * math.pi * 500)
    # Doubling radius quadruples (flat) area; error grows with radius.
    assert g.buffer_area_approx(1000)["planar_area_m2"] \
        == pytest.approx(4 * r["planar_area_m2"])
    assert g.buffer_area_approx(500_000)["planar_relative_error"] \
        > g.buffer_area_approx(50_000)["planar_relative_error"] > 0
    assert g.buffer_area_approx(0)["spherical_cap_area_m2"] == 0.0
    with pytest.raises(ValueError):
        g.buffer_area_approx(-1)
    with pytest.raises(ValueError):
        g.buffer_area_approx(math.pi * R + 1)


def test_buffer_polygon_vertices_on_circle():
    poly = g.buffer_polygon(*RIYADH, 1000, n_vertices=36)
    assert len(poly) == 36
    for lat, lon in poly:
        assert g.haversine_distance_m(*RIYADH, lat, lon) \
            == pytest.approx(1000, rel=1e-9)
    # Polygon area approaches the circle area from below as vertices grow.
    area36 = g.polygon_area_m2(poly)
    area360 = g.polygon_area_m2(g.buffer_polygon(*RIYADH, 1000,
                                                 n_vertices=360))
    circle = g.buffer_area_approx(1000)["spherical_cap_area_m2"]
    assert area36 < area360 <= circle * 1.0001
    assert area360 == pytest.approx(circle, rel=1e-3)
    assert g.point_in_polygon(*RIYADH, poly) is True
    with pytest.raises(ValueError):
        g.buffer_polygon(*RIYADH, 1000, n_vertices=2)


# ----------------------------------------------------------------- polygon
SQUARE = [(0, 0), (0, 2), (2, 2), (2, 0)]  # (lat, lon)


def test_point_in_polygon():
    assert g.point_in_polygon(1, 1, SQUARE) is True
    assert g.point_in_polygon(3, 1, SQUARE) is False
    assert g.point_in_polygon(1, -0.5, SQUARE) is False
    # Boundary convention, both ways; vertex counts as boundary.
    assert g.point_in_polygon(0, 1, SQUARE) is True
    assert g.point_in_polygon(0, 1, SQUARE, include_boundary=False) is False
    assert g.point_in_polygon(2, 2, SQUARE) is True
    assert g.point_in_polygon(2, 2, SQUARE, include_boundary=False) is False
    # Closed ring (first vertex repeated) behaves identically.
    assert g.point_in_polygon(1, 1, SQUARE + [SQUARE[0]]) is True
    # Concave polygon: the notch is outside.
    concave = [(0, 0), (0, 4), (4, 4), (4, 0), (2, 2)]
    assert g.point_in_polygon(1, 2, concave) is True
    assert g.point_in_polygon(2, 0.5, concave) is False
    with pytest.raises(ValueError):
        g.point_in_polygon(1, 1, [(0, 0), (1, 1)])
    with pytest.raises(ValueError):
        g.point_in_polygon(1, 1, [(0, 0), (0, 0), (1, 1)])


def test_polygon_area_perimeter_centroid():
    unit = [(0, 0), (0, 1), (1, 1), (1, 0)]
    # 1x1 degree at the equator: just under DEG_M^2 (longitude lines
    # converge slightly), orientation-independent.
    area = g.polygon_area_m2(unit)
    assert area == pytest.approx(DEG_M ** 2, rel=1e-3)
    assert area < DEG_M ** 2
    assert g.polygon_area_m2(list(reversed(unit))) == pytest.approx(area)
    # Same degree box at 60N has about half the area.
    north = [(60, 0), (60, 1), (61, 1), (61, 0)]
    assert g.polygon_area_m2(north) == pytest.approx(area / 2, rel=0.02)
    # Perimeter: two meridian degrees + two (shrinking) parallel edges.
    per = g.polygon_perimeter_m(unit)
    assert 3.99 * DEG_M < per < 4.0 * DEG_M
    c = g.polygon_centroid(SQUARE)
    assert c["lat"] == pytest.approx(1.0) and c["lon"] == pytest.approx(1.0)
    # Triangle centroid is the vertex average.
    c = g.polygon_centroid([(0, 0), (0, 3), (3, 0)])
    assert c["lat"] == pytest.approx(1.0) and c["lon"] == pytest.approx(1.0)
    # Collinear ring: centroid falls back to the vertex average.
    c = g.polygon_centroid([(0, 0), (0, 1), (0, 2)])
    assert c["lat"] == pytest.approx(0.0) and c["lon"] == pytest.approx(1.0)


# ---------------------------------------------------------------- polyline
def test_polyline_and_road_length():
    # Two equatorial degrees in two segments; duplicate vertex adds 0.
    pts = [(0, 0), (0, 1), (0, 1), (0, 2)]
    assert g.polyline_length_m(pts) == pytest.approx(2 * DEG_M)
    assert g.polyline_length_m([(24.7, 46.7)]) == 0.0
    road = g.road_length_from_polyline(pts)
    assert road["length_m"] == pytest.approx(2 * DEG_M)
    assert road["length_km"] == pytest.approx(2 * DEG_M / 1000)
    assert road["segment_lengths_m"] == pytest.approx([DEG_M, 0.0, DEG_M])
    assert road["n_vertices"] == 4 and road["n_segments"] == 3
    assert road["longest_segment_m"] == pytest.approx(DEG_M)
    assert road["mean_segment_m"] == pytest.approx(2 * DEG_M / 3)
    with pytest.raises(ValueError):
        g.road_length_from_polyline([(0, 0)])
    with pytest.raises(ValueError):
        g.polyline_length_m([])
    with pytest.raises(ValueError):
        g.polyline_length_m([(0, 0), (95, 0)])


def test_route_summary_sinuosity():
    straight = g.route_summary([(0, 0), (0, 1), (0, 2)])
    assert straight["sinuosity"] == pytest.approx(1.0)
    # Right-angle detour: 2 degrees of road for sqrt-ish diagonal.
    detour = g.route_summary([(0, 0), (1, 0), (1, 1)])
    assert detour["length_m"] == pytest.approx(2 * DEG_M, rel=1e-4)
    assert detour["sinuosity"] > 1.4
    assert detour["straight_line_m"] < detour["length_m"]
    # Closed loop: sinuosity undefined, reported as None.
    loop = g.route_summary([(0, 0), (0, 1), (1, 1), (0, 0)])
    assert loop["straight_line_m"] == 0.0
    assert loop["sinuosity"] is None
    assert loop["start"] == loop["end"] == (0.0, 0.0)


def test_bounding_box():
    box = g.bounding_box([RIYADH, JEDDAH, (26.4, 50.1)])
    assert box["min_lat"] == pytest.approx(JEDDAH[0])
    assert box["max_lat"] == pytest.approx(26.4)
    assert box["min_lon"] == pytest.approx(JEDDAH[1])
    assert box["max_lon"] == pytest.approx(50.1)
    assert box["possible_antimeridian_span"] is False
    padded = g.bounding_box([RIYADH], padding_m=DEG_M)
    assert padded["lat_span_deg"] == pytest.approx(2.0)
    # Longitude pad widens by 1/cos(lat) > 1 at Riyadh's latitude.
    assert padded["lon_span_deg"] > 2.0
    assert padded["lon_span_deg"] == pytest.approx(
        2.0 / math.cos(math.radians(RIYADH[0])), rel=1e-6)
    wide = g.bounding_box([(0, 179), (0, -179)])
    assert wide["possible_antimeridian_span"] is True
    with pytest.raises(ValueError):
        g.bounding_box([])
    with pytest.raises(ValueError):
        g.bounding_box([RIYADH], padding_m=-1)


# -------------------------------------------------------------------- grid
def test_grid_cell_id():
    assert g.grid_cell_id(24.71, 46.67, cell_size_deg=0.01) == (2471, 4667)
    # Boundary point belongs to the north/east cell; negatives floor down.
    assert g.grid_cell_id(24.72, 46.68, cell_size_deg=0.01) == (2472, 4668)
    assert g.grid_cell_id(-0.001, -0.001, cell_size_deg=0.01) == (-1, -1)
    # Metre cells at the equator: 1 degree ~ DEG_M metres.
    assert g.grid_cell_id(0.5, 0.5, cell_size_m=DEG_M,
                          reference_lat=0) == (0, 0)
    assert g.grid_cell_id(1.5, 0.5, cell_size_m=DEG_M,
                          reference_lat=0) == (1, 0)
    with pytest.raises(ValueError):
        g.grid_cell_id(0, 0)  # neither size
    with pytest.raises(ValueError):
        g.grid_cell_id(0, 0, cell_size_deg=0.01, cell_size_m=1000,
                       reference_lat=0)  # both sizes
    with pytest.raises(ValueError):
        g.grid_cell_id(0, 0, cell_size_m=1000)  # no reference latitude
    with pytest.raises(ValueError):
        g.grid_cell_id(0, 0, cell_size_m=1000, reference_lat=89.99)


def test_grid_aggregation_counts_weights_density():
    pts = [(24.711, 46.671), (24.712, 46.672), (24.725, 46.685),
           (24.711, 46.671)]
    r = g.grid_aggregation(pts, cell_size_deg=0.01,
                           weights=[100, 200, 50, 300])
    assert r["n_points"] == 4 and r["n_cells"] == 2
    assert r["total_weight"] == 650
    busiest = r["cells"][0]
    assert busiest["cell"] == (2471, 4667)
    assert busiest["count"] == 3 and busiest["weight"] == 650 - 50
    assert busiest["min_lat"] == pytest.approx(24.71)
    assert busiest["max_lon"] == pytest.approx(46.68)
    assert busiest["centroid_lat"] == pytest.approx(
        (24.711 + 24.712 + 24.711) / 3)
    # 0.01-degree cell at ~24.7N: ~1.112 km tall, ~1.01 km wide.
    assert busiest["cell_area_km2_approx"] == pytest.approx(
        1.112 * 1.011, rel=0.01)
    assert busiest["weight_density_per_km2"] == pytest.approx(
        busiest["weight"] / busiest["cell_area_km2_approx"])
    # Unweighted defaults to 1 per point; counts sum to n_points.
    r2 = g.grid_aggregation(pts, cell_size_deg=0.01)
    assert sum(c["count"] for c in r2["cells"]) == 4
    assert r2["total_weight"] == 4.0
    # Metre grid infers (and reports) the reference latitude.
    r3 = g.grid_aggregation(pts, cell_size_m=1000)
    assert r3["reference_lat_used"] == pytest.approx(
        sum(p[0] for p in pts) / 4)
    assert r3["cell_lon_deg"] > r3["cell_lat_deg"]  # cos(lat) < 1
    for cell in r3["cells"]:
        assert cell["cell_area_km2_approx"] == pytest.approx(1.0, rel=0.02)
    with pytest.raises(ValueError):
        g.grid_aggregation(pts, cell_size_deg=0.01, weights=[1, 2])
    with pytest.raises(ValueError):
        g.grid_aggregation(pts, cell_size_deg=0.01,
                           weights=[1, -1, 1, 1])
    with pytest.raises(ValueError):
        g.grid_aggregation([], cell_size_deg=0.01)


# --------------------------------------------------------------- facilities
FACILITIES = [
    {"name": "far", "lat": 25.0, "lon": 47.0},
    ("near", 24.72, 46.68),
    (24.80, 46.80),
    {"id": "mid", "latitude": 24.75, "longitude": 46.72},
]


def test_nearest_facility():
    r = g.nearest_facility(*RIYADH, FACILITIES)
    assert r["name"] == "near" and r["rank"] == 1
    assert r["distance_m"] == pytest.approx(
        g.haversine_distance_m(*RIYADH, 24.72, 46.68))
    assert r["distance_km"] == pytest.approx(r["distance_m"] / 1000)
    assert 0 <= r["bearing_deg"] < 360
    # Coincident facility: distance 0, bearing None.
    r = g.nearest_facility(*RIYADH, [RIYADH, ("x", 25, 47)])
    assert r["distance_m"] == 0.0 and r["bearing_deg"] is None
    # Exact tie keeps the caller's order (deterministic).
    r = g.nearest_facility(0, 0, [("east", 0, 1), ("west", 0, -1)])
    assert r["name"] == "east"
    with pytest.raises(ValueError):
        g.nearest_facility(*RIYADH, [])
    with pytest.raises(ValueError):
        g.nearest_facility(*RIYADH, [{"name": "no-coords"}])
    with pytest.raises(ValueError):
        g.nearest_facility(*RIYADH, [("a", "b", "c", "d")])


def test_k_nearest_and_within_radius():
    ranked = g.k_nearest_facilities(*RIYADH, FACILITIES, k=3)
    assert [f["name"] for f in ranked][0] == "near"
    assert [f["rank"] for f in ranked] == [1, 2, 3]
    distances = [f["distance_m"] for f in ranked]
    assert distances == sorted(distances)
    # k larger than n returns everything.
    assert len(g.k_nearest_facilities(*RIYADH, FACILITIES, k=99)) == 4
    with pytest.raises(ValueError):
        g.k_nearest_facilities(*RIYADH, FACILITIES, k=0)

    near_d = g.haversine_distance_m(*RIYADH, 24.72, 46.68)
    within = g.facilities_within_radius(*RIYADH, FACILITIES,
                                        radius_m=near_d)
    # Inclusive boundary: the nearest facility itself is within.
    assert [f["name"] for f in within] == ["near"]
    assert g.facilities_within_radius(*RIYADH, FACILITIES, radius_m=10) == []
    assert len(g.facilities_within_radius(*RIYADH, FACILITIES,
                                          radius_m=10_000_000)) == 4


def test_coverage_fraction():
    demand = [(24.72, 46.68), (24.73, 46.69), (26.0, 48.0)]
    r = g.coverage_fraction(demand, FACILITIES, radius_m=2000,
                            weights=[10, 30, 60])
    assert r["n_demand_points"] == 3
    assert r["n_covered"] == 2
    assert r["covered_fraction"] == pytest.approx(2 / 3)
    assert r["covered_weight_fraction"] == pytest.approx(0.4)
    assert r["uncovered_indices"] == [2]
    # Huge radius covers all; zero radius covers only exact matches.
    assert g.coverage_fraction(demand, FACILITIES,
                               radius_m=10_000_000)["covered_fraction"] == 1.0
    r0 = g.coverage_fraction([(24.72, 46.68), (24.73, 46.69)],
                             FACILITIES, radius_m=0)
    assert r0["n_covered"] == 1
    with pytest.raises(ValueError):
        g.coverage_fraction(demand, FACILITIES, radius_m=100,
                            weights=[1])
    with pytest.raises(ValueError):
        g.coverage_fraction([], FACILITIES, radius_m=100)


# --------------------------------------------------------------------- fuzz
def test_seeded_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        lat1, lon1 = rng.uniform(-80, 80), rng.uniform(-180, 180)
        lat2, lon2 = rng.uniform(-80, 80), rng.uniform(-180, 180)
        d = g.haversine_distance_m(lat1, lon1, lat2, lon2)
        assert 0 <= d <= math.pi * R
        assert d == pytest.approx(
            g.haversine_distance_m(lat2, lon2, lat1, lon1), rel=1e-12)
        if d > 1000:
            b = g.initial_bearing_deg(lat1, lon1, lat2, lon2)
            assert 0 <= b < 360
            dest = g.destination_point(lat1, lon1, b, d)
            assert g.haversine_distance_m(lat2, lon2,
                                          dest["lat"], dest["lon"]) \
                == pytest.approx(0.0, abs=1e-3)
        # Triangle inequality via a third point.
        lat3, lon3 = rng.uniform(-80, 80), rng.uniform(-180, 180)
        assert d <= (g.haversine_distance_m(lat1, lon1, lat3, lon3)
                     + g.haversine_distance_m(lat3, lon3, lat2, lon2)
                     + 1e-6)
    # Grid aggregation conserves count and weight for random points.
    pts = [(rng.uniform(24, 25), rng.uniform(46, 47)) for _ in range(500)]
    wts = [rng.uniform(0, 100) for _ in pts]
    r = g.grid_aggregation(pts, cell_size_m=2000, weights=wts)
    assert sum(c["count"] for c in r["cells"]) == 500
    assert sum(c["weight"] for c in r["cells"]) == pytest.approx(sum(wts))
    # Nearest facility is never farther than any other facility.
    facs = [(f"f{i}", rng.uniform(24, 25), rng.uniform(46, 47))
            for i in range(20)]
    nearest = g.nearest_facility(24.5, 46.5, facs)
    assert all(nearest["distance_m"]
               <= g.haversine_distance_m(24.5, 46.5, f[1], f[2]) + 1e-9
               for f in facs)
    # Points generated inside a buffer polygon's circle, near centre,
    # are inside the polygon; points at twice the radius are outside.
    centre = (24.7136, 46.6753)
    poly = g.buffer_polygon(*centre, 1000, n_vertices=64)
    for _ in range(50):
        bearing = rng.uniform(0, 360)
        inside = g.destination_point(*centre, bearing, rng.uniform(0, 900))
        assert g.point_in_polygon(inside["lat"], inside["lon"], poly)
        outside = g.destination_point(*centre, bearing, 2000)
        assert not g.point_in_polygon(outside["lat"], outside["lon"], poly)
