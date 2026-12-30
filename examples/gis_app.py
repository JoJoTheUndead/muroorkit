"""App: preliminary GIS screening demo (distances, buffers, grids).

Usage: python examples/gis_app.py

All coordinates below are ILLUSTRATIVE round-number points near Riyadh
chosen to show the arithmetic -- they are not surveyed locations of
real facilities, and every result is spherical-Earth screening only
(see muroorkit.gis_tools): crow-flies distances, circular buffers and
lat/lon grid cells, not road routes, network catchments or cadastral
areas.  Replace with real GIS data and a proper projection/datum
before using any output for a real decision.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.gis_tools import (
    bounding_box,
    buffer_area_approx,
    buffer_polygon,
    coverage_fraction,
    facilities_within_radius,
    grid_aggregation,
    haversine_distance_km,
    initial_bearing_deg,
    k_nearest_facilities,
    nearest_facility,
    point_in_polygon,
    polygon_area_m2,
    route_summary,
)

# Illustrative points (lat, lon): a city-centre origin, three candidate
# depot sites, and a small district polygon.
ORIGIN = (24.7136, 46.6753)
DEPOTS = [
    {"name": "Depot A (north)", "lat": 24.8200, "lon": 46.7000},
    {"name": "Depot B (east)", "lat": 24.7000, "lon": 46.8500},
    {"name": "Depot C (south)", "lat": 24.5800, "lon": 46.7200},
]
DISTRICT = [(24.68, 46.64), (24.68, 46.72), (24.75, 46.72), (24.75, 46.64)]
# Illustrative centreline vertices for a road segment.
ROAD = [(24.7136, 46.6753), (24.7300, 46.6900), (24.7600, 46.6850),
        (24.8200, 46.7000)]
# Illustrative demand points (e.g. count sites) with weights (veh/day).
DEMAND = [(24.715, 46.680), (24.718, 46.683), (24.730, 46.690),
          (24.760, 46.690), (24.815, 46.698), (24.600, 46.730)]
DEMAND_WEIGHTS = [4200, 3800, 2600, 1900, 1200, 900]


def distances_and_bearings():
    print("== Crow-flies distance + bearing from origin (illustrative) ==")
    for depot in DEPOTS:
        km = haversine_distance_km(*ORIGIN, depot["lat"], depot["lon"])
        bearing = initial_bearing_deg(*ORIGIN, depot["lat"], depot["lon"])
        print(f"  {depot['name']}: {km:.1f} km at bearing {bearing:.0f} deg")
    nearest = nearest_facility(*ORIGIN, DEPOTS)
    print(f"  Nearest depot: {nearest['name']} "
          f"({nearest['distance_km']:.1f} km, crow-flies -- "
          f"check the road route before deciding)")
    ranked = k_nearest_facilities(*ORIGIN, DEPOTS, k=2)
    print(f"  Two nearest: {', '.join(f['name'] for f in ranked)}")
    within = facilities_within_radius(*ORIGIN, DEPOTS, radius_m=15_000)
    print(f"  Depots within 15 km: {len(within)} of {len(DEPOTS)}")


def buffers_and_polygons():
    print("\n== Walk-catchment buffer + district polygon (illustrative) ==")
    for radius in (400, 800):
        buf = buffer_area_approx(radius)
        print(f"  {radius} m buffer: {buf['area_km2']:.3f} km2 "
              f"(flat pi*r^2 error {buf['planar_relative_error']:.2%})")
    catchment = buffer_polygon(*ORIGIN, 800, n_vertices=48)
    print(f"  Origin inside its own 800 m catchment polygon: "
          f"{point_in_polygon(*ORIGIN, catchment)}")
    print(f"  District polygon area: "
          f"{polygon_area_m2(DISTRICT) / 1e6:.2f} km2; origin inside it: "
          f"{point_in_polygon(*ORIGIN, DISTRICT)}")
    box = bounding_box(DEMAND, padding_m=500)
    print(f"  Demand bounding box (+500 m pad): lat "
          f"{box['min_lat']:.4f}..{box['max_lat']:.4f}, lon "
          f"{box['min_lon']:.4f}..{box['max_lon']:.4f}")


def road_and_grid():
    print("\n== Road length, grid aggregation, coverage (illustrative) ==")
    route = route_summary(ROAD)
    print(f"  Road polyline: {route['length_km']:.2f} km vs "
          f"{route['straight_line_m'] / 1000:.2f} km crow-flies "
          f"(sinuosity {route['sinuosity']:.2f})")
    grid = grid_aggregation(DEMAND, cell_size_m=2000,
                            weights=DEMAND_WEIGHTS)
    print(f"  {grid['n_points']} demand points in {grid['n_cells']} "
          f"2 km cells (reference lat {grid['reference_lat_used']:.2f}); "
          f"busiest cells:")
    for cell in grid["cells"][:3]:
        print(f"    cell {cell['cell']}: {cell['count']} site(s), "
              f"{cell['weight']:,.0f} veh/day, "
              f"{cell['weight_density_per_km2']:,.0f} veh/day/km2")
    coverage = coverage_fraction(DEMAND, DEPOTS, radius_m=3000,
                                 weights=DEMAND_WEIGHTS)
    print(f"  Demand within 3 km (crow-flies) of a depot: "
          f"{coverage['n_covered']}/{coverage['n_demand_points']} sites, "
          f"{coverage['covered_weight_fraction']:.0%} of veh/day "
          f"(upper bound -- buffers ignore the road network)")


def main():
    distances_and_bearings()
    buffers_and_polygons()
    road_and_grid()
    print("\nPreliminary spherical-Earth screening only -- replace "
          "illustrative coordinates with real GIS data.")


if __name__ == "__main__":
    main()
