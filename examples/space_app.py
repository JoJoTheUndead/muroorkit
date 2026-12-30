"""App: SPECULATIVE space-transport screening demo.

Usage: python examples/space_app.py

All scenario numbers are ILLUSTRATIVE inputs chosen to show the
arithmetic -- they are not official figures for any spaceport,
launch site, viewing area, ground station or agency, and nothing
here is a forecast.  The exclusion-zone section treats the zone
purely as a road closure of an assumed duration; it says nothing
about what zone any real launch requires.  Calibrate with local
counts before using any output for a real decision.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.space_transport import (
    launch_campaign_convoy_logistics,
    launch_exclusion_zone_closure,
    launch_viewing_traffic,
    satellite_ground_station_logistics,
    spaceport_landside_access,
    speculative_spaceport_scenario_screen,
)


def landside_and_viewing():
    print("== Spaceport landside + launch viewing (speculative) ==")
    landside = spaceport_landside_access(
        employees_per_day=800, visitors_per_day=200,
        parking_supply_spaces=300, access_road_capacity_veh_h=1_500,
        background_veh_h=400, gate_lanes=4,
        gate_rate_per_lane_per_hour=300)
    print(f"  Landside: {landside['persons_per_day']:,.0f} people/day, "
          f"{landside['total_vehicle_trips_each_way']:,.0f} veh trips "
          f"each way; {landside['governing_phase']} peak "
          f"{landside['governing_peak_veh_h']:,.0f} veh/h")
    print(f"  Shuttle fleet {landside['shuttle_total_fleet']}; parking "
          f"surplus {landside['parking_surplus_spaces']:,.0f} spaces "
          f"({landside['parking_status']}); gate utilisation "
          f"{landside['gate_utilisation']:.2f} "
          f"({landside['gate_status']}); road v/c "
          f"{landside['road_vc_ratio']:.2f} ({landside['road_status']})")
    viewing = launch_viewing_traffic(
        spectators=10_000, viewing_area_m2=25_000,
        parking_supply_spaces=2_000, access_road_capacity_veh_h=4_000,
        background_veh_h=1_000, gate_lanes=10,
        gate_rate_per_lane_per_hour=400)
    print(f"  Viewing: {viewing['spectators']:,.0f} spectators, "
          f"arrival peak {viewing['arrival_peak_veh_h']:,.0f} veh/h vs "
          f"departure peak {viewing['departure_peak_veh_h']:,.0f} veh/h "
          f"(the post-launch surge)")
    print(f"  Shuttle fleet {viewing['shuttle_total_fleet']}; viewing "
          f"utilisation {viewing['viewing_utilisation']:.2f} "
          f"({viewing['viewing_status']}); parking "
          f"{viewing['parking_spaces_needed']:,} spaces = "
          f"{viewing['parking_area_hectares']:.1f} ha; road v/c "
          f"{viewing['road_vc_ratio']:.2f} ({viewing['road_status']})")


def exclusion_zone_closure():
    print("\n== Launch exclusion-zone road closure (speculative) ==")
    result = launch_exclusion_zone_closure(
        closed_road_flow_veh_h=2_000, planned_closure_hours=4,
        diversion_capacities_veh_h=[1_800, 1_200, 1_500],
        diversion_background_veh_h=[700, 500, 900],
        scrub_probability=0.25, scrub_extension_hours=2)
    print(f"  Planned {result['planned_closure_hours']:.0f} h closure; "
          f"with scrub risk, expected "
          f"{result['expected_closure_hours']:.1f} h, worst case "
          f"{result['worst_case_closure_hours']:.0f} h")
    print(f"  {result['diverted_veh_h']:,.0f} veh/h diverted "
          f"({result['suppressed_share']:.0%} suppressed)")
    for route in result["routes"]:
        print(f"  Route {route['route']}: share "
              f"{route['diversion_share']:.0%}, total "
              f"{route['total_veh_h']:,.0f} veh/h, v/c "
              f"{route['vc_ratio']:.2f} ({route['status']})")
    print(f"  Governing route {result['governing_route']} "
          f"({result['status']}); expected delay "
          f"{result['total_delay_veh_hours_expected']:,.0f} veh-hours "
          f"(worst case "
          f"{result['total_delay_veh_hours_worst_case']:,.0f}); added "
          f"{result['added_veh_km_expected']:,.0f} veh-km expected")


def ground_station_and_convoy():
    print("\n== Ground station + campaign convoy (speculative) ==")
    ground = satellite_ground_station_logistics(
        staff_per_shift=20, access_road_capacity_veh_h=100,
        background_veh_h=50)
    print(f"  Ground station: {ground['staff_arrivals_per_day']:.0f} "
          f"staff arrivals/day, "
          f"{ground['service_round_trips_per_month']:.0f} service round "
          f"trips/month; shift-change peak "
          f"{ground['peak_veh_h']:.1f} veh/h, road v/c "
          f"{ground['road_vc_ratio']:.2f} ({ground['road_status']})")
    print(f"  Consumables cover {ground['stock_cover_days']:.0f} days "
          f"vs {ground['required_cover_days']:.0f} required "
          f"({ground['buffer_status']}); reorder at "
          f"{ground['reorder_stock_kg']:,.0f} kg")
    convoy = launch_campaign_convoy_logistics(
        hardware_mass_tonnes=240, propellant_mass_tonnes=180,
        oversize_loads=4, campaign_days=14, staging_supply_m2=500,
        max_oversize_loads_per_day=1)
    print(f"  Campaign: {convoy['hardware_truck_loads']} hardware loads "
          f"+ {convoy['propellant_tanker_loads']} tankers + "
          f"{convoy['escort_vehicle_arrivals']:.0f} escorts = "
          f"{convoy['total_vehicle_arrivals']:.0f} arrivals in "
          f"{convoy['convoys_required']} convoys of "
          f"{convoy['convoy_length_m']:.0f} m")
    print(f"  Peak road {convoy['peak_road_veh_h']:.1f} veh/h; route "
          f"occupied {convoy['route_occupancy_hours_per_convoy']:.1f} h "
          f"per convoy; staging "
          f"{convoy['staging_area_needed_m2']:,.0f} m2 "
          f"({convoy['staging_status']})")


def combined_screen():
    print("\n== Combined spaceport screen (labelled scenario, "
          "not a forecast) ==")
    result = speculative_spaceport_scenario_screen(
        "Scenario site", employees_per_day=800, launch_viewers=10_000,
        road_capacity_veh_h=3_000, parking_supply_spaces=2_000,
        visitors_per_day=200, viewing_area_m2=25_000,
        ground_station_staff_per_shift=20, background_veh_h=1_000)
    print(f"  Combined road peak "
          f"{result['combined_road_peak_veh_h']:,.0f} veh/h vs "
          f"{result['road_capacity_veh_h']:,.0f} capacity "
          f"({result['road_status']})")
    print(f"  Parking {result['parking_spaces_needed']:,} spaces "
          f"({result['parking_status']}); shuttle fleet "
          f"{result['shuttle_total_fleet']}")
    print(f"  Governing constraint {result['governing_constraint']} at "
          f"{result['governing_ratio']:.2f}x "
          f"({result['overall_status']}); flags: {result['flags']}")


def main():
    landside_and_viewing()
    exclusion_zone_closure()
    ground_station_and_convoy()
    combined_screen()
    print("\nSpeculative preliminary screening only -- stated "
          "assumptions, not official figures or forecasts; "
          "calibrate with local counts.")


if __name__ == "__main__":
    main()
