"""App: Saudi sports-event transport screening demo.

Usage: python examples/sports_app.py

All scenario numbers are ILLUSTRATIVE inputs chosen to show the
arithmetic -- they are not official figures for any stadium, fan
zone, marathon, the Jeddah circuit, a World Cup 2034 host city, or
any festival.  The Jeddah and 2034 sections are labelled scenarios,
not forecasts.  Calibrate with local counts before using any output
for a real decision.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.sports_events import (
    equestrian_camel_festival_traffic,
    f1_jeddah_circuit_access_screen,
    fan_zone_capacity,
    marathon_road_closure_diversion,
    stadium_modal_split,
    world_cup_2034_host_city_transport_screen,
)


def stadium_and_fan_zone():
    print("== Stadium modal split + fan zone (illustrative) ==")
    stadium = stadium_modal_split(
        stadium_capacity=60_000, parking_supply_spaces=5_000,
        metro_capacity_pax_h=20_000, bus_capacity_pax_h=15_000)
    print(f"  Attendance {stadium['attendance']:,.0f}; persons by mode "
          f"{stadium['persons_by_mode']}")
    print(f"  {stadium['total_vehicle_trips_each_way']:,.0f} veh trips "
          f"each way; {stadium['governing_phase']} peak "
          f"{stadium['governing_peak_veh_h']:,.0f} veh/h")
    print(f"  Metro utilisation {stadium['metro_utilisation']:.2f} "
          f"({stadium['metro_status']}), bus "
          f"{stadium['bus_utilisation']:.2f} ({stadium['bus_status']}), "
          f"parking surplus {stadium['parking_surplus_spaces']:,.0f} "
          f"spaces ({stadium['parking_status']})")
    zone = fan_zone_capacity(
        usable_area_m2=30_000, area_per_person_m2=1.5, entry_lanes=20,
        entry_rate_per_lane_per_hour=600, exit_width_m=25)
    print(f"  Fan zone: {zone['peak_persons_present']:,.0f} present at "
          f"peak ({zone['density_band']}), "
          f"{zone['governing_daily_capacity_persons']:,.0f}/day "
          f"({zone['binding_constraint']})")
    print(f"  Exit clearance {zone['clearance_time_min']:.1f} min vs "
          f"{zone['target_clearance_min']:.0f} min target "
          f"({zone['exit_status']}); required width "
          f"{zone['required_exit_width_m']:.1f} m")


def marathon_closure():
    print("\n== Marathon road closure diversion (illustrative) ==")
    result = marathon_road_closure_diversion(
        closed_road_flow_veh_h=2_400, closure_hours=5,
        diversion_capacities_veh_h=[1_800, 1_200, 1_500],
        diversion_background_veh_h=[700, 500, 900])
    print(f"  {result['diverted_veh_h']:,.0f} veh/h diverted "
          f"({result['suppressed_share']:.0%} suppressed) over "
          f"{result['closure_hours']:.0f} h")
    for route in result["routes"]:
        print(f"  Route {route['route']}: share "
              f"{route['diversion_share']:.0%}, total "
              f"{route['total_veh_h']:,.0f} veh/h, v/c "
              f"{route['vc_ratio']:.2f} ({route['status']})")
    print(f"  Governing route {result['governing_route']} "
          f"({result['status']}); required suppression "
          f"{result['required_suppressed_share']:.0%}; added "
          f"{result['added_veh_km_total']:,.0f} veh-km, "
          f"{result['added_travel_time_min_per_diverted_vehicle']:.0f} "
          f"min per diverted vehicle")


def jeddah_f1_scenario():
    print("\n== Jeddah F1 circuit access (labelled scenario) ==")
    result = f1_jeddah_circuit_access_screen(
        spectators=50_000, access_road_capacity_veh_h=10_000,
        background_veh_h=2_000, parking_supply_spaces=5_000,
        gate_lanes=50, gate_rate_per_lane_per_hour=1_200)
    print(f"  Scenario only -- not an official figure: "
          f"{result['spectators']:,.0f} spectators, "
          f"{result['governing_phase']} peak "
          f"{result['governing_peak_veh_h']:,.0f} veh/h")
    print(f"  Shuttle fleet {result['shuttle_vehicles_in_service']} in "
          f"service + {result['shuttle_spare_vehicles']} spare = "
          f"{result['shuttle_total_fleet']}; road v/c "
          f"{result['road_vc_ratio']:.2f} ({result['road_status']})")
    print(f"  Parking surplus {result['parking_surplus_spaces']:,.0f} "
          f"spaces; gate utilisation {result['gate_utilisation']:.2f} "
          f"({result['gate_status']})")


def world_cup_2034_scenario():
    print("\n== World Cup 2034 host city (labelled scenario, "
          "not a forecast) ==")
    result = world_cup_2034_host_city_transport_screen(
        "Scenario city", stadium_capacity=60_000,
        transit_capacity_pax_h=30_000, road_capacity_veh_h=12_000,
        non_ticket_fans=20_000, fan_zone_capacity_persons=15_000,
        airport_peak_arrivals_pax_h=8_000,
        airport_ground_capacity_pax_h=7_000,
        visiting_fans=30_000, hotel_beds=25_000)
    print(f"  Ticketed {result['ticketed_attendance']:,.0f} + "
          f"{result['non_ticket_fans']:,.0f} non-ticket fans; effective "
          f"peak crowd {result['effective_peak_crowd']:,.0f}")
    print(f"  Transit peak {result['governing_transit_peak_pax_h']:,.0f} "
          f"pax/h vs {result['transit_capacity_pax_h']:,.0f} "
          f"({result['transit_status']}); gap = "
          f"{result['equivalent_extra_bus_departures_per_h']} extra bus "
          f"departures/h")
    print(f"  Road v/c {result['road_vc_ratio']:.2f} "
          f"({result['road_status']}); governing constraint "
          f"{result['governing_constraint']} at "
          f"{result['governing_ratio']:.2f}x ({result['overall_status']})")
    print(f"  Flags: {result['flags']}")


def festival():
    print("\n== Equestrian/camel festival (illustrative) ==")
    result = equestrian_camel_festival_traffic(
        attendees=20_000, animals=800, staff=600,
        access_road_capacity_veh_h=4_500, background_veh_h=300,
        parking_supply_spaces=5_000)
    print(f"  {result['people_present']:,.0f} people present, "
          f"{result['trailer_trips_each_way']} animal trailers "
          f"({result['trailers_departing_same_day']:.0f} leave same day)")
    print(f"  {result['governing_phase']} peak "
          f"{result['governing_peak_veh_h']:,.0f} veh/h; road v/c "
          f"{result['road_vc_ratio']:.2f} ({result['road_status']})")
    print(f"  Parking {result['car_parking_spaces_needed']:,} car + "
          f"{result['trailer_parking_spaces_needed']} trailer spaces = "
          f"{result['parking_area_hectares']:.1f} ha")


def main():
    stadium_and_fan_zone()
    marathon_closure()
    jeddah_f1_scenario()
    world_cup_2034_scenario()
    festival()
    print("\nPreliminary screening only -- stated assumptions, "
          "calibrate with local counts.")


if __name__ == "__main__":
    main()
