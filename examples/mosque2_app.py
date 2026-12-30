"""App: neighbourhood-mosque transport screening demo (mosque2).

Usage: python examples/mosque2_app.py

All scenario numbers are ILLUSTRATIVE inputs chosen to show the
arithmetic -- they are not official figures for any real mosque
or neighbourhood, and no date, prayer time, closure decision or
arrangement for worship is asserted.  Calibrate with local counts
and current official guidance before using any output for a real
decision.  Ablution water is out of scope here by design; this
demo is about people and vehicles moving.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.mosque2 import (
    eid_prayer_overflow,
    friday_road_closure_diversion,
    mosque_remote_parking_shuttle,
    neighbourhood_mosque_walk_catchment,
    taraweeh_night_peak,
)


def catchment_and_taraweeh():
    print("== Neighbourhood walk catchment -> Taraweeh night ==")
    # Illustrative counted rings: population within 400/800/1200 m.
    # The attendance rate is an explicit input, never assumed here.
    catchment = neighbourhood_mosque_walk_catchment(
        [4000, 6000, 8000], [400, 800, 1200], attendance_rate=0.10,
        provided_parking_spaces=200)
    for ring in catchment["rings"]:
        print(f"  {ring['inner_radius_m']:.0f}-{ring['outer_radius_m']:.0f} m: "
              f"{ring['attendees']:.0f} attendees, walk share "
              f"{ring['walk_share']:.2f}, {ring['walkers']:.0f} walkers, "
              f"{ring['cars']:.0f} cars")
    print(f"  Total {catchment['total_attendees']:.0f} attendees, "
          f"{catchment['overall_walk_share']:.0%} walk, "
          f"{catchment['parking_spaces_needed']} parking spaces needed "
          f"(shortfall {catchment['parking_shortfall_spaces']})")

    # A typical Ramadan night of 800, design night 1.25x that.
    night = taraweeh_night_peak(
        800, capacity_worshippers=900, provided_parking_spaces=120,
        background_night_veh_h=100, road_capacity_veh_h=700)
    print(f"  Taraweeh design night {night['design_night_attendance']:.0f} "
          f"worshippers ({night['attendance_above_capacity']:.0f} above "
          f"the stated capacity); arrival {night['arrival_veh_h']:.0f} "
          f"veh/h, governing {night['governing_phase']} "
          f"{night['governing_veh_h']:.0f} veh/h "
          f"({night['governing_departure_wave']} wave)")
    print(f"  Parking {night['parking_spaces_needed']} spaces "
          f"(shortfall {night['parking_shortfall_spaces']}); egress "
          f"{night['egress_flow_persons_min_m']:.1f} persons/min/m; "
          f"combined road v/c {night['vc_ratio']:.2f} ({night['status']})")


def eid_and_shuttle():
    print("\n== Eid prayer overflow + remote-parking shuttle ==")
    eid = eid_prayer_overflow(3000, 2000, overflow_area_m2=800,
                              provided_parking_spaces=400)
    print(f"  Eid: {eid['expected_attendance']:.0f} expected, "
          f"{eid['overflow_persons_per_session']:.0f} overflow needing "
          f"{eid['overflow_area_needed_m2']:.0f} m2; "
          f"{eid['unaccommodated_persons_per_session']:.0f} "
          f"unaccommodated in the stated area ({eid['status']})")
    print(f"  Departure {eid['departure_veh_h']:.0f} veh/h governs; "
          f"parking {eid['parking_spaces_needed_per_session']} spaces "
          f"(shortfall {eid['parking_shortfall_spaces']}); egress "
          f"{eid['egress_flow_persons_min_m']:.0f} persons/min/m")
    two = eid_prayer_overflow(3000, 2000, number_of_sessions=2)
    print(f"  Two even sessions instead: "
          f"{two['attendance_per_session']:.0f} each, overflow "
          f"{two['overflow_persons_per_session']:.0f} ({two['status']})")

    # Send the Eid parked cars to a remote lot and shuttle people in.
    shuttle = mosque_remote_parking_shuttle(
        200, lot_capacity_spaces=180, available_vehicles=10)
    print(f"  Remote lot: {shuttle['remote_parked_cars']:.0f} cars, "
          f"{shuttle['persons_from_remote_cars']:.0f} people; "
          f"{shuttle['shuttle_persons_each_way']:.0f} ride, "
          f"{shuttle['walk_persons_each_way']:.0f} walk "
          f"({shuttle['walk_time_min']:.0f} min); lot overflow "
          f"{shuttle['lot_overflow_cars']:.0f} cars")
    print(f"  Shuttle fleet {shuttle['vehicles_in_service']} in service "
          f"+ {shuttle['spare_vehicles']} spare = "
          f"{shuttle['total_fleet_vehicles']} "
          f"({shuttle['accessible_vehicles']} accessible), "
          f"{shuttle['governing_requirement']} direction governs, "
          f"{shuttle['provided_headway_min']:.1f} min headway; "
          f"10 available vehicles meet both windows: "
          f"{shuttle['available_meets_both_windows']} "
          f"(shortfall {shuttle['available_shortfall_persons']:.0f} people)")


def friday_closure():
    print("\n== Friday road-closure diversion ==")
    closure = friday_road_closure_diversion(
        1000,
        [{"name": "north_arterial", "share": 0.6,
          "baseline_veh_h": 800, "capacity_veh_h": 1200,
          "extra_distance_km": 1.5, "speed_kmh": 30},
         {"name": "south_street", "share": 0.4,
          "baseline_veh_h": 500, "capacity_veh_h": 900,
          "extra_distance_km": 2.5, "speed_kmh": 25}],
        closure_duration_h=2.0,
        closed_road_length_m=100, closed_road_width_m=10,
        overflow_worshippers=800)
    print(f"  Closed road {closure['closed_road_veh_h']:.0f} veh/h: "
          f"{closure['suppressed_or_retimed_veh_h']:.0f} suppressed/"
          f"retimed, {closure['local_access_veh_h']:.0f} local access, "
          f"{closure['diverted_veh_h']:.0f} diverted")
    for route in closure["routes"]:
        print(f"  {route['name']}: total {route['total_veh_h']:.0f} veh/h, "
              f"v/c {route['vc_ratio']:.2f} ({route['status']}), "
              f"+{route['extra_travel_time_min_per_diverted_vehicle']:.0f} "
              f"min per diverted vehicle, max queue "
              f"{route['max_queue_vehicles']:.0f} vehicles")
    print(f"  Extra {closure['total_extra_veh_km_over_closure']:.0f} "
          f"veh-km and {closure['total_queue_delay_veh_h_during_closure']:.0f} "
          f"veh-h queue delay over the closure; closed area "
          f"{closure['closed_area_m2']:.0f} m2 fits the stated overflow: "
          f"{closure['overflow_within_closed_area']}")


def main():
    catchment_and_taraweeh()
    eid_and_shuttle()
    friday_closure()
    print("\nPreliminary screening only -- stated assumptions, "
          "calibrate with local counts and official guidance.")


if __name__ == "__main__":
    main()
