"""App: Saudi film / events transport screening demo.

Usage: python examples/film_app.py

All scenario numbers are ILLUSTRATIVE inputs chosen to show the
arithmetic -- they are not official figures for any production,
festival, cinema, concert venue or exhibition centre.  Calibrate
with local counts before using any output for a real decision.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.film_events import (
    cinema_parking_peak,
    concert_egress,
    exhibition_centre_traffic,
    festival_shuttle_plan,
    film_set_road_closure,
)


def film_set():
    print("== Film-set road closure (illustrative) ==")
    result = film_set_road_closure(
        closed_road_flow_veh_h=1_800, closure_hours=8,
        diversion_capacities_veh_h=[1_600, 1_200, 900],
        diversion_background_veh_h=[700, 500, 450],
        hold_fraction=0.5, crew_and_cast_persons=180,
        production_vehicles=35, unit_base_parking_spaces=90)
    print(f"  {result['closure_type']} closure, held "
          f"{result['hold_fraction']:.0%} of each hour: "
          f"{result['diverted_veh_h']:,.0f} veh/h diverted, "
          f"{result['total_diverted_vehicles']:,.0f} vehicles over "
          f"{result['closure_hours']:.0f} h")
    for route in result["routes"]:
        print(f"  Route {route['route']}: share "
              f"{route['diversion_share']:.0%}, total "
              f"{route['total_veh_h']:,.0f} veh/h, v/c "
              f"{route['vc_ratio']:.2f} ({route['status']})")
    print(f"  Governing route {result['governing_route']} "
          f"({result['status']}); required suppression "
          f"{result['required_suppressed_share']:.0%}; added "
          f"{result['added_veh_km_total']:,.0f} veh-km")
    print(f"  Unit base needs {result['unit_base_parking_spaces_needed']} "
          f"spaces ({result['crew_cars_parked']} crew cars + "
          f"{result['production_vehicles']} production vehicles), "
          f"surplus {result['unit_base_parking_surplus_spaces']:,.0f} "
          f"({result['unit_base_parking_status']})")


def festival_shuttle():
    print("\n== Film-festival shuttle plan (illustrative) ==")
    result = festival_shuttle_plan(
        daily_attendees=12_000, one_way_route_km=8,
        fleet_available=60, loading_berths=6)
    print(f"  {result['shuttle_passengers_each_way']:,.0f} shuttle "
          f"passengers each way at "
          f"{result['passengers_per_departure']:.0f} per departure")
    print(f"  {result['governing_phase']} governs: "
          f"{result['governing_departures_per_h']} departures/h, "
          f"headway {result['headway_min']:.1f} min")
    print(f"  Fleet {result['fleet_in_service']} in service + "
          f"{result['spare_vehicles']} spare = {result['total_fleet']} "
          f"(surplus {result['fleet_surplus_vehicles']:+.0f}, "
          f"{result['fleet_status']}); berths required "
          f"{result['loading_berths_required']} vs "
          f"{result['loading_berths']} ({result['loading_berth_status']})")
    print(f"  {result['loaded_departures_per_day']} loaded departures/"
          f"day, {result['loaded_vehicle_km_per_day']:,.0f} loaded "
          f"veh-km/day")


def cinema():
    print("\n== Cinema parking peak (illustrative) ==")
    result = cinema_parking_peak(
        screens=14, seats_per_screen=180, staff_on_shift=60,
        parking_supply_spaces=650, shared_parking_demand_spaces=250)
    print(f"  {result['total_seats']:,} seats, "
          f"{result['patrons_present_at_peak']:,.0f} patrons present "
          f"at peak, {result['daily_patrons']:,.0f} patrons/day")
    print(f"  Parking needed {result['parking_spaces_needed']} vs "
          f"effective supply "
          f"{result['effective_parking_supply_spaces']:,.0f} after "
          f"shared mall demand (surplus "
          f"{result['parking_surplus_spaces']:+,.0f}, "
          f"{result['parking_status']})")
    print(f"  Turnover surge: {result['governing_phase']} peak "
          f"{result['governing_peak_veh_h']:,.0f} veh/h; taxi curb "
          f"bays required {result['taxi_curb_bays_required']}")
    staggered = cinema_parking_peak(
        screens=14, seats_per_screen=180, staff_on_shift=60,
        turnover_screens_in_peak_hour=5,
        parking_supply_spaces=650, shared_parking_demand_spaces=250)
    print(f"  Staggering starts (5 screens turning over in the peak "
          f"hour) cuts the surge to "
          f"{staggered['governing_peak_veh_h']:,.0f} veh/h; parking "
          f"need unchanged at {staggered['parking_spaces_needed']}")


def concert():
    print("\n== Concert egress (illustrative) ==")
    result = concert_egress(
        attendance=18_000, exit_width_m=30,
        parking_supply_spaces=2_500,
        access_road_capacity_veh_h=7_000, background_veh_h=600,
        shuttle_berths=8)
    print(f"  {result['attendance']:,.0f} people; clearance "
          f"{result['clearance_time_min']:.1f} min vs "
          f"{result['target_clearance_min']:.0f} min target "
          f"({result['exit_status']}), required width "
          f"{result['required_exit_width_m']:.1f} m")
    print(f"  Peak {result['peak_veh_h']:,.0f} veh/h; road v/c "
          f"{result['access_road_vc_ratio']:.2f} "
          f"({result['access_road_status']}); parking surplus "
          f"{result['parking_surplus_spaces']:+,.0f} "
          f"({result['parking_status']})")
    print(f"  Shuttle departures {result['shuttle_departures_total']}, "
          f"berths required {result['shuttle_berths_required']} vs "
          f"{result['shuttle_berths']} "
          f"({result['shuttle_berth_status']})")
    print(f"  Governing constraint: {result['governing_constraint']} "
          f"at {result['governing_ratio']:.2f}x "
          f"({result['overall_status']})")


def exhibition():
    print("\n== Exhibition centre traffic (illustrative) ==")
    result = exhibition_centre_traffic(
        visitors_per_day=25_000, exhibition_area_m2=60_000,
        peak_day_factor=1.25, exhibitors_and_staff=1_500,
        freight_trucks_per_day=90, loading_bays=10,
        parking_supply_spaces=3_500,
        access_road_capacity_veh_h=7_500, background_veh_h=900)
    print(f"  Peak day {result['peak_day_visitors']:,.0f} visitors, "
          f"{result['peak_people_present']:,.0f} people present at "
          f"peak ({result['peak_area_per_person_m2']:.1f} m2/person)")
    print(f"  {result['total_vehicle_trips_each_way']:,.0f} veh trips "
          f"each way; {result['governing_phase']} peak "
          f"{result['governing_peak_veh_h']:,.0f} veh/h, road v/c "
          f"{result['access_road_vc_ratio']:.2f} "
          f"({result['access_road_status']})")
    print(f"  Parking needed {result['parking_spaces_needed']} "
          f"(surplus {result['parking_surplus_spaces']:+,.0f}, "
          f"{result['parking_status']}); loading bays required "
          f"{result['loading_bays_required']} vs "
          f"{result['loading_bays']} ({result['loading_bay_status']})")
    print(f"  Governing constraint: {result['governing_constraint']} "
          f"at {result['governing_ratio']:.2f}x "
          f"({result['overall_status']})")


def main():
    film_set()
    festival_shuttle()
    cinema()
    concert()
    exhibition()
    print("\nPreliminary screening only -- stated assumptions, "
          "calibrate with local counts.")


if __name__ == "__main__":
    main()
