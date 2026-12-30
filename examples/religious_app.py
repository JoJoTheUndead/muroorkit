"""App: religious-travel transport screening demo.

Usage: python examples/religious_app.py

All scenario numbers are ILLUSTRATIVE inputs chosen to show the
arithmetic -- they are not official figures for Makkah, Madinah,
any mosque, ziyarat site, or service, and no date, prayer time,
permit rule or access arrangement is asserted.  Calibrate with
local counts and current official guidance before using any
output for a real decision.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.religious_travel import (
    eid_travel_peak,
    makkah_madinah_transfer_demand,
    mosque_shuttle_sizing,
    ramadan_surge_demand,
    umrah_year_round_flows,
    ziyarat_site_access,
)


def umrah_year_and_transfer():
    print("== Umrah year-round flows (illustrative) ==")
    # Twelve periods with a busier stretch in periods 9-10; the
    # user would supply real counted arrivals on one calendar basis.
    monthly = [240_000, 230_000, 250_000, 260_000, 280_000, 300_000,
               320_000, 340_000, 420_000, 450_000, 330_000, 270_000]
    umrah = umrah_year_round_flows(monthly, avg_stay_nights=6)
    print(f"  Annual arrivals {umrah['annual_arrivals']:,.0f}; peak "
          f"period {umrah['peak_period']} at "
          f"{umrah['peak_period_daily_arrivals']:,.0f}/day "
          f"({umrah['peak_to_annual_average_daily_ratio']:.2f}x the "
          f"annual average day)")
    print(f"  Pilgrims present in the peak period "
          f"{umrah['pilgrims_present_peak_period']:,.0f} "
          f"(Makkah {umrah['makkah_pilgrims_present']:,.0f}, "
          f"Madinah {umrah['madinah_pilgrims_present']:,.0f}, "
          f"elsewhere {umrah['other_pilgrims_present']:,.0f})")
    print(f"  Mosque peak hour "
          f"{umrah['mosque_peak_hour_person_trips']:,.0f} person-trips, "
          f"{umrah['mosque_peak_hour_walk_trips']:,.0f} on foot; "
          f"arrival/departure transfers "
          f"{umrah['transfer_vehicle_trips_per_day']:,.0f} veh trips/day")
    daily = umrah["intercity_transfer_person_trips_per_day"]
    transfer = makkah_madinah_transfer_demand(
        daily * 0.55, daily * 0.45,
        coach_one_way_hours=5, rail_one_way_hours=2.5)
    print(f"  Intercity transfers {daily:,.0f} person-trips/day -> "
          f"coach {transfer['coach']['loaded_departures_per_day']} "
          f"loaded + "
          f"{transfer['coach']['empty_repositioning_departures_per_day']} "
          f"repositioning departures/day, fleet screen "
          f"{transfer['coach']['fleet_vehicles']} coaches; "
          f"rail fleet screen {transfer['rail']['fleet_vehicles']} "
          f"trainsets")


def ramadan_and_shuttle():
    print("\n== Ramadan surge + mosque shuttle (illustrative) ==")
    ramadan = ramadan_surge_demand(120_000, 75_000)
    for city in ("makkah", "madinah"):
        result = ramadan[city]
        print(f"  {city.capitalize()}: baseline "
              f"{result['baseline_daily_person_trips']:,.0f} -> "
              f"peak-period {result['peak_period_daily_person_trips']:,.0f} "
              f"person-trips/day; governing "
              f"{result['governing_phase']} peak "
              f"{result['governing_peak_persons_per_h']:,.0f} persons/h, "
              f"{result['governing_peak_vehicles_per_h']:,.0f} veh/h, "
              f"{result['total_curb_bays']} curb bays")
    # Size a shuttle to clear part of one city's governing peak hour
    # within the hour (illustrative share assigned to this route).
    surge = ramadan["makkah"]["governing_peak_persons_per_h"] * 0.02
    shuttle = mosque_shuttle_sizing(
        surge, clearance_window_min=60, vehicle_capacity=45,
        one_way_time_min=18, max_headway_min=10)
    print(f"  Shuttle for {surge:,.0f} people in 60 min: "
          f"{shuttle['vehicles_in_service']} in service + "
          f"{shuttle['spare_vehicles']} spare = "
          f"{shuttle['total_fleet_vehicles']} vehicles "
          f"({shuttle['accessible_vehicles']} accessible), "
          f"{shuttle['provided_headway_min']:.1f} min headway, "
          f"{shuttle['staging_bays']} staging bays")


def ziyarat_and_eid():
    print("\n== Ziyarat access + Eid travel peak (illustrative) ==")
    site = ziyarat_site_access(
        6_000, usable_area_m2=12_000, area_per_visitor_m2=6,
        entry_lanes=6, visitors_per_entry_lane_per_hour=180)
    print(f"  Site: peak hour {site['peak_hour_arrivals']:,.0f} "
          f"arrivals, {site['simultaneous_visitors_at_peak']:,.0f} "
          f"present at once; governing daily capacity "
          f"{site['governing_daily_capacity_visitors']:,.0f} "
          f"({site['binding_constraint']}), status {site['status']}")
    print(f"  Parking {site['total_parking_spaces']} spaces "
          f"{site['parking_spaces_by_mode']}; drop-off "
          f"{site['total_dropoff_bays']} bays; "
          f"{site['daily_vehicle_trips']:,.0f} veh trips/day")
    eid = eid_travel_peak(
        200_000, eid_label="Eid (illustrative)",
        base_peak_hour_veh_h_two_way=1_800, base_retention_factor=0.85,
        road_capacity_veh_h_two_way=4_500)
    print(f"  {eid['eid_label']}: outbound peak day "
          f"{eid['outbound']['peak_day_travellers']:,.0f}, return peak "
          f"day {eid['return']['peak_day_travellers']:,.0f} "
          f"({eid['governing_phase']} governs)")
    print(f"  Return peak day needs "
          f"{eid['return']['peak_day_air_departures']} air and "
          f"{eid['return']['peak_day_rail_departures']} rail departures; "
          f"combined road peak "
          f"{eid['combined_peak_hour_veh_h_two_way']:,.0f} veh/h "
          f"two-way, v/c {eid['vc_ratio']:.2f} ({eid['status']})")


def main():
    umrah_year_and_transfer()
    ramadan_and_shuttle()
    ziyarat_and_eid()
    print("\nPreliminary screening only -- stated assumptions, "
          "calibrate with local counts and official guidance.")


if __name__ == "__main__":
    main()
