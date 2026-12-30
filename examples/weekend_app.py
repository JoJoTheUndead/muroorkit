"""App: Saudi Thu/Fri/Sat weekend travel screening demo.

Usage: python examples/weekend_app.py

All scenario numbers are ILLUSTRATIVE inputs chosen to show the
arithmetic -- they are not official figures for any real corridor,
corniche, camping area, second-home cluster or mall.  The
Thu/Fri/Sat shares and factors are parameters; calibrate them with
local counts before using any output for a real decision.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.weekend_travel import (
    corniche_peak,
    desert_camping_trips,
    mall_weekend_peak,
    second_home_travel,
    weekend_day_profile,
    weekend_getaway_corridor,
)


def getaway_corridor():
    print("== Weekend getaway corridor (illustrative) ==")
    corridor = weekend_getaway_corridor(
        origin_households=120_000, participation_rate=0.06,
        corridor_capacity_veh_h_per_direction=1_800,
        background_outbound_peak_veh_h=350,
        background_return_peak_veh_h=300,
        distance_km=140, free_flow_speed_kmh=110)
    print(f"  {corridor['travelling_parties']:,.0f} parties, "
          f"{corridor['departing_vehicles']:,.0f} cars out and back; "
          f"{corridor['vehicle_km_weekend']:,.0f} veh-km")
    print(f"  Outbound peak {corridor['outbound_peak_veh_h']:,.0f} veh/h "
          f"({corridor['governing_outbound_phase']}), "
          f"v/c {corridor['outbound_vc_ratio']:.2f} "
          f"({corridor['outbound_status']})")
    print(f"  Return peak {corridor['return_peak_veh_h']:,.0f} veh/h "
          f"({corridor['governing_return_phase']}), "
          f"v/c {corridor['return_vc_ratio']:.2f} "
          f"({corridor['return_status']})")
    print(f"  Governing direction: {corridor['peak_direction']}; "
          f"peak travel time "
          f"{corridor['governing_peak_travel_time_min']:.0f} min vs "
          f"{corridor['free_flow_travel_time_min']:.0f} min free flow "
          f"(+{corridor['governing_peak_delay_min']:.0f} min)")


def corniche_and_camping():
    print("\n== Corniche peak + desert camping (illustrative) ==")
    corniche = corniche_peak(
        length_m=3_000, promenade_width_m=30, weekend_visitors=60_000,
        parking_supply_spaces=1_800, entry_points=8)
    daily = corniche["daily_visitors"]
    profile = weekend_day_profile(daily["thursday"], daily["friday"],
                                  daily["saturday"],
                                  weekday_daily=9_000)
    print(f"  Corniche Thu/Fri/Sat "
          f"{daily['thursday']:,.0f}/{daily['friday']:,.0f}/"
          f"{daily['saturday']:,.0f} visitors "
          f"(Saturday {profile['day_factors_vs_weekday']['saturday']:.1f}x "
          f"a weekday)")
    print(f"  Peak hour {corniche['peak_hour_arrivals']:,.0f} arrivals, "
          f"{corniche['simultaneous_visitors_peak']:,.0f} on the "
          f"promenade at once, crowding "
          f"{corniche['crowding_ratio']:.2f} ({corniche['status']}), "
          f"{corniche['space_per_person_m2']:.1f} m2/person")
    print(f"  Parking demand {corniche['parking_demand_spaces']:,} vs "
          f"{corniche['parking_supply_spaces']:,.0f} spaces "
          f"(shortfall {corniche['parking_shortfall_spaces']:,})")
    camping = desert_camping_trips(
        camping_groups=350, access_capacity_veh_h_two_way=220,
        background_peak_veh_h=30, site_area_m2=80_000,
        tanker_capacity_litres=10_000,
        track_length_km=18, avg_track_speed_kmh=35)
    print(f"  Camping: {camping['total_persons']:,.0f} people, "
          f"{camping['total_vehicles']:,.0f} vehicles; departure peak "
          f"{camping['departure_peak_veh_h']:.0f} veh/h "
          f"({camping['governing_departure_phase']}), return peak "
          f"{camping['return_peak_veh_h']:.0f} veh/h "
          f"({camping['governing_return_phase']})")
    print(f"  Track two-way peak "
          f"{camping['governing_two_way_peak_veh_h']:.0f} veh/h, "
          f"v/c {camping['vc_ratio']:.2f} ({camping['status']}); "
          f"full egress "
          f"{camping['full_egress_hours_at_effective_capacity']:.1f} h; "
          f"site {camping['site_utilisation_ratio']:.0%} used, "
          f"{camping['tanker_delivery_trips']} tanker trips")


def second_homes_and_mall():
    print("\n== Second homes + mall weekend peak (illustrative) ==")
    homes = second_home_travel(
        second_home_units=900,
        local_road_capacity_veh_h_two_way=700,
        background_peak_veh_h=120, parking_spaces_per_unit=1.5,
        distance_from_city_km=65)
    occupied = homes["occupied_units_by_night"]
    print(f"  Second homes occupied Thu/Fri/Sat nights: "
          f"{occupied['thursday']:.0f}/{occupied['friday']:.0f}/"
          f"{occupied['saturday']:.0f} of "
          f"{homes['second_home_units']:,.0f} units; "
          f"{homes['person_nights']:,.0f} person-nights")
    print(f"  Arrival peak {homes['arrival_peak_veh_h']:.0f} veh/h "
          f"({homes['governing_arrival_phase']}), departure peak "
          f"{homes['departure_peak_veh_h']:.0f} veh/h "
          f"({homes['governing_departure_phase']}); local road "
          f"v/c {homes['vc_ratio']:.2f} ({homes['status']})")
    print(f"  Peak-night parking "
          f"{homes['peak_night_parking_demand_spaces']:,} vs "
          f"{homes['parking_supply_spaces']:,.0f} spaces "
          f"(shortfall {homes['parking_shortfall_spaces']:,}); "
          f"{homes['vehicle_km_weekend']:,.0f} veh-km")
    mall = mall_weekend_peak(
        gross_leasable_area_m2=120_000, weekday_daily_visitors=28_000,
        parking_supply_spaces=4_500, staff_service_veh_h_peak=150,
        access_capacity_veh_h_two_way=4_600,
        background_peak_veh_h=500)
    daily = mall["daily_visitors"]
    print(f"  Mall Thu/Fri/Sat {daily['thursday']:,.0f}/"
          f"{daily['friday']:,.0f}/{daily['saturday']:,.0f} visitors "
          f"(peak {mall['peak_day']}); peak hour "
          f"{mall['peak_hour_visitor_arrivals']:,.0f} arrivals, "
          f"{mall['simultaneous_visitors_peak']:,.0f} inside at once")
    print(f"  Parking demand {mall['parking_demand_spaces']:,} vs "
          f"{mall['parking_supply_spaces']:,.0f} spaces "
          f"({mall['parking_occupancy_ratio']:.0%} full, turnover "
          f"{mall['peak_day_parking_turnover_per_space']:.1f}/space); "
          f"access {mall['access_peak_veh_h_two_way']:,.0f} veh/h, "
          f"v/c {mall['vc_ratio']:.2f} ({mall['status']})")


def main():
    getaway_corridor()
    corniche_and_camping()
    second_homes_and_mall()
    print("\nPreliminary screening only -- Thu/Fri/Sat shares and "
          "factors are stated assumptions, calibrate with local counts.")


if __name__ == "__main__":
    main()
