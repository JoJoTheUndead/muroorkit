"""App: Saudi tourism transport screening demo.

Usage: python examples/tourism_app.py

All scenario numbers are ILLUSTRATIVE inputs chosen to show the
arithmetic -- they are not official figures for Diriyah, AlUla, any
Red Sea terminal, camp or event.  Calibrate with local counts before
using any output for a real decision.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.tourism import (
    cruise_terminal_landside,
    desert_camp_access_road,
    event_overlay_traffic,
    heritage_site_carrying_capacity,
    seasonal_peaking,
    shuttle_sizing,
)


def diriyah_heritage_and_shuttle():
    print("== Diriyah-style heritage quarter (illustrative) ==")
    site = heritage_site_carrying_capacity(
        usable_area_m2=18_000, area_per_visitor_m2=10,
        open_hours_per_day=10, avg_dwell_hours=2.5,
        correction_factors=[0.85, 0.9],   # fragile fabric, heat closure
        entry_lanes=6, visitors_per_entry_lane_per_hour=120)
    print(f"  PCC {site['physical_daily_visitors']:,.0f}/day -> "
          f"RCC {site['real_daily_visitors']:,.0f} -> "
          f"ECC {site['effective_daily_visitors']:,.0f}/day")
    print(f"  Entry capacity {site['entry_daily_capacity_visitors']:,.0f}"
          f"/day; governing {site['governing_daily_visitors']:,.0f}/day "
          f"({site['binding_constraint']})")
    print(f"  Peak hour {site['peak_hour_visitors']:,.0f} visitors "
          f"({site['peak_to_average_hour_ratio']:.1f}x the flat average)")
    shuttle = shuttle_sizing(
        site["peak_hour_visitors"], vehicle_capacity=45,
        one_way_time_min=18, max_headway_min=10, route_length_km=7)
    print(f"  Shuttle for the peak hour: {shuttle['vehicles_in_service']}"
          f" in service + {shuttle['spare_vehicles']} spare = "
          f"{shuttle['total_fleet_vehicles']} vehicles, "
          f"{shuttle['provided_headway_min']:.1f} min headway, "
          f"{shuttle['vehicle_km_per_day']:,.0f} veh-km/day")


def alula_seasonality_and_camp():
    print("\n== AlUla-style seasonality + desert camp (illustrative) ==")
    # Winter-peaked monthly profile, quiet hot summer.
    monthly = [42_000, 38_000, 34_000, 22_000, 12_000, 6_000,
               5_000, 6_000, 11_000, 24_000, 36_000, 44_000]
    season = seasonal_peaking(monthly)
    print(f"  Annual {season['annual_visitors']:,.0f}; peak month "
          f"{season['peak_month']} ({season['peak_month_share']:.0%} of "
          f"the year), seasonality ratio "
          f"{season['seasonality_ratio_peak_to_low_month']:.1f}x")
    print(f"  Design peak day {season['design_peak_day_visitors']:,.0f} "
          f"visitors = {season['design_peak_day_factor_vs_annual_average_day']:.1f}x "
          f"the annual average day -- size gates/shuttles for this, "
          f"not the average")
    camp = desert_camp_access_road(
        bed_capacity=240, occupancy_rate=0.75, avg_stay_nights=2.5,
        staff_on_site=70, staff_vehicles_on_site=15,
        road_capacity_veh_h_two_way=120, background_peak_veh_h=25,
        capacity_reduction_factor=0.85)   # graded road, dust
    print(f"  Camp: {camp['guests_on_site']:.0f} guests on site, "
          f"{camp['total_vehicle_trips_per_day']:.0f} veh trips/day on "
          f"the access road, peak {camp['peak_hour_veh_h_two_way']:.1f} "
          f"veh/h two-way")
    print(f"  With background traffic v/c = {camp['vc_ratio']:.2f} "
          f"({camp['status']}); parking {camp['total_parking_spaces']} "
          f"spaces")


def red_sea_cruise_and_event():
    print("\n== Red Sea cruise call + event overlay (illustrative) ==")
    cruise = cruise_terminal_landside(
        passengers_onboard_arriving=3_200, departing_passengers=3_000,
        crew_ashore=250, overlap_fraction=0.3)
    print(f"  Ashore {cruise['total_ashore_persons']:,.0f} people "
          f"({cruise['excursion_passengers']:,.0f} on excursions); "
          f"combined landside peak "
          f"{cruise['combined_peak_persons_per_h']:,.0f} persons/h")
    print(f"  Peak vehicles {cruise['combined_peak_vehicles_per_h']:.0f}"
          f"/h; curb bays {cruise['curb_bays_by_mode']} = "
          f"{cruise['total_curb_bays']} total")
    event = event_overlay_traffic(
        base_peak_hour_veh_h_two_way=1_400, event_attendance=12_000,
        road_capacity_veh_h_two_way=3_200)
    print(f"  Event: {event['attendees_present']:,.0f} present, "
          f"{event['governing_phase']} peak "
          f"{event['governing_event_peak_veh_h']:,.0f} veh/h on a "
          f"{event['retained_base_veh_h_two_way']:,.0f} veh/h base")
    print(f"  Combined {event['combined_peak_veh_h_two_way']:,.0f} veh/h "
          f"two-way, v/c {event['vc_ratio']:.2f} ({event['status']}); "
          f"parking {event['event_parking_spaces']:,} spaces, "
          f"{event['shuttle_bays']} shuttle bays")


def main():
    diriyah_heritage_and_shuttle()
    alula_seasonality_and_camp()
    red_sea_cruise_and_event()
    print("\nPreliminary screening only -- stated assumptions, "
          "calibrate with local counts.")


if __name__ == "__main__":
    main()
