"""App: Hajj operations screening demo (part 2).

Usage: python examples/hajj2_app.py

All scenario numbers are ILLUSTRATIVE inputs chosen to show the
arithmetic -- they are not official figures for the Jamarat,
Tawaf areas, any Mashair service, Mina, Arafat, or any real
period, and no rite timing, permit rule, allocation or medical
guidance is asserted.  Calibrate with local counts and current
official and medical guidance before using any output for a
real decision.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.hajj2 import (
    arafat_departure_wave,
    heat_crowd_combined_risk,
    jamarat_flow,
    mashair_train_capacity_screen,
    mina_tent_city_access,
    tawaf_density,
)


def jamarat_and_tawaf():
    print("== Jamarat flow + Tawaf density (illustrative) ==")
    jamarat = jamarat_flow(
        240_000, window_hours=12, effective_width_m=24,
        peak_hour_share=0.16, opposing_flow_share=0.05,
        stopping_points=3)
    print(f"  Jamarat route: peak {jamarat['peak_hour_pilgrims']:,.0f}/h "
          f"vs capacity {jamarat['capacity_pilgrims_per_h']:,.0f}/h "
          f"(utilisation {jamarat['peak_utilisation']:.2f}, "
          f"{jamarat['status']}); required width "
          f"{jamarat['required_effective_width_m']:.1f} m")
    print(f"  Peak density {jamarat['peak_density_ped_m2']:.2f} ped/m2 "
          f"({jamarat['density_band']}); "
          f"{jamarat['simultaneous_on_route_at_peak']:,.0f} people on "
          f"the route at the peak, "
          f"{jamarat['time_in_system_min']:.0f} min in the system")
    tawaf = tawaf_density(9_000, inner_radius_m=25, outer_radius_m=65,
                          avg_duration_min=50)
    print(f"  Tawaf annulus: {tawaf['people_present']:,.0f} present on "
          f"{tawaf['usable_area_m2']:,.0f} m2 usable = "
          f"{tawaf['density_ped_m2']:.2f} ped/m2 "
          f"({tawaf['density_band']}), "
          f"{tawaf['area_per_person_m2']:.2f} m2/person")
    print(f"  At the {tawaf['target_area_per_person_m2']:.1f} m2/person "
          f"screening target: occupancy "
          f"{tawaf['target_occupancy_people']:,.0f}, entry rate "
          f"{tawaf['entry_rate_at_target_per_h']:,.0f}/h "
          f"({tawaf['status']} at the stated entries); implied mean "
          f"speed {tawaf['implied_mean_speed_m_s']:.2f} m/s")


def mashair_and_mina():
    print("\n== Mashair train screen + Mina access (illustrative) ==")
    train = mashair_train_capacity_screen(
        180_000, window_hours=12, headway_min=4,
        train_capacity_places=1_200, peak_hour_share=0.16,
        platform_area_m2=8_000)
    print(f"  Train: peak {train['peak_hour_passengers']:,.0f}/h vs "
          f"provided {train['provided_places_per_h']:,.0f}/h "
          f"({train['provided_departures_per_h']:.0f} dep/h, "
          f"utilisation {train['peak_utilisation']:.2f}, "
          f"{train['status']}); required headway "
          f"{train['required_headway_min_at_peak']:.1f} min")
    print(f"  Fleet screen {train['trainsets_in_service']} in service "
          f"+ {train['spare_trainsets']} spare; boarding "
          f"{train['boarding_time_min']:.1f} min vs "
          f"{train['dwell_min']:.0f} min dwell "
          f"({train['dwell_status']}); platform utilisation "
          f"{train['platform_utilisation']:.2f}")
    mina = mina_tent_city_access(
        40_000, entry_lanes=24, persons_per_entry_lane_per_hour=700,
        path_effective_width_m=18, site_area_m2=600_000,
        service_vehicle_trips_per_day=2_400)
    print(f"  Mina sector: {mina['daily_one_way_person_trips']:,.0f} "
          f"one-way trips/day, peak direction "
          f"{mina['peak_direction_person_trips_per_h']:,.0f}/h; entry "
          f"utilisation {mina['entry_utilisation']:.2f}, path "
          f"utilisation {mina['path_utilisation']:.2f} "
          f"(binding: {mina['binding_constraint']}, {mina['status']})")
    print(f"  Buses {mina['bus_departures_per_h']} dep/h at the peak, "
          f"{mina['buses_in_service']} in service; combined motorised "
          f"peak {mina['combined_motorised_peak_vehicles_per_h']:,.0f} "
          f"veh/h; {mina['residents_per_hectare']:,.0f} residents/ha "
          f"gross")


def arafat_and_heat():
    print("\n== Arafat departure wave + heat/crowd risk (illustrative) ==")
    wave = arafat_departure_wave(
        300_000, [0.35, 0.30, 0.20, 0.10, 0.05],
        walk_path_effective_width_m=30, available_buses=900,
        train_capacity_places=1_200, train_headway_min=4)
    print(f"  Wave: peak interval {wave['peak_interval']} at "
          f"{wave['peak_rate_per_h']:,.0f}/h "
          f"({wave['peak_to_average_ratio']:.1f}x the average rate); "
          f"half departed by {wave['hours_to_half_departed']:.1f} h, "
          f"90% by {wave['hours_to_90pct_departed']:.1f} h from the "
          f"window start")
    print(f"  Peak by mode {wave['peak_rate_by_mode_per_h']}; binding "
          f"{wave['binding_mode']} at utilisation "
          f"{wave['governing_utilisation']:.2f} ({wave['status']}); "
          f"buses required at the peak "
          f"{wave['buses_required_at_peak']:,}")
    # Same crowd, two heat scenarios: shade/water/rest access and
    # lower density are the levers the index is meant to compare.
    exposed = heat_crowd_combined_risk(
        43, 18, density_ped_m2=2.2, exposure_hours=2.5,
        solar_radiation_w_m2=850, shade_share=0.2,
        mitigation_access_share=0.3, people_exposed=50_000)
    sheltered = heat_crowd_combined_risk(
        43, 18, density_ped_m2=1.0, exposure_hours=1.0,
        solar_radiation_w_m2=850, shade_share=0.8,
        mitigation_access_share=0.9, people_exposed=50_000)
    for label, result in (("exposed/dense", exposed),
                          ("shaded/metered", sheltered)):
        print(f"  Heat+crowd ({label}): adjusted apparent "
              f"{result['adjusted_apparent_temperature_c']:.1f} C, "
              f"index {result['combined_risk_index']:.0f} "
              f"({result['risk_band']}), dominant driver "
              f"{result['dominant_driver']}, interaction "
              f"{result['interaction_points']:.1f} points")


def main():
    jamarat_and_tawaf()
    mashair_and_mina()
    arafat_and_heat()
    print("\nPreliminary screening only -- stated assumptions, "
          "calibrate with local counts and official guidance.")


if __name__ == "__main__":
    main()
