"""App: heritage-district screening demo (traffic calming, vibration
from traffic, visitor coach drop-off, pedestrianisation benefit).

Usage: python examples/heritage_app.py

All scenario numbers are ILLUSTRATIVE inputs chosen to show the
arithmetic -- they are not measurements from any Saudi historic
district, and every coefficient in muroorkit.heritage is a stated
placeholder to calibrate locally (speed surveys, vibration
monitoring, coach and pedestrian counts, and the governing
conservation requirements) before any real decision.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.heritage import (
    audit_traffic_calming_spacing,
    coach_bays_needed,
    coach_dropoff_capacity,
    coach_dropoff_curb_layout,
    pedestrianisation_benefit,
    pedestrianisation_break_even,
    traffic_calming_plan,
    traffic_vibration_screen,
    vibration_setback_needed,
)


def calming():
    print("== Historic district traffic calming (illustrative) ==")
    for device in ("speed_hump", "speed_table", "chicane"):
        r = traffic_calming_plan(400, 40, device_type=device,
                                 unit_cost=20_000,
                                 daily_vehicles=2000)
        print(f"  400 m street, 40 -> {r['target_speed_kmh']:.0f} "
              f"km/h with {device}: {r['devices_needed']} devices "
              f"every {r['achieved_spacing_m']:.0f} m, predicted "
              f"{r['predicted_speed_kmh']:.0f} km/h, "
              f"{r['device_delay_s_per_vehicle']:.0f} s delay per "
              f"vehicle ({r['daily_delay_vehicle_hours']:.1f} "
              f"veh-h/day), ~SAR {r['programme_cost']:,.0f} "
              f"[{r['heritage_note']}]")
    audit = audit_traffic_calming_spacing(400, [50, 100, 150],
                                          current_speed_kmh=40)
    print(f"  But the existing three tables are clustered: gaps "
          f"{audit['gaps_m']} m, so traffic still reaches "
          f"{audit['predicted_speed_in_longest_gap_kmh']:.0f} km/h "
          f"in the long gap ({audit['rating']}); "
          f"{audit['additional_devices_needed']} more at "
          f"{audit['suggested_new_positions_m']} m would fix it")
    impossible = traffic_calming_plan(400, 40, target_speed_kmh=12)
    print(f"  A 12 km/h target with speed tables: feasible "
          f"{impossible['feasible']} ({impossible['rating']}) -- "
          f"vehicles cross a table at "
          f"{impossible['crossing_speed_kmh']:.0f} km/h, so more "
          f"tables cannot help; pick a stronger device")


def vibration():
    print("\n== Vibration from traffic screen (illustrative) ==")
    bad = traffic_vibration_screen(
        5, 40, building_type="fragile_earthen",
        surface_type="sett_or_cobble", heavy_passes_per_day=100)
    print(f"  Heavy truck at 40 km/h on setts, 5 m from fragile "
          f"earthen fabric: PPV {bad['ppv_mm_s']:.1f} mm/s against "
          f"a {bad['threshold_mm_s']} mm/s screen "
          f"({bad['ppv_to_threshold_ratio']:.1f}x, {bad['rating']}); "
          f"halving speed gives "
          f"{bad['ppv_at_half_speed_mm_s']:.1f}, doubling distance "
          f"{bad['ppv_at_double_distance_mm_s']:.1f}")
    inverse = vibration_setback_needed(
        40, building_type="fragile_earthen",
        surface_type="sett_or_cobble", current_distance_m=5,
        max_available_setback_m=8)
    print(f"  Setback needed {inverse['setback_needed_m']:.1f} m "
          f"but the street offers "
          f"{inverse['max_available_setback_m']:.0f} m "
          f"({inverse['rating']}); at the current 5 m the speed "
          f"would have to fall to "
          f"{inverse['max_speed_at_current_distance_kmh']:.1f} "
          f"km/h, and even a perfect surface cannot fix it "
          f"(allowable surface factor "
          f"{inverse['max_surface_factor_at_current']:.2f} < 1.0) "
          f"-- reroute the trucks or slow them right down")
    car = traffic_vibration_screen(
        5, 40, building_type="fragile_earthen", vehicle_type="car",
        surface_type="sett_or_cobble")
    print(f"  The same street with cars only: PPV "
          f"{car['ppv_mm_s']:.1f} mm/s ({car['rating']}) -- the "
          f"governing vehicle is the whole story")


def coaches():
    print("\n== Visitor coach drop-off (illustrative) ==")
    capacity = coach_dropoff_capacity(3, 15, operating_hours=10,
                                      peak_coach_arrivals_per_h=9)
    print(f"  3 bays, 15 min dwell: "
          f"{capacity['coaches_per_h']:.1f} coaches/h, "
          f"{capacity['visitors_per_h']:.0f} visitors/h, "
          f"{capacity['visitors_per_day_capacity']:,.0f}/day; peak "
          f"9 coaches/h is {capacity['peak_utilization']:.0%} "
          f"utilisation ({capacity['rating']}), and dwell must "
          f"stay under {capacity['max_dwell_min_for_peak']:.0f} min")
    needed = coach_bays_needed(9, 15, existing_bays=2,
                               existing_curb_length_m=40)
    print(f"  That peak needs {needed['bays_needed']} bays and "
          f"{needed['curb_length_needed_m']:.0f} m of kerb; the "
          f"existing 2 bays / 40 m are "
          f"{needed['bay_shortfall']} bay and "
          f"{needed['curb_shortfall_m']:.0f} m short")
    layout = coach_dropoff_curb_layout(
        60, reserved_length_m=15, existing_footway_width_m=4.0,
        shaded_share_of_waiting_area=0.5)
    print(f"  A 60 m kerb with 15 m reserved fits "
          f"{layout['bays_that_fit']} coaches, but their "
          f"{layout['waiting_people']:.0f} waiting visitors need a "
          f"{layout['footway_width_needed_m']:.1f} m footway "
          f"(waiting depth plus clear width); the existing 4.0 m "
          f"is {layout['footway_shortfall_m']:.1f} m short and "
          f"{layout['waiting_people_unshaded']:.0f} people would "
          f"wait unshaded ({layout['rating']})")


def pedestrianisation():
    print("\n== Pedestrianisation benefit (illustrative) ==")
    r = pedestrianisation_benefit(
        300, 12, 800, 600,
        diversion_spare_capacity_veh_per_h=700,
        evaporated_trip_km=3.0,
        value_per_additional_visit=2.0,
        annual_operating_cost=500_000,
        crashes_per_year=4, value_per_crash_avoided=100_000)
    print(f"  300 m x 12 m street, access lane kept: "
          f"{r['area_reclaimed_m2']:,.0f} m2 reclaimed "
          f"({r['area_reclaimed_share']:.0%}), "
          f"{r['reclaimed_area_per_person_present_m2']:.1f} m2 per "
          f"person present, noise "
          f"{r['noise_change_db_on_street']:.0f} dB on the street")
    print(f"  Traffic: {r['access_traffic_veh_per_h']:.0f} veh/h "
          f"access stays, {r['evaporated_veh_per_h']:.0f} evaporate, "
          f"{r['rerouted_veh_per_h']:.0f} reroute against "
          f"{r['diversion_spare_capacity_veh_per_h']:.0f} spare; "
          f"break-even evaporation is only "
          f"{r['break_even_evaporation_share']:.1%}; net "
          f"{r['net_veh_km_change_per_h']:.0f} veh-km/h, "
          f"{r['co2_saved_tonnes_per_year']:.0f} t CO2/yr saved")
    print(f"  People: {r['current_pedestrians_per_h']:.0f} -> "
          f"{r['new_pedestrians_per_h']:.0f}/h, "
          f"{r['additional_visits_per_year']:,.0f} extra visits/yr; "
          f"benefit SAR {r['annual_benefit']:,.0f}/yr against "
          f"SAR {r['annual_operating_cost']:,.0f} cost (BCR "
          f"{r['benefit_cost_ratio']:.1f}, {r['rating']})")
    break_even = pedestrianisation_break_even(
        500_000, 2.0, 600, max_plausible_uplift_share=0.5)
    print(f"  Break-even: the scheme must earn "
          f"{break_even['required_additional_visits_per_year']:,.0f} "
          f"extra visits/yr, a "
          f"{break_even['required_uplift_share']:.1%} uplift -- "
          f"judge that against a trial closure, not optimism")
    over = pedestrianisation_benefit(
        300, 12, 800, 600, diversion_spare_capacity_veh_per_h=500)
    print(f"  With only 500 veh/h diversion spare it fails "
          f"({over['rating']}): evaporation would need to reach "
          f"{over['break_even_evaporation_share']:.0%}")


def main():
    calming()
    vibration()
    coaches()
    pedestrianisation()
    print("\nPreliminary screening only -- stated assumptions and "
          "placeholder coefficients, calibrate locally.")


if __name__ == "__main__":
    main()
