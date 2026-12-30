"""App: SPECULATIVE future-mobility screening demo.

Usage: python examples/future_app.py

All scenario numbers are ILLUSTRATIVE inputs chosen to show the
arithmetic -- they are not official figures for any vertiport,
hyperloop, shuttle operator or MaaS platform, and nothing here
is a forecast.  Nothing here models flight safety, tube
engineering or automation performance; pads, pods and shuttles
are capacities and cycle times only.  Calibrate with local
counts before using any output for a real decision.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.future_mobility import (
    autonomous_shuttle_loop,
    evtol_vertiport_landside,
    hyperloop_station_access_screen,
    mobility_as_a_service_bundle,
    speculative_future_mobility_screen,
)

MAAS_MODES = {
    "transit": {"trips_per_month": 40, "payg_price_sar_per_trip": 5,
                "included_trips_per_month": 30,
                "overage_discount_fraction": 0.5, "co2_kg_per_trip": 1.0},
    "ridehail": {"trips_per_month": 10, "payg_price_sar_per_trip": 30,
                 "included_trips_per_month": 4,
                 "overage_discount_fraction": 0.2, "co2_kg_per_trip": 4.0},
    "micromobility": {"trips_per_month": 20, "payg_price_sar_per_trip": 8,
                      "included_trips_per_month": 20,
                      "overage_discount_fraction": 0.5,
                      "co2_kg_per_trip": 0.1},
}


def vertiport():
    print("== eVTOL vertiport landside (speculative) ==")
    result = evtol_vertiport_landside(
        peak_passengers_per_hour=600, pads_supply=25,
        curb_bays_supply=10, parking_supply_spaces=100,
        chargers_supply=10, access_road_capacity_veh_h=500,
        background_veh_h=100)
    print(f"  {result['peak_passengers_per_hour']:,.0f} pax/h -> "
          f"{result['pad_movements_per_hour']:,.0f} pad movements/h, "
          f"{result['pads_required']} pads required vs "
          f"{result['pads_supply']:,.0f} supplied "
          f"({result['pad_status']})")
    print(f"  Landside {result['road_movements_per_hour']:,.0f} road "
          f"movements/h (empty taxi/car legs included); curb "
          f"{result['curb_bays_required']} bays ({result['curb_status']}); "
          f"parking {result['parking_spaces_needed']} spaces "
          f"({result['parking_status']}); chargers "
          f"{result['chargers_required']} ({result['charger_status']})")
    print(f"  If {result['cancelled_flight_share']:.0%} of flights "
          f"cancel: {result['displaced_passengers_per_hour']:,.0f} "
          f"displaced pax/h need a backup fleet of "
          f"{result['backup_shuttle_fleet']} shuttles; road v/c "
          f"{result['road_vc_ratio']:.2f} ({result['road_status']})")


def hyperloop():
    print("\n== Hyperloop station access (speculative) ==")
    result = hyperloop_station_access_screen(
        peak_passengers_per_hour_per_direction=1_000,
        curb_bays_supply=10, transit_bays_supply=2,
        parking_supply_spaces=1_000, concourse_supply_m2=500,
        gate_lanes=5, gate_rate_per_lane_per_hour=250,
        access_road_capacity_veh_h=1_000, background_veh_h=200)
    print(f"  Pods carry "
          f"{result['pod_capacity_passengers_per_hour_per_direction']:,.0f} "
          f"pax/h/direction at {result['headway_s']:.0f} s headway "
          f"(utilisation {result['pod_utilisation']:.2f}); demand "
          f"allows headway up to "
          f"{result['max_headway_s_for_demand']:.0f} s")
    print(f"  Door-to-door {result['door_to_door_min']:.0f} min vs "
          f"{result['alternative_total_min']:.0f} min alternative "
          f"(saving {result['time_saving_min']:.0f} min); access+egress "
          f"is {result['access_plus_egress_share_of_door_to_door']:.0%} "
          f"of the trip, budget "
          f"{result['max_access_plus_egress_min_to_match_alternative']:.0f} "
          f"min")
    print(f"  Landside: curb {result['curb_bays_required']} bays "
          f"({result['curb_status']}), parking "
          f"{result['parking_spaces_needed']:,} spaces "
          f"({result['parking_status']}), concourse "
          f"{result['concourse_area_needed_m2']:,.0f} m2 "
          f"({result['concourse_status']}); governing constraint "
          f"{result['governing_constraint']}, flags {result['flags']}")


def shuttle_loop():
    print("\n== Autonomous shuttle loop (speculative) ==")
    result = autonomous_shuttle_loop(
        loop_length_km=6, stops=10, demand_passengers_per_hour=168,
        dwell_s_per_stop=30, chargers_supply=2,
        operating_cost_sar_per_vehicle_hour=120,
        grid_co2_kg_per_kwh=0.5)
    print(f"  Cycle {result['cycle_time_min']:.0f} min; "
          f"{result['governing_requirement']} governs at "
          f"{result['required_departures_per_hour']:.0f} departures/h; "
          f"fleet {result['fleet_in_service']} in service + "
          f"{result['spare_vehicles']} spares")
    print(f"  Headway {result['actual_headway_min']:.0f} min, mean wait "
          f"{result['mean_wait_min']:.1f} min; "
          f"{result['daily_passengers']:,.0f} passengers/day, "
          f"{result['daily_vehicle_km']:,.0f} veh-km/day, "
          f"{result['daily_energy_kwh']:,.0f} kWh/day, "
          f"{result['chargers_required']} chargers")
    print(f"  Supervisors {result['remote_supervisors_per_shift']} per "
          f"shift; cost {result['daily_operating_cost_sar']:,.0f} SAR/day "
          f"= {result['operating_cost_sar_per_passenger']:.2f} "
          f"SAR/passenger")


def maas_bundle():
    print("\n== Mobility-as-a-service bundle (speculative) ==")
    result = mobility_as_a_service_bundle(
        MAAS_MODES, subscription_sar_per_month=300,
        monthly_income_sar=6_000, eligible_population=10_000,
        uptake_share=0.1, subsidy_sar_per_subscriber_per_month=50)
    print(f"  Pay-as-you-go {result['payg_cost_sar_per_month']:,.0f} "
          f"SAR/month vs bundle {result['bundle_cost_sar_per_month']:,.0f} "
          f"(saving {result['saving_sar_per_month']:,.0f}, "
          f"{result['saving_share_of_payg']:.0%}; like-for-like saving "
          f"{result['saving_at_baseline_trips_sar']:,.0f} before induced "
          f"trips)")
    print(f"  Break-even at {result['break_even_trips_per_month']:.0f} "
          f"trips/month ({result['break_even_trip_scale']:.2f}x baseline); "
          f"bundle is {result['bundle_cost_share_of_income']:.1%} of "
          f"monthly income")
    print(f"  Net CO2 {result['bundle_net_co2_kg_per_month']:.0f} "
          f"kg/month vs {result['baseline_co2_kg_per_month']:.0f} "
          f"baseline (gross {result['bundle_gross_co2_kg_per_month']:.0f} "
          f"before avoided car trips); {result['subscribers']:,.0f} "
          f"subscribers, operator receipts "
          f"{result['monthly_operator_receipts_sar']:,.0f} SAR/month")


def combined_screen():
    print("\n== Combined future-mobility hub (labelled scenario, "
          "not a forecast) ==")
    result = speculative_future_mobility_screen(
        "Scenario hub", vertiport_peak_passengers_per_hour=600,
        hyperloop_peak_passengers_per_hour_per_direction=1_000,
        shuttle_demand_passengers_per_hour=168,
        road_capacity_veh_h=1_000, parking_supply_spaces=2_000,
        curb_bays_supply=50, maas_modes=MAAS_MODES,
        maas_subscription_sar_per_month=300, background_veh_h=1_000)
    print(f"  Combined road peak "
          f"{result['combined_road_peak_veh_h']:,.0f} veh/h vs "
          f"{result['road_capacity_veh_h']:,.0f} capacity "
          f"({result['road_status']})")
    print(f"  Parking {result['parking_spaces_needed']:,} spaces "
          f"({result['parking_status']}); curb "
          f"{result['curb_bays_needed']} bays ({result['curb_status']}); "
          f"MaaS saving {result['maas_saving_sar_per_month']:,.0f} "
          f"SAR/month (reported, not a capacity)")
    print(f"  Governing constraint {result['governing_constraint']} at "
          f"{result['governing_ratio']:.2f}x "
          f"({result['overall_status']}); flags: {result['flags']}")


def main():
    vertiport()
    hyperloop()
    shuttle_loop()
    maas_bundle()
    combined_screen()
    print("\nSpeculative preliminary screening only -- stated "
          "assumptions, not official figures or forecasts; "
          "calibrate with local counts.")


if __name__ == "__main__":
    main()
