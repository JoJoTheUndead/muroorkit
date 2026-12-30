"""App: night-transport screening demo (preliminary estimates).

Usage: python examples/night_app.py [daily_trips] [deliveries_per_day]

Screens, with stated assumptions only (see
muroorkit/night_transport.py): a three-route night-bus network and
its subsidy, stop walk-coverage, street lighting vs night crashes
on an arterial, the late-night taxi surge hour, the Ramadan night
activity shift against a normal-day template, and freight night
delivery.  All demand, fare, crash and cost figures below are
illustrative inputs, not figures for any real Saudi city or
operator.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from muroorkit import night_transport as nt


def main(daily_trips=400_000, deliveries_per_day=2_000):
    print("MuroorKit night-transport screen (preliminary, "
          "stated assumptions)")

    screen = nt.night_transport_screen(
        daily_trips=daily_trips, deliveries_per_day=deliveries_per_day)
    net = screen["night_bus_network"]
    print("\nNight buses: 3 routes, 30/30/60-min headways, "
          "00:00-05:00 (route 3 from 23:00)")
    for index, route in enumerate(net["routes"], start=1):
        print(f"  route {index}: {route['route_length_km']:g} km, "
              f"cycle {route['cycle_min']:.0f} min, "
              f"{route['operating_buses']} buses (+"
              f"{route['spare_buses']} spare), wait "
              f"{route['average_wait_min_random_arrival']:.0f} min, "
              f"carries {route['carried_pax_per_night']:,.0f} pax/night")
    print(f"  network: {net['total_buses_with_spares']} buses, "
          f"{net['bus_km_per_night']:,.0f} bus-km/night, "
          f"{net['carried_pax_per_night']:,.0f} pax/night, subsidy "
          f"{net['subsidy_sar_per_night']:,.0f} SAR/night at the "
          f"stated 220 SAR/bus-hour and 4 SAR fare")
    coverage = screen["stop_coverage"]
    print(f"  stop coverage (1,000 m spacing, 400 m walk): "
          f"{coverage['covered_share_of_corridor']:.0%} of corridor, "
          f"{coverage['population_in_catchment']:,.0f} people in "
          f"catchment at the stated density")

    lighting = screen["lighting"]
    risk = nt.night_crash_relative_risk(30, 100, 0.15)
    print("\nLighting vs night crashes: 5 km arterial, AADT 40,000, "
          "15% of traffic at night")
    print(f"  illustrative counts (30 of 100 crashes at night) give "
          f"night-vs-day relative risk "
          f"{risk['night_vs_day_relative_risk']:.2f}")
    print(f"  expected night crashes "
          f"{lighting['expected_night_crashes_per_year_before']:.1f}/yr "
          f"-> {lighting['expected_night_crashes_per_year_after']:.1f}"
          f"/yr at the stated CMF 0.75 "
          f"({lighting['crashes_saved_per_year']:.2f} saved)")
    print(f"  {lighting['luminaires']} luminaires, "
          f"{lighting['energy_kwh_per_year']:,.0f} kWh/yr with 25% "
          f"dimming; BCR {lighting['benefit_cost_ratio']:.2f}, "
          f"payback {lighting['simple_payback_years']:.0f} years "
          f"(sensitivity-test the CMF before believing either)")

    taxi = screen["taxi_surge"]
    print("\nLate-night taxis: 900 trips/h demand, 350 active drivers")
    print(f"  capacity {taxi['capacity_trips_per_hour']:.0f} trips/h, "
          f"demand/supply {taxi['demand_supply_ratio']:.2f}, surge "
          f"x{taxi['surge_multiplier']:.2f} "
          f"({taxi['fare_before_surge_sar']:.0f} -> "
          f"{taxi['fare_sar']:.1f} SAR on the stated fare inputs)")
    print(f"  served {taxi['served_trips_per_hour']:.0f}/h, unmet "
          f"{taxi['unmet_trips_per_hour']:.0f}/h, wait about "
          f"{taxi['estimated_wait_min']:.0f} min, driver gross "
          f"{taxi['driver_gross_sar_per_hour']:.0f} SAR/h; balancing "
          f"surge x{taxi['balancing_surge_multiplier']:.2f}")
    needed = nt.taxi_supply_needed(900)
    print(f"  serving 900/h at 85% utilisation needs "
          f"{needed['drivers_needed']} drivers")

    ramadan = screen["ramadan_shift"]
    print(f"\nRamadan shift: {daily_trips:,.0f} trips/day, iftar "
          f"{ramadan['iftar_hour']:02d}:00 (stated template)")
    print(f"  night (22:00-05:00) share "
          f"{ramadan['night_share_normal']:.0%} normal -> "
          f"{ramadan['night_share_ramadan']:.0%} Ramadan "
          f"({ramadan['night_trips_change']:+,.0f} night trips)")
    print(f"  peak hour {ramadan['peak_hour_normal']:02d}:00 normal "
          f"-> {ramadan['peak_hour_ramadan']:02d}:00 Ramadan, peak "
          f"ratio x{ramadan['peak_hour_ratio_ramadan_over_normal']:.2f};"
          f" pre-iftar hour at "
          f"{ramadan['pre_iftar_dip_ratio']:.0%} of the same normal "
          f"hour; 4 post-iftar hours carry "
          f"{ramadan['post_iftar_4h_share']:.0%} of the day")

    freight = screen["freight_night_delivery"]
    print(f"\nFreight night delivery: {deliveries_per_day:,.0f} "
          f"deliveries/day, 40% shifted to night")
    print(f"  {freight['shifted_deliveries_per_night']:,.0f} shifted, "
          f"{freight['night_routes']} routes, "
          f"{freight['trucks_needed']} trucks in the 6 h window; "
          f"route {freight['day_route_hours']:.1f} h by day -> "
          f"{freight['night_route_hours']:.1f} h at night")
    print(f"  saving {freight['saving_sar_per_route']:+,.0f} SAR/route "
          f"at a 25% night premium plus receiver staffing; breakeven "
          f"premium {freight['breakeven_night_premium_fraction']:.0%}")
    print(f"  CO2 saved {freight['co2_kg_saved_per_night']:.0f} kg/night"
          f" (stated factors); curb-bay shortfall "
          f"{freight['curb_bay_shortfall']} against 25 bays")


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 400_000,
         float(sys.argv[2]) if len(sys.argv) > 2 else 2_000)
