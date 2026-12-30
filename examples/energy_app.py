"""App: energy-transport screening demo (preliminary estimates).

Usage: python examples/energy_app.py [route_km] [daily_ev_trips]

Screens, with stated assumptions only (see
muroorkit/energy_transport.py): highway EV charging spacing and
chargers per station, a hydrogen truck station, solar-canopy
parking yield, EV-fleet grid load, and battery fade in Gulf heat.
All traffic / price / irradiation figures below are illustrative
inputs, not figures for any real road or facility.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from muroorkit import energy_transport as et


def main(route_km=900, daily_ev_trips=1000):
    print("MuroorKit energy-transport screen (preliminary, "
          "stated assumptions)")

    net = et.ev_highway_network(route_km, rated_range_km=400,
                                daily_ev_trips=daily_ev_trips,
                                stop_fraction=0.30,
                                session_energy_kwh=45,
                                charger_power_kw=150)
    print(f"\nHighway EV charging: {route_km:g} km route, "
          f"{daily_ev_trips:g} EV trips/day")
    print(f"  effective range {net['effective_range_km']:.0f} km, "
          f"usable leg {net['usable_leg_km']:.0f} km, "
          f"spacing {net['actual_spacing_km']:.0f} km")
    print(f"  {net['intermediate_stations']} intermediate stations "
          f"at {net['station_positions_km']} km")
    print(f"  {net['daily_en_route_stops']:.0f} stops/day, "
          f"{net['peak_arrivals_per_h_per_station']:.1f} peak "
          f"arrivals/h/station, mean session "
          f"{net['mean_session_min']:.0f} min")
    print(f"  {net['chargers_per_station']} chargers/station "
          f"({net['total_chargers']} total), utilisation "
          f"{net['utilisation_per_station']:.0%}, mean wait "
          f"{net['mean_queue_wait_min']:.1f} min")
    print(f"  installed {net['installed_power_kw']:.0f} kW, "
          f"coincident peak {net['coincident_grid_peak_kw']:.0f} kW, "
          f"{net['daily_grid_energy_kwh']:.0f} kWh/day")

    h2 = et.hydrogen_truck_station(
        100, kg_per_truck_fill=40, delivery_payload_kg=1000,
        truck_consumption_kg_per_100km=8, tank_capacity_kg=50)
    print("\nHydrogen truck station: 100 trucks/day, 40 kg/fill")
    print(f"  {h2['service_time_min']:.0f} min/truck, "
          f"{h2['dispensers']} dispensers at "
          f"{h2['dispenser_utilisation']:.0%} utilisation")
    print(f"  {h2['daily_hydrogen_kg']:.0f} kg/day "
          f"({h2['annual_hydrogen_tonnes']:.0f} t/yr), storage "
          f"{h2['storage_kg']:.0f} kg, "
          f"{h2['deliveries_per_week']:.1f} deliveries/week")
    print(f"  usable tank range {h2['usable_tank_range_km']:.0f} km")

    solar = et.solar_canopy_yield(500, peak_sun_hours_per_day=6.0,
                                  ev_session_kwh=45)
    print("\nSolar canopy: 500-space car park, 6 peak sun-hours/day")
    print(f"  {solar['installed_capacity_kwp']:.0f} kWp over "
          f"{solar['canopy_area_m2']:.0f} m2, "
          f"{solar['daily_yield_kwh']:.0f} kWh/day, "
          f"{solar['annual_yield_mwh']:.0f} MWh/yr")
    print(f"  enough for {solar['ev_sessions_per_day']:.0f} EV "
          f"sessions/day; capacity factor "
          f"{solar['capacity_factor']:.1%}")

    fleet = et.ev_fleet_grid_load(
        1000, daily_km_per_vehicle=80, consumption_kwh_per_km=0.18,
        charger_power_kw=7, smart_charging_fraction=0.5,
        feeder_capacity_kw=5000, existing_peak_kw=1200)
    print("\nEV fleet grid load: 1000 vehicles, 80 km/day each")
    print(f"  {fleet['daily_grid_energy_kwh']:.0f} kWh/day, "
          f"window average {fleet['window_average_power_kw']:.0f} kW")
    print(f"  unmanaged peak {fleet['unmanaged_peak_kw']:.0f} kW -> "
          f"managed {fleet['managed_peak_kw']:.0f} kW with 50% "
          f"smart charging")
    print(f"  feeder headroom {fleet['feeder_headroom_kw']:.0f} kW "
          f"of {fleet['feeder_capacity_kw']:.0f} kW")

    fade = et.battery_degradation_heat(
        ambient_temp_c=40, years=5, equivalent_full_cycles_per_year=200,
        fast_charge_fraction=0.3, initial_range_km=400)
    heat = et.battery_charging_heat(150, duration_h=0.5,
                                    cooling_capacity_kw=5,
                                    battery_mass_kg=500)
    print("\nBattery in Gulf heat: 40 C ambient, 5 years, "
          "200 cycles/yr")
    print(f"  pack {fade['battery_temp_c']:.0f} C, ageing x"
          f"{fade['thermal_acceleration_factor']:.1f} "
          f"({fade['heat_stress']} heat stress), state of health "
          f"{fade['state_of_health_pct']:.0f}%")
    print(f"  range {fade['remaining_range_km']:.0f} km of 400 km; "
          f"80% end-of-life at {fade['years_to_end_of_life']:.1f} yr")
    print(f"  150 kW charging rejects {heat['heat_power_kw']:.0f} kW "
          f"of heat; with 5 kW cooling the pack gains "
          f"{heat['adiabatic_temp_rise_k']:.1f} K in 30 min "
          f"(adiabatic bound)")


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 900,
         float(sys.argv[2]) if len(sys.argv) > 2 else 1000)
