"""App: mining-transport screening demo (preliminary estimates).

Usage: python examples/mining_app.py [annual_ore_tonnes] [bulk_km]

Screens, with stated assumptions only (see
muroorkit/mining_transport.py): haul-road truck cycle and fleet for
an in-pit haul, worker buses for a camp shift change, phosphate /
bauxite bulk rail-vs-truck over a long corridor, dust-control
watering trucks, remote-site diesel logistics, and conveyor-vs-
trucking breakeven.  All production, distance and cost figures below
are illustrative inputs, not figures for any real Saudi mine,
railway or corridor.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from muroorkit import mining_transport as mt


def main(annual_ore_tonnes=5_000_000, bulk_km=600):
    print("MuroorKit mining-transport screen (preliminary, "
          "stated assumptions)")

    cycle = mt.haul_truck_cycle(3)
    daily_target = annual_ore_tonnes / 330
    fleet = mt.haul_fleet_requirement(
        daily_target, cycle["cycle_time_min"],
        cycle["effective_payload_t"])
    print(f"\nHaul trucks: 3 km one-way, 90 t trucks, "
          f"{annual_ore_tonnes:,.0f} t/yr ({daily_target:,.0f} t/day)")
    print(f"  cycle {cycle['cycle_time_min']:.1f} min "
          f"(loaded {cycle['loaded_haul_min']:.1f}, empty "
          f"{cycle['empty_return_min']:.1f}, fixed "
          f"{cycle['fixed_time_min']:.1f}); bottleneck "
          f"{cycle['bottleneck_component']}")
    print(f"  {cycle['trips_per_day']} trips/day, "
          f"{cycle['tonnes_per_day_per_truck']:,.0f} t/day per truck")
    print(f"  fleet {fleet['operating_trucks']} operating + "
          f"{fleet['spare_trucks']} spare = {fleet['total_trucks']} "
          f"trucks at {fleet['fleet_utilisation']:.0%} utilisation")
    grade = mt.haul_grade_power(150, 10, 15)
    print(f"  150 t gross on a 10% ramp at 15 km/h needs "
          f"{grade['engine_power_kw']:.0f} kW engine power (screen)")

    buses = mt.mine_worker_bus_fleet(800, 25, fuel_l_per_100km=35)
    print("\nWorker buses: 800 per shift, camp 25 km from site")
    print(f"  {buses['loaded_trips_per_direction']} loaded trips per "
          f"direction, cycle {buses['cycle_time_min']:.0f} min")
    print(f"  {buses['operating_buses']} operating + "
          f"{buses['spare_buses']} spare = {buses['total_buses']} "
          f"buses; {buses['bus_km_per_day']:,.0f} bus-km/day, "
          f"{buses['fuel_l_per_day']:,.0f} L/day")

    for commodity in ("phosphate", "bauxite"):
        bulk = mt.bulk_commodity_screen(commodity, annual_ore_tonnes,
                                        bulk_km)
        print(f"\nBulk {commodity}: {annual_ore_tonnes:,.0f} t/yr over "
              f"{bulk_km:g} km (illustrative)")
        print(f"  truck {bulk['truck_cost_sar_per_tonne']:.1f} SAR/t, "
              f"{bulk['truck_trips_per_day']:.0f} trips/day; rail "
              f"{bulk['rail_cost_sar_per_tonne']:.1f} SAR/t, "
              f"{bulk['trains_per_day']:.1f} trains/day")
        print(f"  cheaper: {bulk['cheaper_mode']}; breakeven distance "
              f"{bulk['breakeven_distance_km']:.0f} km; CO2 saving "
              f"{bulk['co2_saving_tonnes_per_year_rail_minus_truck']:,.0f} "
              f"t/yr by rail (screening factors)")

    dust = mt.dust_control_watering(
        3, vehicle_km_per_day=fleet["operating_trucks"]
        * cycle["truck_km_per_day"],
        dust_emission_factor_kg_per_vehicle_km=0.5)
    print("\nDust control: 3 km x 12 m haul road, 4 passes/day")
    print(f"  {dust['water_m3_per_day']:.0f} m3/day "
          f"({dust['water_m3_per_year']:,.0f} m3/yr), "
          f"{dust['loads_per_day']} tanker loads/day, "
          f"{dust['watering_trucks']} watering truck(s)")
    print(f"  dust {dust['uncontrolled_dust_kg_per_day']:.0f} -> "
          f"{dust['controlled_dust_kg_per_day']:.0f} kg/day at the "
          f"stated 75% control efficiency")

    fuel = mt.remote_fuel_logistics(60000, storage_capacity_l=400000)
    print("\nRemote fuel: 60,000 L/day, supply point 300 km away")
    print(f"  {fuel['deliveries_per_day']:.1f} deliveries/day, cycle "
          f"{fuel['delivery_cycle_hours']:.0f} h, "
          f"{fuel['total_tankers']} tankers")
    print(f"  storage autonomy "
          f"{fuel['autonomy_days_at_full_storage']:.1f} days; reorder "
          f"at {fuel['reorder_point_l']:,.0f} L; 7-day target needs "
          f"{fuel['required_storage_l_for_target_autonomy']:,.0f} L")

    conv = mt.conveyor_vs_trucking(annual_ore_tonnes, 10)
    print(f"\nConveyor vs trucking: {annual_ore_tonnes:,.0f} t/yr "
          f"over 10 km")
    print(f"  conveyor {conv['conveyor_cost_sar_per_tonne']:.2f} SAR/t "
          f"vs trucking {conv['trucking_cost_sar_per_tonne']:.2f} "
          f"SAR/t; cheaper: {conv['cheaper_option']}")
    print(f"  breakeven {conv['breakeven_annual_tonnes']:,.0f} t/yr or "
          f"{conv['breakeven_distance_km']:.0f} km; belt capacity "
          f"{conv['required_capacity_t_per_hour']:.0f} t/h, "
          f"{conv['annual_energy_kwh'] / 1e6:.1f} GWh/yr")


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 5_000_000,
         float(sys.argv[2]) if len(sys.argv) > 2 else 600)
