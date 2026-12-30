"""App: city-logistics screen for a Saudi district (preliminary).

Dark-store radius/catchment, a SPECULATIVE drone screen, cargo bike vs
van, consolidation-centre benefit, Riyadh mega-project construction
trucks + concrete pour, and waste-collection routing.  All defaults are
stated assumptions in muroorkit.logistics_city -- calibrate locally.
Usage: python examples/logistics_app.py
"""
import sys
sys.path.insert(0, ".")
from muroorkit import logistics_city as lc


def main():
    print("== Dark store (quick commerce) ==")
    for promise in (20, 30, 45):
        r = lc.dark_store_delivery_radius(promise)
        c = lc.dark_store_catchment(r["radius_km"], 8000)
        print(f"promise {promise} min -> radius {r['radius_km']} km, "
              f"catchment {r['catchment_area_km2']} km2, "
              f"~{c['captured_orders_per_day']:.0f} captured orders/day "
              f"at 8,000 pop/km2")
    print(f"stores to cover 100 km2 at 20-min radius: "
          f"{lc.dark_stores_needed(100, lc.dark_store_delivery_radius(20)['radius_km'])}")
    t = lc.dark_store_throughput(pickers=6, pick_min_per_order=4,
                                 riders=20, round_trip_min=25)
    print(f"throughput: {t['orders_per_shift']:.0f} orders/shift, "
          f"bottleneck = {t['bottleneck']}")

    print("\n== Drone delivery (SPECULATIVE) ==")
    d = lc.drone_delivery_screen(distance_km=3, payload_kg=1.5,
                                 temperature_c=45)
    print(d["label"])
    print(f"3 km / 1.5 kg at 45C: feasible={d['feasible']}, "
          f"derated range {d['effective_range_km']} km vs "
          f"{d['required_range_km']} km required, "
          f"delivery {d['delivery_time_min']} min; "
          f"fleet for 30 orders/h = "
          f"{lc.drone_fleet_needed(30, d['cycle_time_min'])}")

    print("\n== Cargo bike vs van (dense district round) ==")
    b = lc.cargo_bike_vs_van(stops=80, parcels=90, area_km2=4, stem_km=2,
                             temperature_c=44)
    for mode in ("cargo_bike", "van"):
        m = b[mode]
        print(f"{mode}: {m['trips']} trip(s), {m['total_km']} km, "
              f"SAR {m['cost_sar']}, {m['co2_kg']} kg CO2")
    print(f"winner by cost: {b['winner_by_cost']} "
          f"(saves SAR {b['cost_saving_sar']}); bike heat risk "
          f"{b['cargo_bike']['heat_risk']} at 44C -- plan shifts/shade")

    print("\n== Urban consolidation centre (4,000 parcels/day) ==")
    c = lc.consolidation_centre_benefit(4000)
    print(f"centre vehicle-km {c['centre_vehicle_km_before']:.0f} -> "
          f"{c['centre_vehicle_km_after']:.0f} "
          f"(-{c['centre_vehicle_km_saving_pct']}%), "
          f"CO2 {c['co2_before_kg']:.0f} -> {c['co2_after_kg']:.0f} kg")
    print(f"cost SAR {c['cost_before_sar']:.0f} -> {c['cost_after_sar']:.0f} "
          f"at SAR 1.50/parcel handling; breakeven handling = "
          f"SAR {c['breakeven_handling_sar_per_parcel']}/parcel")

    print("\n== Construction logistics (Riyadh mega-project) ==")
    trips = lc.construction_truck_trips(10000, 12, working_days=20)
    print(f"10,000 m3 spoil in 12 m3 trucks: {trips['total_loads']} loads, "
          f"{trips['loads_per_day']}/day, "
          f"{trips['peak_hour_movements']} peak-hour movements")
    s = lc.construction_truck_schedule(loads_per_day=80)
    print(f"80 loads/day in a 10 h window: feasible={s['feasible']}, "
          f"bottleneck={s['bottleneck']} "
          f"(max {s['max_loads_in_window']:.0f} loads), "
          f"slot every {s['slot_interval_min']} min")
    p = lc.concrete_pour_logistics(800, temperature_c=44,
                                   fleet_available=12)
    print(f"800 m3 pour at 60 m3/h: {p['total_loads']} mixer loads, "
          f"need {p['mixers_needed']} mixers (12 available -> "
          f"continuous={p['continuous_pour_feasible']}, "
          f"achievable {p['achievable_pour_rate_m3_per_h']} m3/h), "
          f"heat caution={p['heat_caution']} (consider night pour)")
    i = lc.construction_traffic_impact(80, 1800, 2200)
    print(f"access road v/c {i['vc_before']} -> {i['vc_after']} "
          f"(+{i['added_pc_per_h']:.0f} pc/h from construction trucks)")

    print("\n== Waste collection (district of 100,000) ==")
    g = lc.waste_generation(100000)
    print(f"waste: {g['generated_tonnes_per_day']:.0f} t/day generated, "
          f"{g['collected_tonnes_per_day']:.0f} t/day collected")
    w = lc.waste_collection_estimate(stops=2000, area_km2=25,
                                     waste_tonnes=g[
                                         "collected_tonnes_per_day"])
    print(f"routing: {w['loads']} loads, {w['total_km']:.0f} km "
          f"({w['collection_km']:.0f} collection + {w['haul_km']:.0f} haul), "
          f"{w['total_work_h']:.0f} work-hours -> {w['trucks_needed']} "
          f"trucks/shift")
    ts = lc.transfer_station_benefit(g["collected_tonnes_per_day"])
    print(f"transfer station: haul {ts['haul_km_direct']:.0f} -> "
          f"{ts['haul_km_via_transfer']:.0f} km, breakeven handling "
          f"SAR {ts['breakeven_handling_sar_per_tonne']}/t")
    f = lc.container_collection_frequency(1100, 300)
    print(f"1,100 L container at 300 L/day: collect every "
          f"{f['collection_interval_days']} days "
          f"({f['collections_per_week']}x/week, bound by "
          f"{f['binding_constraint']})")


if __name__ == "__main__":
    main()
