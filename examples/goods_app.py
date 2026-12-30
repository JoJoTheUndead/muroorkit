"""App: urban goods-movement screen for a Saudi city district (preliminary).

Freight cordon balance + restriction impact, delivery generation for a
retail building, loading-dock sizing / surge queue / appointments, kerb
loading, truck-route designation + detour cost, and off-hour delivery
benefit with receiver eligibility.  All defaults are stated assumptions
in muroorkit.goods_movement -- calibrate with local counts and surveys.
Usage: python examples/goods_app.py
"""
import sys
sys.path.insert(0, ".")
from muroorkit import goods_movement as gm


def main():
    print("== Urban freight cordon (district cordon count) ==")
    c = gm.urban_freight_cordon(1000, 900)
    print(f"1,000 in / 900 out: {c['through_veh_per_day']:.0f} through, "
          f"{c['terminating_veh_per_day']:.0f} terminating, "
          f"{c['originating_veh_per_day']:.0f} originating; "
          f"{c['tonnes_in_per_day']:.0f} t in vs "
          f"{c['tonnes_out_per_day']:.0f} t out")
    print(f"internal travel {c['internal_veh_km_per_day']:.0f} veh-km/day "
          f"({c['internal_pce_km_per_day']:.0f} pce-km at PCE 2.5)")
    hourly = [40, 25, 15, 10, 15, 35, 80, 120, 110, 95, 85, 80,
              75, 80, 85, 90, 105, 115, 95, 70, 60, 55, 50, 45]
    p = gm.cordon_hourly_profile(hourly, capacity_veh_per_h=100)
    print(f"peak hour index {p['peak_hour_index']} with "
          f"{p['peak_crossings']:.0f} crossings "
          f"({p['peak_share']:.1%} of day, {p['peak_to_mean']:.2f}x mean); "
          f"{p['hours_over_capacity']} h over 100 veh/h")

    print("\n== Peak-period truck restriction ==")
    r = gm.cordon_restriction_impact(1000, restricted_share=0.4)
    print(f"restricted entries {r['restricted_period_entries_before']:.0f} "
          f"-> {r['restricted_period_entries_after']:.0f} "
          f"(-{r['restricted_period_reduction_pct']:.0f}%): "
          f"{r['shifted_entries']:.0f} shifted, "
          f"{r['diverted_entries']:.0f} diverted, "
          f"{r['suppressed_or_consolidated_entries']:.0f} consolidated")
    print(f"daily entries {r['daily_entries_after']:.0f}, extra "
          f"{r['extra_veh_km_per_day']:.0f} veh-km/day from diversion")

    print("\n== Retail building: deliveries and loading dock ==")
    g = gm.land_use_delivery_generation(10_000, "retail")
    print(f"10,000 m2 retail -> {g['deliveries_per_day']:.0f} deliveries/day, "
          f"{g['peak_hour_deliveries']:.0f} in the peak hour "
          f"(assumed rate {g['rate_per_1000m2_day']}/1,000 m2/day)")
    d = gm.loading_dock_sizing(g["deliveries_per_day"])
    print(f"dock: {d['dock_doors']} doors (peak util "
          f"{d['peak_utilisation_with_doors']:.0%}), staging "
          f"{d['staging_area_m2']:.0f} m2, apron {d['apron_area_m2']:.0f} m2, "
          f"total {d['total_dock_area_m2']:.0f} m2")
    q = gm.dock_fluid_queue(arrivals_per_h=18, doors=d["dock_doors"])
    print(f"surge at 18 arrivals/h for 2 h: queue "
          f"{q['queue_at_surge_end']:.0f} trucks, max wait "
          f"{q['max_wait_min']:.0f} min, clears "
          f"{q['clearance_time_h_after_surge']} h after surge")
    a = gm.dock_appointment_capacity(d["dock_doors"],
                                     deliveries_per_day=g["deliveries_per_day"])
    print(f"appointments: {a['usable_slots_per_day']} usable slots/day, "
          f"demand fits = {a['demand_fits']} "
          f"(headroom {a['headroom_slots']:.0f})")
    k = gm.curb_loading_demand(6, available_curb_m=16)
    print(f"kerb: 6 deliveries/h needs {k['bays_needed']} bays "
          f"({k['curb_length_needed_m']:.0f} m); 16 m fits "
          f"{k['bays_that_fit']}, overflow "
          f"{k['overflow_deliveries_per_h']}/h, double-parking risk "
          f"{k['double_parking_risk']}")

    print("\n== Truck route designation ==")
    s = gm.truck_route_designation_screen(
        trucks_per_day=1200, lane_width_m=3.5, vertical_clearance_m=5.2,
        sensitive_frontage_share=0.15, pavement_score=75,
        crash_rate_per_100m_veh_km=4)
    print(f"candidate street score {s['weighted_score']}/100 "
          f"{s['component_scores']} -> {s['recommendation']} "
          f"(hard fails: {s['hard_fails'] or 'none'})")
    t = gm.truck_route_detour_impact(
        trucks_per_day=800, direct_km=5, designated_km=8,
        direct_speed_kmh=25, designated_speed_kmh=40,
        sensitive_km_on_direct=2)
    print(f"via designated route: +{t['extra_km_per_truck']} km, "
          f"{t['extra_time_min_per_truck']:+.0f} min, "
          f"SAR {t['extra_cost_sar_per_truck']}/truck, "
          f"SAR {t['extra_cost_sar_per_year']:,.0f}/year; removes "
          f"{t['sensitive_truck_km_removed_per_day']:.0f} sensitive "
          f"truck-km/day")

    print("\n== Off-hour (night) deliveries ==")
    e = gm.off_hour_eligibility_screen(200)
    print(f"of 200 receivers, {e['eligible_receivers']:.0f} eligible "
          f"({e['eligible_share']:.0%}) after staffing / secure-drop and "
          f"noise screening")
    o = gm.off_hour_delivery_benefit(200, shift_share=e["eligible_share"] * 0.5)
    print(f"shifting {o['shifted_deliveries_per_day']:.0f}/day saves "
          f"{o['time_saved_min_per_delivery']:.0f} min/delivery, "
          f"{o['vehicle_h_saved_per_day']:.1f} veh-h/day, net "
          f"SAR {o['net_saving_sar_per_day']}/day (breakeven extra cost "
          f"SAR {o['breakeven_extra_cost_sar_per_delivery']}/delivery); "
          f"noise not monetised -- check local conditions")


if __name__ == "__main__":
    main()
