"""Demo: agriculture-and-transport screening for hypothetical Saudi farms.

Preliminary screening only (see muroorkit.agriculture_transport docstring
for assumptions) -- not farm design, animal-welfare advice, food-safety
assessment, irrigation design, or road investment appraisal.  All farms,
yields, prices, and rates below are illustrative caller assumptions.

Usage: python examples/agriculture_app.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from muroorkit.agriculture_transport import (
    centre_pivot_access,
    centre_pivot_geometry,
    cold_chain_max_travel_time_h,
    cold_chain_option_comparison,
    date_harvest_logistics,
    date_harvest_profile,
    farm_access_route,
    farm_to_market_screen,
    harvest_peak_traffic,
    irrigation_tanker_schedule,
    irrigation_water_demand,
    livestock_journey_plan,
    packing_line_requirement,
    pivot_farm_layout,
    rural_road_prioritisation,
    tanker_schedule_for_fields,
)


def main():
    print("Agriculture & transport screening "
          "(preliminary, stated assumptions)\n")

    print("1) Date harvest: 2,000 palms (Al-Qassim style), 80 kg/palm, "
          "25-day window")
    harvest = date_harvest_logistics(
        2000, 80, 25, truck_capacity_t=10, picker_kg_per_day=150,
        crate_kg=10, peak_factor=1.6, packing_capacity_t_per_day=8)
    print(f"   total {harvest['total_t']:.0f} t; average "
          f"{harvest['avg_daily_t']} t/day, peak {harvest['peak_daily_t']} "
          f"t/day; {harvest['crates_total']:,} crates")
    print(f"   pickers needed {harvest['pickers_needed']}; truck loads "
          f"{harvest['truck_loads_total']} total, "
          f"{harvest['truck_loads_peak_day']} on the peak day; packing "
          f"keeps up with peak: {harvest['packing_keeps_up_with_peak']}")
    profile = date_harvest_profile(
        harvest["total_t"], [0.05, 0.10, 0.20, 0.30, 0.20, 0.10, 0.05])
    print(f"   caller ripening profile over {profile['window_days']} "
          f"stages: peak stage {profile['peak_day']} at "
          f"{profile['peak_day_tonnes']:.0f} t "
          f"({profile['peak_to_average_ratio']}x average)")
    lines = packing_line_requirement(harvest["peak_daily_t"], 1.5,
                                     operating_hours_per_day=10)
    print(f"   packing lines for the peak day at 1.5 t/h each: "
          f"{lines['required_lines']} "
          f"({lines['utilisation_at_required']:.0%} utilisation)")
    traffic = harvest_peak_traffic(harvest["peak_daily_t"], 10,
                                   season_days=25)
    print(f"   peak-day truck movements {traffic['vehicle_movements_per_day']:.0f}"
          f"/day, ~{traffic['peak_hour_movements']} in the peak hour")

    print("\n2) Livestock: 300 sheep, 420 km to market, summer afternoon "
          "vs night")
    for label, temp, rh in (("afternoon 44 C / 12% RH", 44, 12),
                            ("night 31 C / 35% RH", 31, 35)):
        plan = livestock_journey_plan(300, "sheep", 420, 60, temp, rh,
                                      deck_area_m2=14)
        heat = plan["heat"]
        print(f"   {label}: THI {heat['thi']} ({heat['band']}), max "
              f"screened {heat['max_screened_duration_h']} h vs elapsed "
              f"{plan['elapsed_h']} h -> within screen "
              f"{heat['within_screen']}; flags {plan['flags']}")
    print(f"   stocking: {plan['stocking']['decks_required']} decks on "
          f"{plan['stocking']['trucks_required']} trucks; water "
          f"~{plan['water_l']:.0f} L for the journey (screening rate)")

    print("\n3) Irrigation tankers: 50 ha at 6 mm/day, 20 km from source")
    demand = irrigation_water_demand(50, 6, application_efficiency=0.85,
                                     leaching_fraction=0.1)
    print(f"   net {demand['net_m3_per_day']:.0f} m3/day, gross "
          f"{demand['gross_m3_per_day']:.0f} m3/day")
    schedule = irrigation_tanker_schedule(
        demand["gross_m3_per_day"], 20, 20, 40, fleet_size=4)
    print(f"   {schedule['trips_required']} trips/day, cycle "
          f"{schedule['cycle_h']} h, {schedule['tankers_required']} "
          f"tankers required; a fleet of 4 delivers "
          f"{schedule['fleet_delivered_m3']:.0f} m3 "
          f"(shortfall {schedule['shortfall_m3']:.0f} m3)")
    fields = tanker_schedule_for_fields([
        {"name": "north_pivot", "daily_demand_m3": 190,
         "one_way_distance_km": 20},
        {"name": "south_pivot", "daily_demand_m3": 95,
         "one_way_distance_km": 10},
        {"name": "date_grove", "daily_demand_m3": 60,
         "one_way_distance_km": 6},
    ], tanker_capacity_m3=20)
    print(f"   three fields: {fields['total_trips_per_day']} trips, "
          f"{fields['total_vehicle_hours_per_day']} vehicle-hours/day; "
          f"shared fleet at least {fields['shared_fleet_lower_bound']}, "
          f"dedicated total {fields['dedicated_fleet_total']}")

    print("\n4) Rural-road upgrades: three candidate links, SAR 30m budget")
    common = {"voc_before_sar_per_km": 2.2, "voc_after_sar_per_km": 1.2,
              "value_of_time_sar_per_vehicle_hour": 35,
              "discount_rate": 0.06, "appraisal_years": 20}
    roads = rural_road_prioritisation([
        {"name": "grove_link", "length_km": 12, "aadt": 900,
         "speed_before_kmh": 25, "speed_after_kmh": 60,
         "capex_sar": 18_000_000,
         "produce_tonnes_per_year": 4000,
         "produce_value_sar_per_tonne": 8000,
         "produce_loss_before_share": 0.08,
         "produce_loss_after_share": 0.04, **common},
        {"name": "pivot_link", "length_km": 8, "aadt": 500,
         "speed_before_kmh": 30, "speed_after_kmh": 60,
         "capex_sar": 10_000_000, **common},
        {"name": "village_link", "length_km": 20, "aadt": 300,
         "speed_before_kmh": 35, "speed_after_kmh": 70,
         "capex_sar": 22_000_000, **common},
    ], budget_sar=30_000_000)
    for road in roads["projects"]:
        print(f"   #{road['rank']} {road['name']:<13} BCR "
              f"{road['benefit_cost_ratio']}, NPV SAR "
              f"{road['npv_sar']:,.0f}, saves "
              f"{road['vehicle_hours_saved_per_year']:,.0f} veh-h/yr")
    print(f"   greedy selection under budget: {roads['selected_projects']} "
          f"(SAR {roads['selected_capex_sar']:,.0f} spent, "
          f"SAR {roads['budget_remaining_sar']:,.0f} left)")

    print("\n5) Cold chain: 40 t of tomatoes, 600 km to market")
    options = cold_chain_option_comparison(40, 6_000, [
        {"name": "ambient_day", "distance_km": 600, "speed_kmh": 50,
         "temp_c": 42, "transport_cost_sar": 4_000},
        {"name": "ambient_night", "distance_km": 600, "speed_kmh": 50,
         "temp_c": 28, "transport_cost_sar": 4_500},
        {"name": "reefer", "distance_km": 600, "speed_kmh": 50,
         "temp_c": 15, "transport_cost_sar": 4_000,
         "refrigeration_cost_sar": 3_000},
    ], product="tomatoes")
    for option in options["options"]:
        print(f"   {option['name']:<14} {option['travel_h']:.0f} h at "
              f"{option['temp_c']:.0f} C: loss {option['loss_pct']:.1f}%, "
              f"net SAR {option['net_value_sar']:,.0f}")
    print(f"   best option: {options['best_option']}")
    print(f"   max travel time for <=5% loss at 42 C: "
          f"{cold_chain_max_travel_time_h(0.05, 'tomatoes', temp_c=42)} h; "
          f"at 15 C: "
          f"{cold_chain_max_travel_time_h(0.05, 'tomatoes', temp_c=15)} h")
    milk = farm_to_market_screen(20, 4_000, 150, speed_before_kmh=25,
                                 speed_after_kmh=60, product="milk",
                                 temp_c=6, loss_threshold_share=0.05)
    print(f"   milk over 150 km, 25 -> 60 km/h: loss "
          f"{milk['before']['loss_pct']:.1f}% -> "
          f"{milk['after']['loss_pct']:.1f}%, value saved SAR "
          f"{milk['value_saved_sar']:,.0f}; flags {milk['flags']}")

    print("\n6) Centre pivots (Al-Jouf style): r = 400 m")
    geometry = centre_pivot_geometry(400, corner_irrigation_share=0.5)
    print(f"   one pivot irrigates {geometry['irrigated_area_ha']:.1f} ha "
          f"of its {geometry['square_field_area_ha']:.0f} ha square "
          f"({geometry['irrigated_share_of_square_pct']:.1f}%); with half "
          f"the corners, {geometry['effective_irrigated_area_ha']:.1f} ha")
    access = centre_pivot_access(400, perimeter_track=True)
    print(f"   access tracks {access['total_track_length_m']:.0f} m take "
          f"{access['track_area_ha']:.2f} ha "
          f"({access['track_share_of_pivot_area_pct']:.1f}%); centre is "
          f"{access['centre_one_way_min']} min from the edge")
    layout = pivot_farm_layout(12, 400, include_perimeter_road=True)
    print(f"   12-pivot farm ({layout['columns']}x{layout['rows']} grid): "
          f"{layout['irrigated_area_ha']:.0f} ha irrigated in a "
          f"{layout['envelope_area_ha']:.0f} ha envelope, "
          f"{layout['total_road_km']} km of farm roads")
    route = farm_access_route([
        {"name": "pivot_track", "length_km": 6, "surface": "earth"},
        {"name": "gravel_link", "length_km": 14, "surface": "gravel"},
        {"name": "highway", "length_km": 80, "surface": "paved"},
    ])
    print(f"   farm-to-highway route: {route['total_length_km']:.0f} km in "
          f"{route['total_duration_min']:.0f} min "
          f"(avg {route['average_speed_kmh']} km/h, VOC index "
          f"{route['length_weighted_voc_index']})")


if __name__ == "__main__":
    main()
