"""App: civilian logistics screen -- facility access, road convoy,
airfield landside and disaster-relief supply (preliminary).

Civilian planning only: staff/visitor traffic at a large facility's
gates, safe spacing and timing for a truck/bus convoy, passenger
ground transport at an airfield terminal, and food/water supply
routes for an affected population.  All defaults are stated
assumptions in muroorkit.defence_logistics -- calibrate locally.
Usage: python examples/defence_app.py
"""
import sys
sys.path.insert(0, ".")
from muroorkit import defence_logistics as dl


def main():
    print(dl.CIVILIAN_SCOPE_LABEL)

    print("\n== Facility access traffic (2,000 personnel) ==")
    d = dl.base_access_demand(2000, visitors_per_day=300,
                              service_vehicles_per_day=50)
    print(f"{d['staff_cars_per_day']:.0f} staff cars + "
          f"{d['staff_buses_per_day']:.0f} buses + "
          f"{d['visitor_cars_per_day']:.0f} visitor cars/day; "
          f"peak hour {d['peak_hour_vehicles_per_h']:.0f} veh/h")
    lanes = dl.gate_lanes_needed(d["peak_hour_vehicles_per_h"])
    print(f"entry lanes needed at 20 s/vehicle: {lanes} "
          f"(usable capacity "
          f"{dl.gate_capacity(lanes)['total_usable_capacity_veh_per_h']:.0f} "
          f"veh/h)")
    q = dl.gate_queue_backlog(d["peak_hour_vehicles_per_h"], lanes=2,
                              queue_storage_m=300)
    print(f"with only 2 lanes: overloaded={q['overloaded']}, backlog "
          f"{q['backlog_vehicles']:.0f} vehicles, queue "
          f"{q['queue_length_m']:.0f} m (spillback {q['spillback_m']:.0f} m "
          f"beyond 300 m storage), max wait {q['max_wait_min']:.0f} min")
    p = dl.base_parking_demand(2000, visitor_spaces=50)
    print(f"parking: {p['total_spaces']} spaces "
          f"({p['accessible_spaces']} accessible), "
          f"{p['parking_area_ha']} ha including circulation")
    i = dl.access_road_impact(d["peak_hour_vehicles_per_h"], 1000, 2000)
    print(f"access road v/c {i['vc_before']} -> {i['vc_after']} "
          f"in the peak hour")

    print("\n== Road convoy (20 trucks, 400 km) ==")
    c = dl.convoy_spacing(20)
    print(f"at 80 km/h / 3 s headway: spacing {c['spacing_m']} m, convoy "
          f"{c['convoy_length_m']:.0f} m long, passes a point in "
          f"{c['passing_time_min']} min")
    t = dl.convoy_travel_plan(400)
    print(f"400 km: {t['drive_h']} h driving + {t['rest_stops']} rest "
          f"stop(s) = {t['elapsed_h']} h elapsed "
          f"(tail arrives {t['tail_arrival_h']} h), average "
          f"{t['average_speed_kmh']} km/h")
    j = dl.convoy_junction_clearance(20)
    print(f"junction clearance at 30 km/h: {j['clearance_sec']:.0f} s "
          f"first-in to last-out")
    pk = dl.convoy_packets_needed(20, max_packet_length_m=500)
    print(f"split into packets <= 500 m: {pk['packets']} packets of "
          f"{pk['vehicles_per_packet']} vehicles, "
          f"{pk['packet_gap_m']:.0f} m gaps between packets")
    f = dl.convoy_fuel_plan(20, 1400, fuel_price_sar_per_l=2.0)
    print(f"1,400 km fuel: {f['total_fuel_l']:.0f} L total "
          f"(SAR {f['fuel_cost_sar']:.0f} at SAR 2/L), range "
          f"{f['range_km']:.0f} km, {f['refuelling_stops']} refuelling "
          f"stop(s)")

    print("\n== Airfield landside (10,000 passengers/day) ==")
    a = dl.airfield_landside_demand(10000, crew_and_staff_per_day=1000)
    print(f"{a['total_vehicles_per_day']:.0f} ground vehicles/day "
          f"({a['cars_per_day']:.0f} cars, {a['taxis_per_day']:.0f} taxis, "
          f"{a['buses_per_day']:.0f} buses); peak "
          f"{a['peak_hour_vehicles_per_h']:.0f} veh/h")
    curb = dl.airfield_curb_capacity(130, demand_veh_per_h=a[
        "peak_hour_cars_per_h"])
    print(f"130 m kerb: {curb['bays']} bays, capacity "
          f"{curb['total_capacity_veh_per_h']:.0f} veh/h vs peak car demand "
          f"{curb['demand_veh_per_h']:.0f} veh/h -- feasible="
          f"{curb['feasible']} (needs {curb['curb_length_needed_m']} m)")
    s = dl.airfield_shuttle_fleet(320)
    print(f"shuttle for 320 passengers/h: {s['buses_needed']} buses, "
          f"headway {s['headway_min']} min")
    cargo = dl.air_cargo_truck_docks(200)
    print(f"cargo shed 200 t/day: {cargo['truck_trips_per_day']} truck "
          f"trips/day, dock capacity "
          f"{cargo['dock_capacity_trips_per_day']:.0f}/day, "
          f"peak feasible={cargo['feasible_peak']}")

    print("\n== Disaster-relief supply (10,000 people, 7 days) ==")
    req = dl.relief_supply_requirement(10000, days=7)
    print(f"food {req['food_tonnes']} t, trucked water "
          f"{req['water_trucked_tonnes']} t (half sourced locally), other "
          f"{req['other_tonnes']} t -> {req['total_trucked_tonnes']} t "
          f"({req['tonnes_per_day']} t/day)")
    route = dl.relief_route_plan(120, circuity_factor=1.25, waypoint_stops=2)
    print(f"route: {route['road_distance_km']:.0f} road-km, one-way "
          f"{route['one_way_h']} h, truck cycle {route['cycle_time_h']} h")
    fleet = dl.relief_truck_fleet(req["total_trucked_tonnes"],
                                  cycle_time_h=route["cycle_time_h"],
                                  deadline_days=7)
    print(f"fleet: {fleet['loads']} loads, {fleet['trucks_needed']} trucks "
          f"to finish in 7 days ({fleet['loads_per_truck_per_day']} "
          f"loads/truck/day)")
    lanes = dl.relief_distribution_lanes(10000)
    print(f"distribution: {lanes['lanes_needed']} lanes to reach "
          f"{lanes['households']:.0f} households in one 8 h day")
    stock = dl.relief_stock_cover(500, req["tonnes_per_day"])
    print(f"warehouse: 500 t = {stock['days_of_cover']} days of cover, "
          f"reorder point {stock['reorder_point_tonnes']} t, "
          f"reorder now={stock['reorder_now']}")
    bottleneck = dl.route_bottleneck_capacity([
        {"name": "highway", "length_km": 50, "speed_kmh": 100,
         "capacity_veh_per_h": 1800},
        {"name": "bridge", "length_km": 5, "speed_kmh": 30,
         "capacity_veh_per_h": 600},
        {"name": "town", "length_km": 10, "speed_kmh": 40,
         "capacity_veh_per_h": 900},
    ], demand_veh_per_h=700)
    print(f"route bottleneck: {bottleneck['bottleneck_name']} at "
          f"{bottleneck['route_capacity_veh_per_h']:.0f} veh/h "
          f"(demand 700 veh/h, utilisation "
          f"{bottleneck['bottleneck_utilization']}, over capacity="
          f"{bottleneck['over_capacity']})")
    water = dl.water_trucking_plan(10000)
    print(f"water trucking if none is local: {water['daily_water_m3']:.0f} "
          f"m3/day, {water['loads_per_day']} tanker loads/day, "
          f"{water['tankers_needed']} tankers")


if __name__ == "__main__":
    main()
