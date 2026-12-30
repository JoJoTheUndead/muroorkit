"""Demo: emergency-operations screening for a hypothetical wadi-edge
district facing a flood evacuation.

Preliminary screening only (see muroorkit.emergency_ops docstring for
assumptions) -- not an evacuation plan, contraflow design, flood-rescue
authorisation, shelter standard, or fuel-supply plan.

Usage: python examples/emergency_app.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from muroorkit.emergency_ops import (
    contraflow_capacity,
    emergency_ops_screen,
    evacuation_screen,
    flood_boat_rescue_capacity,
    flood_rescue_boat_access_screen,
    fuel_pumps_required,
    fuel_station_queue,
    shelter_parking_demand,
)


def main():
    print("Emergency operations screening (preliminary, stated assumptions)\n")

    print("1) Evacuation clearance: 30,000 people, flood in 6 h")
    base = evacuation_screen(30_000, 3600, available_time_min=360,
                             background_vehicles=800)
    demand, clearance = base["demand"], base["clearance"]
    print(f"   vehicles: {demand['cars']:,} cars + {demand['buses']} buses "
          f"({demand['other_mode_people']:,.0f} people other modes)")
    print(f"   2 outbound lanes (3,600 veh/h): clears in "
          f"{clearance['clearance_time_min']:.0f} min, margin "
          f"{clearance['margin_min']:.0f} min, "
          f"clears in time: {clearance['clears_in_time']}")

    print("\n2) Contraflow: reverse 1 of 3 inbound lanes")
    contra = contraflow_capacity(2, 1, inbound_lanes=3, window_h=6)
    print(f"   capacity {contra['normal_capacity_veh_h']:,.0f} -> "
          f"{contra['contraflow_capacity_veh_h']:,.0f} veh/h "
          f"(+{contra['capacity_gain_pct']}%), "
          f"{contra['inbound_lanes_remaining']} inbound lanes kept")
    print(f"   setup {contra['setup_time_min']:.0f} min; break-even window "
          f"{contra['breakeven_window_h']} h; over 6 h moves "
          f"{contra['extra_vehicles']:,.0f} extra vehicles")

    print("\n3) Flood-rescue boats")
    for label, depth, current in [("main street", 0.9, 0.6),
                                  ("wadi crossing", 0.5, 1.6),
                                  ("side alley", 0.25, 0.3)]:
        screen = flood_rescue_boat_access_screen(depth, current)
        print(f"   {label:<14} depth {depth} m, current {current} m/s -> "
              f"{screen['verdict']} {screen['blockers'] + screen['warnings']}")
    boats = flood_boat_rescue_capacity(240, 4, operating_window_h=4)
    print(f"   240 people, 4 boats: {boats['boat_trips']} trips, done in "
          f"{boats['completion_time_h']} h; in a 4 h window moves "
          f"{boats['people_movable_in_window']}")

    print("\n4) Shelter parking (school shelter, 2,000 people)")
    shelter = shelter_parking_demand(2000, existing_spaces=350)
    print(f"   needs {shelter['total_spaces_required']} spaces "
          f"({shelter['accessible_spaces_subset']} accessible), "
          f"{shelter['parking_area_ha']} ha; existing 350 -> "
          f"surplus {shelter['surplus_spaces']}")

    print("\n5) Fuel station surge (6 pumps, 5 min/vehicle)")
    for arrivals in (50, 90):
        queue = fuel_station_queue(arrivals, 6, queue_storage_vehicles=20,
                                   fuel_stock_l=30_000)
        if queue["stable"]:
            print(f"   {arrivals} veh/h: utilisation "
                  f"{queue['utilisation']:.0%}, mean wait "
                  f"{queue['mean_wait_min']} min, p95 "
                  f"{queue['p95_wait_min']} min, spillback prob "
                  f"{queue['prob_queue_exceeds_storage']:.0%}")
        else:
            print(f"   {arrivals} veh/h: over capacity "
                  f"({queue['capacity_veh_h']:.0f} veh/h), backlog after "
                  f"4 h = {queue['backlog_vehicles_end_of_horizon']:.0f} "
                  f"vehicles, spills: {queue['queue_spills_beyond_storage']}")
        print(f"      stock serves {queue['vehicles_stock_can_serve']} "
              f"vehicles, ~{queue['hours_of_stock_at_served_rate']} h")
    pumps = fuel_pumps_required(90)
    print(f"   pumps needed for 90 veh/h at 85% utilisation: "
          f"{pumps['pumps_required']}")

    print("\n6) Combined screen, larger district (60,000 people, 6 h window)")
    combined = emergency_ops_screen(60_000, fuel_arrival_rate_veh_h=90)
    for label, case in [("normal    ", combined["evacuation_normal"]),
                        ("contraflow", combined["evacuation_contraflow"])]:
        c = case["clearance"]
        print(f"   {label}: clears in {c['clearance_time_min']:.0f} min, "
              f"margin {c['margin_min']:.0f} min, "
              f"in time: {c['clears_in_time']}")
    print(f"   clearance saved by contraflow (setup discharge included): "
          f"{combined['clearance_saved_min']} min; shelter spaces for all "
          f"evacuees: "
          f"{combined['shelter_parking']['total_spaces_required']:,}")


if __name__ == "__main__":
    main()
