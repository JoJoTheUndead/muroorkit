"""MuroorKit full demo: a tour of the Saudi/Gulf "gap" modules.

Run from anywhere (no install needed):

    python examples/full_demo.py

or, after ``pip install .`` from the repository root, the same command
works against the installed package.  Every number printed is a
preliminary/educational estimate under the assumptions documented in
``docs/USER_GUIDE.md`` and ``ASSUMPTIONS.md`` -- calibrate with field
data before using any of it for a design decision.
"""

import os
import sys

# Allow running straight from a checkout without installing first:
# put the repository root (the parent of examples/) on sys.path.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from muroorkit import (  # noqa: E402
    counts,
    demand,
    desert,
    environment,
    flow,
    hajj,
    mosque,
    pedestrian,
    safety,
    school,
    uturn,
)


def section(title):
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def show(label, value):
    print(f"{label}: {value}")


def main():
    print("MuroorKit full demo -- Saudi/Gulf traffic gap modules")
    print("Preliminary estimates only; see docs/USER_GUIDE.md for assumptions.")

    # ------------------------------------------------------------------
    section("1. Median U-turn vs signal vs roundabout (muroorkit.uturn)")
    # A 2,400 veh/h main road with 400 veh/h wanting to turn left.
    show("compare(main=2400, left=400)", uturn.compare(2400, 400))
    show("recommended_offset(60 km/h) [m]", uturn.recommended_offset(60))
    show(
        "design_check(main=2400, left=400, offset=150 m)",
        uturn.design_check(2400, 400, offset_m=150),
    )
    show(
        "sensitivity over main flow",
        uturn.sensitivity_table([1200, 2400, 3600], left_flow=400),
    )

    # ------------------------------------------------------------------
    section("2. Mosque Friday peak (muroorkit.mosque)")
    # 1,000-worshipper mosque, only 250 parking spaces provided.
    show("friday_peak(1000)", mosque.friday_peak(1000))
    show("parking_shortfall(1000, provided=250)", mosque.parking_shortfall(1000, 250))
    show("prayer_pulse(1000)", mosque.prayer_pulse(1000))
    show("ramadan_iftar_peak(1000)", mosque.ramadan_iftar_peak(1000))
    show("ped_crossing_surge(1000)", mosque.ped_crossing_surge(1000))

    # ------------------------------------------------------------------
    section("3. Hajj / Umrah crowds and buses (muroorkit.hajj)")
    show("clearance_time(100000 people, 20 m) [min]", hajj.clearance_time(100000, 20))
    show("pedestrian_los(40 ped/min/m)", hajj.pedestrian_los(40))
    show("density_los(1.5 ped/m2)", hajj.density_los(1.5))
    show("fruin_speed(1.0 ped/m2) [m/s]", hajj.fruin_speed(1.0))
    show("fruin_flow(1.0 ped/m2) [ped/min/m]", hajj.fruin_flow(1.0))
    show("bus_fleet(12345 pilgrims)", hajj.bus_fleet(12345))
    show("convoy_headway(62 buses, 360 min) [s]", hajj.convoy_headway(62, 360))

    # ------------------------------------------------------------------
    section("4. Heat-adjusted pedestrians (muroorkit.pedestrian)")
    show("heat_walk_limit(46 C, 25% RH)", pedestrian.heat_walk_limit(46, 25))
    show("crossing_time(24 m, 46 C) [s]", round(pedestrian.crossing_time(24, temp_c=46), 1))
    show("heat_exposure(90 s wait, 46 C)", pedestrian.heat_exposure(90, 46))
    show("heat_exposure(90 s wait, 46 C, shaded)", pedestrian.heat_exposure(90, 46, shaded=True))
    show(
        "footbridge_usage(detour=80 m, 46 C, escalator) [%]",
        pedestrian.footbridge_usage(80, temp_c=46, escalator=True),
    )

    # ------------------------------------------------------------------
    section("5. School drop-off (muroorkit.school)")
    show("dropoff_queue(800 students, 12 bays)", school.dropoff_queue(800, bays=12))
    show("dropoff_queue(800 students, 4 bays)", school.dropoff_queue(800, bays=4))
    show("mode_split_effect(800, bus_share=0.3)", school.mode_split_effect(800, 0.3))

    # ------------------------------------------------------------------
    section("6. Desert environment hazards (muroorkit.environment)")
    show("wadi_closure_risk(20 mm/h, 10 km2, 20 m3/s)", environment.wadi_closure_risk(20, 10, 20))
    show("sandstorm_safe_speed(100 m visibility) [km/h]", environment.sandstorm_safe_speed(100))
    show("tire_blowout_risk(70 C pavement, 130 km/h, 5 yr)", environment.tire_blowout_risk(70, 130, 5))
    show("camel_crossing_spacing(20/yr, AADT 20000)", environment.camel_crossing_spacing(20, 20000))

    # ------------------------------------------------------------------
    section("7. Local demand peaks (muroorkit.demand)")
    show("gate_bottleneck(2000 veh, 2 gates)", demand.gate_bottleneck(2000, 2))
    show("gate_bottleneck(2000 veh, 4 gates)", demand.gate_bottleneck(2000, 4))
    show("wedding_peak(600 guests)", demand.wedding_peak(600))
    show("drivethru_queue(12 veh/h)", demand.drivethru_queue(12))
    show("stadium_exit(20000 attendance)", demand.stadium_exit(20000))
    show("border_queue(120 veh/h, 6 booths)", demand.border_queue(120, 6))
    show("ev_charging_wait(8 veh/h, 6 chargers)", demand.ev_charging_wait(8, 6))
    show("parking_cruising(300 cars, 6 min)", demand.parking_cruising(300, 6))

    # ------------------------------------------------------------------
    section("8. Safety screens (muroorkit.safety)")
    show("camera_effect(110->95 km/h, 40->28 crashes)", safety.camera_effect(110, 95, 40, 28))
    show(
        "tafheet_risk(4 lanes, 1000 m, unlit, near school)",
        safety.tafheet_risk(4, 1000, lighting=False, near_school=True),
    )
    show("wrong_way_risk(30 deg, no signage, unlit)", safety.wrong_way_risk(30, signage=False, lighting=False))
    show("hump_spacing(30 km/h target)", safety.hump_spacing(30))
    show("delivery_rider_exposure(200/h, 4 lanes, 80 km/h)", safety.delivery_rider_exposure(200, 4, 80))
    show(
        "emergency_corridor_delay(10 km, 8 signals, preemption)",
        safety.emergency_corridor_delay(10, 8, preemption=True),
    )

    # ------------------------------------------------------------------
    section("9. Desert overtaking (muroorkit.desert)")
    show("passing_sight_distance(100 km/h) [m]", desert.passing_sight_distance(100))
    show("overtaking_risk(AADT 8000, 25% trucks, 110 km/h)", desert.overtaking_risk(8000, 25, 110))

    # ------------------------------------------------------------------
    section("10. Flow fundamentals + field counts (muroorkit.flow / .counts)")
    show("flow_rate(25 veh/km, 80 km/h) [veh/h]", flow.flow_rate(25, 80))
    show("peak_hour_factor(2400, peak 15-min 700)", round(flow.peak_hour_factor(2400, 700), 3))
    show("los_signalized(42 s/veh)", flow.los_signalized(42))
    show("webster_cycle(12 s lost, y=[0.30, 0.25]) [s]", round(flow.webster_cycle(12, [0.30, 0.25]), 1))
    show("queue_mm1(800/h arrival, 1000/h service)", flow.queue_mm1(800, 1000))
    show("summarize_15min([500, 650, 700, 550])", counts.summarize_15min([500, 650, 700, 550]))
    show("design_hour_volume(AADT 30000)", counts.design_hour_volume(30000))

    print()
    print("Demo finished. Next steps:")
    print("  - docs/USER_GUIDE.md      full guide, CLI reference, Arabic section")
    print("  - ASSUMPTIONS.md          every default you may need to calibrate")
    print("  - MODULES.md              module catalogue (partial, auto-generated)")
    print("  - muroorkit --help        command-line interface")


if __name__ == "__main__":
    main()
