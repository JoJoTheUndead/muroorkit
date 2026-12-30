"""Hard tests for muroorkit.tunnels: exact values, monotonicity,
edge cases and seeded fuzz invariants.  Screening-level models only --
these tests pin the stated assumptions, not a design."""
import math
import random

import pytest

from muroorkit import tunnels as tn
from muroorkit.freight import crawl_speed_kmh, port_gate_queue
from muroorkit.geometry import stopping_sight_distance


# --------------------------------------------------------------- ventilation
def test_vehicles_present_exact():
    # 1800 veh/h, 2 km at 60 km/h: 2 min in tunnel -> 60 vehicles
    assert tn.vehicles_present(1800, 2000, 60) == pytest.approx(60.0)
    # congestion: same flow at half speed doubles vehicles present
    assert tn.vehicles_present(1800, 2000, 30) == pytest.approx(120.0)
    assert tn.vehicles_present(0, 2000, 60) == 0.0
    assert tn.vehicles_present(900, 4000, 60) == pytest.approx(60.0)
    with pytest.raises(ValueError):
        tn.vehicles_present(1800, 2000, 0)
    with pytest.raises(ValueError):
        tn.vehicles_present(-1, 2000, 60)


def test_co_generation_exact():
    # fleet factor 0.85*2 + 0.15*5 = 2.45 g/km; 1800 veh/h x 2 km
    # -> 8820 g/h = 2450 mg/s
    assert tn.co_generation_rate_mg_s(1800, 2000) == pytest.approx(2450.0)
    # all cars / all trucks bound the mixed fleet
    assert tn.co_generation_rate_mg_s(1800, 2000, truck_share=0) == \
        pytest.approx(1800 * 2 * 2.0 * 1000 / 3600)
    assert tn.co_generation_rate_mg_s(1800, 2000, truck_share=1) == \
        pytest.approx(1800 * 2 * 5.0 * 1000 / 3600)
    # linear in flow, length and multiplier
    base = tn.co_generation_rate_mg_s(1800, 2000)
    assert tn.co_generation_rate_mg_s(3600, 2000) == pytest.approx(2 * base)
    assert tn.co_generation_rate_mg_s(1800, 4000) == pytest.approx(2 * base)
    assert tn.co_generation_rate_mg_s(
        1800, 2000, emission_multiplier=3) == pytest.approx(3 * base)
    assert tn.co_generation_rate_mg_s(0, 2000) == 0.0
    with pytest.raises(ValueError):
        tn.co_generation_rate_mg_s(1800, 2000, truck_share=1.5)
    with pytest.raises(ValueError):
        tn.co_generation_rate_mg_s(1800, 2000, car_co_g_per_km=-1)


def test_co_concentration_inverse_and_edges():
    # 2450 mg/s into 31.43 m3/s: rise = 2450/31.43*0.873 ~ 68 ppm
    q = 2450.0 / ((70.0 - 2.0) / tn.CO_MG_M3_TO_PPM)
    assert tn.co_concentration_ppm(q, 2450.0) == pytest.approx(70.0)
    # doubling airflow halves the rise above ambient
    rise = tn.co_concentration_ppm(q, 2450.0) - 2.0
    assert tn.co_concentration_ppm(2 * q, 2450.0) - 2.0 == \
        pytest.approx(rise / 2)
    # no generation: ambient regardless of airflow, even zero
    assert tn.co_concentration_ppm(0, 0) == 2.0
    assert tn.co_concentration_ppm(100, 0, ambient_co_ppm=5) == 5.0
    # generation with no airflow: unbounded in the steady model
    assert tn.co_concentration_ppm(0, 2450.0) == math.inf
    with pytest.raises(ValueError):
        tn.co_concentration_ppm(-10, 2450.0)


def test_ventilation_air_demand_exact():
    r = tn.ventilation_air_demand(1800, 2000)
    assert r["vehicles_present"] == pytest.approx(60.0)
    assert r["co_generation_mg_s"] == pytest.approx(2450.0)
    expected_q = 2450.0 / ((70.0 - 2.0) / 0.873)
    assert r["required_airflow_m3_s"] == pytest.approx(expected_q, abs=1e-3)
    assert r["required_airflow_m3_h"] == pytest.approx(expected_q * 3600,
                                                       abs=1)
    # 60 m2 bore: velocity Q/60 ~ 0.52 m/s, well under the screen
    assert r["longitudinal_velocity_m_s"] == pytest.approx(
        expected_q / 60, abs=1e-3)
    assert r["velocity_exceeds_screen"] is False
    # air changes: Q*3600 / (60*2000)
    assert r["air_changes_per_h"] == pytest.approx(
        expected_q * 3600 / 120_000, abs=1e-3)
    # inverse check: required airflow achieves exactly the limit
    assert tn.co_concentration_ppm(r["required_airflow_m3_s"],
                                   r["co_generation_mg_s"]) == \
        pytest.approx(70.0, abs=1e-2)
    assert r["screening_only"] is True
    assert "status" not in r and "fans_required" not in r


def test_ventilation_installed_fans_and_bands():
    # installed plant at exactly the demand: marginal (over 85%),
    # achieved concentration = the limit
    demand = tn.ventilation_air_demand(1800, 2000)["required_airflow_m3_s"]
    r = tn.ventilation_air_demand(1800, 2000,
                                  installed_airflow_m3_s=demand)
    assert r["utilisation"] == pytest.approx(1.0, abs=1e-3)
    assert r["achieved_co_ppm"] == pytest.approx(70.0, abs=0.1)
    assert r["status"] == "marginal"
    # double the plant: adequate, rise halved
    r = tn.ventilation_air_demand(1800, 2000,
                                  installed_airflow_m3_s=2 * demand)
    assert r["status"] == "adequate"
    assert r["achieved_co_ppm"] == pytest.approx(2.0 + 68.0 / 2, abs=0.1)
    # half the plant: inadequate, limit exceeded
    r = tn.ventilation_air_demand(1800, 2000,
                                  installed_airflow_m3_s=demand / 2)
    assert r["status"] == "inadequate" and r["achieved_co_ppm"] > 70.0
    # no plant at all with traffic: infinite utilisation/concentration
    r = tn.ventilation_air_demand(1800, 2000, installed_airflow_m3_s=0)
    assert r["utilisation"] == math.inf
    assert r["achieved_co_ppm"] == math.inf
    assert r["status"] == "inadequate"
    # fan count rounds up; zero traffic needs zero fans/air
    r = tn.ventilation_air_demand(1800, 2000, fan_capacity_m3_s=10.0)
    assert r["fans_required"] == math.ceil(demand / 10.0)
    r = tn.ventilation_air_demand(0, 2000, fan_capacity_m3_s=10.0,
                                  installed_airflow_m3_s=0)
    assert r["required_airflow_m3_s"] == 0.0 and r["fans_required"] == 0
    assert r["utilisation"] == 0.0 and r["status"] == "adequate"
    assert r["achieved_co_ppm"] == 2.0


def test_ventilation_monotonic_and_velocity_flag():
    # demand grows with flow, length, truck share, multiplier;
    # falls as the CO limit relaxes
    base = tn.ventilation_air_demand(1800, 2000)["required_airflow_m3_s"]
    assert tn.ventilation_air_demand(3600, 2000)[
        "required_airflow_m3_s"] == pytest.approx(2 * base, abs=2e-3)
    assert tn.ventilation_air_demand(1800, 2000, truck_share=0.5)[
        "required_airflow_m3_s"] > base
    assert tn.ventilation_air_demand(1800, 2000, emission_multiplier=2)[
        "required_airflow_m3_s"] == pytest.approx(2 * base, abs=2e-3)
    assert tn.ventilation_air_demand(1800, 2000, co_limit_ppm=35)[
        "required_airflow_m3_s"] > base
    # a tight limit in a small bore trips the velocity screen
    r = tn.ventilation_air_demand(4000, 5000, cross_section_m2=30,
                                  co_limit_ppm=20, emission_multiplier=3)
    assert r["longitudinal_velocity_m_s"] > 10.0
    assert r["velocity_exceeds_screen"] is True
    # same demand, bigger bore: velocity falls, flag clears
    r2 = tn.ventilation_air_demand(4000, 5000, cross_section_m2=300,
                                   co_limit_ppm=20, emission_multiplier=3)
    assert r2["required_airflow_m3_s"] == r["required_airflow_m3_s"]
    assert r2["velocity_exceeds_screen"] is False


def test_ventilation_invalid():
    with pytest.raises(ValueError):
        tn.ventilation_air_demand(1800, 2000, co_limit_ppm=2.0)  # = ambient
    with pytest.raises(ValueError):
        tn.ventilation_air_demand(1800, 2000, co_limit_ppm=1.0,
                                  ambient_co_ppm=2.0)
    with pytest.raises(ValueError):
        tn.ventilation_air_demand(1800, 0)
    with pytest.raises(ValueError):
        tn.ventilation_air_demand(1800, 2000, cross_section_m2=0)
    with pytest.raises(ValueError):
        tn.ventilation_air_demand(1800, 2000, fan_capacity_m3_s=0)
    with pytest.raises(ValueError):
        tn.ventilation_air_demand(True, 2000)


# ------------------------------------------------------------- piston effect
def test_piston_exact_closed_form():
    # No friction/portal loss coefficient on the tunnel side except
    # portal K: choose numbers with a clean root.  Drag area per
    # vehicle 0.8*6=4.8; n=10 -> a=48.  Loss: (0 + K)*A with K=0.8,
    # A=60 -> b=48.  a=b -> u = v/2 exactly.
    r = tn.piston_effect_screen(2000, vehicle_speed_kmh=72,
                                vehicles_in_tunnel=10, friction_factor=0,
                                portal_loss_coeff=0.8)
    assert r["induced_velocity_m_s"] == pytest.approx(10.0, abs=1e-3)
    assert r["induced_airflow_m3_s"] == pytest.approx(600.0, abs=0.1)
    assert r["blockage_ratio"] == pytest.approx(6.0 / 60.0)
    assert r["status"] == "strong"
    # pressure differential = K * 0.5*rho*u^2 = 0.8*0.575*100 = 46 Pa
    assert r["pressure_differential_pa"] == pytest.approx(46.0, abs=0.1)
    # entry pulse = 0.5*1.15*20^2 * 0.1/0.9^2
    assert r["entry_pressure_pulse_pa"] == pytest.approx(
        0.5 * 1.15 * 400 * 0.1 / 0.81, abs=0.1)


def test_piston_flow_input_and_supplement():
    # flow input converts through vehicles_present: 60 vehicles
    by_flow = tn.piston_effect_screen(2000, flow_veh_h=1800)
    by_count = tn.piston_effect_screen(2000, vehicles_in_tunnel=60)
    assert by_flow["vehicles_in_tunnel"] == pytest.approx(60.0)
    assert by_flow["induced_velocity_m_s"] == \
        by_count["induced_velocity_m_s"]
    # supplement arithmetic against a stated demand
    r = tn.piston_effect_screen(2000, vehicles_in_tunnel=10,
                                required_airflow_m3_s=1000.0)
    assert r["piston_share_of_demand"] == pytest.approx(
        r["induced_airflow_m3_s"] / 1000.0, abs=1e-4)
    assert r["mechanical_supplement_m3_s"] == pytest.approx(
        1000.0 - r["induced_airflow_m3_s"], abs=1e-3)
    # demand below piston airflow: no supplement, share over 1
    r = tn.piston_effect_screen(2000, vehicles_in_tunnel=10,
                                required_airflow_m3_s=1.0)
    assert r["mechanical_supplement_m3_s"] == 0.0
    assert r["piston_share_of_demand"] > 1.0


def test_piston_monotonicity_and_opposing():
    # more vehicles / faster vehicles / bigger blockage: more air;
    # longer tunnel (more friction): less
    by_n = [tn.piston_effect_screen(2000, vehicles_in_tunnel=n)[
        "induced_velocity_m_s"] for n in (0, 5, 20, 60, 200)]
    assert by_n == sorted(by_n) and by_n[0] == 0.0
    assert by_n[-1] < 60 / 3.6          # air never outruns the vehicles
    by_v = [tn.piston_effect_screen(2000, vehicles_in_tunnel=20,
                                    vehicle_speed_kmh=v)[
        "induced_velocity_m_s"] for v in (30, 60, 90)]
    assert by_v == sorted(by_v)
    # induced velocity scales linearly with vehicle speed (quadratic
    # balance): 90 vs 30 km/h triples u
    assert by_v[2] == pytest.approx(3 * by_v[0], abs=1e-3)
    by_len = [tn.piston_effect_screen(L, vehicles_in_tunnel=20)[
        "induced_velocity_m_s"] for L in (500, 2000, 8000)]
    assert by_len == sorted(by_len, reverse=True)
    by_area = [tn.piston_effect_screen(2000, vehicles_in_tunnel=20,
                                       vehicle_frontal_area_m2=a)[
        "induced_velocity_m_s"] for a in (2.2, 6.0, 10.0)]
    assert by_area == sorted(by_area)
    # equal opposing traffic in a two-way bore cancels the piston flow
    r = tn.piston_effect_screen(2000, vehicles_in_tunnel=20,
                                opposing_vehicles=20)
    assert r["induced_velocity_m_s"] == pytest.approx(0.0, abs=1e-3)
    # opposing majority drives air backwards: adverse
    r = tn.piston_effect_screen(2000, vehicles_in_tunnel=5,
                                opposing_vehicles=40,
                                required_airflow_m3_s=100.0)
    assert r["induced_velocity_m_s"] < 0
    assert r["status"] == "adverse"
    assert r["mechanical_supplement_m3_s"] > 100.0   # must overcome it
    assert r["pressure_differential_pa"] < 0
    # a single car in a big, long bore is negligible
    r = tn.piston_effect_screen(8000, cross_section_m2=100,
                                vehicles_in_tunnel=1,
                                vehicle_frontal_area_m2=2.2,
                                vehicle_drag_coeff=0.35)
    assert r["status"] == "negligible"
    # no traffic at all
    r = tn.piston_effect_screen(2000, vehicles_in_tunnel=0)
    assert r["induced_velocity_m_s"] == 0.0
    assert r["induced_airflow_m3_s"] == 0.0


def test_piston_invalid():
    with pytest.raises(ValueError):
        tn.piston_effect_screen(2000)                    # neither input
    with pytest.raises(ValueError):
        tn.piston_effect_screen(2000, vehicles_in_tunnel=10,
                                flow_veh_h=1800)         # both inputs
    with pytest.raises(ValueError):
        tn.piston_effect_screen(2000, vehicles_in_tunnel=-1)
    with pytest.raises(ValueError):
        tn.piston_effect_screen(2000, vehicles_in_tunnel=10,
                                vehicle_speed_kmh=0)
    with pytest.raises(ValueError):
        tn.piston_effect_screen(2000, vehicles_in_tunnel=10,
                                friction_factor=-0.1)


# -------------------------------------------------------------------- egress
def test_egress_time_exact():
    # 250 m at 1.2 m/s = 208.33 s; 100 occupants through 1.2 m door
    # at 1.3 p/s/m = 64.10 s; + 60 + 60 fixed = 392.44 s
    r = tn.egress_time(250, occupants=100)
    assert r["travel_time_s"] == pytest.approx(250 / 1.2, abs=1e-3)
    assert r["door_queue_time_s"] == pytest.approx(100 / (1.3 * 1.2),
                                                   abs=1e-3)
    assert r["rset_s"] == pytest.approx(
        120 + 250 / 1.2 + 100 / (1.3 * 1.2), abs=1e-3)
    assert r["rset_min"] == pytest.approx(r["rset_s"] / 60, abs=1e-3)
    assert "status" not in r
    # at the exit with nobody else: only detection + pre-movement
    r = tn.egress_time(0)
    assert r["rset_s"] == 120.0 and r["door_queue_time_s"] == 0.0
    # smoke halves walking speed, doubling travel time
    smoky = tn.egress_time(250, occupants=100, smoke_speed_factor=0.5)
    assert smoky["travel_time_s"] == pytest.approx(2 * 250 / 1.2, abs=1e-3)
    # wider door halves the queue term
    wide = tn.egress_time(250, occupants=100, exit_width_m=2.4)
    assert wide["door_queue_time_s"] == pytest.approx(
        100 / (1.3 * 2.4), abs=1e-3)


def test_egress_aset_bands():
    rset = tn.egress_time(250, occupants=100)["rset_s"]
    # margin >= 25% of ASET: pass.  ASET = rset/0.75 gives margin
    # exactly 25% of ASET.
    assert tn.egress_time(250, occupants=100,
                          aset_s=rset / 0.75)["status"] == "screen_pass"
    assert tn.egress_time(250, occupants=100,
                          aset_s=rset / 0.76)["status"] == "marginal"
    # ASET = RSET: zero margin, still marginal (not a pass)
    r = tn.egress_time(250, occupants=100, aset_s=rset)
    assert r["margin_s"] == pytest.approx(0.0, abs=1e-3)
    assert r["status"] == "marginal"
    assert tn.egress_time(250, occupants=100,
                          aset_s=rset - 1)["status"] == "screen_fail"
    with pytest.raises(ValueError):
        tn.egress_time(250, aset_s=0)
    with pytest.raises(ValueError):
        tn.egress_time(250, smoke_speed_factor=0)
    with pytest.raises(ValueError):
        tn.egress_time(250, smoke_speed_factor=1.5)
    with pytest.raises(ValueError):
        tn.egress_time(-10)


def test_egress_screen_cross_passages():
    # 2 km bore, 300 occupants, no cross-passages: worst walk 1 km,
    # each portal serves 150
    r = tn.egress_screen(2000, 300)
    assert r["exits"] == 2
    assert r["worst_distance_to_exit_m"] == 1000.0
    assert r["occupants_per_exit"] == pytest.approx(150.0)
    assert r["rset_s"] == pytest.approx(
        120 + 1000 / 1.2 + 150 / (1.3 * 1.2), abs=1e-3)
    # 250 m cross-passages: worst walk 125 m, 37.5 occupants per exit,
    # 8 spacings -> 9 exits counting portals
    r = tn.egress_screen(2000, 300, cross_passage_spacing_m=250)
    assert r["exits"] == 9
    assert r["worst_distance_to_exit_m"] == 125.0
    assert r["occupants_per_exit"] == pytest.approx(37.5)
    assert r["rset_s"] == pytest.approx(
        120 + 125 / 1.2 + 37.5 / (1.3 * 1.2), abs=1e-3)
    # tighter spacing monotonically cuts RSET; spacing = length is
    # the portal-only case for distance (half the bore)
    rsets = [tn.egress_screen(2000, 300, cross_passage_spacing_m=s)[
        "rset_s"] for s in (100, 250, 500, 1000, 2000)]
    assert rsets == sorted(rsets)
    assert tn.egress_screen(2000, 300, cross_passage_spacing_m=2000)[
        "worst_distance_to_exit_m"] == 1000.0
    # spacing = length degenerates to the portal-only case entirely:
    # busiest exit serves half the occupants, not all of them
    assert tn.egress_screen(2000, 300, cross_passage_spacing_m=2000)[
        "occupants_per_exit"] == pytest.approx(150.0)
    assert tn.egress_screen(2000, 300, cross_passage_spacing_m=2000)[
        "rset_s"] == tn.egress_screen(2000, 300)["rset_s"]
    # more occupants: longer door queue, same walk
    assert tn.egress_screen(2000, 600, cross_passage_spacing_m=250)[
        "door_queue_time_s"] == pytest.approx(
            2 * tn.egress_screen(2000, 300, cross_passage_spacing_m=250)[
                "door_queue_time_s"], abs=1e-3)
    with pytest.raises(ValueError):
        tn.egress_screen(2000, 300, cross_passage_spacing_m=3000)
    with pytest.raises(ValueError):
        tn.egress_screen(2000, -5)


def test_egress_screen_target_width():
    # target 300 s: fixed = 120 + 125/1.2 = 224.17, door budget 75.83,
    # width = 37.5/(1.3*75.83)
    r = tn.egress_screen(2000, 300, cross_passage_spacing_m=250,
                         target_rset_s=300)
    fixed = 120 + 125 / 1.2
    assert r["required_exit_width_m"] == pytest.approx(
        37.5 / (1.3 * (300 - fixed)), abs=1e-3)
    assert r["meets_target"] is True     # default 1.2 m door: RSET 248 s
    # feeding the required width back meets the target exactly
    r2 = tn.egress_screen(2000, 300, cross_passage_spacing_m=250,
                          exit_width_m=r["required_exit_width_m"])
    assert r2["rset_s"] == pytest.approx(300.0, abs=0.1)
    # impossible target (below fixed time): no width suffices
    r = tn.egress_screen(2000, 300, cross_passage_spacing_m=250,
                         target_rset_s=200)
    assert r["required_exit_width_m"] is None
    assert r["meets_target"] is False
    # nobody inside: zero width required
    r = tn.egress_screen(2000, 0, cross_passage_spacing_m=250,
                         target_rset_s=300)
    assert r["required_exit_width_m"] == 0.0


# --------------------------------------------------------------- portal queue
def test_portal_capacity_exact():
    assert tn.portal_capacity_veh_h(2) == 3600.0        # 2 x 1800
    assert tn.portal_capacity_veh_h(1, headway_s=3.0) == 1200.0
    assert tn.portal_capacity_veh_h(3, headway_s=1.5) == 7200.0
    with pytest.raises(ValueError):
        tn.portal_capacity_veh_h(0)
    with pytest.raises(ValueError):
        tn.portal_capacity_veh_h(2.5)
    with pytest.raises(ValueError):
        tn.portal_capacity_veh_h(2, headway_s=0)


def test_portal_queue_oversaturated_exact():
    # 4000 veh/h into 3600 capacity for 1 h: queue 400 veh, delay
    # triangle 0.5*400*1 = 200 veh-h in the peak, clearance 400/3600 h
    # with delay 0.5*400*(400/3600) = 22.22 veh-h
    r = tn.portal_queue(4000, lanes=2, storage_length_m=2000)
    assert r["capacity_veh_h"] == 3600.0
    assert r["utilisation"] == pytest.approx(4000 / 3600, abs=1e-4)
    assert r["max_queue_veh"] == pytest.approx(400.0)
    assert r["queue_at_end_veh"] == pytest.approx(400.0)
    # length: 400 veh over 2 lanes at 7 m = 1400 m, fits in 2000 m
    assert r["max_queue_length_m"] == pytest.approx(1400.0)
    assert r["spillback"] is False
    assert r["status"] == "queued_within_storage"
    assert r["excess_vehicles"] == 0.0
    assert r["clearance_time_min"] == pytest.approx(400 / 3600 * 60,
                                                    abs=1e-3)
    assert r["total_delay_veh_h"] == pytest.approx(
        200 + 0.5 * 400 * 400 / 3600, abs=1e-3)
    assert r["wait_joining_at_peak_end_min"] == pytest.approx(
        60 * 400 / 3600, abs=1e-3)
    # shorter storage: spillback, excess = 400 - 1000/7*2 veh
    r = tn.portal_queue(4000, lanes=2, storage_length_m=1000)
    assert r["spillback"] is True and r["status"] == "spillback"
    assert r["excess_vehicles"] == pytest.approx(400 - 1000 / 7 * 2,
                                                 abs=1e-3)
    # storage exactly the queue length is not spillback
    assert tn.portal_queue(4000, lanes=2, storage_length_m=1400)[
        "spillback"] is False


def test_portal_queue_undersaturated_and_initial():
    # arrivals below capacity, no initial queue: nothing queues
    r = tn.portal_queue(3000, lanes=2)
    assert r["max_queue_veh"] == 0.0 and r["total_delay_veh_h"] == 0.0
    assert r["status"] == "free_flow"
    assert r["clearance_time_min"] == 0.0
    # initial queue drains during the peak: 300 veh, net -600/h,
    # clears in 0.5 h, delay triangle 0.5*300*0.5 = 75 veh-h
    r = tn.portal_queue(3000, lanes=2, initial_queue_veh=300)
    assert r["clears_during_peak_h"] == pytest.approx(0.5)
    assert r["queue_at_end_veh"] == 0.0
    assert r["max_queue_veh"] == pytest.approx(300.0)
    assert r["total_delay_veh_h"] == pytest.approx(75.0)
    assert r["status"] == "queued"
    # initial queue too big to clear in the peak: 900 - 600 = 300 left,
    # then clears after; peak delay is the trapezoid
    r = tn.portal_queue(3000, lanes=2, initial_queue_veh=900)
    assert r["clears_during_peak_h"] is None
    assert r["queue_at_end_veh"] == pytest.approx(300.0)
    assert r["total_delay_veh_h"] == pytest.approx(
        (900 * 1 - 0.5 * 600) + 0.5 * 300 * 300 / 3600, abs=1e-3)
    # post-peak arrivals slow clearance; at/above capacity it never clears
    r = tn.portal_queue(4000, lanes=2, post_peak_arrival_veh_h=1800)
    assert r["clearance_time_min"] == pytest.approx(
        400 / (3600 - 1800) * 60, abs=1e-3)
    r = tn.portal_queue(4000, lanes=2, post_peak_arrival_veh_h=3600)
    assert r["clearance_time_min"] == math.inf
    assert r["total_delay_veh_h"] == math.inf
    # direct capacity input: queue length on a single lane
    r = tn.portal_queue(4000, capacity_veh_h=3600)
    assert r["max_queue_length_m"] == pytest.approx(400 * 7.0)
    assert r["status"] == "oversaturated"
    # longer peak at the same oversaturation: queue and delay grow
    # (delay ~ duration^2 while growing)
    d1 = tn.portal_queue(4000, lanes=2, duration_h=1)["total_delay_veh_h"]
    d2 = tn.portal_queue(4000, lanes=2, duration_h=2)["total_delay_veh_h"]
    assert d2 > 3 * d1


def test_portal_queue_invalid():
    with pytest.raises(ValueError):
        tn.portal_queue(4000)                              # neither
    with pytest.raises(ValueError):
        tn.portal_queue(4000, capacity_veh_h=3600, lanes=2)  # both
    with pytest.raises(ValueError):
        tn.portal_queue(4000, capacity_veh_h=0)
    with pytest.raises(ValueError):
        tn.portal_queue(-100, lanes=2)
    with pytest.raises(ValueError):
        tn.portal_queue(4000, lanes=2, duration_h=-1)


def test_portal_checkpoint_queue_matches_freight():
    r = tn.portal_checkpoint_queue(600, 4, 0.5)   # 4 lanes x 120/h
    q = port_gate_queue(600, 4, 0.5, truck_length_m=7.0, gap_m=0.0)
    assert r["capacity_veh_h"] == pytest.approx(480.0)
    assert r["stable"] is False                    # 600 > 480
    assert r["avg_wait_min"] is None
    r = tn.portal_checkpoint_queue(300, 4, 0.5)
    q = port_gate_queue(300, 4, 0.5, truck_length_m=7.0, gap_m=0.0)
    assert r["stable"] is True
    assert r["utilisation"] == pytest.approx(300 / 480, abs=1e-4)
    assert r["avg_wait_min"] == q["avg_wait_min"]
    assert r["design_queue_veh"] == q["design_queue_trucks"]
    assert r["storage_length_m"] == pytest.approx(
        r["design_queue_veh"] * 7.0, abs=0.1)
    # more checkpoint lanes monotonically cut the wait
    waits = [tn.portal_checkpoint_queue(300, n, 0.5)["avg_wait_min"]
             for n in (3, 4, 6)]
    assert waits == sorted(waits, reverse=True)
    with pytest.raises(ValueError):
        tn.portal_checkpoint_queue(300, 0, 0.5)


# --------------------------------------------------------- gradient truck speed
def test_gradient_truck_uphill():
    r = tn.gradient_truck_speed(grade_pct=3.0, truck_flow_veh_h=200)
    # crawl speed is the freight power balance, capped at the limit
    assert r["crawl_speed_kmh"] == crawl_speed_kmh(
        40.0, 350.0, 3.0, max_speed_kmh=80.0)
    assert r["crawl_speed_kmh"] < 80.0
    assert r["speed_differential_kmh"] == pytest.approx(
        80.0 - r["crawl_speed_kmh"], abs=1e-3)
    assert r["avg_speed_kmh"] < 80.0
    assert r["transit_time_min"] > 2000 / 1000 / 80 * 60
    assert r["delay_vs_car_min"] > 0
    assert r["braking_power_kw"] == 0.0     # uphill: no braking load
    # steeper grade: slower crawl, bigger differential, more delay
    by_grade = [tn.gradient_truck_speed(grade_pct=g,
                                        truck_flow_veh_h=200)
                for g in (0.0, 2.0, 4.0, 6.0)]
    crawls = [x["crawl_speed_kmh"] for x in by_grade]
    assert crawls == sorted(crawls, reverse=True)
    assert by_grade[0]["crawl_speed_kmh"] == 80.0   # flat: at the limit
    assert by_grade[0]["status"] == "minor_differential"
    assert by_grade[-1]["status"] in ("climbing_lane_study",
                                      "severe_differential")
    assert by_grade[-1]["study_climbing_lane"] is True
    # no trucks: no climbing-lane study even with a big drop
    assert tn.gradient_truck_speed(grade_pct=6.0,
                                   truck_flow_veh_h=0)[
        "study_climbing_lane"] is False
    # heavier / weaker truck crawls slower on the same grade
    assert tn.gradient_truck_speed(mass_t=55, grade_pct=4.0)[
        "crawl_speed_kmh"] < tn.gradient_truck_speed(
            mass_t=25, grade_pct=4.0)["crawl_speed_kmh"]
    assert tn.gradient_truck_speed(power_kw=500, grade_pct=4.0)[
        "crawl_speed_kmh"] > tn.gradient_truck_speed(
            power_kw=250, grade_pct=4.0)["crawl_speed_kmh"]


def test_gradient_truck_downhill_braking():
    # -4% descent, hold 80 km/h: brake force = m g (sin - Crr cos)
    # - aero; energy = force x length
    r = tn.gradient_truck_speed(grade_pct=-4.0)
    theta = math.atan(-0.04)
    v = 80 / 3.6
    force = (40_000 * 9.81 * (-math.sin(theta) - 0.01 * math.cos(theta))
             - 0.5 * 1.15 * 6.0 * v ** 2)
    assert r["braking_power_kw"] == pytest.approx(force * v / 1000,
                                                  abs=1e-3)
    assert r["braking_energy_mj"] == pytest.approx(force * 2000 / 1e6,
                                                   abs=1e-3)
    assert r["braking_energy_mj_per_tonne"] == pytest.approx(
        r["braking_energy_mj"] / 40.0, abs=1e-3)
    assert r["crawl_speed_kmh"] == 80.0     # power does not limit descent
    # steeper / longer descent: more braking energy; energy ~ length
    assert tn.gradient_truck_speed(grade_pct=-6.0)[
        "braking_energy_mj"] > r["braking_energy_mj"]
    assert tn.gradient_truck_speed(grade_pct=-4.0,
                                   tunnel_length_m=4000)[
        "braking_energy_mj"] == pytest.approx(
            2 * r["braking_energy_mj"], abs=1e-3)
    # gentle descent within rolling resistance: no braking needed
    assert tn.gradient_truck_speed(grade_pct=-0.5)[
        "braking_power_kw"] == 0.0
    with pytest.raises(ValueError):
        tn.gradient_truck_speed(grade_pct=25)
    with pytest.raises(ValueError):
        tn.gradient_truck_speed(mass_t=0)
    with pytest.raises(ValueError):
        tn.gradient_truck_speed(tunnel_length_m=0)


# ------------------------------------------------------------------- lighting
def test_threshold_luminance_exact():
    assert tn.threshold_luminance_cd_m2(4000) == pytest.approx(240.0)
    assert tn.threshold_luminance_cd_m2(4000, k_factor=0.04) == \
        pytest.approx(160.0)
    assert tn.threshold_luminance_cd_m2(0) == 0.0
    with pytest.raises(ValueError):
        tn.threshold_luminance_cd_m2(4000, k_factor=0)
    with pytest.raises(ValueError):
        tn.threshold_luminance_cd_m2(4000, k_factor=1.5)
    with pytest.raises(ValueError):
        tn.threshold_luminance_cd_m2(-100)


def test_lighting_transition_exact():
    r = tn.lighting_luminance_transition(4000, speed_kmh=80)
    assert r["threshold_luminance_cd_m2"] == pytest.approx(240.0)
    assert r["luminance_ratio_threshold_to_interior"] == \
        pytest.approx(120.0)
    # threshold zone = stopping sight distance at 80 km/h
    assert r["threshold_zone_length_m"] == pytest.approx(
        stopping_sight_distance(80), abs=1e-3)
    # transition zone = 3 * v * tau = 3 * 22.22 * 4 = 266.7 m
    assert r["transition_zone_length_m"] == pytest.approx(
        3 * (80 / 3.6) * 4.0, abs=1e-3)
    assert r["total_adaptation_length_m"] == pytest.approx(
        r["threshold_zone_length_m"] + r["transition_zone_length_m"],
        abs=1e-3)
    assert r["transition_needed"] is True
    # samples: start at Lth, decay monotonically toward interior,
    # end at L_int + (Lth-L_int)*e^-3
    lums = [s["luminance_cd_m2"] for s in r["samples"]]
    assert lums[0] == pytest.approx(240.0)
    assert lums == sorted(lums, reverse=True)
    assert lums[-1] == pytest.approx(2.0 + 238.0 * math.exp(-3), abs=1e-3)
    assert [s["fraction"] for s in r["samples"]] == \
        [0.0, 0.25, 0.5, 0.75, 1.0]
    # faster approach: longer zones; downgrade portal: longer SSD
    fast = tn.lighting_luminance_transition(4000, speed_kmh=100)
    assert fast["total_adaptation_length_m"] > \
        r["total_adaptation_length_m"]
    down = tn.lighting_luminance_transition(4000, speed_kmh=80,
                                            grade_pct=-4.0)
    assert down["threshold_zone_length_m"] > r["threshold_zone_length_m"]
    # brighter access: proportionally brighter threshold zone
    assert tn.lighting_luminance_transition(8000)[
        "threshold_luminance_cd_m2"] == pytest.approx(480.0)


def test_lighting_transition_night_and_power():
    # night / shaded portal: Lth below interior, no transition needed
    r = tn.lighting_luminance_transition(20, interior_luminance_cd_m2=2.0)
    assert r["threshold_luminance_cd_m2"] == pytest.approx(1.2)
    assert r["transition_needed"] is False
    assert r["transition_zone_length_m"] == 0.0
    assert all(s["luminance_cd_m2"] == 2.0 for s in r["samples"])
    # lighting power: E = pi*L/rho; P = E*A/(UF*MF*efficacy)
    p = tn.tunnel_lighting_power(100, 10, 240.0)
    e = math.pi * 240.0 / 0.25
    assert p["illuminance_lux"] == pytest.approx(e, abs=1e-3)
    assert p["power_kw"] == pytest.approx(
        e * 1000 / (0.6 * 0.8 * 120.0) / 1000, abs=1e-3)
    assert p["power_density_w_m2"] == pytest.approx(
        p["power_kw"] * 1000 / 1000, abs=1e-3)
    # threshold zone dwarfs interior power per metre (240 vs 2 cd/m2)
    interior = tn.tunnel_lighting_power(100, 10, 2.0)
    assert p["power_kw"] == pytest.approx(120 * interior["power_kw"],
                                          rel=1e-3)
    # dirtier walls (lower reflectance / maintenance) cost power
    assert tn.tunnel_lighting_power(100, 10, 240, reflectance=0.1)[
        "power_kw"] > p["power_kw"]
    assert tn.tunnel_lighting_power(100, 10, 0)["power_kw"] == 0.0
    with pytest.raises(ValueError):
        tn.tunnel_lighting_power(100, 10, 240, reflectance=0)
    with pytest.raises(ValueError):
        tn.tunnel_lighting_power(100, 10, 240, efficacy_lm_per_w=0)
    with pytest.raises(ValueError):
        tn.lighting_luminance_transition(4000, speed_kmh=0)


# ------------------------------------------------------------ dangerous goods
def test_dg_matrix_exact():
    # ceilings A4 B3 C2 D1 E0; at ceiling allow, +1 conditional, else ban
    cases = [
        ("explosive", "A", "allow_with_controls"),
        ("explosive", "B", "conditional"),
        ("explosive", "C", "prohibit_reroute"),
        ("explosive", "E", "prohibit_reroute"),
        ("flammable_gas", "B", "allow_with_controls"),
        ("flammable_gas", "C", "conditional"),
        ("flammable_gas", "D", "prohibit_reroute"),
        ("flammable_liquid", "C", "allow_with_controls"),
        ("flammable_liquid", "D", "conditional"),
        ("flammable_liquid", "E", "prohibit_reroute"),
        ("corrosive", "D", "allow_with_controls"),
        ("corrosive", "E", "conditional"),
        ("non_hazardous", "E", "allow_with_controls"),
    ]
    for hazard, category, decision in cases:
        r = tn.dangerous_goods_restriction_screen(hazard, category)
        assert r["decision"] == decision, (hazard, category)
        assert r["base_decision"] == decision
        assert r["aggravating_factors"] == []
        assert r["hazard_severity"] == tn.HAZARD_SEVERITY[hazard]
        assert r["category_max_severity"] == \
            tn.TUNNEL_CATEGORY_MAX_SEVERITY[category]
    # name normalisation: case, spaces, hyphens
    r = tn.dangerous_goods_restriction_screen("Flammable Liquid", "c")
    assert r["hazard_class"] == "flammable_liquid"
    assert r["tunnel_category"] == "C"
    # stricter category never improves the decision
    order = ["allow_with_controls", "conditional", "prohibit_reroute"]
    for hazard in tn.HAZARD_SEVERITY:
        decisions = [order.index(
            tn.dangerous_goods_restriction_screen(hazard, c)["decision"])
            for c in "ABCDE"]
        assert decisions == sorted(decisions)


def test_dg_aggravating_and_controls():
    # one aggravating factor: noted, decision unchanged
    r = tn.dangerous_goods_restriction_screen(
        "flammable_liquid", "C", quantity_t=30)
    assert r["aggravating_factors"] == ["quantity_over_20t"]
    assert r["decision"] == "allow_with_controls"
    # two aggravating factors escalate one step
    r = tn.dangerous_goods_restriction_screen(
        "flammable_gas", "C", quantity_t=30,
        has_mechanical_ventilation=False)
    assert r["base_decision"] == "conditional"
    assert len(r["aggravating_factors"]) == 2
    assert r["decision"] == "prohibit_reroute"
    # long bore without cross-passages counts; with them it does not
    r = tn.dangerous_goods_restriction_screen(
        "toxic", "B", tunnel_length_m=5000, has_cross_passages=False,
        quantity_t=30)
    assert "long_bore_without_cross_passages" in r["aggravating_factors"]
    assert r["decision"] == "conditional"   # escalated from allow
    r = tn.dangerous_goods_restriction_screen(
        "toxic", "B", tunnel_length_m=5000, has_cross_passages=True,
        quantity_t=30)
    assert r["decision"] == "allow_with_controls"
    # non-hazardous loads are never escalated
    r = tn.dangerous_goods_restriction_screen(
        "non_hazardous", "E", quantity_t=100, tunnel_length_m=9000,
        has_cross_passages=False, has_mechanical_ventilation=False)
    assert r["decision"] == "allow_with_controls"
    assert r["aggravating_factors"] == []
    # escort wording on conditional; escort never lifts a prohibition
    r = tn.dangerous_goods_restriction_screen("explosive", "B",
                                              escorted=True)
    assert r["decision"] == "conditional"
    assert "escorted" in r["recommendation"]
    r = tn.dangerous_goods_restriction_screen("explosive", "E",
                                              escorted=True)
    assert r["decision"] == "prohibit_reroute"
    # alternative route changes only the recommendation
    r = tn.dangerous_goods_restriction_screen(
        "explosive", "E", alternative_route_available=True)
    assert "reroute" in r["recommendation"]
    r = tn.dangerous_goods_restriction_screen("explosive", "E")
    assert "no alternative route" in r["recommendation"]


def test_dg_invalid():
    with pytest.raises(ValueError):
        tn.dangerous_goods_restriction_screen("plutonium", "C")
    with pytest.raises(ValueError):
        tn.dangerous_goods_restriction_screen("toxic", "F")
    with pytest.raises(ValueError):
        tn.dangerous_goods_restriction_screen("toxic", "C", quantity_t=-1)
    with pytest.raises(ValueError):
        tn.dangerous_goods_restriction_screen("toxic", "C",
                                              escorted="yes")
    with pytest.raises(ValueError):
        tn.dangerous_goods_restriction_screen(None, "C")


# ------------------------------------------------------------------ combined
def test_tunnel_operations_screen():
    r = tn.tunnel_operations_screen(
        2000, 1800, cross_passage_spacing_m=250, aset_s=600,
        storage_length_m=2000, grade_pct=1.0,
        access_luminance_cd_m2=4000, hazard_class="flammable_liquid")
    for key in ("ventilation", "piston", "egress", "portal_queue",
                "gradient_truck", "lighting", "dangerous_goods"):
        assert key in r
    # occupants default to 1.5 per vehicle present (60 veh -> 90)
    assert r["egress"]["occupants_per_exit"] == pytest.approx(
        90 * 250 / 2000)
    # piston credited against the CO demand
    assert r["piston"]["mechanical_supplement_m3_s"] == pytest.approx(
        max(0.0, r["ventilation"]["required_airflow_m3_s"]
            - r["piston"]["induced_airflow_m3_s"]), abs=1e-3)
    # 1800 veh/h into 2 lanes: no portal queue; DG allowed in cat C
    assert r["portal_queue"]["status"] == "queued_within_storage" or \
        r["portal_queue"]["max_queue_veh"] == 0.0
    assert r["dangerous_goods"]["decision"] == "allow_with_controls"
    # bright portal ratio 120 > 100 is flagged
    assert any("luminance" in f for f in r["flags"])
    assert r["screening_only"] is True
    # optional sections absent without inputs
    r = tn.tunnel_operations_screen(2000, 1800)
    assert "lighting" not in r and "dangerous_goods" not in r
    # a bad tunnel flags queue spillback, egress and DG together
    r = tn.tunnel_operations_screen(
        5000, 5000, aset_s=300, storage_length_m=100,
        hazard_class="explosive", tunnel_category="E")
    assert any("portal queue" in f for f in r["flags"])
    assert any("egress" in f for f in r["flags"])
    assert any("dangerous-goods" in f for f in r["flags"])


# -------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        length = rng.uniform(200, 8000)
        flow = rng.uniform(0, 6000)
        speed = rng.uniform(20, 100)
        area = rng.uniform(30, 120)
        vent = tn.ventilation_air_demand(
            flow, length, cross_section_m2=area, speed_kmh=speed,
            truck_share=rng.uniform(0, 0.6),
            emission_multiplier=rng.uniform(0.2, 3.0))
        assert vent["required_airflow_m3_s"] >= 0
        assert vent["longitudinal_velocity_m_s"] == pytest.approx(
            vent["required_airflow_m3_s"] / area, abs=1e-3)
        if vent["required_airflow_m3_s"] > 5.0:
            # required airflow dilutes exactly to the limit
            # (guard: 3-dp rounding dominates tiny airflows)
            assert tn.co_concentration_ppm(
                vent["required_airflow_m3_s"],
                vent["co_generation_mg_s"]) == pytest.approx(70.0,
                                                             abs=0.05)
        piston = tn.piston_effect_screen(
            length, cross_section_m2=area, vehicle_speed_kmh=speed,
            flow_veh_h=flow,
            required_airflow_m3_s=vent["required_airflow_m3_s"])
        # induced air never outruns the traffic, never backwards here
        assert 0 <= piston["induced_velocity_m_s"] <= speed / 3.6 + 1e-3
        assert piston["induced_airflow_m3_s"] == pytest.approx(
            piston["induced_velocity_m_s"] * area, abs=0.1)
        assert piston["mechanical_supplement_m3_s"] == pytest.approx(
            max(0.0, vent["required_airflow_m3_s"]
                - piston["induced_airflow_m3_s"]), abs=1e-3)
        # egress: RSET is the sum of its parts; cross-passages help
        occupants = rng.uniform(0, 2000)
        spacing = rng.uniform(100, min(1000, length))
        egress = tn.egress_screen(length, occupants,
                                  cross_passage_spacing_m=spacing)
        assert egress["rset_s"] == pytest.approx(
            egress["detection_time_s"] + egress["pre_movement_time_s"]
            + egress["travel_time_s"] + egress["door_queue_time_s"],
            abs=3e-3)
        assert egress["worst_distance_to_exit_m"] == pytest.approx(
            spacing / 2, abs=1e-3)
        assert egress["rset_s"] <= tn.egress_screen(
            length, occupants)["rset_s"] + 1e-3
        # portal queue: queue never negative, delay non-negative,
        # spillback exactly when length exceeds storage
        storage = rng.uniform(0, 3000)
        queue = tn.portal_queue(flow, lanes=rng.randint(1, 4),
                                duration_h=rng.uniform(0.25, 3),
                                storage_length_m=storage)
        assert queue["max_queue_veh"] >= 0
        assert queue["total_delay_veh_h"] >= 0
        assert queue["spillback"] == (
            queue["max_queue_length_m"] > storage)
        if queue["utilisation"] <= 1.0:
            assert queue["max_queue_veh"] == 0.0
        # gradient: crawl within [0, limit], braking only downhill
        grade = rng.uniform(-6, 6)
        grad = tn.gradient_truck_speed(grade_pct=grade,
                                       tunnel_length_m=length,
                                       entry_speed_kmh=speed,
                                       car_speed_kmh=speed,
                                       speed_limit_kmh=speed)
        assert 0 < grad["crawl_speed_kmh"] <= speed + 1e-3
        if grade >= 0:
            assert grad["braking_power_kw"] == 0.0
        assert grad["braking_energy_mj"] >= 0
        # lighting: samples decay from Lth toward (never below) interior
        access = rng.uniform(0, 8000)
        light = tn.lighting_luminance_transition(access, speed_kmh=speed)
        lums = [s["luminance_cd_m2"] for s in light["samples"]]
        assert lums == sorted(lums, reverse=True)
        assert min(lums) >= light["interior_luminance_cd_m2"] - 1e-3
        if light["transition_needed"]:
            assert lums[0] == pytest.approx(
                light["threshold_luminance_cd_m2"], abs=1e-3)
        # DG: decision is base or one step worse, never better
        order = ["allow_with_controls", "conditional",
                 "prohibit_reroute"]
        dg = tn.dangerous_goods_restriction_screen(
            rng.choice(list(tn.HAZARD_SEVERITY)),
            rng.choice("ABCDE"), quantity_t=rng.uniform(0, 40),
            tunnel_length_m=length,
            has_cross_passages=rng.random() < 0.5,
            has_mechanical_ventilation=rng.random() < 0.5)
        assert order.index(dg["decision"]) in (
            order.index(dg["base_decision"]),
            min(order.index(dg["base_decision"]) + 1, 2))
        assert len(dg["controls"]) >= 2
