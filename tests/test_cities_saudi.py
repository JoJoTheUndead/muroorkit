"""Hard tests for muroorkit.cities_saudi: exact values, monotonicity,
edge cases, validation, cross-function consistency, seeded fuzz.

Every city number exercised here is an assumed/illustrative input of
the scenario templates -- the tests pin the arithmetic, and pin that
the labelling saying so cannot be dropped, not any real statistic.
"""
import random

import pytest

from muroorkit.cities_saudi import (
    ASSUMPTION_LABEL,
    CITY_NAMES,
    bpr_speed_kmh,
    city_scenario,
    compare_city_scenarios,
    congestion_index,
    illustrative_city_profile,
    mode_share_scenario,
    required_mode_shift,
    sensitivity_sweep,
    surge_sweep,
)

SHARE_FIELDS = ("assumed_car_share", "assumed_metro_share",
                "assumed_bus_share", "assumed_walk_other_share")


# --------------------------------------------------------------- profiles
def test_all_five_templates_labelled_and_normalised():
    assert CITY_NAMES == ("Riyadh", "Jeddah", "Dammam", "Makkah",
                          "Madinah")
    for city in CITY_NAMES:
        p = illustrative_city_profile(city)
        assert p["city"] == city
        assert p["assumption_label"] == ASSUMPTION_LABEL
        assert "not measured statistics" in p["assumption_label"]
        assert p["uses_illustrative_defaults"] is True
        # Normalised scale: same assumed daily trips for every city,
        # so defaults claim nothing about real city size.
        assert p["assumed_daily_person_trips"] == 1_000_000
        assert sum(p[f] for f in SHARE_FIELDS) == pytest.approx(1.0)
        assert p["assumed_congested_speed_kmh"] \
            <= p["assumed_free_flow_speed_kmh"]


def test_profile_case_insensitive_and_copy_isolated():
    assert illustrative_city_profile("  riyadh ")["city"] == "Riyadh"
    assert illustrative_city_profile("MAKKAH")["city"] == "Makkah"
    p = illustrative_city_profile("Riyadh")
    p["assumed_car_share"] = 0.01            # mutate the returned copy
    assert illustrative_city_profile("Riyadh")["assumed_car_share"] \
        == 0.82                              # template untouched


def test_profile_overrides_and_walk_other_residual():
    # Walk/other absorbs the residual when it is not overridden.
    p = illustrative_city_profile("Jeddah", assumed_car_share=0.70,
                                  assumed_metro_share=0.15)
    assert p["uses_illustrative_defaults"] is False
    assert p["assumed_walk_other_share"] == pytest.approx(
        1 - 0.70 - 0.15 - 0.05)
    assert sum(p[f] for f in SHARE_FIELDS) == pytest.approx(1.0)
    # Explicit walk/other: all four must sum to 1 exactly.
    p = illustrative_city_profile(
        "Jeddah", assumed_car_share=0.70, assumed_metro_share=0.10,
        assumed_bus_share=0.10, assumed_walk_other_share=0.10)
    assert p["assumed_walk_other_share"] == 0.10
    # Non-share override leaves shares alone.
    p = illustrative_city_profile("Dammam",
                                  assumed_daily_person_trips=2_500_000)
    assert p["assumed_daily_person_trips"] == 2_500_000
    assert p["assumed_car_share"] == 0.85


# ---------------------------------------------------------- city scenario
def test_riyadh_default_scenario_exact():
    r = city_scenario("Riyadh")
    assert r["assumption_label"] == ASSUMPTION_LABEL
    assert r["uses_illustrative_defaults"] is True
    assert r["mode_shares"] == {"car": 0.82, "metro": 0.06, "bus": 0.04,
                                "walk_other": 0.08}
    assert r["transit_share"] == 0.10
    assert r["daily_person_trips_by_mode"]["car"] == 820_000.0
    assert r["peak_hour_person_trips"] == 110_000.0   # 1e6 * 0.11 * 1.0
    assert r["peak_hour_person_trips_by_mode"]["car"] == 90_200.0
    assert r["peak_car_vehicles_veh_h"] == pytest.approx(
        90_200 / 1.4, abs=0.01)
    assert r["vc_ratio"] == pytest.approx(90_200 / 1.4 / 70_000,
                                          abs=1e-4)
    assert r["travel_time_index"] == 1.875            # 60 / 32
    # 14 km at 32 vs 60 km/h: 14*(1/32 - 1/60)*60 = 12.25 min.
    assert r["delay_min_per_peak_car_trip"] == 12.25
    assert r["peak_delay_person_hours"] == pytest.approx(
        90_200 * 12.25 / 60, abs=0.01)
    assert r["peak_delay_vehicle_hours"] == pytest.approx(
        r["peak_delay_person_hours"] / 1.4, abs=0.01)
    assert r["daily_passenger_km"] == 14_000_000.0
    assert r["daily_car_vehicle_km"] == 8_200_000.0   # 820k/1.4 * 14
    assert r["daily_co2_tonnes_at_assumed_factor"] == 1_640.0


def test_scenario_splits_sum_to_totals_every_city():
    for city in CITY_NAMES:
        r = city_scenario(city)
        assert sum(r["daily_person_trips_by_mode"].values()) \
            == pytest.approx(r["daily_person_trips"], abs=0.1)
        assert sum(r["peak_hour_person_trips_by_mode"].values()) \
            == pytest.approx(r["peak_hour_person_trips"], abs=0.1)
        assert sum(r["mode_shares"].values()) == pytest.approx(
            1.0, abs=1e-5)  # shares reported rounded to 6 dp
        assert r["transit_share"] == pytest.approx(
            r["mode_shares"]["metro"] + r["mode_shares"]["bus"])


def test_scenario_scaling_and_surge_semantics():
    base = city_scenario("Dammam")
    double = city_scenario("Dammam", assumed_daily_person_trips=2_000_000)
    assert double["peak_car_vehicles_veh_h"] == pytest.approx(
        2 * base["peak_car_vehicles_veh_h"], abs=0.01)
    assert double["vc_ratio"] == pytest.approx(2 * base["vc_ratio"],
                                               abs=1e-4)
    # Surge multiplies the peak only; the daily total is unchanged.
    surged = city_scenario("Madinah", assumed_surge_factor=2.6)
    plain = city_scenario("Madinah", assumed_surge_factor=1.3)
    assert surged["daily_person_trips"] == plain["daily_person_trips"]
    assert surged["peak_hour_person_trips"] == pytest.approx(
        2 * plain["peak_hour_person_trips"])
    assert surged["peak_car_vehicles_veh_h"] == pytest.approx(
        2 * plain["peak_car_vehicles_veh_h"], abs=0.01)
    # Identical assumed inputs -> identical outputs, any city name.
    overrides = dict(assumed_daily_person_trips=500_000,
                     assumed_car_share=0.6, assumed_metro_share=0.2,
                     assumed_bus_share=0.1, assumed_surge_factor=1.0,
                     assumed_avg_trip_km=10.0, assumed_car_occupancy=2.0,
                     assumed_peak_hour_share=0.1,
                     assumed_free_flow_speed_kmh=50.0,
                     assumed_congested_speed_kmh=25.0,
                     assumed_peak_road_capacity_veh_h=20_000)
    a = city_scenario("Riyadh", **overrides)
    b = city_scenario("Makkah", **overrides)
    for key in ("peak_car_vehicles_veh_h", "vc_ratio",
                "congestion_index", "peak_delay_vehicle_hours"):
        assert a[key] == b[key]
    assert a["peak_car_vehicles_veh_h"] == 15_000.0  # 500k*.1*.6/2


def test_scenario_monotonic_in_levers():
    by_car = [city_scenario("Riyadh", assumed_car_share=c,
                            assumed_metro_share=0.06,
                            assumed_bus_share=0.04)
              ["peak_car_vehicles_veh_h"] for c in (0.5, 0.7, 0.82)]
    assert by_car == sorted(by_car)
    by_occupancy = [city_scenario("Riyadh", assumed_car_occupancy=o)
                    ["peak_car_vehicles_veh_h"] for o in (1.0, 1.4, 2.0)]
    assert by_occupancy == sorted(by_occupancy, reverse=True)
    by_capacity = [city_scenario("Riyadh",
                                 assumed_peak_road_capacity_veh_h=c)
                   ["vc_ratio"] for c in (35_000, 70_000, 140_000)]
    assert by_capacity == sorted(by_capacity, reverse=True)
    assert by_capacity[0] == pytest.approx(2 * by_capacity[1], abs=1e-4)


# --------------------------------------------------------- congestion index
def test_congestion_index_exact():
    free = congestion_index(60, 60, volume_veh_h=0, capacity_veh_h=1000)
    assert free["congestion_index"] == 0.0
    assert free["congestion_band"] == "free-flowing"
    assert free["travel_time_index"] == 1.0
    assert free["extra_time_ratio"] == 0.0
    # Speed-only: half speed lost -> index 50.
    half = congestion_index(60, 30)
    assert half["congestion_index"] == 50.0
    assert half["vc_ratio"] is None and half["vc_component"] is None
    assert half["travel_time_index"] == 2.0
    assert half["speed_retained_fraction"] == 0.5
    # Composite: 0.6*0.5 + 0.4*(0.75/1.5) = 0.3 + 0.2 -> 50.
    comp = congestion_index(60, 30, volume_veh_h=750,
                            capacity_veh_h=1000)
    assert comp["vc_ratio"] == 0.75
    assert comp["speed_component"] == 0.5
    assert comp["vc_component"] == 0.5
    assert comp["congestion_index"] == 50.0
    assert comp["congestion_band"] == "heavy"
    # v/c component saturates at the reference (default 1.5).
    sat = congestion_index(60, 60, volume_veh_h=3000,
                           capacity_veh_h=1000)
    assert sat["vc_ratio"] == 3.0 and sat["vc_component"] == 1.0
    assert sat["congestion_index"] == 40.0   # 100 * 0.4 * 1 / (0.6+0.4)
    # Custom weights renormalise: speed-only weight = speed component.
    weighted = congestion_index(60, 30, volume_veh_h=750,
                                capacity_veh_h=1000, speed_weight=1,
                                vc_weight=0)
    assert weighted["congestion_index"] == 50.0
    vc_only = congestion_index(60, 60, volume_veh_h=750,
                               capacity_veh_h=1000, speed_weight=0,
                               vc_weight=2)
    assert vc_only["congestion_index"] == 50.0


@pytest.mark.parametrize("congested,band", [
    (60.0, "free-flowing"),   # index 0
    (55.0, "free-flowing"),   # index 8.33
    (54.0, "light"),          # index exactly 10 -> next band
    (45.0, "moderate"),       # index exactly 25
    (36.0, "heavy"),          # index exactly 40
    (27.0, "severe"),         # index exactly 55
    (6.0, "severe"),          # index 90
])
def test_congestion_band_boundaries_speed_only(congested, band):
    assert congestion_index(60, congested)["congestion_band"] == band


def test_congestion_index_monotonic():
    by_speed = [congestion_index(60, s, volume_veh_h=800,
                                 capacity_veh_h=1000)["congestion_index"]
                for s in (60, 45, 30, 15)]
    assert by_speed == sorted(by_speed)
    by_volume = [congestion_index(60, 30, volume_veh_h=v,
                                  capacity_veh_h=1000)["congestion_index"]
                 for v in (0, 500, 1000, 1500, 3000)]
    assert by_volume == sorted(by_volume)
    assert by_volume[-1] == by_volume[-2]    # saturated at v/c >= 1.5


def test_bpr_speed_exact_and_monotonic():
    assert bpr_speed_kmh(60, 0)["speed_kmh"] == 60.0
    at_capacity = bpr_speed_kmh(60, 1.0)
    assert at_capacity["travel_time_factor"] == 1.15
    assert at_capacity["speed_kmh"] == pytest.approx(60 / 1.15, abs=1e-3)
    assert bpr_speed_kmh(60, 2.0)["travel_time_factor"] == 3.4
    speeds = [bpr_speed_kmh(60, vc)["speed_kmh"]
              for vc in (0, 0.5, 1.0, 1.5, 2.0)]
    assert speeds == sorted(speeds, reverse=True)
    # alpha = 0 switches congestion off entirely.
    assert bpr_speed_kmh(60, 5.0, alpha=0)["speed_kmh"] == 60.0


# -------------------------------------------------------- mode-share shifts
def test_mode_share_scenario_exact():
    r = mode_share_scenario("Riyadh", target_metro_share=0.15,
                            target_bus_share=0.10)
    assert r["assumption_label"] == ASSUMPTION_LABEL
    assert r["metro_share_change"] == pytest.approx(0.09)
    assert r["bus_share_change"] == pytest.approx(0.06)
    assert r["car_share_change"] == pytest.approx(-0.15)
    assert r["after"]["mode_shares"] == {"car": 0.67, "metro": 0.15,
                                         "bus": 0.10, "walk_other": 0.08}
    assert r["after"]["transit_share"] == 0.25
    # 15 points of 110k peak person-trips at occupancy 1.4.
    assert r["peak_car_vehicles_removed_veh_h"] == pytest.approx(
        0.15 * 110_000 / 1.4, abs=0.01)
    assert r["vc_ratio_after"] == pytest.approx(0.752, abs=1e-4)
    assert r["vc_ratio_after"] < r["vc_ratio_before"]
    # BPR-ratio relief: speed rises but never past free flow.
    assert r["congested_speed_before_kmh"] == 32.0
    assert 32.0 < r["congested_speed_after_kmh_bpr_ratio"] < 60.0
    assert r["congestion_index_after"] < r["congestion_index_before"]
    assert r["peak_delay_vehicle_hours_saved"] > 0
    assert r["daily_co2_tonnes_saved_at_assumed_factor"] == \
        pytest.approx(300.0, abs=0.01)
    # Total trips conserved; only the split moved.
    assert r["after"]["daily_person_trips"] \
        == r["before"]["daily_person_trips"]
    assert r["after"]["peak_hour_person_trips"] \
        == r["before"]["peak_hour_person_trips"]


def test_mode_share_single_target_and_transit_cut():
    metro_only = mode_share_scenario("Riyadh", target_metro_share=0.16)
    assert metro_only["bus_share_change"] == 0.0
    assert metro_only["car_share_change"] == pytest.approx(-0.10)
    bus_only = mode_share_scenario("Riyadh", target_bus_share=0.14)
    assert bus_only["metro_share_change"] == 0.0
    assert bus_only["car_share_change"] == pytest.approx(-0.10)
    # Same car reduction either way -> same vehicles removed.
    assert metro_only["peak_car_vehicles_removed_veh_h"] == \
        bus_only["peak_car_vehicles_removed_veh_h"]
    # A target below the assumed share hands trips back to car.
    cut = mode_share_scenario("Riyadh", target_metro_share=0.0,
                              target_bus_share=0.0)
    assert cut["car_share_change"] == pytest.approx(0.10)
    assert cut["peak_car_vehicles_removed_veh_h"] < 0
    assert cut["vc_ratio_after"] > cut["vc_ratio_before"]
    assert cut["congested_speed_after_kmh_bpr_ratio"] < 32.0
    # No-op target: nothing moves, speed unchanged.
    noop = mode_share_scenario("Riyadh", target_metro_share=0.06,
                               target_bus_share=0.04)
    assert noop["peak_car_vehicles_removed_veh_h"] == 0.0
    assert noop["congested_speed_after_kmh_bpr_ratio"] == 32.0
    assert noop["congestion_index_after"] \
        == noop["congestion_index_before"]


def test_mode_share_monotonic_and_bpr_strength():
    removed = [mode_share_scenario("Jeddah", target_metro_share=m)
               ["peak_car_vehicles_removed_veh_h"]
               for m in (0.02, 0.07, 0.12, 0.22)]
    assert removed == sorted(removed)
    indices = [mode_share_scenario("Jeddah", target_metro_share=m)
               ["congestion_index_after"] for m in (0.02, 0.07, 0.12)]
    assert indices == sorted(indices, reverse=True)
    # Stronger BPR alpha -> more speed relief for the same shift.
    weak = mode_share_scenario("Riyadh", target_metro_share=0.20,
                               bpr_alpha=0.05)
    strong = mode_share_scenario("Riyadh", target_metro_share=0.20,
                                 bpr_alpha=0.5)
    assert strong["congested_speed_after_kmh_bpr_ratio"] \
        > weak["congested_speed_after_kmh_bpr_ratio"] > 32.0
    # alpha = 0: no speed relief at all, demand effect only.
    none = mode_share_scenario("Riyadh", target_metro_share=0.20,
                               bpr_alpha=0)
    assert none["congested_speed_after_kmh_bpr_ratio"] == 32.0


# ----------------------------------------------------- required mode shift
def test_required_mode_shift_exact():
    r = required_mode_shift("Makkah", target_vc_ratio=0.85)
    assert r["vc_ratio_before"] == 0.93
    assert r["already_meets_target"] is False
    # Target car share: 0.85*50k*1.8 / 135k peak person = 0.566667.
    assert r["resulting_car_share"] == pytest.approx(0.566667, abs=1e-6)
    assert r["required_total_shift_from_car"] == pytest.approx(
        0.62 - 0.566667, abs=1e-6)
    # Default split 60/40 metro/bus.
    assert r["required_metro_share"] == pytest.approx(0.112, abs=1e-6)
    assert r["required_bus_share"] == pytest.approx(0.201333, abs=1e-6)
    assert r["peak_car_vehicles_removed_veh_h"] == 4_000.0
    shares = (r["resulting_car_share"] + r["required_metro_share"]
              + r["required_bus_share"]
              + r["walk_other_share_unchanged"])
    assert shares == pytest.approx(1.0, abs=1e-6)


def test_required_mode_shift_already_meets_and_split():
    easy = required_mode_shift("Riyadh", target_vc_ratio=1.0)
    assert easy["already_meets_target"] is True
    assert easy["required_total_shift_from_car"] == 0.0
    assert easy["required_metro_share"] == 0.06   # unchanged
    assert easy["peak_car_vehicles_removed_veh_h"] == 0.0
    # All-metro split leaves bus untouched, and vice versa.
    all_metro = required_mode_shift("Makkah", target_vc_ratio=0.85,
                                    metro_fraction_of_shift=1.0)
    assert all_metro["required_bus_share"] == 0.18
    all_bus = required_mode_shift("Makkah", target_vc_ratio=0.85,
                                  metro_fraction_of_shift=0.0)
    assert all_bus["required_metro_share"] == 0.08
    assert all_metro["required_total_shift_from_car"] == \
        all_bus["required_total_shift_from_car"]
    # Tighter target -> larger shift; zero target -> shift all car.
    shifts = [required_mode_shift("Riyadh", target_vc_ratio=t)
              ["required_total_shift_from_car"]
              for t in (0.9, 0.8, 0.6, 0.0)]
    assert shifts == sorted(shifts)
    assert shifts[-1] == pytest.approx(0.82)


def test_required_shift_actually_hits_target():
    # Cross-function: feed required shares into mode_share_scenario.
    for city, target in (("Riyadh", 0.75), ("Makkah", 0.85),
                         ("Madinah", 0.80)):
        req = required_mode_shift(city, target_vc_ratio=target)
        applied = mode_share_scenario(
            city, target_metro_share=req["required_metro_share"],
            target_bus_share=req["required_bus_share"])
        assert applied["vc_ratio_after"] == pytest.approx(target,
                                                          abs=1e-3)
        assert applied["peak_car_vehicles_removed_veh_h"] \
            == pytest.approx(req["peak_car_vehicles_removed_veh_h"],
                             abs=1.0)


# ------------------------------------------------------------------- sweeps
def test_surge_sweep_exact_and_monotonic():
    rows = surge_sweep("Madinah", surge_factors=(1.0, 1.5, 2.0))
    assert [r["assumed_surge_factor"] for r in rows] == [1.0, 1.5, 2.0]
    assert rows[0]["peak_hour_person_trips"] == 90_000.0
    assert rows[1]["peak_hour_person_trips"] == 135_000.0
    assert rows[2]["vc_ratio"] == pytest.approx(
        2 * rows[0]["vc_ratio"], abs=1e-4)
    vcs = [r["vc_ratio"] for r in rows]
    assert vcs == sorted(vcs)
    assert all(r["assumption_label"] == ASSUMPTION_LABEL for r in rows)
    # Default sweep is the documented illustrative ladder.
    assert len(surge_sweep()) == 4
    assert surge_sweep()[0]["city"] == "Makkah"


def test_sensitivity_sweep_metro_draws_from_car():
    rows = sensitivity_sweep("Riyadh", parameter="metro_share",
                             values=(0.06, 0.11, 0.16))
    assert [r["value"] for r in rows] == [0.06, 0.11, 0.16]
    assert rows[0]["mode_shares"]["car"] == 0.82
    assert rows[2]["mode_shares"]["car"] == pytest.approx(0.72)
    assert rows[2]["mode_shares"]["walk_other"] == 0.08   # held fixed
    assert rows[2]["transit_share"] == pytest.approx(0.20)
    veh = [r["peak_car_vehicles_veh_h"] for r in rows]
    assert veh == sorted(veh, reverse=True)
    # Equal 5-point steps remove equal vehicles (linear, speed held).
    assert veh[0] - veh[1] == pytest.approx(veh[1] - veh[2], abs=0.01)


def test_sensitivity_sweep_other_parameters():
    occ = sensitivity_sweep("Riyadh", parameter="car_occupancy",
                            values=(1.0, 2.0))
    assert occ[1]["peak_car_vehicles_veh_h"] == pytest.approx(
        occ[0]["peak_car_vehicles_veh_h"] / 2, abs=0.01)
    car = sensitivity_sweep("Riyadh", parameter="car_share",
                            values=(0.82, 0.62))
    # Car sweep: walk/other absorbs the residual, transit fixed.
    assert car[1]["mode_shares"]["walk_other"] == pytest.approx(0.28)
    assert car[1]["transit_share"] == car[0]["transit_share"]
    speed = sensitivity_sweep("Riyadh",
                              parameter="congested_speed_kmh",
                              values=(16.0, 32.0, 60.0))
    delays = [r["peak_delay_vehicle_hours"] for r in speed]
    assert delays == sorted(delays, reverse=True)
    assert delays[-1] == 0.0          # congested == free flow
    surge = sensitivity_sweep("Makkah", parameter="surge_factor",
                              values=(1.0, 2.0))
    assert surge[1]["vc_ratio"] == pytest.approx(2 * surge[0]["vc_ratio"],
                                                 abs=1e-4)


def test_compare_city_scenarios():
    rows = compare_city_scenarios()
    assert [r["city"] for r in rows] == list(CITY_NAMES)  # order kept
    assert all(r["uses_illustrative_defaults"] for r in rows)
    assert all(r["daily_person_trips_assumed"] == 1_000_000
               for r in rows)
    assert all(r["assumption_label"] == ASSUMPTION_LABEL for r in rows)
    subset = compare_city_scenarios(
        ["Madinah", "Riyadh"],
        overrides_by_city={"riyadh": {"assumed_daily_person_trips":
                                      3_000_000}})
    assert [r["city"] for r in subset] == ["Madinah", "Riyadh"]
    assert subset[1]["daily_person_trips_assumed"] == 3_000_000
    assert subset[1]["uses_illustrative_defaults"] is False
    assert subset[0]["uses_illustrative_defaults"] is True
    # Compare rows agree with the single-city scenario.
    single = city_scenario("Jeddah")
    row = next(r for r in rows if r["city"] == "Jeddah")
    assert row["vc_ratio"] == single["vc_ratio"]
    assert row["congestion_index"] == single["congestion_index"]
    assert row["mode_shares"] == single["mode_shares"]


# ---------------------------------------------------------------- validation
@pytest.mark.parametrize("call", [
    lambda: illustrative_city_profile("Khobar"),
    lambda: illustrative_city_profile(""),
    lambda: illustrative_city_profile(None),
    lambda: illustrative_city_profile(123),
    lambda: illustrative_city_profile("Riyadh", population=7_000_000),
    lambda: illustrative_city_profile("Riyadh",
                                      assumed_daily_person_trips=0),
    lambda: illustrative_city_profile("Riyadh",
                                      assumed_daily_person_trips=-5),
    lambda: illustrative_city_profile("Riyadh",
                                      assumed_peak_hour_share=0),
    lambda: illustrative_city_profile("Riyadh",
                                      assumed_peak_hour_share=11),  # %
    lambda: illustrative_city_profile("Riyadh", assumed_car_share=-0.1),
    lambda: illustrative_city_profile("Riyadh", assumed_car_share=82),
    lambda: illustrative_city_profile("Riyadh", assumed_metro_share=0.5),
    # ^ car .82 + metro .5 + bus .04 > 1: negative walk/other residual
    lambda: illustrative_city_profile(
        "Riyadh", assumed_car_share=0.7, assumed_metro_share=0.1,
        assumed_bus_share=0.1, assumed_walk_other_share=0.2),  # sums 1.1
    lambda: illustrative_city_profile("Riyadh", assumed_avg_trip_km=0),
    lambda: illustrative_city_profile("Riyadh", assumed_car_occupancy=0),
    lambda: illustrative_city_profile(
        "Riyadh", assumed_free_flow_speed_kmh=0),
    lambda: illustrative_city_profile(
        "Riyadh", assumed_congested_speed_kmh=61),   # above free flow
    lambda: illustrative_city_profile(
        "Riyadh", assumed_peak_road_capacity_veh_h=0),
    lambda: illustrative_city_profile("Riyadh", assumed_surge_factor=0),
    lambda: illustrative_city_profile("Riyadh", assumed_surge_factor=-1),
    lambda: illustrative_city_profile(
        "Riyadh", assumed_co2_kg_per_vehicle_km=-0.2),
    lambda: illustrative_city_profile("Riyadh",
                                      assumed_car_share=float("nan")),
    lambda: illustrative_city_profile("Riyadh", assumed_car_share=True),
    lambda: city_scenario("Nowhere"),
    lambda: congestion_index(0, 30),
    lambda: congestion_index(60, 0),
    lambda: congestion_index(60, 61),
    lambda: congestion_index(60, 30, volume_veh_h=100),      # no capacity
    lambda: congestion_index(60, 30, capacity_veh_h=100),    # no volume
    lambda: congestion_index(60, 30, volume_veh_h=-1,
                             capacity_veh_h=100),
    lambda: congestion_index(60, 30, volume_veh_h=100,
                             capacity_veh_h=0),
    lambda: congestion_index(60, 30, volume_veh_h=100,
                             capacity_veh_h=100, speed_weight=-1),
    lambda: congestion_index(60, 30, volume_veh_h=100,
                             capacity_veh_h=100, speed_weight=0,
                             vc_weight=0),
    lambda: congestion_index(60, 30, vc_reference=0),
    lambda: bpr_speed_kmh(0, 1.0),
    lambda: bpr_speed_kmh(60, -0.5),
    lambda: bpr_speed_kmh(60, 1.0, alpha=-0.15),
    lambda: bpr_speed_kmh(60, 1.0, beta=0),
    lambda: mode_share_scenario("Riyadh"),                    # no target
    lambda: mode_share_scenario("Riyadh", target_metro_share=1.5),
    lambda: mode_share_scenario("Riyadh", target_metro_share=-0.1),
    lambda: mode_share_scenario("Riyadh", target_metro_share=0.9,
                                target_bus_share=0.1),  # no room for car
    lambda: mode_share_scenario("Riyadh", target_metro_share=0.2,
                                bpr_alpha=-1),
    lambda: mode_share_scenario("Riyadh", target_metro_share=0.2,
                                bpr_beta=0),
    lambda: required_mode_shift("Riyadh", target_vc_ratio=-0.5),
    lambda: required_mode_shift("Riyadh", metro_fraction_of_shift=1.5),
    lambda: required_mode_shift("Riyadh", metro_fraction_of_shift=-0.1),
    lambda: surge_sweep("Makkah", surge_factors=()),
    lambda: surge_sweep("Makkah", surge_factors="1.5"),
    lambda: surge_sweep("Makkah", surge_factors=(0,)),
    lambda: sensitivity_sweep("Riyadh", parameter="population",
                              values=(1, 2)),
    lambda: sensitivity_sweep("Riyadh", parameter="metro_share",
                              values=()),
    lambda: sensitivity_sweep("Riyadh", parameter="metro_share",
                              values=(0.95,)),       # no room for car
    lambda: sensitivity_sweep("Riyadh", parameter="car_occupancy",
                              values=(0,)),
    lambda: compare_city_scenarios([]),
    lambda: compare_city_scenarios(["Riyadh", "riyadh"]),   # duplicate
    lambda: compare_city_scenarios(["Riyadh", "Khobar"]),
    lambda: compare_city_scenarios(
        ["Riyadh"], overrides_by_city={"Jeddah": {}}),  # not compared
    lambda: compare_city_scenarios(
        ["Riyadh"], overrides_by_city={"Riyadh": "lots"}),
    lambda: compare_city_scenarios("Riyadh"),   # string, not a list
])
def test_validation_rejects_bad_inputs(call):
    with pytest.raises(ValueError):
        call()


# ---------------------------------------------------------------------- fuzz
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        city = rng.choice(CITY_NAMES)
        # Random feasible assumed inputs (shares via sorted cut points).
        cuts = sorted(rng.random() for _ in range(3))
        car, metro, bus = cuts[0], cuts[1] - cuts[0], cuts[2] - cuts[1]
        walk = 1.0 - cuts[2]
        free = rng.uniform(30, 90)
        overrides = dict(
            assumed_daily_person_trips=rng.uniform(1e5, 5e6),
            assumed_peak_hour_share=rng.uniform(0.05, 0.2),
            assumed_car_share=car, assumed_metro_share=metro,
            assumed_bus_share=bus, assumed_walk_other_share=walk,
            assumed_avg_trip_km=rng.uniform(3, 30),
            assumed_car_occupancy=rng.uniform(1.0, 3.0),
            assumed_free_flow_speed_kmh=free,
            assumed_congested_speed_kmh=rng.uniform(5, free),
            assumed_peak_road_capacity_veh_h=rng.uniform(1e4, 2e5),
            assumed_surge_factor=rng.uniform(0.8, 2.5),
        )
        r = city_scenario(city, **overrides)
        assert r["assumption_label"] == ASSUMPTION_LABEL
        assert sum(r["mode_shares"].values()) == pytest.approx(
            1.0, abs=1e-5)  # shares reported rounded to 6 dp
        assert sum(r["daily_person_trips_by_mode"].values()) \
            == pytest.approx(r["daily_person_trips"], rel=1e-6, abs=0.05)
        assert sum(r["peak_hour_person_trips_by_mode"].values()) \
            == pytest.approx(r["peak_hour_person_trips"], rel=1e-6,
                             abs=0.05)
        assert r["peak_car_vehicles_veh_h"] == pytest.approx(
            r["peak_hour_person_trips_by_mode"]["car"]
            / overrides["assumed_car_occupancy"], rel=1e-4, abs=0.01)
        assert r["vc_ratio"] == pytest.approx(
            r["peak_car_vehicles_veh_h"]
            / overrides["assumed_peak_road_capacity_veh_h"], abs=1e-4)
        assert 0 <= r["congestion_index"] <= 100
        assert r["travel_time_index"] >= 1.0
        assert r["peak_delay_vehicle_hours"] >= 0
        assert r["peak_delay_person_hours"] == pytest.approx(
            r["peak_delay_vehicle_hours"]
            * overrides["assumed_car_occupancy"], rel=1e-3, abs=0.05)

        # Mode shift: shares conserve, walk fixed, direction of v/c
        # follows the direction of the car-share change.
        target_metro = rng.uniform(0, max(0.0, 0.95 - bus - walk))
        shift = mode_share_scenario(city, target_metro_share=target_metro,
                                    **overrides)
        after = shift["after"]
        assert sum(after["mode_shares"].values()) == pytest.approx(
            1.0, abs=1e-5)
        assert after["mode_shares"]["walk_other"] == pytest.approx(
            walk, abs=1e-6)
        assert after["mode_shares"]["bus"] == pytest.approx(bus, abs=1e-6)
        assert shift["car_share_change"] == pytest.approx(
            -(target_metro - metro), abs=1e-6)
        if target_metro > metro:
            assert shift["vc_ratio_after"] <= shift["vc_ratio_before"]
            assert shift["congested_speed_after_kmh_bpr_ratio"] \
                >= overrides["assumed_congested_speed_kmh"] - 1e-3
        assert shift["congested_speed_after_kmh_bpr_ratio"] <= free + 1e-3

        # Required shift hits its target when applied.
        target_vc = rng.uniform(0.3, 1.2)
        req = required_mode_shift(city, target_vc_ratio=target_vc,
                                  metro_fraction_of_shift=rng.random(),
                                  **overrides)
        assert req["required_total_shift_from_car"] >= 0
        total = (req["resulting_car_share"] + req["required_metro_share"]
                 + req["required_bus_share"]
                 + req["walk_other_share_unchanged"])
        assert total == pytest.approx(1.0, abs=1e-5)
        if not req["already_meets_target"]:
            applied = mode_share_scenario(
                city,
                target_metro_share=req["required_metro_share"],
                target_bus_share=req["required_bus_share"], **overrides)
            assert applied["vc_ratio_after"] == pytest.approx(
                target_vc, abs=1e-3)

        # Congestion index recomputed from its stated formula.
        cong = congestion_index(free, overrides[
            "assumed_congested_speed_kmh"],
            volume_veh_h=r["peak_car_vehicles_veh_h"],
            capacity_veh_h=overrides[
                "assumed_peak_road_capacity_veh_h"])
        expected = 100 * (0.6 * (1 - overrides[
            "assumed_congested_speed_kmh"] / free)
            + 0.4 * min(r["vc_ratio"], 1.5) / 1.5)
        assert cong["congestion_index"] == pytest.approx(expected,
                                                         abs=0.02)
        assert cong["congestion_index"] == r["congestion_index"]
