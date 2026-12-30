"""Hard tests for muroorkit.emissions: exact values, U-curve shape,
monotonicity, identities, edge cases, and seeded fuzz invariants."""
import math
import random

import pytest

from muroorkit import emissions as e


# --- exact known values (hand-computed from the stated formulas) ---
def test_co2_per_km_exact():
    # 90 + 3000/v + 0.006 v^2, petrol car
    assert e.co2_per_km(10) == 391    # 90+300+0.6 = 390.6
    assert e.co2_per_km(20) == 242    # 90+150+2.4 = 242.4
    assert e.co2_per_km(50) == 165    # 90+60+15
    assert e.co2_per_km(120) == 201   # 90+25+86.4 = 201.4
    assert e.co2_per_km(200) == 345   # 90+15+240


def test_co2_per_km_vehicle_scaling_exact():
    assert e.co2_per_km(50, "petrol_suv") == 223    # 165*1.35 = 222.75
    assert e.co2_per_km(50, "hybrid_car") == 107    # 165*0.65 = 107.25
    assert e.co2_per_km(50, "diesel_bus") == 908    # 165*5.5 = 907.5
    assert e.co2_per_km(50, "motorcycle") == 82     # 165*0.5 = 82.5 -> 82


def test_optimal_speed_exact():
    assert e.optimal_speed_kmh() == 63  # (3000/0.012)^(1/3) = 62.996...


def test_link_co2_exact():
    # 1000 veh/h * 2 km * 165 g/km / 1000 = 330 kg/h
    assert e.link_co2_kg_per_h(1000, 2, 50) == 330.0
    assert e.link_co2_kg_per_h(0, 2, 50) == 0.0
    assert e.link_co2_kg_per_h(1000, 0, 50) == 0.0


def test_idling_exact():
    r = e.idling_emissions(1000, 60)  # 16.67 veh-h * 0.9 L/h = 15 L
    assert r["veh_hours_idling"] == pytest.approx(16.67)
    assert r["fuel_l"] == 15.0
    assert r["co2_kg"] == pytest.approx(34.7)  # 15 * 2.31 = 34.65
    b = e.idling_emissions(500, 120, "diesel_bus")  # 16.67 h * 3.0 = 50 L
    assert b["fuel_l"] == 50.0
    assert b["co2_kg"] == 134.0  # 50 * 2.68 diesel


def test_ev_vs_ice_exact():
    r = e.ev_vs_ice(100)
    assert r["ice_fuel_l"] == 8.0
    assert r["ice_co2_kg_tailpipe"] == pytest.approx(18.5)  # 8*2.31=18.48
    assert r["ev_kwh"] == 18.0
    assert r["ev_co2_kg_grid"] == pytest.approx(9.9)        # 18*0.55
    assert r["saving_pct"] == pytest.approx(46.4)
    assert r["breakeven_grid_kg_per_kwh"] == pytest.approx(1.03)


def test_bus_vs_car_exact():
    r = e.bus_vs_car_per_passenger_km()
    # car 165/1.5 = 110; bus at 40 km/h: 960/25 = 38.4
    assert r["car_g_per_passenger_km"] == 110.0
    assert r["bus_g_per_passenger_km"] == pytest.approx(38.4)
    assert r["breakeven_bus_occupancy"] == pytest.approx(8.7)  # 960/110
    assert r["lower"] == "bus"
    empty = e.bus_vs_car_per_passenger_km(bus_occupancy=5)
    assert empty["bus_g_per_passenger_km"] == 192.0
    assert empty["lower"] == "car"  # near-empty bus loses: occupancy matters


def test_eco_driving_exact():
    r = e.eco_driving_saving(10000, fuel_price_sar_per_l=2.0)
    assert r["baseline_fuel_l"] == 800.0
    assert r["fuel_saved_l"] == 80.0
    assert r["co2_saved_kg"] == pytest.approx(184.8)  # 80*2.31
    assert r["money_saved_sar"] == 160.0
    assert e.eco_driving_saving(10000)["money_saved_sar"] is None


def test_congestion_exact():
    r = e.congestion_extra_fuel(1000, 10)  # 1000*(10/60)*0.9*1.4 = 210 L
    assert r["vehicles_delayed"] == 1000
    assert r["extra_fuel_l"] == 210.0
    assert r["extra_co2_kg"] == pytest.approx(485.1)  # 210*2.31
    assert r["extra_fuel_l_per_vehicle"] == pytest.approx(0.21)


def test_dust_exact_and_bands():
    sandy = e.dust_pm_resuspension_screen(1000, 50, "paved_sandy")
    assert sandy["pm10_g_per_veh_km"] == 1.0
    assert sandy["pm10_kg_per_km_day"] == 1.0
    assert sandy["band"] == "moderate"
    unpaved = e.dust_pm_resuspension_screen(1000, 50, "unpaved")
    assert unpaved["pm10_kg_per_km_day"] == 10.0
    assert unpaved["band"] == "high"
    clean = e.dust_pm_resuspension_screen(100, 50, "paved_clean")
    assert clean["pm10_kg_per_km_day"] == pytest.approx(0.01)
    assert clean["band"] == "low"
    # speed factor (100/50)^1.5 = 2.83
    fast = e.dust_pm_resuspension_screen(1000, 100, "paved_sandy")
    assert fast["pm10_g_per_veh_km"] == pytest.approx(2.83)


# --- U-curve shape / monotonicity ---
def test_u_curve_shape():
    speeds = [5, 10, 15, 20, 30, 40, 50, 60]
    vals = [e.co2_per_km(v) for v in speeds]
    assert vals == sorted(vals, reverse=True)          # falling to optimum
    speeds_hi = [70, 80, 90, 100, 120, 140, 160]
    vals_hi = [e.co2_per_km(v) for v in speeds_hi]
    assert vals_hi == sorted(vals_hi)                  # rising after it
    # global minimum over a fine grid sits near the analytic optimum
    grid = range(5, 201)
    best = min(grid, key=e.co2_per_km)
    assert abs(best - e.optimal_speed_kmh()) <= 5
    # crawling and very fast both much worse than cruising
    assert e.co2_per_km(10) > 2 * e.co2_per_km(63)
    assert e.co2_per_km(160) > e.co2_per_km(90) > e.co2_per_km(63)


def test_u_curve_shape_all_vehicles():
    for veh in e.VEHICLE_CO2_SCALE:
        assert e.co2_per_km(20, veh) > e.co2_per_km(63, veh)
        assert e.co2_per_km(140, veh) > e.co2_per_km(63, veh)


def test_monotonicity():
    assert (e.idling_emissions(2000, 60)["co2_kg"]
            > e.idling_emissions(1000, 60)["co2_kg"])
    assert (e.idling_emissions(1000, 120)["fuel_l"]
            > e.idling_emissions(1000, 60)["fuel_l"])
    assert (e.congestion_extra_fuel(1000, 20)["extra_fuel_l"]
            > e.congestion_extra_fuel(1000, 10)["extra_fuel_l"]
            > e.congestion_extra_fuel(1000, 0)["extra_fuel_l"] == 0)
    assert (e.dust_pm_resuspension_screen(5000)["pm10_kg_per_km_day"]
            > e.dust_pm_resuspension_screen(1000)["pm10_kg_per_km_day"])
    assert (e.dust_pm_resuspension_screen(1000, 90)["pm10_g_per_veh_km"]
            > e.dust_pm_resuspension_screen(1000, 30)["pm10_g_per_veh_km"])
    # surface ordering at identical traffic
    assert (e.dust_pm_resuspension_screen(1000, 50, "unpaved")
            ["pm10_kg_per_km_day"]
            > e.dust_pm_resuspension_screen(1000, 50, "paved_sandy")
            ["pm10_kg_per_km_day"]
            > e.dust_pm_resuspension_screen(1000, 50, "paved_clean")
            ["pm10_kg_per_km_day"])
    # cleaner grid -> bigger EV saving; dirtier grid can erase it
    assert (e.ev_vs_ice(1000, grid_kg_co2_per_kwh=0.1)["saving_pct"]
            > e.ev_vs_ice(1000, grid_kg_co2_per_kwh=0.55)["saving_pct"]
            > e.ev_vs_ice(1000, grid_kg_co2_per_kwh=1.2)["saving_pct"])
    assert e.ev_vs_ice(1000, grid_kg_co2_per_kwh=1.2)["saving_kg"] < 0
    # fuller bus / fuller car both cut per-passenger emissions
    assert (e.bus_vs_car_per_passenger_km(bus_occupancy=40)
            ["bus_g_per_passenger_km"]
            < e.bus_vs_car_per_passenger_km(bus_occupancy=10)
            ["bus_g_per_passenger_km"])
    assert (e.bus_vs_car_per_passenger_km(car_occupancy=4)
            ["car_g_per_passenger_km"]
            < e.bus_vs_car_per_passenger_km(car_occupancy=1)
            ["car_g_per_passenger_km"])


# --- identities / consistency ---
def test_breakeven_grid_identity():
    # At the breakeven grid factor the EV saving is ~zero.
    be = e.ev_vs_ice(100)["breakeven_grid_kg_per_kwh"]
    r = e.ev_vs_ice(10000, grid_kg_co2_per_kwh=be)
    assert abs(r["saving_pct"]) < 1.0
    # breakeven is distance-independent
    assert (e.ev_vs_ice(1)["breakeven_grid_kg_per_kwh"]
            == e.ev_vs_ice(99999)["breakeven_grid_kg_per_kwh"])


def test_breakeven_bus_occupancy_identity():
    be = e.bus_vs_car_per_passenger_km()["breakeven_bus_occupancy"]
    r = e.bus_vs_car_per_passenger_km(bus_occupancy=be)
    assert r["bus_g_per_passenger_km"] == pytest.approx(
        r["car_g_per_passenger_km"], abs=2.0)


def test_congestion_stop_go_1_equals_idling():
    # stop_go_factor=1.0 must reproduce pure idling for the same delay.
    cong = e.congestion_extra_fuel(1000, 1, stop_go_factor=1.0)  # 1 min
    idle = e.idling_emissions(1000, 60)
    assert cong["extra_fuel_l"] == idle["fuel_l"]
    assert cong["extra_co2_kg"] == idle["co2_kg"]


def test_linear_scaling():
    a = e.ev_vs_ice(1000)
    b = e.ev_vs_ice(2000)
    assert b["ice_co2_kg_tailpipe"] == pytest.approx(
        2 * a["ice_co2_kg_tailpipe"], abs=0.2)
    assert b["saving_pct"] == a["saving_pct"]
    assert (e.eco_driving_saving(20000)["fuel_saved_l"]
            == 2 * e.eco_driving_saving(10000)["fuel_saved_l"])
    assert (e.congestion_extra_fuel(1000, 10, hours=3)["extra_fuel_l"]
            == 3 * e.congestion_extra_fuel(1000, 10)["extra_fuel_l"])
    # fuel -> CO2 factor consistency across functions
    r = e.eco_driving_saving(10000, fuel="diesel")
    assert r["co2_saved_kg"] == pytest.approx(
        r["fuel_saved_l"] * e.FUEL_CO2_KG_PER_L["diesel"], abs=0.1)


# --- edge cases ---
def test_zero_edges():
    assert e.idling_emissions(0, 60)["co2_kg"] == 0
    assert e.idling_emissions(1000, 0)["fuel_l"] == 0
    assert e.congestion_extra_fuel(0, 30)["extra_fuel_l"] == 0
    assert e.ev_vs_ice(0)["saving_kg"] == 0
    assert e.ev_vs_ice(100, grid_kg_co2_per_kwh=0)["saving_pct"] == 100.0
    assert e.eco_driving_saving(10000, saving_fraction=0)["fuel_saved_l"] == 0
    assert e.dust_pm_resuspension_screen(0)["pm10_kg_per_km_day"] == 0
    assert e.dust_pm_resuspension_screen(0)["band"] == "low"


def test_errors():
    with pytest.raises(ValueError):
        e.co2_per_km(0)                      # standstill -> idling model
    with pytest.raises(ValueError):
        e.co2_per_km(-30)
    with pytest.raises(ValueError):
        e.co2_per_km(201)
    with pytest.raises(ValueError):
        e.co2_per_km(50, "rocket")
    with pytest.raises(ValueError):
        e.idling_emissions(-1, 60)
    with pytest.raises(ValueError):
        e.ev_vs_ice(100, fuel="hydrogen")
    with pytest.raises(ValueError):
        e.ev_vs_ice(100, grid_kg_co2_per_kwh=-0.1)
    with pytest.raises(ValueError):
        e.bus_vs_car_per_passenger_km(car_occupancy=0)
    with pytest.raises(ValueError):
        e.bus_vs_car_per_passenger_km(bus_occupancy=0)
    with pytest.raises(ValueError):
        e.eco_driving_saving(100, saving_fraction=0.9)
    with pytest.raises(ValueError):
        e.eco_driving_saving(100, saving_fraction=-0.1)
    with pytest.raises(ValueError):
        e.congestion_extra_fuel(100, -5)
    with pytest.raises(ValueError):
        e.dust_pm_resuspension_screen(100, 50, "gravel")
    with pytest.raises(ValueError):
        e.dust_pm_resuspension_screen(-100)
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            e.co2_per_km(bad)
        with pytest.raises(ValueError):
            e.idling_emissions(bad, 60)
    with pytest.raises(TypeError):
        e.co2_per_km("fast")
    with pytest.raises(TypeError):
        e.co2_per_km(True)


# --- seeded fuzz: invariants must hold for all plausible inputs ---
def test_fuzz_invariants():
    rng = random.Random(20261224)
    vehicles = list(e.VEHICLE_CO2_SCALE)
    surfaces = list(e.SURFACE_PM10_G_PER_VEH_KM)
    for _ in range(500):
        v = rng.uniform(1, 200)
        veh = rng.choice(vehicles)
        g = e.co2_per_km(v, veh)
        assert g > 0 and math.isfinite(g)
        # never below the curve minimum for that class (rounding slack 1)
        assert g >= e.co2_per_km(63, veh) - 1

        n, idle_s = rng.uniform(0, 5000), rng.uniform(0, 600)
        r = e.idling_emissions(n, idle_s, veh)
        assert r["fuel_l"] >= 0 and r["co2_kg"] >= 0
        assert r["co2_kg"] == pytest.approx(
            r["fuel_l"] * (2.68 if "diesel" in veh else 2.31), abs=0.3)

        d = rng.uniform(0, 50000)
        ev = e.ev_vs_ice(d, ice_l_per_100km=rng.uniform(4, 15),
                         ev_kwh_per_100km=rng.uniform(12, 30),
                         grid_kg_co2_per_kwh=rng.uniform(0, 1.2))
        assert ev["ice_co2_kg_tailpipe"] >= 0 and ev["ev_co2_kg_grid"] >= 0
        assert ev["saving_pct"] <= 100.0

        bus = e.bus_vs_car_per_passenger_km(
            car_occupancy=rng.uniform(1, 5),
            bus_occupancy=rng.uniform(1, 80))
        assert bus["car_g_per_passenger_km"] > 0
        assert bus["bus_g_per_passenger_km"] > 0
        assert bus["lower"] in ("bus", "car", "tie")

        cong = e.congestion_extra_fuel(rng.uniform(0, 4000),
                                       rng.uniform(0, 60),
                                       hours=rng.uniform(0, 12), vehicle=veh)
        assert cong["extra_fuel_l"] >= 0 and cong["extra_co2_kg"] >= 0

        dust = e.dust_pm_resuspension_screen(rng.uniform(0, 50000),
                                             rng.uniform(5, 120),
                                             rng.choice(surfaces))
        assert dust["pm10_kg_per_km_day"] >= 0
        assert dust["band"] in ("low", "moderate", "high")

        eco = e.eco_driving_saving(d, saving_fraction=rng.uniform(0, 0.5))
        assert 0 <= eco["fuel_saved_l"] <= eco["baseline_fuel_l"] + 0.1
