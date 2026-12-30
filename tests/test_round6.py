import pytest
from muroorkit import curb, airport
def test_curb_exact():
    r=curb.curb_capacity(60,6,6); assert r=={"spaces":10,"vehicles_per_h":60}
def test_loading_bays():
    assert curb.loading_bays_needed(60,8)==10  # 60*8/60/0.85=9.4->10
    assert curb.loading_bays_needed(0)==0
def test_scooter_heat():
    assert curb.scooter_heat_range(40,35)==40
    assert curb.scooter_heat_range(40,50)<40
    assert curb.scooter_heat_range(40,100)>=20
def test_feeder():
    r=curb.feeder_bus_plan(850)
    assert r["headway_min"]==pytest.approx(3.0,abs=0.2)
    assert r["with_spares"]>=r["in_service"]
def test_last_mile():
    assert curb.last_mile_cost(10,20)==50.0
    assert curb.delivery_window_peak(1000)==300
def test_airport():
    r=airport.curb_demand(1800,car_share=0.5,occupancy=1.8)
    assert r["cars_per_h"]==500 and r["curb_length_m"]>100
    assert airport.parking_duration_mix(50,50)["avg_stay_h"]==37.0
