import pytest
from muroorkit import uturn, mosque, hajj, pedestrian
def test_weaving_capacity_monotonic():
    assert uturn.weaving_capacity(300,3)>uturn.weaving_capacity(100,3)
    assert uturn.weaving_capacity(300,4)>uturn.weaving_capacity(300,3)
    assert uturn.weaving_capacity(300,3,truck_pct=20)<uturn.weaving_capacity(300,3)
def test_storage():
    assert uturn.storage_length(10)==75
    assert uturn.storage_length(10,truck_pct=50)>75
def test_design_check():
    r=uturn.design_check(2400,400,150)
    assert r["offset_ok"] and "delay" in r
def test_mosque_deep():
    assert mosque.turnover_parking(1000,200,turnover=2)["effective_supply"]==400
    s=mosque.shared_with_retail(300,200); assert s["saving"]>0
    p=mosque.ped_crossing_surge(1000); assert p["los"] in "ABCDEF"
def test_fruin():
    assert hajj.fruin_speed(0)==1.34 and hajj.fruin_speed(5.4)==0
    # flow peaks mid-density, not at jam
    assert hajj.fruin_flow(1.8)>hajj.fruin_flow(4.5)
    assert hajj.counterflow_capacity(10,0.5)<hajj.bottleneck_capacity(10)
    assert hajj.density_los(0.2)=='A' and hajj.density_los(3)=='F'
def test_wbgt():
    assert pedestrian.wbgt(45,20)>pedestrian.wbgt(35,20)
    assert pedestrian.wbgt(40,80)>pedestrian.wbgt(40,10)
    assert pedestrian.heat_walk_limit(48,30)["max_walk_min"]<=12
    assert pedestrian.heat_walk_limit(25,30)["risk"]=="low"
