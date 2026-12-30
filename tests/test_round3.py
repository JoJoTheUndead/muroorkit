import math, pytest
from muroorkit import planning, incidents, streets
def test_gravity_conserves_productions():
    T=planning.gravity_distribution([100,200],[300,100],[[1,5],[4,1]])
    assert sum(T[0])==pytest.approx(100) and sum(T[1])==pytest.approx(200)
    assert T[0][0]>T[0][1]  # nearer+bigger attraction wins
def test_logit_sums_to_one():
    s=planning.logit_mode_choice({"car":0,"bus":-1,"walk":-2})
    assert sum(s.values())==pytest.approx(1,abs=0.001)
    assert s["car"]>s["bus"]>s["walk"]
    assert planning.logit_mode_choice({"a":1,"b":1})["a"]==0.5
def test_induced():
    assert planning.induced_demand(10)["vkt_increase_pct"]==6.0
def test_bottleneck_exact():
    r=incidents.bottleneck_delay(2000,1000,1,normal_capacity=3000)
    assert r["max_queue_veh"]==1000 and r["clearance_h"]==1.0
    assert r["total_delay_veh_h"]==1000  # two triangles 500+500
def test_bottleneck_no_queue():
    assert incidents.bottleneck_delay(800,1000,2)["max_queue_veh"]==0
def test_workzone():
    assert incidents.workzone_capacity(3,3)==5700
    assert incidents.workzone_capacity(2,3)<3800
    assert incidents.lane_closure_plan(4000,3,1,4)["advice"]=="night work"
def test_road_diet():
    assert streets.road_diet(4,3,15000)["feasible"] is True
    assert streets.road_diet(4,3,30000)["feasible"] is False
def test_walk_heat():
    hot=streets.walk_catchment(800,46); mild=streets.walk_catchment(800,25)
    assert hot["effective_radius_m"]<mild["effective_radius_m"]==800
    shaded=streets.walk_catchment(800,46,shaded_share=1.0)
    assert shaded["effective_radius_m"]==800
def test_shared_parking():
    demands=[{"office":100,"mosque":10},{"office":20,"mosque":90}]
    r=streets.shared_parking(demands)
    assert r["shared_needed"]==110 and r["separate_needed"]==190 and r["saving"]==80
def test_pricing_aquaplane():
    assert streets.parking_pricing(1000,100)["new_demand"]==700
    assert streets.aquaplaning_risk(10,110,1)["risk"]=="high"
    assert streets.aquaplaning_risk(1,60,6)["risk"]=="low"
