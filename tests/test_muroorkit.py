import pytest
from muroorkit import flow, uturn, mosque, hajj, pedestrian, school
from muroorkit import environment as env, counts, safety, demand, desert

def test_flow(): assert flow.flow_rate(20,60)==1200
def test_phf(): assert flow.peak_hour_factor(1000,300)==pytest.approx(0.833,abs=0.01)
def test_los(): assert flow.los_signalized(15)=='B' and flow.los_signalized(90)=='F'
def test_webster():
    c=flow.webster_cycle(8,[0.35,0.25]); assert 40<c<70
    assert sum(flow.green_split(c,8,[0.35,0.25]))==pytest.approx(c-8)
def test_queue():
    q=flow.queue_mm1(80,100); assert q["utilization"]==0.8
def test_uturn_compare():
    r=uturn.compare(2400,400); assert r["recommended"] in r
    assert uturn.recommended_offset(80)>uturn.recommended_offset(40)
def test_mosque():
    r=mosque.friday_peak(1000); assert r["cars"]>300
    assert mosque.parking_shortfall(1000,100)["shortfall"]>0
def test_hajj():
    assert hajj.pedestrian_los(10)=='A'
    assert hajj.clearance_time(6000,10)==10
    assert hajj.bus_fleet(10000)["buses_needed"]>0
def test_pedestrian():
    assert pedestrian.crossing_time(24,temp_c=45)>pedestrian.crossing_time(24,temp_c=25)
    assert pedestrian.footbridge_usage(20,30,True)>pedestrian.footbridge_usage(100,45,False)
def test_school():
    assert school.dropoff_queue(1000)["cars"]>0
    assert school.mode_split_effect(1000,0.4)["cars_removed"]>0
def test_env():
    assert env.wadi_closure_risk(50,10,5)["risk"]=="close road"
    assert 20<env.sandstorm_safe_speed(100)<80
    assert env.tire_blowout_risk(65,140,6)["risk"]=="high"
    assert "fence" in env.camel_crossing_spacing(100,20000)["recommendation"]
def test_counts():
    r=counts.summarize_15min([200,300,280,220]); assert r["hourly_volume"]==1000
    assert counts.design_hour_volume(20000)["dhv_total"]==2000
def test_safety():
    assert safety.camera_effect(95,80,100,70)["crash_change_pct"]==-30
    assert safety.tafheet_risk(4,800,False)["risk"]=="high"
    assert safety.wrong_way_risk(20,False,False)["risk"]=="high"
    assert safety.hump_spacing(30)["spacing_m"]>50
    assert safety.emergency_corridor_delay(10,10,True)["saved_by_preemption_min"]>0
def test_demand():
    assert demand.wedding_peak(500)["cars"]>100
    assert demand.drivethru_queue(30)["stable"] is False
    assert demand.gate_bottleneck(2000,2)["vc_ratio"]>1
    assert demand.stadium_exit(30000)["clearance_min"]>0
    assert demand.border_queue(500,10)["stable"] is False
    assert demand.ev_charging_wait(6,4)["stable"] is True
    assert demand.parking_cruising(100,6)["wasted_km_per_h"]>0
def test_desert():
    assert desert.passing_sight_distance(100)>400
    assert desert.overtaking_risk(8000,30,120)["risk"]=="high"
