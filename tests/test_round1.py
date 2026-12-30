import math, random, pytest
from muroorkit import signals, roundabout, warrants, transit
random.seed(7)
def test_uniform_delay_exact():
    # C=90,g/C=.5,X=0 -> .5*90*.25=11.25
    assert signals.uniform_delay(90,0.5,0)==pytest.approx(11.25)
def test_delay_grows_with_vc():
    ds=[signals.total_delay(90,40,v)["delay_s"] for v in (200,500,800,1000)]
    assert ds==sorted(ds)
def test_oversaturated_delay_explodes():
    assert signals.total_delay(90,30,1200)["delay_s"]>80
def test_yellow_interval():
    assert 3<signals.yellow_interval(60)<5
    assert signals.yellow_interval(80)>signals.yellow_interval(40)
    assert signals.yellow_interval(60,grade=0.05)<signals.yellow_interval(60,grade=-0.05)
def test_ped_green():
    r=signals.pedestrian_green(24); assert r["clearance_s"]==20 and r["total_s"]==27
def test_cycle_clip():
    assert signals.optimize_cycle(8,[0.1,0.1])["recommended_s"]==40
def test_roundabout_capacity_decays():
    caps=[roundabout.entry_capacity(v) for v in (0,500,1000,1500)]
    assert caps==sorted(caps,reverse=True) and caps[0]==1130
def test_roundabout_delay_monotonic():
    ds=[roundabout.entry_delay(400,c)["delay_s"] for c in (200,600,1000)]
    assert ds==sorted(ds)
def test_gap_capacity():
    assert roundabout.critical_gap_capacity(0)==900
    assert roundabout.critical_gap_capacity(1000)<roundabout.critical_gap_capacity(200)
def test_warrant():
    assert warrants.warrant1(800,300)["warrant_met"] is True
    assert warrants.warrant1(300,300)["warrant_met"] is False
def test_p85():
    assert warrants.percentile_speed(list(range(1,101)),85)==pytest.approx(85.15,abs=0.1)
    s=warrants.speed_study([50,60,70]); assert s["mean"]==60 and s["median"]==60
def test_crash_rate():
    assert warrants.crash_rate(10,10000)==pytest.approx(2.74,abs=0.01)
    assert warrants.severity_index(1,2,3)==19
def test_transit_exact():
    assert transit.bus_capacity(10,80,1.0)==800
    assert transit.headway_for_demand(680)["headway_min"]==pytest.approx(6.0,abs=0.1)
    assert transit.fleet_size(60,10)["in_service"]==6
    assert transit.dwell_time(20,10)==25
def test_truck():
    assert transit.truck_pce_grade(0,0.5)==1.5
    assert transit.truck_pce_grade(6,0.5)==4.0
    assert transit.heavy_vehicle_factor(0)==1.0
    assert transit.heavy_vehicle_factor(10,2.0)==pytest.approx(0.909,abs=0.001)
def test_fuzz_signals():
    for _ in range(500):
        r=signals.total_delay(random.uniform(40,180),random.uniform(10,80),
                              random.uniform(0,2000),lanes=random.randint(1,4))
        assert math.isfinite(r["delay_s"]) and r["delay_s"]>=0
