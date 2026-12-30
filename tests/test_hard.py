import math, pytest
from muroorkit import flow, uturn, mosque, hajj, pedestrian, school
from muroorkit import environment as env, counts, safety, demand, desert

# --- exact known values ---
def test_webster_exact():
    # L=8, y=0.6 -> (12+5)/0.4 = 42.5
    assert flow.webster_cycle(8,[0.35,0.25])==pytest.approx(42.5)
def test_green_split_exact():
    g=flow.green_split(50,10,[0.3,0.1])
    assert g[0]==pytest.approx(30) and g[1]==pytest.approx(10)
def test_capacity_exact():
    assert flow.capacity(3600,30,90)==1200
def test_mm1_exact():
    q=flow.queue_mm1(50,100)  # rho=.5, Lq=.5, Wq=0.01h=0.6min
    assert q["avg_queue"]==pytest.approx(0.5)
    assert q["avg_wait_min"]==pytest.approx(0.6)
def test_phf_bounds():
    assert flow.peak_hour_factor(400,100)==1.0      # perfectly uniform
    assert flow.peak_hour_factor(100,100)==0.25     # all in one quarter
def test_los_boundaries():
    assert flow.los_signalized(10)=='A' and flow.los_signalized(10.1)=='B'
    assert flow.los_signalized(80)=='E' and flow.los_signalized(80.1)=='F'
    assert flow.los_signalized(0)=='A'
def test_mosque_exact():
    r=mosque.friday_peak(2200,car_share=1.0,occupancy=2.2)
    assert r["cars"]==1000
def test_hajj_exact():
    assert hajj.bottleneck_capacity(4)==300
    assert hajj.convoy_headway(60,60)==60
def test_sandstorm_physics():
    # stopping distance at returned speed must fit visibility
    for vis in (50,100,200,400):
        v=env.sandstorm_safe_speed(vis)/3.6
        d=v*2.5+v*v/(2*9.81*0.35)
        assert d<=vis+2
def test_gate_exact():
    r=demand.gate_bottleneck(1200,2,service_s=6)
    assert r["vc_ratio"]==1.0 and r["queue_at_end"]==0

# --- error / unstable cases ---
def test_webster_oversaturated():
    with pytest.raises(ValueError): flow.webster_cycle(8,[0.6,0.5])
def test_queue_unstable():
    with pytest.raises(ValueError): flow.queue_mm1(100,100)
    with pytest.raises(ValueError): flow.queue_mm1(120,100)
def test_unstable_queues_report_not_crash():
    assert demand.drivethru_queue(100)["stable"] is False
    assert demand.border_queue(1000,2)["booths_needed"]>2
    assert demand.ev_charging_wait(50,2)["chargers_needed"]>2
    assert school.dropoff_queue(5000,bays=1)["stable"] is False

# --- monotonicity (more demand = worse) ---
def test_monotonic():
    assert uturn.compare(3000,600)["roundabout"]["delay_s"] > \
           uturn.compare(1000,200)["roundabout"]["delay_s"]
    assert mosque.friday_peak(2000)["cars"] > mosque.friday_peak(1000)["cars"]
    assert pedestrian.heat_exposure(60,48)["exposure_index"] > \
           pedestrian.heat_exposure(60,35)["exposure_index"]
    assert env.tire_blowout_risk(65,140,6)["score"] > env.tire_blowout_risk(45,100,1)["score"]
    assert desert.passing_sight_distance(120) > desert.passing_sight_distance(60)
    assert demand.gate_bottleneck(3000,2)["queue_at_end"] > \
           demand.gate_bottleneck(1500,2)["queue_at_end"]

# --- consistency / invariants ---
def test_recommended_is_minimum():
    for main,left in [(500,100),(2400,400),(3500,900)]:
        r=uturn.compare(main,left)
        delays={k:v["delay_s"] for k,v in r.items() if isinstance(v,dict)}
        assert r["recommended"]==min(delays,key=delays.get)
def test_counts_phf_consistent():
    r=counts.summarize_15min([100,100,100,100])
    assert r["phf"]==1.0
def test_no_negative_outputs():
    assert mosque.parking_shortfall(100,10000)["shortfall"]==0
    assert pedestrian.footbridge_usage(10000,60)>=0
    assert demand.gate_bottleneck(10,5)["queue_at_end"]==0
def test_school_bays_needed_sufficient():
    r=school.dropoff_queue(3000,bays=2)
    if not r["stable"]:
        r2=school.dropoff_queue(3000,bays=r["bays_needed"])
        assert r2["stable"] is True
