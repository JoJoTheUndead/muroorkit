"""Differential tests vs textbook worked values + cross-checks."""
import math, pytest
from muroorkit import flow, signals, roundabout, planning, simulate, hajj

def test_webster_textbook():
    # Classic: L=10, Y=0.7 -> Co=(15+5)/0.3=66.7 s
    assert flow.webster_cycle(10,[0.4,0.3])==pytest.approx(66.7,abs=0.1)
def test_yellow_interval_textbook():
    # 60 km/h: 1.0 + 16.67/(2*3.0)=3.78 s (ITE kinematic)
    assert signals.yellow_interval(60)==pytest.approx(3.78,abs=0.05)
def test_ped_green_textbook():
    # 7 s walk + 24 m / 1.2 m/s = 27 s
    r=signals.pedestrian_green(24); assert r["walk_s"]+r["clearance_s"]==pytest.approx(27,abs=0.1)
def test_gap_acceptance_textbook():
    # HCM TWSC: vc=500, tc=6.5, tf=4.0 -> ~625 veh/h
    c=roundabout.critical_gap_capacity(500,6.5,4.0)
    expected=500*math.exp(-500*6.5/3600)/(1-math.exp(-500*4.0/3600))
    assert c==pytest.approx(expected,rel=0.02)
    assert 400<c<550
def test_logit_textbook():
    p=planning.logit_mode_choice({"car":0,"bus":0})
    assert p["car"]==pytest.approx(0.5)
    p=planning.logit_mode_choice({"car":1,"bus":0})
    assert p["car"]==pytest.approx(math.e/(math.e+1),abs=0.01)
def test_gravity_conservation():
    trips=planning.gravity_distribution([100,200],[150,150],
                                        [[1,2],[2,1]])
    # row sums = productions (singly constrained)
    assert sum(trips[0])==pytest.approx(100,abs=1)
    assert sum(trips[1])==pytest.approx(200,abs=1)
def test_sim_vs_mm1_theory():
    # arrival 60/h, service 30 s mean -> mu=120/h, rho=0.5, Wq theory 0.5 min
    r=simulate.simulate_queue(60,servers=1,service_mean_s=30,
                              duration_h=200,seed=7)
    theory=flow.queue_mm1(60,120)
    assert r["avg_wait_s"]/60==pytest.approx(theory["avg_wait_min"],rel=0.4)
def test_fruin_capacity_textbook():
    # Max unit flow ~ 82 ped/min/m near density 1.8 (Fruin LOS E boundary)
    assert 60<hajj.fruin_flow(1.8)<95
def test_uniform_delay_bounds():
    # g/C=0.5, C=90, x small -> d1 ~ 0.5*90*0.25/(1-0.5x)
    d=signals.uniform_delay(90,0.5,0.1)
    assert 10<d<14
