import math, random
from muroorkit import (signals, roundabout, warrants, transit, planning,
                      incidents, streets, curb, airport, validate)
random.seed(123)
def finite_nonneg(x): return math.isfinite(x) and x>=0
def test_fuzz_roundabout():
    for _ in range(500):
        r=roundabout.entry_delay(random.uniform(0,1500),random.uniform(0,2000))
        assert finite_nonneg(r["delay_s"]) and finite_nonneg(r["queue_95_veh"])
def test_fuzz_incidents():
    for _ in range(500):
        r=incidents.bottleneck_delay(random.uniform(0,4000),random.uniform(200,3000),
                                     random.uniform(0.1,5))
        assert finite_nonneg(r["max_queue_veh"]) and finite_nonneg(r["total_delay_veh_h"])
def test_fuzz_planning():
    for _ in range(200):
        n=random.randint(2,5)
        P=[random.uniform(10,1000) for _ in range(n)]
        A=[random.uniform(10,1000) for _ in range(n)]
        C=[[random.uniform(1,30) for _ in range(n)] for _ in range(n)]
        T=planning.gravity_distribution(P,A,C,beta=0.1)
        for i in range(n):
            assert abs(sum(T[i])-P[i])<1e-6
        s=planning.logit_mode_choice({f"m{i}":random.uniform(-3,3) for i in range(n)})
        assert abs(sum(s.values())-1)<0.01
def test_fuzz_streets_curb():
    for _ in range(300):
        assert streets.walk_catchment(800,random.uniform(20,55))["effective_radius_m"]<=800
        assert curb.scooter_heat_range(40,random.uniform(20,60))<=40
        assert airport.curb_demand(random.uniform(0,5000))["cars_per_h"]>=0
def test_speed_study_random():
    for _ in range(100):
        speeds=[random.gauss(80,10) for _ in range(50)]
        s=warrants.speed_study(speeds)
        assert s["p85"]>=s["median"]
