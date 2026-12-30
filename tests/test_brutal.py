import random, math, pytest
from muroorkit import flow, uturn, mosque, hajj, pedestrian, school
from muroorkit import environment as env, counts, safety, demand, desert
random.seed(42)

def test_fuzz_no_crashes_no_nan():
    for _ in range(2000):
        main,left=random.uniform(0,5000),random.uniform(0,1500)
        r=uturn.compare(main,left)
        for v in r.values():
            if isinstance(v,dict):
                assert math.isfinite(v["delay_s"]) and v["delay_s"]>=0
                assert v["los"] in "ABCDEF"
        m=mosque.friday_peak(random.randint(10,20000))
        assert m["cars"]>=0 and m["arrival_rate_veh_h"]>=m["cars"]
        g=demand.gate_bottleneck(random.randint(0,10000),random.randint(1,10))
        assert g["queue_at_end"]>=0 and g["vc_ratio"]>=0

def test_fuzz_phf_always_valid():
    for _ in range(1000):
        c=[random.randint(0,500) for _ in range(4)]
        if sum(c)==0 or max(c)==0: continue
        r=counts.summarize_15min(c)
        assert 0.25<=r["phf"]<=1.0

def test_fuzz_webster_green_sums():
    for _ in range(500):
        ratios=[random.uniform(0.05,0.4) for _ in range(random.randint(2,4))]
        if sum(ratios)>=0.95: continue
        L=random.uniform(4,16)
        c=flow.webster_cycle(L,ratios)
        greens=flow.green_split(c,L,ratios)
        assert sum(greens)==pytest.approx(c-L)
        assert all(g>0 for g in greens)
        # bigger flow ratio gets bigger green
        assert greens[ratios.index(max(ratios))]==max(greens)

def test_fuzz_queue_explodes_near_capacity():
    waits=[flow.queue_mm1(a,100)["avg_wait_min"] for a in (50,80,90,95,99)]
    assert waits==sorted(waits) and waits[-1]>10*waits[0]

def test_literature_hail_roundabout_collapses():
    # Ha'il study: roundabout LOS F at high volume, U-turn stays good
    r=uturn.compare(3200,800)
    assert r["roundabout"]["los"] in "EF"
    assert r["median_uturn"]["delay_s"]<r["roundabout"]["delay_s"]

def test_extreme_inputs():
    assert mosque.friday_peak(0)["cars"]==0
    assert hajj.clearance_time(0,10)==0
    assert demand.stadium_exit(0)["cars"]==0
    assert env.sandstorm_safe_speed(10)<30
    assert pedestrian.footbridge_usage(0,25,True)<=95
    assert flow.los_signalized(10000)=='F'

def test_scaling_linearity():
    a=mosque.friday_peak(1000)["cars"]; b=mosque.friday_peak(2000)["cars"]
    assert b==pytest.approx(2*a,abs=2)
    assert hajj.bottleneck_capacity(10)==2*hajj.bottleneck_capacity(5)

def test_inverse_consistency():
    # density(flow) round-trip
    assert flow.density(flow.flow_rate(25,60),60)==25
    # capacity: full green = saturation
    assert flow.capacity(1900,90,90)==1900
    assert flow.capacity(1900,0,90)==0

def test_every_module_importable_and_versioned():
    import muroorkit
    assert muroorkit.__version__=="0.3.0"
    for name in muroorkit.__all__[:-1]:
        assert hasattr(muroorkit,name)
