from muroorkit import resilience
def test_redundancy():
    r=resilience.redundancy([1000,1000,1000])
    assert r["n_minus_1_capacity"]==2000
def test_closure():
    r=resilience.closure_impact(2500,[1000,1000,1000],0)
    assert r["oversaturated"] and r["unserved_veh_h"]==500
def test_recovery():
    assert resilience.recovery_time(1000,500)==2
    assert resilience.recovery_time(1000,0) is None
