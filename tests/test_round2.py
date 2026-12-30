import pytest
from muroorkit.simulate import simulate_queue, gate_scenarios
def test_sim_deterministic():
    a=simulate_queue(600,servers=2,service_mean_s=6,seed=1)
    b=simulate_queue(600,servers=2,service_mean_s=6,seed=1)
    assert a==b
def test_sim_more_servers_less_wait():
    w=[simulate_queue(1500,servers=g,service_mean_s=6,duration_h=1,seed=3)["avg_wait_s"]
       for g in (2,3,5)]
    assert w[0]>w[1]>w[2]
def test_sim_utilization_exact():
    assert simulate_queue(600,servers=2,service_mean_s=6)["utilization"]==0.5
def test_sim_percentile_order():
    r=simulate_queue(900,servers=2,service_mean_s=6,seed=5)
    assert r["p50_wait_s"]<=r["p95_wait_s"]<=r["max_wait_s"]
def test_sim_vs_mm1_theory():
    # M/M/1 approx: lambda=80/h mu=100/h -> Wq=0.4h? rho/(mu-lambda)=.8/20=.04h=144s
    r=simulate_queue(80,servers=1,service_mean_s=36,duration_h=200,seed=9,service_cv=1.0)
    assert 90<r["avg_wait_s"]<220  # simulation near theory, wide band
def test_gate_scenarios_shape():
    rows=gate_scenarios(1200,max_gates=4)
    assert [r["gates"] for r in rows]==[1,2,3,4]
    assert rows[-1]["avg_wait_s"]<rows[0]["avg_wait_s"]
def test_examples_run():
    import subprocess,sys
    for ex in ("intersection_report.py","campus_gate_app.py","mosque_parking_app.py"):
        out=subprocess.run([sys.executable,f"examples/{ex}"],capture_output=True,text=True)
        assert out.returncode==0 and len(out.stdout)>50
