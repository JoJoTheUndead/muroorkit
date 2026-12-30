from muroorkit import access
def test_jobs(): assert access.jobs_within([10,50,30],[100,200,300])==400
def test_coverage(): assert access.coverage([100,300],{1})["coverage_pct"]==75
def test_equity():
    r=access.equity_gap({"a":100,"b":50}); assert r["ratio"]==0.5 and r["worst_group"]=="b"
