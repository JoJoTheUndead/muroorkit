"""Discrete-event queue simulation (seeded, reproducible).
For gates, drive-thrus, border booths - when formulas hide the queue shape."""
import random, statistics
def simulate_queue(arrival_per_h, servers=1, service_mean_s=30,
                   duration_h=2, seed=42, service_cv=0.5):
    rng=random.Random(seed)
    lam=arrival_per_h/3600
    t=0.0; server_free=[0.0]*servers; waits=[]; queues=[]
    events=[]  # (time, delta)
    while t<duration_h*3600:
        t+=rng.expovariate(lam)
        if t>=duration_h*3600: break
        i=min(range(servers),key=lambda j:server_free[j])
        start=max(t,server_free[i])
        # lognormal-ish service via gamma
        k=1/service_cv**2
        svc=rng.gammavariate(k,service_mean_s/k)
        server_free[i]=start+svc
        waits.append(start-t)
        events.append((t,1)); events.append((start+svc,-1))
    events.sort()
    cur=mx=0
    for _,d in events:
        cur+=d; mx=max(mx,cur)
    waits_sorted=sorted(waits)
    def pct(p): return round(waits_sorted[min(len(waits_sorted)-1,int(p*len(waits_sorted)))],1) if waits else 0
    return {"vehicles":len(waits),
            "avg_wait_s":round(statistics.mean(waits),1) if waits else 0,
            "p50_wait_s":pct(0.5),"p95_wait_s":pct(0.95),
            "max_wait_s":round(max(waits),1) if waits else 0,
            "max_in_system":mx,
            "utilization":round(arrival_per_h*service_mean_s/3600/servers,3)}
def gate_scenarios(vehicles_per_h, service_s=6, max_gates=6, seed=42):
    rows=[]
    for g in range(1,max_gates+1):
        r=simulate_queue(vehicles_per_h,servers=g,service_mean_s=service_s,
                         duration_h=1,seed=seed)
        r["gates"]=g; rows.append(r)
    return rows
