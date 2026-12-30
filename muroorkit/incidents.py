"""Incident / work-zone bottleneck delay (deterministic queueing)."""
def bottleneck_delay(demand_veh_h, reduced_capacity, duration_h, normal_capacity=None):
    """Queue grows while demand>reduced capacity, then dissipates."""
    if demand_veh_h<=reduced_capacity:
        return {"max_queue_veh":0,"total_delay_veh_h":0,"clearance_h":0}
    growth=demand_veh_h-reduced_capacity
    max_q=growth*duration_h
    normal=normal_capacity or demand_veh_h*1.2
    dissipation=max(normal-demand_veh_h,1)
    clear=max_q/dissipation
    total=0.5*max_q*duration_h+0.5*max_q*clear
    return {"max_queue_veh":round(max_q),"total_delay_veh_h":round(total,1),
            "clearance_h":round(clear,2),
            "avg_delay_min":round(60*total/(demand_veh_h*(duration_h+clear)),1)}
def workzone_capacity(lanes_open, lanes_total, base_per_lane=1900):
    """HCM-ish: capacity drops more than proportionally."""
    if lanes_open==0: return 0
    factor=0.85 if lanes_open<lanes_total else 1.0
    return round(lanes_open*base_per_lane*factor)
def lane_closure_plan(demand_veh_h, lanes_total, lanes_closed, hours):
    cap=workzone_capacity(lanes_total-lanes_closed,lanes_total)
    r=bottleneck_delay(demand_veh_h,cap,hours)
    r["workzone_capacity"]=cap
    r["advice"]="night work" if r["max_queue_veh"]>200 else "day work OK"
    return r
