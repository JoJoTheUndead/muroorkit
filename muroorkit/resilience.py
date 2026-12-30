"""Network resilience: closure impact, redundancy, detour capacity."""
def redundancy(routes):
    """routes: list of capacities. N-1 capacity after worst closure."""
    total=sum(routes); worst=max(routes) if routes else 0
    return {"total_capacity":total,"n_minus_1_capacity":total-worst,
            "redundancy_ratio":round((total-worst)/total,3) if total else 0}
def closure_impact(demand, routes, closed_index=0):
    remaining=sum(c for i,c in enumerate(routes) if i!=closed_index)
    vc=demand/remaining if remaining else float("inf")
    return {"remaining_capacity":remaining,"vc_ratio":round(vc,2),
            "oversaturated":vc>1,
            "unserved_veh_h":max(0,demand-remaining)}
def recovery_time(backlog_veh, spare_capacity_veh_h):
    if spare_capacity_veh_h<=0: return None
    return round(backlog_veh/spare_capacity_veh_h,2)  # hours
