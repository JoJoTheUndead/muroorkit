"""Fundamental traffic flow helpers."""
def flow_rate(density_veh_km, speed_kmh): return density_veh_km*speed_kmh
def density(flow_veh_h, speed_kmh): return flow_veh_h/speed_kmh
def peak_hour_factor(hourly_volume, peak_15min):
    """PHF = V / (4*V15)."""
    return hourly_volume/(4*peak_15min)
def los_signalized(delay_s):
    """HCM signalized LOS by control delay (s/veh)."""
    for lim,grade in [(10,'A'),(20,'B'),(35,'C'),(55,'D'),(80,'E')]:
        if delay_s<=lim: return grade
    return 'F'
def webster_cycle(lost_time_s, flow_ratios):
    """Webster optimum cycle C=(1.5L+5)/(1-sum y)."""
    y=sum(flow_ratios)
    if y>=1: raise ValueError("oversaturated: sum of flow ratios >= 1")
    return (1.5*lost_time_s+5)/(1-y)
def green_split(cycle_s, lost_time_s, flow_ratios):
    y=sum(flow_ratios); avail=cycle_s-lost_time_s
    return [avail*(r/y) for r in flow_ratios]
def saturation_flow(lanes, ideal=1900, factors=()):
    s=ideal*lanes
    for f in factors: s*=f
    return s
def capacity(saturation, green_s, cycle_s): return saturation*green_s/cycle_s
def queue_mm1(arrival_per_h, service_per_h):
    """M/M/1 average queue and wait (hours)."""
    if arrival_per_h>=service_per_h: raise ValueError("unstable queue")
    rho=arrival_per_h/service_per_h
    return {"utilization":rho,"avg_queue":rho**2/(1-rho),
            "avg_wait_min":60*rho/(service_per_h-arrival_per_h)}
