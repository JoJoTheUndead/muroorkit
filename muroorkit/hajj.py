"""Hajj/Umrah crowd and bus movement helpers."""
def pedestrian_los(flow_ped_min_m):
    for lim,g in [(16,'A'),(23,'B'),(33,'C'),(49,'D'),(75,'E')]:
        if flow_ped_min_m<=lim: return g
    return 'F'
def bottleneck_capacity(width_m, unit_flow=75):
    """ped/min through a bottleneck (Fruin max ~75 ped/min/m)."""
    return width_m*unit_flow
def clearance_time(people, width_m, unit_flow=60):
    return people/bottleneck_capacity(width_m,unit_flow)  # minutes
def bus_fleet(pilgrims, bus_capacity=50, cycle_min=90, window_min=360):
    trips_per_bus=window_min/cycle_min
    return {"buses_needed":round(pilgrims/bus_capacity/trips_per_bus+0.5),
            "trips_total":round(pilgrims/bus_capacity+0.5)}
def convoy_headway(buses, window_min):
    return window_min*60/buses  # seconds between buses

def fruin_speed(density_ped_m2, free_speed=1.34):
    """Weidmann speed-density (Fruin-consistent): jam density 5.4 ped/m2."""
    import math
    if density_ped_m2<=0: return free_speed
    if density_ped_m2>=5.4: return 0.0
    return round(free_speed*(1-math.exp(-1.913*(1/density_ped_m2-1/5.4))),3)
def fruin_flow(density_ped_m2):
    """Unit flow ped/min/m = density*speed*60; peaks near density 1.8."""
    return round(density_ped_m2*fruin_speed(density_ped_m2)*60,1)
def counterflow_capacity(width_m, opposing_share=0.3):
    """Bidirectional flow loses capacity vs one-way (preliminary factor)."""
    factor=1-0.6*opposing_share*(1-opposing_share)*4/1.0*0.25
    return round(bottleneck_capacity(width_m)*max(0.5,factor))
def density_los(density_ped_m2):
    for lim,g in [(0.3,'A'),(0.45,'B'),(0.7,'C'),(1.1,'D'),(2.0,'E')]:
        if density_ped_m2<=lim: return g
    return 'F'
