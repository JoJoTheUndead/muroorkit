"""Signal delay models (HCM-style uniform + incremental delay).
Textbook formulas; preliminary estimates."""
import math
def uniform_delay(cycle_s, green_ratio, vc_ratio):
    """d1 = 0.5*C*(1-g/C)^2 / (1-min(1,X)*g/C)"""
    x=min(1.0,vc_ratio); green_ratio=min(0.95,max(0.0,green_ratio))
    return 0.5*cycle_s*(1-green_ratio)**2/(1-x*green_ratio)
def incremental_delay(capacity, vc_ratio, T=0.25, k=0.5, I=1.0):
    """HCM d2. capacity veh/h, T analysis period h."""
    x=vc_ratio
    return 900*T*((x-1)+math.sqrt((x-1)**2+8*k*I*x/(capacity*T)))
def total_delay(cycle_s, green_s, volume, saturation=1900, lanes=1):
    green_s=min(green_s,cycle_s)
    cap=saturation*lanes*green_s/cycle_s
    x=volume/cap if cap else float('inf')
    d=uniform_delay(cycle_s,green_s/cycle_s,x)+incremental_delay(cap,x)
    from .flow import los_signalized
    return {"capacity":round(cap),"vc_ratio":round(x,3),
            "delay_s":round(d,1),"los":los_signalized(d)}
def pedestrian_green(crossing_width_m, walk_speed=1.2, walk_interval=7):
    """MUTCD-style: WALK + flashing DON'T WALK clearance."""
    return {"walk_s":walk_interval,
            "clearance_s":round(crossing_width_m/walk_speed,1),
            "total_s":round(walk_interval+crossing_width_m/walk_speed,1)}
def yellow_interval(speed_kmh, reaction=1.0, decel=3.0, grade=0.0):
    v=speed_kmh/3.6
    return round(reaction+v/(2*(decel+9.81*grade)),1)
def all_red_interval(width_m, vehicle_length=6, speed_kmh=60):
    return round((width_m+vehicle_length)/(speed_kmh/3.6),1)
def optimize_cycle(lost_time_s, flow_ratios, min_cycle=40, max_cycle=180):
    """Webster optimum clipped to practical bounds."""
    from .flow import webster_cycle
    c=webster_cycle(lost_time_s,flow_ratios)
    return {"webster_s":round(c,1),"recommended_s":round(max(min_cycle,min(max_cycle,c)))}
