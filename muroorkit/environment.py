"""Wadi flood, sandstorm, heat tire risk, camel crossings."""
def wadi_closure_risk(rainfall_mm_h, catchment_km2, channel_capacity_m3s):
    runoff=0.6*rainfall_mm_h*catchment_km2/3.6  # rational method approx
    return {"runoff_m3s":round(runoff,1),
            "risk":"close road" if runoff>channel_capacity_m3s else
                   "watch" if runoff>0.7*channel_capacity_m3s else "low"}
def sandstorm_safe_speed(visibility_m, reaction_s=2.5, friction=0.35):
    """Speed (km/h) whose stopping distance fits visibility."""
    import math
    # d = v*t + v^2/(2*g*f)
    a=1/(2*9.81*friction); b=reaction_s; c=-visibility_m
    v=(-b+math.sqrt(b*b-4*a*c))/(2*a)
    return round(v*3.6)
def tire_blowout_risk(pavement_temp_c, speed_kmh, tire_age_years):
    score=(pavement_temp_c-40)*1.5+(speed_kmh-100)*0.6+tire_age_years*8
    return {"score":round(score),
            "risk":"high" if score>60 else "moderate" if score>30 else "low"}
def camel_crossing_spacing(herd_crossings_per_year, aadt, fencing=False):
    exposure=herd_crossings_per_year*aadt/1000
    return {"exposure_index":round(exposure,1),
            "recommendation":"fence + crossings every 5 km" if fencing or exposure>50
                             else "warning signs + reflectors"}
