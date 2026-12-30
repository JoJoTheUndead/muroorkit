"""Saher cameras, tafheet hotspots, wrong-way, humps, delivery riders."""
def camera_effect(speed_before, speed_after, crashes_before, crashes_after):
    return {"speed_reduction_kmh":speed_before-speed_after,
            "crash_change_pct":round(100*(crashes_after-crashes_before)/crashes_before,1)
            if crashes_before else None}
def tafheet_risk(lanes, straight_length_m, lighting, near_school=False):
    score=lanes*10+straight_length_m/50+(0 if lighting else 20)+(15 if near_school else 0)
    return {"score":round(score),"risk":"high" if score>70 else "moderate" if score>40 else "low",
            "countermeasures":["rumble strips","speed humps","camera","median barrier"]}
def wrong_way_risk(ramp_angle_deg, signage, lighting):
    score=max(0,60-ramp_angle_deg)+(0 if signage else 25)+(0 if lighting else 15)
    return {"score":round(score),"risk":"high" if score>60 else "moderate" if score>35 else "low"}
def hump_spacing(target_speed_kmh):
    return {"spacing_m":round(40+target_speed_kmh*1.2),
            "emergency_delay_s_per_hump":6}
def delivery_rider_exposure(riders_per_h, lanes, speed_kmh):
    idx=riders_per_h*lanes*speed_kmh/1000
    return {"exposure_index":round(idx,1),
            "risk":"high" if idx>80 else "moderate" if idx>40 else "low"}
def emergency_corridor_delay(distance_km, signals, preemption=False):
    base=distance_km/50*60  # min at 50 km/h
    signal_delay=signals*(4 if preemption else 18)/60
    return {"travel_min":round(base+signal_delay,1),
            "saved_by_preemption_min":round(signals*14/60,1) if preemption else 0}
