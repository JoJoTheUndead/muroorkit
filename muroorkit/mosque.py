"""Mosque Friday / prayer-time peak traffic and parking.
No ITE rate exists for mosques; transparent assumption-based model."""
def friday_peak(capacity_worshippers, car_share=0.75, occupancy=2.2,
                arrival_window_min=30):
    cars=capacity_worshippers*car_share/occupancy
    return {"cars":round(cars),"parking_spaces_needed":round(cars),
            "arrival_rate_veh_h":round(cars/(arrival_window_min/60)),
            "departure_rate_veh_h":round(cars/0.25)}
def parking_shortfall(capacity_worshippers, provided_spaces, **kw):
    need=friday_peak(capacity_worshippers,**kw)["parking_spaces_needed"]
    return {"needed":need,"provided":provided_spaces,
            "shortfall":max(0,need-provided_spaces),
            "spillover_street_spaces":max(0,need-provided_spaces)}
def prayer_pulse(capacity_worshippers, prayers=5, daily_share=0.35, **kw):
    peak=friday_peak(capacity_worshippers,**kw)
    return {"daily_prayer_cars_each":round(peak["cars"]*daily_share),
            "pulses_per_day":prayers}
def ramadan_iftar_peak(capacity_worshippers, sunset_window_min=20, **kw):
    r=friday_peak(capacity_worshippers,arrival_window_min=sunset_window_min,**kw)
    r["note"]="Iftar surge: arrivals compressed before Maghrib"
    return r

def turnover_parking(capacity_worshippers, provided_spaces, turnover=1.0, **kw):
    """Effective supply with turnover (cars reusing spaces across prayers)."""
    need=friday_peak(capacity_worshippers,**kw)["parking_spaces_needed"]
    eff=round(provided_spaces*turnover)
    return {"needed":need,"effective_supply":eff,"shortfall":max(0,need-eff)}
def shared_with_retail(mosque_spaces, retail_spaces, retail_friday_factor=0.6):
    """Shared parking: retail demand dips/overlaps at Friday prayer (assumption)."""
    shared=round(mosque_spaces+retail_spaces*retail_friday_factor)
    return {"shared_demand":shared,"separate_demand":mosque_spaces+retail_spaces,
            "saving":mosque_spaces+retail_spaces-shared}
def ped_crossing_surge(capacity_worshippers, crossing_width_m=4, window_min=10):
    """Pedestrians leaving after prayer crossing the street (ped/min/m)."""
    from .hajj import pedestrian_los
    flow=capacity_worshippers/window_min/crossing_width_m
    return {"flow_ped_min_m":round(flow,1),"los":pedestrian_los(flow),
            "clearance_min":round(capacity_worshippers/(crossing_width_m*60),1)}
