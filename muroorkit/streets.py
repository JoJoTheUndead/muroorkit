"""Road diet, walk catchment in heat, shared parking, parking pricing."""
def road_diet(lanes_before, lanes_after, aadt, per_lane_capacity=9000):
    """4-to-3 lane conversion screening (FHWA: caution above ~20k AADT)."""
    cap_after=lanes_after*per_lane_capacity
    return {"vc_after":round(aadt/cap_after,2),
            "feasible":aadt<=20000 and aadt/cap_after<=1.0,
            "note":"FHWA screening; detailed analysis above 20,000 AADT"}
def walk_catchment(radius_m, temp_c=25, shaded_share=0.0):
    """Effective walking catchment shrinks in extreme heat."""
    heat_factor=1-0.012*max(0,temp_c-30)*(1-shaded_share)
    eff=radius_m*max(0.3,heat_factor)
    return {"effective_radius_m":round(eff),
            "area_km2":round(3.14159*eff**2/1e6,2)}
def shared_parking(demands_by_hour):
    """Shared parking: peak of summed hourly demands vs sum of peaks.
    demands_by_hour: list of dicts {use: spaces} per hour."""
    uses=set().union(*[d.keys() for d in demands_by_hour]) if demands_by_hour else set()
    hourly=[sum(d.get(u,0) for d in demands_by_hour) for u in [0]] # placeholder
    totals=[sum(d.values()) for d in demands_by_hour]
    individual=sum(max(d.get(u,0) for d in demands_by_hour) for u in uses)
    return {"shared_needed":max(totals) if totals else 0,
            "separate_needed":individual,
            "saving":individual-(max(totals) if totals else 0)}
def parking_pricing(base_demand, price_change_pct, elasticity=-0.3):
    return {"new_demand":round(base_demand*(1+elasticity*price_change_pct/100))}
def aquaplaning_risk(water_depth_mm, speed_kmh, tread_mm=4):
    score=water_depth_mm*6+max(0,speed_kmh-70)*0.8+max(0,4-tread_mm)*10
    return {"score":round(score),
            "risk":"high" if score>60 else "moderate" if score>35 else "low"}
