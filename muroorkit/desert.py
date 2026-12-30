"""Desert two-lane highway overtaking."""
def passing_sight_distance(speed_kmh, opposing_kmh=None):
    opposing_kmh=opposing_kmh or speed_kmh
    # simplified AASHTO-style: perception + maneuver + clearance + opposing
    v=speed_kmh/3.6; vo=opposing_kmh/3.6
    return round(v*2.5+v*8+30+vo*8)
def overtaking_risk(aadt, trucks_pct, speed_kmh):
    score=aadt/200+trucks_pct*1.5+(speed_kmh-90)
    return {"score":round(score),"risk":"high" if score>80 else "moderate" if score>45 else "low",
            "recommendation":"passing lanes every 10-15 km" if score>45 else "markings + signs"}
