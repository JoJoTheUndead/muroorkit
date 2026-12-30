"""Bus/BRT + freight helpers - Riyadh Metro feeder / bus priority context."""
def bus_capacity(buses_per_h, capacity_per_bus=80, load_factor=0.85):
    return round(buses_per_h*capacity_per_bus*load_factor)
def headway_for_demand(passengers_per_h, capacity_per_bus=80, load_factor=0.85):
    buses=passengers_per_h/(capacity_per_bus*load_factor)
    return {"buses_per_h":round(buses,1),"headway_min":round(60/buses,1)}
def fleet_size(cycle_time_min, headway_min, spare_ratio=0.15):
    import math
    base=math.ceil(cycle_time_min/headway_min)
    return {"in_service":base,"with_spares":math.ceil(base*(1+spare_ratio))}
def dwell_time(boarding, alighting, door_channels=2, per_passenger_s=2.0, base_s=5):
    return round(base_s+max(boarding,alighting)*per_passenger_s/door_channels,1)
def truck_pce_grade(grade_pct, length_km):
    """Passenger-car equivalent, teaching table interpolation."""
    table=[(0,1.5),(2,2.0),(3,2.5),(4,3.0),(5,3.5),(6,4.0)]
    for (g1,e1),(g2,e2) in zip(table,table[1:]):
        if g1<=grade_pct<=g2:
            e=e1+(e2-e1)*(grade_pct-g1)/(g2-g1); break
    else:
        e=table[-1][1] if grade_pct>6 else table[0][1]
    return round(e*(1+0.1*max(0,length_km-0.5)),2)
def heavy_vehicle_factor(trucks_pct, pce=2.0):
    pt=trucks_pct/100
    return round(1/(1+pt*(pce-1)),3)
