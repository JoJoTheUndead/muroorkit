"""Curb management, last-mile delivery, micromobility in heat, metro feeders.
Newer gaps: Gulf cities got delivery riders + e-scooters before curb rules."""
def curb_capacity(length_m, vehicle_length_m=6, turnover_per_h=6):
    spaces=int(length_m//vehicle_length_m)
    return {"spaces":spaces,"vehicles_per_h":spaces*turnover_per_h}
def loading_bays_needed(deliveries_per_h, dwell_min=8, target_util=0.85):
    import math
    return math.ceil(deliveries_per_h*dwell_min/60/target_util)
def scooter_heat_range(base_range_km, temp_c):
    """Battery/range derating in extreme heat (teaching approximation)."""
    factor=1-0.006*max(0,temp_c-35)
    return round(base_range_km*max(0.5,factor),1)
def feeder_bus_plan(station_demand_per_h, bus_capacity=50, load=0.85, cycle_min=40):
    from .transit import headway_for_demand, fleet_size
    h=headway_for_demand(station_demand_per_h,bus_capacity,load)
    f=fleet_size(cycle_min,h["headway_min"])
    return {**h,**f}
def last_mile_cost(stops, distance_km, cost_per_km=1.5, cost_per_stop=2.0):
    return round(distance_km*cost_per_km+stops*cost_per_stop,2)
def delivery_window_peak(orders, window_h=2, peak_share=0.6):
    return round(orders*peak_share/window_h)
