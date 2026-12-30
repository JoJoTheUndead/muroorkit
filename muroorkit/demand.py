"""Wedding halls, drive-thru, gates, stadium, border, EV, parking search."""
from .flow import queue_mm1
def wedding_peak(guests, car_share=0.85, occupancy=2.5, exit_window_min=45):
    cars=guests*car_share/occupancy
    return {"cars":round(cars),"parking_needed":round(cars),
            "exit_rate_veh_h":round(cars/(exit_window_min/60))}
def drivethru_queue(arrival_per_h, service_min=3):
    service=60/service_min
    if arrival_per_h>=service:
        return {"stable":False,"spillback_veh_h":round(arrival_per_h-service)}
    q=queue_mm1(arrival_per_h,service)
    return {"stable":True,"avg_queue":round(q["avg_queue"],1),
            "storage_needed_veh":round(q["avg_queue"]*2+2)}
def gate_bottleneck(vehicles, gates, service_s=6, window_min=60):
    capacity=gates*3600/service_s
    demand=vehicles/(window_min/60)
    return {"capacity_veh_h":round(capacity),"demand_veh_h":round(demand),
            "vc_ratio":round(demand/capacity,2),
            "queue_at_end":round(max(0,vehicles-capacity*window_min/60))}
def stadium_exit(attendance, car_share=0.6, occupancy=3, exits=4, exit_rate=900):
    cars=attendance*car_share/occupancy
    return {"cars":round(cars),"clearance_min":round(cars/(exits*exit_rate)*60)}
def border_queue(vehicles_per_h, booths, service_min=2):
    service=booths*60/service_min
    if vehicles_per_h>=service:
        return {"stable":False,"booths_needed":round(vehicles_per_h/(60/service_min)+0.5)}
    q=queue_mm1(vehicles_per_h,service)
    return {"stable":True,"avg_wait_min":round(q["avg_wait_min"],1)}
def ev_charging_wait(arrival_per_h, chargers, charge_min=30):
    service=chargers*60/charge_min
    if arrival_per_h>=service:
        return {"stable":False,"chargers_needed":round(arrival_per_h/(60/charge_min)+0.5)}
    q=queue_mm1(arrival_per_h,service)
    return {"stable":True,"avg_wait_min":round(q["avg_wait_min"],1)}
def parking_cruising(searching_cars, avg_search_min, speed_kmh=15):
    return {"wasted_km_per_h":round(searching_cars*avg_search_min/60*speed_kmh,1)}
def informal_stop_design(passengers_per_h, buses_per_h):
    return {"dwell_s":round(15+passengers_per_h/buses_per_h*2),
            "bay_length_m":25 if buses_per_h>20 else 15}
