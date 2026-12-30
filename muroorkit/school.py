"""School drop-off queue and mode split."""
from .flow import queue_mm1
def dropoff_queue(students, car_share=0.8, window_min=30, bays=4, service_s=45):
    cars=students*car_share/1.6
    arrival=cars/(window_min/60); service=bays*3600/service_s
    if arrival>=service:
        return {"cars":round(cars),"stable":False,
                "queue_growth_veh_h":round(arrival-service),
                "bays_needed":round(arrival/(3600/service_s)+0.5)}
    q=queue_mm1(arrival,service)
    return {"cars":round(cars),"stable":True,"avg_queue":round(q["avg_queue"],1),
            "avg_wait_min":round(q["avg_wait_min"],1)}
def mode_split_effect(students, bus_share, car_share=0.8):
    before=students*car_share/1.6
    after=students*max(0,car_share-bus_share)/1.6
    return {"cars_before":round(before),"cars_after":round(after),
            "cars_removed":round(before-after)}
