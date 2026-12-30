"""Airport / mega-event landside access screening."""
def curb_demand(passengers_per_h, car_share=0.5, occupancy=1.8, dwell_min=3):
    cars=passengers_per_h*car_share/occupancy
    bays=cars*dwell_min/60
    return {"cars_per_h":round(cars),"curb_bays_needed":round(bays+0.5),
            "curb_length_m":round((bays+0.5)*7)}
def parking_duration_mix(short_stay, long_stay, short_h=2, long_h=72):
    total=short_stay+long_stay
    return {"avg_stay_h":round((short_stay*short_h+long_stay*long_h)/total,1) if total else 0}
