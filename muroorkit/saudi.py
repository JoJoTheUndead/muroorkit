"""Saudi/Gulf specific: prayer signal plans, metro park-and-ride,
tourism events, construction detours, tanker routes, dust convoys,
wadi diversion, school-bus routing. Preliminary assumptions stated."""
def prayer_signal_plan(base_cycle_s, mosque_capacity, distance_m=200):
    """Extend ped green / cycle during prayer surge near a mosque."""
    surge=min(30, mosque_capacity/100)  # extra ped seconds, capped
    return {"prayer_cycle_s":round(base_cycle_s+surge),
            "extra_ped_green_s":round(surge),
            "plan_window_min":30,
            "note":"activate 15 min before to 15 min after prayer"}
def park_and_ride(daily_riders, car_share=0.35, occupancy=1.3, turnover=1.1):
    spaces=daily_riders*car_share/occupancy/turnover
    return {"spaces_needed":round(spaces),
            "area_m2":round(spaces*30),  # incl circulation
            "levels_at_500_per_level":max(1,round(spaces/500+0.5))}
def event_traffic(attendance, car_share=0.55, occupancy=2.8,
                  arrival_window_min=90, exit_window_min=60):
    cars=attendance*car_share/occupancy
    return {"cars":round(cars),
            "arrival_rate_veh_h":round(cars/(arrival_window_min/60)),
            "exit_rate_veh_h":round(cars/(exit_window_min/60)),
            "parking_needed":round(cars)}
def construction_detour(normal_min, detour_km, detour_speed_kmh, volume_veh_h):
    detour_min=detour_km/detour_speed_kmh*60
    extra=max(0,detour_min-normal_min)
    return {"extra_min_per_veh":round(extra,1),
            "veh_hours_lost_per_day":round(extra/60*volume_veh_h*14)}  # 14h day
def tanker_route(daily_litres, tanker_capacity_l=30000, round_trip_km=80):
    trips=daily_litres/tanker_capacity_l
    return {"trips_per_day":round(trips+0.5),
            "truck_km_per_day":round(trips*2*round_trip_km)}
def dust_convoy(visibility_m, convoy_vehicles=20):
    from .environment import sandstorm_safe_speed
    speed=sandstorm_safe_speed(visibility_m)
    spacing=max(30, speed)  # metres, rule of thumb
    return {"safe_speed_kmh":speed,"spacing_m":spacing,
            "convoy_length_m":convoy_vehicles*spacing,
            "advice":"stop and wait" if visibility_m<50 else "convoy at safe speed"}
def wadi_diversion(closed=True, alt_route_km=25, alt_speed_kmh=60, volume_veh_h=800):
    if not closed: return {"extra_min":0,"veh_hours_lost_per_h":0}
    extra=alt_route_km/alt_speed_kmh*60
    return {"extra_min":round(extra),"veh_hours_lost_per_h":round(extra/60*volume_veh_h)}
def school_bus_fleet(students, bus_share=0.5, bus_capacity=45, route_min=50,
                     window_min=90):
    riders=students*bus_share
    trips_per_bus=max(1,int(window_min//route_min))
    return {"riders":round(riders),
            "buses_needed":round(riders/bus_capacity/trips_per_bus+0.5),
            "trips_per_bus":trips_per_bus}
def vertical_city_mobility(population, trips_per_person_day=2.5):
    """SPECULATIVE (NEOM-style): internal transit demand, label clearly."""
    trips=population*trips_per_person_day
    return {"daily_internal_trips":round(trips),
            "peak_hour_trips":round(trips*0.12),
            "note":"speculative scenario model, not a forecast"}
