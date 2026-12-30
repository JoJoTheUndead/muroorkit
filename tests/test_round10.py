from muroorkit import saudi
def test_prayer_plan():
    r=saudi.prayer_signal_plan(90,2000); assert r["prayer_cycle_s"]>90
    assert saudi.prayer_signal_plan(90,100000)["extra_ped_green_s"]<=30
def test_park_ride():
    r=saudi.park_and_ride(10000); assert r["spaces_needed"]>1000
def test_event():
    r=saudi.event_traffic(20000); assert r["exit_rate_veh_h"]>r["arrival_rate_veh_h"]
def test_detour():
    r=saudi.construction_detour(10,15,40,1000); assert r["extra_min_per_veh"]>0
    assert saudi.construction_detour(60,5,60,1000)["extra_min_per_veh"]==0
def test_tanker(): assert saudi.tanker_route(300000)["trips_per_day"]==10
def test_dust():
    assert saudi.dust_convoy(30)["advice"]=="stop and wait"
    assert saudi.dust_convoy(300)["safe_speed_kmh"]>saudi.dust_convoy(80)["safe_speed_kmh"]
def test_wadi_diversion():
    assert saudi.wadi_diversion(False)["extra_min"]==0
    assert saudi.wadi_diversion(True)["veh_hours_lost_per_h"]>0
def test_school_bus():
    r=saudi.school_bus_fleet(2000); assert r["buses_needed"]>0
def test_vertical_city_labelled():
    assert "speculative" in saudi.vertical_city_mobility(100000)["note"]
