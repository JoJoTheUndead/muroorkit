"""Demo: health-and-transport screening for a hypothetical Saudi district.

Preliminary screening only (see muroorkit.health_transport docstring for
assumptions) -- not emergency planning, hospital design, epidemiology, or
occupational heat compliance.

Usage: python examples/health_app.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from muroorkit.health_transport import (
    ambulance_coverage,
    ambulance_fleet_requirement,
    ambulance_station_siting_screen,
    corridor_exposure,
    emergency_bay_requirement,
    hospital_catchment_access,
    hospital_parking_demand,
    isochrone_area_km2,
    mode_shift_activity_benefit,
    pm25_attributable_cases,
    route_health_screen,
    shift_heat_exposure,
    wbgt_c,
    work_rest_schedule_screen,
)

ZONES = [
    {"name": "old_town", "x_km": 0, "y_km": 0, "population": 45_000},
    {"name": "university", "x_km": 3, "y_km": 4, "population": 30_000},
    {"name": "east_suburb", "x_km": 9, "y_km": 1, "population": 60_000},
    {"name": "south_industrial", "x_km": 2, "y_km": -7, "population": 18_000},
]
STATIONS = [
    {"name": "central", "x_km": 0, "y_km": 0, "ambulances": 4},
    {"name": "east", "x_km": 8, "y_km": 0, "ambulances": 2},
]
CANDIDATES = [
    {"name": "south_site", "x_km": 2, "y_km": -6},
    {"name": "university_site", "x_km": 3, "y_km": 4},
    {"name": "east_edge_site", "x_km": 12, "y_km": 2},
]


def main():
    print("Health & transport screening (preliminary, stated assumptions)\n")

    print("1) Ambulance coverage, 8-minute target")
    iso = isochrone_area_km2(8)
    print(f"   isochrone radius ~{iso['radius_km']} km, "
          f"area ~{iso['area_km2']} km2 (shape factor {iso['shape_factor']})")
    coverage = ambulance_coverage(ZONES, STATIONS, target_response_min=8)
    for zone in coverage["zones"]:
        flag = "covered  " if zone["covered"] else "UNCOVERED"
        print(f"   {flag} {zone['name']:<16} pop {zone['population']:>7,.0f} "
              f"response {zone['response_min']:>5} min "
              f"via {zone['nearest_station']}")
    print(f"   coverage {coverage['coverage_pct']}% of "
          f"{coverage['total_population']:,.0f} people; "
          f"{coverage['population_per_ambulance']:,.0f} people/ambulance")
    siting = ambulance_station_siting_screen(
        ZONES, CANDIDATES, existing_stations=STATIONS, n_additions=2)
    print(f"   greedy new stations: {siting['selected_sites']} -> "
          f"{siting['final_coverage_pct']}% coverage")
    fleet = ambulance_fleet_requirement(140, 75, target_utilisation=0.5,
                                        peak_factor=1.2)
    print(f"   fleet for 140 calls/day (75-min cycle, peak x1.2): "
          f"{fleet['required_ambulances']} ambulances at "
          f"{fleet['utilisation_at_required']:.0%} utilisation")

    print("\n2) Hospital access and parking (400-bed hospital at origin)")
    catchment = hospital_catchment_access(ZONES, (0, 0))
    for threshold, within in catchment["within_thresholds_min"].items():
        print(f"   within {threshold:>2} min: {within['share_pct']}% of "
              f"population")
    parking = hospital_parking_demand(400, 1000, 1200, 600,
                                      existing_spaces=700)
    print(f"   parking: staff {parking['staff_spaces']:.0f} + outpatient "
          f"{parking['outpatient_spaces']:.0f} + visitor "
          f"{parking['visitor_spaces']:.0f} -> recommend "
          f"{parking['recommended_spaces']} spaces "
          f"({parking['accessible_spaces_subset']} accessible), "
          f"deficit vs existing {parking['deficit_spaces']}")
    bays = emergency_bay_requirement(6, 30, existing_bays=3)
    print(f"   emergency bays: need {bays['required_bays']}, "
          f"have {bays['existing_bays']}")

    print("\n3) Corridor air-pollution exposure (walk + cycle commute)")
    exposure = corridor_exposure([
        {"name": "residential_street", "length_km": 1.2, "speed_kmh": 4.8,
         "concentration_ug_m3": 25, "mode": "walking"},
        {"name": "arterial_crossing", "length_km": 0.4, "speed_kmh": 4.0,
         "concentration_ug_m3": 85, "mode": "walking"},
        {"name": "cycle_track", "length_km": 2.0, "speed_kmh": 15,
         "concentration_ug_m3": 35, "mode": "cycling"},
    ])
    for segment in exposure["segments"]:
        print(f"   {segment['name']:<20} {segment['duration_min']:>5} min at "
              f"{segment['concentration_ug_m3']:>3} ug/m3 -> "
              f"{segment['inhaled_dose_ug']} ug "
              f"({segment['dose_share_pct']}% of dose)")
    print(f"   total inhaled PM2.5 ~{exposure['total_inhaled_dose_ug']} ug; "
          f"time-weighted {exposure['time_weighted_concentration_ug_m3']} "
          "ug/m3")
    cases = pm25_attributable_cases(153_000, 80, 35)
    print(f"   PM2.5 screen at 35 vs 5 ug/m3: RR {cases['relative_risk']}, "
          f"~{cases['excess_cases_per_year']} excess cases/yr on a "
          "caller-supplied baseline (illustrative coefficient)")

    print("\n4) Physical activity: 1,000 people walk 1.2 km to transit, "
          "10 trips/week")
    shift = mode_shift_activity_benefit(1000, 1.2, 4.8, 70,
                                        trips_per_week=10)
    per_person = shift["per_person"]
    print(f"   per person: {per_person['met']} MET, "
          f"{per_person['moderate_equivalent_min_per_week']:.0f} "
          f"moderate-equivalent min/week "
          f"({per_person['guideline_150_pct']:.0f}% of 150-min guideline), "
          f"{per_person['kcal_per_week']:.0f} kcal/week")
    print(f"   total: {shift['total_walking_km_per_week']:,.0f} walking "
          f"km/week, {shift['total_kcal_per_week']:,.0f} kcal/week")

    print("\n5) Heat risk: traffic police, 44 C, 12% RH, full sun")
    wbgt = wbgt_c(44, 12, solar=True)
    print(f"   wet-bulb {wbgt['wet_bulb_c']} C, globe "
          f"{wbgt['globe_temp_c']} C -> WBGT {wbgt['wbgt_c']} C")
    schedule = work_rest_schedule_screen(wbgt["wbgt_c"], "traffic_police")
    print(f"   screening work/rest: {schedule['work_min_per_hour']} min "
          f"work / {schedule['rest_min_per_hour']} min rest per hour")
    shift_heat = shift_heat_exposure([
        {"name": "06-10", "duration_min": 240, "wbgt_c": 27},
        {"name": "10-14", "duration_min": 240, "wbgt_c": wbgt["wbgt_c"]},
        {"name": "14-18", "duration_min": 240, "wbgt_c": 29},
    ], workload="traffic_police")
    print(f"   12-h shift: {shift_heat['minutes_above_limit']:.0f} min above "
          f"the screening limit, "
          f"{shift_heat['degree_hours_above_limit']} degree-hours above")

    print("\n6) One walk, three screens side by side (no composite score)")
    route = route_health_screen(2.4, 4.8, 70, pm25_ug_m3=45, temp_c=42,
                                relative_humidity_pct=15)
    print(f"   activity {route['activity']['met_minutes_per_session']} "
          f"MET-min, inhaled PM2.5 {route['inhaled_pm25_dose_ug']} ug, "
          f"WBGT {route['wbgt']['wbgt_c']} C "
          f"({route['heat']['risk_band']} band)")
    print(f"   flags: {route['flags']}")


if __name__ == "__main__":
    main()
