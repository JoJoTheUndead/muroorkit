"""App: roadside air-quality screening demo (box-model dispersion,
AQI, unpaved-road dust, low-emission-zone benefit).

Usage: python examples/air_quality_app.py

All scenario numbers are ILLUSTRATIVE inputs chosen to show the
arithmetic -- they are not measurements from any Saudi road or city,
and every coefficient in muroorkit.air_quality is a stated assumption
to calibrate locally (monitored concentrations and background,
meteorology, silt sampling, fleet emission shares, compliance surveys,
and the governing AQI table) before any real decision.  Emissions
themselves (how much traffic emits) are in muroorkit.emissions; this
demo starts from an emission rate and asks what a receptor sees.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.air_quality import (
    dust_control_needed,
    lez_break_even_compliance,
    low_emission_zone_benefit,
    max_emission_rate_for_limit,
    overall_aqi,
    roadside_box_model,
    roadside_decay_profile,
    unpaved_road_dust_pm,
)


def dispersion():
    print("== Roadside box-model dispersion (illustrative) ==")
    # Same road, three weathers: the increment scales as 1/(u*H).
    for label, wind, mixing in (("breezy afternoon", 5, 100),
                                ("typical morning", 3, 30),
                                ("still, shallow layer", 1, 15)):
        r = roadside_box_model(0.36, wind, mixing, 100,
                               background_ug_m3=20, limit_ug_m3=50,
                               along_wind_length_m=300)
        print(f"  {label}: wind {wind} m/s, mixing {mixing} m -> "
              f"increment {r['increment_ug_m3']:.1f} + background 20 "
              f"= {r['total_ug_m3']:.1f} ug/m3 "
              f"({'over' if r['exceeds_limit'] else 'under'} a 50 "
              f"screen, residence {r['residence_time_s']:.0f} s)")
    inv = max_emission_rate_for_limit(50, 3, 30, 100,
                                      background_ug_m3=20,
                                      current_emission_rate_g_per_s=0.36)
    print(f"  To meet 50 in the typical morning, emissions must fall "
          f"to {inv['max_emission_rate_g_per_s']:.2f} g/s -- a "
          f"{inv['required_cut_share']:.0%} cut from 0.36 g/s")
    dusty = max_emission_rate_for_limit(50, 3, 30, 100,
                                        background_ug_m3=65)
    print(f"  But on a dust day with background 65, the background "
          f"alone exceeds 50 ({dusty['background_alone_exceeds']}): "
          f"no local traffic cut meets the screen that day")
    print("  Fall-off with distance (40 ug/m3 kerbside increment, "
          "50 m decay length):")
    for row in roadside_decay_profile(40, [0, 25, 50, 100, 200],
                                      background_ug_m3=20):
        print(f"    {row['distance_m']:>5.0f} m: total "
              f"{row['total_ug_m3']:.1f} ug/m3 "
              f"({row['increment_share_of_kerbside']:.0%} of the "
              f"kerbside increment remains)")


def aqi():
    print("\n== Air quality index (illustrative concentrations) ==")
    day = overall_aqi({"pm25_ug_m3": 20.0, "pm10_ug_m3": 120,
                       "no2_ppb": 45, "o3_ppm": 0.060})
    print(f"  Mixed day: AQI {day['aqi']} ({day['category']}), "
          f"dominant {day['dominant_pollutants']}, sub-indices "
          f"{day['subindices']} -- the overall AQI is the worst "
          f"pollutant, not an average")
    storm = overall_aqi({"pm10_ug_m3": 900, "pm25_ug_m3": 180})
    print(f"  Dust storm: AQI {storm['aqi']} ({storm['category']}), "
          f"beyond scale {storm['beyond_scale']} -- read as '500+', "
          f"not a precise number")


def dust():
    print("\n== Unpaved-road dust PM10 (illustrative) ==")
    road = unpaved_road_dust_pm(12, 3, 100, 2, road_width_m=7,
                                watering_l_per_m2=1.0,
                                watering_passes_per_day=2)
    print(f"  12% silt, 3 t mean vehicle, 100 veh/day over 2 km: "
          f"{road['emission_factor_g_per_veh_km']:.0f} g/veh-km, "
          f"{road['kg_per_day']:.0f} kg/day "
          f"({road['tonnes_per_year']:.0f} t/yr) uncontrolled")
    treated = unpaved_road_dust_pm(12, 3, 100, 2, control_efficiency=0.8)
    print(f"  At an assumed 80% control efficiency: "
          f"{treated['kg_per_day']:.0f} kg/day; the watering behind "
          f"that assumption is {road['water_l_per_day']:,.0f} L/day "
          f"for this road -- water is the real cost in an arid place")
    need = dust_control_needed(road["kg_per_day"], 10)
    print(f"  To reach 10 kg/day needs "
          f"{need['required_control_efficiency']:.0%} control, about "
          f"{need['watering_passes_needed']} watering passes/day at "
          f"50% per pass -- past a point, paving beats more water")
    trucks = unpaved_road_dust_pm(12, 12, 100, 2)
    print(f"  Same road with 12 t trucks instead of 3 t vehicles: "
          f"{trucks['kg_per_day']:.0f} kg/day -- vehicle weight "
          f"matters, silt matters more")


def lez():
    print("\n== Low-emission zone benefit (illustrative) ==")
    r = low_emission_zone_benefit(1000, 0.6, 0.8,
                                  background_ug_m3=30,
                                  road_increment_ug_m3=50,
                                  annual_cost=2_000_000,
                                  exposed_population=50_000)
    print(f"  Banned class is 60% of zone emissions, 80% comply: "
          f"zone emissions -{r['zone_emission_reduction_share']:.1%}, "
          f"but network-wide only "
          f"-{r['network_emission_reduction_share']:.1%} because "
          f"displaced trips drive a longer route "
          f"(penalty {r['displacement_penalty_share']:.1%})")
    print(f"  Roadside total 80 -> {r['new_total_ug_m3']:.1f} ug/m3 "
          f"(-{r['concentration_reduction_ug_m3']:.1f}); "
          f"{r['network_saved_tonnes_per_year']:.0f} t/yr saved "
          f"network-wide at SAR {r['cost_per_kg_saved_network']:.0f} "
          f"per kg, SAR {r['cost_per_person_per_ug_m3']:.2f} per "
          f"person per ug/m3")
    be = lez_break_even_compliance(0.30, 0.6)
    print(f"  A 30% network cut needs {be['compliance_needed']:.0%} "
          f"compliance; even perfect enforcement caps at "
          f"{be['max_reduction_share_at_full_compliance']:.0%} with "
          f"this fleet split")
    impossible = lez_break_even_compliance(0.50, 0.6)
    print(f"  A 50% network cut is feasible: {impossible['feasible']} "
          f"-- no enforcement fixes a zone aimed at too small a "
          f"share of emissions; widen the banned class instead")


def main():
    dispersion()
    aqi()
    dust()
    lez()
    print("\nPreliminary screening only -- stated assumptions, "
          "calibrate locally before any decision.")


if __name__ == "__main__":
    main()
