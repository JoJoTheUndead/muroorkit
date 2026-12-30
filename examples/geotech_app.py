"""App: geotechnical road screening demo (design CBR and pavement
thickness, infinite-slope stability, settlement, sabkha screen and
treatment quantities, rockfall catchment and exposure).

Usage: python examples/geotech_app.py

All scenario numbers are ILLUSTRATIVE inputs chosen to show the
arithmetic -- they are not borehole logs, laboratory results,
groundwater readings or rockfall records from any Saudi road, and
every correlation, layer coefficient, scoring band and restitution
value in muroorkit.geotech_roads is a stated placeholder to
calibrate with site investigation before any real decision.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.geotech_roads import (
    cbr_pavement_screen,
    consolidation_settlement,
    design_cbr,
    elastic_settlement,
    infinite_slope_stability,
    rockfall_catchment_screen,
    rockfall_energy,
    rockfall_exposure_risk,
    sabkha_screen,
    sabkha_treatment_quantities,
    settlement_estimate,
)


def pavement():
    print("== CBR to pavement thickness (illustrative) ==")
    tests = [3.1, 4.2, 5.0, 5.6, 6.1, 6.8, 7.4, 8.9]
    design = design_cbr(tests)
    print(f"  {design['samples']} CBR results, mean "
          f"{design['mean_cbr_percent']:.1f}%, CoV "
          f"{design['coefficient_of_variation']:.2f}: design "
          f"(10th percentile) CBR "
          f"{design['design_cbr_percent']:.1f}% "
          f"({design['subgrade_class']}, {design['rating']}) -- "
          f"designing on the mean would leave half the road on "
          f"weaker ground than designed")
    r = cbr_pavement_screen(design["design_cbr_percent"], 8e6)
    print(f"  Mr ~{r['resilient_modulus_mpa']:.0f} MPa; 8M ESALs "
          f"at 90% reliability need SN {r['sn_required']:.2f}: "
          f"100 mm asphalt (SN {r['sn_from_asphalt']:.2f}) + "
          f"200 mm base (SN {r['sn_from_base']:.2f}) + "
          f"{r['required_subbase_mm']:.0f} mm subbase = "
          f"{r['total_thickness_mm']:.0f} mm total ({r['rating']})")
    print(f"  Sensitivity: half the CBR needs SN "
          f"{r['sn_required_at_half_cbr']:.2f}, double needs "
          f"{r['sn_required_at_double_cbr']:.2f} -- on weak ground "
          f"a CBR error costs more pavement than a traffic error")
    weak = cbr_pavement_screen(2.5, 3e7, max_subbase_mm=400)
    print(f"  Contrast CBR 2.5 under 30M ESALs: SN "
          f"{weak['sn_required']:.2f} would want "
          f"{weak['required_subbase_mm']:.0f} mm of subbase; "
          f"capped at 400 mm the shortfall is "
          f"{weak['sn_shortfall_at_max_subbase']:.2f} SN, i.e. "
          f"{weak['extra_asphalt_to_close_shortfall_mm']:.0f} mm "
          f"more asphalt -- or improve the subgrade ({weak['rating']})")
    return design


def slope():
    print("\n== Infinite-slope stability (illustrative) ==")
    dry = infinite_slope_stability(8, 32, 19, 2.0, 30)
    wet = infinite_slope_stability(8, 32, 19, 2.0, 30,
                                   groundwater_depth_m=0.5)
    print(f"  30 deg slope ({dry['slope_ratio_h_per_v']:.2f}H:1V), "
          f"slip at 2 m, c'=8 kPa, phi'=32 deg: dry FS "
          f"{dry['factor_of_safety']:.2f} ({dry['rating']})")
    print(f"  Water table 0.5 m below surface: pore pressure "
          f"{wet['pore_pressure_kpa']:.1f} kPa, FS "
          f"{wet['factor_of_safety']:.2f} ({wet['rating']}) -- "
          f"the same slope, one wet season apart; drainage is "
          f"usually the cheapest factor of safety")
    print(f"  For FS 1.5 in the wet case: cohesion would need "
          f"{wet['required_cohesion_for_target_kpa']:.1f} kPa or "
          f"phi' {wet['required_friction_angle_for_target_deg']:.0f} "
          f"deg, neither of which the ground is offering -- "
          f"flatten, drain, or retain")
    shaken = infinite_slope_stability(8, 32, 19, 2.0, 30,
                                      groundwater_depth_m=0.5,
                                      seismic_coefficient=0.10)
    print(f"  Add kh=0.10 pseudo-static: FS "
          f"{shaken['factor_of_safety']:.2f}")


def settlement():
    print("\n== Settlement under an embankment (illustrative) ==")
    elastic = elastic_settlement(90, 14, 25)
    print(f"  Immediate: 90 kPa over a 14 m width on E=25 MPa "
          f"ground settles {elastic['elastic_settlement_mm']:.0f} "
          f"mm as load is applied")
    consol = consolidation_settlement(
        4.0, 1.1, 0.35, 60, 70,
        preconsolidation_stress_kpa=90,
        coefficient_of_consolidation_m2_per_year=1.5,
        elapsed_years=1.0,
        secondary_compression_index=0.015,
        secondary_start_years=3, secondary_end_years=30)
    print(f"  Consolidation: 4 m layer, OCR "
          f"{consol['overconsolidation_ratio']:.1f} "
          f"({consol['regime']}), primary "
          f"{consol['primary_consolidation_settlement_mm']:.0f} mm; "
          f"t90 {consol['time_to_90_percent_years']:.1f} years, "
          f"so after 1 year only "
          f"{consol['primary_settlement_by_elapsed_mm']:.0f} mm "
          f"has arrived and "
          f"{consol['remaining_primary_settlement_mm']:.0f} mm is "
          f"still coming after opening")
    print(f"  Secondary (3 to 30 years): "
          f"{consol['secondary_settlement_mm']:.0f} mm more")
    total = settlement_estimate(
        elastic_mm=elastic["elastic_settlement_mm"],
        primary_consolidation_mm=consol[
            "primary_consolidation_settlement_mm"],
        secondary_mm=consol["secondary_settlement_mm"],
        differential_share=0.5, span_m=15)
    print(f"  Total {total['total_settlement_mm']:.0f} mm; half "
          f"appearing differentially over 15 m is "
          f"{total['differential_settlement_mm']:.0f} mm, angular "
          f"distortion 1 in "
          f"{total['angular_distortion_one_in']:.0f} "
          f"({total['distortion_rating']}, {total['rating']}) -- "
          f"preload/surcharge or stage the embankment")


def sabkha():
    print("\n== Sabkha screen and treatment (illustrative) ==")
    r = sabkha_screen(thickness_m=2.2, groundwater_depth_m=0.6,
                      electrical_conductivity_ds_m=14,
                      sulfate_percent=0.9, chloride_percent=0.30,
                      total_salt_percent=4.5, gypsum_percent=7,
                      cbr_percent=3.5, spt_n=3)
    print(f"  Risk index {r['risk_index_share']:.0%} over "
          f"{r['factors_assessed']} factors: {r['risk']} risk")
    for name, factor in r["factors"].items():
        print(f"    {name}: {factor['value']} -> "
              f"{factor['score']}/3")
    print(f"  Flags: {', '.join(r['flags'])}")
    for rec in r["recommendations"]:
        print(f"    - {rec}")
    q = sabkha_treatment_quantities(
        2000, 14, 2.2, formation_raise_m=0.8,
        truck_capacity_loose_m3=20)
    print(f"  Treatment quantities for 2 km x 14 m: excavate "
          f"{q['excavation_bank_m3']:,.0f} bank m3 "
          f"({q['spoil_loose_m3']:,.0f} loose spoil, "
          f"{q['spoil_loads']:,} loads), import "
          f"{q['total_imported_fill_compacted_m3']:,.0f} compacted "
          f"m3 including {q['capillary_break_aggregate_m3']:,.0f} "
          f"m3 capillary-break aggregate and "
          f"{q['raised_embankment_compacted_m3']:,.0f} m3 to raise "
          f"formation 0.8 m; geotextile "
          f"{q['geotextile_area_m2']:,.0f} m2 -- dewatering and "
          f"batters excluded, and they may dominate the cost")


def rockfall():
    print("\n== Rockfall catchment (illustrative) ==")
    energy = rockfall_energy(35, block_volume_m3=0.8)
    print(f"  0.8 m3 block ({energy['block_mass_kg']:,.0f} kg, "
          f"~{energy['equivalent_diameter_m']:.2f} m across) "
          f"falling 35 m arrives at "
          f"{energy['velocity_at_road_kmh']:.0f} km/h with "
          f"{energy['kinetic_energy_at_road_kj']:.0f} kJ")
    r = rockfall_catchment_screen(35, 60, ditch_width_m=4.0,
                                  ditch_depth_m=1.2,
                                  block_volume_m3=0.8,
                                  barrier_height_m=3.0)
    print(f"  One bounce off a 60 deg slope: bounce height "
          f"{r['bounce_height_m']:.1f} m, projectile travel "
          f"{r['projectile_travel_m']:.1f} m; required ditch "
          f"{r['required_ditch_width_m']:.1f} m wide x "
          f"{r['required_ditch_depth_m']:.2f} m deep against "
          f"4.0 x 1.2 m provided ({r['rating']})")
    print(f"  Barrier demand at 1.5x energy: "
          f"{r['barrier_demand_kj']:.0f} kJ -> next catalogue "
          f"rating {r['next_catalogue_rating_kj']} kJ")
    risk = rockfall_exposure_risk(6, 0.3, 9000, 70)
    print(f"  Exposure: 6 events/yr, 30% reaching the road, "
          f"ADT 9,000 at 70 km/h: zone occupied "
          f"{risk['zone_occupancy_share']:.1%} of the time, "
          f"{risk['expected_vehicle_strikes_per_year']:.3f} "
          f"expected strikes/yr (one per "
          f"{risk['mean_years_between_strikes']:.0f} years, "
          f"{risk['rating']})")


def main():
    pavement()
    slope()
    settlement()
    sabkha()
    rockfall()
    print("\nPreliminary screening only -- stated assumptions and "
          "placeholder factors, calibrate with site investigation.")


if __name__ == "__main__":
    main()
