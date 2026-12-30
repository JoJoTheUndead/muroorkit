"""App: road-materials screening demo (asphalt volumetrics Va/VMA/VFA,
Marshall stability, aggregate gradation, concrete joint spacing,
bitumen temperature-viscosity).

Usage: python examples/materials_app.py

All scenario numbers are ILLUSTRATIVE inputs chosen to show the
arithmetic -- they are not lab results from any Saudi mix, aggregate
source or binder, and every screen in muroorkit.materials_roads is a
stated placeholder to replace with the governing project
specification and local lab data before any real decision.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.materials_roads import (
    aggregate_gradation,
    asphalt_mix_screen,
    asphalt_volumetrics,
    bitumen_temperature_viscosity_screen,
    blend_gradation,
    concrete_joint_spacing,
    equiviscous_temperature_range,
    marshall_stability_screen,
    required_gmb_for_air_voids,
)

SIEVES = [25, 19, 12.5, 9.5, 4.75, 2.36, 1.18, 0.6, 0.3, 0.15, 0.075]
PASSING = [100, 95, 82, 68, 45, 32, 22, 15, 9, 5, 3]
LOWER = [100, 90, 70, 55, 35, 22, 14, 9, 5, 3, 2]
UPPER = [100, 100, 90, 80, 55, 40, 30, 21, 14, 8, 6]
BINDER_POINTS = ((135, 400), (165, 100))  # (degC, cSt) lab points


def volumetrics():
    print("== Asphalt mix volumetrics: Va / VMA / VFA (illustrative) ==")
    r = asphalt_volumetrics(
        2.35, 2.45, 5.0, 2.65, binder_specific_gravity=1.03,
        aggregate_effective_specific_gravity=2.70,
        nominal_max_aggregate_size_mm=19.0)
    print(f"  Gmb 2.35, Gmm 2.45, 5.0% binder, Gsb 2.65: air voids "
          f"{r['air_voids_percent']:.1f}%, VMA {r['vma_percent']:.1f}% "
          f"(min {r['min_vma_percent']:.0f}% for 19 mm NMAS), VFA "
          f"{r['vfa_percent']:.0f}% ({r['rating']})")
    print(f"  Absorbed binder "
          f"{r['absorbed_binder_percent_of_aggregate']:.2f}% of the "
          f"aggregate leaves effective binder "
          f"{r['effective_binder_content_percent']:.2f}% -- the "
          f"binder that actually coats, not the 5.0% added")
    dense = asphalt_volumetrics(2.43, 2.45, 5.0, 2.65)
    print(f"  The same mix compacted to Gmb 2.43: air voids "
          f"{dense['air_voids_percent']:.1f}% "
          f"({dense['rating']}) -- in summer heat that is the "
          f"rutting/bleeding end of the trade")
    need = required_gmb_for_air_voids(2.45, 4.0)
    print(f"  For the 4% air-voids target on Gmm 2.45, compaction "
          f"must reach Gmb {need['required_gmb']:.3f} "
          f"({need['percent_of_gmm']:.0f}% of Rice gravity)")


def marshall():
    print("\n== Marshall stability screen (illustrative) ==")
    r = marshall_stability_screen(12.0, 3.0, air_voids_percent=4.1,
                                  vfa_percent=74.1)
    print(f"  Heavy-traffic specimen, 12.0 kN at 3.0 mm flow: "
          f"stability margin {r['stability_margin_kn']:+.1f} kN over "
          f"the {r['min_stability_kn']:.1f} kN screen, Marshall "
          f"quotient {r['marshall_quotient_kn_per_mm']:.1f} kN/mm "
          f"({r['rating']})")
    plastic = marshall_stability_screen(15.0, 5.0)
    print(f"  A stronger but plastic specimen, 15.0 kN at 5.0 mm "
          f"flow: {plastic['rating']} -- stability alone would have "
          f"passed a mix that shoves under slow heavy traffic")


def gradation():
    print("\n== Aggregate gradation passing (illustrative) ==")
    r = aggregate_gradation(SIEVES, PASSING,
                            lower_limits_percent=LOWER,
                            upper_limits_percent=UPPER)
    print(f"  Gradation inside its stated envelope on all "
          f"{r['sieves_checked']} sieves ({r['rating']}), NMAS "
          f"{r['nominal_max_aggregate_size_mm']:.0f} mm, fineness "
          f"modulus {r['fineness_modulus']:.2f}, pan "
          f"{r['pan_percent']:.0f}%, mean deviation from envelope "
          f"midpoint "
          f"{r['mean_abs_deviation_from_target_percent']:.1f} points")
    coarse = [100, 90, 60, 40, 15, 8, 5, 3, 2, 1, 0.5]
    fine = [100, 100, 100, 95, 85, 65, 45, 30, 18, 10, 6]
    blend = blend_gradation(SIEVES, [coarse, fine], [0.6, 0.4],
                            lower_limits_percent=LOWER,
                            upper_limits_percent=UPPER)
    print(f"  Blending 60% coarse + 40% fine stockpile gives "
          f"{blend['blended_percent_passing'][4]:.0f}% passing "
          f"4.75 mm and {blend['sieves_outside_envelope']} sieve(s) "
          f"outside the envelope ({blend['rating']}) -- adjust the "
          f"shares, not the envelope, until it sits near target")


def joints():
    print("\n== Concrete pavement joint spacing (illustrative) ==")
    r = concrete_joint_spacing(250, slab_width_m=3.65,
                               road_length_m=100, joint_width_mm=10,
                               proposed_spacing_m=7.5)
    print(f"  250 mm slab, 3.65 m lane: thickness alone allows "
          f"{r['max_spacing_by_thickness_m']:.1f} m but the "
          f"length/width rule governs ({r['governing_rule']}), so "
          f"joints at {r['recommended_spacing_m']:.1f} m; a proposed "
          f"7.5 m spacing is {r['rating']}")
    print(f"  Over 100 m that is {r['panels']} panels and "
          f"{r['internal_transverse_joints']} internal transverse "
          f"joints; a 30 degC temperature drop opens each joint "
          f"{r['joint_opening_mm']:.1f} mm, "
          f"{r['sealant_strain_share'] * 100:.0f}% strain in a "
          f"10 mm sealant joint (needs at least "
          f"{r['required_joint_width_mm']:.0f} mm at the stated "
          f"movement capability)")
    thick = concrete_joint_spacing(300)
    print(f"  A 300 mm slab screens at "
          f"{thick['recommended_spacing_m']:.1f} m -- the stated "
          f"cap governs ({thick['governing_rule']}), not thickness")


def bitumen():
    print("\n== Bitumen temperature-viscosity (illustrative) ==")
    mixing = equiviscous_temperature_range(BINDER_POINTS, "mixing")
    compaction = equiviscous_temperature_range(BINDER_POINTS,
                                               "compaction")
    print(f"  Binder measured at 400 cSt / 135 degC and 100 cSt / "
          f"165 degC: equiviscous mixing range "
          f"{mixing['temperature_range_c'][0]:.0f}-"
          f"{mixing['temperature_range_c'][1]:.0f} degC (midpoint "
          f"{mixing['midpoint_temperature_c']:.0f}), compaction "
          f"{compaction['temperature_range_c'][0]:.0f}-"
          f"{compaction['temperature_range_c'][1]:.0f} degC "
          f"(midpoint {compaction['midpoint_temperature_c']:.0f})")
    cold = bitumen_temperature_viscosity_screen(140, BINDER_POINTS)
    print(f"  A plant running at 140 degC for mixing: viscosity "
          f"{cold['viscosity_cst']:.0f} cSt ({cold['rating']}), "
          f"heat up {cold['temperature_adjustment_to_midpoint_c']:.0f} "
          f"degC to the midpoint")
    arrived = bitumen_temperature_viscosity_screen(
        130, BINDER_POINTS, process="compaction")
    print(f"  Mix arriving on site at 130 degC after a long haul: "
          f"{arrived['viscosity_cst']:.0f} cSt against the "
          f"compaction band ({arrived['rating']}) -- that is how "
          f"in-situ air voids end up high however good the design")


def integrated():
    print("\n== Combined mix screen (illustrative) ==")
    r = asphalt_mix_screen(
        2.35, 2.45, 5.0, 2.65, 12.0, 3.0,
        binder_specific_gravity=1.03,
        aggregate_effective_specific_gravity=2.70,
        nominal_max_aggregate_size_mm=19.0,
        gradation={"sieve_sizes_mm": SIEVES,
                   "percent_passing": PASSING,
                   "lower_limits_percent": LOWER,
                   "upper_limits_percent": UPPER})
    print(f"  Volumetrics, Marshall and gradation together: "
          f"{r['rating']} (failing: "
          f"{r['failing_screens'] or 'none'}) -- one specimen "
          f"passing a screen is not a mix design")


def main():
    volumetrics()
    marshall()
    gradation()
    joints()
    bitumen()
    integrated()
    print("\nPreliminary screening only -- stated assumptions and "
          "placeholder screens, calibrate with lab data and the "
          "governing specification.")


if __name__ == "__main__":
    main()
