"""App: road surveying screening demo (traverse closure, levelling
reduction, circular-curve setting out, coordinate transformation,
GNSS accuracy screen).

Usage: python examples/surveying_app.py

All scenario numbers are ILLUSTRATIVE inputs chosen to show the
arithmetic -- they are not measurements from any Saudi road,
control point or benchmark, and every screen in
muroorkit.surveying_roads is a stated placeholder to replace with
the project specification, instrument calibration and control
requirements before any real setting out.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.surveying_roads import (
    circular_curve_setting_out,
    estimate_helmert_2d,
    gps_accuracy_screen,
    gps_occupation_scatter,
    ground_grid_distance,
    helmert_2d_transform,
    levelling_reduction,
    max_chord_length_for_sagitta,
    max_hdop_for_accuracy,
    setting_out_staff_reading,
    traverse_angle_closure,
    traverse_closure,
    two_peg_test,
)


def traverse():
    print("== Traverse closure (illustrative) ==")
    angles = traverse_angle_closure([90, 90, 90, 90.01])
    print(f"  Angular closure: {angles['angular_misclosure_arcsec']:.0f} "
          f"arcsec against a stated allowance of "
          f"{angles['allowable_misclosure_arcsec']:.0f} "
          f"({angles['rating']}); correction "
          f"{angles['correction_per_station_arcsec']:.0f} arcsec "
          f"per station")
    legs = [(0, 100), (90, 100), (180, 100), (270, 99.9)]
    r = traverse_closure(legs, 1000, 2000)
    print(f"  100 m square, last leg 0.1 m short: linear misclosure "
          f"{r['linear_misclosure_m']:.3f} m over "
          f"{r['perimeter_m']:.1f} m is 1:"
          f"{r['relative_precision_denominator']:,.0f}, against the "
          f"stated 1:{r['min_precision_denominator']:,.0f} screen "
          f"({r['rating']}) -- reobserve, do not just adjust")
    last = r["stations"][-1]
    print(f"  Bowditch adjustment would still land the end exactly "
          f"on the start ({last['adjusted_easting_m']:.3f}, "
          f"{last['adjusted_northing_m']:.3f}); that is arithmetic, "
          f"not evidence the traverse was good")


def levelling():
    print("\n== Levelling reduction (illustrative) ==")
    setups = [
        {"backsight_m": 1.5, "foresight_m": 1.2, "point": "CP1",
         "distance_m": 400, "intermediate_readings": [("P1", 1.0)]},
        {"backsight_m": 1.4, "foresight_m": 1.7, "distance_m": 600},
    ]
    r = levelling_reduction(setups, 100.0,
                            known_end_reduced_level_m=99.995)
    print(f"  Two setups over {r['run_distance_km']:.1f} km: computed "
          f"end {r['computed_end_reduced_level_m']:.3f} m against "
          f"known {r['known_end_reduced_level_m']:.3f} m is a "
          f"{r['misclosure_mm']:.0f} mm misclosure, allowable "
          f"{r['allowable_misclosure_mm']:.0f} mm at the stated "
          f"screen ({r['rating']}); arithmetic check "
          f"{r['arithmetic_check_m']:.6f} m")
    for point in r["points"]:
        print(f"    {point['point']:>8}  RL "
              f"{point['reduced_level_m']:8.3f}  adjusted "
              f"{point['adjusted_reduced_level_m']:8.3f}")
    peg = setting_out_staff_reading(101.5, 100.3,
                                    ground_reduced_level_m=99.9,
                                    staff_length_m=5.0)
    print(f"  Setting a 100.300 m formation level from HPC 101.500: "
          f"staff must read {peg['required_staff_reading_m']:.3f} m; "
          f"ground at 99.900 means {peg['cut_fill_m']:.1f} m of "
          f"{peg['cut_or_fill']}")
    test = two_peg_test(50, 1.5, 1.2, 1.45, 1.14,
                        allowable_error_mm=3)
    print(f"  Two-peg test: {test['collimation_error_mm']:.0f} mm "
          f"collimation error over 50 m "
          f"({test['collimation_angle_arcsec']:.0f} arcsec, "
          f"{test['rating']}) -- equal backsight/foresight lengths "
          f"or adjustment, not hope")


def curve():
    print("\n== Circular curve setting out (illustrative) ==")
    r = circular_curve_setting_out(200, 60, peg_interval_m=50,
                                   tangent_point_chainage_m=1000)
    print(f"  R=200 m, deflection 60 deg: tangent length "
          f"{r['tangent_length_m']:.2f} m, curve length "
          f"{r['curve_length_m']:.2f} m, long chord "
          f"{r['long_chord_m']:.2f} m, mid ordinate "
          f"{r['mid_ordinate_m']:.2f} m; end of curve at chainage "
          f"{r['end_of_curve_chainage_m']:.2f}")
    for peg in r["pegs"]:
        chord = peg["chord_from_previous_peg_m"]
        print(f"    ch {peg['chainage_m']:8.2f}  deflection "
              f"{peg['deflection_angle_from_tangent_deg']:7.3f} deg  "
              f"chord {chord if chord is None else round(chord, 3)}  "
              f"offset from tangent "
              f"{peg['offset_from_tangent_m']:.3f} m  offset from "
              f"long chord {peg['offset_from_long_chord_m']:.3f} m")
    chord = max_chord_length_for_sagitta(200, 0.05)
    print(f"  Pegs joined by straight chords stay within 50 mm of "
          f"the arc only if chords are at most "
          f"{chord['max_chord_length_m']:.2f} m -- 50 m pegs are for "
          f"deflection setting out, not string lines")


def transformation():
    print("\n== Coordinate transformation (illustrative) ==")
    source = [(0, 0), (100, 0), (0, 100), (100, 100)]
    moved = helmert_2d_transform(source, translation_easting_m=500,
                                 translation_northing_m=-200,
                                 rotation_deg=2.0, scale=1.0001)
    target = [(p["easting_m"], p["northing_m"])
              for p in moved["points"]]
    est = estimate_helmert_2d(source, target, max_residual_m=0.01)
    print(f"  Local grid to project grid from 4 common points: "
          f"translation ({est['translation_easting_m']:.3f}, "
          f"{est['translation_northing_m']:.3f}), rotation "
          f"{est['rotation_arcsec']:.0f} arcsec, scale "
          f"{est['scale_ppm']:.0f} ppm, largest residual "
          f"{est['max_residual_m']:.3f} m ({est['rating']}) -- the "
          f"residuals, not the fit, are what prove the control")
    conv = ground_grid_distance(ground_distance_m=1000,
                                elevation_m=1000)
    print(f"  At 1,000 m elevation, 1,000.000 m on the ground is "
          f"{conv['grid_distance_m']:.3f} m on grid "
          f"({conv['difference_mm']:.0f} mm, "
          f"{conv['combined_scale_ppm']:.0f} ppm) -- the usual "
          f"suspect when total station and GNSS distances disagree "
          f"by a consistent ratio")


def gnss():
    print("\n== GNSS accuracy screen (illustrative) ==")
    good = gps_accuracy_screen("rtk_fixed", 1.0, 9,
                               correction_age_s=3)
    print(f"  RTK fixed, HDOP 1.0, 9 satellites, corrections 3 s "
          f"old: modelled 95% radius {good['horizontal_95_m']:.3f} m "
          f"for setting out ({good['rating']})")
    stale = gps_accuracy_screen("rtk_fixed", 1.0, 9,
                                correction_age_s=60)
    print(f"  The same fix with 60 s-old corrections: "
          f"{stale['rating']}, failed checks "
          f"{stale['failed_checks']} -- the receiver still says "
          f"'fixed'")
    unknown = gps_accuracy_screen("rtk_fixed", 1.0, 9)
    print(f"  Correction age not recorded: {unknown['rating']} -- "
          f"missing data is not a pass")
    auto = max_hdop_for_accuracy(0.05, "autonomous")
    print(f"  A 50 mm setting-out target would need autonomous "
          f"HDOP {auto['max_hdop']:.2f} at the stated model: no "
          f"real sky offers that, the fix type is the decision")
    scatter = gps_occupation_scatter(
        [(0, 0), (0.02, 0), (-0.02, 0), (0, 0.02), (0, -0.02)],
        tolerance_m=0.05)
    print(f"  Five occupations of one point: radial RMS "
          f"{scatter['radial_rms_m'] * 1000:.0f} mm, largest "
          f"deviation {scatter['max_deviation_m'] * 1000:.0f} mm "
          f"({scatter['rating']}) -- observed scatter outranks the "
          f"receiver's self-report")


def main():
    traverse()
    levelling()
    curve()
    transformation()
    gnss()
    print("\nPreliminary screening only -- stated assumptions and "
          "placeholder screens, replace with the project "
          "specification.")


if __name__ == "__main__":
    main()
