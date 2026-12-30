"""App: road-sign screening demo (legibility distance, bilingual
panel sizing, guide-sign advance placement, VMS reading time).

Usage: python examples/signage_app.py

All scenario numbers are ILLUSTRATIVE inputs chosen to show the
arithmetic -- they are not measurements from any Saudi road or sign,
and every coefficient in muroorkit.signage is a stated placeholder
to calibrate locally (legibility trials with the actual font and
sheeting, reading-time and lane-change observation, and the
governing sign requirements) before any real decision.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.signage import (
    bilingual_letter_height_for_panel,
    bilingual_sign_size,
    guide_sign_advance_distance,
    guide_sign_placement_audit,
    letter_height_needed,
    sign_legibility_distance,
    vms_message_capacity,
    vms_reading_time,
)


def legibility():
    print("== Sign legibility distance (illustrative) ==")
    clear = sign_legibility_distance(300, speed_kmh=90,
                                     required_reading_time_s=4)
    print(f"  300 mm letters, clear day, reference viewer: legible "
          f"at {clear['legibility_distance_m']:.0f} m, a "
          f"{clear['reading_window_s']:.1f} s window at 90 km/h "
          f"({clear['rating']})")
    hard = sign_legibility_distance(
        300, speed_kmh=120, condition="glare_or_dust",
        viewer="older_driver", required_reading_time_s=4)
    print(f"  The same sign for an older driver in glare/dust at "
          f"120 km/h: legible at {hard['legibility_distance_m']:.0f} "
          f"m, only {hard['reading_window_s']:.1f} s to read "
          f"({hard['rating']}) -- the fair-weather number flatters "
          f"it by nearly half")
    needed = letter_height_needed(
        speed_kmh=120, reading_time_s=4, condition="glare_or_dust",
        viewer="older_driver", existing_letter_height_mm=300)
    print(f"  Four seconds at 120 km/h for that driver needs "
          f"{needed['letter_height_needed_mm']:.0f} mm letters, "
          f"{needed['letter_height_shortfall_mm']:.0f} mm more than "
          f"the existing sign -- a panel-size conversation, not a "
          f"font tweak")


def bilingual():
    print("\n== Bilingual sign sizing (illustrative) ==")
    riyadh = bilingual_sign_size("الرياض", "Riyadh", 300,
                                 max_panel_width_m=3.0,
                                 max_panel_height_m=1.5)
    print(f"  Riyadh / الرياض at 300 mm English letters "
          f"({riyadh['arabic_letter_height_mm']:.0f} mm Arabic): "
          f"Arabic line {riyadh['arabic_line_width_m']:.2f} m, "
          f"English line {riyadh['english_line_width_m']:.2f} m, so "
          f"{riyadh['governing_script']} governs the width; panel "
          f"{riyadh['panel_width_m']:.2f} x "
          f"{riyadh['panel_height_m']:.2f} m ({riyadh['rating']})")
    airport = bilingual_sign_size(
        "المطار", "King Khalid International Airport", 300)
    print(f"  A long English name over a short Arabic one needs a "
          f"{airport['panel_width_m']:.1f} m panel at the same "
          f"letter height -- shrinking the Arabic line would not "
          f"narrow it at all")
    inverse = bilingual_letter_height_for_panel(
        "الرياض", "Riyadh", 3.0, 1.5, min_letter_height_mm=450)
    print(f"  The 3.0 x 1.5 m panel holds at most "
          f"{inverse['max_letter_height_mm']:.0f} mm letters, "
          f"limited by {inverse['limiting_dimension']} -- widening "
          f"it buys no legibility.  Against a 450 mm legible "
          f"minimum it is "
          f"{inverse['letter_height_shortfall_mm']:.0f} mm short "
          f"({inverse['rating']})")


def placement():
    print("\n== Guide sign advance placement (illustrative) ==")
    r = guide_sign_advance_distance(100, lane_changes_needed=2,
                                    exit_speed_kmh=50)
    print(f"  Exit at 100 km/h, two lane changes, slowing to "
          f"50 km/h: reading/decision "
          f"{r['reading_and_decision_distance_m']:.0f} m + "
          f"manoeuvre {r['manoeuvre_distance_m']:.0f} m + braking "
          f"{r['braking_distance_m']:.0f} m = "
          f"{r['total_advance_distance_m']:.0f} m, so place the "
          f"advance sign {r['recommended_advance_distance_m']:.0f} "
          f"m before the gore")
    audit = guide_sign_placement_audit(
        300, 100, lane_changes_needed=2, exit_speed_kmh=50)
    print(f"  An existing sign at 300 m is "
          f"{audit['shortfall_m']:.0f} m short ({audit['rating']}): "
          f"it affords {audit['max_lane_changes_that_fit']} of the "
          f"two lane changes, which is how late swerves across the "
          f"gore happen -- bigger letters cannot fix a sign that "
          f"is too close")


def vms():
    print("\n== Variable message sign reading time (illustrative) ==")
    message = ["ACCIDENT AHEAD", "USE EXIT 12"]
    r = vms_reading_time(message, speed_kmh=120,
                         letter_height_mm=450, phase_dwell_s=2.0)
    print(f"  Two-phase message, {r['words']} words: "
          f"{r['reading_time_s']:.1f} s to read against a "
          f"{r['available_reading_time_s']:.1f} s window (450 mm "
          f"letters at 120 km/h), {r['reading_time_utilization']:.0%}"
          f" used ({r['rating']}); each phase must stay up at "
          f"least {r['min_phase_dwell_needed_s']:.1f} s")
    late = vms_reading_time(message, speed_kmh=120,
                            letter_height_mm=450,
                            finish_before_sign_distance_m=50)
    print(f"  Require reading to finish 50 m before the sign and "
          f"the same message fails ({late['rating']}): it would "
          f"need {late['required_legibility_distance_m']:.0f} m of "
          f"legibility")
    capacity = vms_message_capacity(120, letter_height_mm=450,
                                    phases=2, target_words=8)
    print(f"  That sign in two phases holds "
          f"{capacity['max_words']} words at 120 km/h "
          f"({capacity['governing_limit']} governs); an 8-word "
          f"message needs "
          f"{capacity['target_letter_height_needed_mm']:.0f} mm "
          f"letters -- take that to the supplier instead of "
          f"trimming the safety message")


def main():
    legibility()
    bilingual()
    placement()
    vms()
    print("\nPreliminary screening only -- stated assumptions and "
          "placeholder coefficients, calibrate locally.")


if __name__ == "__main__":
    main()
