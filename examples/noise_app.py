"""App: traffic-noise screening demo (Leq from volume / speed /
distance, barrier insertion loss, horn noise, mosque / school
receptor screen).

Usage: python examples/noise_app.py

All scenario numbers are ILLUSTRATIVE inputs chosen to show the
arithmetic -- they are not measurements from any Saudi road,
mosque or school, and every coefficient in muroorkit.noise is a
stated placeholder to calibrate locally (sound-level surveys at
the receptor, classified counts, speed and horn surveys in the
sensitive period, and the governing noise requirement) before any
real decision.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.noise import (
    barrier_height_needed,
    barrier_insertion_loss,
    horn_budget,
    horn_noise,
    noise_setback_needed,
    sensitive_receptor_road_screen,
    time_weighted_leq,
    traffic_leq,
)


def traffic():
    print("== Traffic Leq from volume, speed, distance (illustrative) ==")
    r = traffic_leq(2000, 80, 30, heavy_share=0.10,
                    background_leq_db=50)
    c = r["components_db"]
    print(f"  2,000 veh/h at 80 km/h, 10% heavy, 30 m away: "
          f"{r['traffic_leq_db']:.1f} dB(A) Leq "
          f"({r['combined_leq_db']:.1f} with background)")
    print(f"  Built up from the 65 dB reference: volume "
          f"{c['volume_term_db']:+.1f}, speed {c['speed_term_db']:+.1f}, "
          f"heavy {c['heavy_term_db']:+.1f}, distance "
          f"{c['distance_term_db']:+.1f} dB")
    print(f"  Levers: halving speed -> "
          f"{r['leq_if_speed_halved_db']:.1f} dB(A); doubling "
          f"distance -> {r['leq_if_distance_doubled_db']:.1f}; "
          f"doubling volume -> {r['leq_if_volume_doubled_db']:.1f} "
          f"(speed is the strong lever, volume the weak one)")
    inverse = noise_setback_needed(
        2000, 80, 55, current_distance_m=30,
        max_available_setback_m=100, background_leq_db=45)
    print(f"  To reach 55 dB(A) by distance alone needs "
          f"{inverse['setback_needed_m']:,.0f} m of setback, but "
          f"only {inverse['max_available_setback_m']:.0f} m is "
          f"available ({inverse['rating']}); at the current 30 m "
          f"the road could carry "
          f"{inverse['max_volume_at_current_distance_veh_per_h']} "
          f"veh/h or run at "
          f"{inverse['max_speed_at_current_distance_kmh']:.0f} km/h")
    day = time_weighted_leq([72, 52], [60, 23 * 60])
    print(f"  One loud hour at 72 dB(A) in a 52 dB(A) day averages "
          f"to {day['leq_db']:.1f} dB(A) over 24 h -- screen the "
          f"sensitive hour itself, not the daily average")


def barrier():
    print("\n== Noise barrier insertion loss (illustrative) ==")
    r = barrier_insertion_loss(3, 10, 10, level_without_barrier_db=70)
    print(f"  3 m barrier, 10 m from traffic and 10 m from the "
          f"receptor: line of sight at the barrier is "
          f"{r['line_of_sight_height_at_barrier_m']:.1f} m, path "
          f"difference {r['path_difference_m']:.2f} m, insertion "
          f"loss {r['insertion_loss_db']:.1f} dB "
          f"(70 -> {r['level_with_barrier_db']:.1f} dB(A), "
          f"{r['rating']})")
    gappy = barrier_insertion_loss(3, 10, 10, gap_share=0.10)
    print(f"  The same barrier with 10% of its length open "
          f"(accesses, ends, damage): only "
          f"{gappy['insertion_loss_db']:.1f} dB, and no height "
          f"beats {gappy['max_possible_with_this_gap_share_db']:.0f} "
          f"dB until the gaps close")
    upper = barrier_insertion_loss(3, 10, 10, receptor_height_m=7.5)
    print(f"  For a third-floor receptor the barrier does not "
          f"break the line of sight: "
          f"{upper['insertion_loss_db']:.0f} dB ({upper['rating']})")
    needed = barrier_height_needed(10, 10, 10, barrier_length_m=200,
                                   unit_cost_per_m_length_per_m_height=800)
    print(f"  10 dB needs a {needed['barrier_height_needed_m']:.2f} m "
          f"barrier here; 200 m of it at the stated unit cost is "
          f"~SAR {needed['programme_cost']:,.0f}")
    stuck = barrier_height_needed(12, 10, 10, gap_share=0.10)
    print(f"  12 dB with that 10% gap: feasible {stuck['feasible']} "
          f"-- at most "
          f"{stuck['max_achievable_insertion_loss_db']:.1f} dB is "
          f"reachable, so spend on closing gaps, not height")


def horns():
    print("\n== Horn noise (illustrative) ==")
    r = horn_noise(60, 50, traffic_leq_db=65)
    print(f"  60 one-second horns/h at 50 m: each horn peaks at "
          f"{r['horn_lmax_db']:.0f} dB(A), their Leq is "
          f"{r['horn_leq_db']:.0f} dB(A), and they lift the "
          f"combined level {r['increase_over_without_horns_db']:.0f} "
          f"dB over traffic alone")
    rare = horn_noise(1, 50, horn_duration_s=0.5)
    print(f"  Even one half-second horn an hour peaks at "
          f"{rare['horn_lmax_db']:.0f} dB(A) while its Leq is only "
          f"{rare['horn_leq_db']:.0f} dB(A) ({rare['rating']}) -- "
          f"occupants hear events, not averages")
    budget = horn_budget(65, 50, other_leq_db=60, horns_per_hour=60)
    print(f"  A 65 dB(A) target at 50 m, with 60 dB(A) of traffic "
          f"and background, allows "
          f"{budget['max_horns_per_hour']} one-second horns/h; at "
          f"60 horns/h each could last "
          f"{budget['max_horn_duration_s_at_stated_rate']:.1f} s")


def receptors():
    print("\n== Mosque / school receptor screen (illustrative) ==")
    school = sensitive_receptor_road_screen(
        "school", 1500, 60, 25, heavy_share=0.05,
        background_leq_db=48, horns_per_hour=20, horn_duration_s=0.5,
        horn_distance_m=25, barrier_height_m=3,
        source_to_barrier_m=8, barrier_to_receptor_m=17,
        occupants=600, exposure_hours=6)
    print(f"  School in lesson hours, 1,500 veh/h at 60 km/h, 25 m "
          f"away, 3 m barrier, 20 short horns/h at the gate: "
          f"traffic {school['traffic_leq_db']:.0f} dB(A), barrier "
          f"-{school['barrier_insertion_loss_db']:.0f} dB, horns "
          f"{school['horn_leq_db']:.0f} dB(A) Leq "
          f"(peaks {school['horn_lmax_db']:.0f})")
    print(f"  Combined outdoors "
          f"{school['combined_outdoor_leq_db']:.0f} dB(A) against a "
          f"{school['outdoor_screen_db']:.0f} screen, indoors "
          f"{school['indoor_leq_db']:.0f} against "
          f"{school['indoor_screen_db']:.0f} ({school['rating']}); "
          f"mitigation needed {school['mitigation_needed_db']:.0f} "
          f"dB, and a taller barrier cannot supply it "
          f"({school['barrier_height_rating']}) -- gate horns and "
          f"facade insulation are the levers left")
    mosque = sensitive_receptor_road_screen(
        "mosque", 800, 40, 30, horns_per_hour=300, horn_distance_m=15,
        barrier_height_m=3, source_to_barrier_m=10,
        barrier_to_receptor_m=20, occupants=500, exposure_hours=1)
    print(f"  Mosque at prayer peak with 300 horns/h at a gate "
          f"15 m away: combined "
          f"{mosque['combined_outdoor_leq_db']:.0f} dB(A) outdoors, "
          f"{mosque['indoor_leq_db']:.0f} indoors "
          f"({mosque['rating']}); a taller road barrier cannot fix "
          f"it ({mosque['barrier_height_rating']}) -- the horns "
          f"are the problem, not the traffic flow")
    quiet = sensitive_receptor_road_screen(
        "mosque", 300, 40, 60, background_leq_db=45,
        facade_insulation_db=25)
    print(f"  The same receptor type on a quiet street, 60 m back: "
          f"{quiet['combined_outdoor_leq_db']:.0f} dB(A) outdoors, "
          f"{quiet['indoor_leq_db']:.0f} indoors ({quiet['rating']})")


def main():
    traffic()
    barrier()
    horns()
    receptors()
    print("\nPreliminary screening only -- stated assumptions and "
          "placeholder coefficients, calibrate locally.")


if __name__ == "__main__":
    main()
