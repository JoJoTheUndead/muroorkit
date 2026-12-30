"""Hard tests for muroorkit.materials_roads: exact values, inverse
round trips, monotonicity, edge cases, validation, seeded fuzz."""
import math
import random

import pytest

from muroorkit.materials_roads import (
    EQUIVISCOUS_RANGE_CST,
    MARSHALL_SCREEN,
    MIN_VMA_BY_NMAS_MM,
    aggregate_gradation,
    asphalt_mix_screen,
    asphalt_volumetrics,
    bitumen_temperature_for_viscosity,
    bitumen_temperature_viscosity_screen,
    bitumen_viscosity_at_temperature,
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
BINDER_POINTS = ((135, 400), (165, 100))


# ------------------------------------------------------- asphalt volumetrics
def test_volumetrics_exact():
    # Gmb 2.35, Gmm 2.45, Pb 5%, Gsb 2.65:
    # Va = 100(1-2.35/2.45) = 4.082, VMA = 100-2.35*95/2.65
    # = 15.755, Vbe = 11.673, VFA = 100*11.673/15.755 = 74.093.
    r = asphalt_volumetrics(2.35, 2.45, 5.0, 2.65,
                            binder_specific_gravity=1.03,
                            aggregate_effective_specific_gravity=2.70,
                            nominal_max_aggregate_size_mm=19.0)
    assert r["air_voids_percent"] == pytest.approx(4.082, abs=0.001)
    assert r["vma_percent"] == pytest.approx(15.755, abs=0.001)
    assert r["effective_binder_volume_percent"] == pytest.approx(
        11.673, abs=0.001)
    assert r["vfa_percent"] == pytest.approx(74.093, abs=0.001)
    assert r["aggregate_percent"] == 95.0
    assert r["compacted_density_kg_per_m3"] == 2350.0
    # Total binder volume Gmb*Pb/Gb; absorbed binder
    # Pba = 100*1.03*(2.70-2.65)/(2.70*2.65) = 0.720% of aggregate,
    # effective content Pbe = 5 - 0.720*0.95 = 4.316%.
    assert r["total_binder_volume_percent"] == pytest.approx(
        2.35 * 5 / 1.03, abs=0.001)
    assert r["absorbed_binder_percent_of_aggregate"] == \
        pytest.approx(0.720, abs=0.001)
    assert r["effective_binder_content_percent"] == pytest.approx(
        4.316, abs=0.001)
    # Stated 19 mm NMAS table: min VMA 13%, margin 2.755.
    assert r["min_vma_percent"] == MIN_VMA_BY_NMAS_MM[19.0] == 13.0
    assert r["vma_margin_percent"] == pytest.approx(2.755, abs=0.001)
    assert r["air_voids_within_tolerance"] is True
    assert r["vma_meets_minimum"] is True
    assert r["vfa_within_range"] is True
    assert r["rating"] == "volumetrics_pass_screen"
    assert r["screening_only"] is True


def test_volumetrics_failure_modes():
    # Over-compacted / over-asphalted: Va under 1% is the
    # rutting-and-bleeding screen failure, named as such.
    dense = asphalt_volumetrics(2.43, 2.45, 5.0, 2.65)
    assert dense["air_voids_percent"] == pytest.approx(0.816,
                                                       abs=0.001)
    assert dense["rating"] == \
        "air_voids_below_target_rutting_bleeding_risk"
    # Under-compacted: Va 8.16% ages and ravels.
    open_mix = asphalt_volumetrics(2.25, 2.45, 5.0, 2.65)
    assert open_mix["rating"] == \
        "air_voids_above_target_ageing_ravelling_risk"
    # Low aggregate gravity squeezes VMA under the stated minimum.
    tight = asphalt_volumetrics(2.35, 2.45, 5.0, 2.45,
                                min_vma_percent=13.0)
    assert tight["vma_percent"] == pytest.approx(
        100 - 2.35 * 95 / 2.45, abs=0.001)
    assert tight["rating"] == \
        "vma_below_minimum_not_enough_room_for_binder"
    # Roomy aggregate skeleton at target Va fills past the VFA band.
    fat = asphalt_volumetrics(2.35, 2.45, 5.0, 2.80)
    assert fat["vfa_percent"] > 75
    assert fat["rating"] == "vfa_above_range_fat_mix"
    # Screens can be switched off explicitly, not silently.
    unscreened = asphalt_volumetrics(
        2.43, 2.45, 5.0, 2.65, target_air_voids_percent=None,
        vfa_range_percent=None)
    assert unscreened["air_voids_within_tolerance"] is None
    assert unscreened["rating"] == "volumetrics_pass_screen"
    # No binder gravity supplied: no invented absorbed binder.
    assert unscreened["absorbed_binder_percent_of_aggregate"] is None
    assert unscreened["total_binder_volume_percent"] is None


def test_volumetrics_monotonicity_and_inverse():
    base = asphalt_volumetrics(2.35, 2.45, 5.0, 2.65)
    # Denser specimen at same Gmm: fewer air voids, higher VFA.
    denser = asphalt_volumetrics(2.38, 2.45, 5.0, 2.65)
    assert denser["air_voids_percent"] < base["air_voids_percent"]
    assert denser["vfa_percent"] > base["vfa_percent"]
    # More binder (less aggregate) at same gravities: higher VMA.
    richer = asphalt_volumetrics(2.35, 2.45, 6.0, 2.65)
    assert richer["vma_percent"] > base["vma_percent"]
    # Inverse: 4% air voids on Gmm 2.45 needs Gmb 2.352 (96% Rice),
    # and feeding it back returns exactly 4% air voids.
    need = required_gmb_for_air_voids(2.45, 4.0)
    assert need["required_gmb"] == pytest.approx(2.352, abs=1e-4)
    assert need["percent_of_gmm"] == 96.0
    fed = asphalt_volumetrics(need["required_gmb"], 2.45, 5.0, 2.65)
    assert fed["air_voids_percent"] == pytest.approx(4.0, abs=0.001)
    assert required_gmb_for_air_voids(2.45, 0)["required_gmb"] == 2.45


# ------------------------------------------------------------------ Marshall
def test_marshall_exact_and_presets():
    r = marshall_stability_screen(12.0, 3.0, air_voids_percent=4.1,
                                  vfa_percent=74.1)
    assert r["corrected_stability_kn"] == 12.0
    assert r["min_stability_kn"] == \
        MARSHALL_SCREEN["heavy"]["min_stability_kn"] == 8.01
    assert r["stability_margin_kn"] == pytest.approx(3.99, abs=0.001)
    assert r["marshall_quotient_kn_per_mm"] == 4.0
    assert r["compaction_blows_per_side"] == 75
    assert r["rating"] == "marshall_pass_screen"
    # Lab correction factor scales stability and quotient, not flow.
    corrected = marshall_stability_screen(12.0, 3.0,
                                          correction_factor=0.9)
    assert corrected["corrected_stability_kn"] == pytest.approx(10.8)
    assert corrected["marshall_quotient_kn_per_mm"] == pytest.approx(
        3.6)
    # Same specimen passes light traffic, fails heavy stability.
    assert marshall_stability_screen(
        4.0, 3.0, traffic_level="light")["rating"] == \
        "marshall_pass_screen"
    assert marshall_stability_screen(4.0, 3.0)["rating"] == \
        "stability_below_screen"
    # Every preset is usable and self-consistent at its own limits.
    for level, preset in MARSHALL_SCREEN.items():
        at_limit = marshall_stability_screen(
            preset["min_stability_kn"],
            sum(preset["flow_mm"]) / 2, traffic_level=level)
        assert at_limit["rating"] == "marshall_pass_screen"


def test_marshall_failure_modes():
    # Strong but plastic: flow above the heavy band fails despite
    # stability, and the quotient exposes it.
    plastic = marshall_stability_screen(15.0, 5.0)
    assert plastic["stability_meets_screen"] is True
    assert plastic["flow_within_range"] is False
    assert plastic["rating"] == "flow_above_range_plastic_mix"
    assert plastic["marshall_quotient_kn_per_mm"] == 3.0
    brittle = marshall_stability_screen(15.0, 1.5)
    assert brittle["rating"] == "flow_below_range_brittle_mix"
    # Volumetrics supplied from the mix screen can fail a specimen
    # that passes stability and flow.
    assert marshall_stability_screen(
        12.0, 3.0, air_voids_percent=6.0)["rating"] == \
        "air_voids_outside_screen"
    assert marshall_stability_screen(
        12.0, 3.0, vfa_percent=80.0)["rating"] == \
        "vfa_outside_screen"
    # Governing-spec overrides replace the stated presets.
    custom = marshall_stability_screen(7.0, 3.0, min_stability_kn=6.0)
    assert custom["rating"] == "marshall_pass_screen"
    # Quotient rises with stability and falls with flow.
    assert marshall_stability_screen(12, 2.5)[
        "marshall_quotient_kn_per_mm"] > marshall_stability_screen(
            12, 3.5)["marshall_quotient_kn_per_mm"]


# ----------------------------------------------------------------- gradation
def test_gradation_exact():
    r = aggregate_gradation(SIEVES, PASSING, lower_limits_percent=LOWER,
                            upper_limits_percent=UPPER)
    rows = r["sieves"]
    assert [row["sieve_mm"] for row in rows] == SIEVES
    # Retained on each sieve is the drop in passing; retained plus
    # pan closes the mass balance at 100%.
    assert [row["percent_retained_on_sieve"] for row in rows] == \
        [0, 5, 13, 14, 23, 13, 10, 7, 6, 4, 2]
    assert sum(row["percent_retained_on_sieve"] for row in rows) \
        + r["pan_percent"] == pytest.approx(100.0)
    assert rows[4]["cumulative_percent_retained"] == 55.0
    # First sieve retaining >10% cumulatively is 12.5 mm (18%), so
    # NMAS is one size up: 19 mm.
    assert r["nominal_max_aggregate_size_mm"] == 19
    # FM: cumulative retained on 4.75..0.15 mm sums to 472 -> 4.72.
    assert r["fineness_modulus"] == pytest.approx(4.72, abs=0.001)
    assert r["sieves_checked"] == len(SIEVES)
    assert r["sieves_outside_envelope"] == 0
    assert r["max_deviation_outside_envelope_percent"] == 0.0
    assert r["rating"] == "gradation_within_envelope"
    # Deviation from envelope midpoints, averaged by hand.
    expected = sum(abs(p - (lo + hi) / 2)
                   for p, lo, hi in zip(PASSING, LOWER, UPPER)) \
        / len(PASSING)
    assert r["mean_abs_deviation_from_target_percent"] == \
        pytest.approx(expected, abs=0.001)


def test_gradation_outside_and_unordered():
    coarse = list(PASSING)
    coarse[1] = 85  # 19 mm passing below the 90% lower limit
    r = aggregate_gradation(SIEVES, coarse, lower_limits_percent=LOWER,
                            upper_limits_percent=UPPER)
    assert r["rating"] == "gradation_outside_envelope"
    assert r["sieves_outside_envelope"] == 1
    assert r["max_deviation_outside_envelope_percent"] == 5.0
    # Input order does not matter; envelope entries follow the
    # input order and are matched back to their sieves.
    order = list(reversed(range(len(SIEVES))))
    shuffled = aggregate_gradation(
        [SIEVES[i] for i in order], [PASSING[i] for i in order],
        lower_limits_percent=[LOWER[i] for i in order],
        upper_limits_percent=[UPPER[i] for i in order])
    assert shuffled["rating"] == "gradation_within_envelope"
    assert [row["sieve_mm"] for row in shuffled["sieves"]] == SIEVES
    # No envelope: arithmetic still reported, no invented verdict.
    bare = aggregate_gradation(SIEVES, PASSING)
    assert bare["rating"] == "no_envelope_supplied"
    assert bare["sieves_checked"] == 0
    assert bare["max_deviation_outside_envelope_percent"] is None
    # Partial sieve set: FM withheld rather than faked; a stack
    # whose coarsest sieve already retains >10% has NMAS above it.
    partial = aggregate_gradation([19, 9.5, 4.75], [80, 50, 30])
    assert partial["fineness_modulus"] is None
    assert partial["nominal_max_aggregate_size_mm"] is None
    # Nothing retained anywhere: NMAS is the finest sieve supplied.
    all_passing = aggregate_gradation([19, 9.5], [100, 100])
    assert all_passing["nominal_max_aggregate_size_mm"] == 9.5
    assert all_passing["pan_percent"] == 100.0


def test_blend_gradation_exact():
    # 60% coarse stockpile + 40% fine stockpile, by mass.
    coarse = [100, 90, 60, 40, 15, 8, 5, 3, 2, 1, 0.5]
    fine = [100, 100, 100, 95, 85, 65, 45, 30, 18, 10, 6]
    r = blend_gradation(SIEVES, [coarse, fine], [0.6, 0.4],
                        lower_limits_percent=LOWER,
                        upper_limits_percent=UPPER)
    expected = [round(0.6 * c + 0.4 * f, 3)
                for c, f in zip(coarse, fine)]
    assert r["blended_percent_passing"] == expected
    assert r["proportions"] == [0.6, 0.4]
    # A single stockpile at share 1 reproduces itself.
    single = blend_gradation(SIEVES, [PASSING], [1.0])
    assert single["blended_percent_passing"] == \
        [float(p) for p in PASSING]
    # Shifting share toward the fine stockpile never coarsens the
    # blend on any sieve.
    finer = blend_gradation(SIEVES, [coarse, fine], [0.4, 0.6])
    assert all(f >= c for f, c in zip(
        finer["blended_percent_passing"],
        r["blended_percent_passing"]))


# ------------------------------------------------------------ concrete joints
def test_joint_spacing_exact():
    # 200 mm slab: 24 * 0.2 = 4.8 m governs, under the 6 m cap.
    r = concrete_joint_spacing(200)
    assert r["max_spacing_by_thickness_m"] == pytest.approx(4.8)
    assert r["recommended_spacing_m"] == 4.8
    assert r["governing_rule"] == "thickness_factor"
    assert r["spacing_to_thickness_ratio"] == 24.0
    # Thermal opening: 10e-6 * 30 C * 4800 mm = 1.44 mm.
    assert r["joint_opening_mm"] == pytest.approx(1.44, abs=0.001)
    # A 300 mm slab would screen at 7.2 m by thickness; cap binds.
    thick = concrete_joint_spacing(300)
    assert thick["recommended_spacing_m"] == 6.0
    assert thick["governing_rule"] == "spacing_cap"
    # A 3.65 m wide lane caps panels at 1.25 * 3.65 = 4.56 m,
    # rounded down to 4.5 m so the ratio rule still holds.
    lane = concrete_joint_spacing(250, slab_width_m=3.65)
    assert lane["governing_rule"] == "length_width_ratio"
    assert lane["recommended_spacing_m"] == 4.5
    assert lane["length_width_ratio"] <= 1.25


def test_joint_spacing_panels_sealant_and_proposal():
    # 100 m road at 6.0 m recommended: 17 panels of 5.882 m,
    # 16 internal transverse joints, opening on the actual panel.
    r = concrete_joint_spacing(250, road_length_m=100,
                               joint_width_mm=10)
    assert r["recommended_spacing_m"] == 6.0
    assert r["panels"] == 17
    assert r["actual_panel_length_m"] == pytest.approx(100 / 17,
                                                       abs=0.001)
    assert r["internal_transverse_joints"] == 16
    assert r["joint_opening_mm"] == pytest.approx(
        10e-6 * 30 * (100 / 17) * 1000, abs=0.001)
    # Sealant: 1.765 mm opening in a 10 mm joint is 17.6% strain,
    # inside the stated 25% capability; required width rounds up.
    assert r["sealant_strain_share"] == pytest.approx(0.1765,
                                                      abs=0.001)
    assert r["sealant_within_movement_capability"] is True
    assert r["required_joint_width_mm"] == 8
    narrow = concrete_joint_spacing(250, road_length_m=100,
                                    joint_width_mm=5)
    assert narrow["sealant_within_movement_capability"] is False
    # Shrinkage stated explicitly adds to thermal contraction:
    # (0.0003 + 0.0004) * 6000 mm = 4.2 mm.
    shrunk = concrete_joint_spacing(250, shrinkage_strain=0.0004)
    assert shrunk["joint_opening_mm"] == pytest.approx(4.2,
                                                       abs=0.001)
    # Proposed spacing checked against the same screen.
    assert concrete_joint_spacing(
        250, proposed_spacing_m=5.5)["proposed_within_screen"] is True
    over = concrete_joint_spacing(250, proposed_spacing_m=7.5)
    assert over["proposed_within_screen"] is False
    assert over["rating"] == "proposed_spacing_exceeds_screen"
    # Thicker slab never screens at a shorter spacing.
    spacings = [concrete_joint_spacing(h)["recommended_spacing_m"]
                for h in (150, 200, 250, 300, 400)]
    assert spacings == sorted(spacings)


# ------------------------------------------------- bitumen temperature-viscosity
def test_bitumen_viscosity_exact():
    # Walther fit through (135 C, 400 cSt) and (165 C, 100 cSt)
    # reproduces both points and gives 188.98 cSt at 150 C.
    for temp, nu in BINDER_POINTS:
        got = bitumen_viscosity_at_temperature(temp, BINDER_POINTS)
        assert got["viscosity_cst"] == pytest.approx(nu, abs=0.01)
        assert got["extrapolating_beyond_reference_range"] is False
    mid = bitumen_viscosity_at_temperature(150, BINDER_POINTS)
    assert mid["viscosity_cst"] == pytest.approx(188.98, abs=0.05)
    # Hotter is thinner, by a lot: +/-10 C brackets the value.
    assert mid["viscosity_if_10c_hotter_cst"] < mid["viscosity_cst"] \
        < mid["viscosity_if_10c_cooler_cst"]
    # Outside the measured range is flagged, not hidden.
    hot = bitumen_viscosity_at_temperature(185, BINDER_POINTS)
    assert hot["extrapolating_beyond_reference_range"] is True
    assert hot["viscosity_cst"] < 100


def test_bitumen_inverse_and_equiviscous():
    # Inverse round trip: temperature for 170 cSt, fed back,
    # returns 170 cSt.
    inv = bitumen_temperature_for_viscosity(170, BINDER_POINTS)
    assert inv["temperature_c"] == pytest.approx(152.33, abs=0.05)
    fed = bitumen_viscosity_at_temperature(inv["temperature_c"],
                                           BINDER_POINTS)
    assert fed["viscosity_cst"] == pytest.approx(170, abs=0.5)
    # Mixing band 150-190 cSt -> 149.88 to 155.17 C, midpoint
    # (170 cSt) at 152.33 C; compaction 250-310 -> cooler range.
    mixing = equiviscous_temperature_range(BINDER_POINTS, "mixing")
    assert mixing["viscosity_range_cst"] == \
        EQUIVISCOUS_RANGE_CST["mixing"]
    assert mixing["temperature_range_c"][0] == pytest.approx(
        149.88, abs=0.05)
    assert mixing["temperature_range_c"][1] == pytest.approx(
        155.17, abs=0.05)
    assert mixing["midpoint_temperature_c"] == pytest.approx(
        152.33, abs=0.05)
    compaction = equiviscous_temperature_range(BINDER_POINTS,
                                               "compaction")
    assert compaction["temperature_range_c"][1] < \
        mixing["temperature_range_c"][0]
    assert compaction["midpoint_temperature_c"] == pytest.approx(
        141.82, abs=0.05)
    # Custom band overrides the stated equiviscous presets.
    custom = equiviscous_temperature_range(
        BINDER_POINTS, viscosity_range_cst=(100, 400))
    assert custom["temperature_range_c"] == pytest.approx(
        (135.0, 165.0), abs=0.05)


def test_bitumen_screen_outcomes():
    ok = bitumen_temperature_viscosity_screen(152, BINDER_POINTS)
    assert ok["within_range"] is True
    assert ok["rating"] == "within_equiviscous_range"
    # Cold plant: binder too thick to coat, heat up to midpoint.
    cold = bitumen_temperature_viscosity_screen(140, BINDER_POINTS)
    assert cold["rating"] == "too_viscous_heat_up"
    assert cold["temperature_adjustment_to_midpoint_c"] == \
        pytest.approx(12.33, abs=0.05)
    # Overheated: too thin, cool down (negative adjustment).
    hot = bitumen_temperature_viscosity_screen(170, BINDER_POINTS)
    assert hot["rating"] == "too_thin_cool_down"
    assert hot["temperature_adjustment_to_midpoint_c"] < 0
    # The same 152 C that mixes fine is too hot to compact by the
    # stated compaction band -- process matters.
    paving = bitumen_temperature_viscosity_screen(
        152, BINDER_POINTS, process="compaction")
    assert paving["rating"] == "too_thin_cool_down"


# ----------------------------------------------------------------- integrated
def test_asphalt_mix_screen_integrated():
    r = asphalt_mix_screen(
        2.35, 2.45, 5.0, 2.65, 12.0, 3.0,
        binder_specific_gravity=1.03,
        aggregate_effective_specific_gravity=2.70,
        nominal_max_aggregate_size_mm=19.0,
        gradation={"sieve_sizes_mm": SIEVES,
                   "percent_passing": PASSING,
                   "lower_limits_percent": LOWER,
                   "upper_limits_percent": UPPER})
    assert r["rating"] == "mix_passes_all_screens"
    assert r["failing_screens"] == []
    assert r["marshall"]["air_voids_percent"] == \
        r["volumetrics"]["air_voids_percent"]
    # Weak specimen fails Marshall only; volumetrics still pass.
    weak = asphalt_mix_screen(2.35, 2.45, 5.0, 2.65, 6.0, 3.0)
    assert weak["failing_screens"] == ["marshall"]
    assert weak["gradation"] is None
    # Out-of-envelope gradation is named separately.
    coarse = list(PASSING)
    coarse[1] = 85
    bad_grad = asphalt_mix_screen(
        2.35, 2.45, 5.0, 2.65, 12.0, 3.0,
        gradation={"sieve_sizes_mm": SIEVES,
                   "percent_passing": coarse,
                   "lower_limits_percent": LOWER,
                   "upper_limits_percent": UPPER})
    assert bad_grad["failing_screens"] == ["gradation"]


# --------------------------------------------------------------- validation
def test_validation():
    bad_calls = [
        lambda: asphalt_volumetrics(2.50, 2.45, 5.0, 2.65),  # Gmb>Gmm
        lambda: asphalt_volumetrics(2.35, 2.45, 0, 2.65),
        lambda: asphalt_volumetrics(2.35, 2.45, 105, 2.65),
        lambda: asphalt_volumetrics(2.35, 2.45, 5.0, 0),
        lambda: asphalt_volumetrics(
            2.35, 2.45, 5.0, 2.65,
            aggregate_effective_specific_gravity=2.70),  # needs Gb
        lambda: asphalt_volumetrics(
            2.35, 2.45, 5.0, 2.65, binder_specific_gravity=1.03,
            aggregate_effective_specific_gravity=2.60),  # Gse < Gsb
        lambda: asphalt_volumetrics(
            2.35, 2.45, 5.0, 2.65, min_vma_percent=13,
            nominal_max_aggregate_size_mm=19.0),  # both VMA inputs
        lambda: asphalt_volumetrics(
            2.35, 2.45, 5.0, 2.65,
            nominal_max_aggregate_size_mm=16.0),  # not in table
        lambda: asphalt_volumetrics(True, 2.45, 5.0, 2.65),
        lambda: asphalt_volumetrics(float("inf"), 2.45, 5.0, 2.65),
        lambda: required_gmb_for_air_voids(2.45, 100),
        lambda: marshall_stability_screen(12, 0),
        lambda: marshall_stability_screen(-1, 3),
        lambda: marshall_stability_screen(12, 3,
                                          traffic_level="airport"),
        lambda: marshall_stability_screen(12, 3, correction_factor=0),
        lambda: aggregate_gradation([19, 9.5], [90]),  # length
        lambda: aggregate_gradation([19, 19], [90, 80]),  # repeat
        lambda: aggregate_gradation([19, 9.5], [80, 90]),  # rises
        lambda: aggregate_gradation([19, 9.5], [90, 101]),
        lambda: aggregate_gradation(
            SIEVES, PASSING, lower_limits_percent=UPPER,
            upper_limits_percent=LOWER),  # inverted envelope
        lambda: blend_gradation(SIEVES, [PASSING, PASSING],
                                [0.5, 0.4]),  # shares sum to 0.9
        lambda: blend_gradation(SIEVES, [PASSING], [50]),  # not %
        lambda: concrete_joint_spacing(0),
        lambda: concrete_joint_spacing(250, slab_width_m=-1),
        lambda: concrete_joint_spacing(250, shrinkage_strain=0.04),
        lambda: concrete_joint_spacing(250, sealant_movement_share=0),
        lambda: bitumen_viscosity_at_temperature(
            150, ((135, 100), (165, 400))),  # viscosity rises w/ T
        lambda: bitumen_viscosity_at_temperature(
            150, ((135, 400), (135, 100))),  # same temperature
        lambda: bitumen_viscosity_at_temperature(
            150, ((135, 400),)),  # one point only
        lambda: bitumen_temperature_for_viscosity(0.2, BINDER_POINTS),
        lambda: equiviscous_temperature_range(BINDER_POINTS,
                                              process="storage"),
        lambda: asphalt_mix_screen(2.35, 2.45, 5.0, 2.65, 12, 3,
                                   gradation={"sieve_sizes_mm": SIEVES}),
    ]
    for call in bad_calls:
        with pytest.raises(ValueError):
            call()


def test_seeded_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(300):
        # Volumetrics identities hold for any consistent inputs.
        gmm = rng.uniform(2.35, 2.60)
        va_target = rng.uniform(2.0, 7.0)
        gmb = gmm * (1 - va_target / 100)
        pb = rng.uniform(3.5, 6.5)
        gsb = rng.uniform(2.55, 2.85)
        v = asphalt_volumetrics(gmb, gmm, pb, gsb)
        assert v["air_voids_percent"] == pytest.approx(va_target,
                                                       abs=0.01)
        assert v["vma_percent"] == pytest.approx(
            100 - gmb * (100 - pb) / gsb, abs=0.01)
        assert v["effective_binder_volume_percent"] == \
            pytest.approx(v["vma_percent"] - v["air_voids_percent"],
                          abs=0.01)
        assert 0 <= v["vfa_percent"] <= 100
        # Random monotone gradation: retained + pan closes at 100,
        # cumulative retained never decreases coarse-to-fine.
        passing = sorted((rng.uniform(0, 100) for _ in SIEVES),
                         reverse=True)
        g = aggregate_gradation(SIEVES, passing)
        assert sum(row["percent_retained_on_sieve"]
                   for row in g["sieves"]) + g["pan_percent"] == \
            pytest.approx(100.0, abs=0.01)
        cumulative = [row["cumulative_percent_retained"]
                      for row in g["sieves"]]
        assert cumulative == sorted(cumulative)
        # Recommended joint spacing satisfies every stated rule.
        thickness = rng.uniform(120, 400)
        width = rng.uniform(2.5, 7.5)
        j = concrete_joint_spacing(thickness, slab_width_m=width,
                                   road_length_m=rng.uniform(20, 500))
        assert j["recommended_spacing_m"] <= \
            24 * thickness / 1000 + 1e-9
        assert j["recommended_spacing_m"] <= 6.0 + 1e-9
        assert j["recommended_spacing_m"] <= 1.25 * width + 1e-9
        assert j["actual_panel_length_m"] <= \
            j["recommended_spacing_m"] + 0.001
        assert j["joint_opening_mm"] == pytest.approx(
            10e-6 * 30 * j["actual_panel_length_m"] * 1000, abs=0.01)
        # Walther inverse round-trips for random binder points, and
        # viscosity falls monotonically with temperature.
        t1 = rng.uniform(110, 140)
        points = ((t1, rng.uniform(300, 700)),
                  (t1 + 30, rng.uniform(60, 160)))
        target_nu = rng.uniform(120, 320)
        temp = bitumen_temperature_for_viscosity(
            target_nu, points)["temperature_c"]
        back = bitumen_viscosity_at_temperature(
            temp, points)["viscosity_cst"]
        assert back == pytest.approx(target_nu, rel=0.01)
        temps = [t1, t1 + 15, t1 + 30]
        viscosities = [bitumen_viscosity_at_temperature(
            t, points)["viscosity_cst"] for t in temps]
        assert viscosities == sorted(viscosities, reverse=True)
        # Marshall quotient is corrected stability over flow.
        stability = rng.uniform(2, 20)
        flow = rng.uniform(1, 6)
        m = marshall_stability_screen(stability, flow)
        assert m["marshall_quotient_kn_per_mm"] == pytest.approx(
            stability / flow, abs=0.01)
        assert (m["rating"] == "marshall_pass_screen") == (
            m["stability_meets_screen"] and m["flow_within_range"])
