"""Geotechnical road screening -- CBR/pavement thickness, infinite
slope stability, settlement, sabkha soils and rockfall catchment.

Preliminary / educational screening only, in the spirit of the rest
of MuroorKit.  Every correlation, layer coefficient, scoring band,
restitution coefficient and rating threshold below is a *stated
assumption* to calibrate with site investigation (trial pits and
boreholes, laboratory CBR / consolidation / shear-strength / salt
testing, groundwater monitoring over seasons, and a rockfall source
survey), not a design standard and not an official specification of
any Saudi authority.  Nothing here designs a pavement, a slope, a
foundation treatment or a rockfall barrier; it sizes the problem,
shows which input drives the answer, and says when a proper
geotechnical design is unavoidable -- which, for sabkha and rockfall
in particular, is most of the time.

Saudi context that motivates the screens: weak and variable desert
subgrades where a handful of CBR results must be turned into a
pavement thickness before the next investigation round; road cuttings
and embankment side slopes whose shallow slips are governed by a
thin weathered layer, a perched water table after rain, and little
else (the infinite-slope case); sabkha -- salt-crusted, shallow-
groundwater flats, especially coastal -- where the ground can heave
or collapse on wetting, attack concrete and steel, and offer almost
no bearing when wet; compressible layers under high embankments
where settlement, and especially *differential* settlement, cracks
pavements long after opening; and mountain road cuttings (the
western escarpment corridors) where a catchment ditch or barrier
must be screened against the energy of the block that can actually
fall, not the average stone.

Units are explicit in argument names.  Shares are fractions in
[0, 1], not percent; quantities named ``_percent`` really are
percent.  Pure standard library.
"""
import math
from statistics import NormalDist

__all__ = [
    "LAYER_COEFFICIENTS_PER_INCH",
    "BARRIER_ENERGY_RATINGS_KJ",
    "design_cbr",
    "subgrade_resilient_modulus",
    "cbr_pavement_screen",
    "infinite_slope_stability",
    "elastic_settlement",
    "consolidation_settlement",
    "settlement_estimate",
    "sabkha_screen",
    "sabkha_treatment_quantities",
    "rockfall_energy",
    "rockfall_catchment_screen",
    "rockfall_exposure_risk",
]

# Stated AASHTO-1993-style layer coefficients (structural number per
# inch of layer).  Placeholders for the actual materials: a poor
# granular base and a good one differ by more than the subgrade does.
LAYER_COEFFICIENTS_PER_INCH = {
    "asphalt": 0.44,
    "granular_base": 0.14,
    "granular_subbase": 0.11,
}

# Stated catalogue of rockfall barrier energy ratings (kJ) used only
# to pick the next rating above a screened demand.  Real selection
# needs a tested system, its deflection, foundation and maintenance.
BARRIER_ENERGY_RATINGS_KJ = (100, 250, 500, 1000, 2000, 3000, 5000,
                             8000)

_G = 9.81                    # m/s2
_GAMMA_WATER = 9.81          # kN/m3
_MM_PER_INCH = 25.4
_MPA_PER_PSI = 0.00689476


# ---------------------------------------------------------------- helpers
def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(name, value):
    _require(isinstance(value, (int, float))
             and not isinstance(value, bool) and math.isfinite(value),
             f"{name} must be a finite number")
    return float(value)


def _positive(name, value):
    number = _finite(name, value)
    _require(number > 0, f"{name} must be > 0")
    return number


def _nonnegative(name, value):
    number = _finite(name, value)
    _require(number >= 0, f"{name} must be >= 0")
    return number


def _share(name, value, allow_zero=True):
    number = _finite(name, value)
    _require(number >= 0 if allow_zero else number > 0,
             f"{name} must be {'>= 0' if allow_zero else '> 0'} "
             "(a fraction, not %)")
    _require(number <= 1, f"{name} must be <= 1 (a fraction, not %)")
    return number


def _between(name, value, low, high, low_open=False, high_open=False):
    number = _finite(name, value)
    _require(number > low if low_open else number >= low,
             f"{name} must be {'>' if low_open else '>='} {low}")
    _require(number < high if high_open else number <= high,
             f"{name} must be {'<' if high_open else '<='} {high}")
    return number


def _cbr(name, value):
    return _between(name, value, 0.0, 150.0, low_open=True)


def _subgrade_class(cbr):
    """Stated screening bands, not a specification."""
    if cbr < 3:
        return "very_weak"
    if cbr < 5:
        return "weak"
    if cbr < 8:
        return "fair"
    if cbr < 15:
        return "good"
    if cbr < 30:
        return "very_good"
    return "excellent_granular"


# --------------------------------------------------------------------- CBR
def design_cbr(cbr_samples_percent, percentile=10.0):
    """Design CBR from a set of test results: a low percentile.

    A mean CBR designs half the road on subgrade weaker than the
    design value, so pavement screening conventionally uses a low
    percentile of the results along a homogeneous section (default
    the 10th percentile, linearly interpolated between sorted
    results -- a stated choice; some practices use mean minus one
    standard deviation, also reported here for comparison).  The
    coefficient of variation is the real message: a high CoV means
    the section is not homogeneous, or the testing is not
    comparable (soaked vs unsoaked, different compaction), and more
    tests or sub-sectioning will move the design value more than
    any formula.  Fewer than three results cannot support a
    percentile at all and are flagged as such.
    """
    _require(isinstance(cbr_samples_percent, (list, tuple))
             and cbr_samples_percent,
             "cbr_samples_percent must be a non-empty list")
    samples = sorted(_cbr("cbr_samples_percent entry", v)
                     for v in cbr_samples_percent)
    pct = _between("percentile", percentile, 0.0, 50.0)
    n = len(samples)
    rank = pct / 100.0 * (n - 1)
    low = int(math.floor(rank))
    high = min(low + 1, n - 1)
    design = samples[low] + (samples[high] - samples[low]) * (
        rank - low)
    mean = sum(samples) / n
    if n > 1:
        variance = sum((v - mean) ** 2 for v in samples) / (n - 1)
        sd = math.sqrt(variance)
    else:
        sd = 0.0
    cov = sd / mean if mean else 0.0
    if n < 3:
        rating = "too_few_tests_for_a_percentile"
    elif cov > 0.5:
        rating = "highly_variable_subsection_or_retest"
    elif cov > 0.3:
        rating = "variable_more_tests_worthwhile"
    else:
        rating = "reasonably_homogeneous"
    return {
        "samples": n,
        "minimum_cbr_percent": round(samples[0], 2),
        "maximum_cbr_percent": round(samples[-1], 2),
        "mean_cbr_percent": round(mean, 2),
        "sample_std_dev_percent": round(sd, 2),
        "coefficient_of_variation": round(cov, 4),
        "mean_minus_one_std_dev_percent": round(
            max(0.0, mean - sd), 2),
        "percentile": pct,
        "design_cbr_percent": round(design, 2),
        "subgrade_class": _subgrade_class(design),
        "rating": rating,
        "screening_only": True,
    }


def subgrade_resilient_modulus(cbr_percent):
    """Subgrade resilient modulus from CBR, one stated correlation.

    ``Mr (MPa) = 17.6 * CBR**0.64`` (a widely used screening
    correlation of the Powell type).  It is a correlation between
    two different tests on other people's soils: soaked vs unsoaked
    CBR, compaction, moisture and stress level each move the real
    modulus by tens of percent, and above CBR ~30 the material is
    a granular layer that should be characterised as one, not
    extrapolated as a subgrade.  Reported in MPa and psi because
    the AASHTO structural-number equation below wants psi.
    """
    cbr = _cbr("cbr_percent", cbr_percent)
    mr_mpa = 17.6 * cbr ** 0.64
    return {
        "cbr_percent": cbr,
        "subgrade_class": _subgrade_class(cbr),
        "resilient_modulus_mpa": round(mr_mpa, 2),
        "resilient_modulus_psi": round(mr_mpa / _MPA_PER_PSI, 1),
        "correlation": "Mr_MPa = 17.6 * CBR^0.64 (stated)",
        "extrapolation_warning": cbr > 30,
        "screening_only": True,
    }


def _aashto_log10_esals(sn, mr_psi, z_r, std_dev, delta_psi):
    """AASHTO 1993 flexible-pavement equation, log10(W18) form."""
    return (z_r * std_dev
            + 9.36 * math.log10(sn + 1.0) - 0.20
            + math.log10(delta_psi / (4.2 - 1.5))
            / (0.40 + 1094.0 / (sn + 1.0) ** 5.19)
            + 2.32 * math.log10(mr_psi) - 8.07)


def _required_sn(esals, mr_psi, z_r, std_dev, delta_psi):
    target = math.log10(esals)
    low, high = 0.05, 15.0
    if _aashto_log10_esals(high, mr_psi, z_r, std_dev,
                           delta_psi) < target:
        return None        # beyond the equation's sensible range
    for _ in range(80):
        mid = (low + high) / 2.0
        if _aashto_log10_esals(mid, mr_psi, z_r, std_dev,
                               delta_psi) < target:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def cbr_pavement_screen(cbr_percent, design_esals,
                        reliability_percent=90.0,
                        overall_std_dev=0.45, delta_psi=1.7,
                        asphalt_thickness_mm=100.0,
                        base_thickness_mm=200.0,
                        asphalt_coefficient=None,
                        base_coefficient=None,
                        subbase_coefficient=None,
                        base_drainage_factor=1.0,
                        subbase_drainage_factor=1.0,
                        max_subbase_mm=600.0):
    """CBR -> required structural number -> layer thickness screen.

    The AASHTO 1993 flexible-pavement equation is solved (bisection)
    for the structural number SN that carries ``design_esals``
    80 kN-equivalent axles at the stated reliability, overall
    standard deviation (default 0.45) and serviceability loss
    (default 1.7), with subgrade modulus from the stated CBR
    correlation in :func:`subgrade_resilient_modulus`.  Given
    asphalt and granular-base thicknesses, the granular subbase
    thickness that makes up the remaining SN is reported at the
    stated layer coefficients (defaults 0.44 / 0.14 / 0.11 per inch)
    and drainage factors.  If that subbase exceeds
    ``max_subbase_mm`` the screen says so and prices the shortfall
    in extra asphalt instead -- on a very weak subgrade the honest
    options are usually subgrade improvement / capping, a thicker
    bound layer, or both, not a metre of subbase.

    Sensitivities at half and double the CBR are included because
    they are the point of the exercise: SN moves roughly with the
    logarithm of traffic but hard against a weak subgrade, so a
    CBR error at CBR 3 costs far more pavement than the same error
    at CBR 12.  This is a thickness *screen*: layer minima for
    construction, frost / salt / moisture effects, rigid options
    and mechanistic checks are all outside it.
    """
    cbr = _cbr("cbr_percent", cbr_percent)
    esals = _positive("design_esals", design_esals)
    reliability = _between("reliability_percent", reliability_percent,
                           50.0, 99.9)
    std_dev = _between("overall_std_dev", overall_std_dev, 0.2, 0.7)
    dpsi = _between("delta_psi", delta_psi, 0.5, 2.7,
                    high_open=True)
    asphalt_mm = _nonnegative("asphalt_thickness_mm",
                              asphalt_thickness_mm)
    base_mm = _nonnegative("base_thickness_mm", base_thickness_mm)
    coeffs = {}
    for name, given, key in (
            ("asphalt_coefficient", asphalt_coefficient, "asphalt"),
            ("base_coefficient", base_coefficient, "granular_base"),
            ("subbase_coefficient", subbase_coefficient,
             "granular_subbase")):
        coeffs[key] = (LAYER_COEFFICIENTS_PER_INCH[key]
                       if given is None
                       else _between(name, given, 0.0, 1.0,
                                     low_open=True))
    m_base = _between("base_drainage_factor", base_drainage_factor,
                      0.4, 1.4)
    m_sub = _between("subbase_drainage_factor",
                     subbase_drainage_factor, 0.4, 1.4)
    max_sub_mm = _positive("max_subbase_mm", max_subbase_mm)

    z_r = NormalDist().inv_cdf(1.0 - reliability / 100.0)
    mr = subgrade_resilient_modulus(cbr)
    mr_psi = 17.6 * cbr ** 0.64 / _MPA_PER_PSI
    sn_required = _required_sn(esals, mr_psi, z_r, std_dev, dpsi)

    sn_asphalt = coeffs["asphalt"] * asphalt_mm / _MM_PER_INCH
    sn_base = (coeffs["granular_base"] * base_mm / _MM_PER_INCH
               * m_base)
    sn_fixed = sn_asphalt + sn_base

    def _sn_at(cbr_value):
        modulus = 17.6 * cbr_value ** 0.64 / _MPA_PER_PSI
        return _required_sn(esals, modulus, z_r, std_dev, dpsi)

    sn_half = _sn_at(cbr / 2.0)
    sn_double = _sn_at(min(150.0, cbr * 2.0))

    if esals < 5e5:
        traffic_class = "light"
    elif esals < 5e6:
        traffic_class = "medium"
    elif esals < 3e7:
        traffic_class = "heavy"
    else:
        traffic_class = "very_heavy"

    result = {
        "cbr_percent": cbr,
        "subgrade_class": _subgrade_class(cbr),
        "resilient_modulus_mpa": mr["resilient_modulus_mpa"],
        "resilient_modulus_psi": mr["resilient_modulus_psi"],
        "design_esals": esals,
        "traffic_class": traffic_class,
        "reliability_percent": reliability,
        "reliability_z": round(z_r, 3),
        "overall_std_dev": std_dev,
        "delta_psi": dpsi,
        "layer_coefficients_per_inch": coeffs,
        "asphalt_thickness_mm": asphalt_mm,
        "base_thickness_mm": base_mm,
        "sn_from_asphalt": round(sn_asphalt, 3),
        "sn_from_base": round(sn_base, 3),
        "sn_required_at_half_cbr": (round(sn_half, 3)
                                    if sn_half is not None else None),
        "sn_required_at_double_cbr": (
            round(sn_double, 3) if sn_double is not None else None),
        "screening_only": True,
    }
    if sn_required is None:
        result.update({
            "sn_required": None,
            "required_subbase_mm": None,
            "total_thickness_mm": None,
            "rating": "beyond_screening_equation_range",
        })
        return result

    sn_remaining = max(0.0, sn_required - sn_fixed)
    subbase_mm = (sn_remaining / (coeffs["granular_subbase"] * m_sub)
                  * _MM_PER_INCH)
    sn_provided_capped = sn_fixed + (
        coeffs["granular_subbase"] * min(subbase_mm, max_sub_mm)
        / _MM_PER_INCH * m_sub)
    shortfall_sn = max(0.0, sn_required - sn_provided_capped)
    extra_asphalt_mm = (shortfall_sn / coeffs["asphalt"]
                        * _MM_PER_INCH)
    if subbase_mm == 0:
        rating = "asphalt_and_base_already_sufficient"
    elif subbase_mm <= max_sub_mm:
        rating = "subbase_makes_up_the_structure"
    else:
        rating = "subbase_alone_impractical_improve_subgrade_or_bound_layers"
    result.update({
        "sn_required": round(sn_required, 3),
        "sn_remaining_for_subbase": round(sn_remaining, 3),
        "required_subbase_mm": round(subbase_mm, 1),
        "max_subbase_mm": max_sub_mm,
        "total_thickness_mm": round(
            asphalt_mm + base_mm + min(subbase_mm, max_sub_mm), 1),
        "total_thickness_if_subbase_uncapped_mm": round(
            asphalt_mm + base_mm + subbase_mm, 1),
        "sn_provided_with_capped_subbase": round(
            sn_provided_capped, 3),
        "sn_shortfall_at_max_subbase": round(shortfall_sn, 3),
        "extra_asphalt_to_close_shortfall_mm": round(
            extra_asphalt_mm, 1),
        "rating": rating,
    })
    return result


# ------------------------------------------------------------ slope stability
def infinite_slope_stability(cohesion_kpa, friction_angle_deg,
                             unit_weight_kn_m3, slip_depth_m,
                             slope_angle_deg,
                             pore_pressure_kpa=None,
                             groundwater_depth_m=None,
                             surcharge_kpa=0.0,
                             seismic_coefficient=0.0,
                             target_factor_of_safety=1.5):
    """Infinite-slope factor of safety for a shallow planar slip.

    A slip plane parallel to the slope at vertical depth ``z`` in a
    slope of angle ``beta``, effective cohesion ``c'`` and friction
    ``phi'``, unit weight ``gamma`` and surcharge ``q`` (as an
    equivalent vertical stress) gives, per unit area of slip plane,

    ``tau = (gamma*z + q) sin(beta)cos(beta)
            + kh (gamma*z + q) cos^2(beta)``        (driving)
    ``sigma_n = (gamma*z + q) cos^2(beta)
                - kh (gamma*z + q) sin(beta)cos(beta)``
    ``FS = [c' + max(0, sigma_n - u) tan(phi')] / tau``

    with pseudo-static seismic coefficient ``kh`` (default 0).
    Pore pressure ``u`` is either given directly or derived from a
    groundwater depth below the slope surface assuming seepage
    parallel to the slope: ``u = gamma_w * (z - z_w) * cos^2(beta)``
    for a water table above the slip plane, else 0 -- giving both
    is rejected as ambiguous.  The model fits shallow translational
    slips in weathered soil / colluvium / embankment shoulders; it
    says nothing about deep rotational failure, rock wedges, or
    three-dimensional end effects, which is exactly why it is a
    screen: if this simple case is marginal, the slope needs a
    real stability analysis, drainage, or flattening.

    The dry and static factors of safety are reported alongside the
    combined one, because the gap between them is usually the
    design lever (drainage beats flattening, metre for metre).
    Cohesion and friction required for the target FS (default 1.5,
    a stated screening target) are back-solved.  Sanity anchor:
    dry, cohesionless, no surcharge, ``FS = tan(phi')/tan(beta)``
    exactly, independent of depth and unit weight.
    """
    cohesion = _nonnegative("cohesion_kpa", cohesion_kpa)
    phi_deg = _between("friction_angle_deg", friction_angle_deg,
                       0.0, 60.0, low_open=True)
    gamma = _between("unit_weight_kn_m3", unit_weight_kn_m3, 5.0,
                     30.0)
    depth = _positive("slip_depth_m", slip_depth_m)
    beta_deg = _between("slope_angle_deg", slope_angle_deg, 0.0,
                        80.0, low_open=True, high_open=True)
    _require(not (pore_pressure_kpa is not None
                  and groundwater_depth_m is not None),
             "give pore_pressure_kpa or groundwater_depth_m, not both")
    surcharge = _nonnegative("surcharge_kpa", surcharge_kpa)
    kh = _between("seismic_coefficient", seismic_coefficient, 0.0,
                  0.5)
    target = _positive("target_factor_of_safety",
                       target_factor_of_safety)

    beta = math.radians(beta_deg)
    phi = math.radians(phi_deg)
    if pore_pressure_kpa is not None:
        pore = _nonnegative("pore_pressure_kpa", pore_pressure_kpa)
        saturated = None
    elif groundwater_depth_m is not None:
        gw_depth = _nonnegative("groundwater_depth_m",
                                groundwater_depth_m)
        saturated = max(0.0, depth - gw_depth)
        pore = _GAMMA_WATER * saturated * math.cos(beta) ** 2
    else:
        pore = 0.0
        saturated = None

    def _fs(pore_pressure, seismic):
        sigma_v = gamma * depth + surcharge
        sigma_n = sigma_v * (math.cos(beta) ** 2
                             - seismic * math.sin(beta)
                             * math.cos(beta))
        tau = sigma_v * (math.sin(beta) * math.cos(beta)
                         + seismic * math.cos(beta) ** 2)
        effective = sigma_n - pore_pressure
        strength = cohesion + max(0.0, effective) * math.tan(phi)
        return strength / tau, sigma_n, tau, effective

    fs, sigma_n, tau, effective = _fs(pore, kh)
    fs_dry, _, _, _ = _fs(0.0, kh)
    fs_static, _, _, _ = _fs(pore, 0.0)
    fs_dry_static, _, _, _ = _fs(0.0, 0.0)

    required_cohesion = max(
        0.0, target * tau - max(0.0, effective) * math.tan(phi))
    if effective > 0:
        required_tan = (target * tau - cohesion) / effective
        required_phi = (0.0 if required_tan <= 0
                        else math.degrees(math.atan(required_tan)))
    else:
        required_phi = None

    if fs < 1.0:
        rating = "unstable_at_screening_level"
    elif fs < 1.25:
        rating = "marginal"
    elif fs < target:
        rating = "below_target_factor_of_safety"
    else:
        rating = "meets_target_factor_of_safety"

    return {
        "cohesion_kpa": cohesion,
        "friction_angle_deg": phi_deg,
        "unit_weight_kn_m3": gamma,
        "slip_depth_m": depth,
        "slope_angle_deg": beta_deg,
        "slope_ratio_h_per_v": round(1.0 / math.tan(beta), 3),
        "slope_percent": round(100.0 * math.tan(beta), 2),
        "surcharge_kpa": surcharge,
        "seismic_coefficient": kh,
        "pore_pressure_kpa": round(pore, 3),
        "saturated_thickness_above_slip_m": (
            round(saturated, 3) if saturated is not None else None),
        "normal_stress_kpa": round(sigma_n, 3),
        "effective_normal_stress_kpa": round(effective, 3),
        "driving_shear_stress_kpa": round(tau, 3),
        "shear_strength_kpa": round(
            cohesion + max(0.0, effective) * math.tan(phi), 3),
        "factor_of_safety": round(fs, 4),
        "factor_of_safety_dry": round(fs_dry, 4),
        "factor_of_safety_static": round(fs_static, 4),
        "factor_of_safety_dry_static": round(fs_dry_static, 4),
        "target_factor_of_safety": target,
        "required_cohesion_for_target_kpa": round(
            required_cohesion, 3),
        "required_friction_angle_for_target_deg": (
            round(required_phi, 2) if required_phi is not None
            else None),
        "pore_pressure_exceeds_normal_stress": effective < 0,
        "rating": rating,
        "screening_only": True,
    }


# ---------------------------------------------------------------- settlement
def elastic_settlement(contact_pressure_kpa, width_m,
                       elastic_modulus_mpa, poisson_ratio=0.3,
                       influence_factor=0.82):
    """Immediate (elastic) settlement screen: ``q*B*(1-nu^2)*I/E``.

    ``I`` (default 0.82, a stated placeholder of the order used for
    a flexible rectangular area) absorbs shape, rigidity and layer
    depth; ``E`` is the operative soil modulus at working strain,
    the single most uncertain number in the calculation and one
    that laboratory small-strain values routinely overstate.  This
    is the settlement that happens as load is applied -- on granular
    and sabkha crusts it may be most of the story; on clay it is
    the small first instalment before consolidation.
    """
    pressure = _nonnegative("contact_pressure_kpa",
                            contact_pressure_kpa)
    width = _positive("width_m", width_m)
    modulus = _positive("elastic_modulus_mpa", elastic_modulus_mpa)
    poisson = _between("poisson_ratio", poisson_ratio, 0.0, 0.5,
                       high_open=True)
    influence = _between("influence_factor", influence_factor, 0.0,
                         2.0, low_open=True)
    settlement_mm = (pressure * width * (1.0 - poisson ** 2)
                     * influence / (modulus * 1000.0) * 1000.0)
    return {
        "contact_pressure_kpa": pressure,
        "width_m": width,
        "elastic_modulus_mpa": modulus,
        "poisson_ratio": poisson,
        "influence_factor": influence,
        "elastic_settlement_mm": round(settlement_mm, 3),
        "screening_only": True,
    }


def consolidation_settlement(layer_thickness_m, initial_void_ratio,
                             compression_index,
                             initial_effective_stress_kpa,
                             stress_increase_kpa,
                             recompression_index=None,
                             preconsolidation_stress_kpa=None,
                             coefficient_of_consolidation_m2_per_year=None,
                             drainage="double",
                             secondary_compression_index=None,
                             secondary_start_years=None,
                             secondary_end_years=None,
                             elapsed_years=None):
    """One-dimensional primary consolidation (+ time, + secondary).

    ``s_c = H/(1+e0) * [Cr*log10(sigma'_p/sigma'_0)
    + Cc*log10((sigma'_0+delta)/sigma'_p)]`` with the recompression
    term alone if the final stress stays below the preconsolidation
    stress ``sigma'_p`` (default: normally consolidated,
    ``sigma'_p = sigma'_0``), and ``Cr`` defaulting to ``Cc/5`` (a
    stated placeholder).  Stresses are at the layer midpoint -- the
    stress increase from an embankment varies with depth, so a
    thick layer should be sub-divided and summed, not screened in
    one lump and believed.

    With ``cv`` the time scale follows ``t = Tv * H_dr^2 / cv``
    (``H_dr`` = H/2 for double drainage, H for single; stated
    ``Tv`` = 0.197 at 50% and 0.848 at 90% consolidation), and the
    degree of consolidation at ``elapsed_years`` uses the standard
    early/late-time approximations.  Secondary compression
    ``H/(1+e0) * C_alpha * log10(t2/t1)`` (void ratio held at e0, a
    stated simplification) needs its index and both times together.
    The time output is usually the decision: a settlement that is
    acceptable in total can still crack a pavement if half of it
    arrives after opening, which is what surcharge / preloading /
    staged construction are for.
    """
    thickness = _positive("layer_thickness_m", layer_thickness_m)
    void_ratio = _between("initial_void_ratio", initial_void_ratio,
                          0.0, 5.0, low_open=True)
    cc = _between("compression_index", compression_index, 0.0, 2.0,
                  low_open=True)
    cr = (cc / 5.0 if recompression_index is None
          else _between("recompression_index", recompression_index,
                        0.0, 2.0))
    _require(cr <= cc, "recompression_index should not exceed "
                       "compression_index")
    sigma0 = _positive("initial_effective_stress_kpa",
                       initial_effective_stress_kpa)
    delta = _nonnegative("stress_increase_kpa", stress_increase_kpa)
    sigma_p = (sigma0 if preconsolidation_stress_kpa is None
               else _positive("preconsolidation_stress_kpa",
                              preconsolidation_stress_kpa))
    _require(sigma_p >= sigma0,
             "preconsolidation_stress_kpa must be >= "
             "initial_effective_stress_kpa")
    _require(drainage in ("double", "single"),
             "drainage must be 'double' or 'single'")
    cv = (None if coefficient_of_consolidation_m2_per_year is None
          else _positive(
              "coefficient_of_consolidation_m2_per_year",
              coefficient_of_consolidation_m2_per_year))
    elapsed = (None if elapsed_years is None
               else _nonnegative("elapsed_years", elapsed_years))
    secondary_given = [secondary_compression_index is not None,
                       secondary_start_years is not None,
                       secondary_end_years is not None]
    _require(all(secondary_given) or not any(secondary_given),
             "secondary_compression_index, secondary_start_years and "
             "secondary_end_years must be given together")

    sigma_final = sigma0 + delta
    ocr = sigma_p / sigma0
    if sigma_final <= sigma_p:
        regime = "overconsolidated_recompression_only"
        strain = cr * math.log10(sigma_final / sigma0)
    elif sigma_p > sigma0:
        regime = "overconsolidated_crossing_into_virgin_compression"
        strain = (cr * math.log10(sigma_p / sigma0)
                  + cc * math.log10(sigma_final / sigma_p))
    else:
        regime = "normally_consolidated"
        strain = cc * math.log10(sigma_final / sigma0)
    primary_mm = thickness * 1000.0 / (1.0 + void_ratio) * strain

    drainage_path = thickness / 2.0 if drainage == "double" \
        else thickness
    t50 = t90 = degree = settled_by_elapsed = None
    if cv is not None:
        t50 = 0.197 * drainage_path ** 2 / cv
        t90 = 0.848 * drainage_path ** 2 / cv
        if elapsed is not None:
            tv = cv * elapsed / drainage_path ** 2
            if tv <= 0.2827:
                degree = math.sqrt(4.0 * tv / math.pi)
            else:
                degree = 1.0 - 8.0 / math.pi ** 2 * math.exp(
                    -math.pi ** 2 * tv / 4.0)
            degree = min(1.0, max(0.0, degree))
            settled_by_elapsed = degree * primary_mm

    secondary_mm = None
    if all(secondary_given):
        c_alpha = _between("secondary_compression_index",
                           secondary_compression_index, 0.0, 0.5)
        t1 = _positive("secondary_start_years", secondary_start_years)
        t2 = _positive("secondary_end_years", secondary_end_years)
        _require(t2 > t1, "secondary_end_years must exceed "
                          "secondary_start_years")
        secondary_mm = (thickness * 1000.0 / (1.0 + void_ratio)
                        * c_alpha * math.log10(t2 / t1))

    return {
        "layer_thickness_m": thickness,
        "initial_void_ratio": void_ratio,
        "compression_index": cc,
        "recompression_index": round(cr, 4),
        "initial_effective_stress_kpa": sigma0,
        "stress_increase_kpa": delta,
        "final_effective_stress_kpa": round(sigma_final, 3),
        "preconsolidation_stress_kpa": sigma_p,
        "overconsolidation_ratio": round(ocr, 3),
        "regime": regime,
        "primary_consolidation_settlement_mm": round(primary_mm, 3),
        "vertical_strain_share": round(
            strain / (1.0 + void_ratio), 5),
        "drainage": drainage,
        "drainage_path_m": round(drainage_path, 3),
        "coefficient_of_consolidation_m2_per_year": cv,
        "time_to_50_percent_years": (round(t50, 4)
                                     if t50 is not None else None),
        "time_to_90_percent_years": (round(t90, 4)
                                     if t90 is not None else None),
        "elapsed_years": elapsed,
        "degree_of_consolidation_at_elapsed": (
            round(degree, 4) if degree is not None else None),
        "primary_settlement_by_elapsed_mm": (
            round(settled_by_elapsed, 3)
            if settled_by_elapsed is not None else None),
        "remaining_primary_settlement_mm": (
            round(primary_mm - settled_by_elapsed, 3)
            if settled_by_elapsed is not None else None),
        "secondary_settlement_mm": (
            round(secondary_mm, 3)
            if secondary_mm is not None else None),
        "screening_only": True,
    }


def settlement_estimate(elastic_mm=0.0, primary_consolidation_mm=0.0,
                        secondary_mm=0.0,
                        differential_share=0.5, span_m=None,
                        allowable_total_mm=25.0):
    """Total / differential settlement screen from its components.

    Total settlement rarely damages a road; *differential*
    settlement -- across a culvert, a widening joint, a sabkha lens
    edge, a bridge approach -- is what cracks pavements and creates
    the bump.  ``differential_share`` (default 0.5, a stated
    placeholder: half the total appearing as differential over
    ``span_m``) converts the total into an angular distortion,
    screened against stated bands (1/500 negligible, 1/300 watch,
    1/150 likely visible damage / ride problem for a pavement --
    buildings are stricter and are not screened here).  The
    allowable total (default 25 mm) is likewise a stated input for
    the asset in question, not a standard.
    """
    elastic = _nonnegative("elastic_mm", elastic_mm)
    primary = _nonnegative("primary_consolidation_mm",
                           primary_consolidation_mm)
    secondary = _nonnegative("secondary_mm", secondary_mm)
    share = _share("differential_share", differential_share)
    span = None if span_m is None else _positive("span_m", span_m)
    allowable = _positive("allowable_total_mm", allowable_total_mm)
    total = elastic + primary + secondary
    differential = share * total
    distortion = (differential / 1000.0 / span
                  if span is not None else None)
    if distortion is None:
        distortion_rating = None
    elif distortion <= 1.0 / 500.0:
        distortion_rating = "negligible"
    elif distortion <= 1.0 / 300.0:
        distortion_rating = "watch"
    elif distortion <= 1.0 / 150.0:
        distortion_rating = "likely_visible_damage_or_ride_problem"
    else:
        distortion_rating = "severe"
    if total <= allowable and distortion_rating in (None,
                                                    "negligible"):
        rating = "within_screening_limits"
    elif total > 2.0 * allowable or distortion_rating == "severe":
        rating = "treatment_or_redesign_likely"
    else:
        rating = "borderline_monitor_or_treat"
    return {
        "elastic_mm": elastic,
        "primary_consolidation_mm": primary,
        "secondary_mm": secondary,
        "total_settlement_mm": round(total, 3),
        "allowable_total_mm": allowable,
        "total_utilisation_share": round(total / allowable, 4),
        "differential_share": share,
        "differential_settlement_mm": round(differential, 3),
        "span_m": span,
        "angular_distortion": (round(distortion, 6)
                               if distortion is not None else None),
        "angular_distortion_one_in": (
            round(1.0 / distortion, 1)
            if distortion else None),
        "distortion_rating": distortion_rating,
        "rating": rating,
        "screening_only": True,
    }


# -------------------------------------------------------------------- sabkha
def _band_score(value, thresholds):
    """0..len(thresholds): points for each threshold crossed."""
    return sum(1 for t in thresholds if value >= t)


def sabkha_screen(thickness_m=None, groundwater_depth_m=None,
                  electrical_conductivity_ds_m=None,
                  sulfate_percent=None, chloride_percent=None,
                  total_salt_percent=None, gypsum_percent=None,
                  cbr_percent=None, spt_n=None,
                  capillary_rise_m=1.0):
    """Sabkha soil risk screen from the usual investigation outputs.

    Each supplied factor is scored 0-3 against stated screening
    bands (below), and the risk index is points scored over points
    available from the factors actually supplied -- so a screen run
    on two factors says how much it does not know, via
    ``factors_assessed``, rather than quietly treating missing salt
    chemistry as clean ground.  Bands (stated assumptions, not a
    specification):

    * sabkha thickness: 0.5 / 1.5 / 3 m
    * groundwater depth below formation (shallower = worse,
      scored in reverse): 1.5 / 1.0 / 0.5 m
    * electrical conductivity: 4 / 8 / 16 dS/m
    * sulfate (SO4, % by mass): 0.2 / 0.5 / 1.0
    * chloride (% by mass): 0.05 / 0.15 / 0.4
    * total salt (% by mass): 1 / 3 / 6
    * gypsum (% by mass): 2 / 5 / 10
    * CBR (lower = worse, reverse): 8 / 5 / 3 %
    * SPT N (lower = worse, reverse): 10 / 5 / 2

    Flags name the mechanisms, because they need different
    treatments: salt heave / collapse on wetting (high salt or
    gypsum), sulfate/chloride attack on concrete and steel,
    capillary salt rise into the pavement when the water table is
    within ``capillary_rise_m`` (default 1.0 m, stated) of
    formation, and low bearing when wet.  Recommendations are
    screening prompts for a geotechnical designer -- excavation and
    replacement, capillary-break / geotextile separation, raised
    formation, sulfate-resistant binder, corrosion protection --
    not a treatment design, and never a substitute for salt and
    collapse testing on the actual material.
    """
    capillary = _nonnegative("capillary_rise_m", capillary_rise_m)
    factors = {}

    def _add(name, value, score):
        if value is not None:
            factors[name] = {"value": value, "score": score,
                             "max_score": 3}

    thickness = (None if thickness_m is None
                 else _nonnegative("thickness_m", thickness_m))
    _add("thickness_m", thickness,
         None if thickness is None
         else _band_score(thickness, (0.5, 1.5, 3.0)))
    gw = (None if groundwater_depth_m is None
          else _nonnegative("groundwater_depth_m",
                            groundwater_depth_m))
    _add("groundwater_depth_m", gw,
         None if gw is None
         else _band_score(-gw, (-1.5, -1.0, -0.5)))
    ec = (None if electrical_conductivity_ds_m is None
          else _nonnegative("electrical_conductivity_ds_m",
                            electrical_conductivity_ds_m))
    _add("electrical_conductivity_ds_m", ec,
         None if ec is None else _band_score(ec, (4.0, 8.0, 16.0)))
    sulfate = (None if sulfate_percent is None
               else _between("sulfate_percent", sulfate_percent,
                             0.0, 100.0))
    _add("sulfate_percent", sulfate,
         None if sulfate is None
         else _band_score(sulfate, (0.2, 0.5, 1.0)))
    chloride = (None if chloride_percent is None
                else _between("chloride_percent", chloride_percent,
                              0.0, 100.0))
    _add("chloride_percent", chloride,
         None if chloride is None
         else _band_score(chloride, (0.05, 0.15, 0.4)))
    salt = (None if total_salt_percent is None
            else _between("total_salt_percent", total_salt_percent,
                          0.0, 100.0))
    _add("total_salt_percent", salt,
         None if salt is None else _band_score(salt, (1.0, 3.0, 6.0)))
    gypsum = (None if gypsum_percent is None
              else _between("gypsum_percent", gypsum_percent, 0.0,
                            100.0))
    _add("gypsum_percent", gypsum,
         None if gypsum is None
         else _band_score(gypsum, (2.0, 5.0, 10.0)))
    cbr = None if cbr_percent is None else _cbr("cbr_percent",
                                                cbr_percent)
    _add("cbr_percent", cbr,
         None if cbr is None else _band_score(-cbr, (-8.0, -5.0, -3.0)))
    spt = (None if spt_n is None
           else _nonnegative("spt_n", spt_n))
    _add("spt_n", spt,
         None if spt is None
         else _band_score(-spt, (-10.0, -5.0, -2.0)))

    _require(factors, "at least one sabkha factor must be supplied")
    points = sum(f["score"] for f in factors.values())
    max_points = 3 * len(factors)
    index = points / max_points
    if index < 0.25:
        risk = "low"
    elif index < 0.5:
        risk = "moderate"
    elif index < 0.75:
        risk = "high"
    else:
        risk = "very_high"

    flags = []
    if gw is not None and gw <= capillary:
        flags.append("capillary_rise_reaches_formation")
    if gw is not None and gw < 0.5:
        flags.append("very_shallow_groundwater")
    if (salt is not None and salt >= 3.0) or \
            (gypsum is not None and gypsum >= 5.0) or \
            (ec is not None and ec >= 8.0):
        flags.append("salt_heave_or_collapse_on_wetting")
    if sulfate is not None and sulfate >= 0.5:
        flags.append("sulfate_attack_on_concrete")
    if chloride is not None and chloride >= 0.15:
        flags.append("chloride_corrosion_of_steel")
    if (cbr is not None and cbr < 5.0) or \
            (spt is not None and spt < 5):
        flags.append("low_bearing_when_wet")
    if thickness is not None and thickness >= 1.5:
        flags.append("thick_sabkha_full_replacement_costly")

    recommendations = []
    if "capillary_rise_reaches_formation" in flags:
        recommendations.append(
            "screen a capillary break / geotextile separator and "
            "raised formation above the water table")
    if "salt_heave_or_collapse_on_wetting" in flags:
        recommendations.append(
            "collapse/heave testing on wetting; screen excavation "
            "and replacement or stabilisation trials")
    if "sulfate_attack_on_concrete" in flags:
        recommendations.append(
            "sulfate-resistant binder and buried-concrete exposure "
            "design by a specialist")
    if "chloride_corrosion_of_steel" in flags:
        recommendations.append(
            "corrosion protection / cover review for buried steel "
            "and reinforcement")
    if "low_bearing_when_wet" in flags:
        recommendations.append(
            "design on soaked strength; screen capping / "
            "geogrid / replacement thickness")
    if not recommendations:
        recommendations.append(
            "no mechanism flagged at screening level; confirm with "
            "salt chemistry and soaked CBR before relying on it")

    return {
        "factors": factors,
        "factors_assessed": len(factors),
        "points": points,
        "max_points": max_points,
        "risk_index_share": round(index, 4),
        "risk": risk,
        "capillary_rise_m": capillary,
        "flags": flags,
        "recommendations": recommendations,
        "rating": f"{risk}_sabkha_risk",
        "screening_only": True,
    }


def sabkha_treatment_quantities(length_m, width_m, thickness_m,
                                excavation_depth_m=None,
                                bulking_share=0.25,
                                capillary_break_thickness_m=0.30,
                                geotextile_overlap_share=0.10,
                                formation_raise_m=0.0,
                                side_slope_h_per_v=2.0,
                                truck_capacity_loose_m3=None):
    """Quantities for an excavate-and-replace sabkha treatment.

    Excavation is a prism ``length x width x depth`` (depth default:
    the full sabkha thickness; side batters, working space and
    dewatering -- often the real cost below the water table -- are
    excluded and stated as such).  Spoil to haul is bulked by
    ``bulking_share`` (default 0.25, stated); replacement fill is
    the same compacted prism, of which the capillary-break layer
    (default 0.30 m of coarse aggregate) is reported separately
    because it is a different, dearer material.  Geotextile area
    carries an overlap/waste allowance.  Raising the formation by
    ``formation_raise_m`` adds an embankment prism with side slopes
    (cross-section ``h*(W + s*h)``), the usual alternative or
    companion to deep replacement when groundwater is shallow.
    """
    length = _positive("length_m", length_m)
    width = _positive("width_m", width_m)
    thickness = _nonnegative("thickness_m", thickness_m)
    depth = (thickness if excavation_depth_m is None
             else _nonnegative("excavation_depth_m",
                               excavation_depth_m))
    bulking = _share("bulking_share", bulking_share)
    break_thickness = _nonnegative("capillary_break_thickness_m",
                                   capillary_break_thickness_m)
    _require(break_thickness <= depth or depth == 0,
             "capillary_break_thickness_m should not exceed the "
             "excavation depth it sits in")
    overlap = _share("geotextile_overlap_share",
                     geotextile_overlap_share)
    raise_h = _nonnegative("formation_raise_m", formation_raise_m)
    slope = _nonnegative("side_slope_h_per_v", side_slope_h_per_v)
    truck = (None if truck_capacity_loose_m3 is None
             else _positive("truck_capacity_loose_m3",
                            truck_capacity_loose_m3))

    area = length * width
    excavation = area * depth
    spoil_loose = excavation * (1.0 + bulking)
    break_volume = area * break_thickness if depth else 0.0
    raise_volume = length * raise_h * (width + slope * raise_h)
    return {
        "length_m": length,
        "width_m": width,
        "sabkha_thickness_m": thickness,
        "excavation_depth_m": depth,
        "plan_area_m2": round(area, 2),
        "excavation_bank_m3": round(excavation, 2),
        "spoil_loose_m3": round(spoil_loose, 2),
        "spoil_loads": (None if truck is None
                        else math.ceil(spoil_loose / truck - 1e-9)
                        if spoil_loose else 0),
        "replacement_fill_compacted_m3": round(excavation, 2),
        "capillary_break_aggregate_m3": round(break_volume, 2),
        "general_fill_compacted_m3": round(
            excavation - break_volume, 2),
        "geotextile_area_m2": round(area * (1.0 + overlap), 2),
        "formation_raise_m": raise_h,
        "raised_embankment_compacted_m3": round(raise_volume, 2),
        "total_imported_fill_compacted_m3": round(
            excavation + raise_volume, 2),
        "remaining_sabkha_below_excavation_m": round(
            max(0.0, thickness - depth), 3),
        "rating": ("no_excavation" if depth == 0 and raise_h == 0
                   else "quantities_screened"),
        "screening_only": True,
    }


# ------------------------------------------------------------------ rockfall
def _block(block_volume_m3, block_diameter_m, density):
    _require(not (block_volume_m3 is not None
                  and block_diameter_m is not None),
             "give block_volume_m3 or block_diameter_m, not both")
    _require(block_volume_m3 is not None
             or block_diameter_m is not None,
             "give block_volume_m3 or block_diameter_m")
    if block_volume_m3 is not None:
        volume = _positive("block_volume_m3", block_volume_m3)
        diameter = (6.0 * volume / math.pi) ** (1.0 / 3.0)
    else:
        diameter = _positive("block_diameter_m", block_diameter_m)
        volume = math.pi * diameter ** 3 / 6.0
    return volume, diameter, volume * density


def rockfall_energy(fall_height_m, block_volume_m3=None,
                    block_diameter_m=None,
                    rock_density_kg_m3=2600.0,
                    retained_energy_share=0.75):
    """Rockfall kinetic energy at the road from a falling block.

    ``E = retained_share * m * g * H`` with block mass from volume
    (or a spherical block of the given diameter -- real blocks are
    angular, so diameter-derived volumes are order-of-magnitude)
    and a stated rock density (default 2,600 kg/m3).  The retained
    share (default 0.75) is the energy surviving bounces, rolling
    friction and vegetation on the way down; it is the softest
    number here and the reason trajectory modelling exists.  Energy
    is reported in kJ because barrier ratings are, and velocity /
    momentum alongside because a slow heavy block and a fast light
    one of equal energy do different damage to a ditch, a fence
    and a vehicle.
    """
    height = _nonnegative("fall_height_m", fall_height_m)
    density = _between("rock_density_kg_m3", rock_density_kg_m3,
                       1000.0, 4000.0)
    retained = _share("retained_energy_share", retained_energy_share)
    volume, diameter, mass = _block(block_volume_m3,
                                    block_diameter_m, density)
    potential_kj = mass * _G * height / 1000.0
    kinetic_kj = retained * potential_kj
    velocity = math.sqrt(2.0 * _G * height * retained)
    return {
        "fall_height_m": height,
        "block_volume_m3": round(volume, 4),
        "equivalent_diameter_m": round(diameter, 3),
        "rock_density_kg_m3": density,
        "block_mass_kg": round(mass, 2),
        "retained_energy_share": retained,
        "potential_energy_kj": round(potential_kj, 3),
        "kinetic_energy_at_road_kj": round(kinetic_kj, 3),
        "velocity_at_road_m_s": round(velocity, 3),
        "velocity_at_road_kmh": round(velocity * 3.6, 2),
        "momentum_kg_m_s": round(mass * velocity, 2),
        "screening_only": True,
    }


def rockfall_catchment_screen(fall_height_m, slope_angle_deg,
                              ditch_width_m, ditch_depth_m,
                              block_volume_m3=None,
                              block_diameter_m=None,
                              rock_density_kg_m3=2600.0,
                              retained_energy_share=0.75,
                              restitution_normal=0.35,
                              tangential_retention=0.80,
                              safety_margin_m=0.5,
                              barrier_energy_rating_kj=None,
                              barrier_height_m=None,
                              energy_safety_factor=1.5):
    """Catchment ditch + barrier screen for a rockfall source.

    The block arrives at the ditch with the velocity from
    :func:`rockfall_energy`, directed parallel to the slope
    (stated).  One bounce is screened: the slope-normal velocity
    component rebounds at ``restitution_normal`` (default 0.35),
    the tangential component is retained at
    ``tangential_retention`` (default 0.80), and the rebound is a
    projectile that lands in a ditch whose floor is
    ``ditch_depth_m`` below the impact level.  Required ditch width
    is the projectile travel plus the block diameter plus a stated
    safety margin (default 0.5 m); ditch depth is screened against
    0.75 x block diameter (stated) so a caught block sits below
    road level rather than perched to roll out.  Bounce height is
    compared with a barrier/fence height if given.

    Barrier demand is kinetic energy x ``energy_safety_factor``
    (default 1.5, stated), matched to the next stated catalogue
    rating; above the catalogue the honest answer is that a fence
    is not the treatment -- scaling, draped mesh, a rock shed or
    realignment enter the conversation.  One bounce, no spin, no
    fragmentation, no trajectory spread: a screen that says
    "adequate" means "worth modelling", never "safe".
    """
    slope_deg = _between("slope_angle_deg", slope_angle_deg, 0.0,
                         90.0, low_open=True)
    ditch_width = _nonnegative("ditch_width_m", ditch_width_m)
    ditch_depth = _nonnegative("ditch_depth_m", ditch_depth_m)
    restitution = _share("restitution_normal", restitution_normal)
    tangential = _share("tangential_retention", tangential_retention)
    margin = _nonnegative("safety_margin_m", safety_margin_m)
    barrier_rating = (None if barrier_energy_rating_kj is None
                      else _positive("barrier_energy_rating_kj",
                                     barrier_energy_rating_kj))
    barrier_height = (None if barrier_height_m is None
                      else _positive("barrier_height_m",
                                     barrier_height_m))
    safety_factor = _between("energy_safety_factor",
                             energy_safety_factor, 1.0, 5.0)

    energy = rockfall_energy(fall_height_m, block_volume_m3,
                             block_diameter_m, rock_density_kg_m3,
                             retained_energy_share)
    velocity = energy["velocity_at_road_m_s"]
    diameter = energy["equivalent_diameter_m"]
    beta = math.radians(slope_deg)
    v_horizontal = tangential * velocity * math.cos(beta)
    v_up = restitution * velocity * math.sin(beta)
    bounce_height = v_up ** 2 / (2.0 * _G)
    flight_time = (v_up + math.sqrt(
        v_up ** 2 + 2.0 * _G * ditch_depth)) / _G
    travel = v_horizontal * flight_time
    required_width = travel + diameter + margin
    required_depth = 0.75 * diameter
    width_ratio = (ditch_width / required_width
                   if required_width else None)
    demand_kj = energy["kinetic_energy_at_road_kj"] * safety_factor
    catalogue = next((r for r in BARRIER_ENERGY_RATINGS_KJ
                      if r >= demand_kj), None)

    ditch_ok = ditch_width >= required_width \
        and ditch_depth >= required_depth
    barrier_ok = (barrier_rating is not None
                  and barrier_rating >= demand_kj
                  and (barrier_height is None
                       or barrier_height >= bounce_height))
    if ditch_ok or barrier_ok:
        rating = "catchment_adequate_at_screening_level"
    elif width_ratio is not None and width_ratio >= 0.8:
        rating = "catchment_marginal_widen_or_deepen"
    else:
        rating = "catchment_inadequate"

    return {
        "fall_height_m": energy["fall_height_m"],
        "slope_angle_deg": slope_deg,
        "block_volume_m3": energy["block_volume_m3"],
        "equivalent_diameter_m": diameter,
        "block_mass_kg": energy["block_mass_kg"],
        "kinetic_energy_at_road_kj":
            energy["kinetic_energy_at_road_kj"],
        "velocity_at_road_m_s": velocity,
        "bounce_height_m": round(bounce_height, 3),
        "projectile_travel_m": round(travel, 3),
        "flight_time_s": round(flight_time, 3),
        "ditch_width_m": ditch_width,
        "required_ditch_width_m": round(required_width, 3),
        "ditch_width_ratio": (round(width_ratio, 4)
                              if width_ratio is not None else None),
        "ditch_depth_m": ditch_depth,
        "required_ditch_depth_m": round(required_depth, 3),
        "ditch_adequate": ditch_ok,
        "energy_safety_factor": safety_factor,
        "barrier_demand_kj": round(demand_kj, 3),
        "next_catalogue_rating_kj": catalogue,
        "barrier_energy_rating_kj": barrier_rating,
        "barrier_height_m": barrier_height,
        "barrier_adequate": barrier_ok if barrier_rating is not None
        else None,
        "rating": rating,
        "screening_only": True,
    }


def rockfall_exposure_risk(events_per_year,
                           probability_reaching_road,
                           annual_average_daily_traffic,
                           speed_kmh, hazard_zone_length_m=10.0,
                           vehicle_length_m=4.5):
    """Expected vehicle strikes per year: hazard x exposure.

    A rockfall that reaches an empty road is a maintenance event;
    the risk is set by how often a vehicle is in the hazard zone
    when a block arrives.  With traffic flow ``ADT/86400`` veh/s
    (both directions combined, stated) and each vehicle exposed
    for ``(zone + vehicle length) / speed`` seconds, the share of
    time a vehicle occupies the zone is their product (capped at
    1); expected strikes are ``events x P(reach road) x occupancy``.
    Stated rating bands on expected strikes per year: below 0.001
    low, 0.01 moderate, 0.1 high, above very high -- placeholders
    for the road authority's risk criteria, which this screen does
    not replace.  Individual risk per vehicle passage is reported
    alongside, because the two numbers argue differently: a busy
    road can carry high collective risk at low individual risk.
    """
    events = _nonnegative("events_per_year", events_per_year)
    p_reach = _share("probability_reaching_road",
                     probability_reaching_road)
    adt = _nonnegative("annual_average_daily_traffic",
                       annual_average_daily_traffic)
    speed = _positive("speed_kmh", speed_kmh)
    zone = _positive("hazard_zone_length_m", hazard_zone_length_m)
    vehicle = _positive("vehicle_length_m", vehicle_length_m)

    flow_per_s = adt / 86400.0
    exposure_s = (zone + vehicle) / (speed / 3.6)
    occupancy = min(1.0, flow_per_s * exposure_s)
    reaching = events * p_reach
    strikes = reaching * occupancy
    passages = adt * 365.0
    if strikes < 0.001:
        rating = "low"
    elif strikes < 0.01:
        rating = "moderate"
    elif strikes < 0.1:
        rating = "high"
    else:
        rating = "very_high"
    return {
        "events_per_year": events,
        "probability_reaching_road": p_reach,
        "events_reaching_road_per_year": round(reaching, 5),
        "annual_average_daily_traffic": adt,
        "speed_kmh": speed,
        "hazard_zone_length_m": zone,
        "vehicle_exposure_seconds": round(exposure_s, 3),
        "zone_occupancy_share": round(occupancy, 6),
        "expected_vehicle_strikes_per_year": round(strikes, 6),
        "mean_years_between_strikes": (
            round(1.0 / strikes, 2) if strikes > 0 else None),
        "risk_per_vehicle_passage": (
            strikes / passages if passages else None),
        "rating": f"{rating}_exposure_risk",
        "screening_only": True,
    }
