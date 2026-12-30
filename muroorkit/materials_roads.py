"""Road-materials screening -- asphalt volumetrics, Marshall, gradation,
concrete joints, bitumen temperature-viscosity.

Preliminary / educational estimates, in the spirit of the rest of
MuroorKit: the volumetric identities (Va / VMA / VFA) and the Walther
temperature-viscosity relation are standard arithmetic, but every
*screen* below -- target air voids, minimum VMA, VFA band, Marshall
stability/flow limits, gradation envelope, joint-spacing factor and
cap, equiviscous mixing/compaction bands -- is a *stated assumption*
to replace with the governing project specification and local lab
data, not a design standard and not an official specification of any
Saudi authority.  No mix, aggregate source, binder or road in any
Saudi city is described anywhere in this module; all such numbers
are inputs.

Saudi / Gulf context that motivates the screens: high pavement
temperatures make air voids and VFA a rutting-versus-durability
trade (too little air / too much effective binder bleeds and ruts in
summer; too much air ages and ravels), plant-to-site haul in heat
makes binder viscosity at mixing and compaction temperatures a
workability question, and large daily temperature swings make
concrete joint spacing and joint opening a cracking / sealant
question.  Those are reasons to screen, not numbers asserted here.

How this composes with neighbours: traffic loading and heat/rutting
screens are in :mod:`muroorkit.pavement`, construction-stage traffic
in :mod:`muroorkit.construction_traffic`; here the question is the
material one -- is this mix's void structure sane, does the Marshall
specimen pass its screen, is the gradation inside its envelope, how
far apart should concrete joints be, and at what temperature is this
binder workable.

Units are explicit in argument names.  Percents are percent
(``5.0`` means 5 %), shares are fractions in [0, 1], specific
gravities are dimensionless (relative to water).  Pure standard
library.
"""
import math

__all__ = [
    "MARSHALL_SCREEN",
    "MIN_VMA_BY_NMAS_MM",
    "EQUIVISCOUS_RANGE_CST",
    "asphalt_volumetrics",
    "required_gmb_for_air_voids",
    "marshall_stability_screen",
    "aggregate_gradation",
    "blend_gradation",
    "concrete_joint_spacing",
    "bitumen_viscosity_at_temperature",
    "bitumen_temperature_for_viscosity",
    "equiviscous_temperature_range",
    "bitumen_temperature_viscosity_screen",
    "asphalt_mix_screen",
]

# Stated Marshall screening presets by traffic level, in the spirit
# of the classic Marshall criteria: minimum stability, flow band,
# air-voids band, VFA band and compactive effort.  Placeholders for
# comparing specimens -- the governing specification, where one
# exists, is an input (the *_override arguments), not a number
# asserted here.  Flow in mm (the old 0.01-inch units are 0.254 mm
# each, so 8-14 flow units is 2.03-3.56 mm).
MARSHALL_SCREEN = {
    "light": {
        "min_stability_kn": 3.34,
        "flow_mm": (2.03, 4.57),
        "air_voids_percent": (3.0, 5.0),
        "vfa_percent": (70.0, 80.0),
        "compaction_blows_per_side": 35,
    },
    "medium": {
        "min_stability_kn": 6.67,
        "flow_mm": (2.03, 4.06),
        "air_voids_percent": (3.0, 5.0),
        "vfa_percent": (65.0, 78.0),
        "compaction_blows_per_side": 50,
    },
    "heavy": {
        "min_stability_kn": 8.01,
        "flow_mm": (2.03, 3.56),
        "air_voids_percent": (3.0, 5.0),
        "vfa_percent": (65.0, 75.0),
        "compaction_blows_per_side": 75,
    },
}

# Stated minimum VMA (%) by nominal maximum aggregate size, in the
# spirit of Superpave volumetric criteria: coarser mixes need less
# void space in the aggregate skeleton to leave room for binder.
# A placeholder table -- pass min_vma_percent to override it.
MIN_VMA_BY_NMAS_MM = {
    9.5: 15.0,
    12.5: 14.0,
    19.0: 13.0,
    25.0: 12.0,
    37.5: 11.0,
}

# Stated equiviscous bands (kinematic viscosity, cSt = mm2/s) for
# mixing and compaction of an *unmodified* binder, in the spirit of
# the classic Asphalt Institute equiviscous method (mixing
# 170 +/- 20 cSt, compaction 280 +/- 30 cSt).  Polymer-modified
# binders do not follow equiviscous rules reliably -- for those the
# supplier's stated temperatures govern and this screen is only a
# sanity check.  Pass viscosity_range_cst to override.
EQUIVISCOUS_RANGE_CST = {
    "mixing": (150.0, 190.0),
    "compaction": (250.0, 310.0),
}

# Sieves (mm) of the conventional fineness-modulus set.
_FINENESS_MODULUS_SIEVES_MM = (4.75, 2.36, 1.18, 0.6, 0.3, 0.15)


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


def _percent(name, value, allow_zero=True, allow_hundred=True):
    number = _finite(name, value)
    low_ok = number >= 0 if allow_zero else number > 0
    high_ok = number <= 100 if allow_hundred else number < 100
    _require(low_ok and high_ok,
             f"{name} must be a percent in "
             f"{'[0, 100]' if allow_zero and allow_hundred else '(0, 100)'}")
    return number


def _share(name, value):
    number = _finite(name, value)
    _require(0 <= number <= 1,
             f"{name} must be <= 1 and >= 0 (a fraction, not %)")
    return number


def _band(name, value):
    """Validate an optional (low, high) pair; return floats or None."""
    if value is None:
        return None
    _require(isinstance(value, (list, tuple)) and len(value) == 2,
             f"{name} must be a (low, high) pair or None")
    low = _finite(f"{name} low", value[0])
    high = _finite(f"{name} high", value[1])
    _require(low <= high, f"{name} low must be <= high")
    return (low, high)


def _floor_to(value, digits):
    """Round an *allowable* quantity down, so feeding it back works."""
    factor = 10 ** digits
    return math.floor(value * factor + 1e-9) / factor


def _ceil_to(value, digits):
    """Round a *needed* quantity up, so feeding it back still works."""
    factor = 10 ** digits
    return math.ceil(value * factor - 1e-9) / factor


# ------------------------------------------------------- asphalt volumetrics
def asphalt_volumetrics(gmb, gmm, binder_content_percent,
                        aggregate_bulk_specific_gravity,
                        binder_specific_gravity=None,
                        aggregate_effective_specific_gravity=None,
                        target_air_voids_percent=4.0,
                        air_voids_tolerance_percent=1.0,
                        min_vma_percent=None,
                        nominal_max_aggregate_size_mm=None,
                        vfa_range_percent=(65.0, 75.0)):
    """Screen asphalt-mix volumetrics: Va, VMA and VFA from lab gravities.

    The identities (all percents by volume of the compacted mix
    unless stated):

    * air voids ``Va = 100 * (1 - Gmb/Gmm)`` -- bulk specific
      gravity of the compacted specimen over the theoretical
      maximum (Rice) gravity.  Gmb > Gmm is impossible and raises,
      because it means a lab or transcription error, not a mix;
    * voids in mineral aggregate
      ``VMA = 100 - Gmb * Ps / Gsb`` with ``Ps = 100 - Pb`` the
      aggregate percent by mass and Gsb the aggregate bulk specific
      gravity -- the space between aggregate particles available
      for air plus effective binder;
    * voids filled with asphalt ``VFA = 100 * (VMA - Va) / VMA`` --
      how full that space is.  Effective binder volume is
      ``Vbe = VMA - Va``.

    With ``binder_specific_gravity`` (Gb) the total binder volume
    ``Gmb * Pb / Gb`` is reported; with
    ``aggregate_effective_specific_gravity`` (Gse) as well, absorbed
    binder ``Pba = 100 * Gb * (Gse - Gsb) / (Gse * Gsb)`` (percent
    by mass of aggregate) and effective binder content
    ``Pbe = Pb - Pba * Ps / 100`` follow.  Gse below Gsb is
    impossible and raises; absorbed binder exceeding the binder
    added is flagged, since no effective binder is left to coat.

    Screens (all stated, all overridable): air voids within
    ``target_air_voids_percent`` +/- tolerance (default 4 +/- 1 %,
    the usual design target -- in Gulf heat a mix compacted well
    under target is the rutting/bleeding risk and well over it the
    ageing/ravelling risk), VMA at or above ``min_vma_percent``
    (or the stated table value for
    ``nominal_max_aggregate_size_mm`` -- pass one or the other, not
    both), and VFA inside ``vfa_range_percent`` (default 65-75 %;
    pass None to skip a screen).  ``rating`` names the first
    failing screen, or ``volumetrics_pass_screen``.
    """
    gmb = _positive("gmb", gmb)
    gmm = _positive("gmm", gmm)
    _require(gmb <= gmm,
             "gmb must be <= gmm (compacted mix cannot be denser "
             "than its theoretical maximum)")
    pb = _percent("binder_content_percent", binder_content_percent,
                  allow_zero=False, allow_hundred=False)
    gsb = _positive("aggregate_bulk_specific_gravity",
                    aggregate_bulk_specific_gravity)
    gb = (None if binder_specific_gravity is None
          else _positive("binder_specific_gravity",
                         binder_specific_gravity))
    gse = (None if aggregate_effective_specific_gravity is None
           else _positive("aggregate_effective_specific_gravity",
                          aggregate_effective_specific_gravity))
    _require(gse is None or gb is not None,
             "aggregate_effective_specific_gravity needs "
             "binder_specific_gravity (absorbed binder uses both)")
    if gse is not None:
        _require(gse >= gsb,
                 "aggregate_effective_specific_gravity must be >= "
                 "aggregate_bulk_specific_gravity")
    target_va = (None if target_air_voids_percent is None
                 else _percent("target_air_voids_percent",
                               target_air_voids_percent))
    tolerance = _nonnegative("air_voids_tolerance_percent",
                             air_voids_tolerance_percent)
    _require(min_vma_percent is None
             or nominal_max_aggregate_size_mm is None,
             "pass min_vma_percent or "
             "nominal_max_aggregate_size_mm, not both")
    if nominal_max_aggregate_size_mm is not None:
        nmas = _positive("nominal_max_aggregate_size_mm",
                         nominal_max_aggregate_size_mm)
        _require(nmas in MIN_VMA_BY_NMAS_MM,
                 f"nominal_max_aggregate_size_mm must be one of "
                 f"{tuple(MIN_VMA_BY_NMAS_MM)} for the stated VMA "
                 f"table, or pass min_vma_percent directly")
        min_vma = MIN_VMA_BY_NMAS_MM[nmas]
    elif min_vma_percent is not None:
        min_vma = _percent("min_vma_percent", min_vma_percent)
    else:
        min_vma = None
    vfa_range = _band("vfa_range_percent", vfa_range_percent)
    if vfa_range is not None:
        _require(0 <= vfa_range[0] and vfa_range[1] <= 100,
                 "vfa_range_percent must lie within [0, 100]")

    ps = 100.0 - pb
    va = 100.0 * (1.0 - gmb / gmm)
    vma = 100.0 - gmb * ps / gsb
    _require(vma > 0,
             "computed VMA must be > 0 (check gmb, binder content "
             "and aggregate gravity -- the inputs are inconsistent)")
    _require(vma >= va - 1e-9,
             "computed VMA is below air voids (inputs are "
             "inconsistent -- check gsb against gmb/gmm)")
    vbe = vma - va
    vfa = 100.0 * vbe / vma

    binder_volume = (None if gb is None else gmb * pb / gb)
    if gse is not None:
        pba = 100.0 * gb * (gse - gsb) / (gse * gsb)
        pbe = pb - pba * ps / 100.0
    else:
        pba = pbe = None

    va_ok = (None if target_va is None
              else bool(abs(va - target_va) <= tolerance + 1e-9))
    vma_ok = None if min_vma is None else bool(vma >= min_vma - 1e-9)
    vfa_ok = (None if vfa_range is None
              else bool(vfa_range[0] - 1e-9 <= vfa
                        <= vfa_range[1] + 1e-9))
    if va_ok is False:
        rating = ("air_voids_below_target_rutting_bleeding_risk"
                  if va < target_va
                  else "air_voids_above_target_ageing_ravelling_risk")
    elif vma_ok is False:
        rating = "vma_below_minimum_not_enough_room_for_binder"
    elif vfa_ok is False:
        rating = ("vfa_below_range_dry_mix" if vfa < vfa_range[0]
                  else "vfa_above_range_fat_mix")
    elif pbe is not None and pbe <= 0:
        rating = "no_effective_binder_after_absorption"
    else:
        rating = "volumetrics_pass_screen"
    return {
        "gmb": gmb,
        "gmm": gmm,
        "binder_content_percent": pb,
        "aggregate_percent": round(ps, 3),
        "air_voids_percent": round(va, 3),
        "vma_percent": round(vma, 3),
        "vfa_percent": round(vfa, 3),
        "effective_binder_volume_percent": round(vbe, 3),
        "total_binder_volume_percent": (
            None if binder_volume is None
            else round(binder_volume, 3)),
        "absorbed_binder_percent_of_aggregate": (
            None if pba is None else round(pba, 3)),
        "effective_binder_content_percent": (
            None if pbe is None else round(pbe, 3)),
        "compacted_density_kg_per_m3": round(gmb * 1000.0, 1),
        "target_air_voids_percent": target_va,
        "air_voids_deviation_percent": (
            None if target_va is None else round(va - target_va, 3)),
        "air_voids_within_tolerance": va_ok,
        "min_vma_percent": min_vma,
        "vma_margin_percent": (
            None if min_vma is None else round(vma - min_vma, 3)),
        "vma_meets_minimum": vma_ok,
        "vfa_range_percent": vfa_range,
        "vfa_within_range": vfa_ok,
        "rating": rating,
        "screening_only": True,
    }


def required_gmb_for_air_voids(gmm, target_air_voids_percent=4.0):
    """Inverse volumetrics: Gmb a specimen must reach for a Va target.

    ``Gmb = Gmm * (1 - Va/100)`` -- the compaction target behind
    "compact to 96 % of Rice gravity" for 4 % air voids.  It is the
    density the roller / gyratory must achieve, not a promise that
    achieving it at a different binder content keeps VMA/VFA sane:
    re-run :func:`asphalt_volumetrics` with the new Gmb.
    """
    gmm = _positive("gmm", gmm)
    target = _percent("target_air_voids_percent",
                      target_air_voids_percent, allow_hundred=False)
    gmb = gmm * (1.0 - target / 100.0)
    return {
        "gmm": gmm,
        "target_air_voids_percent": target,
        "required_gmb": round(gmb, 4),
        "percent_of_gmm": round(100.0 - target, 3),
        "compacted_density_kg_per_m3": round(gmb * 1000.0, 1),
        "screening_only": True,
    }


# ------------------------------------------------------------------ Marshall
def marshall_stability_screen(stability_kn, flow_mm,
                              traffic_level="heavy",
                              correction_factor=1.0,
                              air_voids_percent=None,
                              vfa_percent=None,
                              min_stability_kn=None,
                              flow_range_mm=None):
    """Screen a Marshall specimen: corrected stability, flow, quotient.

    ``stability_kn`` is the measured maximum load and ``flow_mm``
    the deformation at that load.  Specimens taller or shorter than
    the standard height are corrected by the lab's stated
    ``correction_factor`` (default 1.0 -- this module does not
    invent a correction table; pass the factor from the test
    report), giving ``corrected_stability_kn``.  The Marshall
    quotient, corrected stability over flow (kN/mm), is the
    stiffness-flavoured number: high stability with high flow is a
    plastic mix that will shove under slow heavy traffic however
    strong it looks, which is why flow has an upper screen as well
    as a lower one (too little flow is a brittle mix).

    Screens are the stated presets in :data:`MARSHALL_SCREEN` for
    ``traffic_level`` (light / medium / heavy), overridable via
    ``min_stability_kn`` / ``flow_range_mm``.  When
    ``air_voids_percent`` / ``vfa_percent`` from
    :func:`asphalt_volumetrics` are supplied they are screened
    against the same preset's bands, because a specimen can pass
    stability and still be the wrong mix volumetrically.
    ``rating`` names the first failing screen.
    """
    _require(isinstance(traffic_level, str)
             and traffic_level in MARSHALL_SCREEN,
             f"traffic_level must be one of {tuple(MARSHALL_SCREEN)}")
    preset = MARSHALL_SCREEN[traffic_level]
    stability = _nonnegative("stability_kn", stability_kn)
    flow = _positive("flow_mm", flow_mm)
    factor = _positive("correction_factor", correction_factor)
    va = (None if air_voids_percent is None
          else _percent("air_voids_percent", air_voids_percent))
    vfa = (None if vfa_percent is None
           else _percent("vfa_percent", vfa_percent))
    min_stability = (preset["min_stability_kn"]
                     if min_stability_kn is None
                     else _nonnegative("min_stability_kn",
                                       min_stability_kn))
    flow_range = (preset["flow_mm"] if flow_range_mm is None
                  else _band("flow_range_mm", flow_range_mm))
    _require(flow_range[0] >= 0, "flow_range_mm must be >= 0")

    corrected = stability * factor
    quotient = corrected / flow
    stability_ok = corrected >= min_stability - 1e-9
    flow_ok = flow_range[0] - 1e-9 <= flow <= flow_range[1] + 1e-9
    va_range = preset["air_voids_percent"]
    va_ok = (None if va is None
             else bool(va_range[0] - 1e-9 <= va <= va_range[1] + 1e-9))
    vfa_range = preset["vfa_percent"]
    vfa_ok = (None if vfa is None
              else bool(vfa_range[0] - 1e-9 <= vfa
                        <= vfa_range[1] + 1e-9))
    if not stability_ok:
        rating = "stability_below_screen"
    elif not flow_ok:
        rating = ("flow_below_range_brittle_mix" if flow < flow_range[0]
                  else "flow_above_range_plastic_mix")
    elif va_ok is False:
        rating = "air_voids_outside_screen"
    elif vfa_ok is False:
        rating = "vfa_outside_screen"
    else:
        rating = "marshall_pass_screen"
    return {
        "traffic_level": traffic_level,
        "stability_kn": stability,
        "correction_factor": factor,
        "corrected_stability_kn": round(corrected, 3),
        "min_stability_kn": min_stability,
        "stability_margin_kn": round(corrected - min_stability, 3),
        "stability_meets_screen": bool(stability_ok),
        "flow_mm": flow,
        "flow_range_mm": flow_range,
        "flow_within_range": bool(flow_ok),
        "marshall_quotient_kn_per_mm": round(quotient, 3),
        "air_voids_percent": va,
        "air_voids_range_percent": va_range,
        "air_voids_within_range": va_ok,
        "vfa_percent": vfa,
        "vfa_range_percent": vfa_range,
        "vfa_within_range": vfa_ok,
        "compaction_blows_per_side": preset[
            "compaction_blows_per_side"],
        "rating": rating,
        "screening_only": True,
    }


# ----------------------------------------------------------------- gradation
def _gradation_inputs(sieve_sizes_mm, percent_passing):
    _require(isinstance(sieve_sizes_mm, (list, tuple))
             and isinstance(percent_passing, (list, tuple)),
             "sieve_sizes_mm and percent_passing must be lists "
             "or tuples")
    _require(len(sieve_sizes_mm) == len(percent_passing)
             and sieve_sizes_mm,
             "sieve_sizes_mm and percent_passing must be the same "
             "non-empty length")
    sieves = [_positive("sieve_sizes_mm entry", s)
              for s in sieve_sizes_mm]
    _require(len(set(sieves)) == len(sieves),
             "sieve_sizes_mm must not repeat a sieve")
    passing = [_percent("percent_passing entry", p)
               for p in percent_passing]
    pairs = sorted(zip(sieves, passing), reverse=True)
    for (coarse_s, coarse_p), (fine_s, fine_p) in zip(pairs,
                                                      pairs[1:]):
        _require(fine_p <= coarse_p + 1e-9,
                 "percent_passing must not increase as sieve size "
                 f"decreases ({fine_p}% passes {fine_s} mm but only "
                 f"{coarse_p}% passes {coarse_s} mm)")
    return pairs


def _optional_per_sieve(name, values, sieves):
    if values is None:
        return None
    _require(isinstance(values, (list, tuple))
             and len(values) == len(sieves),
             f"{name} must have one entry per sieve "
             f"({len(sieves)} entries, in the order given)")
    return [_percent(f"{name} entry", v) for v in values]


def aggregate_gradation(sieve_sizes_mm, percent_passing,
                        lower_limits_percent=None,
                        upper_limits_percent=None,
                        target_percent=None):
    """Screen an aggregate gradation: retained, envelope, NMAS, FM.

    Inputs are parallel lists in any sieve order; results are
    reported coarse-to-fine.  Percent passing must not increase as
    sieves get finer -- a violation is a lab/transcription error
    and raises rather than being averaged away.  Per sieve the
    screen reports percent retained on that sieve (the drop in
    passing from the next-coarser sieve), cumulative retained
    (``100 - passing``), and, when a stated envelope is supplied
    (``lower_limits_percent`` / ``upper_limits_percent``, in the
    *input* order), whether passing lies inside it and by how much
    it misses when it does not.  The envelope is the caller's
    specification input; this module asserts no gradation band.
    ``target_percent`` (or the envelope midpoint when both limits
    are given) gives a mean absolute deviation from target -- a
    gradation can hug one edge of its envelope on every sieve,
    pass, and still be a different mix from the one designed.

    Nominal maximum aggregate size follows the usual definition:
    one sieve larger than the first sieve to retain more than
    10 % cumulatively (``None`` when even the coarsest sieve
    retains over 10 %, i.e. NMAS is above the stack supplied).
    Fineness modulus is the sum of cumulative retained on the
    standard 4.75 mm to 0.15 mm sieves over 100, reported only
    when the full standard set is present -- a partial sum would
    be a different number wearing the same name.  The pan fraction
    is the percent passing the finest sieve.
    """
    pairs = _gradation_inputs(sieve_sizes_mm, percent_passing)
    sieves_in = [_positive("sieve_sizes_mm entry", s)
                 for s in sieve_sizes_mm]
    lower_in = _optional_per_sieve("lower_limits_percent",
                                   lower_limits_percent, sieves_in)
    upper_in = _optional_per_sieve("upper_limits_percent",
                                   upper_limits_percent, sieves_in)
    target_in = _optional_per_sieve("target_percent", target_percent,
                                    sieves_in)
    if lower_in is not None and upper_in is not None:
        for low, high in zip(lower_in, upper_in):
            _require(low <= high,
                     "lower_limits_percent must be <= "
                     "upper_limits_percent on every sieve")
    by_sieve = {}
    for i, sieve in enumerate(sieves_in):
        by_sieve[sieve] = {
            "lower": None if lower_in is None else lower_in[i],
            "upper": None if upper_in is None else upper_in[i],
            "target": None if target_in is None else target_in[i],
        }

    rows = []
    previous_passing = 100.0
    for sieve, passing in pairs:
        limits = by_sieve[sieve]
        low, high, target = (limits["lower"], limits["upper"],
                             limits["target"])
        if target is None and low is not None and high is not None:
            target = (low + high) / 2.0
        within = None
        deviation_outside = None
        if low is not None or high is not None:
            within = bool((low is None or passing >= low - 1e-9)
                          and (high is None
                               or passing <= high + 1e-9))
            deviation_outside = round(
                max(0.0,
                    (low - passing) if low is not None else 0.0,
                    (passing - high) if high is not None else 0.0), 3)
        rows.append({
            "sieve_mm": sieve,
            "percent_passing": passing,
            "percent_retained_on_sieve": round(
                previous_passing - passing, 3),
            "cumulative_percent_retained": round(100.0 - passing, 3),
            "lower_limit_percent": low,
            "upper_limit_percent": high,
            "target_percent": (None if target is None
                               else round(target, 3)),
            "deviation_from_target_percent": (
                None if target is None
                else round(passing - target, 3)),
            "within_envelope": within,
            "deviation_outside_envelope_percent": deviation_outside,
        })
        previous_passing = passing

    checked = [r for r in rows if r["within_envelope"] is not None]
    failing = [r for r in checked if not r["within_envelope"]]
    deviations = [abs(r["deviation_from_target_percent"])
                  for r in rows
                  if r["deviation_from_target_percent"] is not None]
    nmas = None
    for i, row in enumerate(rows):
        if row["cumulative_percent_retained"] > 10.0 + 1e-9:
            nmas = rows[i - 1]["sieve_mm"] if i > 0 else None
            break
    else:
        nmas = rows[-1]["sieve_mm"]
    passing_by_sieve = dict(pairs)
    if all(s in passing_by_sieve
           for s in _FINENESS_MODULUS_SIEVES_MM):
        fineness_modulus = round(
            sum(100.0 - passing_by_sieve[s]
                for s in _FINENESS_MODULUS_SIEVES_MM) / 100.0, 3)
    else:
        fineness_modulus = None
    if not checked:
        rating = "no_envelope_supplied"
    elif failing:
        rating = "gradation_outside_envelope"
    else:
        rating = "gradation_within_envelope"
    return {
        "sieves": rows,
        "pan_percent": rows[-1]["percent_passing"],
        "nominal_max_aggregate_size_mm": nmas,
        "fineness_modulus": fineness_modulus,
        "sieves_checked": len(checked),
        "sieves_outside_envelope": len(failing),
        "max_deviation_outside_envelope_percent": (
            None if not checked else max(
                r["deviation_outside_envelope_percent"]
                for r in checked)),
        "mean_abs_deviation_from_target_percent": (
            None if not deviations
            else round(sum(deviations) / len(deviations), 3)),
        "rating": rating,
        "screening_only": True,
    }


def blend_gradation(sieve_sizes_mm, stockpile_passing_percent,
                    proportions, lower_limits_percent=None,
                    upper_limits_percent=None, target_percent=None):
    """Blend stockpiles by mass share and screen the combined gradation.

    ``stockpile_passing_percent`` is one percent-passing list per
    stockpile (same sieve order as ``sieve_sizes_mm``) and
    ``proportions`` the mass shares, which must sum to 1 -- a blend
    that sums to 0.9 is a missing stockpile, not a rounding choice,
    and raises.  Blended passing on each sieve is the share-weighted
    mean, then screened by :func:`aggregate_gradation` against the
    stated envelope.  This is the forward check behind trial
    blending: adjust proportions until the blend sits inside the
    envelope *and* near target, not merely inside it.
    """
    _require(isinstance(stockpile_passing_percent, (list, tuple))
             and stockpile_passing_percent,
             "stockpile_passing_percent must be a non-empty list "
             "of percent-passing lists")
    _require(isinstance(proportions, (list, tuple))
             and len(proportions) == len(stockpile_passing_percent),
             "proportions must have one entry per stockpile")
    shares = [_share("proportions entry", p) for p in proportions]
    _require(abs(sum(shares) - 1.0) <= 1e-6,
             "proportions must sum to 1 (mass shares, not %)")
    _require(isinstance(sieve_sizes_mm, (list, tuple))
             and sieve_sizes_mm,
             "sieve_sizes_mm must be a non-empty list")
    blended = [0.0] * len(sieve_sizes_mm)
    for share, passing in zip(shares, stockpile_passing_percent):
        _require(isinstance(passing, (list, tuple))
                 and len(passing) == len(sieve_sizes_mm),
                 "each stockpile must have one percent-passing "
                 "entry per sieve")
        for i, value in enumerate(passing):
            blended[i] += share * _percent(
                "stockpile_passing_percent entry", value)
    blended = [round(v, 3) for v in blended]
    result = aggregate_gradation(
        list(sieve_sizes_mm), blended,
        lower_limits_percent=lower_limits_percent,
        upper_limits_percent=upper_limits_percent,
        target_percent=target_percent)
    result["proportions"] = shares
    result["blended_percent_passing"] = blended
    return result


# ------------------------------------------------------------ concrete joints
def concrete_joint_spacing(slab_thickness_mm, slab_width_m=None,
                           road_length_m=None,
                           proposed_spacing_m=None,
                           max_spacing_factor=24.0,
                           max_spacing_m=6.0,
                           max_length_width_ratio=1.25,
                           temperature_drop_c=30.0,
                           thermal_coefficient_per_c=10e-6,
                           shrinkage_strain=0.0,
                           joint_width_mm=None,
                           sealant_movement_share=0.25):
    """Screen transverse joint spacing for a plain concrete slab.

    The stated rule is the classic plain-concrete screen: spacing
    at most ``max_spacing_factor`` times slab thickness (default
    24, so a 250 mm slab screens at 6.0 m), capped at
    ``max_spacing_m`` (default 6.0 m however thick the slab), and,
    when ``slab_width_m`` is given, at most
    ``max_length_width_ratio`` times the width (default 1.25 --
    long thin panels crack across the middle).  The recommendation
    is the smallest of the three, rounded *down* to 0.1 m so it
    still satisfies every rule it came from.  ``governing_rule``
    names which constraint set it, because the fix differs: a
    thickness-governed spacing wants a thicker slab or dowels /
    reinforcement (outside this screen), a width-governed one
    wants a longitudinal joint.

    Joint opening is screened from thermal contraction plus drying
    shrinkage: ``movement = (alpha * delta_T + shrinkage_strain)
    * spacing`` at the recommended spacing (or the actual panel
    length when ``road_length_m`` splits the road into whole
    panels).  Defaults state alpha = 10e-6 /degC and a 30 degC drop
    from placing / curing temperature to the coldest service
    condition; shrinkage defaults to 0 so it is never silently
    double-counted -- state it when the mix data exists.  With
    ``joint_width_mm`` the sealant strain (movement over width) is
    checked against ``sealant_movement_share`` (default 0.25, a
    +/-25 % movement-capability sealant), and the width that
    sealant would need is reported rounded up to whole mm.

    With ``proposed_spacing_m`` the proposal is checked against
    the same rules.  This screens spacing and opening only: load
    transfer (dowels), base support, curling/warping stress and
    reinforcement are design inputs this module does not assert.
    """
    thickness = _positive("slab_thickness_mm", slab_thickness_mm)
    width = (None if slab_width_m is None
             else _positive("slab_width_m", slab_width_m))
    length = (None if road_length_m is None
              else _positive("road_length_m", road_length_m))
    proposed = (None if proposed_spacing_m is None
                else _positive("proposed_spacing_m",
                               proposed_spacing_m))
    factor = _positive("max_spacing_factor", max_spacing_factor)
    cap = _positive("max_spacing_m", max_spacing_m)
    ratio_limit = _positive("max_length_width_ratio",
                            max_length_width_ratio)
    delta_t = _nonnegative("temperature_drop_c", temperature_drop_c)
    alpha = _positive("thermal_coefficient_per_c",
                      thermal_coefficient_per_c)
    shrinkage = _nonnegative("shrinkage_strain", shrinkage_strain)
    _require(shrinkage < 0.01,
             "shrinkage_strain must be a strain (e.g. 0.0004), "
             "not percent")
    joint_width = (None if joint_width_mm is None
                   else _positive("joint_width_mm", joint_width_mm))
    sealant_share = _share("sealant_movement_share",
                           sealant_movement_share)
    _require(sealant_share > 0, "sealant_movement_share must be > 0")

    by_thickness = factor * thickness / 1000.0
    by_width = None if width is None else ratio_limit * width
    candidates = [("thickness_factor", by_thickness),
                  ("spacing_cap", cap)]
    if by_width is not None:
        candidates.append(("length_width_ratio", by_width))
    governing, limit = min(candidates, key=lambda c: c[1])
    recommended = _floor_to(limit, 1)
    _require(recommended > 0,
             "screened spacing rounds to zero -- slab too thin "
             "for this screen")

    if length is not None:
        panels = math.ceil(length / recommended - 1e-9)
        actual_spacing = length / panels
        transverse_joints = panels - 1
    else:
        panels = None
        actual_spacing = recommended
        transverse_joints = None
    strain = alpha * delta_t + shrinkage
    movement_mm = strain * actual_spacing * 1000.0
    required_width = _ceil_to(movement_mm / sealant_share, 0)
    sealant_strain = (None if joint_width is None
                      else movement_mm / joint_width)
    sealant_ok = (None if joint_width is None
                  else bool(sealant_strain
                            <= sealant_share + 1e-9))

    if proposed is None:
        proposed_ok = None
        proposed_rating = None
    else:
        proposed_ok = bool(proposed <= limit + 1e-9)
        proposed_rating = ("proposed_spacing_within_screen"
                           if proposed_ok
                           else "proposed_spacing_exceeds_screen")
    return {
        "slab_thickness_mm": thickness,
        "slab_width_m": width,
        "max_spacing_by_thickness_m": round(by_thickness, 3),
        "max_spacing_cap_m": cap,
        "max_spacing_by_width_m": (
            None if by_width is None else round(by_width, 3)),
        "governing_rule": governing,
        "recommended_spacing_m": round(recommended, 1),
        "spacing_to_thickness_ratio": round(
            recommended * 1000.0 / thickness, 2),
        "length_width_ratio": (
            None if width is None
            else round(recommended / width, 3)),
        "road_length_m": length,
        "panels": panels,
        "actual_panel_length_m": round(actual_spacing, 3),
        "internal_transverse_joints": transverse_joints,
        "temperature_drop_c": delta_t,
        "contraction_strain": round(strain, 8),
        "joint_opening_mm": round(movement_mm, 3),
        "joint_width_mm": joint_width,
        "sealant_strain_share": (
            None if sealant_strain is None
            else round(sealant_strain, 4)),
        "sealant_movement_share": sealant_share,
        "sealant_within_movement_capability": sealant_ok,
        "required_joint_width_mm": required_width,
        "proposed_spacing_m": proposed,
        "proposed_within_screen": proposed_ok,
        "rating": (proposed_rating
                   if proposed_rating is not None
                   else "spacing_calculated"),
        "screening_only": True,
    }


# ------------------------------------------------- bitumen temperature-viscosity
def _walther_fit(reference_points):
    """Fit log10(log10(nu+0.7)) = A - B*log10(T_K) through two points.

    ``reference_points`` is ``((temp_c, viscosity_cst), (temp_c,
    viscosity_cst))`` from lab viscometry.  Viscosity must fall as
    temperature rises; a fit with B <= 0 means the points are
    swapped, from different binders, or wrong, and raises.
    """
    _require(isinstance(reference_points, (list, tuple))
             and len(reference_points) == 2,
             "reference_points must be two (temperature_c, "
             "viscosity_cst) pairs")
    points = []
    for i, point in enumerate(reference_points):
        _require(isinstance(point, (list, tuple)) and len(point) == 2,
                 f"reference_points[{i}] must be a "
                 "(temperature_c, viscosity_cst) pair")
        temp = _finite(f"reference_points[{i}] temperature_c",
                       point[0])
        _require(temp > -273.15,
                 f"reference_points[{i}] temperature_c must be "
                 "above absolute zero")
        viscosity = _positive(
            f"reference_points[{i}] viscosity_cst", point[1])
        _require(viscosity > 0.3,
                 f"reference_points[{i}] viscosity_cst must be "
                 "> 0.3 cSt for the Walther log-log relation")
        points.append((temp, viscosity))
    (t1, nu1), (t2, nu2) = points
    _require(t1 != t2,
             "reference_points must be at two different temperatures")

    def y(nu):
        return math.log10(math.log10(nu + 0.7))

    def x(temp_c):
        return math.log10(temp_c + 273.15)

    slope_b = (y(nu1) - y(nu2)) / (x(t2) - x(t1))
    _require(slope_b > 0,
             "viscosity must decrease as temperature increases "
             "(check the reference points)")
    intercept_a = y(nu1) + slope_b * x(t1)
    return intercept_a, slope_b, points


def _viscosity_from_fit(intercept_a, slope_b, temperature_c):
    y = intercept_a - slope_b * math.log10(temperature_c + 273.15)
    return 10.0 ** (10.0 ** y) - 0.7


def _temperature_from_fit(intercept_a, slope_b, viscosity_cst):
    y = math.log10(math.log10(viscosity_cst + 0.7))
    return 10.0 ** ((intercept_a - y) / slope_b) - 273.15


def bitumen_viscosity_at_temperature(temperature_c, reference_points):
    """Bitumen kinematic viscosity at a temperature (Walther relation).

    Fits the ASTM D341 / Walther log-log relation
    ``log10(log10(nu + 0.7)) = A - B * log10(T_K)`` exactly through
    two measured ``reference_points`` of ``(temperature_c,
    viscosity_cst)`` and evaluates it at ``temperature_c``.
    Two points determine the line, so the screen reproduces both
    measurements exactly and interpolates / extrapolates smoothly;
    extrapolation far outside the measured range (e.g. from
    60/135 degC lab points down to service temperature, or up to
    an overheated plant) is flagged with
    ``extrapolating_beyond_reference_range`` because ageing,
    wax and polymer networks bend the real curve there.  Viscosity
    falls steeply with temperature -- roughly halving for a
    10-15 degC rise in the mixing range for a typical paving
    binder -- which is why a plant running 15 degC hot is not
    "a bit thin" but a different material, and ageing faster.
    """
    temp = _finite("temperature_c", temperature_c)
    _require(temp > -273.15,
             "temperature_c must be above absolute zero")
    intercept_a, slope_b, points = _walther_fit(reference_points)
    viscosity = _viscosity_from_fit(intercept_a, slope_b, temp)
    temps = [p[0] for p in points]
    return {
        "temperature_c": temp,
        "viscosity_cst": round(viscosity, 2),
        "walther_intercept_a": round(intercept_a, 4),
        "walther_slope_b": round(slope_b, 4),
        "reference_points": points,
        "extrapolating_beyond_reference_range": bool(
            temp < min(temps) or temp > max(temps)),
        "viscosity_if_10c_hotter_cst": round(
            _viscosity_from_fit(intercept_a, slope_b, temp + 10.0), 2),
        "viscosity_if_10c_cooler_cst": round(
            _viscosity_from_fit(intercept_a, slope_b, temp - 10.0), 2)
        if temp - 10.0 > -273.15 else None,
        "screening_only": True,
    }


def bitumen_temperature_for_viscosity(viscosity_cst, reference_points):
    """Inverse Walther screen: temperature for a target viscosity.

    Solves the relation in :func:`bitumen_viscosity_at_temperature`
    for temperature.  This is the arithmetic behind equiviscous
    mixing/compaction temperatures; feeding the result back into
    :func:`bitumen_viscosity_at_temperature` returns the target.
    """
    viscosity = _positive("viscosity_cst", viscosity_cst)
    _require(viscosity > 0.3,
             "viscosity_cst must be > 0.3 cSt for the Walther "
             "log-log relation")
    intercept_a, slope_b, points = _walther_fit(reference_points)
    temp = _temperature_from_fit(intercept_a, slope_b, viscosity)
    viscosities = [p[1] for p in points]
    return {
        "viscosity_cst": viscosity,
        "temperature_c": round(temp, 2),
        "walther_intercept_a": round(intercept_a, 4),
        "walther_slope_b": round(slope_b, 4),
        "reference_points": points,
        "extrapolating_beyond_reference_range": bool(
            viscosity < min(viscosities)
            or viscosity > max(viscosities)),
        "screening_only": True,
    }


def _viscosity_band(process, viscosity_range_cst):
    if viscosity_range_cst is not None:
        band = _band("viscosity_range_cst", viscosity_range_cst)
        _require(band[0] > 0.3,
                 "viscosity_range_cst must be > 0.3 cSt")
        return band
    _require(isinstance(process, str)
             and process in EQUIVISCOUS_RANGE_CST,
             f"process must be one of {tuple(EQUIVISCOUS_RANGE_CST)} "
             "or pass viscosity_range_cst")
    return EQUIVISCOUS_RANGE_CST[process]


def equiviscous_temperature_range(reference_points, process="mixing",
                                  viscosity_range_cst=None):
    """Equiviscous temperature range for mixing or compaction.

    Converts the stated viscosity band for ``process`` (see
    :data:`EQUIVISCOUS_RANGE_CST`, overridable via
    ``viscosity_range_cst``) into temperatures through the Walther
    fit: the *hot* end of the range is the low-viscosity end,
    because hotter binder is thinner.  The midpoint-viscosity
    temperature is the single number to set a plant by.  Stated
    assumption, unmodified binder only: polymer-modified binders
    are routinely mixed hotter than equiviscous rules suggest and
    their supplier temperatures govern.
    """
    band = _viscosity_band(process, viscosity_range_cst)
    intercept_a, slope_b, points = _walther_fit(reference_points)
    hot = _temperature_from_fit(intercept_a, slope_b, band[0])
    cold = _temperature_from_fit(intercept_a, slope_b, band[1])
    midpoint_viscosity = (band[0] + band[1]) / 2.0
    midpoint_temp = _temperature_from_fit(intercept_a, slope_b,
                                          midpoint_viscosity)
    return {
        "process": process if viscosity_range_cst is None else None,
        "viscosity_range_cst": band,
        "temperature_range_c": (round(cold, 2), round(hot, 2)),
        "midpoint_viscosity_cst": midpoint_viscosity,
        "midpoint_temperature_c": round(midpoint_temp, 2),
        "reference_points": points,
        "screening_only": True,
    }


def bitumen_temperature_viscosity_screen(temperature_c,
                                         reference_points,
                                         process="mixing",
                                         viscosity_range_cst=None):
    """Screen a plant / paving temperature against the equiviscous band.

    Reports the binder viscosity at ``temperature_c``, whether it
    sits in the stated band for ``process``, and the temperature
    adjustment to the band midpoint -- positive means heat up
    (binder too thick to coat / compact), negative means cool
    down (too thin: draindown, tender mix, accelerated ageing).
    A compaction temperature that arrives on site below the band
    after a long hot haul is the classic cause of low in-situ
    density and high air voids, which connects this screen back
    to :func:`asphalt_volumetrics`.
    """
    band = _viscosity_band(process, viscosity_range_cst)
    at_temp = bitumen_viscosity_at_temperature(temperature_c,
                                               reference_points)
    equiviscous = equiviscous_temperature_range(
        reference_points, process=process,
        viscosity_range_cst=viscosity_range_cst)
    viscosity = at_temp["viscosity_cst"]
    within = band[0] - 1e-9 <= viscosity <= band[1] + 1e-9
    if within:
        rating = "within_equiviscous_range"
    elif viscosity > band[1]:
        rating = "too_viscous_heat_up"
    else:
        rating = "too_thin_cool_down"
    return {
        "temperature_c": at_temp["temperature_c"],
        "viscosity_cst": viscosity,
        "process": equiviscous["process"],
        "viscosity_range_cst": band,
        "temperature_range_c": equiviscous["temperature_range_c"],
        "midpoint_temperature_c":
            equiviscous["midpoint_temperature_c"],
        "temperature_adjustment_to_midpoint_c": round(
            equiviscous["midpoint_temperature_c"]
            - at_temp["temperature_c"], 2),
        "within_range": bool(within),
        "extrapolating_beyond_reference_range":
            at_temp["extrapolating_beyond_reference_range"],
        "rating": rating,
        "screening_only": True,
    }


# ----------------------------------------------------------------- integrated
def asphalt_mix_screen(gmb, gmm, binder_content_percent,
                       aggregate_bulk_specific_gravity,
                       stability_kn, flow_mm,
                       traffic_level="heavy",
                       binder_specific_gravity=None,
                       aggregate_effective_specific_gravity=None,
                       nominal_max_aggregate_size_mm=None,
                       gradation=None):
    """Combined mix screen: volumetrics + Marshall (+ gradation).

    Runs :func:`asphalt_volumetrics` with the stated VMA table and
    the traffic preset's VFA band, :func:`marshall_stability_screen`
    fed the computed air voids and VFA, and -- when ``gradation``
    is given as a dict of :func:`aggregate_gradation` arguments
    (``sieve_sizes_mm``, ``percent_passing``, optionally the
    envelope) -- the gradation envelope check.  ``rating`` is
    ``mix_passes_all_screens`` only when every supplied screen
    passes; otherwise it names the failing parts, because the fix
    for a volumetric failure (binder content / aggregate structure)
    is different from the fix for a stability failure and both
    differ from re-blending stockpiles.  One specimen passing is a
    screen, not a mix design: design needs the binder-content
    series, moisture sensitivity and performance tests this module
    does not assert.
    """
    _require(isinstance(traffic_level, str)
             and traffic_level in MARSHALL_SCREEN,
             f"traffic_level must be one of {tuple(MARSHALL_SCREEN)}")
    volumetrics = asphalt_volumetrics(
        gmb, gmm, binder_content_percent,
        aggregate_bulk_specific_gravity,
        binder_specific_gravity=binder_specific_gravity,
        aggregate_effective_specific_gravity=(
            aggregate_effective_specific_gravity),
        nominal_max_aggregate_size_mm=nominal_max_aggregate_size_mm,
        vfa_range_percent=MARSHALL_SCREEN[traffic_level][
            "vfa_percent"])
    marshall = marshall_stability_screen(
        stability_kn, flow_mm, traffic_level=traffic_level,
        air_voids_percent=volumetrics["air_voids_percent"],
        vfa_percent=volumetrics["vfa_percent"])
    gradation_result = None
    if gradation is not None:
        _require(isinstance(gradation, dict),
                 "gradation must be a dict of aggregate_gradation "
                 "arguments or None")
        _require("sieve_sizes_mm" in gradation
                 and "percent_passing" in gradation,
                 "gradation needs sieve_sizes_mm and "
                 "percent_passing")
        gradation_result = aggregate_gradation(**gradation)
    failures = []
    if volumetrics["rating"] != "volumetrics_pass_screen":
        failures.append("volumetrics")
    if marshall["rating"] != "marshall_pass_screen":
        failures.append("marshall")
    if (gradation_result is not None
            and gradation_result["rating"]
            == "gradation_outside_envelope"):
        failures.append("gradation")
    return {
        "traffic_level": traffic_level,
        "volumetrics": volumetrics,
        "marshall": marshall,
        "gradation": gradation_result,
        "failing_screens": failures,
        "rating": ("mix_passes_all_screens" if not failures
                   else "mix_fails_" + "_and_".join(failures)),
        "screening_only": True,
    }
