"""Road-drainage screening -- runoff, gutters, inlets, culverts, ponding.

Preliminary / educational estimates, in the spirit of the rest of
MuroorKit: every runoff coefficient, IDF parameter, roughness,
interception efficiency, loss coefficient, spacing cap and depth
band below is a *stated assumption* to calibrate with local data
(IDF curves from rain gauges, surveyed cross/longitudinal slopes,
inlet and culvert inventories, observed flood marks), not a design
standard and not an official specification of any Saudi authority.
No road, wadi crossing or catchment in any Saudi city is described
anywhere in this module; all such numbers are inputs.

Saudi context that motivates the screens: rain is rare but can be
intense and short, falling on sealed carriageways, crusted desert
and rocky catchments that run off far more than an annual-average
intuition suggests; wide, flat arterials spread gutter flow across
travelled lanes long before the pipes downstream are full; inlets
clog with sand and debris between storms, so the first storm of a
season meets the dirtiest drainage system of the year; and wadi
culverts that pass a Manning barrel check can still flood the road
because the *inlet*, the tailwater or a partial blockage controls
the headwater.  Each function below therefore reports the failure
mode as plainly as the headline number: bypass flow, encroachment
into the lane, which control governs the culvert, and how deep the
sag ponds if the inlets do not work.

How this composes with neighbours: :mod:`muroorkit.climate_roads`
has a first-pass rational flow, Manning culvert capacity and
triangular-gutter flow; here the drainage questions are taken one
step further -- composite catchments and IDF intensity, spread
against an allowable width, curb-inlet interception and spacing,
culvert *headwater* under inlet vs outlet control, and ponding
depth in a sag.  Weather operations are in
:mod:`muroorkit.weather_ops`; pavement and geometry in
:mod:`muroorkit.pavement` / :mod:`muroorkit.geometry`.

Units are explicit in argument names.  Slopes are m/m (0.02 = 2 %),
not percent.  Shares are fractions in [0, 1], not percent.  Flows
are m3/s unless a name says otherwise.  Pure standard library.
"""
import math

__all__ = [
    "RUNOFF_COEFFICIENT_SCREEN",
    "GUTTER_KU_METRIC",
    "PONDING_DEPTH_BANDS_M",
    "composite_runoff_coefficient",
    "time_of_concentration_kirpich",
    "rainfall_intensity_idf",
    "rational_method_runoff",
    "gutter_capacity_at_spread",
    "gutter_spread",
    "curb_inlet_interception",
    "inlet_spacing",
    "culvert_critical_depth",
    "culvert_headwater_screen",
    "culvert_capacity_at_headwater",
    "ponding_depth",
    "road_drainage_screen",
]

# Stated runoff-coefficient placeholders by surface, for composite
# catchments.  These are screening values in the usual textbook
# ranges, NOT measured Saudi values: a crusted or rocky desert
# catchment in a short intense storm can run off like a much more
# sealed surface, and a sand sheet that has not crusted can absorb
# almost everything.  Replace with local observation / the governing
# drainage manual's values, passed in per segment.
RUNOFF_COEFFICIENT_SCREEN = {
    "asphalt_or_concrete": 0.90,
    "roof": 0.90,
    "paved_yard": 0.80,
    "compacted_gravel": 0.55,
    "rocky_desert": 0.45,
    "crusted_desert": 0.35,
    "sparse_scrub": 0.25,
    "sand": 0.15,
    "landscaped": 0.20,
}

#: Metric constant in the HEC-22 triangular-gutter equation.
GUTTER_KU_METRIC = 0.376

# Stated ponding-depth bands (m) for ranking, not standards:
# roughly ankle depth, kerb height, and the depth at which ordinary
# cars start to be in real trouble.  The governing allowable depth
# for a site is an input (``allowable_depth_m``), not asserted here.
PONDING_DEPTH_BANDS_M = (0.05, 0.15, 0.30)

_GRAVITY_M_S2 = 9.81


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


def _share(name, value):
    number = _finite(name, value)
    _require(0.0 <= number <= 1.0,
             f"{name} must be between 0 and 1 (a fraction, not %)")
    return number


def _whole(name, value, minimum=1):
    number = _finite(name, value)
    _require(number == int(number) and number >= minimum,
             f"{name} must be a whole number >= {minimum}")
    return int(number)


def _ceil_to(value, digits):
    """Round a *needed* quantity up, so feeding it back still works."""
    factor = 10 ** digits
    return math.ceil(value * factor - 1e-9) / factor


def _floor_to(value, digits):
    """Round an *allowable* quantity down, so feeding it back works."""
    factor = 10 ** digits
    return math.floor(value * factor + 1e-9) / factor


def _gutter_flow(spread_m, cross_slope, longitudinal_slope, manning_n):
    """HEC-22 triangular-gutter flow at a spread (internal, raw)."""
    return (GUTTER_KU_METRIC / manning_n
            * cross_slope ** (5.0 / 3.0)
            * math.sqrt(longitudinal_slope)
            * spread_m ** (8.0 / 3.0))


def _gutter_spread_raw(flow_m3_s, cross_slope, longitudinal_slope,
                       manning_n):
    if flow_m3_s == 0:
        return 0.0
    return (flow_m3_s * manning_n
            / (GUTTER_KU_METRIC * cross_slope ** (5.0 / 3.0)
               * math.sqrt(longitudinal_slope))) ** (3.0 / 8.0)


# ------------------------------------------------------------- hydrology
def composite_runoff_coefficient(segments):
    """Area-weighted runoff coefficient of a mixed catchment.

    ``segments`` is a list of ``(area_ha, coefficient_or_surface)``
    pairs or dicts with ``area_ha`` plus ``runoff_coefficient`` or
    ``surface_type`` (a key of :data:`RUNOFF_COEFFICIENT_SCREEN`).
    The composite is ``sum(C_i * A_i) / sum(A_i)`` -- the only
    averaging the rational method supports.  It hides timing: a
    small sealed area near the outlet can deliver its peak before a
    large sandy area contributes anything, so for catchments whose
    parts have very different response times, run
    :func:`rational_method_runoff` per part and think about the
    coincidence of peaks rather than trusting one composite C.
    Zero-area segments are ignored; a catchment with no area, an
    unknown surface or a coefficient outside [0, 1] raises.
    """
    _require(isinstance(segments, (list, tuple)) and segments,
             "segments must be a non-empty list")
    parsed = []
    for segment in segments:
        if isinstance(segment, dict):
            _require("area_ha" in segment,
                     "segment dicts need area_ha")
            area = _nonnegative("segment area_ha", segment["area_ha"])
            if "runoff_coefficient" in segment:
                coeff = _share("segment runoff_coefficient",
                               segment["runoff_coefficient"])
                surface = segment.get("surface_type")
            else:
                surface = segment.get("surface_type")
                _require(isinstance(surface, str)
                         and surface in RUNOFF_COEFFICIENT_SCREEN,
                         "segment needs runoff_coefficient or a "
                         f"surface_type in {tuple(RUNOFF_COEFFICIENT_SCREEN)}")
                coeff = RUNOFF_COEFFICIENT_SCREEN[surface]
        elif isinstance(segment, (list, tuple)) and len(segment) == 2:
            area = _nonnegative("segment area_ha", segment[0])
            if isinstance(segment[1], str):
                surface = segment[1]
                _require(surface in RUNOFF_COEFFICIENT_SCREEN,
                         f"surface_type must be one of "
                         f"{tuple(RUNOFF_COEFFICIENT_SCREEN)}")
                coeff = RUNOFF_COEFFICIENT_SCREEN[surface]
            else:
                surface = None
                coeff = _share("segment runoff_coefficient", segment[1])
        else:
            raise ValueError(
                "each segment must be (area_ha, coefficient_or_surface) "
                "or a dict with area_ha and runoff_coefficient / "
                "surface_type")
        if area > 0:
            parsed.append({"area_ha": area, "runoff_coefficient": coeff,
                           "surface_type": surface})
    _require(parsed, "segments must contain some positive area")
    total_area = sum(s["area_ha"] for s in parsed)
    weighted = sum(s["area_ha"] * s["runoff_coefficient"]
                   for s in parsed)
    return {
        "segments": parsed,
        "total_area_ha": round(total_area, 4),
        "composite_runoff_coefficient": round(weighted / total_area, 4),
        "impervious_equivalent_area_ha": round(weighted, 4),
        "screening_only": True,
    }


def time_of_concentration_kirpich(flow_length_m, slope,
                                  minimum_tc_min=5.0):
    """Kirpich time of concentration screen, minutes.

    ``Tc = 0.0195 * L**0.77 * S**(-0.385)`` with ``flow_length_m``
    the longest flow path (m) and ``slope`` its average gradient
    (m/m).  Kirpich was fitted on small rural catchments; on a
    sealed road catchment the flow is mostly gutter/pipe flow and
    Tc can be much shorter, while a flat sandy catchment can be far
    slower.  Treat it as an order-of-magnitude screen for choosing
    the IDF duration, and state a ``minimum_tc_min`` floor (default
    5 min, a common screening placeholder) because IDF curves
    extrapolated to 1-2 minute durations claim intensities no gauge
    supports.  Both the raw and the adopted (floored) values are
    reported so the floor never silently governs.
    """
    length = _positive("flow_length_m", flow_length_m)
    gradient = _positive("slope", slope)
    minimum = _nonnegative("minimum_tc_min", minimum_tc_min)
    raw = 0.0195 * length ** 0.77 * gradient ** -0.385
    return {
        "flow_length_m": length,
        "slope": gradient,
        "kirpich_tc_min": round(raw, 2),
        "minimum_tc_min": minimum,
        "adopted_tc_min": round(max(raw, minimum), 2),
        "floor_governs": bool(raw < minimum),
        "screening_only": True,
    }


def rainfall_intensity_idf(duration_min, idf_a=1200.0, idf_b_min=10.0,
                           idf_c=0.8):
    """Rainfall intensity from a stated IDF curve, mm/h.

    ``i = a / (duration + b) ** c`` with duration in minutes.  The
    defaults (a=1200, b=10, c=0.8, giving about 63 mm/h at 30 min
    and 112 mm/h at 10 min) are *placeholders chosen so the
    arithmetic is transparent*, not Saudi IDF values for any return
    period or city: the governing curve -- return period, city,
    climate allowance -- is an input to pass in.  Intensity falls
    with duration, which is the whole rational-method trade: a
    longer time of concentration means a longer, weaker design
    storm.  Rainfall depth over the duration is reported alongside,
    because volume (ponding, storage) needs depth, not intensity.
    """
    duration = _positive("duration_min", duration_min)
    a = _positive("idf_a", idf_a)
    b = _nonnegative("idf_b_min", idf_b_min)
    c = _positive("idf_c", idf_c)
    intensity = a / (duration + b) ** c
    return {
        "duration_min": duration,
        "idf_a": a,
        "idf_b_min": b,
        "idf_c": c,
        "intensity_mm_h": round(intensity, 2),
        "rainfall_depth_mm": round(intensity * duration / 60.0, 2),
        "screening_only": True,
    }


def rational_method_runoff(area_ha, rainfall_intensity_mm_h,
                           runoff_coefficient=None, segments=None,
                           duration_min=None, climate_uplift_share=0.0):
    """Rational-method peak runoff ``Q = C * i * A / 360`` m3/s.

    ``area_ha`` in hectares, ``rainfall_intensity_mm_h`` the IDF
    intensity for a duration equal to the time of concentration
    (see :func:`time_of_concentration_kirpich` and
    :func:`rainfall_intensity_idf`), and the runoff coefficient
    either stated directly or built from ``segments`` via
    :func:`composite_runoff_coefficient` (whose total area must then
    match ``area_ha`` -- a mismatch is exactly the kind of quiet
    inconsistency that undersizes drainage, so it raises).
    ``climate_uplift_share`` multiplies the intensity by
    ``1 + share`` as a stated allowance, reported separately so it
    can be argued about on its own merits.

    With ``duration_min`` the storm volume is also reported
    (runoff depth = C * rainfall depth; 1 mm over 1 ha = 10 m3),
    because gutters and culverts care about the peak while ponding
    and storage care about the volume -- the same storm is both.
    Sensitivities for C + 0.1 (capped at 1) and intensity + 20 %
    are always reported: on a sealed catchment the intensity
    assumption is usually the lever, on a desert catchment the
    coefficient is.  Screening hydrology for small catchments
    only: no routing, storage, infiltration dynamics or hydrograph
    shape, and no claim about any real catchment.
    """
    area = _positive("area_ha", area_ha)
    intensity = _nonnegative("rainfall_intensity_mm_h",
                             rainfall_intensity_mm_h)
    uplift = _nonnegative("climate_uplift_share", climate_uplift_share)
    duration = (None if duration_min is None
                else _positive("duration_min", duration_min))
    _require((runoff_coefficient is None) != (segments is None),
             "pass exactly one of runoff_coefficient or segments")
    if segments is not None:
        composite = composite_runoff_coefficient(segments)
        _require(abs(composite["total_area_ha"] - area)
                 <= 0.01 * max(area, 1.0),
                 "segments total area must match area_ha")
        coeff = composite["composite_runoff_coefficient"]
    else:
        composite = None
        coeff = _share("runoff_coefficient", runoff_coefficient)
    effective_intensity = intensity * (1.0 + uplift)
    peak = coeff * effective_intensity * area / 360.0
    result = {
        "area_ha": area,
        "runoff_coefficient": coeff,
        "composite": composite,
        "rainfall_intensity_mm_h": intensity,
        "climate_uplift_share": uplift,
        "effective_intensity_mm_h": round(effective_intensity, 2),
        "peak_flow_m3_s": round(peak, 4),
        "peak_flow_l_s": round(peak * 1000.0, 1),
        "specific_flow_l_s_per_ha": round(peak * 1000.0 / area, 1),
        "peak_if_coefficient_plus_0_1_m3_s": round(
            min(1.0, coeff + 0.1) * effective_intensity * area / 360.0,
            4),
        "peak_if_intensity_plus_20pct_m3_s": round(peak * 1.2, 4),
        "duration_min": duration,
        "screening_only": True,
    }
    if duration is not None:
        depth_mm = effective_intensity * duration / 60.0
        result["rainfall_depth_mm"] = round(depth_mm, 2)
        result["rainfall_volume_m3"] = round(depth_mm * area * 10.0, 1)
        result["runoff_depth_mm"] = round(coeff * depth_mm, 2)
        result["runoff_volume_m3"] = round(
            coeff * depth_mm * area * 10.0, 1)
    else:
        result["rainfall_depth_mm"] = None
        result["rainfall_volume_m3"] = None
        result["runoff_depth_mm"] = None
        result["runoff_volume_m3"] = None
    if peak == 0:
        result["rating"] = "no_runoff"
    elif peak < 0.1:
        result["rating"] = "small"
    elif peak < 1.0:
        result["rating"] = "moderate"
    elif peak < 5.0:
        result["rating"] = "large"
    else:
        result["rating"] = "very_large_for_rational_method"
    return result


# ---------------------------------------------------------------- gutters
def gutter_capacity_at_spread(spread_m, cross_slope, longitudinal_slope,
                              manning_n=0.016):
    """Triangular-gutter capacity at a stated spread (HEC-22, metric).

    ``Q = (0.376 / n) * Sx**(5/3) * SL**(1/2) * T**(8/3)`` with
    cross slope ``Sx`` and longitudinal slope ``SL`` in m/m and
    spread ``T`` in m from the kerb.  Depth at the kerb is
    ``Sx * T``, flow area ``0.5 * Sx * T**2``.  Uniform cross slope
    is assumed: no kerb depression, composite (gutter-pan) section
    or inlet interception.  A flat longitudinal grade has zero
    capacity at any spread -- that is the screen flagging a sag,
    which needs inlets and a ponding check
    (:func:`ponding_depth`), not a wider spread.
    """
    spread = _nonnegative("spread_m", spread_m)
    cross = _nonnegative("cross_slope", cross_slope)
    longitudinal = _nonnegative("longitudinal_slope", longitudinal_slope)
    n = _positive("manning_n", manning_n)
    capacity = _gutter_flow(spread, cross, longitudinal, n)
    area = 0.5 * cross * spread ** 2
    return {
        "spread_m": spread,
        "cross_slope": cross,
        "longitudinal_slope": longitudinal,
        "manning_n": n,
        "depth_at_kerb_m": round(cross * spread, 4),
        "flow_area_m2": round(area, 4),
        "capacity_m3_s": round(capacity, 4),
        "capacity_l_s": round(capacity * 1000.0, 1),
        "velocity_m_s": (round(capacity / area, 3) if area > 0 else 0.0),
        "screening_only": True,
    }


def gutter_spread(flow_m3_s, cross_slope, longitudinal_slope,
                  manning_n=0.016, allowable_spread_m=None,
                  shoulder_width_m=None):
    """Spread a gutter flow needs, against an allowable spread.

    Exact inverse of :func:`gutter_capacity_at_spread`.  Spread is
    very sensitive to cross slope (halving ``Sx`` from 0.04 to 0.02
    widens spread by about 47 % at the same flow) and weakly
    sensitive to longitudinal slope -- which is why flat, wide
    arterials flood across lanes in short intense storms even where
    the pipe network downstream is adequate.  With
    ``allowable_spread_m`` the utilisation and pass/fail are
    reported; with ``shoulder_width_m`` the encroachment of water
    into the travelled lane beyond the shoulder is reported, which
    is usually the number that matters for traffic and for
    pedestrians at crossings.  Zero flow needs zero spread.  A flow
    on a flat grade (either slope zero) cannot drain by spread at
    all: spread is ``None`` and the rating says ponding, rather
    than inventing a very large number.
    """
    flow = _nonnegative("flow_m3_s", flow_m3_s)
    cross = _nonnegative("cross_slope", cross_slope)
    longitudinal = _nonnegative("longitudinal_slope", longitudinal_slope)
    n = _positive("manning_n", manning_n)
    allowable = (None if allowable_spread_m is None
                 else _positive("allowable_spread_m", allowable_spread_m))
    shoulder = (None if shoulder_width_m is None
                else _nonnegative("shoulder_width_m", shoulder_width_m))
    capacity_at_allowable = (
        None if allowable is None
        else _gutter_flow(allowable, cross, longitudinal, n))
    base = {
        "flow_m3_s": flow,
        "flow_l_s": round(flow * 1000.0, 1),
        "cross_slope": cross,
        "longitudinal_slope": longitudinal,
        "manning_n": n,
        "allowable_spread_m": allowable,
        "capacity_at_allowable_spread_m3_s": (
            round(capacity_at_allowable, 4)
            if capacity_at_allowable is not None else None),
        "shoulder_width_m": shoulder,
        "screening_only": True,
    }
    if flow > 0 and (cross == 0 or longitudinal == 0):
        return {**base,
                "spread_m": None,
                "depth_at_kerb_m": None,
                "flow_area_m2": None,
                "velocity_m_s": None,
                "utilisation_of_allowable": None,
                "within_allowable_spread": False,
                "lane_encroachment_m": None,
                "rating": "no_fall_ponding_not_spread"}
    spread = _gutter_spread_raw(flow, cross, longitudinal, n) \
        if flow > 0 else 0.0
    area = 0.5 * cross * spread ** 2
    within = (None if allowable is None
              else bool(spread <= allowable + 1e-9))
    if within is False:
        rating = "exceeds_allowable_spread"
    elif within:
        rating = "within_allowable_spread"
    elif flow == 0:
        rating = "dry"
    else:
        rating = "spread_calculated"
    return {**base,
            "spread_m": round(spread, 3),
            "depth_at_kerb_m": round(cross * spread, 4),
            "flow_area_m2": round(area, 4),
            "velocity_m_s": (round(flow / area, 3) if area > 0 else 0.0),
            "utilisation_of_allowable": (
                round(flow / capacity_at_allowable, 3)
                if capacity_at_allowable else None),
            "within_allowable_spread": within,
            "lane_encroachment_m": (
                None if shoulder is None
                else round(max(0.0, spread - shoulder), 3)),
            "rating": rating}


# ----------------------------------------------------------------- inlets
def curb_inlet_interception(flow_m3_s, cross_slope, longitudinal_slope,
                            inlet_length_m, manning_n=0.016,
                            clogging_share=0.0):
    """On-grade kerb-opening inlet interception screen (HEC-22 form).

    The inlet length for total interception is screened as
    ``Lt = 0.817 * Q**0.42 * SL**0.3 * (1 / (n * Sx))**0.6``
    (metric), and a shorter inlet intercepts the share
    ``E = 1 - (1 - L / Lt) ** 1.8`` of the gutter flow; the rest is
    bypass, carried to the next inlet -- bypass is not a rounding
    error, it is the flow the next inlet and the downstream gutter
    must also handle.  ``clogging_share`` shortens the effective
    inlet length proportionally: sand, litter and a parked car over
    the opening are the normal condition to screen for where rain
    is rare and cleaning is rarer, not an edge case.  On-grade
    only: a sag inlet (``longitudinal_slope`` 0) is a ponding
    problem (:func:`ponding_depth`), and this function raises
    rather than pretend the on-grade equations apply there.
    """
    flow = _nonnegative("flow_m3_s", flow_m3_s)
    cross = _positive("cross_slope", cross_slope)
    longitudinal = _positive("longitudinal_slope", longitudinal_slope)
    length = _positive("inlet_length_m", inlet_length_m)
    n = _positive("manning_n", manning_n)
    clogging = _share("clogging_share", clogging_share)
    effective_length = length * (1.0 - clogging)
    if flow == 0:
        total_length = 0.0
        efficiency = 1.0
    else:
        total_length = (0.817 * flow ** 0.42 * longitudinal ** 0.3
                        * (1.0 / (n * cross)) ** 0.6)
        if effective_length >= total_length:
            efficiency = 1.0
        else:
            efficiency = 1.0 - (1.0 - effective_length
                                / total_length) ** 1.8
    intercepted = flow * efficiency
    return {
        "flow_m3_s": flow,
        "inlet_length_m": length,
        "clogging_share": clogging,
        "effective_inlet_length_m": round(effective_length, 3),
        "length_for_total_interception_m": round(total_length, 3),
        "interception_efficiency": round(efficiency, 4),
        "intercepted_flow_m3_s": round(intercepted, 4),
        "bypass_flow_m3_s": round(flow - intercepted, 4),
        "rating": ("total_interception" if efficiency >= 0.999
                   else "partial_interception_bypass_continues"),
        "screening_only": True,
    }


def inlet_spacing(contributing_width_m, runoff_coefficient,
                  rainfall_intensity_mm_h, allowable_spread_m,
                  cross_slope, longitudinal_slope, manning_n=0.016,
                  inlet_length_m=None, interception_efficiency=None,
                  clogging_share=0.0, road_length_m=None,
                  max_spacing_m=60.0, climate_uplift_share=0.0):
    """Inlet spacing so gutter spread stays within the allowable.

    Runoff reaches the gutter uniformly along the road at
    ``q' = C * i * W / 3.6e6`` m3/s per metre (``W`` =
    ``contributing_width_m``, the width draining to this kerb --
    half the carriageway plus any frontage that drains to it).  The
    gutter may carry ``Q_allow`` at the allowable spread
    (:func:`gutter_capacity_at_spread`).  The first inlet below a
    drainage divide can sit ``Q_allow / q'`` away; every inlet
    after that also receives the previous inlet's bypass, so the
    repeating spacing is ``E * Q_allow / q'`` where ``E`` is the
    interception efficiency -- from :func:`curb_inlet_interception`
    at ``Q_allow`` when ``inlet_length_m`` is stated, else the
    stated ``interception_efficiency`` (default 0.85 placeholder).
    Adopted spacing is rounded *down* to whole metres and capped
    at ``max_spacing_m`` (default 60 m stated cap: beyond that,
    blockage, flat spots and maintenance access govern, not
    hydraulics), so feeding it back keeps spread within the
    allowable.  With ``road_length_m`` the inlet count and the
    resulting actual spacing are reported.  A flat grade has no
    gutter capacity and no finite spacing: ``feasible`` is False
    and the answer is sag inlets plus a ponding check, not more
    on-grade inlets.
    """
    width = _positive("contributing_width_m", contributing_width_m)
    coeff = _share("runoff_coefficient", runoff_coefficient)
    intensity = _nonnegative("rainfall_intensity_mm_h",
                             rainfall_intensity_mm_h)
    allowable = _positive("allowable_spread_m", allowable_spread_m)
    cross = _nonnegative("cross_slope", cross_slope)
    longitudinal = _nonnegative("longitudinal_slope", longitudinal_slope)
    n = _positive("manning_n", manning_n)
    clogging = _share("clogging_share", clogging_share)
    uplift = _nonnegative("climate_uplift_share", climate_uplift_share)
    max_spacing = _positive("max_spacing_m", max_spacing_m)
    road_length = (None if road_length_m is None
                   else _positive("road_length_m", road_length_m))
    _require(not (inlet_length_m is not None
                  and interception_efficiency is not None),
             "pass inlet_length_m or interception_efficiency, not both")
    effective_intensity = intensity * (1.0 + uplift)
    flow_per_m = coeff * effective_intensity * width / 3.6e6
    q_allow = _gutter_flow(allowable, cross, longitudinal, n)
    base = {
        "contributing_width_m": width,
        "runoff_coefficient": coeff,
        "effective_intensity_mm_h": round(effective_intensity, 2),
        "allowable_spread_m": allowable,
        "cross_slope": cross,
        "longitudinal_slope": longitudinal,
        "flow_per_metre_m3_s": round(flow_per_m, 6),
        "flow_per_metre_l_s": round(flow_per_m * 1000.0, 3),
        "gutter_capacity_at_allowable_m3_s": round(q_allow, 4),
        "max_spacing_m": max_spacing,
        "road_length_m": road_length,
        "screening_only": True,
    }
    if q_allow == 0:
        return {**base,
                "feasible": False,
                "interception_efficiency": None,
                "first_inlet_spacing_m": None,
                "repeating_spacing_m": None,
                "adopted_spacing_m": None,
                "spacing_capped": False,
                "inlets_required": None,
                "actual_spacing_m": None,
                "intercepted_flow_per_inlet_m3_s": None,
                "bypass_flow_m3_s": None,
                "rating": "no_gutter_capacity_sag_drainage_needed"}
    if inlet_length_m is not None:
        inlet = curb_inlet_interception(
            q_allow, cross, longitudinal, inlet_length_m,
            manning_n=n, clogging_share=clogging)
        efficiency = inlet["interception_efficiency"]
    elif interception_efficiency is not None:
        efficiency = _share("interception_efficiency",
                            interception_efficiency)
        _require(efficiency > 0,
                 "interception_efficiency must be > 0")
        inlet = None
    else:
        efficiency = 0.85
        inlet = None
    if flow_per_m == 0:
        first_spacing = repeating = math.inf
        adopted = max_spacing
        capped = True
        rating = "no_runoff_spacing_by_cap_only"
    else:
        first_spacing = q_allow / flow_per_m
        repeating = efficiency * q_allow / flow_per_m
        adopted_exact = min(repeating, max_spacing)
        adopted = (float(math.floor(adopted_exact))
                   if adopted_exact >= 1.0
                   else max(0.1, _floor_to(adopted_exact, 1)))
        capped = repeating > max_spacing
        rating = ("spacing_capped_by_maximum" if capped
                  else "spacing_by_spread")
    inlets = (None if road_length is None
              else math.ceil(road_length / adopted))
    actual_spacing = (None if road_length is None
                      else road_length / inlets)
    arriving = (q_allow if flow_per_m > 0
                else 0.0)
    return {**base,
            "feasible": True,
            "interception_efficiency": round(efficiency, 4),
            "inlet": inlet,
            "first_inlet_spacing_m": (
                round(first_spacing, 1)
                if math.isfinite(first_spacing) else None),
            "repeating_spacing_m": (
                round(repeating, 1)
                if math.isfinite(repeating) else None),
            "adopted_spacing_m": adopted,
            "spacing_capped": bool(capped),
            "inlets_required": inlets,
            "actual_spacing_m": (round(actual_spacing, 1)
                                 if actual_spacing else None),
            "intercepted_flow_per_inlet_m3_s": round(
                efficiency * arriving, 4),
            "bypass_flow_m3_s": round((1.0 - efficiency) * arriving, 4),
            "rating": rating}


# ---------------------------------------------------------------- culverts
def _circular_geometry(diameter_m, depth_m):
    """(area, top width) of a circular segment at a flow depth."""
    if depth_m <= 0:
        return 0.0, 0.0
    depth = min(depth_m, diameter_m)
    theta = 2.0 * math.acos(1.0 - 2.0 * depth / diameter_m)
    area = diameter_m ** 2 / 8.0 * (theta - math.sin(theta))
    top_width = 2.0 * math.sqrt(max(depth * (diameter_m - depth), 0.0))
    return area, top_width


def culvert_critical_depth(flow_m3_s, diameter_m):
    """Critical depth in a circular barrel at a stated flow.

    Solves ``Q**2 * T / (g * A**3) = 1`` (Froude number 1) by
    bisection on the exact circular-segment geometry, where ``T``
    is the top width and ``A`` the flow area at the depth.  Critical
    depth is the inlet-control yardstick: an unsubmerged inlet
    cannot pass the flow at a headwater much below it, whatever the
    barrel slope.  A flow so large that critical depth would exceed
    the diameter is reported at the diameter with
    ``barrel_flowing_full_at_critical`` set -- the barrel is then
    pressurised and headwater, not critical depth, is the question
    (:func:`culvert_headwater_screen`).  Zero flow has zero critical
    depth.
    """
    flow = _nonnegative("flow_m3_s", flow_m3_s)
    diameter = _positive("diameter_m", diameter_m)
    if flow == 0:
        return {"flow_m3_s": 0.0, "diameter_m": diameter,
                "critical_depth_m": 0.0,
                "critical_depth_ratio": 0.0,
                "flow_area_m2": 0.0, "top_width_m": 0.0,
                "critical_velocity_m_s": 0.0,
                "barrel_flowing_full_at_critical": False,
                "screening_only": True}
    full_area = math.pi * diameter ** 2 / 4.0

    def froude_squared(depth):
        area, top = _circular_geometry(diameter, depth)
        if area <= 0 or top <= 0:
            return math.inf
        return flow ** 2 * top / (_GRAVITY_M_S2 * area ** 3)

    # Froude^2 falls from inf at zero depth, dips, and rises again
    # as the top width closes near the crown; the critical depth is
    # the first (lower) crossing, bracketed up to 0.95 D.
    low, high = 1e-9, 0.95 * diameter
    if froude_squared(high) > 1.0:
        depth = diameter
        area, top = full_area, 0.0
        full = True
    else:
        for _ in range(100):
            mid = (low + high) / 2.0
            if froude_squared(mid) > 1.0:
                low = mid
            else:
                high = mid
        depth = (low + high) / 2.0
        area, top = _circular_geometry(diameter, depth)
        full = False
    return {
        "flow_m3_s": flow,
        "diameter_m": diameter,
        "critical_depth_m": round(depth, 4),
        "critical_depth_ratio": round(depth / diameter, 4),
        "flow_area_m2": round(area, 4),
        "top_width_m": round(top, 4),
        "critical_velocity_m_s": round(flow / area, 3),
        "barrel_flowing_full_at_critical": bool(full),
        "screening_only": True,
    }


def _headwater_raw(flow_per_barrel, diameter, length, slope, n,
                   tailwater_depth, entrance_loss_coeff,
                   discharge_coeff, blockage_share):
    """(HW inlet, HW outlet, parts) -- internal, unrounded."""
    area_full = math.pi * diameter ** 2 / 4.0
    area_eff = area_full * (1.0 - blockage_share)
    velocity = flow_per_barrel / area_eff if area_eff > 0 else 0.0
    velocity_head = velocity ** 2 / (2.0 * _GRAVITY_M_S2)
    critical = culvert_critical_depth(flow_per_barrel, diameter)
    dc = critical["critical_depth_m"]
    vc = critical["critical_velocity_m_s"]
    # Inlet control envelope: unsubmerged energy at the critical
    # section, or submerged orifice flow about the barrel centroid.
    hw_energy = dc + vc ** 2 / (2.0 * _GRAVITY_M_S2) \
        if flow_per_barrel > 0 else 0.0
    hw_orifice = (diameter / 2.0
                  + (flow_per_barrel
                     / (discharge_coeff * area_eff)) ** 2
                  / (2.0 * _GRAVITY_M_S2)) if flow_per_barrel > 0 else 0.0
    hw_inlet = max(hw_energy, hw_orifice)
    # Outlet control: tailwater (or the FHWA-style (dc + D)/2 floor
    # for a free outlet) plus entrance, friction and exit losses,
    # less the barrel fall.
    hydraulic_radius = diameter / 4.0
    friction_slope = (flow_per_barrel * n
                      / (area_eff * hydraulic_radius ** (2.0 / 3.0))) ** 2 \
        if area_eff > 0 else 0.0
    entrance_loss = entrance_loss_coeff * velocity_head
    friction_loss = friction_slope * length
    exit_loss = velocity_head
    total_loss = entrance_loss + friction_loss + exit_loss
    outlet_depth = max(tailwater_depth, (dc + diameter) / 2.0) \
        if flow_per_barrel > 0 else tailwater_depth
    hw_outlet = max(0.0, outlet_depth + total_loss - length * slope)
    return hw_inlet, hw_outlet, {
        "area_full_m2": area_full,
        "area_effective_m2": area_eff,
        "velocity_m_s": velocity,
        "velocity_head_m": velocity_head,
        "critical_depth_m": dc,
        "entrance_loss_m": entrance_loss,
        "friction_loss_m": friction_loss,
        "exit_loss_m": exit_loss,
        "total_loss_m": total_loss,
        "outlet_depth_m": outlet_depth,
        "hw_energy_m": hw_energy,
        "hw_orifice_m": hw_orifice,
    }


def culvert_headwater_screen(flow_m3_s, diameter_m, length_m, slope,
                             manning_n=0.013, barrels=1,
                             tailwater_depth_m=0.0,
                             allowable_headwater_depth_m=None,
                             entrance_loss_coeff=0.5,
                             discharge_coeff=0.6, blockage_share=0.0):
    """Culvert headwater screen: inlet control vs outlet control.

    A Manning barrel check (:mod:`muroorkit.climate_roads`) is
    necessary, not sufficient: the road floods at the headwater,
    and headwater is set by whichever control is worse.  This
    screen computes both, transparently, per barrel
    (``flow / barrels``):

    * *Inlet control* -- the envelope of unsubmerged energy at the
      critical section, ``dc + Vc**2 / (2g)`` (``dc`` from
      :func:`culvert_critical_depth`), and submerged orifice flow
      about the barrel centroid,
      ``D/2 + (Q / (Cd * A_eff))**2 / (2g)`` with stated discharge
      coefficient ``Cd`` (default 0.6).  This is a screening
      envelope, not the FHWA inlet-control charts: entrance shape
      (headwall, wingwalls, bevel) moves the real answer, which is
      why ``Cd`` and ``entrance_loss_coeff`` are inputs.
    * *Outlet control* -- tailwater depth above the outlet invert
      (floored at ``(dc + D) / 2`` for a free outlet) plus entrance
      (``Ke * V**2/(2g)``, default Ke 0.5), Manning friction over
      the barrel length, and exit loss (``V**2/(2g)``), less the
      barrel fall ``length * slope``.

    ``blockage_share`` derates the barrel area (sediment, debris,
    a tyre in the inlet -- the wadi-crossing norm to screen for);
    velocity, friction and orifice head all worsen through the
    reduced area.  The controlling headwater, its ratio to diameter
    (HW/D above about 1.2 means the inlet is well submerged and
    small flow increases cost large headwater increases), and --
    with ``allowable_headwater_depth_m`` (road crest or upstream
    floor level above the inlet invert) -- the freeboard and
    pass/fail are reported.  Scour, debris dynamics, embankment
    overtopping flow and structural checks are not modelled.
    """
    flow = _nonnegative("flow_m3_s", flow_m3_s)
    diameter = _positive("diameter_m", diameter_m)
    length = _positive("length_m", length_m)
    gradient = _nonnegative("slope", slope)
    n = _positive("manning_n", manning_n)
    barrel_count = _whole("barrels", barrels)
    tailwater = _nonnegative("tailwater_depth_m", tailwater_depth_m)
    allowable = (None if allowable_headwater_depth_m is None
                 else _positive("allowable_headwater_depth_m",
                                allowable_headwater_depth_m))
    ke = _nonnegative("entrance_loss_coeff", entrance_loss_coeff)
    cd = _positive("discharge_coeff", discharge_coeff)
    _require(cd <= 1.0, "discharge_coeff must be <= 1")
    blockage = _share("blockage_share", blockage_share)
    _require(blockage < 1.0,
             "blockage_share must be < 1 (a fully blocked barrel "
             "has no headwater screen, it has a flood)")
    per_barrel = flow / barrel_count
    hw_inlet, hw_outlet, parts = _headwater_raw(
        per_barrel, diameter, length, gradient, n, tailwater, ke, cd,
        blockage)
    headwater = max(hw_inlet, hw_outlet)
    control = ("inlet_control" if hw_inlet >= hw_outlet
               else "outlet_control")
    if flow == 0:
        rating = "no_flow"
    elif allowable is not None and headwater > allowable:
        rating = "exceeds_allowable_headwater"
    elif headwater / diameter > 1.2:
        rating = "inlet_well_submerged"
    elif allowable is not None:
        rating = "within_allowable_headwater"
    else:
        rating = "headwater_calculated"
    return {
        "flow_m3_s": flow,
        "flow_per_barrel_m3_s": round(per_barrel, 4),
        "diameter_m": diameter,
        "barrels": barrel_count,
        "length_m": length,
        "slope": gradient,
        "manning_n": n,
        "tailwater_depth_m": tailwater,
        "blockage_share": blockage,
        "barrel_area_m2": round(parts["area_full_m2"], 4),
        "effective_area_m2": round(parts["area_effective_m2"], 4),
        "velocity_m_s": round(parts["velocity_m_s"], 3),
        "critical_depth_m": round(parts["critical_depth_m"], 4),
        "headwater_inlet_control_m": round(hw_inlet, 3),
        "headwater_outlet_control_m": round(hw_outlet, 3),
        "headwater_depth_m": round(headwater, 3),
        "headwater_ratio_hw_d": round(headwater / diameter, 3),
        "controlling": control,
        "entrance_loss_m": round(parts["entrance_loss_m"], 3),
        "friction_loss_m": round(parts["friction_loss_m"], 3),
        "exit_loss_m": round(parts["exit_loss_m"], 3),
        "total_loss_m": round(parts["total_loss_m"], 3),
        "allowable_headwater_depth_m": allowable,
        "freeboard_m": (None if allowable is None
                        else round(allowable - headwater, 3)),
        "within_allowable": (None if allowable is None
                             else bool(headwater <= allowable + 1e-9)),
        "rating": rating,
        "screening_only": True,
    }


def culvert_capacity_at_headwater(allowable_headwater_depth_m,
                                  diameter_m, length_m, slope,
                                  manning_n=0.013, barrels=1,
                                  tailwater_depth_m=0.0,
                                  entrance_loss_coeff=0.5,
                                  discharge_coeff=0.6,
                                  blockage_share=0.0):
    """Inverse culvert screen: flow an allowable headwater permits.

    Bisection on :func:`culvert_headwater_screen` (headwater is
    monotonic in flow in this screen), rounded *down* to
    0.001 m3/s so feeding the capacity back stays within the
    allowable headwater.  If even a trickle needs more headwater
    than allowed -- a high tailwater on a flat, long barrel can do
    that, because the outlet-control floor is already above the
    allowable -- ``feasible`` is False and the capacity is zero,
    rather than a small positive fiction.  Comparing this capacity
    with the rational-method design flow, and re-running it with a
    stated ``blockage_share``, is the culvert adequacy screen:
    a crossing that only works unblocked does not work.
    """
    allowable = _positive("allowable_headwater_depth_m",
                          allowable_headwater_depth_m)
    # Validate the rest through the forward screen at zero flow.
    culvert_headwater_screen(
        0.0, diameter_m, length_m, slope, manning_n=manning_n,
        barrels=barrels, tailwater_depth_m=tailwater_depth_m,
        entrance_loss_coeff=entrance_loss_coeff,
        discharge_coeff=discharge_coeff, blockage_share=blockage_share)

    def headwater(flow):
        return culvert_headwater_screen(
            flow, diameter_m, length_m, slope, manning_n=manning_n,
            barrels=barrels, tailwater_depth_m=tailwater_depth_m,
            entrance_loss_coeff=entrance_loss_coeff,
            discharge_coeff=discharge_coeff,
            blockage_share=blockage_share)["headwater_depth_m"]

    base = {
        "allowable_headwater_depth_m": allowable,
        "diameter_m": float(diameter_m),
        "barrels": int(barrels),
        "blockage_share": float(blockage_share),
        "screening_only": True,
    }
    if headwater(0.001) > allowable:
        return {**base,
                "feasible": False,
                "capacity_m3_s": 0.0,
                "headwater_at_capacity_m": headwater(0.0),
                "rating": "allowable_below_minimum_headwater"}
    low, high = 0.0, 1.0
    while headwater(high) <= allowable and high < 1e6:
        high *= 2.0
    for _ in range(80):
        mid = (low + high) / 2.0
        if headwater(mid) <= allowable:
            low = mid
        else:
            high = mid
    capacity = _floor_to(low, 3)
    return {**base,
            "feasible": True,
            "capacity_m3_s": capacity,
            "capacity_per_barrel_m3_s": round(capacity / int(barrels), 4),
            "headwater_at_capacity_m": headwater(capacity),
            "rating": "capacity_calculated"}


# ---------------------------------------------------------------- ponding
def _ponding_band(depth_m):
    shallow, kerb, deep = PONDING_DEPTH_BANDS_M
    if depth_m <= 0:
        return "dry"
    if depth_m <= shallow:
        return "shallow"
    if depth_m <= kerb:
        return "kerb_depth"
    if depth_m <= deep:
        return "vehicle_hazard"
    return "deep_flooding"


def ponding_depth(pond_surface_area_m2, inflow_volume_m3=None,
                  rainfall_depth_mm=None, catchment_area_ha=None,
                  runoff_coefficient=None, inflow_rate_m3_s=None,
                  duration_min=None, outflow_rate_m3_s=0.0,
                  outflow_clogging_share=0.0,
                  area_growth_m2_per_m=0.0, initial_depth_m=0.0,
                  allowable_depth_m=None):
    """Ponding depth in a sag / depression from a stated inflow.

    The inflow volume is stated one of three ways: directly
    (``inflow_volume_m3``), as rainfall over a catchment
    (``rainfall_depth_mm`` x ``catchment_area_ha`` x
    ``runoff_coefficient``; 1 mm over 1 ha = 10 m3), or as a rate
    over a duration (``inflow_rate_m3_s`` x ``duration_min``).
    Outflow during the event (``outflow_rate_m3_s`` over
    ``duration_min``, derated by ``outflow_clogging_share`` -- the
    blocked sag inlet is the case that floods underpasses) is
    subtracted; what remains is stored.

    Storage geometry is a stated linear area growth:
    surface area ``A(h) = A0 + k*h`` (``area_growth_m2_per_m``),
    so stored volume ``S(h) = A0*h + 0.5*k*h**2``.  ``k = 0`` is a
    vertical-walled basin (depth = volume / area); a road sag
    spreading up its approaches has a large ``k`` and a shallower
    depth for the same volume -- stating ``k`` honestly is the
    difference between a flood map and a guess.  The depth is
    solved exactly from the storage equation, on top of any
    ``initial_depth_m`` already ponded.  With
    ``allowable_depth_m`` the storage capacity, excess volume and
    the surface area that *would* be needed to hold the event at
    the allowable depth (rounded up) are reported.  Time to drain
    the stored volume at the (derated) outflow is reported where
    an outflow exists; with none, the pond stays until evaporation
    or pumping, and the screen says so instead of dividing by zero.
    """
    area0 = _positive("pond_surface_area_m2", pond_surface_area_m2)
    growth = _nonnegative("area_growth_m2_per_m", area_growth_m2_per_m)
    initial = _nonnegative("initial_depth_m", initial_depth_m)
    outflow = _nonnegative("outflow_rate_m3_s", outflow_rate_m3_s)
    clogging = _share("outflow_clogging_share", outflow_clogging_share)
    duration = (None if duration_min is None
                else _positive("duration_min", duration_min))
    allowable = (None if allowable_depth_m is None
                 else _positive("allowable_depth_m", allowable_depth_m))
    modes = sum(x is not None for x in
                (inflow_volume_m3, rainfall_depth_mm, inflow_rate_m3_s))
    _require(modes == 1,
             "state the inflow one way: inflow_volume_m3, "
             "rainfall_depth_mm (+ catchment), or inflow_rate_m3_s "
             "(+ duration_min)")
    if inflow_volume_m3 is not None:
        inflow = _nonnegative("inflow_volume_m3", inflow_volume_m3)
        mode = "volume"
    elif rainfall_depth_mm is not None:
        _require(catchment_area_ha is not None
                 and runoff_coefficient is not None,
                 "rainfall_depth_mm needs catchment_area_ha and "
                 "runoff_coefficient")
        depth_mm = _nonnegative("rainfall_depth_mm", rainfall_depth_mm)
        catchment = _positive("catchment_area_ha", catchment_area_ha)
        coeff = _share("runoff_coefficient", runoff_coefficient)
        inflow = depth_mm * catchment * 10.0 * coeff
        mode = "rainfall_over_catchment"
    else:
        _require(duration is not None,
                 "inflow_rate_m3_s needs duration_min")
        rate = _nonnegative("inflow_rate_m3_s", inflow_rate_m3_s)
        inflow = rate * duration * 60.0
        mode = "rate_over_duration"
    effective_outflow = outflow * (1.0 - clogging)
    outflow_volume = (effective_outflow * duration * 60.0
                      if duration is not None else 0.0)
    net = inflow - outflow_volume

    def storage(depth):
        return area0 * depth + 0.5 * growth * depth ** 2

    def depth_for_storage(volume):
        if volume <= 0:
            return 0.0
        if growth == 0:
            return volume / area0
        return (-area0 + math.sqrt(area0 ** 2 + 2.0 * growth * volume)) \
            / growth

    initial_storage = storage(initial)
    final_storage = max(0.0, initial_storage + net)
    depth = depth_for_storage(final_storage)
    result = {
        "inflow_mode": mode,
        "inflow_volume_m3": round(inflow, 1),
        "outflow_rate_m3_s": outflow,
        "outflow_clogging_share": clogging,
        "effective_outflow_rate_m3_s": round(effective_outflow, 4),
        "outflow_volume_m3": round(outflow_volume, 1),
        "net_stored_volume_m3": round(net, 1),
        "pond_surface_area_m2": area0,
        "area_growth_m2_per_m": growth,
        "initial_depth_m": initial,
        "ponding_depth_m": round(depth, 3),
        "depth_rise_m": round(depth - initial, 3),
        "surface_area_at_depth_m2": round(area0 + growth * depth, 1),
        "stored_volume_m3": round(final_storage, 1),
        "band": _ponding_band(depth),
        "allowable_depth_m": allowable,
        "screening_only": True,
    }
    if allowable is not None:
        capacity = storage(allowable)
        # Surface area that would hold final_storage at allowable.
        needed_area = max(
            0.0, (final_storage - 0.5 * growth * allowable ** 2)
            / allowable)
        result["storage_capacity_at_allowable_m3"] = round(capacity, 1)
        result["excess_volume_m3"] = round(
            max(0.0, final_storage - capacity), 1)
        result["within_allowable_depth"] = bool(
            depth <= allowable + 1e-9)
        result["required_surface_area_m2"] = _ceil_to(needed_area, 0)
    else:
        result["storage_capacity_at_allowable_m3"] = None
        result["excess_volume_m3"] = None
        result["within_allowable_depth"] = None
        result["required_surface_area_m2"] = None
    if effective_outflow > 0 and final_storage > 0:
        result["time_to_drain_h"] = round(
            final_storage / effective_outflow / 3600.0, 2)
    elif final_storage > 0:
        result["time_to_drain_h"] = None
    else:
        result["time_to_drain_h"] = 0.0
    if allowable is not None and depth > allowable:
        result["rating"] = "exceeds_allowable_depth"
    elif depth == 0:
        result["rating"] = "no_ponding"
    elif allowable is not None:
        result["rating"] = "within_allowable_depth"
    else:
        result["rating"] = _ponding_band(depth)
    return result


# -------------------------------------------------------------- integrated
def road_drainage_screen(road_length_m, contributing_width_m,
                         runoff_coefficient, rainfall_intensity_mm_h,
                         cross_slope, longitudinal_slope,
                         allowable_spread_m=2.5, manning_n=0.016,
                         inlet_length_m=3.0, clogging_share=0.0,
                         duration_min=30.0, shoulder_width_m=None,
                         pond_surface_area_m2=None,
                         allowable_ponding_depth_m=None,
                         climate_uplift_share=0.0):
    """Integrated road-segment drainage screen, storm to ponding.

    One stated storm over one road segment, followed through every
    screen in this module: rational-method peak and volume from the
    segment catchment (``road_length_m`` x
    ``contributing_width_m``), the gutter flow and spread at the
    downstream end if there were *no* inlets (the case the inlets
    exist to prevent), inlet spacing and count to hold spread
    within ``allowable_spread_m`` with the stated inlet length and
    clogging, and the ponding depth if the inlets are blocked for
    the storm duration and the whole runoff volume ponds on
    ``pond_surface_area_m2`` (default: the segment area itself --
    a sag that spreads over its own carriageway).  The contrast
    between the no-inlet spread, the with-inlet spacing and the
    blocked-inlet ponding depth is the maintenance argument in
    numbers: drainage that is not cleaned is a ponding depth
    waiting for a storm.  All coefficients remain stated
    placeholders; calibrate locally.
    """
    length = _positive("road_length_m", road_length_m)
    width = _positive("contributing_width_m", contributing_width_m)
    coeff = _share("runoff_coefficient", runoff_coefficient)
    intensity = _nonnegative("rainfall_intensity_mm_h",
                             rainfall_intensity_mm_h)
    duration = _positive("duration_min", duration_min)
    area_ha = length * width / 10000.0
    runoff = rational_method_runoff(
        area_ha, intensity, runoff_coefficient=coeff,
        duration_min=duration, climate_uplift_share=climate_uplift_share)
    spacing = inlet_spacing(
        width, coeff, intensity, allowable_spread_m, cross_slope,
        longitudinal_slope, manning_n=manning_n,
        inlet_length_m=inlet_length_m, clogging_share=clogging_share,
        road_length_m=length, climate_uplift_share=climate_uplift_share)
    flow_per_m = spacing["flow_per_metre_m3_s"]
    downstream_flow = flow_per_m * length
    no_inlet = gutter_spread(
        downstream_flow, cross_slope, longitudinal_slope,
        manning_n=manning_n, allowable_spread_m=allowable_spread_m,
        shoulder_width_m=shoulder_width_m)
    pond_area = (length * width if pond_surface_area_m2 is None
                 else _positive("pond_surface_area_m2",
                                pond_surface_area_m2))
    blocked = ponding_depth(
        pond_area, inflow_volume_m3=runoff["runoff_volume_m3"],
        allowable_depth_m=allowable_ponding_depth_m)
    if not spacing["feasible"]:
        rating = "sag_drainage_needed"
    elif blocked["band"] in ("vehicle_hazard", "deep_flooding"):
        rating = "inlets_essential_blockage_ponds_deeply"
    elif no_inlet["within_allowable_spread"]:
        rating = "gutter_alone_within_allowable_spread"
    else:
        rating = "inlets_needed_and_sized"
    return {
        "road_length_m": length,
        "contributing_width_m": width,
        "catchment_area_ha": round(area_ha, 4),
        "runoff": runoff,
        "peak_flow_m3_s": runoff["peak_flow_m3_s"],
        "runoff_volume_m3": runoff["runoff_volume_m3"],
        "downstream_gutter_flow_no_inlets_m3_s": round(
            downstream_flow, 4),
        "gutter_no_inlets": no_inlet,
        "spread_no_inlets_m": no_inlet["spread_m"],
        "inlet_spacing": spacing,
        "adopted_spacing_m": spacing["adopted_spacing_m"],
        "inlets_required": spacing["inlets_required"],
        "ponding_if_inlets_blocked": blocked,
        "ponding_depth_if_blocked_m": blocked["ponding_depth_m"],
        "rating": rating,
        "screening_only": True,
    }
