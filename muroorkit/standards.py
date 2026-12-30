"""Road-design standards screening vs stated typical thresholds.

Preliminary, educational screening only -- NOT a compliance check,
design approval, road safety audit, or barrier warrant.  Every
threshold in this module is a *typical value* assembled from common
international practice (AASHTO / MUTCD-style magnitudes) so a measured
lane, shoulder, median, clear zone, sign, lighting level or roadside
hazard can be sorted into "meets the typical value / marginal / below
it" for further study.  Before any real decision, verify every
threshold against the current Saudi Highway Code (SHC) and the
governing Saudi manuals for traffic signs, road lighting and roadside
safety barriers, including the road class definitions, design-speed
bands, measurement methods and exceptions that apply to the site.
Nothing here asserts that a design that passes this screen complies
with the SHC, or that one that fails it does not.

Stated assumptions (replace every table with the governing values):

* Lane width: typical lane widths by road class, 3.65 m on freeways /
  expressways / rural highways / ramps down to 3.0 m on local streets.
  A lane within 0.15 m under the typical width is "marginal", not a
  pass; widening on curves, truck percentages and design vehicle are
  not modelled.
* Shoulder width: typical paved shoulder widths by road class and side
  (right shoulders wider than left/median shoulders).  Unpaved
  shoulders are flagged, because a stated width that is not paved and
  load-bearing does not give the same recovery / refuge function.
* Median width: a typical minimum and a typical desirable width by
  road class.  A median barrier mitigates crossover risk; it does not
  turn a below-minimum median into a wide one, and barrier working
  width / deflection space must still fit inside it.
* Clear zone: required width interpolated linearly on design speed
  (3.0 m at 40 km/h to 10.5 m at 140 km/h), scaled down for low AADT
  and up for non-recoverable / critical foreslopes.  This is a
  screening curve in the spirit of roadside-design guidance, not a
  substitute for its speed / volume / slope tables, curve adjustments
  or hazard-specific treatment.
* Sign retroreflectivity: minimum maintained values (cd/lx/m2) by
  colour scheme and sheeting type, in the style of MUTCD minimum-
  maintained-retroreflectivity tables.  Overhead white-on-green signs
  carry a higher typical minimum than ground-mounted ones.  Some
  colour/sheeting combinations have no typical value here and are
  reported ``not_applicable`` rather than invented.
* Lighting: typical average maintained illuminance (lux) by road
  class, scaled by pedestrian-conflict level, plus a typical
  uniformity screen (average/minimum <= 3, <= 4 on local streets).
  Luminance-based design, glare, surround ratio and conflict-area
  (intersection / crossing) lighting are not modelled.
* Barrier warrant screens: transparent point / threshold screens for
  roadside and median barriers from hazard offset vs clear zone,
  speed, AADT, embankment height, hazard severity and crash history.
  A barrier is itself a roadside hazard: terminals, transitions,
  working width, deflection, length of need and maintenance access
  decide real installations, and none are assessed here.

Pure standard library.
"""
import math

__all__ = [
    "TYPICAL_VALUE_NOTE",
    "TYPICAL_LANE_WIDTH_M",
    "TYPICAL_SHOULDER_WIDTH_M",
    "TYPICAL_MEDIAN_WIDTH_M",
    "CLEAR_ZONE_SPEED_POINTS",
    "SIGN_RETROREFLECTIVITY_MINIMUMS",
    "TYPICAL_LIGHTING_LUX",
    "HAZARD_SEVERITY_POINTS",
    "normalize_road_class",
    "lane_width_typical",
    "lane_width_check",
    "shoulder_width_typical",
    "shoulder_width_check",
    "median_width_typical",
    "median_width_check",
    "cross_section_check",
    "clear_zone_required",
    "clear_zone_check",
    "sign_retroreflectivity_minimum",
    "sign_retroreflectivity_check",
    "lighting_level_required",
    "lighting_check",
    "barrier_warrant_screen",
    "median_barrier_screen",
    "standards_screen",
    "screen_segments",
]

#: Attached to every result: thresholds are typical values to verify.
TYPICAL_VALUE_NOTE = (
    "typical value -- verify against the current Saudi Highway Code "
    "and governing Saudi manuals before any design decision")

#: Typical lane width (m) by road class.  Verify against the SHC.
TYPICAL_LANE_WIDTH_M = {
    "freeway": 3.65,
    "expressway": 3.65,
    "rural_highway": 3.65,
    "urban_arterial": 3.50,
    "collector": 3.30,
    "local": 3.00,
    "ramp": 3.65,
}

#: Typical paved shoulder width (m) by road class and side.
TYPICAL_SHOULDER_WIDTH_M = {
    "freeway": {"right": 3.00, "left": 1.20},
    "expressway": {"right": 3.00, "left": 1.20},
    "rural_highway": {"right": 2.50, "left": 1.00},
    "urban_arterial": {"right": 1.80, "left": 0.60},
    "collector": {"right": 1.50, "left": 0.50},
    "local": {"right": 1.00, "left": 0.50},
    "ramp": {"right": 1.80, "left": 0.60},
}

#: Typical median width (m): minimum screen and desirable width.
TYPICAL_MEDIAN_WIDTH_M = {
    "freeway": {"minimum": 6.00, "desirable": 11.00},
    "expressway": {"minimum": 4.50, "desirable": 9.00},
    "rural_highway": {"minimum": 4.50, "desirable": 9.00},
    "urban_arterial": {"minimum": 2.00, "desirable": 4.50},
    "collector": {"minimum": 1.80, "desirable": 3.00},
    "local": {"minimum": 1.20, "desirable": 2.00},
    "ramp": {"minimum": 1.20, "desirable": 2.40},
}

#: Clear-zone screening curve: (design speed km/h, width m) points,
#: linearly interpolated, clamped at the ends.  Verify against the SHC.
CLEAR_ZONE_SPEED_POINTS = (
    (40.0, 3.0), (60.0, 4.5), (80.0, 6.0),
    (100.0, 7.5), (120.0, 9.0), (140.0, 10.5),
)

_CLEAR_ZONE_SLOPE_FACTORS = {
    "recoverable": 1.00,          # foreslope 1:6 or flatter
    "non_recoverable": 1.25,      # traversable but not recoverable
    "critical": 1.50,             # steep slope is itself a hazard
}

#: Minimum maintained sign retroreflectivity (cd/lx/m2), typical
#: MUTCD-style values by colour scheme and sheeting type.  ``None``
#: means no typical value is stated for that combination.
SIGN_RETROREFLECTIVITY_MINIMUMS = {
    "white_on_green": {"type_i": None, "type_iii_plus": 120.0,
                       "overhead_type_iii_plus": 250.0},
    "black_on_yellow": {"type_i": 50.0, "type_iii_plus": 75.0},
    "black_on_orange": {"type_i": 50.0, "type_iii_plus": 75.0},
    "black_on_fluorescent_yellow": {"type_i": None,
                                    "type_iii_plus": 75.0},
    "white_on_red": {"type_i": 35.0, "type_iii_plus": 35.0},
    "black_on_white": {"type_i": 50.0, "type_iii_plus": 50.0},
    "yellow_on_black": {"type_i": None, "type_iii_plus": 35.0},
    "white_on_blue": {"type_i": None, "type_iii_plus": 35.0},
    "white_on_brown": {"type_i": None, "type_iii_plus": 35.0},
}

_SHEETING_ALIASES = {
    "type_i": "type_i", "type_1": "type_i",
    "engineering_grade": "type_i",
    "type_iii_plus": "type_iii_plus", "type_iii": "type_iii_plus",
    "type_iv": "type_iii_plus", "type_viii": "type_iii_plus",
    "type_ix": "type_iii_plus", "type_xi": "type_iii_plus",
    "high_intensity": "type_iii_plus",
    "diamond_grade": "type_iii_plus",
}

#: Typical average maintained illuminance (lux) by road class at
#: medium pedestrian conflict.  Verify against the SHC / lighting manual.
TYPICAL_LIGHTING_LUX = {
    "freeway": 15.0,
    "expressway": 20.0,
    "rural_highway": 10.0,
    "urban_arterial": 25.0,
    "collector": 15.0,
    "local": 10.0,
    "ramp": 15.0,
}

_PEDESTRIAN_CONFLICT_FACTORS = {"low": 0.75, "medium": 1.00, "high": 1.25}

#: Roadside hazard severity points in the barrier screen.
HAZARD_SEVERITY_POINTS = {
    "none": 0,
    "fixed_object": 1,
    "sign_support": 1,
    "tree": 1,
    "culvert_headwall": 2,
    "rock_cut": 2,
    "bridge_pier": 2,
    "water": 2,
    "steep_slope": 2,
}

_ROAD_CLASS_ALIASES = {
    "motorway": "freeway",
    "highway": "rural_highway",
    "rural": "rural_highway",
    "arterial": "urban_arterial",
    "urban": "urban_arterial",
    "local_street": "local",
    "residential": "local",
    "interchange_ramp": "ramp",
}

# Worst-to-best ordering for combining check statuses.
_STATUS_RANK = {
    "below_typical": 0,
    "below_minimum": 0,
    "marginal": 1,
    "meets_minimum": 1,
    "meets_level_poor_uniformity": 1,
    "meets_typical": 2,
    "meets_desirable": 2,
    "not_applicable": 2,
}


def _finite(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _positive(name, value):
    value = _finite(name, value)
    if value <= 0:
        raise ValueError(f"{name} must be > 0")
    return value


def _nonnegative(name, value):
    value = _finite(name, value)
    if value < 0:
        raise ValueError(f"{name} must be >= 0")
    return value


def _count(name, value, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) \
            or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _bool(name, value):
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool")
    return value


def _key(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip().lower().replace(" ", "_").replace("-", "_")


def _choice(value, label, options):
    key = _key(value, label)
    if key not in options:
        raise ValueError(f"{label} must be one of {sorted(options)}")
    return key


def _records(name, value, allow_empty=True):
    if isinstance(value, (str, bytes)) or value is None:
        raise ValueError(f"{name} must be an iterable of dicts")
    try:
        records = list(value)
    except TypeError:
        raise ValueError(f"{name} must be an iterable of dicts") from None
    for i, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"{name}[{i}] must be a dict")
    if not records and not allow_empty:
        raise ValueError(f"{name} must contain at least one record")
    return records


def _round(value, digits=4):
    return round(value, digits) if math.isfinite(value) else value


def normalize_road_class(road_class):
    """Canonical road-class key, resolving common aliases.

    ``motorway`` -> ``freeway``, ``highway`` -> ``rural_highway``,
    ``arterial`` -> ``urban_arterial``, ``residential`` -> ``local``;
    case, spaces and hyphens are ignored.  Unknown classes raise
    ``ValueError`` rather than silently screening against a wrong row.
    """
    key = _key(road_class, "road_class")
    key = _ROAD_CLASS_ALIASES.get(key, key)
    if key not in TYPICAL_LANE_WIDTH_M:
        raise ValueError(
            f"road_class must be one of {sorted(TYPICAL_LANE_WIDTH_M)} "
            f"(aliases: {sorted(_ROAD_CLASS_ALIASES)})")
    return key


def _minimum_check(check, measured, typical, unit, marginal_floor):
    """Shared meets / marginal / below screen against a typical value."""
    if measured >= typical:
        status = "meets_typical"
    elif measured >= marginal_floor:
        status = "marginal"
    else:
        status = "below_typical"
    return {
        "check": check,
        "measured": _round(measured, 3),
        "typical_value": _round(typical, 3),
        "unit": unit,
        "margin": _round(measured - typical, 3),
        "ratio_to_typical": _round(measured / typical),
        "status": status,
        "threshold_basis": TYPICAL_VALUE_NOTE,
    }


# ------------------------------------------------------------ lane width

def lane_width_typical(road_class):
    """Typical lane width (m) for a road class; verify against the SHC."""
    return TYPICAL_LANE_WIDTH_M[normalize_road_class(road_class)]


def lane_width_check(lane_width_m, road_class):
    """Screen one lane width against the typical width for its class.

    ``meets_typical`` at/above the typical width, ``marginal`` within
    0.15 m below it, otherwise ``below_typical``.  Curve widening,
    design vehicle and truck share can demand more than the typical
    width; a pass here does not settle those.
    """
    lane_width_m = _positive("lane_width_m", lane_width_m)
    road_class = normalize_road_class(road_class)
    typical = TYPICAL_LANE_WIDTH_M[road_class]
    result = _minimum_check("lane_width", lane_width_m, typical, "m",
                            typical - 0.15)
    result["road_class"] = road_class
    return result


# -------------------------------------------------------- shoulder width

def shoulder_width_typical(road_class, side="right"):
    """Typical paved shoulder width (m) by road class and side."""
    road_class = normalize_road_class(road_class)
    side = _choice(side, "side", ("right", "left"))
    return TYPICAL_SHOULDER_WIDTH_M[road_class][side]


def shoulder_width_check(shoulder_width_m, road_class, side="right",
                         paved=True):
    """Screen one shoulder width against its typical width.

    Marginal means within 0.30 m below typical.  An unpaved shoulder
    keeps its width status but is flagged in ``notes``: unpaved width
    does not provide the same recovery, refuge or bicycle function,
    so width alone overstates it.
    """
    shoulder_width_m = _nonnegative("shoulder_width_m", shoulder_width_m)
    road_class = normalize_road_class(road_class)
    side = _choice(side, "side", ("right", "left"))
    paved = _bool("paved", paved)
    typical = TYPICAL_SHOULDER_WIDTH_M[road_class][side]
    result = _minimum_check("shoulder_width", shoulder_width_m, typical,
                            "m", typical - 0.30)
    result.update({
        "road_class": road_class,
        "side": side,
        "paved": paved,
        "notes": ([] if paved else
                  ["unpaved shoulder: width alone overstates its "
                   "recovery/refuge function"]),
    })
    return result


# ---------------------------------------------------------- median width

def median_width_typical(road_class):
    """Typical median widths (m): ``{"minimum": ..., "desirable": ...}``."""
    return dict(TYPICAL_MEDIAN_WIDTH_M[normalize_road_class(road_class)])


def median_width_check(median_width_m, road_class, barrier_present=False):
    """Screen a median width against typical minimum / desirable widths.

    ``meets_desirable`` at/above the desirable width,
    ``meets_minimum`` between minimum and desirable, otherwise
    ``below_minimum``.  ``barrier_present`` is reported and noted when
    the median is below minimum -- a barrier mitigates crossover, it
    does not widen the median, and its working width must fit.
    """
    median_width_m = _nonnegative("median_width_m", median_width_m)
    road_class = normalize_road_class(road_class)
    barrier_present = _bool("barrier_present", barrier_present)
    typical = TYPICAL_MEDIAN_WIDTH_M[road_class]
    if median_width_m >= typical["desirable"]:
        status = "meets_desirable"
    elif median_width_m >= typical["minimum"]:
        status = "meets_minimum"
    else:
        status = "below_minimum"
    notes = []
    if status == "below_minimum" and barrier_present:
        notes.append("barrier present: crossover mitigated, but median "
                     "remains below the typical minimum and barrier "
                     "working width/deflection must fit inside it")
    elif status == "below_minimum":
        notes.append("below typical minimum with no median barrier: "
                     "see median_barrier_screen")
    return {
        "check": "median_width",
        "road_class": road_class,
        "measured": _round(median_width_m, 3),
        "typical_minimum_m": typical["minimum"],
        "typical_desirable_m": typical["desirable"],
        "unit": "m",
        "margin_to_minimum_m": _round(median_width_m - typical["minimum"], 3),
        "margin_to_desirable_m": _round(
            median_width_m - typical["desirable"], 3),
        "barrier_present": barrier_present,
        "status": status,
        "notes": notes,
        "threshold_basis": TYPICAL_VALUE_NOTE,
    }


def cross_section_check(road_class, lane_width_m, lanes_per_direction,
                        right_shoulder_m, left_shoulder_m=None,
                        median_width_m=None, median_barrier_present=False):
    """Screen a whole cross-section: lanes, shoulders and median.

    Computes the carriageway width per direction (lanes + right +
    left shoulder) and, when a median width is supplied, the total
    paved-plus-median width for both directions.  ``overall_status``
    is the worst element status (below < marginal / meets-minimum <
    meets-typical / meets-desirable); element checks are returned in
    full so the governing element is never hidden by the summary.
    Left shoulder and median are optional -- omit them for an
    undivided road rather than inventing zeros.
    """
    road_class = normalize_road_class(road_class)
    lane_width_m = _positive("lane_width_m", lane_width_m)
    lanes = _count("lanes_per_direction", lanes_per_direction, minimum=1)
    right_shoulder_m = _nonnegative("right_shoulder_m", right_shoulder_m)
    checks = {
        "lane": lane_width_check(lane_width_m, road_class),
        "right_shoulder": shoulder_width_check(
            right_shoulder_m, road_class, side="right"),
    }
    carriageway = lanes * lane_width_m + right_shoulder_m
    if left_shoulder_m is not None:
        left_shoulder_m = _nonnegative("left_shoulder_m", left_shoulder_m)
        checks["left_shoulder"] = shoulder_width_check(
            left_shoulder_m, road_class, side="left")
        carriageway += left_shoulder_m
    total = None
    if median_width_m is not None:
        median_width_m = _nonnegative("median_width_m", median_width_m)
        checks["median"] = median_width_check(
            median_width_m, road_class,
            barrier_present=median_barrier_present)
        total = 2.0 * carriageway + median_width_m
    worst = min(checks.values(), key=lambda c: _STATUS_RANK[c["status"]])
    return {
        "road_class": road_class,
        "lanes_per_direction": lanes,
        "carriageway_width_per_direction_m": _round(carriageway, 3),
        "total_width_both_directions_m": (
            None if total is None else _round(total, 3)),
        "checks": checks,
        "below_typical_elements": sorted(
            name for name, c in checks.items()
            if _STATUS_RANK[c["status"]] == 0),
        "marginal_elements": sorted(
            name for name, c in checks.items()
            if _STATUS_RANK[c["status"]] == 1),
        "overall_status": worst["status"],
        "threshold_basis": TYPICAL_VALUE_NOTE,
    }


# ------------------------------------------------------------ clear zone

def clear_zone_required(design_speed_kmh, aadt=None,
                        slope_class="recoverable"):
    """Typical clear-zone width (m) for a speed / volume / slope screen.

    Base width is interpolated on ``CLEAR_ZONE_SPEED_POINTS`` and
    clamped outside 40-140 km/h.  AADT scales it 0.75 below 1,500,
    0.90 below 6,000, 1.00 at/above 6,000 (no scaling when AADT is
    omitted -- the high-volume value, the conservative screen).
    Foreslope scales it 1.00 recoverable, 1.25 non-recoverable,
    1.50 critical.  Curve, grade and hazard-specific adjustments from
    the governing roadside guidance are not included.
    """
    speed = _positive("design_speed_kmh", design_speed_kmh)
    slope_class = _choice(slope_class, "slope_class",
                          _CLEAR_ZONE_SLOPE_FACTORS)
    points = CLEAR_ZONE_SPEED_POINTS
    if speed <= points[0][0]:
        base = points[0][1]
    elif speed >= points[-1][0]:
        base = points[-1][1]
    else:
        base = points[-1][1]
        for (s0, w0), (s1, w1) in zip(points, points[1:]):
            if s0 <= speed <= s1:
                base = w0 + (w1 - w0) * (speed - s0) / (s1 - s0)
                break
    if aadt is None:
        volume_factor = 1.00
    else:
        aadt = _nonnegative("aadt", aadt)
        volume_factor = 0.75 if aadt < 1500 else (
            0.90 if aadt < 6000 else 1.00)
    return base * volume_factor * _CLEAR_ZONE_SLOPE_FACTORS[slope_class]


def clear_zone_check(available_width_m, design_speed_kmh, aadt=None,
                     slope_class="recoverable"):
    """Screen available clear width against the typical clear zone.

    ``available_width_m`` is the unobstructed width from the edge of
    the travelled way to the first fixed hazard / non-traversable
    slope.  Marginal means at least 85% of the typical width.
    """
    available = _nonnegative("available_width_m", available_width_m)
    required = clear_zone_required(design_speed_kmh, aadt=aadt,
                                   slope_class=slope_class)
    result = _minimum_check("clear_zone", available, required, "m",
                            0.85 * required)
    result.update({
        "design_speed_kmh": _finite("design_speed_kmh", design_speed_kmh),
        "aadt": None if aadt is None else _nonnegative("aadt", aadt),
        "slope_class": _choice(slope_class, "slope_class",
                               _CLEAR_ZONE_SLOPE_FACTORS),
    })
    return result


# ------------------------------------------------- sign retroreflectivity

def _sheeting_key(sheeting):
    key = _key(sheeting, "sheeting")
    if key not in _SHEETING_ALIASES:
        raise ValueError(
            f"sheeting must be one of {sorted(_SHEETING_ALIASES)}")
    return _SHEETING_ALIASES[key]


def sign_retroreflectivity_minimum(color_scheme, sheeting="type_iii_plus",
                                   mounting="ground"):
    """Typical minimum maintained retroreflectivity (cd/lx/m2) or None.

    ``None`` when no typical value is stated for the colour/sheeting
    combination (e.g. Type I white-on-green guide signs) -- the caller
    must take the value from the governing sign manual, not from a
    neighbouring row.  ``mounting="overhead"`` raises the white-on-
    green typical minimum; it does not change other colour schemes.
    """
    color_scheme = _choice(color_scheme, "color_scheme",
                           SIGN_RETROREFLECTIVITY_MINIMUMS)
    sheeting = _sheeting_key(sheeting)
    mounting = _choice(mounting, "mounting", ("ground", "overhead"))
    row = SIGN_RETROREFLECTIVITY_MINIMUMS[color_scheme]
    if color_scheme == "white_on_green" and mounting == "overhead":
        if sheeting == "type_iii_plus":
            return row["overhead_type_iii_plus"]
        return None
    return row[sheeting]


def sign_retroreflectivity_check(measured_cd_lx_m2, color_scheme,
                                 sheeting="type_iii_plus",
                                 mounting="ground"):
    """Screen a measured sign retroreflectivity against its typical minimum.

    Status ``meets_typical`` / ``marginal`` (within 15% below) /
    ``below_typical``, or ``not_applicable`` when no typical minimum
    is stated for the combination.  ``replacement_priority`` is
    ``urgent`` below half the minimum, ``program`` below it,
    ``monitor`` when marginal, ``none`` when meeting it -- sorting
    language for a sign inventory, not a replacement standard.
    Measurement geometry, sign age and dirt/washing state belong to
    the governing manual and are not modelled.
    """
    measured = _nonnegative("measured_cd_lx_m2", measured_cd_lx_m2)
    color_scheme = _choice(color_scheme, "color_scheme",
                           SIGN_RETROREFLECTIVITY_MINIMUMS)
    sheeting = _sheeting_key(sheeting)
    mounting = _choice(mounting, "mounting", ("ground", "overhead"))
    minimum = sign_retroreflectivity_minimum(color_scheme, sheeting,
                                             mounting)
    if minimum is None:
        return {
            "check": "sign_retroreflectivity",
            "color_scheme": color_scheme,
            "sheeting": sheeting,
            "mounting": mounting,
            "measured": _round(measured, 3),
            "typical_value": None,
            "unit": "cd/lx/m2",
            "margin": None,
            "ratio_to_typical": None,
            "status": "not_applicable",
            "replacement_priority": "unknown",
            "notes": ["no typical minimum stated for this colour/"
                      "sheeting combination; take the value from the "
                      "governing sign manual"],
            "threshold_basis": TYPICAL_VALUE_NOTE,
        }
    result = _minimum_check("sign_retroreflectivity", measured, minimum,
                            "cd/lx/m2", 0.85 * minimum)
    if measured < 0.5 * minimum:
        priority = "urgent"
    elif result["status"] == "below_typical":
        priority = "program"
    elif result["status"] == "marginal":
        priority = "monitor"
    else:
        priority = "none"
    result.update({
        "color_scheme": color_scheme,
        "sheeting": sheeting,
        "mounting": mounting,
        "replacement_priority": priority,
        "notes": [],
    })
    return result


# ---------------------------------------------------------------- lighting

def lighting_level_required(road_class, pedestrian_conflict="medium"):
    """Typical average maintained illuminance (lux) for a road class.

    Base values by class at medium pedestrian conflict, scaled 0.75
    (low) / 1.00 (medium) / 1.25 (high).  Verify against the SHC and
    the governing road-lighting manual; conflict areas such as
    intersections and crossings typically need more than the link
    value returned here.
    """
    road_class = normalize_road_class(road_class)
    conflict = _choice(pedestrian_conflict, "pedestrian_conflict",
                       _PEDESTRIAN_CONFLICT_FACTORS)
    return (TYPICAL_LIGHTING_LUX[road_class]
            * _PEDESTRIAN_CONFLICT_FACTORS[conflict])


def lighting_check(average_lux, road_class, minimum_lux=None,
                   pedestrian_conflict="medium"):
    """Screen measured lighting against the typical level and uniformity.

    Level status follows the usual meets / marginal (within 20%
    below) / below screen.  When ``minimum_lux`` is supplied, the
    uniformity ratio average/minimum is screened against a typical
    maximum of 3 (4 on local streets): a scheme that meets the level
    but fails uniformity is reported ``meets_level_poor_uniformity``,
    because bright pools with dark gaps are not the same as even
    lighting.  ``minimum_lux`` above ``average_lux`` is rejected as
    inconsistent input.
    """
    average = _nonnegative("average_lux", average_lux)
    road_class = normalize_road_class(road_class)
    conflict = _choice(pedestrian_conflict, "pedestrian_conflict",
                       _PEDESTRIAN_CONFLICT_FACTORS)
    required = lighting_level_required(road_class, conflict)
    result = _minimum_check("lighting", average, required, "lux",
                            0.80 * required)
    uniformity_ratio = None
    uniformity_max = 4.0 if road_class == "local" else 3.0
    uniformity_ok = None
    if minimum_lux is not None:
        minimum = _positive("minimum_lux", minimum_lux)
        if minimum > average:
            raise ValueError("minimum_lux must be <= average_lux")
        uniformity_ratio = average / minimum
        uniformity_ok = uniformity_ratio <= uniformity_max
        if result["status"] == "meets_typical" and not uniformity_ok:
            result["status"] = "meets_level_poor_uniformity"
    result.update({
        "road_class": road_class,
        "pedestrian_conflict": conflict,
        "minimum_lux": (None if minimum_lux is None
                        else _round(_positive("minimum_lux", minimum_lux), 3)),
        "uniformity_ratio": (None if uniformity_ratio is None
                             else _round(uniformity_ratio, 3)),
        "typical_max_uniformity_ratio": uniformity_max,
        "uniformity_ok": uniformity_ok,
    })
    return result


# ------------------------------------------------------- barrier screens

def barrier_warrant_screen(hazard_offset_m, design_speed_kmh, aadt,
                           clear_zone_m=None, hazard_type="fixed_object",
                           embankment_height_m=0.0,
                           run_off_road_crashes_per_km_year=0.0):
    """Roadside barrier warrant screen (points, stated weights).

    Points: hazard inside the clear zone +3 (inside half of it, +2
    more); speed >= 100 km/h +2, >= 80 +1; AADT >= 20,000 +2,
    >= 6,000 +1; embankment height >= 3 m +2, >= 1.5 m +1; hazard
    severity from ``HAZARD_SEVERITY_POINTS``; run-off-road crashes
    >= 3/km/year +2, >= 1 +1.  Score >= 7 ``barrier_warranted_screen``,
    >= 4 ``consider_barrier``, otherwise ``not_indicated_by_screen``.

    Gate: a hazard at/beyond the clear zone on a low embankment
    (< 1.5 m) with no severe hazard is ``not_indicated_by_screen``
    whatever the speed/volume points say -- shielding a hazard
    vehicles are unlikely to reach usually adds risk, because the
    barrier itself becomes the nearest fixed object.  Removing,
    relocating or making the hazard breakaway is preferred to
    shielding where feasible; this screen does not rank treatments.
    ``clear_zone_m`` defaults to :func:`clear_zone_required`.
    """
    offset = _nonnegative("hazard_offset_m", hazard_offset_m)
    speed = _positive("design_speed_kmh", design_speed_kmh)
    aadt = _nonnegative("aadt", aadt)
    hazard_type = _choice(hazard_type, "hazard_type",
                          HAZARD_SEVERITY_POINTS)
    embankment = _nonnegative("embankment_height_m", embankment_height_m)
    crashes = _nonnegative("run_off_road_crashes_per_km_year",
                           run_off_road_crashes_per_km_year)
    if clear_zone_m is None:
        clear_zone = clear_zone_required(speed, aadt=aadt)
    else:
        clear_zone = _positive("clear_zone_m", clear_zone_m)
    severity = HAZARD_SEVERITY_POINTS[hazard_type]
    points = {}
    points["hazard_within_clear_zone"] = (
        3 if offset < clear_zone else 0) + (
        2 if offset < 0.5 * clear_zone else 0)
    points["speed"] = 2 if speed >= 100 else (1 if speed >= 80 else 0)
    points["aadt"] = 2 if aadt >= 20000 else (1 if aadt >= 6000 else 0)
    points["embankment"] = 2 if embankment >= 3.0 else (
        1 if embankment >= 1.5 else 0)
    points["hazard_severity"] = severity
    points["crash_history"] = 2 if crashes >= 3 else (
        1 if crashes >= 1 else 0)
    score = sum(points.values())
    gated = offset >= clear_zone and embankment < 1.5 and severity < 2
    if gated:
        status = "not_indicated_by_screen"
    elif score >= 7:
        status = "barrier_warranted_screen"
    elif score >= 4:
        status = "consider_barrier"
    else:
        status = "not_indicated_by_screen"
    notes = []
    if gated:
        notes.append("hazard at/beyond the clear zone on a low "
                     "embankment: barrier not indicated by this screen "
                     "regardless of speed/volume points")
    if status != "not_indicated_by_screen":
        notes.append("screen only: confirm length of need, working "
                     "width, deflection, terminals/transitions and "
                     "whether removal/relocation/breakaway treatment "
                     "is feasible first")
    return {
        "check": "roadside_barrier_warrant",
        "hazard_offset_m": _round(offset, 3),
        "clear_zone_m": _round(clear_zone, 3),
        "hazard_within_clear_zone": offset < clear_zone,
        "design_speed_kmh": speed,
        "aadt": aadt,
        "hazard_type": hazard_type,
        "embankment_height_m": embankment,
        "run_off_road_crashes_per_km_year": crashes,
        "points": points,
        "score": score,
        "status": status,
        "notes": notes,
        "threshold_basis": TYPICAL_VALUE_NOTE,
    }


# Typical AADT at which a median barrier screens as warranted, by
# median width (m); linearly interpolated, no warrant by width/volume
# alone beyond 15 m.  Stated screen, in the spirit of median-barrier
# warrant charts -- verify against the SHC / barrier manual.
_MEDIAN_BARRIER_AADT_POINTS = (
    (3.0, 5000.0), (6.0, 10000.0), (9.0, 20000.0),
    (12.0, 40000.0), (15.0, 60000.0),
)


def _median_barrier_aadt_threshold(median_width_m):
    points = _MEDIAN_BARRIER_AADT_POINTS
    if median_width_m > points[-1][0]:
        return math.inf
    if median_width_m <= points[0][0]:
        return points[0][1]
    for (w0, a0), (w1, a1) in zip(points, points[1:]):
        if w0 <= median_width_m <= w1:
            return a0 + (a1 - a0) * (median_width_m - w0) / (w1 - w0)
    return math.inf


def median_barrier_screen(median_width_m, aadt, design_speed_kmh=100.0,
                          crossover_crashes_3yr=0):
    """Median barrier warrant screen from width, volume, speed, crashes.

    The AADT threshold for ``barrier_warranted_screen`` rises with
    median width (5,000 at 3 m to 60,000 at 15 m; beyond 15 m width/
    volume alone never warrants in this screen), scaled 0.8 at
    speed >= 100 km/h and 1.25 below 70 km/h.  AADT at/above half the
    threshold is ``consider_barrier``.  Crash history overrides the
    chart: >= 2 crossover crashes in 3 years screens as warranted at
    any width, 1 raises the result to at least ``consider_barrier``.
    Barrier type, working width in narrow medians, emergency
    crossovers and maintenance access are not assessed.
    """
    width = _nonnegative("median_width_m", median_width_m)
    aadt = _nonnegative("aadt", aadt)
    speed = _positive("design_speed_kmh", design_speed_kmh)
    crashes = _count("crossover_crashes_3yr", crossover_crashes_3yr)
    speed_factor = 0.8 if speed >= 100 else (1.25 if speed < 70 else 1.0)
    threshold = _median_barrier_aadt_threshold(width) * speed_factor
    if aadt >= threshold:
        status = "barrier_warranted_screen"
    elif aadt >= 0.5 * threshold:
        status = "consider_barrier"
    else:
        status = "not_indicated_by_screen"
    notes = []
    if crashes >= 2:
        status = "barrier_warranted_screen"
        notes.append(">= 2 crossover crashes in 3 years: warranted by "
                     "crash history in this screen at any width")
    elif crashes == 1 and status == "not_indicated_by_screen":
        status = "consider_barrier"
        notes.append("1 crossover crash in 3 years raises the screen "
                     "to consider_barrier")
    if width > 15.0 and crashes < 2:
        notes.append("median wider than 15 m: width/volume alone does "
                     "not warrant a barrier in this screen")
    return {
        "check": "median_barrier_warrant",
        "median_width_m": _round(width, 3),
        "aadt": aadt,
        "design_speed_kmh": speed,
        "crossover_crashes_3yr": crashes,
        "aadt_threshold": _round(threshold, 1),
        "aadt_ratio_to_threshold": (
            None if math.isinf(threshold)
            else _round(aadt / threshold)),
        "status": status,
        "notes": notes,
        "threshold_basis": TYPICAL_VALUE_NOTE,
    }


# ------------------------------------------------------- combined screens

def standards_screen(segment):
    """Run every applicable typical-value screen for one road segment.

    ``segment`` is a dict with ``name`` and ``road_class`` required,
    plus any of the measured fields below; only supplied fields are
    screened, nothing is invented for missing ones:

    * ``lane_width_m``, ``right_shoulder_m`` (+ ``right_shoulder_paved``),
      ``left_shoulder_m``, ``median_width_m`` (+ ``median_barrier_present``)
    * ``clear_zone_available_m`` with ``design_speed_kmh`` (required
      with it), optional ``aadt`` and ``slope_class``
    * ``sign_retroreflectivity_cd_lx_m2`` with ``sign_color_scheme``
      (required with it), optional ``sign_sheeting``, ``sign_mounting``
    * ``lighting_average_lux`` (+ ``lighting_minimum_lux``,
      ``pedestrian_conflict``)
    * ``hazard_offset_m`` (roadside barrier screen; needs
      ``design_speed_kmh`` and ``aadt``; optional ``hazard_type``,
      ``embankment_height_m``, ``run_off_road_crashes_per_km_year``)
    * ``median_barrier_aadt`` is not a field: the median barrier
      screen runs when ``median_width_m`` and ``aadt`` are both
      supplied (optional ``crossover_crashes_3yr``; speed defaults
      to 100 km/h when ``design_speed_kmh`` is absent)

    Returns per-check results, counts of below / marginal checks
    (barrier screens are reported separately -- a warranted barrier
    is an action flag, not a failed dimension), the flagged check
    names, and ``overall_status``: ``below_typical`` if any dimension
    is below, ``marginal`` if any is marginal / meets-minimum /
    poor-uniformity, else ``meets_typical``.  A segment with no
    measurable fields raises ``ValueError``.
    """
    if not isinstance(segment, dict):
        raise ValueError("segment must be a dict")
    name = segment.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("segment name must be a non-empty string")
    name = name.strip()
    if "road_class" not in segment:
        raise ValueError(f"segment {name} is missing 'road_class'")
    road_class = normalize_road_class(segment["road_class"])
    checks = {}
    if "lane_width_m" in segment:
        checks["lane_width"] = lane_width_check(
            segment["lane_width_m"], road_class)
    if "right_shoulder_m" in segment:
        checks["right_shoulder"] = shoulder_width_check(
            segment["right_shoulder_m"], road_class, side="right",
            paved=segment.get("right_shoulder_paved", True))
    if "left_shoulder_m" in segment:
        checks["left_shoulder"] = shoulder_width_check(
            segment["left_shoulder_m"], road_class, side="left",
            paved=segment.get("left_shoulder_paved", True))
    if "median_width_m" in segment:
        checks["median_width"] = median_width_check(
            segment["median_width_m"], road_class,
            barrier_present=segment.get("median_barrier_present", False))
    if "clear_zone_available_m" in segment:
        if "design_speed_kmh" not in segment:
            raise ValueError(
                f"segment {name}: clear_zone_available_m needs "
                "design_speed_kmh")
        checks["clear_zone"] = clear_zone_check(
            segment["clear_zone_available_m"], segment["design_speed_kmh"],
            aadt=segment.get("aadt"),
            slope_class=segment.get("slope_class", "recoverable"))
    if "sign_retroreflectivity_cd_lx_m2" in segment:
        if "sign_color_scheme" not in segment:
            raise ValueError(
                f"segment {name}: sign retroreflectivity needs "
                "sign_color_scheme")
        checks["sign_retroreflectivity"] = sign_retroreflectivity_check(
            segment["sign_retroreflectivity_cd_lx_m2"],
            segment["sign_color_scheme"],
            sheeting=segment.get("sign_sheeting", "type_iii_plus"),
            mounting=segment.get("sign_mounting", "ground"))
    if "lighting_average_lux" in segment:
        checks["lighting"] = lighting_check(
            segment["lighting_average_lux"], road_class,
            minimum_lux=segment.get("lighting_minimum_lux"),
            pedestrian_conflict=segment.get("pedestrian_conflict",
                                            "medium"))
    barrier_screens = {}
    if "hazard_offset_m" in segment:
        for required in ("design_speed_kmh", "aadt"):
            if required not in segment:
                raise ValueError(
                    f"segment {name}: hazard_offset_m needs {required}")
        barrier_screens["roadside_barrier"] = barrier_warrant_screen(
            segment["hazard_offset_m"], segment["design_speed_kmh"],
            segment["aadt"],
            hazard_type=segment.get("hazard_type", "fixed_object"),
            embankment_height_m=segment.get("embankment_height_m", 0.0),
            run_off_road_crashes_per_km_year=segment.get(
                "run_off_road_crashes_per_km_year", 0.0))
    if "median_width_m" in segment and "aadt" in segment:
        barrier_screens["median_barrier"] = median_barrier_screen(
            segment["median_width_m"], segment["aadt"],
            design_speed_kmh=segment.get("design_speed_kmh", 100.0),
            crossover_crashes_3yr=segment.get("crossover_crashes_3yr", 0))
    if not checks and not barrier_screens:
        raise ValueError(
            f"segment {name} has no measurable fields to screen")
    below = sorted(n for n, c in checks.items()
                   if _STATUS_RANK[c["status"]] == 0)
    marginal = sorted(n for n, c in checks.items()
                      if _STATUS_RANK[c["status"]] == 1)
    if below:
        overall = "below_typical"
    elif marginal:
        overall = "marginal"
    else:
        overall = "meets_typical"
    return {
        "name": name,
        "road_class": road_class,
        "checks": checks,
        "barrier_screens": barrier_screens,
        "check_count": len(checks),
        "below_typical_checks": below,
        "marginal_checks": marginal,
        "barrier_flags": sorted(
            n for n, s in barrier_screens.items()
            if s["status"] != "not_indicated_by_screen"),
        "overall_status": overall,
        "threshold_basis": TYPICAL_VALUE_NOTE,
    }


def screen_segments(segments):
    """Screen a list of segments and summarise where flags concentrate.

    Each segment follows :func:`standards_screen`; names must be
    unique.  Returns counts by overall status, per-check below /
    marginal tallies across the network, barrier-flag counts, and
    segments ranked worst-first (most below-typical checks, then
    most marginal, then name) so a screening programme can start
    where the typical-value shortfalls stack up.  Length weighting
    is not applied -- a short segment counts like a long one, so
    state segment lengths separately if that matters.
    """
    records = _records("segments", segments, allow_empty=False)
    results = [standards_screen(record) for record in records]
    names = [r["name"] for r in results]
    if len(set(names)) != len(names):
        raise ValueError("segment names must be unique")
    by_status = {"below_typical": 0, "marginal": 0, "meets_typical": 0}
    check_tally = {}
    barrier_flag_count = 0
    for result in results:
        by_status[result["overall_status"]] += 1
        barrier_flag_count += len(result["barrier_flags"])
        for check_name, check in result["checks"].items():
            tally = check_tally.setdefault(
                check_name, {"screened": 0, "below_typical": 0,
                             "marginal": 0})
            tally["screened"] += 1
            rank = _STATUS_RANK[check["status"]]
            if rank == 0:
                tally["below_typical"] += 1
            elif rank == 1:
                tally["marginal"] += 1
    ranked = sorted(results, key=lambda r: (
        -len(r["below_typical_checks"]), -len(r["marginal_checks"]),
        -len(r["barrier_flags"]), r["name"]))
    return {
        "segment_count": len(results),
        "by_overall_status": by_status,
        "check_tally": check_tally,
        "barrier_flag_count": barrier_flag_count,
        "segments_worst_first": [{
            "name": r["name"],
            "road_class": r["road_class"],
            "overall_status": r["overall_status"],
            "below_typical_checks": r["below_typical_checks"],
            "marginal_checks": r["marginal_checks"],
            "barrier_flags": r["barrier_flags"],
        } for r in ranked],
        "results": results,
        "threshold_basis": TYPICAL_VALUE_NOTE,
    }
