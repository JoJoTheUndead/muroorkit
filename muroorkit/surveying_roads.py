"""Road surveying screens -- traverse, levelling, curve setting
out, coordinate transformation and GNSS/GPS accuracy.

Preliminary / educational arithmetic, in the spirit of the rest of
MuroorKit: every closure screen, levelling coefficient, GNSS base
sigma and purpose threshold below is a *stated assumption* to
replace with the project specification, instrument calibration and
control-network requirements for the job, not a design standard
and not an official specification of any Saudi authority.  In
particular the named screens in :data:`TRAVERSE_PRECISION_SCREEN`,
:data:`LEVELLING_CLOSURE_COEFFICIENT_MM_PER_SQRT_KM` and
:data:`GPS_ACCURACY_SCREEN` are placeholders chosen so the
arithmetic is transparent and replaceable -- the governing
requirement, where one exists, is an input to pass in, not a
number asserted here.  No control point, benchmark, road or site
in any Saudi city is described anywhere in this module; all such
numbers are inputs.

Saudi context that motivates the screens: road setting out from a
small number of control points in extreme heat (instrument,
staff and tape behaviour, and short working windows at dawn);
long, flat desert alignments where a traverse or level run can
accumulate a respectable-looking closure while still carrying a
systematic error; urban corridors where GNSS multipath from
buildings, gantries and passing plant quietly degrades a fix that
still reports "RTK"; and grid-versus-ground distance differences
that matter when a total station, a design model and a machine-
control file disagree about what a metre is.  Each screen below
is built to surface one of those failure modes rather than hide
it inside a single pass/fail.

How this composes with neighbours: horizontal geometry and curve
design inputs live in :mod:`muroorkit.geometry`, GIS coordinates
and buffers in :mod:`muroorkit.gis_tools`, and construction-stage
traffic in :mod:`muroorkit.construction_traffic`; here the
question is the measurement one -- does the traverse close, does
the level run check, where exactly does the peg go, how do the
coordinates transform, and is this GNSS fix good enough for the
task it is about to set out.

Conventions, stated once: bearings are degrees clockwise from
north, so a leg of length ``d`` at bearing ``b`` moves
``d*sin(b)`` east and ``d*cos(b)`` north.  Coordinates are
(easting, northing) in metres on a local plane unless a name
says otherwise.  Reduced levels (RL) are metres.  Staff readings
are metres, non-negative (inverted-staff work is not modelled).
Shares are fractions in [0, 1], not percent.  Pure standard
library.
"""
import math

__all__ = [
    "EARTH_RADIUS_M",
    "TRAVERSE_PRECISION_SCREEN",
    "LEVELLING_CLOSURE_COEFFICIENT_MM_PER_SQRT_KM",
    "GPS_FIX_BASE_SIGMA_M",
    "GPS_ACCURACY_SCREEN",
    "dms_to_decimal_degrees",
    "decimal_degrees_to_dms",
    "normalize_bearing_deg",
    "forward_traverse_point",
    "inverse_between_points",
    "traverse_angle_closure",
    "traverse_closure",
    "levelling_reduction",
    "setting_out_staff_reading",
    "two_peg_test",
    "circular_curve_setting_out",
    "curve_offset_from_tangent",
    "distance_along_tangent_for_offset",
    "max_chord_length_for_sagitta",
    "radius_from_chord_and_mid_ordinate",
    "helmert_2d_transform",
    "estimate_helmert_2d",
    "latlon_to_local_m",
    "local_m_to_latlon",
    "combined_scale_factor",
    "ground_grid_distance",
    "gnss_baseline_accuracy",
    "max_hdop_for_accuracy",
    "gps_accuracy_screen",
    "gps_occupation_scatter",
]

# Stated mean Earth radius (m) for the local-plane and elevation
# scale-factor approximations.  A screening constant, not a datum:
# real grid coordinates come from the project projection.
EARTH_RADIUS_M = 6371008.8

# Stated traverse screens as a minimum relative-precision
# denominator: a traverse of perimeter P may misclose by at most
# P / denominator (so 1:5,000 over 1 km allows 0.20 m).  Larger
# denominator = tighter.  Placeholders for the project spec.
TRAVERSE_PRECISION_SCREEN = {
    "detail_survey": {
        "min_precision_denominator": 2000.0,
        "typical_use": "topographic_detail_pickup",
    },
    "road_setting_out": {
        "min_precision_denominator": 5000.0,
        "typical_use": "secondary_control_and_setting_out",
    },
    "primary_control": {
        "min_precision_denominator": 10000.0,
        "typical_use": "primary_road_control",
    },
    "precise_control": {
        "min_precision_denominator": 20000.0,
        "typical_use": "structures_and_precise_control",
    },
}

# Stated levelling closure screens: allowable misclosure (mm) is
# coefficient * sqrt(run length in km).  The square-root form is
# the point -- random error accumulates with the square root of
# distance, so doubling the run does not double the allowance.
# Placeholders for the project specification.
LEVELLING_CLOSURE_COEFFICIENT_MM_PER_SQRT_KM = {
    "ordinary": 12.0,
    "setting_out": 8.0,
    "precise": 4.0,
}

# Stated one-sigma horizontal base error (m) per unit HDOP, by fix
# type: estimated horizontal RMS is screened as HDOP * base sigma.
# Placeholders to replace with the receiver / correction service
# figures and, better, with occupation checks on known points --
# a receiver's own reported accuracy is not an independent check.
GPS_FIX_BASE_SIGMA_M = {
    "autonomous": 2.5,
    "dgps": 0.5,
    "rtk_float": 0.30,
    "rtk_fixed": 0.02,
    "ppp": 0.05,
}

# Stated GNSS screens by purpose.  Placeholders for comparing
# options, NOT standards: a real assessment uses the project
# requirement, passed in via the override arguments of
# gps_accuracy_screen.  max_correction_age_s is None where no
# correction stream is involved.
GPS_ACCURACY_SCREEN = {
    "asset_inventory": {
        "max_hdop": 5.0,
        "min_satellites": 4,
        "max_horizontal_95_m": 10.0,
        "allowed_fix_types": ("autonomous", "dgps", "rtk_float",
                              "rtk_fixed", "ppp"),
        "max_correction_age_s": None,
    },
    "earthworks": {
        "max_hdop": 2.5,
        "min_satellites": 5,
        "max_horizontal_95_m": 0.50,
        "allowed_fix_types": ("dgps", "rtk_float", "rtk_fixed",
                              "ppp"),
        "max_correction_age_s": 30.0,
    },
    "setting_out": {
        "max_hdop": 2.0,
        "min_satellites": 6,
        "max_horizontal_95_m": 0.05,
        "allowed_fix_types": ("rtk_fixed", "ppp"),
        "max_correction_age_s": 10.0,
    },
    "control": {
        "max_hdop": 1.5,
        "min_satellites": 7,
        "max_horizontal_95_m": 0.03,
        "allowed_fix_types": ("rtk_fixed", "ppp"),
        "max_correction_age_s": 10.0,
    },
}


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


def _whole(name, value, minimum=0):
    number = _finite(name, value)
    _require(number == int(number) and number >= minimum,
             f"{name} must be a whole number >= {minimum}")
    return int(number)


def _point(name, value):
    """An (easting, northing) pair from a tuple/list or dict."""
    if isinstance(value, dict):
        _require("easting_m" in value and "northing_m" in value,
                 f"{name} dict needs easting_m and northing_m")
        return (_finite(f"{name} easting_m", value["easting_m"]),
                _finite(f"{name} northing_m", value["northing_m"]))
    _require(isinstance(value, (list, tuple)) and len(value) == 2,
             f"{name} must be an (easting_m, northing_m) pair")
    return (_finite(f"{name} easting_m", value[0]),
            _finite(f"{name} northing_m", value[1]))


def _points(name, values):
    _require(isinstance(values, (list, tuple)),
             f"{name} must be a list or tuple of points")
    return [_point(f"{name} entry", value) for value in values]


def _round(value, digits):
    return round(value, digits) + 0.0


# ------------------------------------------------------------ angle basics
def dms_to_decimal_degrees(degrees, minutes=0.0, seconds=0.0):
    """Convert degrees/minutes/seconds to decimal degrees.

    The sign is carried by ``degrees`` alone (so -1 degree 30
    minutes is -1.5, the survey-book convention); minutes and
    seconds must be in [0, 60).  A bearing read off a total
    station as 123°27'36" is 123.46 degrees exactly.
    """
    deg = _finite("degrees", degrees)
    mins = _nonnegative("minutes", minutes)
    secs = _nonnegative("seconds", seconds)
    _require(mins < 60, "minutes must be < 60")
    _require(secs < 60, "seconds must be < 60")
    sign = -1.0 if deg < 0 else 1.0
    return sign * (abs(deg) + mins / 60.0 + secs / 3600.0)


def decimal_degrees_to_dms(decimal_degrees):
    """Split decimal degrees into sign, degrees, minutes, seconds.

    Inverse of :func:`dms_to_decimal_degrees`, with seconds
    rounded to 0.01 arcsecond and any 60-second carry folded
    back into minutes and degrees, so the parts always read as a
    valid angle book entry.
    """
    value = _finite("decimal_degrees", decimal_degrees)
    sign = -1 if value < 0 else 1
    total_seconds = round(abs(value) * 3600.0, 2)
    degrees = int(total_seconds // 3600)
    remainder = total_seconds - degrees * 3600
    minutes = int(remainder // 60)
    seconds = _round(remainder - minutes * 60, 2)
    return {
        "sign": sign,
        "degrees": degrees,
        "minutes": minutes,
        "seconds": seconds,
        "decimal_degrees": value,
        "screening_only": True,
    }


def normalize_bearing_deg(bearing_deg):
    """Normalize a bearing to [0, 360): -10 and 350 are one line."""
    return _finite("bearing_deg", bearing_deg) % 360.0


def forward_traverse_point(start_easting_m, start_northing_m,
                           bearing_deg, distance_m):
    """Forward (polar) computation: bearing + distance to a point.

    Easting moves by ``d*sin(bearing)`` and northing by
    ``d*cos(bearing)`` -- bearing 0 is due north, 90 due east.
    This is the setting-out direction: stand on control, turn the
    bearing, measure the distance, mark the peg.
    """
    east = _finite("start_easting_m", start_easting_m)
    north = _finite("start_northing_m", start_northing_m)
    bearing = normalize_bearing_deg(bearing_deg)
    distance = _nonnegative("distance_m", distance_m)
    rad = math.radians(bearing)
    delta_e = distance * math.sin(rad)
    delta_n = distance * math.cos(rad)
    return {
        "start_easting_m": east,
        "start_northing_m": north,
        "bearing_deg": _round(bearing, 6),
        "distance_m": distance,
        "delta_easting_m": _round(delta_e, 4),
        "delta_northing_m": _round(delta_n, 4),
        "easting_m": _round(east + delta_e, 4),
        "northing_m": _round(north + delta_n, 4),
        "screening_only": True,
    }


def inverse_between_points(easting_1_m, northing_1_m,
                           easting_2_m, northing_2_m):
    """Inverse computation: distance and bearing between points.

    The check direction: coordinates of two control points give
    the bearing and distance the instrument should see, and a
    disagreement with the field observation is a blunder or a
    disturbed mark until proved otherwise.  Coincident points
    have distance 0 and bearing ``None`` -- a bearing invented
    for a zero-length line would be a fabrication.
    """
    e1 = _finite("easting_1_m", easting_1_m)
    n1 = _finite("northing_1_m", northing_1_m)
    e2 = _finite("easting_2_m", easting_2_m)
    n2 = _finite("northing_2_m", northing_2_m)
    delta_e = e2 - e1
    delta_n = n2 - n1
    distance = math.hypot(delta_e, delta_n)
    bearing = (None if distance == 0
               else math.degrees(math.atan2(delta_e, delta_n)) % 360.0)
    return {
        "delta_easting_m": _round(delta_e, 4),
        "delta_northing_m": _round(delta_n, 4),
        "distance_m": _round(distance, 4),
        "bearing_deg": (None if bearing is None
                        else _round(bearing, 6)),
        "back_bearing_deg": (None if bearing is None
                             else _round((bearing + 180.0) % 360.0, 6)),
        "screening_only": True,
    }


# ---------------------------------------------------------------- traverse
def traverse_angle_closure(interior_angles_deg,
                           allowable_arcsec_per_sqrt_station=30.0):
    """Angular closure of a closed polygon traverse.

    Interior angles of an n-sided polygon sum to ``(n-2)*180``
    degrees; the difference from the observed sum is the angular
    misclosure, screened here against a stated allowance of
    ``allowable_arcsec_per_sqrt_station * sqrt(n)`` arcseconds
    (default 30 -- a placeholder for the instrument class and
    project spec).  The misclosure is distributed equally over
    the stations, the usual first adjustment when every angle was
    observed the same way.  Angular closure is checked *before*
    linear closure: a traverse can close linearly by luck while
    its angles are telling the truth about a blunder.
    """
    _require(isinstance(interior_angles_deg, (list, tuple)),
             "interior_angles_deg must be a list or tuple")
    angles = [_finite("interior_angles_deg entry", angle)
              for angle in interior_angles_deg]
    _require(len(angles) >= 3,
             "a closed traverse needs at least 3 interior angles")
    for angle in angles:
        _require(0 < angle < 360,
                 "each interior angle must be in (0, 360) degrees")
    coefficient = _positive("allowable_arcsec_per_sqrt_station",
                            allowable_arcsec_per_sqrt_station)
    n = len(angles)
    observed = sum(angles)
    theoretical = (n - 2) * 180.0
    misclosure_deg = observed - theoretical
    misclosure_arcsec = misclosure_deg * 3600.0
    allowable_arcsec = coefficient * math.sqrt(n)
    correction_deg = -misclosure_deg / n
    passes = abs(misclosure_arcsec) <= allowable_arcsec + 1e-9
    return {
        "stations": n,
        "observed_sum_deg": _round(observed, 6),
        "theoretical_sum_deg": theoretical,
        "angular_misclosure_deg": _round(misclosure_deg, 6),
        "angular_misclosure_arcsec": _round(misclosure_arcsec, 2),
        "allowable_misclosure_arcsec": _round(allowable_arcsec, 2),
        "correction_per_station_arcsec": _round(
            correction_deg * 3600.0, 2),
        "adjusted_angles_deg": [_round(angle + correction_deg, 6)
                                for angle in angles],
        "passes_screen": bool(passes),
        "rating": ("within_angular_screen" if passes
                   else "exceeds_angular_screen_reobserve"),
        "screening_only": True,
    }


def _traverse_leg(entry):
    if isinstance(entry, dict):
        _require("bearing_deg" in entry and "distance_m" in entry,
                 "traverse leg dict needs bearing_deg and distance_m")
        bearing = entry["bearing_deg"]
        distance = entry["distance_m"]
    else:
        _require(isinstance(entry, (list, tuple)) and len(entry) == 2,
                 "traverse leg must be a (bearing_deg, distance_m) "
                 "pair or a dict")
        bearing, distance = entry
    return (normalize_bearing_deg(bearing),
            _positive("leg distance_m", distance))


def traverse_closure(legs, start_easting_m=0.0, start_northing_m=0.0,
                     known_end_easting_m=None,
                     known_end_northing_m=None,
                     purpose="road_setting_out",
                     min_precision_denominator=None):
    """Linear closure and Bowditch adjustment of a traverse.

    ``legs`` is a list of ``(bearing_deg, distance_m)`` pairs (or
    dicts with those keys).  With no known end point the traverse
    is treated as a closed loop back to the start (at least 3
    legs); with ``known_end_easting_m`` / ``known_end_northing_m``
    it is a link traverse between known control.  The misclosure
    vector is *computed end minus known end*; the correction
    vector that must be distributed is its negative.

    Relative precision is reported as 1:X with
    ``X = perimeter / linear misclosure``, screened against
    :data:`TRAVERSE_PRECISION_SCREEN` for ``purpose`` (or an
    explicit ``min_precision_denominator``).  An exactly closing
    traverse reports denominator ``None`` rather than infinity --
    exact closure on paper usually means the numbers were
    constructed, not observed, and the screen says so.

    Adjustment is Bowditch (compass rule): each station takes a
    share of the correction proportional to its cumulative
    distance along the traverse, on the stated assumption that
    angular and distance errors contribute comparably.  The
    adjusted final station lands on the known end by
    construction; that is arithmetic, not evidence the traverse
    was good -- the misclosure and precision are the evidence,
    which is why they are reported before the adjustment.
    """
    _require(isinstance(legs, (list, tuple)) and legs,
             "legs must be a non-empty list or tuple")
    parsed = [_traverse_leg(entry) for entry in legs]
    _require(isinstance(purpose, str)
             and purpose in TRAVERSE_PRECISION_SCREEN,
             f"purpose must be one of {tuple(TRAVERSE_PRECISION_SCREEN)}")
    start_e = _finite("start_easting_m", start_easting_m)
    start_n = _finite("start_northing_m", start_northing_m)
    _require((known_end_easting_m is None)
             == (known_end_northing_m is None),
             "known_end_easting_m and known_end_northing_m must be "
             "given together")
    closed_loop = known_end_easting_m is None
    if closed_loop:
        _require(len(parsed) >= 3,
                 "a closed-loop traverse needs at least 3 legs")
        known_e, known_n = start_e, start_n
    else:
        known_e = _finite("known_end_easting_m", known_end_easting_m)
        known_n = _finite("known_end_northing_m", known_end_northing_m)
    denominator = (
        TRAVERSE_PRECISION_SCREEN[purpose]["min_precision_denominator"]
        if min_precision_denominator is None
        else _positive("min_precision_denominator",
                       min_precision_denominator))

    perimeter = sum(distance for _, distance in parsed)
    stations = []
    east, north = start_e, start_n
    cumulative = 0.0
    raw = []
    for bearing, distance in parsed:
        rad = math.radians(bearing)
        delta_e = distance * math.sin(rad)
        delta_n = distance * math.cos(rad)
        east += delta_e
        north += delta_n
        cumulative += distance
        raw.append((bearing, distance, delta_e, delta_n,
                    east, north, cumulative))
    misclosure_e = east - known_e
    misclosure_n = north - known_n
    linear_misclosure = math.hypot(misclosure_e, misclosure_n)
    for index, (bearing, distance, delta_e, delta_n,
                station_e, station_n, cum) in enumerate(raw, start=1):
        share = cum / perimeter
        correction_e = -misclosure_e * share
        correction_n = -misclosure_n * share
        stations.append({
            "station": index,
            "bearing_deg": _round(bearing, 6),
            "distance_m": distance,
            "delta_easting_m": _round(delta_e, 4),
            "delta_northing_m": _round(delta_n, 4),
            "cumulative_distance_m": _round(cum, 3),
            "unadjusted_easting_m": _round(station_e, 4),
            "unadjusted_northing_m": _round(station_n, 4),
            "correction_easting_m": _round(correction_e, 4),
            "correction_northing_m": _round(correction_n, 4),
            "adjusted_easting_m": _round(station_e + correction_e, 4),
            "adjusted_northing_m": _round(station_n + correction_n, 4),
        })
    # Below a nanometre the "misclosure" is floating-point dust
    # from sin/cos of cardinal bearings, not an observation.
    exact = linear_misclosure <= 1e-9
    precision_denominator = (None if exact
                             else perimeter / linear_misclosure)
    max_allowable = perimeter / denominator
    passes = linear_misclosure <= max_allowable + 1e-12
    if exact:
        rating = "exact_closure_check_for_constructed_numbers"
    elif passes:
        rating = "within_precision_screen"
    else:
        rating = "exceeds_precision_screen_reobserve"
    return {
        "legs": len(parsed),
        "closed_loop": bool(closed_loop),
        "purpose": purpose,
        "start_easting_m": start_e,
        "start_northing_m": start_n,
        "known_end_easting_m": known_e,
        "known_end_northing_m": known_n,
        "computed_end_easting_m": _round(east, 4),
        "computed_end_northing_m": _round(north, 4),
        "perimeter_m": _round(perimeter, 3),
        "misclosure_easting_m": _round(misclosure_e, 4),
        "misclosure_northing_m": _round(misclosure_n, 4),
        "linear_misclosure_m": _round(linear_misclosure, 4),
        "relative_precision_denominator": (
            None if precision_denominator is None
            else _round(precision_denominator, 3)),
        "min_precision_denominator": denominator,
        "max_allowable_misclosure_m": _round(max_allowable, 4),
        "passes_screen": bool(passes),
        "stations": stations,
        "rating": rating,
        "screening_only": True,
    }


# ---------------------------------------------------------------- levelling
def _staff_reading(name, value):
    return _nonnegative(name, value)


def _intermediate_reading(entry):
    if isinstance(entry, dict):
        _require("point" in entry and "reading_m" in entry,
                 "intermediate reading dict needs point and reading_m")
        point = entry["point"]
        reading = entry["reading_m"]
    else:
        _require(isinstance(entry, (list, tuple)) and len(entry) == 2,
                 "intermediate reading must be a (point, reading_m) "
                 "pair or a dict")
        point, reading = entry
    _require(isinstance(point, str) and point,
             "intermediate point label must be a non-empty string")
    return point, _staff_reading("intermediate reading_m", reading)


def levelling_reduction(setups, start_reduced_level_m,
                        known_end_reduced_level_m=None,
                        start_point="BM_START", end_point="BM_END",
                        levelling_class="setting_out",
                        closure_coefficient_mm_per_sqrt_km=None,
                        total_distance_km=None):
    """Reduce a differential levelling run (HPC + rise-and-fall).

    ``setups`` is a list of instrument setups, each a dict with
    ``backsight_m`` and ``foresight_m`` staff readings, an
    optional ``point`` label for the foresight (change) point,
    optional ``intermediate_readings`` -- ``(point, reading_m)``
    pairs observed from the same setup -- and an optional
    ``distance_m`` for the setup length.  Reduction is by height
    of collimation (HPC = RL + backsight; every other RL from
    that setup is HPC minus its reading), cross-checked by
    rise-and-fall: sum of rises minus sum of falls, and sum of
    backsights minus sum of foresights, must both equal last RL
    minus first RL.  The arithmetic check is reported, because a
    level book that does not check is wrong however plausible
    the levels look.

    With ``known_end_reduced_level_m`` the misclosure (computed
    minus known) is screened against the stated allowance
    ``coefficient * sqrt(distance_km)`` mm from
    :data:`LEVELLING_CLOSURE_COEFFICIENT_MM_PER_SQRT_KM` for
    ``levelling_class`` (or an explicit coefficient).  Run
    distance comes from ``total_distance_km`` if given, else
    from the setup distances if every setup states one; with
    neither, the misclosure is reported but not screened --
    inventing a distance to manufacture a pass would be worse
    than admitting the screen cannot run.  The correction is
    distributed in proportion to cumulative distance (equal
    shares per setup when distances are unknown; intermediate
    points take the fraction at the middle of their setup, a
    stated approximation).  Adjusted final RL equals the known
    end by construction; the misclosure is the evidence.
    """
    _require(isinstance(setups, (list, tuple)) and setups,
             "setups must be a non-empty list or tuple")
    _require(isinstance(start_point, str) and start_point,
             "start_point must be a non-empty string")
    _require(isinstance(end_point, str) and end_point,
             "end_point must be a non-empty string")
    _require(isinstance(levelling_class, str)
             and levelling_class
             in LEVELLING_CLOSURE_COEFFICIENT_MM_PER_SQRT_KM,
             "levelling_class must be one of "
             f"{tuple(LEVELLING_CLOSURE_COEFFICIENT_MM_PER_SQRT_KM)}")
    start_rl = _finite("start_reduced_level_m", start_reduced_level_m)
    known_end = (None if known_end_reduced_level_m is None
                 else _finite("known_end_reduced_level_m",
                              known_end_reduced_level_m))
    coefficient = (
        LEVELLING_CLOSURE_COEFFICIENT_MM_PER_SQRT_KM[levelling_class]
        if closure_coefficient_mm_per_sqrt_km is None
        else _positive("closure_coefficient_mm_per_sqrt_km",
                       closure_coefficient_mm_per_sqrt_km))
    stated_total_km = (None if total_distance_km is None
                       else _positive("total_distance_km",
                                      total_distance_km))

    parsed = []
    for index, setup in enumerate(setups):
        _require(isinstance(setup, dict),
                 "each levelling setup must be a dict")
        _require("backsight_m" in setup and "foresight_m" in setup,
                 "each setup needs backsight_m and foresight_m")
        point = setup.get("point")
        if point is not None:
            _require(isinstance(point, str) and point,
                     "setup point label must be a non-empty string")
        intermediates = [_intermediate_reading(entry) for entry in
                         setup.get("intermediate_readings", [])]
        distance = setup.get("distance_m")
        parsed.append({
            "backsight_m": _staff_reading("backsight_m",
                                          setup["backsight_m"]),
            "foresight_m": _staff_reading("foresight_m",
                                          setup["foresight_m"]),
            "point": point,
            "intermediates": intermediates,
            "distance_m": (None if distance is None
                           else _positive("setup distance_m",
                                          distance)),
            "index": index,
        })

    all_distances = all(setup["distance_m"] is not None
                        for setup in parsed)
    setup_distance_m = (sum(setup["distance_m"] for setup in parsed)
                        if all_distances else None)
    if stated_total_km is not None:
        run_distance_km = stated_total_km
    elif setup_distance_m is not None:
        run_distance_km = setup_distance_m / 1000.0
    else:
        run_distance_km = None

    # Fraction of the run completed at the end of each setup, for
    # distributing any closure correction.
    end_fractions = []
    if all_distances:
        cumulative = 0.0
        for setup in parsed:
            cumulative += setup["distance_m"]
            end_fractions.append(cumulative / setup_distance_m)
    else:
        end_fractions = [(i + 1) / len(parsed)
                         for i in range(len(parsed))]

    points = [{
        "point": start_point,
        "type": "start",
        "reading_m": None,
        "height_of_collimation_m": None,
        "reduced_level_m": _round(start_rl, 4),
        "_fraction": 0.0,
    }]
    rl = start_rl
    sum_bs = sum_fs = sum_rise = sum_fall = 0.0
    for setup in parsed:
        hpc = rl + setup["backsight_m"]
        sum_bs += setup["backsight_m"]
        sum_fs += setup["foresight_m"]
        previous_reading = setup["backsight_m"]
        start_fraction = (0.0 if setup["index"] == 0
                          else end_fractions[setup["index"] - 1])
        mid_fraction = (start_fraction
                        + end_fractions[setup["index"]]) / 2.0
        for label, reading in setup["intermediates"]:
            change = previous_reading - reading
            if change >= 0:
                sum_rise += change
            else:
                sum_fall += -change
            previous_reading = reading
            points.append({
                "point": label,
                "type": "intermediate",
                "reading_m": reading,
                "height_of_collimation_m": _round(hpc, 4),
                "reduced_level_m": _round(hpc - reading, 4),
                "_fraction": mid_fraction,
            })
        change = previous_reading - setup["foresight_m"]
        if change >= 0:
            sum_rise += change
        else:
            sum_fall += -change
        rl = hpc - setup["foresight_m"]
        is_last = setup["index"] == len(parsed) - 1
        label = setup["point"] or (end_point if is_last
                                   else f"CP{setup['index'] + 1}")
        points.append({
            "point": label,
            "type": "end" if is_last else "change_point",
            "reading_m": setup["foresight_m"],
            "height_of_collimation_m": _round(hpc, 4),
            "reduced_level_m": _round(rl, 4),
            "_fraction": end_fractions[setup["index"]],
        })

    computed_end = rl
    arithmetic_check = (sum_bs - sum_fs) - (computed_end - start_rl)
    rise_fall_check = (sum_rise - sum_fall) - (computed_end - start_rl)
    misclosure = (None if known_end is None
                  else computed_end - known_end)
    allowable_mm = (None if run_distance_km is None
                    else coefficient * math.sqrt(run_distance_km))
    if misclosure is None:
        passes = None
        rating = "no_known_end_level_closure_not_checked"
    elif allowable_mm is None:
        passes = None
        rating = "misclosure_reported_no_distance_to_screen"
    else:
        passes = abs(misclosure * 1000.0) <= allowable_mm + 1e-9
        rating = ("within_levelling_screen" if passes
                  else "exceeds_levelling_screen_relevel")
    for point in points:
        if misclosure is None:
            correction = None
            adjusted = None
        else:
            correction = -misclosure * point["_fraction"]
            adjusted = point["reduced_level_m"] + correction
        point["correction_m"] = (None if correction is None
                                 else _round(correction, 4))
        point["adjusted_reduced_level_m"] = (
            None if adjusted is None else _round(adjusted, 4))
        del point["_fraction"]
    return {
        "setups": len(parsed),
        "start_point": start_point,
        "end_point": points[-1]["point"],
        "start_reduced_level_m": start_rl,
        "computed_end_reduced_level_m": _round(computed_end, 4),
        "known_end_reduced_level_m": known_end,
        "sum_backsights_m": _round(sum_bs, 4),
        "sum_foresights_m": _round(sum_fs, 4),
        "sum_rises_m": _round(sum_rise, 4),
        "sum_falls_m": _round(sum_fall, 4),
        "arithmetic_check_m": _round(arithmetic_check, 6),
        "rise_fall_check_m": _round(rise_fall_check, 6),
        "run_distance_km": (None if run_distance_km is None
                            else _round(run_distance_km, 4)),
        "misclosure_m": (None if misclosure is None
                         else _round(misclosure, 4)),
        "misclosure_mm": (None if misclosure is None
                          else _round(misclosure * 1000.0, 2)),
        "allowable_misclosure_mm": (None if allowable_mm is None
                                    else _round(allowable_mm, 2)),
        "closure_coefficient_mm_per_sqrt_km": coefficient,
        "levelling_class": levelling_class,
        "passes_screen": passes,
        "points": points,
        "rating": rating,
        "screening_only": True,
    }


def setting_out_staff_reading(height_of_collimation_m,
                              design_reduced_level_m,
                              ground_reduced_level_m=None,
                              staff_length_m=None):
    """Staff reading that sets a design level from one setup.

    Required reading is HPC minus design RL: raise or lower the
    staff (or the peg) until the instrument reads exactly that.
    A negative required reading means the design level is above
    the line of collimation -- no staff position fixes that; the
    instrument must move or be raised, and the screen says so
    instead of returning a number to chase.  With a ground RL,
    cut/fill is design minus ground (positive = fill needed).
    With a staff length, a required reading beyond the top of
    the staff is likewise flagged infeasible from this setup.
    """
    hpc = _finite("height_of_collimation_m", height_of_collimation_m)
    design = _finite("design_reduced_level_m", design_reduced_level_m)
    ground = (None if ground_reduced_level_m is None
              else _finite("ground_reduced_level_m",
                           ground_reduced_level_m))
    staff = (None if staff_length_m is None
             else _positive("staff_length_m", staff_length_m))
    required = hpc - design
    feasible = required >= 0 and (staff is None or required <= staff)
    if required < 0:
        rating = "design_above_collimation_move_or_raise_instrument"
    elif staff is not None and required > staff:
        rating = "reading_beyond_staff_length_move_instrument"
    else:
        rating = "settable_from_this_setup"
    cut_fill = None if ground is None else design - ground
    return {
        "height_of_collimation_m": hpc,
        "design_reduced_level_m": design,
        "required_staff_reading_m": _round(required, 4),
        "ground_reduced_level_m": ground,
        "cut_fill_m": (None if cut_fill is None
                       else _round(cut_fill, 4)),
        "cut_or_fill": (None if cut_fill is None
                        else "fill" if cut_fill > 0
                        else "cut" if cut_fill < 0 else "at_grade"),
        "staff_length_m": staff,
        "feasible_from_this_setup": bool(feasible),
        "rating": rating,
        "screening_only": True,
    }


def two_peg_test(distance_between_pegs_m,
                 reading_a_midway_m, reading_b_midway_m,
                 reading_a_near_m, reading_b_near_m,
                 allowable_error_mm=None):
    """Two-peg collimation test for a level instrument.

    Two pegs A and B: from the midpoint the collimation error
    affects both readings equally, so (reading A - reading B)
    there is the true level difference (RL_B - RL_A).  From near
    A, the same difference is the apparent one; apparent minus
    true is the collimation error accumulated over the peg
    spacing, and the corrected far reading is the observed
    reading B plus that error.  The collimation angle is
    atan(error / spacing) -- the number that decides whether
    equal backsight/foresight lengths will cancel the error in
    practice or whether the instrument goes for adjustment.
    ``allowable_error_mm`` is the stated screen over the peg
    spacing; without it the error is reported unscreened.
    """
    spacing = _positive("distance_between_pegs_m",
                        distance_between_pegs_m)
    a_mid = _staff_reading("reading_a_midway_m", reading_a_midway_m)
    b_mid = _staff_reading("reading_b_midway_m", reading_b_midway_m)
    a_near = _staff_reading("reading_a_near_m", reading_a_near_m)
    b_near = _staff_reading("reading_b_near_m", reading_b_near_m)
    allowable = (None if allowable_error_mm is None
                 else _positive("allowable_error_mm",
                                allowable_error_mm))
    true_difference = a_mid - b_mid
    apparent_difference = a_near - b_near
    error = apparent_difference - true_difference
    angle_arcsec = math.degrees(math.atan(error / spacing)) * 3600.0
    passes = (None if allowable is None
              else abs(error * 1000.0) <= allowable + 1e-9)
    if passes is None:
        rating = "collimation_error_reported_unscreened"
    elif passes:
        rating = "within_collimation_screen"
    else:
        rating = "exceeds_collimation_screen_adjust_instrument"
    return {
        "distance_between_pegs_m": spacing,
        "true_level_difference_m": _round(true_difference, 4),
        "apparent_level_difference_m": _round(apparent_difference, 4),
        "collimation_error_m": _round(error, 4),
        "collimation_error_mm": _round(error * 1000.0, 2),
        "collimation_angle_arcsec": _round(angle_arcsec, 2),
        "corrected_reading_b_near_m": _round(b_near + error, 4),
        "allowable_error_mm": allowable,
        "passes_screen": passes,
        "rating": rating,
        "screening_only": True,
    }


# ------------------------------------------------------- curve setting out
def circular_curve_setting_out(radius_m, deflection_angle_deg,
                               peg_interval_m=20.0,
                               tangent_point_chainage_m=None,
                               direction="right"):
    """Setting-out data for a simple circular road curve.

    From radius R and total deflection angle (the change in
    direction between the two straights, in (0, 180) degrees):
    tangent length ``R*tan(delta/2)``, curve length
    ``R*delta`` (radians), long chord ``2*R*sin(delta/2)``, mid
    ordinate ``R*(1-cos(delta/2))`` and external distance
    ``R*(sec(delta/2)-1)``.

    Pegs are tabled at ``peg_interval_m`` of arc from the tangent
    point (TP), with a final peg exactly at the end of curve
    even when the interval does not divide the curve length.
    Each peg carries the three ways a crew actually sets it:
    deflection angle from the tangent at TP (half the central
    angle, ``arc/(2R)``) with the chord from the previous peg
    for theodolite-and-tape work; coordinates relative to TP
    (``x`` along the tangent, signed lateral offset, positive
    right for a right-hand curve) for total-station work; and
    offset from the long chord for tape-only checking.  The
    chord is always shorter than the arc it replaces -- tabled
    explicitly, because taping arc lengths as chords is a
    classic setting-out blunder that walks every peg long.
    """
    radius = _positive("radius_m", radius_m)
    deflection = _finite("deflection_angle_deg", deflection_angle_deg)
    _require(0 < deflection < 180,
             "deflection_angle_deg must be in (0, 180)")
    interval = _positive("peg_interval_m", peg_interval_m)
    tp_chainage = (None if tangent_point_chainage_m is None
                   else _finite("tangent_point_chainage_m",
                                tangent_point_chainage_m))
    _require(direction in ("right", "left"),
             "direction must be 'right' or 'left'")
    sign = 1.0 if direction == "right" else -1.0
    delta_rad = math.radians(deflection)
    tangent_length = radius * math.tan(delta_rad / 2.0)
    curve_length = radius * delta_rad
    long_chord = 2.0 * radius * math.sin(delta_rad / 2.0)
    mid_ordinate = radius * (1.0 - math.cos(delta_rad / 2.0))
    external = radius * (1.0 / math.cos(delta_rad / 2.0) - 1.0)
    end_x = radius * math.sin(delta_rad)
    end_y = radius * (1.0 - math.cos(delta_rad))

    arcs = []
    arc = 0.0
    while arc < curve_length - 1e-9:
        arcs.append(arc)
        arc += interval
    arcs.append(curve_length)
    pegs = []
    previous_arc = None
    for arc_distance in arcs:
        theta = arc_distance / radius
        x = radius * math.sin(theta)
        y = radius * (1.0 - math.cos(theta))
        # Perpendicular distance from the long-chord line TP->EP.
        chord_offset = abs(end_x * y - end_y * x) / long_chord
        chord_from_previous = (
            None if previous_arc is None
            else 2.0 * radius
            * math.sin((arc_distance - previous_arc) / (2.0 * radius)))
        pegs.append({
            "arc_from_tangent_point_m": _round(arc_distance, 3),
            "chainage_m": (None if tp_chainage is None
                           else _round(tp_chainage + arc_distance, 3)),
            "central_angle_deg": _round(math.degrees(theta), 6),
            "deflection_angle_from_tangent_deg": _round(
                math.degrees(theta) / 2.0, 6),
            "chord_from_previous_peg_m": (
                None if chord_from_previous is None
                else _round(chord_from_previous, 4)),
            "chord_from_tangent_point_m": _round(
                2.0 * radius * math.sin(theta / 2.0), 4),
            "x_along_tangent_m": _round(x, 4),
            "lateral_offset_m": _round(sign * y, 4),
            "offset_from_tangent_m": _round(y, 4),
            "offset_from_long_chord_m": _round(chord_offset, 4),
        })
        previous_arc = arc_distance
    return {
        "radius_m": radius,
        "deflection_angle_deg": deflection,
        "direction": direction,
        "peg_interval_m": interval,
        "tangent_length_m": _round(tangent_length, 4),
        "curve_length_m": _round(curve_length, 4),
        "long_chord_m": _round(long_chord, 4),
        "mid_ordinate_m": _round(mid_ordinate, 4),
        "external_distance_m": _round(external, 4),
        "tangent_point_chainage_m": tp_chainage,
        "end_of_curve_chainage_m": (
            None if tp_chainage is None
            else _round(tp_chainage + curve_length, 3)),
        "pegs": pegs,
        "rating": "setting_out_table_calculated",
        "screening_only": True,
    }


def curve_offset_from_tangent(radius_m, distance_along_tangent_m):
    """Exact offset from tangent to a circular curve at distance x.

    ``y = R - sqrt(R^2 - x^2)`` for x in [0, R], reported beside
    the field approximation ``x^2/(2R)`` and its error: the
    approximation is excellent for x small against R and quietly
    wrong as x approaches R, which is exactly where a crew
    stretching offsets along a flat curve needs the warning.
    Also gives the arc distance and deflection angle to the same
    point, so offset and deflection setting out can be checked
    against each other.
    """
    radius = _positive("radius_m", radius_m)
    x = _nonnegative("distance_along_tangent_m",
                     distance_along_tangent_m)
    _require(x <= radius,
             "distance_along_tangent_m must be <= radius_m for an "
             "offset from the tangent to meet the curve")
    exact = radius - math.sqrt(radius ** 2 - x ** 2)
    approximate = x ** 2 / (2.0 * radius)
    theta = math.asin(x / radius)
    return {
        "radius_m": radius,
        "distance_along_tangent_m": x,
        "offset_exact_m": _round(exact, 4),
        "offset_approx_x2_over_2r_m": _round(approximate, 4),
        "approximation_error_m": _round(exact - approximate, 4),
        "arc_from_tangent_point_m": _round(radius * theta, 4),
        "deflection_angle_from_tangent_deg": _round(
            math.degrees(theta) / 2.0, 6),
        "screening_only": True,
    }


def distance_along_tangent_for_offset(radius_m, offset_m):
    """Inverse offset screen: x along tangent for a stated offset.

    ``x = sqrt(2*R*y - y^2)`` for offset y in [0, R].  This is
    the "how far along the straight before the curve has moved
    y metres away from it" question -- for clearing an obstacle,
    a boundary or an existing carriageway edge.
    """
    radius = _positive("radius_m", radius_m)
    offset = _nonnegative("offset_m", offset_m)
    _require(offset <= radius, "offset_m must be <= radius_m")
    x = math.sqrt(2.0 * radius * offset - offset ** 2)
    return {
        "radius_m": radius,
        "offset_m": offset,
        "distance_along_tangent_m": _round(x, 4),
        "screening_only": True,
    }


def max_chord_length_for_sagitta(radius_m, sagitta_tolerance_m):
    """Longest chord whose sagitta stays within a stated tolerance.

    The sagitta (mid-ordinate) of a chord c on radius R is
    ``R - sqrt(R^2 - (c/2)^2)``; inverting it exactly,
    ``c = 2*sqrt(2*R*t - t^2)`` for tolerance t.  This sizes peg
    spacing when the curve between pegs will be interpolated as
    straight chords -- machine guidance, string lines, kerb
    units -- so the built line never strays more than t from the
    design arc.  The common approximation ``sqrt(8*R*t)`` is
    reported beside the exact value; it always overstates the
    allowable chord slightly, i.e. in the unsafe direction.
    """
    radius = _positive("radius_m", radius_m)
    tolerance = _positive("sagitta_tolerance_m", sagitta_tolerance_m)
    _require(tolerance <= radius,
             "sagitta_tolerance_m must be <= radius_m")
    exact = 2.0 * math.sqrt(2.0 * radius * tolerance - tolerance ** 2)
    approximate = math.sqrt(8.0 * radius * tolerance)
    return {
        "radius_m": radius,
        "sagitta_tolerance_m": tolerance,
        "max_chord_length_m": _round(exact, 4),
        "max_chord_approx_sqrt_8rt_m": _round(approximate, 4),
        "screening_only": True,
    }


def radius_from_chord_and_mid_ordinate(chord_length_m, mid_ordinate_m):
    """Recover a curve radius from a taped chord and mid-ordinate.

    ``R = ((c/2)^2 + m^2) / (2*m)`` for the minor segment
    (mid-ordinate at most half the chord in this screen).  The
    field check on an existing curve -- a roundabout entry, a
    kerb return, an as-built alignment -- where the design
    radius is in doubt and a tape is what is available.  Small
    mid-ordinates make the recovered radius very sensitive to
    taping error, which the reported sensitivity states plainly:
    millimetres of mid-ordinate error per 10 m of radius.
    """
    chord = _positive("chord_length_m", chord_length_m)
    mid = _positive("mid_ordinate_m", mid_ordinate_m)
    _require(mid <= chord / 2.0,
             "mid_ordinate_m must be <= half the chord for the "
             "minor-segment screen")
    radius = ((chord / 2.0) ** 2 + mid ** 2) / (2.0 * mid)
    # dR/dm = (m^2 - (c/2)^2) / (2 m^2); invert for mm per 10 m.
    dr_dm = (mid ** 2 - (chord / 2.0) ** 2) / (2.0 * mid ** 2)
    sensitivity_mm_per_10m = (None if dr_dm == 0
                              else abs(10.0 / dr_dm) * 1000.0)
    return {
        "chord_length_m": chord,
        "mid_ordinate_m": mid,
        "radius_m": _round(radius, 4),
        "mid_ordinate_sensitivity_mm_per_10m_radius": (
            None if sensitivity_mm_per_10m is None
            else _round(sensitivity_mm_per_10m, 3)),
        "screening_only": True,
    }


# ------------------------------------------------- coordinate transformation
def helmert_2d_transform(points, translation_easting_m=0.0,
                         translation_northing_m=0.0, rotation_deg=0.0,
                         scale=1.0):
    """Apply a 2D Helmert (similarity) transformation to points.

    ``E' = tE + s*(cos(theta)*E - sin(theta)*N)``,
    ``N' = tN + s*(sin(theta)*E + cos(theta)*N)`` with theta
    measured anticlockwise in the (east, north) plane -- note
    this is the mathematical convention, opposite in sign to a
    bearing change, and confusing the two is a classic source of
    rotated setting-out.  A similarity preserves shape: distances
    scale by exactly ``scale`` and angles are unchanged, which
    is why it is the right model for local-grid to project-grid
    work and the wrong model where the two systems genuinely
    distort differently (that needs an affine or a projection,
    not a bigger hammer here).
    """
    parsed = _points("points", points)
    _require(parsed, "points must be non-empty")
    t_e = _finite("translation_easting_m", translation_easting_m)
    t_n = _finite("translation_northing_m", translation_northing_m)
    rotation = _finite("rotation_deg", rotation_deg)
    factor = _positive("scale", scale)
    rad = math.radians(rotation)
    a = factor * math.cos(rad)
    b = factor * math.sin(rad)
    transformed = [{
        "easting_m": _round(t_e + a * east - b * north, 4),
        "northing_m": _round(t_n + b * east + a * north, 4),
    } for east, north in parsed]
    return {
        "points": transformed,
        "translation_easting_m": t_e,
        "translation_northing_m": t_n,
        "rotation_deg": rotation,
        "rotation_arcsec": _round(rotation * 3600.0, 3),
        "scale": factor,
        "scale_ppm": _round((factor - 1.0) * 1e6, 3),
        "screening_only": True,
    }


def estimate_helmert_2d(source_points, target_points,
                        max_residual_m=None):
    """Least-squares Helmert parameters from common points.

    Fits translation, rotation and scale mapping source to
    target coordinates (closed-form centroid solution) and
    reports the residual at every common point.  The residuals
    are the point of the exercise: a similarity that fits three
    control points to millimetres and misses the fourth by
    200 mm has found a disturbed mark, a wrong point identity
    or a system that is not a similarity -- and distributing
    that miss silently into setting-out is how structures land
    in the wrong place.  Two points fit exactly by construction
    (four observations, four unknowns) and prove nothing; the
    rating says so.  ``max_residual_m`` is the stated screen
    for the largest residual.
    """
    source = _points("source_points", source_points)
    target = _points("target_points", target_points)
    _require(len(source) == len(target) and len(source) >= 2,
             "source_points and target_points must be the same "
             "length, at least 2")
    limit = (None if max_residual_m is None
             else _positive("max_residual_m", max_residual_m))
    n = len(source)
    src_e = sum(p[0] for p in source) / n
    src_n = sum(p[1] for p in source) / n
    tgt_e = sum(p[0] for p in target) / n
    tgt_n = sum(p[1] for p in target) / n
    denominator = sum((e - src_e) ** 2 + (nn - src_n) ** 2
                      for e, nn in source)
    _require(denominator > 0,
             "source_points must not all be the same point")
    a = sum((e - src_e) * (te - tgt_e) + (nn - src_n) * (tn - tgt_n)
            for (e, nn), (te, tn) in zip(source, target)) / denominator
    b = sum((e - src_e) * (tn - tgt_n) - (nn - src_n) * (te - tgt_e)
            for (e, nn), (te, tn) in zip(source, target)) / denominator
    scale = math.hypot(a, b)
    _require(scale > 0, "target_points collapse to a single point")
    rotation_deg = math.degrees(math.atan2(b, a))
    t_e = tgt_e - (a * src_e - b * src_n)
    t_n = tgt_n - (b * src_e + a * src_n)
    residuals = []
    for (e, nn), (te, tn) in zip(source, target):
        pred_e = t_e + a * e - b * nn
        pred_n = t_n + b * e + a * nn
        residuals.append({
            "source_easting_m": e,
            "source_northing_m": nn,
            "target_easting_m": te,
            "target_northing_m": tn,
            "predicted_easting_m": _round(pred_e, 4),
            "predicted_northing_m": _round(pred_n, 4),
            "residual_easting_m": _round(te - pred_e, 4),
            "residual_northing_m": _round(tn - pred_n, 4),
            "residual_m": _round(math.hypot(te - pred_e,
                                            tn - pred_n), 4),
        })
    residual_values = [r["residual_m"] for r in residuals]
    rms = math.sqrt(sum(v ** 2 for v in residual_values) / n)
    largest = max(residual_values)
    passes = None if limit is None else largest <= limit + 1e-9
    if n == 2:
        rating = "exact_fit_two_points_proves_nothing"
    elif passes is None:
        rating = "residuals_reported_unscreened"
    elif passes:
        rating = "within_residual_screen"
    else:
        rating = "exceeds_residual_screen_check_control"
    return {
        "common_points": n,
        "translation_easting_m": _round(t_e, 4),
        "translation_northing_m": _round(t_n, 4),
        "rotation_deg": _round(rotation_deg, 8),
        "rotation_arcsec": _round(rotation_deg * 3600.0, 3),
        "scale": _round(scale, 10),
        "scale_ppm": _round((scale - 1.0) * 1e6, 3),
        "residuals": residuals,
        "rms_residual_m": _round(rms, 4),
        "max_residual_m": _round(largest, 4),
        "max_residual_limit_m": limit,
        "passes_screen": passes,
        "rating": rating,
        "screening_only": True,
    }


def _latitude(name, value):
    lat = _finite(name, value)
    _require(-90.0 <= lat <= 90.0, f"{name} must be in [-90, 90]")
    return lat


def _longitude(name, value):
    lon = _finite(name, value)
    _require(-180.0 <= lon <= 180.0, f"{name} must be in [-180, 180]")
    return lon


def _wrap_longitude_deg(longitude_deg):
    return (longitude_deg + 180.0) % 360.0 - 180.0


def latlon_to_local_m(latitude_deg, longitude_deg,
                      reference_latitude_deg, reference_longitude_deg,
                      earth_radius_m=EARTH_RADIUS_M,
                      local_approx_limit_m=10000.0):
    """Approximate local (east, north) metres from lat/lon.

    Equirectangular tangent-plane approximation about a reference
    point: north is ``R * dlat``, east is
    ``R * cos(reference latitude) * dlon`` (longitude difference
    wrapped across the antimeridian).  Honest within a few
    kilometres of the reference for screening and sketch work;
    it is *not* a map projection, carries no datum shift, and
    the rating flags results beyond ``local_approx_limit_m``
    (default 10 km) where the approximation -- not the survey --
    becomes the error budget.
    """
    lat = _latitude("latitude_deg", latitude_deg)
    lon = _longitude("longitude_deg", longitude_deg)
    ref_lat = _latitude("reference_latitude_deg",
                        reference_latitude_deg)
    _require(abs(ref_lat) < 90.0,
             "reference_latitude_deg must not be a pole")
    ref_lon = _longitude("reference_longitude_deg",
                         reference_longitude_deg)
    radius = _positive("earth_radius_m", earth_radius_m)
    limit = _positive("local_approx_limit_m", local_approx_limit_m)
    east = (radius * math.cos(math.radians(ref_lat))
            * math.radians(_wrap_longitude_deg(lon - ref_lon)))
    north = radius * math.radians(lat - ref_lat)
    distance = math.hypot(east, north)
    return {
        "easting_m": _round(east, 4),
        "northing_m": _round(north, 4),
        "distance_from_reference_m": _round(distance, 4),
        "reference_latitude_deg": ref_lat,
        "reference_longitude_deg": ref_lon,
        "within_local_approx_limit": bool(distance <= limit),
        "rating": ("local_approximation"
                   if distance <= limit
                   else "beyond_local_approx_use_a_projection"),
        "screening_only": True,
    }


def local_m_to_latlon(easting_m, northing_m,
                      reference_latitude_deg, reference_longitude_deg,
                      earth_radius_m=EARTH_RADIUS_M,
                      local_approx_limit_m=10000.0):
    """Inverse of :func:`latlon_to_local_m`, same stated limits.

    Longitude is wrapped to [-180, 180).  A northing that walks
    off the pole raises rather than returning a latitude that
    does not exist.
    """
    east = _finite("easting_m", easting_m)
    north = _finite("northing_m", northing_m)
    ref_lat = _latitude("reference_latitude_deg",
                        reference_latitude_deg)
    _require(abs(ref_lat) < 90.0,
             "reference_latitude_deg must not be a pole")
    ref_lon = _longitude("reference_longitude_deg",
                         reference_longitude_deg)
    radius = _positive("earth_radius_m", earth_radius_m)
    limit = _positive("local_approx_limit_m", local_approx_limit_m)
    lat = ref_lat + math.degrees(north / radius)
    _require(-90.0 <= lat <= 90.0,
             "northing_m takes the point beyond a pole")
    lon = _wrap_longitude_deg(
        ref_lon + math.degrees(
            east / (radius * math.cos(math.radians(ref_lat)))))
    distance = math.hypot(east, north)
    return {
        "latitude_deg": _round(lat, 8),
        "longitude_deg": _round(lon, 8),
        "distance_from_reference_m": _round(distance, 4),
        "reference_latitude_deg": ref_lat,
        "reference_longitude_deg": ref_lon,
        "within_local_approx_limit": bool(distance <= limit),
        "rating": ("local_approximation"
                   if distance <= limit
                   else "beyond_local_approx_use_a_projection"),
        "screening_only": True,
    }


def combined_scale_factor(elevation_m=0.0,
                          projection_scale_factor=1.0,
                          earth_radius_m=EARTH_RADIUS_M):
    """Combined (grid/ground) scale factor at a stated elevation.

    ``projection_scale_factor * R / (R + elevation)``: distances
    measured on the ground at height shrink toward the ellipsoid
    by ``R/(R+h)`` before the projection scales them again.  At
    1,000 m elevation the elevation term alone is about
    -157 ppm -- 157 mm per kilometre -- which is setting-out
    money on a long alignment and the usual suspect when a total
    station and a GNSS grid distance disagree by a consistent
    ratio.  Elevation may be negative (below the ellipsoid) but
    not below -R.
    """
    elevation = _finite("elevation_m", elevation_m)
    radius = _positive("earth_radius_m", earth_radius_m)
    _require(elevation > -radius,
             "elevation_m must be greater than -earth_radius_m")
    projection = _positive("projection_scale_factor",
                           projection_scale_factor)
    elevation_factor = radius / (radius + elevation)
    combined = projection * elevation_factor
    return {
        "elevation_m": elevation,
        "projection_scale_factor": projection,
        "elevation_scale_factor": _round(elevation_factor, 10),
        "combined_scale_factor": _round(combined, 10),
        "combined_scale_ppm": _round((combined - 1.0) * 1e6, 3),
        "screening_only": True,
    }


def ground_grid_distance(ground_distance_m=None, grid_distance_m=None,
                         elevation_m=0.0, projection_scale_factor=1.0,
                         combined_scale_factor_value=None,
                         earth_radius_m=EARTH_RADIUS_M):
    """Convert one distance between ground and grid measure.

    Exactly one of ``ground_distance_m`` / ``grid_distance_m``
    is given; the other is computed with the combined scale
    factor (stated directly via ``combined_scale_factor_value``
    or built from elevation and projection factor by
    :func:`combined_scale_factor`).  Grid = ground * CSF.  The
    difference is reported in mm and ppm because that is the
    size of the argument on site: a consistent few centimetres
    over a few hundred metres is a scale factor, not a blunder,
    and chasing it as one wastes a shift.
    """
    _require((ground_distance_m is None) != (grid_distance_m is None),
             "give exactly one of ground_distance_m and "
             "grid_distance_m")
    if combined_scale_factor_value is None:
        csf = combined_scale_factor(
            elevation_m=elevation_m,
            projection_scale_factor=projection_scale_factor,
            earth_radius_m=earth_radius_m)["combined_scale_factor"]
    else:
        csf = _positive("combined_scale_factor_value",
                        combined_scale_factor_value)
    if ground_distance_m is not None:
        ground = _nonnegative("ground_distance_m", ground_distance_m)
        grid = ground * csf
    else:
        grid = _nonnegative("grid_distance_m", grid_distance_m)
        ground = grid / csf
    return {
        "ground_distance_m": _round(ground, 4),
        "grid_distance_m": _round(grid, 4),
        "difference_grid_minus_ground_m": _round(grid - ground, 4),
        "difference_mm": _round((grid - ground) * 1000.0, 2),
        "combined_scale_factor": csf,
        "combined_scale_ppm": _round((csf - 1.0) * 1e6, 3),
        "screening_only": True,
    }


# --------------------------------------------------------------------- GNSS
def gnss_baseline_accuracy(baseline_m, base_accuracy_mm=10.0, ppm=1.0):
    """Screen the classic ``a mm + b ppm`` GNSS accuracy statement.

    Accuracy grows linearly with baseline: ``a + b * baseline``
    with b in parts per million, so 1 ppm over 1 km is 1 mm.
    The defaults (10 mm + 1 ppm) are stated placeholders for a
    receiver specification to replace -- and a specification
    achieved under open sky with a short baseline says little
    about a long baseline in an urban canyon, which is why this
    feeds a screen rather than standing as a promise.
    """
    baseline = _nonnegative("baseline_m", baseline_m)
    base = _nonnegative("base_accuracy_mm", base_accuracy_mm)
    rate = _nonnegative("ppm", ppm)
    total_mm = base + rate * baseline / 1000.0
    return {
        "baseline_m": baseline,
        "base_accuracy_mm": base,
        "ppm": rate,
        "baseline_term_mm": _round(rate * baseline / 1000.0, 3),
        "accuracy_mm": _round(total_mm, 3),
        "accuracy_m": _round(total_mm / 1000.0, 6),
        "screening_only": True,
    }


def max_hdop_for_accuracy(target_horizontal_95_m, fix_type,
                          base_sigma_m=None, confidence_factor=2.0):
    """Inverse GNSS screen: HDOP a stated 95 % target can afford.

    Inverts the stated model ``95% radius = confidence_factor *
    HDOP * base_sigma`` (base sigma from
    :data:`GPS_FIX_BASE_SIGMA_M` unless overridden).  The answer
    is often the finding: autonomous positioning cannot reach
    setting-out accuracy at any HDOP a real sky offers, and no
    amount of waiting for better geometry changes the fix type
    the job needs.
    """
    target = _positive("target_horizontal_95_m",
                       target_horizontal_95_m)
    _require(isinstance(fix_type, str)
             and fix_type in GPS_FIX_BASE_SIGMA_M,
             f"fix_type must be one of {tuple(GPS_FIX_BASE_SIGMA_M)}")
    sigma = (GPS_FIX_BASE_SIGMA_M[fix_type] if base_sigma_m is None
             else _positive("base_sigma_m", base_sigma_m))
    factor = _positive("confidence_factor", confidence_factor)
    return {
        "target_horizontal_95_m": target,
        "fix_type": fix_type,
        "base_sigma_m": sigma,
        "confidence_factor": factor,
        "max_hdop": _round(target / (factor * sigma), 4),
        "screening_only": True,
    }


def gps_accuracy_screen(fix_type, hdop, satellites,
                        purpose="setting_out", vdop=None,
                        correction_age_s=None, baseline_m=None,
                        base_accuracy_mm=None, ppm=None,
                        observed_horizontal_rms_m=None,
                        base_sigma_m=None, confidence_factor=2.0,
                        max_hdop=None, min_satellites=None,
                        max_horizontal_95_m=None,
                        max_correction_age_s=None,
                        allowed_fix_types=None):
    """Screen a GNSS fix for a stated surveying purpose.

    The stated model: estimated horizontal RMS is
    ``HDOP * base_sigma`` for the fix type
    (:data:`GPS_FIX_BASE_SIGMA_M`, overridable), combined in
    quadrature with an ``a mm + b ppm`` baseline term when a
    baseline is stated, and the approximate 95 % radius is
    ``confidence_factor`` (default 2.0) times the RMS.  An
    ``observed_horizontal_rms_m`` from occupation checks on
    known points overrides optimism: the governing RMS is the
    larger of modelled and observed, because the sky the
    receiver actually saw outranks the brochure.

    The fix is then checked against :data:`GPS_ACCURACY_SCREEN`
    for ``purpose`` -- HDOP, satellite count, 95 % radius,
    allowed fix types and, where the purpose needs corrections,
    correction age.  Every check is reported individually with
    its limit; a required check whose input was not supplied
    (correction age for an RTK purpose, say) makes the rating
    ``insufficient_data`` rather than passing by omission.
    Individual limits can be overridden per call -- the project
    specification, where one exists, is the input.
    """
    _require(isinstance(fix_type, str)
             and fix_type in GPS_FIX_BASE_SIGMA_M,
             f"fix_type must be one of {tuple(GPS_FIX_BASE_SIGMA_M)}")
    _require(isinstance(purpose, str)
             and purpose in GPS_ACCURACY_SCREEN,
             f"purpose must be one of {tuple(GPS_ACCURACY_SCREEN)}")
    preset = GPS_ACCURACY_SCREEN[purpose]
    hdop_value = _positive("hdop", hdop)
    satellite_count = _whole("satellites", satellites)
    vdop_value = None if vdop is None else _positive("vdop", vdop)
    age = (None if correction_age_s is None
            else _nonnegative("correction_age_s", correction_age_s))
    observed = (None if observed_horizontal_rms_m is None
                else _nonnegative("observed_horizontal_rms_m",
                                  observed_horizontal_rms_m))
    sigma = (GPS_FIX_BASE_SIGMA_M[fix_type] if base_sigma_m is None
             else _positive("base_sigma_m", base_sigma_m))
    factor = _positive("confidence_factor", confidence_factor)

    baseline_accuracy_m = None
    if baseline_m is not None:
        baseline_accuracy_m = gnss_baseline_accuracy(
            baseline_m,
            base_accuracy_mm=(10.0 if base_accuracy_mm is None
                              else base_accuracy_mm),
            ppm=1.0 if ppm is None else ppm)["accuracy_m"]
    elif base_accuracy_mm is not None or ppm is not None:
        raise ValueError("base_accuracy_mm / ppm need baseline_m")

    modelled_rms = hdop_value * sigma
    if baseline_accuracy_m is not None:
        modelled_rms = math.hypot(modelled_rms, baseline_accuracy_m)
    governing_rms = (modelled_rms if observed is None
                     else max(modelled_rms, observed))
    radius_95 = factor * governing_rms

    hdop_limit = (preset["max_hdop"] if max_hdop is None
                  else _positive("max_hdop", max_hdop))
    satellite_limit = (preset["min_satellites"]
                       if min_satellites is None
                       else _whole("min_satellites", min_satellites))
    accuracy_limit = (preset["max_horizontal_95_m"]
                      if max_horizontal_95_m is None
                      else _positive("max_horizontal_95_m",
                                     max_horizontal_95_m))
    age_limit = (preset["max_correction_age_s"]
                 if max_correction_age_s is None
                 else _positive("max_correction_age_s",
                                max_correction_age_s))
    allowed = (preset["allowed_fix_types"]
               if allowed_fix_types is None else allowed_fix_types)
    _require(isinstance(allowed, (list, tuple)) and allowed
             and all(kind in GPS_FIX_BASE_SIGMA_M for kind in allowed),
             "allowed_fix_types must be a non-empty list of fix types")

    checks = {
        "fix_type_allowed": {
            "value": fix_type, "limit": list(allowed),
            "passes": fix_type in allowed},
        "hdop": {
            "value": hdop_value, "limit": hdop_limit,
            "passes": hdop_value <= hdop_limit + 1e-12},
        "satellites": {
            "value": satellite_count, "limit": satellite_limit,
            "passes": satellite_count >= satellite_limit},
        "horizontal_95_m": {
            "value": _round(radius_95, 4), "limit": accuracy_limit,
            "passes": radius_95 <= accuracy_limit + 1e-12},
        "correction_age_s": {
            "value": age, "limit": age_limit,
            "passes": (None if age_limit is None or age is None
                       else age <= age_limit + 1e-12)},
    }
    failed = [name for name, check in checks.items()
              if check["passes"] is False]
    missing = [name for name, check in checks.items()
               if check["passes"] is None
               and check["limit"] is not None]
    if failed:
        rating = "not_suitable_for_purpose"
        passes = False
    elif missing:
        rating = "insufficient_data"
        passes = False
    else:
        rating = "suitable_for_purpose"
        passes = True
    return {
        "purpose": purpose,
        "fix_type": fix_type,
        "hdop": hdop_value,
        "vdop": vdop_value,
        "satellites": satellite_count,
        "correction_age_s": age,
        "base_sigma_m": sigma,
        "modelled_horizontal_rms_m": _round(modelled_rms, 4),
        "observed_horizontal_rms_m": observed,
        "governing_horizontal_rms_m": _round(governing_rms, 4),
        "horizontal_95_m": _round(radius_95, 4),
        "baseline_accuracy_m": baseline_accuracy_m,
        "checks": checks,
        "failed_checks": failed,
        "missing_checks": missing,
        "passes_screen": bool(passes),
        "rating": rating,
        "screening_only": True,
    }


def gps_occupation_scatter(points, tolerance_m=None):
    """Scatter of repeated GNSS occupations of one point.

    The honest accuracy check: occupy a known point repeatedly
    (or one unknown point many times) and look at the spread,
    not the receiver's self-report.  Reports the mean position,
    population standard deviations east and north, radial RMS
    about the mean, the largest deviation, and -- with a stated
    ``tolerance_m`` -- how many occupations fall outside it.
    A tight cluster offset from the known point is a bias
    (datum, antenna height, wrong point), not precision, so
    where the known coordinates exist they should be compared
    with the mean reported here.
    """
    parsed = _points("points", points)
    _require(len(parsed) >= 2,
             "occupation scatter needs at least 2 points")
    tolerance = (None if tolerance_m is None
                 else _positive("tolerance_m", tolerance_m))
    n = len(parsed)
    mean_e = sum(p[0] for p in parsed) / n
    mean_n = sum(p[1] for p in parsed) / n
    deviations = [math.hypot(e - mean_e, nn - mean_n)
                  for e, nn in parsed]
    std_e = math.sqrt(sum((e - mean_e) ** 2 for e, _ in parsed) / n)
    std_n = math.sqrt(sum((nn - mean_n) ** 2 for _, nn in parsed) / n)
    radial_rms = math.sqrt(sum(d ** 2 for d in deviations) / n)
    outside = (None if tolerance is None
               else sum(1 for d in deviations if d > tolerance))
    passes = (None if tolerance is None
              else bool(radial_rms <= tolerance
                        and max(deviations) <= 2.0 * tolerance))
    return {
        "occupations": n,
        "mean_easting_m": _round(mean_e, 4),
        "mean_northing_m": _round(mean_n, 4),
        "std_easting_m": _round(std_e, 4),
        "std_northing_m": _round(std_n, 4),
        "radial_rms_m": _round(radial_rms, 4),
        "max_deviation_m": _round(max(deviations), 4),
        "deviations_m": [_round(d, 4) for d in deviations],
        "tolerance_m": tolerance,
        "occupations_outside_tolerance": outside,
        "passes_screen": passes,
        "rating": ("scatter_reported_unscreened" if tolerance is None
                   else "within_scatter_screen" if passes
                   else "exceeds_scatter_screen"),
        "screening_only": True,
    }
