"""Highway geometric design screening (Saudi/Gulf context).

Preliminary, educational models only -- NOT a substitute for the current
AASHTO *A Policy on Geometric Design of Highways and Streets* (the
"Green Book"), the Saudi Highway Design Manual / Ministry of Transport
standards, or a licensed design check.  Formulas are the standard
AASHTO-style textbook relations (Green Book ch. 3, "Elements of
Design") in metric units, with every default stated so it can be
replaced with the governing local value:

  * Horizontal curve: ``R = V^2 / (127 (e + f))`` with ``V`` in km/h,
    ``R`` in m, superelevation ``e`` and side-friction factor ``f`` as
    decimals.  Typical maximum ``e`` is 0.08 on rural highways (lower
    in urban areas); design ``f`` falls with speed (see
    ``SIDE_FRICTION_TABLE`` -- typical AASHTO-style values, verify
    against the current standard before designing).
  * Stopping sight distance (SSD): ``0.278 V t + V^2/(254 (a/g +/- G))``
    with perception-reaction time ``t = 2.5 s`` and comfortable
    deceleration ``a = 3.4 m/s^2`` (AASHTO design values), ``G`` the
    grade as a decimal (positive uphill, which shortens braking).
  * Crest vertical curves: eye height 1.08 m, object height 0.60 m.
    Sag curves: headlight height 0.60 m, beam angled 1 degree above
    horizontal.  ``K = L/A`` (m of curve per percent of grade change).
  * Superelevation runoff: ``Lr = w n1 e_d / Delta * b_w`` (AASHTO),
    ``Delta`` the maximum relative gradient between the edge of the
    travelled way and the axis of rotation.
  * Curve widening and grade compensation follow the Indian Roads
    Congress (IRC) textbook forms, widely used for preliminary design
    in the region; AASHTO instead tabulates widening by design vehicle
    swept path, so treat these as screening values.

Saudi context: design speeds of 100-140 km/h on expressways make the
``V^2`` terms dominate (radius, SSD, vertical-curve K all grow roughly
with speed squared); flat desert alignments are rarely geometry-
limited, while mountainous grades (e.g. Asir) and wadi crossings are
where grade compensation and sag/crest checks bite.  Sand deposition
does not change the geometry formulas but argues for not designing
friction/superelevation right at the limit.
"""

import math

__all__ = [
    "GRAVITY_M_S2",
    "REACTION_TIME_S",
    "DESIGN_DECELERATION_M_S2",
    "EYE_HEIGHT_M",
    "OBJECT_HEIGHT_M",
    "HEADLIGHT_HEIGHT_M",
    "HEADLIGHT_BEAM_DEG",
    "SIDE_FRICTION_TABLE",
    "MAX_RELATIVE_GRADIENT_TABLE",
    "design_side_friction",
    "min_curve_radius",
    "required_superelevation",
    "design_speed_for_radius",
    "horizontal_curve_elements",
    "degree_of_curve",
    "radius_from_degree_of_curve",
    "reaction_distance",
    "braking_distance",
    "stopping_sight_distance",
    "crest_k_value",
    "sag_k_value",
    "crest_vertical_curve_length",
    "sag_vertical_curve_length",
    "vertical_curve_length",
    "vertical_curve_elevation",
    "vertical_curve_extremum_distance",
    "max_relative_gradient",
    "superelevation_runoff",
    "tangent_runout",
    "transition_curve_length",
    "off_tracking",
    "curve_widening",
    "grade_compensation",
    "horizontal_sightline_offset",
]

GRAVITY_M_S2 = 9.81
REACTION_TIME_S = 2.5            # AASHTO perception-reaction time, s
DESIGN_DECELERATION_M_S2 = 3.4   # AASHTO comfortable deceleration, m/s^2
EYE_HEIGHT_M = 1.08              # AASHTO driver eye height, crest curves
OBJECT_HEIGHT_M = 0.60           # AASHTO object height, crest curves
HEADLIGHT_HEIGHT_M = 0.60        # AASHTO headlight height, sag curves
HEADLIGHT_BEAM_DEG = 1.0         # AASHTO upward beam angle, sag curves

# Typical AASHTO-style maximum design side-friction factors by design
# speed (km/h): f falls as speed rises because drivers accept less
# lateral acceleration at speed.  Preliminary values -- verify against
# the current Green Book / Saudi manual for real design.
SIDE_FRICTION_TABLE = {
    30: 0.20, 40: 0.17, 50: 0.16, 60: 0.15, 70: 0.14,
    80: 0.13, 90: 0.13, 100: 0.12, 110: 0.11, 120: 0.10, 130: 0.09,
}

# Typical AASHTO-style maximum relative gradient for superelevation
# runoff, percent, by design speed (km/h).  Flatter (smaller) at high
# speed so the edge of pavement does not twist too fast.  Preliminary.
MAX_RELATIVE_GRADIENT_TABLE = {
    30: 0.66, 40: 0.58, 50: 0.50, 60: 0.47, 70: 0.43,
    80: 0.40, 90: 0.38, 100: 0.35, 110: 0.33, 120: 0.31, 130: 0.30,
}

# AASHTO adjustment factor b_w for the number of lanes rotated when
# attaining superelevation (more lanes rotated -> longer runoff, but
# sub-linearly).  Interpolated between tabulated points.
_LANES_ROTATED_ADJUSTMENT = {
    1.0: 1.00, 1.5: 0.83, 2.0: 0.75, 2.5: 0.70, 3.0: 0.67,
}


def _num(name, value, *, allow_zero=False, signed=False):
    """Validate a finite real number (rejects bool/str/NaN/inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if signed:
        return float(value)
    if allow_zero:
        if value < 0:
            raise ValueError(f"{name} must be >= 0, got {value!r}")
    elif value <= 0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return float(value)


def _speed(speed_kmh):
    v = _num("speed_kmh", speed_kmh)
    if v > 200:
        raise ValueError(f"speed_kmh must be <= 200, got {speed_kmh!r}")
    return v


def _radius(radius_m):
    r = _num("radius_m", radius_m)
    if r > 100_000:
        raise ValueError(f"radius_m implausibly large, got {radius_m!r}")
    return r


def _superelevation(e, *, allow_zero=True):
    e = _num("superelevation", e, allow_zero=allow_zero)
    if e > 0.16:
        raise ValueError(
            f"superelevation must be <= 0.16 (16%), got {e!r}; "
            "pass a decimal rate, not a percent")
    return e


def _friction(f):
    f = _num("side_friction", f)
    if f > 0.40:
        raise ValueError(f"side_friction must be <= 0.40, got {f!r}")
    return f


def _grade_pct(name, value):
    g = _num(name, value, signed=True)
    if abs(g) > 20:
        raise ValueError(f"{name} must be within +/-20%, got {value!r}")
    return g


def _interp(table, x):
    """Linear interpolation on a {x: y} table, clamped at the ends."""
    xs = sorted(table)
    if x <= xs[0]:
        return table[xs[0]]
    if x >= xs[-1]:
        return table[xs[-1]]
    for lo, hi in zip(xs, xs[1:]):
        if lo <= x <= hi:
            frac = (x - lo) / (hi - lo)
            return table[lo] + frac * (table[hi] - table[lo])
    raise AssertionError("unreachable")  # pragma: no cover


# ---------------------------------------------------------------------------
# Horizontal alignment: radius, superelevation, friction
# ---------------------------------------------------------------------------

def design_side_friction(speed_kmh):
    """Typical maximum design side-friction factor ``f`` at a speed.

    Interpolates ``SIDE_FRICTION_TABLE`` (AASHTO-style values, clamped
    outside 30-130 km/h).  This is the *design* limit drivers are
    assumed to accept, well below the tyre-pavement friction actually
    available on dry pavement.
    """
    return round(_interp(SIDE_FRICTION_TABLE, _speed(speed_kmh)), 4)


def min_curve_radius(speed_kmh, superelevation=0.08, side_friction=None):
    """Minimum horizontal curve radius (m) for a design speed.

    AASHTO point-mass relation ``R = V^2 / (127 (e + f))`` (V km/h).
    ``side_friction=None`` uses :func:`design_side_friction`.  Example:
    100 km/h, e = 0.08, f = 0.12 gives R = 10000/(127*0.20) = 393.7 m,
    the familiar AASHTO ~394 m minimum at 100 km/h with 8% superelevation.
    """
    v = _speed(speed_kmh)
    e = _superelevation(superelevation)
    f = design_side_friction(v) if side_friction is None \
        else _friction(side_friction)
    return round(v * v / (127.0 * (e + f)), 1)


def required_superelevation(speed_kmh, radius_m, side_friction=None):
    """Superelevation rate ``e`` (decimal) a curve of radius ``R`` needs.

    Rearranged point-mass relation ``e = V^2/(127 R) - f``.  A negative
    result means the radius is so flat that normal crown suffices and
    no superelevation is needed; a result above ~0.08-0.12 means the
    radius is too sharp for the speed and should be increased rather
    than banking the road further.
    """
    v = _speed(speed_kmh)
    r = _radius(radius_m)
    f = design_side_friction(v) if side_friction is None \
        else _friction(side_friction)
    return round(v * v / (127.0 * r) - f, 4)


def design_speed_for_radius(radius_m, superelevation=0.08,
                            side_friction=None):
    """Design speed (km/h) a curve radius supports: ``V = sqrt(127 R (e+f))``.

    With ``side_friction=None`` the speed-dependent design friction is
    solved by fixed-point iteration (f itself depends on V).  Inverse
    of :func:`min_curve_radius`.
    """
    r = _radius(radius_m)
    e = _superelevation(superelevation)
    if side_friction is not None:
        f = _friction(side_friction)
        return round(math.sqrt(127.0 * r * (e + f)), 1)
    v = 80.0
    for _ in range(100):
        v_new = math.sqrt(127.0 * r * (e + design_side_friction(v)))
        if abs(v_new - v) < 1e-9:
            v = v_new
            break
        v = v_new
    return round(v, 1)


def horizontal_curve_elements(radius_m, deflection_angle_deg):
    """Simple circular curve elements for radius ``R`` and deflection ``D``.

    Standard relations (D = central/deflection angle, degrees):
    length ``L = pi R D/180``, tangent ``T = R tan(D/2)``, external
    distance ``E = R (sec(D/2) - 1)``, middle ordinate
    ``M = R (1 - cos(D/2))``, long chord ``C = 2 R sin(D/2)``.
    Deflection must be in (0, 180) degrees; at 180 the tangents are
    parallel and T/E blow up.
    """
    r = _radius(radius_m)
    d = _num("deflection_angle_deg", deflection_angle_deg)
    if d >= 180:
        raise ValueError(
            f"deflection_angle_deg must be < 180, got {deflection_angle_deg!r}")
    half = math.radians(d) / 2.0
    return {
        "radius_m": r,
        "deflection_angle_deg": d,
        "curve_length_m": round(math.pi * r * d / 180.0, 2),
        "tangent_length_m": round(r * math.tan(half), 2),
        "external_distance_m": round(r * (1.0 / math.cos(half) - 1.0), 2),
        "middle_ordinate_m": round(r * (1.0 - math.cos(half)), 2),
        "long_chord_m": round(2.0 * r * math.sin(half), 2),
    }


def degree_of_curve(radius_m, arc_length_m=100.0):
    """Degree of curve (degrees subtended by an ``arc_length_m`` arc).

    Arc definition: ``D = 180 * arc / (pi R)``; for the usual 100 m arc
    ``D = 5729.58 / R``.  Sharper curve = larger D.
    """
    r = _radius(radius_m)
    arc = _num("arc_length_m", arc_length_m)
    return round(180.0 * arc / (math.pi * r), 4)


def radius_from_degree_of_curve(degree, arc_length_m=100.0):
    """Radius (m) from degree of curve; inverse of :func:`degree_of_curve`."""
    d = _num("degree", degree)
    arc = _num("arc_length_m", arc_length_m)
    return round(180.0 * arc / (math.pi * d), 2)


def horizontal_sightline_offset(radius_m, sight_distance_m,
                                curve_length_m=None):
    """Clearance (m) needed inside a horizontal curve for sight distance.

    AASHTO horizontal sightline offset ``M = R (1 - cos(28.65 S / R))``
    (angle in degrees) when the sight distance ``S`` lies within the
    curve; if ``S`` exceeds the curve length ``L`` the sightline cuts
    across the tangents and
    ``M = R (1 - cos(28.65 L / R)) + ((S - L)/2) sin(28.65 L / R)``.
    This is the offset from the driver's path to the obstruction
    (barrier, cut slope, building) that must be kept clear -- the usual
    reason median barriers on sharp curves need setback.
    """
    r = _radius(radius_m)
    s = _num("sight_distance_m", sight_distance_m)
    if curve_length_m is None or s <= curve_length_m:
        return round(r * (1.0 - math.cos(s / (2.0 * r))), 2)
    length = _num("curve_length_m", curve_length_m)
    half_angle = length / (2.0 * r)  # radians; = 28.65 L/R in degrees
    return round(r * (1.0 - math.cos(half_angle))
                 + ((s - length) / 2.0) * math.sin(half_angle), 2)


# ---------------------------------------------------------------------------
# Sight distance
# ---------------------------------------------------------------------------

def reaction_distance(speed_kmh, reaction_time_s=REACTION_TIME_S):
    """Perception-reaction distance (m): ``0.278 V t`` (AASHTO, V km/h)."""
    v = _speed(speed_kmh)
    t = _num("reaction_time_s", reaction_time_s, allow_zero=True)
    return round(0.278 * v * t, 2)


def braking_distance(speed_kmh, deceleration_m_s2=DESIGN_DECELERATION_M_S2,
                     grade_pct=0.0):
    """Braking distance (m) to a stop: ``V^2 / (254 (a/g + G))``.

    ``grade_pct`` is signed: positive uphill assists braking (shorter
    distance), negative downhill lengthens it.  Raises if the downhill
    grade overwhelms the assumed deceleration (denominator <= 0) --
    in that regime this model says the vehicle cannot stop.
    """
    v = _speed(speed_kmh)
    a = _num("deceleration_m_s2", deceleration_m_s2)
    g = _grade_pct("grade_pct", grade_pct)
    denom = a / GRAVITY_M_S2 + g / 100.0
    if denom <= 0:
        raise ValueError(
            "downhill grade overwhelms deceleration: "
            f"a/g + G = {denom:.3f} <= 0, vehicle cannot stop in this model")
    return round(v * v / (254.0 * denom), 2)


def stopping_sight_distance(speed_kmh, reaction_time_s=REACTION_TIME_S,
                            deceleration_m_s2=DESIGN_DECELERATION_M_S2,
                            grade_pct=0.0):
    """Stopping sight distance SSD (m), AASHTO design model.

    ``SSD = 0.278 V t + V^2 / (254 (a/g + G))`` with defaults
    t = 2.5 s, a = 3.4 m/s^2.  Level-grade checks against AASHTO
    tabulated (rounded-up) values: 60 km/h -> ~82.6 m (table 85),
    80 -> ~128.3 (table 130), 100 -> ~183.1 (table 185),
    120 -> ~247.0 (table 250).  SSD is the sight distance that crest
    vertical curves and horizontal sightline offsets must provide.
    """
    return round(reaction_distance(speed_kmh, reaction_time_s)
                 + braking_distance(speed_kmh, deceleration_m_s2,
                                    grade_pct), 2)


# ---------------------------------------------------------------------------
# Vertical alignment
# ---------------------------------------------------------------------------

def _crest_constant(eye_height_m, object_height_m):
    eye = _num("eye_height_m", eye_height_m)
    obj = _num("object_height_m", object_height_m, allow_zero=True)
    # 200 (sqrt(h1) + sqrt(h2))^2; AASHTO heights give ~658.
    return 200.0 * (math.sqrt(eye) + math.sqrt(obj)) ** 2


def _sag_constant(sight_distance_m, headlight_height_m, beam_angle_deg):
    h = _num("headlight_height_m", headlight_height_m)
    beta = _num("beam_angle_deg", beam_angle_deg, allow_zero=True)
    # 200 (h + S tan(beta)); AASHTO values give ~120 + 3.5 S.
    return 200.0 * (h + sight_distance_m * math.tan(math.radians(beta)))


def crest_k_value(sight_distance_m, eye_height_m=EYE_HEIGHT_M,
                  object_height_m=OBJECT_HEIGHT_M):
    """Design K (m per % grade change) for a crest curve: ``K = S^2/658``.

    With AASHTO eye/object heights the denominator is
    ``200 (sqrt(1.08) + sqrt(0.60))^2 ~= 658``.  Curve length by the
    K method is ``L = K A``; this is the AASHTO design-control form.
    """
    s = _num("sight_distance_m", sight_distance_m)
    return round(s * s / _crest_constant(eye_height_m, object_height_m), 2)


def sag_k_value(sight_distance_m, headlight_height_m=HEADLIGHT_HEIGHT_M,
                beam_angle_deg=HEADLIGHT_BEAM_DEG):
    """Design K (m per % grade change) for a sag curve.

    ``K = S^2 / (200 (h + S tan(beta))) ~= S^2 / (120 + 3.5 S)`` with
    AASHTO headlight height/beam angle.  ``L = K A`` by the K method.
    """
    s = _num("sight_distance_m", sight_distance_m)
    return round(s * s / _sag_constant(s, headlight_height_m,
                                       beam_angle_deg), 2)


def crest_vertical_curve_length(grade_change_pct, sight_distance_m,
                                eye_height_m=EYE_HEIGHT_M,
                                object_height_m=OBJECT_HEIGHT_M):
    """Exact minimum crest curve length (m) providing sight distance S.

    AASHTO piecewise relations with ``A = |g2 - g1|`` in percent and
    ``C = 200 (sqrt(h1) + sqrt(h2))^2 ~= 658``:
    ``L = A S^2 / C`` when S < L, else ``L = 2S - C/A``.  For small A
    the second branch can go negative, meaning the grade change is so
    gentle that sight distance is available with (almost) no curve;
    the result is clamped at 0.  Design practice usually applies the
    more conservative ``L = K A`` (see :func:`vertical_curve_length`),
    which coincides with this formula when A is large.
    """
    a = abs(_num("grade_change_pct", grade_change_pct, signed=True))
    if a > 40:
        raise ValueError(f"grade_change_pct implausible, got {a!r}")
    s = _num("sight_distance_m", sight_distance_m)
    if a == 0:
        return 0.0
    c = _crest_constant(eye_height_m, object_height_m)
    length = a * s * s / c
    if length <= s:  # S >= L regime
        length = 2.0 * s - c / a
    return round(max(0.0, length), 2)


def sag_vertical_curve_length(grade_change_pct, sight_distance_m,
                              headlight_height_m=HEADLIGHT_HEIGHT_M,
                              beam_angle_deg=HEADLIGHT_BEAM_DEG):
    """Exact minimum sag curve length (m) for headlight sight distance S.

    AASHTO piecewise relations with ``A = |g2 - g1|`` in percent and
    ``C = 200 (h + S tan(beta)) ~= 120 + 3.5 S``:
    ``L = A S^2 / C`` when S < L, else ``L = 2S - C/A``, clamped at 0
    for very gentle grade changes.  See
    :func:`crest_vertical_curve_length` for the K-method caveat.
    """
    a = abs(_num("grade_change_pct", grade_change_pct, signed=True))
    if a > 40:
        raise ValueError(f"grade_change_pct implausible, got {a!r}")
    s = _num("sight_distance_m", sight_distance_m)
    if a == 0:
        return 0.0
    c = _sag_constant(s, headlight_height_m, beam_angle_deg)
    length = a * s * s / c
    if length <= s:  # S >= L regime
        length = 2.0 * s - c / a
    return round(max(0.0, length), 2)


def vertical_curve_length(g1_pct, g2_pct, sight_distance_m,
                          design_speed_kmh=None, curve_type="auto"):
    """Design length of a vertical curve between grades g1 and g2 (%).

    ``curve_type`` is ``"crest"`` (grades flatten/fall away, g2 < g1),
    ``"sag"`` (valley, g2 > g1), or ``"auto"`` to infer from the
    grades.  Returns the grade change ``A = |g2 - g1|``, the exact
    sight-distance minimum, the AASHTO K-method length ``L = K A``
    (the usual design control; >= the exact minimum, equal when A is
    large), and -- if a design speed is given -- the general minimum
    ``L = 0.6 V`` (m, V km/h, AASHTO rule of thumb) and, for sags, the
    comfort length ``L = A V^2 / 395`` (limits vertical acceleration
    to ~0.3 m/s^2).  ``recommended_length_m`` is the largest of the
    applicable controls, or 0 when there is no grade change.
    """
    g1 = _grade_pct("g1_pct", g1_pct)
    g2 = _grade_pct("g2_pct", g2_pct)
    s = _num("sight_distance_m", sight_distance_m)
    if curve_type not in ("auto", "crest", "sag"):
        raise ValueError(
            f"curve_type must be 'auto', 'crest' or 'sag', got {curve_type!r}")
    kind = curve_type
    if kind == "auto":
        kind = "sag" if g2 > g1 else "crest"
    a = abs(g2 - g1)
    if kind == "crest":
        k = crest_k_value(s)
        exact = crest_vertical_curve_length(a, s)
        by_k = round(a * s * s / _crest_constant(EYE_HEIGHT_M,
                                                 OBJECT_HEIGHT_M), 2)
    else:
        k = sag_k_value(s)
        exact = sag_vertical_curve_length(a, s)
        by_k = round(a * s * s / _sag_constant(s, HEADLIGHT_HEIGHT_M,
                                               HEADLIGHT_BEAM_DEG), 2)
    min_general = comfort = None
    if design_speed_kmh is not None:
        v = _speed(design_speed_kmh)
        min_general = round(0.6 * v, 2)
        if kind == "sag":
            comfort = round(a * v * v / 395.0, 2)
    if a == 0:
        recommended = 0.0
    else:
        recommended = max([by_k] + [x for x in (min_general, comfort)
                                    if x is not None])
    return {
        "curve_type": kind,
        "grade_change_pct": round(a, 3),
        "k_value_m_per_pct": k,
        "length_sight_exact_m": exact,
        "length_by_k_m": by_k,
        "length_min_general_m": min_general,
        "length_comfort_m": comfort,
        "recommended_length_m": round(recommended, 2),
    }


def vertical_curve_elevation(pvc_elevation_m, g1_pct, g2_pct, length_m,
                             distance_from_pvc_m):
    """Elevation (m) on a parabolic vertical curve at distance x from PVC.

    Parabola through the point of vertical curvature (PVC):
    ``y = y_pvc + (g1/100) x + ((g2 - g1)/(200 L)) x^2``, grades in
    percent, x in [0, L].  At x = L this returns the PVT elevation
    ``y_pvc + (g1 + g2)/200 * L`` (mean grade times length).
    """
    y0 = _num("pvc_elevation_m", pvc_elevation_m, signed=True)
    g1 = _grade_pct("g1_pct", g1_pct)
    g2 = _grade_pct("g2_pct", g2_pct)
    length = _num("length_m", length_m)
    x = _num("distance_from_pvc_m", distance_from_pvc_m, allow_zero=True)
    if x > length:
        raise ValueError(
            f"distance_from_pvc_m {x} beyond curve length {length}")
    return round(y0 + (g1 / 100.0) * x
                 + ((g2 - g1) / (200.0 * length)) * x * x, 3)


def vertical_curve_extremum_distance(g1_pct, g2_pct, length_m):
    """Distance from PVC (m) to the high point (crest) or low point (sag).

    Grade varies linearly along the parabola, reaching zero at
    ``x = -g1 L / (g2 - g1)``.  Returns None when the zero-grade point
    falls outside the curve (grades of the same sign: the curve is
    monotonic, extremum at an end) or there is no grade change.
    """
    g1 = _grade_pct("g1_pct", g1_pct)
    g2 = _grade_pct("g2_pct", g2_pct)
    length = _num("length_m", length_m)
    if g2 == g1:
        return None
    x = -g1 * length / (g2 - g1)
    if x < 0 or x > length:
        return None
    return round(x, 2)


# ---------------------------------------------------------------------------
# Superelevation transition
# ---------------------------------------------------------------------------

def max_relative_gradient(design_speed_kmh):
    """Maximum relative gradient (%) for superelevation runoff at a speed.

    Interpolates ``MAX_RELATIVE_GRADIENT_TABLE`` (typical AASHTO-style
    values, clamped outside 30-130 km/h).
    """
    return round(_interp(MAX_RELATIVE_GRADIENT_TABLE,
                         _speed(design_speed_kmh)), 3)


def superelevation_runoff(lane_width_m=3.6, lanes_rotated=1,
                          superelevation=0.08,
                          max_relative_gradient_pct=None,
                          design_speed_kmh=None):
    """Superelevation runoff length (m): distance to attain full banking.

    AASHTO ``Lr = (w n1 e_d / Delta) b_w`` where ``w`` is lane width,
    ``n1`` the number of lanes rotated, ``e_d`` the design
    superelevation rate (decimal), ``Delta`` the maximum relative
    gradient (decimal), and ``b_w`` an adjustment factor < 1 when
    more than one lane is rotated.  Give either
    ``max_relative_gradient_pct`` directly or ``design_speed_kmh`` to
    look Delta up in :func:`max_relative_gradient`.  Example: one
    3.6 m lane, e = 0.08, Delta = 0.5% gives Lr = 57.6 m.
    """
    w = _num("lane_width_m", lane_width_m)
    if w > 6:
        raise ValueError(f"lane_width_m implausibly wide, got {w!r}")
    n1 = _num("lanes_rotated", lanes_rotated)
    if n1 > 6:
        raise ValueError(f"lanes_rotated must be <= 6, got {n1!r}")
    e = _superelevation(superelevation, allow_zero=False)
    if max_relative_gradient_pct is not None:
        delta_pct = _num("max_relative_gradient_pct",
                         max_relative_gradient_pct)
    elif design_speed_kmh is not None:
        delta_pct = max_relative_gradient(design_speed_kmh)
    else:
        raise ValueError(
            "give max_relative_gradient_pct or design_speed_kmh")
    if delta_pct > 5:
        raise ValueError(
            f"max_relative_gradient_pct implausible, got {delta_pct!r}")
    b_w = _interp(_LANES_ROTATED_ADJUSTMENT, n1)
    runoff = w * n1 * e / (delta_pct / 100.0) * b_w
    return {
        "runoff_length_m": round(runoff, 2),
        "max_relative_gradient_pct": round(delta_pct, 3),
        "adjustment_factor_bw": round(b_w, 3),
        "lanes_rotated": n1,
        "superelevation": e,
    }


def tangent_runout(normal_crown=0.02, superelevation=0.08,
                   runoff_length_m=None):
    """Tangent runout length (m): removing adverse crown before runoff.

    AASHTO ``L_t = (e_nc / e_d) L_r`` where ``e_nc`` is the normal
    crown rate (typically 0.02), ``e_d`` the design superelevation,
    and ``L_r`` the runoff length from :func:`superelevation_runoff`.
    """
    crown = _num("normal_crown", normal_crown, allow_zero=True)
    if crown > 0.10:
        raise ValueError(f"normal_crown implausible, got {crown!r}")
    e = _superelevation(superelevation, allow_zero=False)
    if runoff_length_m is None:
        raise ValueError("runoff_length_m is required")
    runoff = _num("runoff_length_m", runoff_length_m, allow_zero=True)
    return round(crown / e * runoff, 2)


def transition_curve_length(speed_kmh, radius_m,
                            rate_of_change_accel_m_s3=0.6):
    """Spiral transition length (m) from rate of change of lateral accel.

    ``L_s = v^3 / (R C)`` with ``v`` in m/s and ``C`` the rate of
    change of centripetal acceleration (typically 0.3-0.9 m/s^3;
    smaller = gentler).  In km/h: ``L_s = V^3 / (46.656 R C)``.
    Preliminary comfort criterion; runoff requirements
    (:func:`superelevation_runoff`) often govern instead.
    """
    v = _speed(speed_kmh)
    r = _radius(radius_m)
    c = _num("rate_of_change_accel_m_s3", rate_of_change_accel_m_s3)
    if c > 2:
        raise ValueError(f"rate_of_change_accel_m_s3 implausible, got {c!r}")
    return round(v ** 3 / (46.656 * r * c), 2)


# ---------------------------------------------------------------------------
# Widening on curves and grade compensation (IRC-style preliminary forms)
# ---------------------------------------------------------------------------

def off_tracking(radius_m, wheelbase_m):
    """Off-tracking (m): how far rear wheels cut inside the front path.

    Exact geometry for one vehicle: ``R - sqrt(R^2 - l^2)`` with
    wheelbase ``l`` (approx ``l^2/(2R)`` when R >> l).  Pass a sequence
    of wheelbases for an articulated vehicle (tractor + trailer):
    ``R - sqrt(R^2 - sum(l_i^2))``.  Raises if the wheelbase(s) cannot
    physically fit the radius.
    """
    r = _radius(radius_m)
    if isinstance(wheelbase_m, (list, tuple)):
        if not wheelbase_m:
            raise ValueError("wheelbase_m sequence must not be empty")
        squares = sum(_num("wheelbase_m", w) ** 2 for w in wheelbase_m)
    else:
        squares = _num("wheelbase_m", wheelbase_m) ** 2
    if squares >= r * r:
        raise ValueError(
            "wheelbase too long for radius: vehicle cannot track the curve")
    return round(r - math.sqrt(r * r - squares), 3)


def curve_widening(radius_m, lanes=2, wheelbase_m=6.0, speed_kmh=None):
    """Extra carriageway width (m) needed on a horizontal curve.

    IRC-style preliminary model: mechanical widening from off-tracking,
    ``W_m = n (R - sqrt(R^2 - l^2)) ~= n l^2/(2R)`` for ``n`` lanes and
    design-vehicle wheelbase ``l``, plus psychological widening
    ``W_p = V / (9.5 sqrt(R))`` (V km/h) for driver clearance at speed
    when ``speed_kmh`` is given.  Widening is normally applied on the
    inside of the curve (inside lane/shoulder); AASHTO instead
    tabulates by design vehicle, so verify for final design.
    Example: R = 100 m, 2 lanes, l = 6 m, V = 60 gives
    W_m ~= 0.36 m, W_p ~= 0.63 m, total ~= 0.99 m.
    """
    r = _radius(radius_m)
    if isinstance(lanes, bool) or not isinstance(lanes, int):
        raise TypeError(f"lanes must be an int, got {type(lanes).__name__}")
    if not 1 <= lanes <= 8:
        raise ValueError(f"lanes must be 1-8, got {lanes!r}")
    mechanical = lanes * off_tracking(r, wheelbase_m)
    psychological = 0.0
    if speed_kmh is not None:
        psychological = _speed(speed_kmh) / (9.5 * math.sqrt(r))
    total = mechanical + psychological
    return {
        "mechanical_widening_m": round(mechanical, 3),
        "psychological_widening_m": round(psychological, 3),
        "total_widening_m": round(total, 3),
        "widening_per_lane_m": round(total / lanes, 3),
        "note": "apply on inside of curve (inside lane/shoulder)",
    }


def grade_compensation(radius_m, ruling_grade_pct=None,
                       minimum_grade_pct=4.0):
    """Grade compensation on a curve (IRC hill-road preliminary model).

    A vehicle climbing a sharp curve needs extra tractive effort, so
    the ruling gradient is eased by
    ``compensation = min((30 + R)/R, 75/R)`` percent (R in m).
    The compensated grade is ``ruling - compensation`` but is not
    eased below ``minimum_grade_pct`` (IRC: 4%) -- and never steepened
    if the ruling grade is already at/below that minimum.  Relevant
    to mountainous alignments; on flat desert highways compensation
    is negligible because R is large.
    """
    r = _radius(radius_m)
    compensation = min((30.0 + r) / r, 75.0 / r)
    compensated = None
    if ruling_grade_pct is not None:
        ruling = _num("ruling_grade_pct", ruling_grade_pct)
        floor = _num("minimum_grade_pct", minimum_grade_pct,
                     allow_zero=True)
        compensated = round(max(ruling - compensation,
                                min(floor, ruling)), 3)
    return {
        "compensation_pct": round(compensation, 3),
        "compensated_grade_pct": compensated,
    }
