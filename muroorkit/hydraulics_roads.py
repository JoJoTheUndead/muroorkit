"""Road hydraulics screening -- channels, weirs, pumps, surge, fords.

Preliminary / educational estimates, in the spirit of the rest of
MuroorKit: every Manning roughness, weir coefficient, friction
factor, efficiency, wave-speed parameter, velocity band and ford
passability threshold below is a *stated assumption* to calibrate
with local data (surveyed sections and slopes, gauged flows, pump
curves, pipe material / wall / restraint, observed wadi flood
marks and closure records), not a design standard and not an
official specification of any Saudi authority.  No channel, wadi
crossing, pumping station or pipeline in any Saudi city is
described anywhere in this module; all such numbers are inputs.

Saudi context that motivates the screens: road drainage channels
and wadi approaches are dry most of the year, so roughness is set
by sand, gravel and scrub that a wet-climate textbook value misses;
a low-water ford (a paved dip through a wadi) is a deliberate
design choice on minor roads, and its safety question is not only
"how deep" but depth *times* velocity over the slab; underpass
and sag pumping stations sit idle, then must move a storm volume
against a rising main whose sudden valve closure or pump trip can
surge far above the static pressure.  Each function therefore
reports the failure mode as plainly as the headline number:
supercritical or erosive channel flow, submerged-weir capacity
loss, friction's share of pump head, downsurge toward vapour
pressure, and the flow at which a ford stops being crossable.

How this composes with neighbours: :mod:`muroorkit.drainage_roads`
covers runoff, gutters, inlets, culvert headwater and ponding;
here the open-channel, weir, pumped and transient questions that
sit downstream of that runoff are screened.  Weather operations
are in :mod:`muroorkit.weather_ops`.

Units are explicit in argument names.  Slopes are m/m (0.02 = 2 %),
not percent.  Shares are fractions in [0, 1], not percent.  Flows
are m3/s unless a name says otherwise.  Pure standard library.
"""
import math

__all__ = [
    "MANNING_N_SCREEN",
    "WEIR_COEFFICIENT_SCREEN",
    "PIPE_MODULUS_SCREEN_GPA",
    "MOTOR_SIZES_KW_SCREEN",
    "FORD_DEPTH_BANDS_M",
    "manning_channel_flow",
    "manning_normal_depth",
    "channel_critical_depth",
    "weir_flow",
    "weir_head_for_flow",
    "pump_sizing",
    "water_hammer_screen",
    "wadi_ford_depth",
    "wadi_ford_capacity",
    "dewatering_pump_screen",
    "wadi_crossing_screen",
]

# Stated Manning roughness placeholders by channel surface, in the
# usual textbook ranges, NOT measured Saudi values: a channel that
# is dry for months accumulates sand and scrub, so its first-storm
# roughness can be far above the clean value, and a maintained
# concrete channel can be below it.  Pass ``manning_n`` explicitly
# whenever a local value exists; these exist so the assumption is
# visible and arguable rather than buried in a default.
MANNING_N_SCREEN = {
    "concrete_lined": 0.013,
    "asphalt_lined": 0.016,
    "riprap": 0.035,
    "gravel_bed": 0.030,
    "sand_bed": 0.025,
    "earth_straight": 0.025,
    "earth_winding_scrub": 0.045,
    "wadi_gravel_boulders": 0.050,
}

# Stated weir coefficients.  Rectangular weirs use
# ``Q = Cw * L * H**1.5`` (Cw in m**0.5/s); the V-notch uses a
# discharge coefficient in ``Q = Cd * (8/15) * sqrt(2g) *
# tan(theta/2) * H**2.5``.  Crest shape, approach velocity,
# aeration and scale all move the real coefficient -- calibrate
# against gauging, or pass the coefficient in.
WEIR_COEFFICIENT_SCREEN = {
    "sharp_crested_rectangular": 1.84,
    "broad_crested_rectangular": 1.60,
    "v_notch_discharge_coeff": 0.58,
}

# Stated pipe-wall elastic moduli (GPa) for the Korteweg wave-speed
# screen.  HDPE modulus is strongly time/temperature dependent;
# the value here is a short-duration placeholder only.
PIPE_MODULUS_SCREEN_GPA = {
    "steel": 200.0,
    "ductile_iron": 170.0,
    "concrete": 30.0,
    "pvc": 3.0,
    "hdpe": 1.0,
}

# Stated standard motor sizes (kW) for rounding a required rating
# *up* to something purchasable.  A screening ladder, not a
# catalogue: real selection needs the pump curve and starting duty.
MOTOR_SIZES_KW_SCREEN = (
    0.75, 1.1, 1.5, 2.2, 3.0, 4.0, 5.5, 7.5, 11.0, 15.0, 18.5,
    22.0, 30.0, 37.0, 45.0, 55.0, 75.0, 90.0, 110.0, 132.0, 160.0,
    200.0, 250.0, 315.0, 400.0,
)

# Stated ford-depth bands (m) for ranking only: roughly hub depth
# of a small car, sill/intake trouble, and depths at which buoyancy
# and current together defeat ordinary vehicles.  The governing
# allowable depth for a site is an input (``allowable_depth_m``),
# not asserted here, and depth alone never decides passability --
# see the depth-velocity product in :func:`wadi_ford_depth`.
FORD_DEPTH_BANDS_M = (0.15, 0.30, 0.50)

_GRAVITY_M_S2 = 9.81
_WATER_DENSITY_KG_M3 = 1000.0
_WATER_BULK_MODULUS_GPA = 2.2
_KINEMATIC_VISCOSITY_M2_S = 1.004e-6  # water near 20 C, stated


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


def _channel_geometry(bottom_width_m, depth_m, side_slope):
    """(area, wetted perimeter, top width) of a trapezoid section."""
    area = (bottom_width_m + side_slope * depth_m) * depth_m
    wetted = bottom_width_m + 2.0 * depth_m * math.sqrt(
        1.0 + side_slope ** 2)
    top_width = bottom_width_m + 2.0 * side_slope * depth_m
    return area, wetted, top_width


def _manning_flow_raw(bottom_width_m, depth_m, slope, manning_n,
                      side_slope):
    if depth_m <= 0 or slope <= 0:
        return 0.0
    area, wetted, _ = _channel_geometry(
        bottom_width_m, depth_m, side_slope)
    hydraulic_radius = area / wetted
    velocity = (hydraulic_radius ** (2.0 / 3.0)
                * math.sqrt(slope) / manning_n)
    return area * velocity


# --------------------------------------------------------------- channels
def manning_channel_flow(bottom_width_m, depth_m, slope,
                         manning_n=0.030, side_slope_h_per_v=0.0,
                         design_flow_m3_s=None, bankfull_depth_m=None,
                         allowable_velocity_m_s=None):
    """Manning uniform-flow capacity of a trapezoidal channel.

    ``Q = (1/n) * A * R**(2/3) * sqrt(S)`` with flow area
    ``A = (b + z*y) * y``, wetted perimeter
    ``P = b + 2*y*sqrt(1 + z**2)``, hydraulic radius ``R = A / P``
    and top width ``T = b + 2*z*y`` (``z`` =
    ``side_slope_h_per_v``, horizontal per vertical; 0 is
    rectangular).  Uniform flow is assumed: depth is the normal
    depth, the energy slope is the bed slope, and there is no
    backwater, bend loss, bridge/culvert control or sediment bed
    moving during the event -- all of which a real wadi channel
    has.  Roughness defaults to a stated gravel-bed placeholder
    (see :data:`MANNING_N_SCREEN`); sensitivity to ``n`` is total
    (``Q`` is proportional to ``1/n``), so the flow at ``n`` + 50 %
    (a scrub/sand-choked first storm) is always reported.

    Also reported: mean velocity, Froude number on the hydraulic
    depth ``A/T`` (above 1 the flow is supercritical -- standing
    waves, difficult crossings, energy dissipation needed),
    specific energy, and mean bed shear ``rho*g*R*S`` for comparing
    against a stated permissible shear for the bed material.
    With ``design_flow_m3_s`` the utilisation, with
    ``bankfull_depth_m`` the freeboard, and with
    ``allowable_velocity_m_s`` an erosion screen.  A flat channel
    (slope 0) has zero uniform-flow capacity at any depth: that is
    the screen flagging ponding/backwater, not a bigger section.
    """
    width = _positive("bottom_width_m", bottom_width_m)
    depth = _nonnegative("depth_m", depth_m)
    gradient = _nonnegative("slope", slope)
    n = _positive("manning_n", manning_n)
    side = _nonnegative("side_slope_h_per_v", side_slope_h_per_v)
    design = (None if design_flow_m3_s is None
              else _nonnegative("design_flow_m3_s", design_flow_m3_s))
    bankfull = (None if bankfull_depth_m is None
                else _positive("bankfull_depth_m", bankfull_depth_m))
    allowable_v = (None if allowable_velocity_m_s is None
                   else _positive("allowable_velocity_m_s",
                                  allowable_velocity_m_s))
    area, wetted, top_width = _channel_geometry(width, depth, side)
    hydraulic_radius = area / wetted if wetted > 0 else 0.0
    hydraulic_depth = area / top_width if top_width > 0 else 0.0
    capacity = _manning_flow_raw(width, depth, gradient, n, side)
    velocity = capacity / area if area > 0 else 0.0
    froude = (velocity / math.sqrt(_GRAVITY_M_S2 * hydraulic_depth)
              if hydraulic_depth > 0 else 0.0)
    if depth == 0:
        regime = "dry"
    elif gradient == 0:
        regime = "no_fall_ponding"
    elif froude > 1.0:
        regime = "supercritical"
    elif froude > 0.9:
        regime = "near_critical"
    else:
        regime = "subcritical"
    if design is not None and capacity > 0:
        utilisation = design / capacity
    elif design:
        utilisation = math.inf
    else:
        utilisation = 0.0 if design == 0 else None
    erosion_ok = (None if allowable_v is None
                  else bool(velocity <= allowable_v + 1e-9))
    if design is not None and design > capacity:
        rating = "capacity_below_design_flow"
    elif erosion_ok is False:
        rating = "velocity_above_allowable"
    elif regime == "supercritical":
        rating = "supercritical_flow"
    elif depth == 0:
        rating = "dry"
    elif design is not None:
        rating = "capacity_adequate_screen"
    else:
        rating = "capacity_calculated"
    return {
        "bottom_width_m": width,
        "depth_m": depth,
        "slope": gradient,
        "manning_n": n,
        "side_slope_h_per_v": side,
        "flow_area_m2": round(area, 4),
        "wetted_perimeter_m": round(wetted, 4),
        "hydraulic_radius_m": round(hydraulic_radius, 4),
        "top_width_m": round(top_width, 4),
        "hydraulic_depth_m": round(hydraulic_depth, 4),
        "velocity_m_s": round(velocity, 3),
        "capacity_m3_s": round(capacity, 4),
        "capacity_l_s": round(capacity * 1000.0, 1),
        "capacity_if_n_plus_50pct_m3_s": round(capacity / 1.5, 4),
        "froude_number": round(froude, 3),
        "regime": regime,
        "specific_energy_m": round(
            depth + velocity ** 2 / (2.0 * _GRAVITY_M_S2), 4),
        "bed_shear_pa": round(
            _WATER_DENSITY_KG_M3 * _GRAVITY_M_S2
            * hydraulic_radius * gradient, 2),
        "design_flow_m3_s": design,
        "utilisation": (None if utilisation is None
                        or not math.isfinite(utilisation)
                        else round(utilisation, 3)),
        "bankfull_depth_m": bankfull,
        "freeboard_m": (None if bankfull is None
                        else round(bankfull - depth, 3)),
        "allowable_velocity_m_s": allowable_v,
        "within_allowable_velocity": erosion_ok,
        "rating": rating,
        "screening_only": True,
    }


def manning_normal_depth(flow_m3_s, bottom_width_m, slope,
                         manning_n=0.030, side_slope_h_per_v=0.0,
                         bankfull_depth_m=None,
                         allowable_velocity_m_s=None):
    """Normal (uniform-flow) depth for a stated channel flow.

    Bisection inverse of :func:`manning_channel_flow`, rounded
    *up* to whole millimetres so feeding the adopted depth back
    gives at least the stated flow.  Normal depth is where uniform
    flow would settle in a long prismatic reach; near a culvert,
    ford, bend or confluence the actual depth is set by that
    control instead (backwater or drawdown), so this is the
    approach-channel yardstick, not a water-surface profile.
    Zero flow needs zero depth.  A flat slope has no normal depth
    at any flow -- ``feasible`` is False and the problem is
    ponding, not channel size.  With ``bankfull_depth_m`` the
    freeboard (negative = overbank) is reported.
    """
    flow = _nonnegative("flow_m3_s", flow_m3_s)
    width = _positive("bottom_width_m", bottom_width_m)
    gradient = _nonnegative("slope", slope)
    n = _positive("manning_n", manning_n)
    side = _nonnegative("side_slope_h_per_v", side_slope_h_per_v)
    bankfull = (None if bankfull_depth_m is None
                else _positive("bankfull_depth_m", bankfull_depth_m))
    base = {
        "flow_m3_s": flow,
        "bottom_width_m": width,
        "slope": gradient,
        "manning_n": n,
        "side_slope_h_per_v": side,
        "bankfull_depth_m": bankfull,
        "screening_only": True,
    }
    if flow > 0 and gradient == 0:
        return {**base, "feasible": False, "normal_depth_m": None,
                "velocity_m_s": None, "froude_number": None,
                "regime": "no_fall_ponding", "freeboard_m": None,
                "within_bankfull": False,
                "rating": "no_normal_depth_on_flat_slope"}
    if flow == 0:
        depth = 0.0
    else:
        low, high = 0.0, 1.0
        while _manning_flow_raw(width, high, gradient, n, side) < flow:
            high *= 2.0
            _require(high < 1e7,
                     "flow is implausibly large for this channel")
        for _ in range(100):
            mid = (low + high) / 2.0
            if _manning_flow_raw(width, mid, gradient, n, side) < flow:
                low = mid
            else:
                high = mid
        depth = _ceil_to((low + high) / 2.0, 3)
    check = manning_channel_flow(
        width, depth, gradient, manning_n=n, side_slope_h_per_v=side,
        bankfull_depth_m=bankfull,
        allowable_velocity_m_s=allowable_velocity_m_s)
    return {**base,
            "feasible": True,
            "normal_depth_m": depth,
            "capacity_at_adopted_depth_m3_s": check["capacity_m3_s"],
            "velocity_m_s": check["velocity_m_s"],
            "froude_number": check["froude_number"],
            "regime": check["regime"],
            "top_width_m": check["top_width_m"],
            "bed_shear_pa": check["bed_shear_pa"],
            "freeboard_m": check["freeboard_m"],
            "within_bankfull": (None if bankfull is None
                                else bool(depth <= bankfull + 1e-9)),
            "within_allowable_velocity":
                check["within_allowable_velocity"],
            "channel": check,
            "rating": ("overbank" if bankfull is not None
                       and depth > bankfull
                       else check["rating"])}


def channel_critical_depth(flow_m3_s, bottom_width_m,
                           side_slope_h_per_v=0.0):
    """Critical depth in a trapezoidal channel at a stated flow.

    Solves ``Q**2 * T / (g * A**3) = 1`` (Froude number 1) by
    bisection on the exact trapezoid geometry.  For a rectangular
    channel this reduces to ``yc = (q**2 / g)**(1/3)`` with
    ``q = Q / b``.  Comparing normal depth with critical depth
    classifies the slope: normal below critical means the reach
    wants supercritical flow (steep, erosive, a control at the
    upstream end), normal above critical means subcritical flow
    controlled from downstream.  Minimum specific energy at the
    flow is reported, since a ford slab, culvert inlet or weir
    crest in the channel cannot pass the flow with less.
    """
    flow = _nonnegative("flow_m3_s", flow_m3_s)
    width = _positive("bottom_width_m", bottom_width_m)
    side = _nonnegative("side_slope_h_per_v", side_slope_h_per_v)
    if flow == 0:
        return {"flow_m3_s": 0.0, "bottom_width_m": width,
                "side_slope_h_per_v": side, "critical_depth_m": 0.0,
                "critical_velocity_m_s": 0.0,
                "minimum_specific_energy_m": 0.0,
                "screening_only": True}

    def froude_squared(depth):
        area, _, top = _channel_geometry(width, depth, side)
        return flow ** 2 * top / (_GRAVITY_M_S2 * area ** 3)

    low, high = 1e-9, 1.0
    while froude_squared(high) > 1.0:
        high *= 2.0
        _require(high < 1e7, "flow is implausibly large for this channel")
    for _ in range(100):
        mid = (low + high) / 2.0
        if froude_squared(mid) > 1.0:
            low = mid
        else:
            high = mid
    depth = (low + high) / 2.0
    area, _, top = _channel_geometry(width, depth, side)
    velocity = flow / area
    return {
        "flow_m3_s": flow,
        "bottom_width_m": width,
        "side_slope_h_per_v": side,
        "critical_depth_m": round(depth, 4),
        "flow_area_m2": round(area, 4),
        "top_width_m": round(top, 4),
        "critical_velocity_m_s": round(velocity, 3),
        "minimum_specific_energy_m": round(
            depth + velocity ** 2 / (2.0 * _GRAVITY_M_S2), 4),
        "screening_only": True,
    }


# ------------------------------------------------------------------ weirs
def _weir_params(weir_type, coefficient, notch_angle_deg,
                 end_contractions):
    _require(weir_type in ("sharp_crested_rectangular",
                           "broad_crested_rectangular", "v_notch"),
             "weir_type must be sharp_crested_rectangular, "
             "broad_crested_rectangular or v_notch")
    angle = _positive("notch_angle_deg", notch_angle_deg)
    _require(angle < 180.0, "notch_angle_deg must be < 180")
    contractions = _whole("end_contractions", end_contractions,
                          minimum=0)
    if coefficient is None:
        key = ("v_notch_discharge_coeff" if weir_type == "v_notch"
               else weir_type)
        coeff = WEIR_COEFFICIENT_SCREEN[key]
    else:
        coeff = _positive("coefficient", coefficient)
    return coeff, angle, contractions


def _weir_flow_raw(head_m, crest_length_m, weir_type, coeff, angle_deg,
                   end_contractions):
    if head_m <= 0:
        return 0.0
    if weir_type == "v_notch":
        return (coeff * (8.0 / 15.0)
                * math.sqrt(2.0 * _GRAVITY_M_S2)
                * math.tan(math.radians(angle_deg) / 2.0)
                * head_m ** 2.5)
    # Francis end-contraction correction, stated assumption:
    # effective crest length L - 0.2 * n_contractions * H.
    effective = max(0.0, crest_length_m
                    - 0.2 * end_contractions * head_m)
    return coeff * effective * head_m ** 1.5


def weir_flow(head_m, crest_length_m=1.0,
              weir_type="sharp_crested_rectangular", coefficient=None,
              notch_angle_deg=90.0, end_contractions=0,
              submergence_ratio=0.0):
    """Weir flow at a stated head over the crest.

    Rectangular weirs (sharp- or broad-crested -- a road ford slab
    or a check-dam crest is the broad-crested case) use
    ``Q = Cw * L_eff * H**1.5`` with stated ``Cw`` defaults from
    :data:`WEIR_COEFFICIENT_SCREEN` and a Francis end-contraction
    correction ``L_eff = L - 0.2 * n * H``.  A V-notch uses
    ``Q = Cd * (8/15) * sqrt(2g) * tan(theta/2) * H**2.5`` and
    ignores ``crest_length_m``.  Head is measured above the crest,
    approach velocity is neglected (state a higher head if the
    approach is fast), and the nappe is assumed aerated.

    ``submergence_ratio`` is downstream head / upstream head, both
    above the crest.  Submergence is screened with the Villemonte
    reduction ``Qs/Q = (1 - ratio**1.5)**0.385`` (stated
    assumption, rectangular weirs): a drowned weir passes far less
    at the same upstream head, which is how a downstream debris
    dam or a second ford floods the first.  Sensitivity is the
    point of a weir: flow scales as ``H**1.5`` (rectangular) or
    ``H**2.5`` (V-notch), so the flow at head + 10 % is reported --
    a small head-reading error is a large flow error, especially
    for a notch.
    """
    head = _nonnegative("head_m", head_m)
    crest = _positive("crest_length_m", crest_length_m)
    coeff, angle, contractions = _weir_params(
        weir_type, coefficient, notch_angle_deg, end_contractions)
    submergence = _share("submergence_ratio", submergence_ratio)
    free_flow = _weir_flow_raw(head, crest, weir_type, coeff, angle,
                               contractions)
    reduction = (1.0 - submergence ** 1.5) ** 0.385 \
        if submergence < 1.0 else 0.0
    flow = free_flow * reduction
    effective_length = (
        None if weir_type == "v_notch"
        else round(max(0.0, crest - 0.2 * contractions * head), 4))
    return {
        "weir_type": weir_type,
        "head_m": head,
        "crest_length_m": crest,
        "effective_crest_length_m": effective_length,
        "coefficient": coeff,
        "notch_angle_deg": angle if weir_type == "v_notch" else None,
        "end_contractions": contractions,
        "submergence_ratio": submergence,
        "submergence_reduction_factor": round(reduction, 4),
        "free_flow_m3_s": round(free_flow, 4),
        "flow_m3_s": round(flow, 4),
        "flow_l_s": round(flow * 1000.0, 1),
        "unit_discharge_m2_s": (
            None if weir_type == "v_notch" or crest == 0
            else round(flow / crest, 4)),
        "flow_if_head_plus_10pct_m3_s": round(
            _weir_flow_raw(head * 1.1, crest, weir_type, coeff, angle,
                           contractions) * reduction, 4),
        "rating": ("no_flow" if flow == 0
                   else "submerged_capacity_reduced"
                   if submergence > 0.7 else "free_flow_screen"),
        "screening_only": True,
    }


def weir_head_for_flow(flow_m3_s, crest_length_m=1.0,
                       weir_type="sharp_crested_rectangular",
                       coefficient=None, notch_angle_deg=90.0,
                       end_contractions=0, submergence_ratio=0.0,
                       allowable_head_m=None):
    """Inverse weir screen: head a stated flow needs over the crest.

    Bisection on :func:`weir_flow` (including submergence), rounded
    *up* to whole millimetres so feeding the adopted head back
    passes at least the stated flow.  This is the flood-level
    question -- how far above the crest (ford slab, check dam,
    spillway) the water sits at the design flow -- and with
    ``allowable_head_m`` (bank level, road approach level, upstream
    floor) the freeboard and pass/fail.  A fully submerged weir
    (``submergence_ratio`` 1) passes nothing at any head in this
    screen: ``feasible`` is False rather than a huge head.
    """
    flow = _nonnegative("flow_m3_s", flow_m3_s)
    crest = _positive("crest_length_m", crest_length_m)
    coeff, angle, contractions = _weir_params(
        weir_type, coefficient, notch_angle_deg, end_contractions)
    submergence = _share("submergence_ratio", submergence_ratio)
    allowable = (None if allowable_head_m is None
                 else _positive("allowable_head_m", allowable_head_m))
    base = {"flow_m3_s": flow, "weir_type": weir_type,
            "crest_length_m": crest, "coefficient": coeff,
            "submergence_ratio": submergence,
            "allowable_head_m": allowable, "screening_only": True}
    if flow > 0 and submergence >= 1.0:
        return {**base, "feasible": False, "required_head_m": None,
                "freeboard_m": None, "within_allowable": False,
                "rating": "fully_submerged_no_capacity"}
    reduction = (1.0 - submergence ** 1.5) ** 0.385

    def flow_at(head):
        return _weir_flow_raw(head, crest, weir_type, coeff, angle,
                              contractions) * reduction

    if flow == 0:
        head = 0.0
    else:
        low, high = 0.0, 1.0
        while flow_at(high) < flow:
            high *= 2.0
            _require(high < 1e7,
                     "flow is implausibly large for this weir")
        for _ in range(100):
            mid = (low + high) / 2.0
            if flow_at(mid) < flow:
                low = mid
            else:
                high = mid
        head = _ceil_to((low + high) / 2.0, 3)
    return {**base,
            "feasible": True,
            "required_head_m": head,
            "flow_at_adopted_head_m3_s": round(flow_at(head), 4),
            "freeboard_m": (None if allowable is None
                            else round(allowable - head, 3)),
            "within_allowable": (None if allowable is None
                                 else bool(head <= allowable + 1e-9)),
            "rating": ("exceeds_allowable_head"
                       if allowable is not None and head > allowable
                       else "head_calculated")}


# ------------------------------------------------------------------ pumps
def _haaland_friction_factor(reynolds, roughness_m, diameter_m):
    """Haaland approximation to Colebrook (stated assumption)."""
    if reynolds <= 0:
        return 0.0
    if reynolds < 2300.0:  # laminar
        return 64.0 / reynolds
    term = ((roughness_m / diameter_m) / 3.7) ** 1.11 \
        + 6.9 / reynolds
    return (-1.8 * math.log10(term)) ** -2


def pump_sizing(flow_m3_s, static_lift_m, pipe_length_m,
                pipe_diameter_m, friction_factor=None,
                roughness_mm=0.045, minor_loss_coeff=5.0,
                pump_efficiency=0.70, motor_efficiency=0.90,
                pumps_in_parallel=1, service_margin_share=0.10,
                operating_hours_per_day=None,
                tariff_sar_per_kwh=None):
    """Pump duty screen: head, power, motor size, energy.

    Total dynamic head is static lift plus Darcy-Weisbach friction
    ``f * (L/D) * V**2/(2g)`` plus minor losses
    ``K * V**2/(2g)`` (entrances, bends, valves, exit -- state
    ``minor_loss_coeff`` for the actual fitting count; the default
    K = 5 is a placeholder).  The friction factor is either stated
    or estimated by the Haaland approximation to Colebrook from
    ``roughness_mm`` (default 0.045 mm, commercial steel
    placeholder) at the Reynolds number for water near 20 C -- an
    aged, scaled or sand-abraded rising main can have several times
    the roughness, so the head at double roughness is reported
    when the factor is estimated.  Hydraulic power is
    ``rho*g*Q*H``; shaft power divides by ``pump_efficiency`` and
    electrical input by ``motor_efficiency`` as well.  Efficiencies
    are at the duty point only: a pump running far from its best
    efficiency point, or worn, uses materially more.

    With ``pumps_in_parallel`` the common rising main is assumed to
    carry the total flow (so head is computed once, on the total)
    and shaft power is split evenly -- duty/standby philosophy,
    unequal wear and one-pump-running head are not modelled, and
    the one-pump-out flow is exactly the question to ask next.
    Required motor rating per pump applies ``service_margin_share``
    and rounds *up* to the stated ladder
    :data:`MOTOR_SIZES_KW_SCREEN`.  Specific energy (kWh per m3
    lifted) is the honest comparison between a high-lift and a
    low-lift option; with operating hours (and optionally a stated
    tariff) daily energy and cost follow.  System-curve points at
    half and 1.25x duty flow show how much of the head is friction
    (flow-dependent) versus static (not).  Velocity is screened
    against stated bands only: below about 0.6 m/s solids settle,
    above about 2.5 m/s friction and surge
    (:func:`water_hammer_screen`) grow fast -- neither bound is a
    standard, both are prompts to check.
    """
    flow = _nonnegative("flow_m3_s", flow_m3_s)
    static = _nonnegative("static_lift_m", static_lift_m)
    length = _nonnegative("pipe_length_m", pipe_length_m)
    diameter = _positive("pipe_diameter_m", pipe_diameter_m)
    roughness = _nonnegative("roughness_mm", roughness_mm)
    minor_k = _nonnegative("minor_loss_coeff", minor_loss_coeff)
    pump_eff = _positive("pump_efficiency", pump_efficiency)
    motor_eff = _positive("motor_efficiency", motor_efficiency)
    _require(pump_eff <= 1.0, "pump_efficiency must be <= 1")
    _require(motor_eff <= 1.0, "motor_efficiency must be <= 1")
    pump_count = _whole("pumps_in_parallel", pumps_in_parallel)
    margin = _nonnegative("service_margin_share", service_margin_share)
    hours = (None if operating_hours_per_day is None
             else _positive("operating_hours_per_day",
                            operating_hours_per_day))
    if hours is not None:
        _require(hours <= 24.0, "operating_hours_per_day must be <= 24")
    tariff = (None if tariff_sar_per_kwh is None
              else _nonnegative("tariff_sar_per_kwh",
                                tariff_sar_per_kwh))
    stated_f = (None if friction_factor is None
                else _positive("friction_factor", friction_factor))
    area = math.pi * diameter ** 2 / 4.0
    velocity = flow / area if flow > 0 else 0.0
    velocity_head = velocity ** 2 / (2.0 * _GRAVITY_M_S2)
    reynolds = velocity * diameter / _KINEMATIC_VISCOSITY_M2_S
    if stated_f is not None:
        factor = stated_f
        factor_source = "stated"
    else:
        factor = _haaland_friction_factor(
            reynolds, roughness / 1000.0, diameter)
        factor_source = "haaland_estimate"
    friction_head = factor * (length / diameter) * velocity_head
    minor_head = minor_k * velocity_head
    total_head = static + friction_head + minor_head
    hydraulic_kw = (_WATER_DENSITY_KG_M3 * _GRAVITY_M_S2 * flow
                    * total_head / 1000.0)
    shaft_kw = hydraulic_kw / pump_eff
    electrical_kw = shaft_kw / motor_eff
    shaft_per_pump = shaft_kw / pump_count
    required_motor = shaft_per_pump * (1.0 + margin)
    motor_size = (None if required_motor == 0 else next(
        (size for size in MOTOR_SIZES_KW_SCREEN
         if size >= required_motor - 1e-9), None))

    def head_at(flow_fraction):
        v = velocity * flow_fraction
        vh = v ** 2 / (2.0 * _GRAVITY_M_S2)
        if stated_f is not None:
            f = stated_f
        else:
            f = _haaland_friction_factor(
                v * diameter / _KINEMATIC_VISCOSITY_M2_S,
                roughness / 1000.0, diameter)
        return static + (f * length / diameter + minor_k) * vh

    double_roughness_head = None
    if stated_f is None and flow > 0:
        f2 = _haaland_friction_factor(
            reynolds, 2.0 * roughness / 1000.0, diameter)
        double_roughness_head = round(
            static + (f2 * length / diameter + minor_k)
            * velocity_head, 3)
    if flow == 0:
        velocity_rating = "no_flow"
    elif velocity < 0.6:
        velocity_rating = "low_velocity_deposition_screen"
    elif velocity > 2.5:
        velocity_rating = "high_velocity_friction_surge_screen"
    else:
        velocity_rating = "velocity_in_screening_band"
    result = {
        "flow_m3_s": flow,
        "flow_l_s": round(flow * 1000.0, 1),
        "flow_m3_h": round(flow * 3600.0, 1),
        "pumps_in_parallel": pump_count,
        "flow_per_pump_m3_s": round(flow / pump_count, 4),
        "static_lift_m": static,
        "pipe_length_m": length,
        "pipe_diameter_m": diameter,
        "pipe_area_m2": round(area, 4),
        "velocity_m_s": round(velocity, 3),
        "velocity_rating": velocity_rating,
        "reynolds_number": round(reynolds, 0),
        "friction_factor": round(factor, 5),
        "friction_factor_source": factor_source,
        "roughness_mm": roughness,
        "minor_loss_coeff": minor_k,
        "velocity_head_m": round(velocity_head, 4),
        "friction_head_m": round(friction_head, 3),
        "minor_loss_head_m": round(minor_head, 3),
        "total_dynamic_head_m": round(total_head, 3),
        "friction_share_of_head": (
            round((friction_head + minor_head) / total_head, 3)
            if total_head > 0 else 0.0),
        "head_at_half_flow_m": round(head_at(0.5), 3),
        "head_at_1_25_flow_m": round(head_at(1.25), 3),
        "head_if_roughness_doubled_m": double_roughness_head,
        "pump_efficiency": pump_eff,
        "motor_efficiency": motor_eff,
        "hydraulic_power_kw": round(hydraulic_kw, 3),
        "shaft_power_kw": round(shaft_kw, 3),
        "shaft_power_per_pump_kw": round(shaft_per_pump, 3),
        "electrical_power_kw": round(electrical_kw, 3),
        "service_margin_share": margin,
        "required_motor_kw_per_pump": round(required_motor, 3),
        "selected_motor_kw_per_pump": motor_size,
        "motor_beyond_screening_ladder": bool(
            required_motor > 0 and motor_size is None),
        "specific_energy_kwh_per_m3": (
            round(electrical_kw / (flow * 3600.0), 4)
            if flow > 0 else None),
        "operating_hours_per_day": hours,
        "screening_only": True,
    }
    if hours is not None:
        daily_kwh = electrical_kw * hours
        result["daily_volume_m3"] = round(flow * 3600.0 * hours, 1)
        result["daily_energy_kwh"] = round(daily_kwh, 1)
        result["daily_cost_sar"] = (
            None if tariff is None else round(daily_kwh * tariff, 2))
    else:
        result["daily_volume_m3"] = None
        result["daily_energy_kwh"] = None
        result["daily_cost_sar"] = None
    result["rating"] = (
        "no_flow" if flow == 0
        else "motor_beyond_screening_ladder"
        if required_motor > 0 and motor_size is None
        else velocity_rating if velocity_rating
        != "velocity_in_screening_band"
        else "duty_sized_screen")
    return result


# ------------------------------------------------------------ water hammer
def water_hammer_screen(pipe_length_m, pipe_diameter_m,
                        initial_velocity_m_s=None, flow_m3_s=None,
                        velocity_change_share=1.0,
                        closure_time_s=None, wave_speed_m_s=None,
                        pipe_material="steel", wall_thickness_m=None,
                        restraint_factor=1.0, static_head_m=0.0,
                        pressure_rating_kpa=None,
                        safety_factor=1.0):
    """Water-hammer (surge) screen for a rising main / pipeline.

    Wave speed is either stated or estimated by the Korteweg
    relation ``a = sqrt(K/rho) / sqrt(1 + (K/E) * (D/t) * c)``
    with water bulk modulus K = 2.2 GPa (stated), pipe modulus
    ``E`` from :data:`PIPE_MODULUS_SCREEN_GPA` (or state
    ``wave_speed_m_s`` directly), wall thickness ``t`` and
    restraint factor ``c`` (default 1.0).  Plastic pipe's low
    modulus is its surge protection: the same velocity change in
    HDPE surges a fraction of the steel value, which the material
    comparison in the example shows.  The Joukowsky head rise for
    a sudden change ``delta_V`` is ``delta_H = a * delta_V / g``
    and the pressure rise ``rho * a * delta_V``.  ``delta_V`` is
    the initial velocity (stated, or from ``flow_m3_s``) times
    ``velocity_change_share`` (1 = full stoppage / valve closure,
    the pump-trip case to screen).

    Closure slower than the critical time ``Tc = 2L/a`` (the wave
    round trip) is screened with the Michaud reduction
    ``delta_H_slow = delta_H * Tc / T_closure`` -- stated
    approximation, valid as a screen for slow, roughly linear
    closure; fast closure gets the full Joukowsky rise however
    close to ``Tc`` it is, which is the conservative side to err
    on.  Maximum head is static plus surge, minimum head static
    minus surge: a minimum at or below zero gauge head flags
    column-separation / vapour-cavity risk on the downsurge, the
    half of water hammer that collapses pipe and then slams it on
    rejoining.  With ``pressure_rating_kpa`` the utilisation at
    the stated ``safety_factor`` and the rating that *would* be
    required (rounded up to 10 kPa) are reported.  Air valves,
    surge vessels, flywheel inertia, check-valve slam dynamics
    and profile high points are not modelled -- this screen
    decides whether a transient analysis is needed, it is not one.
    """
    length = _positive("pipe_length_m", pipe_length_m)
    diameter = _positive("pipe_diameter_m", pipe_diameter_m)
    _require((initial_velocity_m_s is None) != (flow_m3_s is None),
             "pass exactly one of initial_velocity_m_s or flow_m3_s")
    if initial_velocity_m_s is not None:
        velocity = _nonnegative("initial_velocity_m_s",
                                initial_velocity_m_s)
    else:
        flow = _nonnegative("flow_m3_s", flow_m3_s)
        velocity = flow / (math.pi * diameter ** 2 / 4.0)
    change_share = _share("velocity_change_share",
                          velocity_change_share)
    closure = (None if closure_time_s is None
               else _positive("closure_time_s", closure_time_s))
    static = _nonnegative("static_head_m", static_head_m)
    safety = _positive("safety_factor", safety_factor)
    rating_kpa = (None if pressure_rating_kpa is None
                  else _positive("pressure_rating_kpa",
                                 pressure_rating_kpa))
    if wave_speed_m_s is not None:
        wave_speed = _positive("wave_speed_m_s", wave_speed_m_s)
        wave_source = "stated"
        modulus = None
    else:
        _require(pipe_material in PIPE_MODULUS_SCREEN_GPA,
                 f"pipe_material must be one of "
                 f"{tuple(PIPE_MODULUS_SCREEN_GPA)}")
        _require(wall_thickness_m is not None,
                 "wall_thickness_m is needed to estimate wave speed "
                 "(or state wave_speed_m_s)")
        thickness = _positive("wall_thickness_m", wall_thickness_m)
        restraint = _positive("restraint_factor", restraint_factor)
        modulus = PIPE_MODULUS_SCREEN_GPA[pipe_material]
        rigid_speed = math.sqrt(
            _WATER_BULK_MODULUS_GPA * 1e9 / _WATER_DENSITY_KG_M3)
        wave_speed = rigid_speed / math.sqrt(
            1.0 + (_WATER_BULK_MODULUS_GPA / modulus)
            * (diameter / thickness) * restraint)
        wave_source = "korteweg_estimate"
    delta_v = velocity * change_share
    joukowsky_head = wave_speed * delta_v / _GRAVITY_M_S2
    critical_time = 2.0 * length / wave_speed
    if closure is not None and closure > critical_time:
        surge_head = joukowsky_head * critical_time / closure
        closure_regime = "slow_closure_michaud_screen"
    elif closure is not None:
        surge_head = joukowsky_head
        closure_regime = "fast_closure_full_joukowsky"
    else:
        surge_head = joukowsky_head
        closure_regime = "sudden_change_assumed"
    surge_pressure_kpa = (_WATER_DENSITY_KG_M3 * _GRAVITY_M_S2
                          * surge_head / 1000.0)
    static_pressure_kpa = (_WATER_DENSITY_KG_M3 * _GRAVITY_M_S2
                           * static / 1000.0)
    max_head = static + surge_head
    min_head = static - surge_head
    max_pressure = static_pressure_kpa + surge_pressure_kpa
    required_rating = _ceil_to(max_pressure * safety, -1)
    within = (None if rating_kpa is None
              else bool(max_pressure * safety <= rating_kpa + 1e-9))
    column_separation = bool(delta_v > 0 and min_head <= 0.0)
    if delta_v == 0:
        rating = "no_velocity_change"
    elif within is False:
        rating = "surge_exceeds_pressure_rating"
    elif column_separation:
        rating = "downsurge_column_separation_risk"
    elif within:
        rating = "within_pressure_rating_screen"
    else:
        rating = "surge_calculated"
    return {
        "pipe_length_m": length,
        "pipe_diameter_m": diameter,
        "pipe_material": pipe_material if wave_source != "stated"
        else None,
        "pipe_modulus_gpa": modulus,
        "initial_velocity_m_s": round(velocity, 3),
        "velocity_change_share": change_share,
        "velocity_change_m_s": round(delta_v, 3),
        "wave_speed_m_s": round(wave_speed, 1),
        "wave_speed_source": wave_source,
        "critical_closure_time_s": round(critical_time, 3),
        "closure_time_s": closure,
        "closure_regime": closure_regime,
        "joukowsky_head_rise_m": round(joukowsky_head, 2),
        "surge_head_m": round(surge_head, 2),
        "surge_pressure_kpa": round(surge_pressure_kpa, 1),
        "surge_pressure_bar": round(surge_pressure_kpa / 100.0, 2),
        "static_head_m": static,
        "static_pressure_kpa": round(static_pressure_kpa, 1),
        "max_head_m": round(max_head, 2),
        "min_head_m": round(min_head, 2),
        "max_pressure_kpa": round(max_pressure, 1),
        "column_separation_risk": column_separation,
        "pressure_rating_kpa": rating_kpa,
        "safety_factor": safety,
        "required_pressure_rating_kpa": required_rating,
        "rating_utilisation": (
            None if rating_kpa is None
            else round(max_pressure * safety / rating_kpa, 3)),
        "within_pressure_rating": within,
        "surge_if_velocity_change_halved_m": round(surge_head / 2.0, 2),
        "rating": rating,
        "screening_only": True,
    }


# -------------------------------------------------------------------- ford
def _ford_band(depth_m):
    shallow, moderate, deep = FORD_DEPTH_BANDS_M
    if depth_m <= 0:
        return "dry"
    if depth_m <= shallow:
        return "shallow"
    if depth_m <= moderate:
        return "moderate"
    if depth_m <= deep:
        return "deep"
    return "very_deep"


def wadi_ford_depth(flow_m3_s, ford_width_m, weir_coefficient=1.60,
                    blockage_share=0.0, allowable_depth_m=0.30,
                    allowable_depth_velocity_m2_s=0.40,
                    allowable_velocity_m_s=None):
    """Flow depth over a wadi ford (low-water crossing) slab.

    The paved dip is screened as a broad-crested weir across the
    flow: ``Q = Cw * L_eff * H**1.5``, so
    ``H = (Q / (Cw * L_eff))**(2/3)`` with ``L_eff`` the ford
    width across the flow derated by ``blockage_share`` (debris,
    a stalled vehicle, sediment against the upstream edge).
    Mean velocity over the open slab is screened as
    ``V = Q / (L_eff * H)``.  Depth alone does not decide whether a
    vehicle crosses: buoyancy unloads the tyres while current
    pushes sideways, so the depth-velocity product ``H * V`` is
    reported against a stated ``allowable_depth_velocity_m2_s``
    (default 0.40 m2/s placeholder) alongside the stated
    ``allowable_depth_m`` (default 0.30 m placeholder) -- both are
    inputs to set from the vehicle fleet and the authority's
    closure policy, not standards asserted here.  Exceeding either
    is a do-not-cross screen; exceeding 70 % of either is
    marginal, because wadi flow rises faster than a driver can
    re-judge it and the next vehicle is lower than the last.

    The closure flow (the flow at which the depth criterion is
    exactly met, from :func:`wadi_ford_capacity`) and the depth at
    double the flow are always reported: depth scales as
    ``Q**(2/3)``, so doubling the flow deepens the ford by about
    59 %, not 100 % -- and halving the effective width by blockage
    deepens it by the same factor.  Approach-channel depth,
    scour at the downstream edge, slab uplift and debris impact
    are separate checks (:func:`wadi_crossing_screen` puts the
    approach channel beside this one).
    """
    flow = _nonnegative("flow_m3_s", flow_m3_s)
    width = _positive("ford_width_m", ford_width_m)
    coeff = _positive("weir_coefficient", weir_coefficient)
    blockage = _share("blockage_share", blockage_share)
    _require(blockage < 1.0,
             "blockage_share must be < 1 (a fully blocked ford is "
             "a dam, not a crossing)")
    allowable_depth = _positive("allowable_depth_m", allowable_depth_m)
    allowable_dv = _positive("allowable_depth_velocity_m2_s",
                             allowable_depth_velocity_m2_s)
    allowable_v = (None if allowable_velocity_m_s is None
                   else _positive("allowable_velocity_m_s",
                                  allowable_velocity_m_s))
    effective_width = width * (1.0 - blockage)
    depth = ((flow / (coeff * effective_width)) ** (2.0 / 3.0)
             if flow > 0 else 0.0)
    velocity = flow / (effective_width * depth) if depth > 0 else 0.0
    depth_velocity = depth * velocity
    closure_flow = coeff * effective_width * allowable_depth ** 1.5
    depth_ok = depth <= allowable_depth + 1e-9
    dv_ok = depth_velocity <= allowable_dv + 1e-9
    velocity_ok = (None if allowable_v is None
                   else bool(velocity <= allowable_v + 1e-9))
    if flow == 0:
        rating = "dry_crossable"
    elif not depth_ok or not dv_ok or velocity_ok is False:
        rating = "do_not_cross_screen"
    elif (depth > 0.7 * allowable_depth
          or depth_velocity > 0.7 * allowable_dv):
        rating = "marginal_crossing_screen"
    else:
        rating = "crossable_screen"
    return {
        "flow_m3_s": flow,
        "ford_width_m": width,
        "blockage_share": blockage,
        "effective_width_m": round(effective_width, 3),
        "weir_coefficient": coeff,
        "depth_over_ford_m": round(depth, 3),
        "band": _ford_band(depth),
        "velocity_over_ford_m_s": round(velocity, 3),
        "depth_velocity_product_m2_s": round(depth_velocity, 3),
        "froude_number": round(
            velocity / math.sqrt(_GRAVITY_M_S2 * depth), 3)
        if depth > 0 else 0.0,
        "allowable_depth_m": allowable_depth,
        "allowable_depth_velocity_m2_s": allowable_dv,
        "depth_utilisation": round(depth / allowable_depth, 3),
        "depth_velocity_utilisation": round(
            depth_velocity / allowable_dv, 3),
        "within_allowable_depth": bool(depth_ok),
        "within_allowable_depth_velocity": bool(dv_ok),
        "within_allowable_velocity": velocity_ok,
        "closure_flow_at_allowable_depth_m3_s": round(closure_flow, 3),
        "flow_as_share_of_closure_flow": (
            round(flow / closure_flow, 3) if closure_flow > 0 else None),
        "depth_if_flow_doubled_m": round(depth * 2.0 ** (2.0 / 3.0), 3),
        "depth_if_width_halved_m": round(depth * 2.0 ** (2.0 / 3.0), 3),
        "rating": rating,
        "screening_only": True,
    }


def wadi_ford_capacity(allowable_depth_m, ford_width_m,
                       weir_coefficient=1.60, blockage_share=0.0,
                       allowable_depth_velocity_m2_s=0.40):
    """Inverse ford screen: flow at an allowable depth over the slab.

    ``Q = Cw * L_eff * H_allow**1.5``, rounded *down* to
    0.001 m3/s so feeding it back into :func:`wadi_ford_depth`
    stays within the allowable depth.  This is the closure
    threshold to sign and gauge: above this flow the ford is
    deeper than the stated criterion.  Velocity and the
    depth-velocity product at that flow are reported because the
    product criterion can govern before depth does on a narrow,
    fast ford -- in which case the governing (smaller) flow is
    also solved: ``H*V = Q / L_eff`` in this screen, so the
    product criterion caps flow at ``allowable_dv * L_eff``
    exactly.
    """
    allowable_depth = _positive("allowable_depth_m", allowable_depth_m)
    width = _positive("ford_width_m", ford_width_m)
    coeff = _positive("weir_coefficient", weir_coefficient)
    blockage = _share("blockage_share", blockage_share)
    _require(blockage < 1.0, "blockage_share must be < 1")
    allowable_dv = _positive("allowable_depth_velocity_m2_s",
                             allowable_depth_velocity_m2_s)
    effective_width = width * (1.0 - blockage)
    depth_flow = coeff * effective_width * allowable_depth ** 1.5
    dv_flow = allowable_dv * effective_width
    governing = min(depth_flow, dv_flow)
    capacity = _floor_to(governing, 3)
    check = wadi_ford_depth(
        capacity, width, weir_coefficient=coeff,
        blockage_share=blockage, allowable_depth_m=allowable_depth,
        allowable_depth_velocity_m2_s=allowable_dv)
    return {
        "allowable_depth_m": allowable_depth,
        "ford_width_m": width,
        "effective_width_m": round(effective_width, 3),
        "weir_coefficient": coeff,
        "blockage_share": blockage,
        "flow_at_allowable_depth_m3_s": round(depth_flow, 3),
        "flow_at_allowable_depth_velocity_m3_s": round(dv_flow, 3),
        "governing_criterion": (
            "depth" if depth_flow <= dv_flow else "depth_velocity"),
        "capacity_m3_s": capacity,
        "depth_at_capacity_m": check["depth_over_ford_m"],
        "velocity_at_capacity_m_s": check["velocity_over_ford_m_s"],
        "depth_velocity_at_capacity_m2_s":
            check["depth_velocity_product_m2_s"],
        "rating": "capacity_calculated",
        "screening_only": True,
    }


# -------------------------------------------------------------- integrated
def dewatering_pump_screen(volume_m3, target_drain_time_h,
                           static_lift_m, pipe_length_m,
                           pipe_diameter_m, inflow_rate_m3_s=0.0,
                           pumps_in_parallel=1, **pump_kwargs):
    """Size dewatering pumps to clear a stated volume in a stated time.

    Required flow is ``volume / target_time + inflow_rate``: the
    inflow term is the one that floods underpasses, because a pump
    sized on volume alone never catches a storm still arriving.
    The required flow is handed to :func:`pump_sizing` (extra
    keyword arguments pass through: friction, efficiencies,
    tariff...).  Time to drain at the required flow with no inflow
    is reported as a check, and the flow if the target time were
    halved -- halving the time roughly doubles the flow, and
    friction head quadruples, which is why a bigger pipe often
    beats a bigger pump.
    """
    volume = _nonnegative("volume_m3", volume_m3)
    target_h = _positive("target_drain_time_h", target_drain_time_h)
    inflow = _nonnegative("inflow_rate_m3_s", inflow_rate_m3_s)
    required_flow = volume / (target_h * 3600.0) + inflow
    pump = pump_sizing(required_flow, static_lift_m, pipe_length_m,
                       pipe_diameter_m,
                       pumps_in_parallel=pumps_in_parallel,
                       **pump_kwargs)
    return {
        "volume_m3": volume,
        "target_drain_time_h": target_h,
        "inflow_rate_m3_s": inflow,
        "required_flow_m3_s": round(required_flow, 4),
        "required_flow_l_s": round(required_flow * 1000.0, 1),
        "required_flow_if_time_halved_m3_s": round(
            volume / (target_h * 1800.0) + inflow, 4),
        "inflow_share_of_required_flow": (
            round(inflow / required_flow, 3) if required_flow > 0
            else 0.0),
        "pump": pump,
        "total_dynamic_head_m": pump["total_dynamic_head_m"],
        "selected_motor_kw_per_pump":
            pump["selected_motor_kw_per_pump"],
        "rating": pump["rating"],
        "screening_only": True,
    }


def wadi_crossing_screen(flow_m3_s, ford_width_m, channel_bottom_width_m,
                         channel_slope, manning_n=0.050,
                         side_slope_h_per_v=2.0, bankfull_depth_m=None,
                         weir_coefficient=1.60, blockage_share=0.0,
                         allowable_depth_m=0.30,
                         allowable_depth_velocity_m2_s=0.40):
    """Integrated wadi-crossing screen: approach channel + ford slab.

    Puts the two depths that govern a low-water crossing side by
    side at the same flow: normal depth in the approach channel
    (:func:`manning_normal_depth`, default roughness a stated
    wadi gravel/boulder placeholder) and depth over the ford slab
    (:func:`wadi_ford_depth`), with critical depth
    (:func:`channel_critical_depth`) classifying the approach
    regime.  The ford capacity / closure flow
    (:func:`wadi_ford_capacity`) and the channel capacity at
    bankfull (where stated) say which element gives up first as
    flow rises: a ford that stays crossable while its approaches
    are overbank, or a channel with spare capacity feeding an
    impassable slab, are both design mismatches this screen names.
    Half- and double-flow ford depths bracket the sensitivity,
    because the design flow for an ungauged wadi is an estimate
    with wide error bars and the crossing decision should survive
    being wrong about it.
    """
    flow = _nonnegative("flow_m3_s", flow_m3_s)
    ford = wadi_ford_depth(
        flow, ford_width_m, weir_coefficient=weir_coefficient,
        blockage_share=blockage_share,
        allowable_depth_m=allowable_depth_m,
        allowable_depth_velocity_m2_s=allowable_depth_velocity_m2_s)
    capacity = wadi_ford_capacity(
        allowable_depth_m, ford_width_m,
        weir_coefficient=weir_coefficient,
        blockage_share=blockage_share,
        allowable_depth_velocity_m2_s=allowable_depth_velocity_m2_s)
    normal = manning_normal_depth(
        flow, channel_bottom_width_m, channel_slope,
        manning_n=manning_n, side_slope_h_per_v=side_slope_h_per_v,
        bankfull_depth_m=bankfull_depth_m)
    critical = channel_critical_depth(
        flow, channel_bottom_width_m,
        side_slope_h_per_v=side_slope_h_per_v)
    channel_capacity = (
        None if bankfull_depth_m is None else manning_channel_flow(
            channel_bottom_width_m, bankfull_depth_m, channel_slope,
            manning_n=manning_n,
            side_slope_h_per_v=side_slope_h_per_v)["capacity_m3_s"])
    half = wadi_ford_depth(
        flow / 2.0, ford_width_m, weir_coefficient=weir_coefficient,
        blockage_share=blockage_share,
        allowable_depth_m=allowable_depth_m,
        allowable_depth_velocity_m2_s=allowable_depth_velocity_m2_s)
    if ford["rating"] == "do_not_cross_screen":
        rating = "ford_impassable_at_this_flow"
    elif normal["within_bankfull"] is False:
        rating = "approaches_overbank"
    elif ford["rating"] == "marginal_crossing_screen":
        rating = "ford_marginal_at_this_flow"
    elif flow == 0:
        rating = "dry_crossing"
    else:
        rating = "crossable_screen"
    return {
        "flow_m3_s": flow,
        "ford_depth_m": ford["depth_over_ford_m"],
        "ford_velocity_m_s": ford["velocity_over_ford_m_s"],
        "ford_depth_velocity_m2_s":
            ford["depth_velocity_product_m2_s"],
        "ford_rating": ford["rating"],
        "closure_flow_m3_s": capacity["capacity_m3_s"],
        "governing_criterion": capacity["governing_criterion"],
        "channel_normal_depth_m": normal["normal_depth_m"],
        "channel_critical_depth_m": critical["critical_depth_m"],
        "channel_velocity_m_s": normal["velocity_m_s"],
        "channel_regime": normal["regime"],
        "channel_freeboard_m": normal["freeboard_m"],
        "channel_capacity_at_bankfull_m3_s": channel_capacity,
        "ford_depth_at_half_flow_m": half["depth_over_ford_m"],
        "ford_depth_at_double_flow_m": ford["depth_if_flow_doubled_m"],
        "ford": ford,
        "ford_capacity": capacity,
        "channel": normal,
        "critical": critical,
        "rating": rating,
        "screening_only": True,
    }
