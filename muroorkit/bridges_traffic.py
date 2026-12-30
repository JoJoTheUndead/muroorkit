"""Bridge traffic loading screens (Saudi/Gulf context).

Preliminary, educational models only -- NOT structural design, load
rating, hydraulic/scour design, joint/bearing design, drainage design
or fatigue design.  This module turns *traffic* quantities (truck
platoons, lane load, permit vehicles, truck counts) and simple
environmental triggers (wadi flow, deck temperature, rainfall) into
screening numbers a bridge engineer can sanity-check against a real
rating or design: midspan moment / support shear demand on an idealised
simply supported span, permit-crossing utilisation against a
user-supplied live-load rating, a scour/wadi diversion trigger,
expansion-joint movement range, deck runoff versus scupper capacity,
and fatigue cycle counts / Miner damage against a user-supplied S-N
reference.

Stated assumptions (calibrate every one locally; none of these is a
Saudi regulation or a substitute for the governing bridge code):

* The span is simply supported and prismatic; only midspan moment and
  support shear are screened.  Continuity, skew, curvature, transverse
  distribution to girders, torsion, braking/centrifugal forces, wind,
  seismic, vessel/vehicle collision and construction stages are all
  out of scope.  Demands are *live-load only*: dead load must already
  be netted out of any rating capacity supplied by the user.
* A truck is smeared as a uniform load over its footprint
  (``weight / truck_length`` kN/m), gaps between platooned trucks are
  unloaded, and the platoon is centred on the span.  Real axle
  spacings concentrate load, so short spans and local deck effects can
  be governed by single axles this smear understates -- use the permit
  axle screen and a proper influence-line / grillage model for those.
* Multiple-presence factors (1 lane 1.20, 2 lanes 1.00, 3 lanes 0.85,
  4+ lanes 0.65) and the 9.3 kN/m default lane load are AASHTO
  HL-93-*inspired* screening values, not a code load combination.
  Dynamic allowance is applied to trucks (default factor 1.15), not
  to lane load.
* The scour screen does not predict scour: it compares a supplied
  forecast/observed wadi flow (via :func:`environment.wadi_closure_risk`)
  and/or observed scour depth against supplied capacities and turns
  the worse ratio into a traffic action (monitor / restrict / divert),
  reusing :func:`saudi.wadi_diversion` for the diversion cost.
* Expansion movement is free thermal movement ``alpha * L * delta_T``
  of an unrestrained deck.  Default effective deck temperatures
  (0 to 60 degC, installed at 25 degC) are a Gulf-heat screening range
  (solar-heated deck above air temperature, cool northern winter
  nights), not code thermal actions; creep, shrinkage, bearing
  restraint and gradient effects are excluded.
* Deck drainage is the rational method (runoff = C*i*A) against
  orifice-flow scupper capacity.  Gutter spread, inlet interception
  efficiency, longitudinal grade and hydroplaning depth are excluded.
* Fatigue uses one governing stress cycle per truck by default and a
  single-slope S-N curve ``N = N_ref * (S_ref / S)^m`` with Miner
  summation.  The detail category (``N_ref``, ``S_ref``, ``m``) must
  come from the engineer; rainflow counting of real spectra is out
  of scope.

Pure standard library.
"""
import math

from .environment import wadi_closure_risk
from .pavement import growth_factor
from .saudi import wadi_diversion

__all__ = [
    "DEFAULT_LANE_LOAD_KN_PER_M",
    "THERMAL_EXPANSION_PER_C",
    "multiple_presence_factor",
    "point_load_midspan_moment_knm",
    "uniform_load_effects",
    "trucks_that_fit_on_span",
    "truck_platoon_on_span",
    "lane_load_effects",
    "combined_live_load_screen",
    "permit_dynamic_factor",
    "permit_crossing_screen",
    "scour_diversion_trigger",
    "thermal_movement_mm",
    "expansion_joint_movement",
    "deck_runoff_m3s",
    "scupper_capacity_m3s",
    "deck_drainage_screen",
    "trucks_per_day_on_lane",
    "cumulative_truck_cycles",
    "fatigue_damage_screen",
]

#: AASHTO HL-93-inspired lane load, kN/m per loaded lane (screening).
DEFAULT_LANE_LOAD_KN_PER_M = 9.3

#: Coefficients of thermal expansion, per degC (screening values).
THERMAL_EXPANSION_PER_C = {
    "steel": 12e-6,
    "concrete": 10e-6,
    "aluminium": 23e-6,
}

_GRAVITY_M_S2 = 9.81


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


def _share(name, value):
    value = _finite(name, value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a share between 0 and 1")
    return value


def _count(name, value, minimum):
    if isinstance(value, bool) or not isinstance(value, int) \
            or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _growth_rate(value):
    value = _finite("growth_rate", value)
    if value <= -1.0:
        raise ValueError("growth_rate must be > -1 (traffic cannot "
                         "shrink by 100% or more per year)")
    return value


def _presence_factor(lanes_loaded, presence_factor):
    if presence_factor is None:
        return multiple_presence_factor(lanes_loaded)
    return _positive("presence_factor", presence_factor)


def _midspan_moment_udl_segment(w_kn_per_m, start_m, end_m, span_m):
    """Midspan moment from UDL ``w`` over ``[start, end]`` on the span.

    Integrates the triangular midspan influence line (ordinate
    ``x/2`` left of midspan, ``(L-x)/2`` right of it, peak ``L/4``)
    over the loaded segment, clipped to ``[0, span]``.
    """
    a = max(0.0, start_m)
    b = min(span_m, end_m)
    if b <= a or w_kn_per_m == 0.0:
        return 0.0
    mid = span_m / 2.0
    total = 0.0
    # Left part: integral of x/2 dx = x^2/4.
    left_end = min(b, mid)
    if left_end > a:
        total += (left_end ** 2 - a ** 2) / 4.0
    # Right part: integral of (L-x)/2 dx = (L*x - x^2/2)/2.
    right_start = max(a, mid)
    if b > right_start:
        def _anti(x):
            return (span_m * x - x ** 2 / 2.0) / 2.0
        total += _anti(b) - _anti(right_start)
    return w_kn_per_m * total


# --------------------------------------------------------- live-load basics

def multiple_presence_factor(lanes_loaded):
    """Screening multiple-presence factor for loaded lanes.

    AASHTO-inspired values: 1 lane 1.20 (a single lane is likely to
    see the heaviest truck), 2 lanes 1.00, 3 lanes 0.85, 4 or more
    0.65 (all lanes fully loaded with the heaviest trucks at once is
    unlikely).  Total demand still grows with lanes loaded -- the
    factor only tempers that growth.  Override via ``presence_factor``
    in the load functions for permit convoys or escorted crossings
    where simultaneous loading is controlled.
    """
    lanes_loaded = _count("lanes_loaded", lanes_loaded, 1)
    return {1: 1.20, 2: 1.00, 3: 0.85}.get(lanes_loaded, 0.65)


def point_load_midspan_moment_knm(load_kn, span_m):
    """Midspan moment (kN.m) of a point load at midspan: ``P*L/4``.

    The elementary check behind every screen here: a 400 kN load at
    the middle of a 20 m span gives 2,000 kN.m.  A point load anywhere
    else gives less midspan moment, so this is the worst position for
    that one load -- but a real truck spreads its weight over axles,
    which is why the platoon/permit models smear it over a footprint.
    """
    load_kn = _nonnegative("load_kn", load_kn)
    span_m = _positive("span_m", span_m)
    return load_kn * span_m / 4.0


def uniform_load_effects(span_m, load_kn_per_m):
    """Simply supported effects of a full-span uniform load.

    Total load ``w*L``, midspan moment ``w*L^2/8``, support shear
    (reaction) ``w*L/2``.  This is the lane-load model and the
    reference the platoon screen is compared against: the same total
    load concentrated near midspan produces more moment than the
    same load spread over the whole span.
    """
    span_m = _positive("span_m", span_m)
    load_kn_per_m = _nonnegative("load_kn_per_m", load_kn_per_m)
    return {
        "total_load_kn": round(load_kn_per_m * span_m, 3),
        "midspan_moment_knm": round(load_kn_per_m * span_m ** 2 / 8.0, 3),
        "support_shear_kn": round(load_kn_per_m * span_m / 2.0, 3),
    }


def trucks_that_fit_on_span(span_m, truck_length_m=16.0, gap_m=4.0):
    """Whole trucks of a platoon that fit on the span at jam spacing.

    ``floor((span + gap) / (truck_length + gap))``: each extra truck
    needs its length plus one gap, but no gap is needed beyond the
    last truck.  Returns 0 when not even one whole truck fits (a
    truck can still cross a shorter span -- see
    :func:`truck_platoon_on_span`, which then models one partially
    overlapping truck).
    """
    span_m = _positive("span_m", span_m)
    truck_length_m = _positive("truck_length_m", truck_length_m)
    gap_m = _nonnegative("gap_m", gap_m)
    return int(math.floor((span_m + gap_m) / (truck_length_m + gap_m)))


def truck_platoon_on_span(span_m, truck_weight_kn=400.0,
                          truck_length_m=16.0, gap_m=4.0, trucks=None,
                          lanes_loaded=1, dynamic_factor=1.15,
                          presence_factor=None):
    """Live-load demand of a truck platoon (jam) centred on a span.

    Each truck is a uniform load ``truck_weight / truck_length`` over
    its footprint, gaps are unloaded, and the formation is centred so
    midspan moment is maximised for that formation.  ``trucks=None``
    fills the span at jam spacing (:func:`trucks_that_fit_on_span`);
    an explicit ``trucks`` count is capped at what fits (extra trucks
    queue off the bridge), and on a span shorter than one truck a
    single partially overlapping truck is modelled, so only the
    footprint fraction of its weight is on the span.  Demand is scaled
    by ``lanes_loaded`` x multiple-presence factor x
    ``dynamic_factor`` (default 1.15; use ~1.0 for a crawling escorted
    crossing, higher for rough deck joints at speed).

    Returns trucks on span, occupied length, total live load on the
    span, the equivalent full-span UDL (total / span, factors
    included), midspan moment and support shear (half the total, by
    symmetry).  Screening only: axle concentration, transverse
    distribution and continuity are not modelled.
    """
    span_m = _positive("span_m", span_m)
    truck_weight_kn = _nonnegative("truck_weight_kn", truck_weight_kn)
    truck_length_m = _positive("truck_length_m", truck_length_m)
    gap_m = _nonnegative("gap_m", gap_m)
    lanes_loaded = _count("lanes_loaded", lanes_loaded, 1)
    dynamic_factor = _positive("dynamic_factor", dynamic_factor)
    presence = _presence_factor(lanes_loaded, presence_factor)
    fits = trucks_that_fit_on_span(span_m, truck_length_m, gap_m)
    capacity = max(1, fits)  # one partial truck on a very short span
    if trucks is None:
        trucks_on_span = capacity
        trucks_requested = None
    else:
        trucks_requested = _count("trucks", trucks, 0)
        trucks_on_span = min(trucks_requested, capacity)
    w = truck_weight_kn / truck_length_m
    if trucks_on_span == 0:
        formation_m = 0.0
        load_per_lane = 0.0
        moment_per_lane = 0.0
    else:
        formation_m = (trucks_on_span * truck_length_m
                       + (trucks_on_span - 1) * gap_m)
        start = (span_m - formation_m) / 2.0
        load_per_lane = 0.0
        moment_per_lane = 0.0
        for i in range(trucks_on_span):
            seg_start = start + i * (truck_length_m + gap_m)
            seg_end = seg_start + truck_length_m
            overlap = max(0.0, min(seg_end, span_m) - max(seg_start, 0.0))
            load_per_lane += w * overlap
            moment_per_lane += _midspan_moment_udl_segment(
                w, seg_start, seg_end, span_m)
    multiplier = lanes_loaded * presence * dynamic_factor
    total_load = load_per_lane * multiplier
    return {
        "trucks_on_span": trucks_on_span,
        "trucks_requested": trucks_requested,
        "trucks_that_fit": fits,
        "occupied_length_m": round(min(formation_m, span_m), 3),
        "jam_density_trucks_per_km_lane": round(
            1000.0 / (truck_length_m + gap_m), 3),
        "multiple_presence_factor": presence,
        "dynamic_factor": dynamic_factor,
        "total_live_load_kn": round(total_load, 3),
        "equivalent_udl_kn_per_m": round(total_load / span_m, 4),
        "midspan_moment_knm": round(moment_per_lane * multiplier, 3),
        "support_shear_kn": round(total_load / 2.0, 3),
        "screening_only": True,
    }


def lane_load_effects(span_m, lane_load_kn_per_m=DEFAULT_LANE_LOAD_KN_PER_M,
                      lanes_loaded=1, presence_factor=None):
    """Lane-load (uniform load) demand on a simply supported span.

    Total uniform load is ``lane_load * lanes_loaded * presence``
    kN/m over the full span, with moment/shear from
    :func:`uniform_load_effects`.  No dynamic allowance is applied to
    lane load (it represents a stream of traffic, not one bouncing
    truck).  The 9.3 kN/m default is the AASHTO HL-93 lane load used
    as a screening value; congested truck queues are usually better
    represented by :func:`truck_platoon_on_span`, which can exceed
    this on short spans and fall below it on long ones.
    """
    span_m = _positive("span_m", span_m)
    lane_load_kn_per_m = _nonnegative("lane_load_kn_per_m",
                                      lane_load_kn_per_m)
    lanes_loaded = _count("lanes_loaded", lanes_loaded, 1)
    presence = _presence_factor(lanes_loaded, presence_factor)
    w_total = lane_load_kn_per_m * lanes_loaded * presence
    effects = uniform_load_effects(span_m, w_total)
    return {
        "uniform_load_kn_per_m": round(w_total, 4),
        "multiple_presence_factor": presence,
        "total_live_load_kn": effects["total_load_kn"],
        "midspan_moment_knm": effects["midspan_moment_knm"],
        "support_shear_kn": effects["support_shear_kn"],
        "screening_only": True,
    }


def combined_live_load_screen(span_m, truck_weight_kn=400.0,
                              truck_length_m=16.0, gap_m=4.0, trucks=None,
                              platoon_lanes=1,
                              lane_load_kn_per_m=DEFAULT_LANE_LOAD_KN_PER_M,
                              lane_load_lanes=1, dynamic_factor=1.15):
    """Platoon + lane load summed, with the governing share identified.

    A conservative traffic screen: a truck platoon/jam in
    ``platoon_lanes`` plus uniform lane load in ``lane_load_lanes``
    (lighter traffic or adjacent lanes).  Setting both to the same
    lane double-counts that lane, as HL-93-style truck-plus-lane
    combinations deliberately do; state which interpretation a study
    uses.  Returns both components, summed moment/shear, and which
    component governs the moment (``"platoon"`` or ``"lane_load"``;
    ties report ``"platoon"``) with its share of the total.
    """
    platoon = truck_platoon_on_span(
        span_m, truck_weight_kn=truck_weight_kn,
        truck_length_m=truck_length_m, gap_m=gap_m, trucks=trucks,
        lanes_loaded=platoon_lanes, dynamic_factor=dynamic_factor)
    lane = lane_load_effects(span_m, lane_load_kn_per_m=lane_load_kn_per_m,
                             lanes_loaded=lane_load_lanes)
    moment = platoon["midspan_moment_knm"] + lane["midspan_moment_knm"]
    shear = platoon["support_shear_kn"] + lane["support_shear_kn"]
    governing = ("platoon" if platoon["midspan_moment_knm"]
                 >= lane["midspan_moment_knm"] else "lane_load")
    return {
        "platoon": platoon,
        "lane_load": lane,
        "midspan_moment_knm": round(moment, 3),
        "support_shear_kn": round(shear, 3),
        "governing_component": governing,
        "platoon_moment_share": round(
            platoon["midspan_moment_knm"] / moment, 4) if moment > 0 else 0.0,
        "screening_only": True,
    }


# ------------------------------------------------------- permit / overload

def permit_dynamic_factor(crossing_speed_kmh):
    """Screening dynamic factor for a permit crossing by speed.

    Step model: crawl (<= 10 km/h) 1.05, slow (<= 30 km/h) 1.15,
    faster 1.25.  Deck-joint roughness and suspension state matter as
    much as speed in reality; the steps exist so an escorted crawl
    crossing is credited, transparently, with less impact than
    running at traffic speed.  Override with ``dynamic_factor`` in
    :func:`permit_crossing_screen` when a rating specifies one.
    """
    crossing_speed_kmh = _nonnegative("crossing_speed_kmh",
                                      crossing_speed_kmh)
    if crossing_speed_kmh <= 10.0:
        return 1.05
    if crossing_speed_kmh <= 30.0:
        return 1.15
    return 1.25


def permit_crossing_screen(vehicle_weight_kn, span_m,
                           rated_live_load_moment_knm,
                           vehicle_length_m=16.0,
                           rated_live_load_shear_kn=None,
                           max_axle_kn=None, axle_limit_kn=None,
                           crossing_speed_kmh=10.0, dynamic_factor=None,
                           other_traffic_moment_knm=0.0):
    """Screen one permit/overload vehicle against a live-load rating.

    The vehicle is smeared over its footprint: midspan moment with
    the footprint centred on the span, support shear with the
    footprint at the entry support (the worse position for shear),
    both scaled by the dynamic factor (from crossing speed unless
    overridden).  ``other_traffic_moment_knm`` adds concurrent traffic
    demand -- set it to zero only for a genuinely exclusive crossing
    (escort, traffic held).  Utilisations divide demand by the
    user-supplied ratings, which must be *live-load* capacities net
    of dead load from an engineer's rating; this function computes no
    capacity.  Optional ``max_axle_kn`` vs ``axle_limit_kn`` adds a
    local axle utilisation (both or neither).

    Status on the governing (largest) utilisation: ``screen_pass``
    (<= 0.85), ``marginal_engineer_review`` (<= 1.0) or
    ``screen_fail`` (> 1.0), with plain-language crossing controls.
    A screen pass is not a permit: route surveys, clearance, deck
    local effects and the rating itself remain with the authority.
    """
    vehicle_weight_kn = _nonnegative("vehicle_weight_kn", vehicle_weight_kn)
    span_m = _positive("span_m", span_m)
    rated_live_load_moment_knm = _positive("rated_live_load_moment_knm",
                                           rated_live_load_moment_knm)
    vehicle_length_m = _positive("vehicle_length_m", vehicle_length_m)
    if rated_live_load_shear_kn is not None:
        rated_live_load_shear_kn = _positive("rated_live_load_shear_kn",
                                             rated_live_load_shear_kn)
    if (max_axle_kn is None) != (axle_limit_kn is None):
        raise ValueError("max_axle_kn and axle_limit_kn must be "
                         "supplied together")
    if max_axle_kn is not None:
        max_axle_kn = _nonnegative("max_axle_kn", max_axle_kn)
        axle_limit_kn = _positive("axle_limit_kn", axle_limit_kn)
    if dynamic_factor is None:
        dynamic = permit_dynamic_factor(crossing_speed_kmh)
    else:
        _nonnegative("crossing_speed_kmh", crossing_speed_kmh)
        dynamic = _positive("dynamic_factor", dynamic_factor)
    other_traffic_moment_knm = _nonnegative("other_traffic_moment_knm",
                                            other_traffic_moment_knm)
    w = vehicle_weight_kn / vehicle_length_m
    footprint = min(vehicle_length_m, span_m)
    start = (span_m - footprint) / 2.0
    moment = _midspan_moment_udl_segment(
        w, start, start + footprint, span_m) * dynamic \
        + other_traffic_moment_knm
    # Entry position: reaction of UDL over [0, footprint].
    shear = w * (footprint - footprint ** 2 / (2.0 * span_m)) * dynamic
    moment_util = moment / rated_live_load_moment_knm
    utils = {"moment": moment_util}
    if rated_live_load_shear_kn is not None:
        utils["shear"] = shear / rated_live_load_shear_kn
    if max_axle_kn is not None:
        utils["axle"] = max_axle_kn / axle_limit_kn
    governing_check = max(utils, key=utils.get)
    governing = utils[governing_check]
    if governing <= 0.85:
        status = "screen_pass"
        controls = ["escort and hold other traffic if rating assumes "
                    "exclusive crossing",
                    "crawl speed, centreline path"]
    elif governing <= 1.0:
        status = "marginal_engineer_review"
        controls = ["engineer review before crossing",
                    "exclusive crossing: hold all other traffic",
                    "crawl speed (<=10 km/h), centreline path",
                    "verify actual axle weights by weighing"]
    else:
        status = "screen_fail"
        controls = ["do not cross on this rating",
                    "reroute, split the load, or obtain a detailed "
                    "load rating / temporary support design"]
    return {
        "dynamic_factor": dynamic,
        "demand_moment_knm": round(moment, 3),
        "demand_shear_kn": round(shear, 3),
        "moment_utilisation": round(moment_util, 4),
        "shear_utilisation": (round(utils["shear"], 4)
                              if "shear" in utils else None),
        "axle_utilisation": (round(utils["axle"], 4)
                             if "axle" in utils else None),
        "governing_check": governing_check,
        "governing_utilisation": round(governing, 4),
        "margin_share": round(1.0 - governing, 4),
        "status": status,
        "controls": controls,
        "screening_only": True,
    }


# ---------------------------------------------------- scour / wadi trigger

def scour_diversion_trigger(rainfall_mm_h, catchment_km2,
                            channel_capacity_m3s,
                            scour_depth_m=None, allowable_scour_m=None,
                            volume_veh_h=800.0, alt_route_km=25.0,
                            alt_speed_kmh=60.0):
    """Traffic action trigger from wadi flow and observed scour.

    Flow comes from :func:`environment.wadi_closure_risk` (rational
    method, runoff coefficient 0.6): ``flow_ratio`` is runoff over
    channel capacity.  If ``scour_depth_m`` and ``allowable_scour_m``
    are supplied (both or neither; allowable = depth at which the
    foundation's assessed capacity is reached, from inspection/design,
    not computed here), ``scour_ratio`` is their quotient.  The worse
    ratio drives the action, with the wadi module's 0.7 watch level
    kept: ``divert_traffic`` (>= 1.0), ``restrict_heavy_and_prepare_
    diversion`` (>= 0.7), ``monitor`` (>= 0.5), else ``normal``.

    Diversion cost (extra minutes per vehicle, vehicle-hours lost per
    hour at ``volume_veh_h``) comes from :func:`saudi.wadi_diversion`
    and is only charged when the action is ``divert_traffic``; the
    potential cost if diversion is triggered is always reported.
    This is an operations trigger, not a scour prediction: forecast
    rainfall, catchment response and foundation type can each move
    the real risk by more than these bands.
    """
    rainfall_mm_h = _nonnegative("rainfall_mm_h", rainfall_mm_h)
    catchment_km2 = _nonnegative("catchment_km2", catchment_km2)
    channel_capacity_m3s = _positive("channel_capacity_m3s",
                                     channel_capacity_m3s)
    if (scour_depth_m is None) != (allowable_scour_m is None):
        raise ValueError("scour_depth_m and allowable_scour_m must be "
                         "supplied together")
    if scour_depth_m is not None:
        scour_depth_m = _nonnegative("scour_depth_m", scour_depth_m)
        allowable_scour_m = _positive("allowable_scour_m",
                                      allowable_scour_m)
    volume_veh_h = _nonnegative("volume_veh_h", volume_veh_h)
    alt_route_km = _nonnegative("alt_route_km", alt_route_km)
    alt_speed_kmh = _positive("alt_speed_kmh", alt_speed_kmh)
    wadi = wadi_closure_risk(rainfall_mm_h, catchment_km2,
                             channel_capacity_m3s)
    # Recompute runoff unrounded for the ratio (wadi dict rounds to 0.1).
    runoff = 0.6 * rainfall_mm_h * catchment_km2 / 3.6
    flow_ratio = runoff / channel_capacity_m3s
    scour_ratio = (scour_depth_m / allowable_scour_m
                   if scour_depth_m is not None else None)
    governing_ratio = max(flow_ratio, scour_ratio or 0.0)
    governing = ("scour" if scour_ratio is not None
                 and scour_ratio > flow_ratio else "flow")
    if governing_ratio >= 1.0:
        action = "divert_traffic"
    elif governing_ratio >= 0.7:
        action = "restrict_heavy_and_prepare_diversion"
    elif governing_ratio >= 0.5:
        action = "monitor"
    else:
        action = "normal"
    divert = action == "divert_traffic"
    potential = wadi_diversion(closed=True, alt_route_km=alt_route_km,
                               alt_speed_kmh=alt_speed_kmh,
                               volume_veh_h=volume_veh_h)
    charged = wadi_diversion(closed=divert, alt_route_km=alt_route_km,
                             alt_speed_kmh=alt_speed_kmh,
                             volume_veh_h=volume_veh_h)
    return {
        "runoff_m3s": round(runoff, 3),
        "wadi_risk": wadi["risk"],
        "flow_ratio": round(flow_ratio, 4),
        "scour_ratio": (round(scour_ratio, 4)
                        if scour_ratio is not None else None),
        "governing": governing,
        "governing_ratio": round(governing_ratio, 4),
        "action": action,
        "divert_traffic": divert,
        "restrict_heavy_vehicles": governing_ratio >= 0.7,
        "diversion_extra_min_per_veh": charged["extra_min"],
        "veh_hours_lost_per_h": charged["veh_hours_lost_per_h"],
        "potential_extra_min_per_veh": potential["extra_min"],
        "potential_veh_hours_lost_per_h": potential["veh_hours_lost_per_h"],
        "screening_only": True,
    }


# ------------------------------------------------------- expansion joints

def _alpha(material, alpha_per_c):
    if alpha_per_c is not None:
        return _positive("alpha_per_c", alpha_per_c)
    if material not in THERMAL_EXPANSION_PER_C:
        raise ValueError(
            f"material must be one of {sorted(THERMAL_EXPANSION_PER_C)} "
            "or supply alpha_per_c")
    return THERMAL_EXPANSION_PER_C[material]


def thermal_movement_mm(length_m, delta_temp_c, material="steel",
                        alpha_per_c=None):
    """Free thermal movement (mm): ``alpha * L * delta_T * 1000``.

    Signed: positive ``delta_temp_c`` (warming) expands, negative
    contracts.  A 50 m steel deck through 40 degC moves 24 mm; the
    same deck in concrete 20 mm, in aluminium 46 mm -- material and
    length matter as much as the Gulf temperature swing itself.
    ``alpha_per_c`` overrides the material table for composite decks.
    """
    length_m = _positive("length_m", length_m)
    delta_temp_c = _finite("delta_temp_c", delta_temp_c)
    alpha = _alpha(material, alpha_per_c)
    return alpha * length_m * delta_temp_c * 1000.0


def expansion_joint_movement(bridge_length_m, temp_min_c=0.0,
                             temp_max_c=60.0, install_temp_c=25.0,
                             material="steel", alpha_per_c=None,
                             joint_capacity_mm=None,
                             installed_gap_mm=None, margin_factor=1.25):
    """Expansion-joint movement range over a Gulf temperature cycle.

    ``bridge_length_m`` is the length contributing movement to this
    joint (distance to the fixed bearing / point of zero movement,
    not necessarily the whole bridge).  Defaults are effective deck
    temperatures 0-60 degC installed at 25 degC: a 50 m steel length
    then has a 36 mm total range, closing 21 mm from installation to
    the hottest deck and opening 15 mm to the coldest.  Returns the
    range, expansion/contraction from installation, a recommended
    capacity (range x ``margin_factor``, default 1.25, for debris,
    rotation and setting tolerance), and -- when supplied -- utilisation
    against ``joint_capacity_mm`` (``adequate`` <= 0.85 of capacity,
    ``marginal`` <= 1.0, else ``exceeds_capacity``) and the residual
    gap at temperature extremes for an ``installed_gap_mm`` set at
    installation temperature (``joint_closes`` if it reaches zero on
    the hottest deck: pounding / locked-joint territory).

    Free movement only: creep, shrinkage, bearing friction and
    temperature gradients are excluded, and joint/bearing selection
    remains a design task.
    """
    bridge_length_m = _positive("bridge_length_m", bridge_length_m)
    temp_min_c = _finite("temp_min_c", temp_min_c)
    temp_max_c = _finite("temp_max_c", temp_max_c)
    install_temp_c = _finite("install_temp_c", install_temp_c)
    if temp_max_c < temp_min_c:
        raise ValueError("temp_max_c must be >= temp_min_c")
    if not temp_min_c <= install_temp_c <= temp_max_c:
        raise ValueError("install_temp_c must lie within "
                         "[temp_min_c, temp_max_c]")
    alpha = _alpha(material, alpha_per_c)
    margin_factor = _positive("margin_factor", margin_factor)
    if joint_capacity_mm is not None:
        joint_capacity_mm = _positive("joint_capacity_mm",
                                      joint_capacity_mm)
    if installed_gap_mm is not None:
        installed_gap_mm = _nonnegative("installed_gap_mm",
                                        installed_gap_mm)
    movement_range = thermal_movement_mm(
        bridge_length_m, temp_max_c - temp_min_c, alpha_per_c=alpha)
    expansion = thermal_movement_mm(
        bridge_length_m, temp_max_c - install_temp_c, alpha_per_c=alpha)
    contraction = thermal_movement_mm(
        bridge_length_m, install_temp_c - temp_min_c, alpha_per_c=alpha)
    result = {
        "alpha_per_c": alpha,
        "movement_range_mm": round(movement_range, 3),
        "expansion_from_install_mm": round(expansion, 3),
        "contraction_from_install_mm": round(contraction, 3),
        "recommended_capacity_mm": round(movement_range * margin_factor, 3),
        "screening_only": True,
    }
    if joint_capacity_mm is not None:
        utilisation = movement_range / joint_capacity_mm
        result["capacity_utilisation"] = round(utilisation, 4)
        result["status"] = ("adequate" if utilisation <= 0.85 else
                            "marginal" if utilisation <= 1.0 else
                            "exceeds_capacity")
    if installed_gap_mm is not None:
        gap_hot = installed_gap_mm - expansion
        result["gap_at_max_temp_mm"] = round(gap_hot, 3)
        result["gap_at_min_temp_mm"] = round(
            installed_gap_mm + contraction, 3)
        result["joint_closes"] = gap_hot <= 0.0
    return result


# ------------------------------------------------------------ deck drainage

def deck_runoff_m3s(deck_length_m, deck_width_m, rainfall_mm_h,
                    runoff_coeff=0.95):
    """Rational-method deck runoff (m3/s): ``C * i * A / 3.6e6``.

    ``i`` in mm/h over deck area in m2; the divisor converts
    mm/h.m2 to m3/s.  ``runoff_coeff`` defaults to 0.95 (impervious
    deck; use less only with justification -- a bridge deck sheds
    essentially everything that falls on it).  Intense short Gulf
    storms, not daily totals, are the input that matters: state the
    return period of the intensity used.
    """
    deck_length_m = _positive("deck_length_m", deck_length_m)
    deck_width_m = _positive("deck_width_m", deck_width_m)
    rainfall_mm_h = _nonnegative("rainfall_mm_h", rainfall_mm_h)
    runoff_coeff = _share("runoff_coeff", runoff_coeff)
    return (runoff_coeff * rainfall_mm_h * deck_length_m * deck_width_m
            / 3.6e6)


def scupper_capacity_m3s(drain_diameter_m=0.15, ponding_head_m=0.05,
                         discharge_coeff=0.6):
    """Orifice-flow capacity (m3/s) of one deck scupper/drain.

    ``Cd * A * sqrt(2*g*h)`` with ``A`` the drain bore area and ``h``
    the ponding head above it.  A 150 mm drain under 50 mm of head at
    Cd 0.6 passes about 10.5 L/s.  Inlet control, grate blockage and
    downpipe capacity can each govern below this number -- the
    drainage screen's ``clogging_share`` is the place to allow for
    sand/debris blockage, a real Gulf maintenance issue.
    """
    drain_diameter_m = _positive("drain_diameter_m", drain_diameter_m)
    ponding_head_m = _nonnegative("ponding_head_m", ponding_head_m)
    discharge_coeff = _share("discharge_coeff", discharge_coeff)
    area = math.pi * drain_diameter_m ** 2 / 4.0
    return discharge_coeff * area * math.sqrt(
        2.0 * _GRAVITY_M_S2 * ponding_head_m)


def deck_drainage_screen(deck_length_m, deck_width_m, rainfall_mm_h,
                         drain_count, runoff_coeff=0.95,
                         drain_capacity_each_m3s=None,
                         drain_diameter_m=0.15, ponding_head_m=0.05,
                         discharge_coeff=0.6, clogging_share=0.0):
    """Deck runoff versus total scupper capacity.

    Capacity is ``drain_count`` x per-drain capacity (from
    :func:`scupper_capacity_m3s`, or ``drain_capacity_each_m3s`` when
    a rated inlet is known) x ``(1 - clogging_share)``.  Returns
    runoff, capacity, utilisation, excess flow and its equivalent
    ponding rise rate over the deck (mm/h), the drain count required
    at the same per-drain capacity, and a status: ``adequate``
    (utilisation <= 0.85), ``marginal`` (<= 1.0) or ``inadequate``.
    Zero drains or zero head with rain falling is inadequate with
    infinite utilisation.  Spread/gutter hydraulics and drain spacing
    are not modelled -- capacity in total does not guarantee water
    reaches a drain before it ponds in a wheel track.
    """
    deck_length_m = _positive("deck_length_m", deck_length_m)
    deck_width_m = _positive("deck_width_m", deck_width_m)
    drain_count = _count("drain_count", drain_count, 0)
    clogging_share = _share("clogging_share", clogging_share)
    runoff = deck_runoff_m3s(deck_length_m, deck_width_m, rainfall_mm_h,
                             runoff_coeff=runoff_coeff)
    if drain_capacity_each_m3s is None:
        each = scupper_capacity_m3s(drain_diameter_m, ponding_head_m,
                                    discharge_coeff)
    else:
        each = _nonnegative("drain_capacity_each_m3s",
                            drain_capacity_each_m3s)
    effective_each = each * (1.0 - clogging_share)
    capacity = drain_count * effective_each
    if runoff == 0.0:
        utilisation = 0.0
    elif capacity == 0.0:
        utilisation = math.inf
    else:
        utilisation = runoff / capacity
    excess = max(0.0, runoff - capacity)
    area = deck_length_m * deck_width_m
    if effective_each > 0:
        required = int(math.ceil(runoff / effective_each)) \
            if runoff > 0 else 0
    else:
        required = None
    status = ("adequate" if utilisation <= 0.85 else
              "marginal" if utilisation <= 1.0 else "inadequate")
    return {
        "deck_area_m2": round(area, 3),
        "runoff_m3s": round(runoff, 6),
        "runoff_litres_s": round(runoff * 1000.0, 3),
        "capacity_each_m3s": round(each, 6),
        "total_capacity_m3s": round(capacity, 6),
        "utilisation": (round(utilisation, 4)
                        if math.isfinite(utilisation) else math.inf),
        "excess_m3s": round(excess, 6),
        "ponding_rise_mm_h": round(excess / area * 3.6e6, 3),
        "required_drains": required,
        "status": status,
        "screening_only": True,
    }


# ------------------------------------------------------------------ fatigue

def trucks_per_day_on_lane(aadt, truck_share, directional_factor=0.5,
                           lane_factor=1.0):
    """Trucks/day on the fatigue-critical lane from traffic counts.

    ``AADT * truck_share * directional_factor * lane_factor`` with
    the same conventions as the pavement module (balanced directions
    0.5; lane factor 1.0 puts every directional truck over the detail,
    right for a single-lane direction or a slow-lane girder).  The
    result feeds :func:`cumulative_truck_cycles` /
    :func:`fatigue_damage_screen`.
    """
    aadt = _nonnegative("aadt", aadt)
    truck_share = _share("truck_share", truck_share)
    directional_factor = _share("directional_factor", directional_factor)
    lane_factor = _share("lane_factor", lane_factor)
    return aadt * truck_share * directional_factor * lane_factor


def cumulative_truck_cycles(trucks_per_day, years, growth_rate=0.0,
                            cycles_per_truck=1.0, lane_share=1.0,
                            days_per_year=365.0):
    """Fatigue stress cycles accumulated over ``years`` of truck traffic.

    First-year cycles are ``trucks_per_day * days * lane_share *
    cycles_per_truck``, accumulated at constant ``growth_rate`` via
    the pavement module's growth factor.  ``cycles_per_truck``
    defaults to 1 governing cycle per truck; use the axle-group count
    (or a rainflow-derived equivalent) for details that respond to
    each axle group, and ``lane_share`` < 1 when ``trucks_per_day``
    is a whole-direction count split across lanes/girders.
    """
    trucks_per_day = _nonnegative("trucks_per_day", trucks_per_day)
    years = _nonnegative("years", years)
    growth_rate = _growth_rate(growth_rate)
    cycles_per_truck = _nonnegative("cycles_per_truck", cycles_per_truck)
    lane_share = _share("lane_share", lane_share)
    days_per_year = _positive("days_per_year", days_per_year)
    annual = trucks_per_day * days_per_year * lane_share * cycles_per_truck
    return annual * growth_factor(growth_rate, years)


def fatigue_damage_screen(trucks_per_day, years, stress_range_mpa,
                          reference_stress_mpa=71.0,
                          reference_cycles=2_000_000.0, sn_exponent=3.0,
                          growth_rate=0.0, cycles_per_truck=1.0,
                          lane_share=1.0, days_per_year=365.0):
    """Miner fatigue damage from truck counts against an S-N reference.

    Allowable cycles at the detail's stress range follow a
    single-slope S-N curve ``N = N_ref * (S_ref / S)^m`` (defaults
    ``N_ref`` = 2 million cycles at ``S_ref`` = 71 MPa, ``m`` = 3 --
    a welded-detail-*style* placeholder the engineer must replace with
    the actual detail category).  Damage is applied cycles
    (:func:`cumulative_truck_cycles`) over ``N``; status is ``low``
    (< 0.5), ``watch`` (< 1.0) or ``exceeds_screening_life``
    (>= 1.0).  Also returns equivalent cycles at the reference stress
    (damage x ``N_ref``), total screening life in years from new
    (inverting the growth accumulation; infinite with no trucks, no
    stress range, or decline so steep the cycles are never reached)
    and remaining years after ``years`` already served.

    One stress range for every truck is a strong simplification:
    overloaded trucks raise ``S`` and damage scales with ``S^m``, so
    a small overloaded share can dominate -- screen that by raising
    ``stress_range_mpa`` or splitting the fleet, not by trusting the
    average truck.
    """
    trucks_per_day = _nonnegative("trucks_per_day", trucks_per_day)
    years = _nonnegative("years", years)
    stress_range_mpa = _nonnegative("stress_range_mpa", stress_range_mpa)
    reference_stress_mpa = _positive("reference_stress_mpa",
                                     reference_stress_mpa)
    reference_cycles = _positive("reference_cycles", reference_cycles)
    sn_exponent = _positive("sn_exponent", sn_exponent)
    growth_rate = _growth_rate(growth_rate)
    cycles = cumulative_truck_cycles(
        trucks_per_day, years, growth_rate=growth_rate,
        cycles_per_truck=cycles_per_truck, lane_share=lane_share,
        days_per_year=days_per_year)
    annual = cumulative_truck_cycles(
        trucks_per_day, 1.0, growth_rate=0.0,
        cycles_per_truck=cycles_per_truck, lane_share=lane_share,
        days_per_year=days_per_year)
    if stress_range_mpa == 0.0:
        allowable = math.inf
        damage = 0.0
    else:
        allowable = reference_cycles * (
            reference_stress_mpa / stress_range_mpa) ** sn_exponent
        damage = cycles / allowable
    if annual == 0.0 or math.isinf(allowable):
        total_life = math.inf
    elif growth_rate == 0.0:
        total_life = allowable / annual
    else:
        argument = 1.0 + growth_rate * allowable / annual
        total_life = (math.log(argument) / math.log1p(growth_rate)
                      if argument > 0 else math.inf)
    remaining = (max(0.0, total_life - years)
                 if math.isfinite(total_life) else math.inf)
    status = ("low" if damage < 0.5 else
              "watch" if damage < 1.0 else "exceeds_screening_life")
    return {
        "applied_cycles": round(cycles, 3),
        "allowable_cycles": (round(allowable, 3)
                             if math.isfinite(allowable) else math.inf),
        "equivalent_reference_cycles": round(damage * reference_cycles, 3),
        "damage": round(damage, 6),
        "status": status,
        "total_life_years": (round(total_life, 3)
                             if math.isfinite(total_life) else math.inf),
        "remaining_life_years": (round(remaining, 3)
                                 if math.isfinite(remaining) else math.inf),
        "screening_only": True,
    }
