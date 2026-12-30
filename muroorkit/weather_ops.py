"""Weather operations screening for roads, rail and outdoor events.

Preliminary, educational models only -- NOT a traffic-management,
road-closure, railway-safety, structural or event-safety standard, and
never a substitute for the responsible authority's live observations,
forecasts and operating rules.  The mechanisms screened here are the
ones that repeatedly bite in Saudi/Gulf operations: fog (and dust)
shrinking sight distance below stopping distance, rare intense rain
cutting road capacity, dust storms forcing closure decisions, extreme
heat loading rails and concrete slabs toward buckling/blow-up,
lightning suspending outdoor events, and crosswind gusts rolling
high-sided (especially empty) trucks.  Each function states its
assumptions and exposes its thresholds as parameters so a local
operator can replace every placeholder with their own rule.

Stated assumptions (calibrate every one locally):

* Fog/dust speed advisory equates usable sight distance
  (``usable_visibility_share`` of measured visibility, default 0.9)
  with stopping distance ``v*t_react + v^2/(2*a)``.  Defaults
  (2.5 s reaction, 3.0 m/s2 comfortable-wet deceleration) are
  screening placeholders, not design values; gradient, surface
  friction, vehicle mix and driver behaviour are not modelled.  The
  advisory is rounded *down* to a stated increment and never exceeds
  the posted speed.  It is a physics ceiling, not a guarantee that
  driving at that speed in fog is safe -- pile-ups are a
  speed-variance and following-distance problem too.
* Rain capacity/speed factors are saturating exponentials of rainfall
  intensity, ``1 - max_reduction*(1 - exp(-rain/k))``: the first
  millimetres per hour do most of the damage (spray, wet friction,
  driver caution) and the factor asymptotes instead of falling
  without bound.  Default asymptotes (capacity -35%, speed -25%)
  are placeholders in the range reported for heavy rain in the
  literature, not measured Saudi values; flooding, ponding depth,
  drainage state and incidents are NOT modelled, and a flooded road
  has zero capacity whatever this factor says.
* Dust-storm closure bands on visibility (default: advisory below
  1,000 m, restriction below 500 m, closure recommended below
  200 m) plus a one-band escalation at a stated gust threshold are
  explicit placeholders for a local rule that does not exist in this
  module.  Sand accumulation on the carriageway, multi-vehicle
  crash risk and forecast uncertainty are not modelled.
* Rail heat buckling is a screen, not a track-stability analysis:
  fully restrained thermal stress ``E*alpha*dT`` above the rail
  stress-free (neutral) temperature, compared with a user-supplied
  critical temperature rise.  Real buckling depends on ballast
  resistance, alignment defects, curvature, maintenance disturbance
  and vehicle loads, none of which are in here -- the margin to the
  stated critical rise is the output to calibrate, not a prediction
  that track buckles at that temperature.
* Road heat screen is concrete-slab thermal expansion closing a
  joint gap (``alpha*L*dT`` vs gap).  Asphalt rutting/blow-up,
  slab curling, dowel lock-up and subgrade moisture are excluded
  (see ``climate_roads`` for asphalt temperature/rutting screens).
* Lightning delay encodes a configurable "wait N minutes after the
  last strike within R km" policy (defaults 30 min / 10 km are
  placeholders echoing common event practice, not an asserted
  standard).  It does not detect lightning, forecast cells, or
  account for structures/shelters; every new strike inside the
  radius resets the clock.
* Truck rollover is a static moment balance: crosswind force
  ``0.5*rho*v_gust^2*Cd*A`` acting at a stated pressure-centre
  height (plus optional curve lateral-acceleration moment) versus
  restoring moment ``m*g*track/2``.  Suspension roll, load shift,
  steering input, gust duration/spatial extent, shielding and
  driver correction are not modelled, so a safety factor above 1
  is not a promise the truck stays upright.

Pure standard library.
"""
import math

__all__ = [
    "stopping_distance_m",
    "fog_speed_advisory",
    "required_visibility_for_speed",
    "rain_capacity_reduction",
    "dust_storm_closure_assessment",
    "rail_heat_buckling_screen",
    "road_heat_buckling_screen",
    "lightning_distance_from_thunder",
    "lightning_event_delay",
    "wind_truck_rollover_screen",
    "critical_crosswind_speed",
    "weather_ops_summary",
]

_G = 9.80665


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


# ------------------------------------------------------------- fog / sight

def stopping_distance_m(speed_kmh, reaction_time_s=2.5,
                        deceleration_m_s2=3.0):
    """Stopping distance (m): reaction distance + braking distance.

    ``d = v*t_react + v^2/(2*a)`` with ``v`` in m/s.  Defaults are
    screening placeholders (2.5 s, 3.0 m/s2 comfortable wet braking);
    emergency deceleration on a good dry surface is far higher, and
    a laden truck on a wet downgrade far lower -- state your own.
    """
    speed_kmh = _nonnegative("speed_kmh", speed_kmh)
    reaction_time_s = _nonnegative("reaction_time_s", reaction_time_s)
    deceleration_m_s2 = _positive("deceleration_m_s2", deceleration_m_s2)
    v = speed_kmh / 3.6
    return v * reaction_time_s + v * v / (2.0 * deceleration_m_s2)


def fog_speed_advisory(visibility_m, posted_speed_kmh=120.0,
                       reaction_time_s=2.5, deceleration_m_s2=3.0,
                       usable_visibility_share=0.9,
                       advisory_increment_kmh=10.0,
                       minimum_advisory_kmh=0.0):
    """Advisory speed whose stopping distance fits the visibility.

    Solves ``v*t + v^2/(2*a) = usable_share * visibility`` exactly
    (positive quadratic root), caps at ``posted_speed_kmh`` and
    rounds *down* to ``advisory_increment_kmh`` (set 1 for an
    unrounded-to-10 value), never below ``minimum_advisory_kmh``.
    Bands on visibility (placeholders): >= 1,000 m ``clear``,
    >= 500 ``mist``, >= 200 ``fog``, >= 50 ``dense_fog``, otherwise
    ``very_dense_fog``.  ``stopping_distance_at_posted_m`` versus
    ``usable_visibility_m`` shows how badly the posted speed
    overruns what a driver can see -- the core fog pile-up mechanism.
    ``advisory_below_posted`` flags that the screen wants a reduction
    at all.  This is a ceiling from sight distance alone; it says
    nothing about following distance or speed variance between
    vehicles, which is where fog crashes actually happen.
    """
    visibility_m = _nonnegative("visibility_m", visibility_m)
    posted_speed_kmh = _positive("posted_speed_kmh", posted_speed_kmh)
    reaction_time_s = _nonnegative("reaction_time_s", reaction_time_s)
    deceleration_m_s2 = _positive("deceleration_m_s2", deceleration_m_s2)
    usable_visibility_share = _share(
        "usable_visibility_share", usable_visibility_share)
    advisory_increment_kmh = _positive(
        "advisory_increment_kmh", advisory_increment_kmh)
    minimum_advisory_kmh = _nonnegative(
        "minimum_advisory_kmh", minimum_advisory_kmh)
    if minimum_advisory_kmh > posted_speed_kmh:
        raise ValueError(
            "minimum_advisory_kmh cannot exceed posted_speed_kmh")
    usable = usable_visibility_share * visibility_m
    a, t = deceleration_m_s2, reaction_time_s
    # v^2/(2a) + t v - usable = 0  ->  v = -a t + sqrt((a t)^2 + 2 a usable)
    v_ms = -a * t + math.sqrt((a * t) ** 2 + 2.0 * a * usable)
    physics_kmh = v_ms * 3.6
    capped = min(physics_kmh, posted_speed_kmh)
    rounded = math.floor(capped / advisory_increment_kmh) \
        * advisory_increment_kmh
    # A posted speed that is not a multiple of the increment should
    # not be rounded down when visibility is ample.
    if physics_kmh >= posted_speed_kmh:
        rounded = posted_speed_kmh
    advisory = max(minimum_advisory_kmh, rounded)
    if visibility_m >= 1000.0:
        band = "clear"
    elif visibility_m >= 500.0:
        band = "mist"
    elif visibility_m >= 200.0:
        band = "fog"
    elif visibility_m >= 50.0:
        band = "dense_fog"
    else:
        band = "very_dense_fog"
    stopping_posted = stopping_distance_m(
        posted_speed_kmh, reaction_time_s, deceleration_m_s2)
    return {
        "visibility_m": visibility_m,
        "usable_visibility_m": round(usable, 3),
        "band": band,
        "posted_speed_kmh": posted_speed_kmh,
        "physics_speed_kmh": round(physics_kmh, 3),
        "advisory_speed_kmh": min(posted_speed_kmh,
                                  round(advisory, 3)),
        "advisory_below_posted": advisory < posted_speed_kmh,
        "speed_reduction_kmh": round(posted_speed_kmh - advisory, 3),
        "stopping_distance_at_posted_m": round(stopping_posted, 3),
        "stopping_distance_at_advisory_m": round(stopping_distance_m(
            advisory, reaction_time_s, deceleration_m_s2), 3),
        "posted_speed_overruns_visibility": stopping_posted > usable,
    }


def required_visibility_for_speed(speed_kmh, reaction_time_s=2.5,
                                  deceleration_m_s2=3.0,
                                  usable_visibility_share=0.9):
    """Visibility (m) at which ``speed_kmh`` exactly fits sight distance.

    Inverse of :func:`fog_speed_advisory` before capping/rounding:
    ``stopping_distance / usable_share``.  A usable share of 0 means
    no finite visibility suffices (``inf``) unless speed is 0.
    Use it to set variable-message-sign thresholds: e.g. the
    visibility below which a 120 km/h road should already be
    advising less.
    """
    speed_kmh = _nonnegative("speed_kmh", speed_kmh)
    usable_visibility_share = _share(
        "usable_visibility_share", usable_visibility_share)
    distance = stopping_distance_m(
        speed_kmh, reaction_time_s, deceleration_m_s2)
    if distance == 0.0:
        return 0.0
    if usable_visibility_share == 0.0:
        return math.inf
    return distance / usable_visibility_share


# --------------------------------------------------------------------- rain

def rain_capacity_reduction(dry_capacity_veh_h, rainfall_mm_h,
                            dry_free_flow_speed_kmh=None,
                            demand_veh_h=None,
                            max_capacity_reduction_share=0.35,
                            capacity_rain_scale_mm_h=10.0,
                            max_speed_reduction_share=0.25,
                            speed_rain_scale_mm_h=15.0):
    """Wet-weather capacity (and speed) factor from rainfall intensity.

    ``factor = 1 - max_reduction * (1 - exp(-rain/scale))`` applied
    separately to capacity and free-flow speed.  Defaults: capacity
    asymptotes to 65% of dry (factor 0.779 at 10 mm/h, 0.698 at
    25 mm/h), speed to 75%.  Bands on intensity (placeholders):
    0 ``dry``, < 2.5 ``light``, < 10 ``moderate``, < 25 ``heavy``,
    otherwise ``intense`` mm/h.  With ``demand_veh_h`` the result
    adds dry/wet v/c and flags ``rain_tips_over_capacity`` -- demand
    the dry road absorbs but the wet road does not, the usual
    first-rain-of-the-season failure.  Flooding/ponding is not
    modelled: standing water can take capacity to zero regardless.
    """
    dry_capacity_veh_h = _nonnegative(
        "dry_capacity_veh_h", dry_capacity_veh_h)
    rainfall_mm_h = _nonnegative("rainfall_mm_h", rainfall_mm_h)
    max_capacity_reduction_share = _share(
        "max_capacity_reduction_share", max_capacity_reduction_share)
    capacity_rain_scale_mm_h = _positive(
        "capacity_rain_scale_mm_h", capacity_rain_scale_mm_h)
    max_speed_reduction_share = _share(
        "max_speed_reduction_share", max_speed_reduction_share)
    speed_rain_scale_mm_h = _positive(
        "speed_rain_scale_mm_h", speed_rain_scale_mm_h)
    capacity_factor = 1.0 - max_capacity_reduction_share * (
        1.0 - math.exp(-rainfall_mm_h / capacity_rain_scale_mm_h))
    speed_factor = 1.0 - max_speed_reduction_share * (
        1.0 - math.exp(-rainfall_mm_h / speed_rain_scale_mm_h))
    wet_capacity = dry_capacity_veh_h * capacity_factor
    if rainfall_mm_h == 0.0:
        band = "dry"
    elif rainfall_mm_h < 2.5:
        band = "light"
    elif rainfall_mm_h < 10.0:
        band = "moderate"
    elif rainfall_mm_h < 25.0:
        band = "heavy"
    else:
        band = "intense"
    result = {
        "rainfall_mm_h": rainfall_mm_h,
        "band": band,
        "dry_capacity_veh_h": dry_capacity_veh_h,
        "capacity_factor": round(capacity_factor, 6),
        "wet_capacity_veh_h": round(wet_capacity, 3),
        "capacity_lost_veh_h": round(dry_capacity_veh_h - wet_capacity, 3),
        "capacity_reduction_share": round(1.0 - capacity_factor, 6),
        "speed_factor": round(speed_factor, 6),
    }
    if dry_free_flow_speed_kmh is not None:
        dry_free_flow_speed_kmh = _positive(
            "dry_free_flow_speed_kmh", dry_free_flow_speed_kmh)
        result["dry_free_flow_speed_kmh"] = dry_free_flow_speed_kmh
        result["wet_free_flow_speed_kmh"] = round(
            dry_free_flow_speed_kmh * speed_factor, 3)
    if demand_veh_h is not None:
        demand_veh_h = _nonnegative("demand_veh_h", demand_veh_h)
        dry_vc = (demand_veh_h / dry_capacity_veh_h
                  if dry_capacity_veh_h > 0
                  else (math.inf if demand_veh_h > 0 else 0.0))
        wet_vc = (demand_veh_h / wet_capacity
                  if wet_capacity > 0
                  else (math.inf if demand_veh_h > 0 else 0.0))
        result["demand_veh_h"] = demand_veh_h
        result["dry_vc_ratio"] = round(dry_vc, 6) \
            if math.isfinite(dry_vc) else math.inf
        result["wet_vc_ratio"] = round(wet_vc, 6) \
            if math.isfinite(wet_vc) else math.inf
        result["rain_tips_over_capacity"] = dry_vc <= 1.0 < wet_vc
        result["oversaturated_wet"] = wet_vc > 1.0
    return result


# --------------------------------------------------------------- dust storm

_DUST_LEVELS = ("normal", "advisory", "restricted", "closure_recommended")
_DUST_ACTIONS = {
    "normal": "open; routine monitoring",
    "advisory": "open; warn drivers, advisory speed, lights on",
    "restricted": "restrict high-sided/empty trucks and towing; "
                  "consider convoy or escorted running",
    "closure_recommended": "close to general traffic until "
                           "visibility recovers; hold at safe areas",
}


def dust_storm_closure_assessment(
        visibility_m, gust_speed_kmh=0.0, posted_speed_kmh=120.0,
        advisory_below_m=1000.0, restricted_below_m=500.0,
        closure_below_m=200.0, gust_escalation_kmh=80.0,
        expected_duration_h=None, traffic_veh_h=None,
        diverted_share=0.0):
    """Dust-storm road-status screen from visibility (and gusts).

    Visibility bands (all thresholds are placeholders for the local
    rule -- replace them): at/above ``advisory_below_m`` ``normal``,
    then ``advisory``, ``restricted`` below ``restricted_below_m``,
    ``closure_recommended`` below ``closure_below_m``.  A gust at or
    above ``gust_escalation_kmh`` escalates one band (capped at
    closure), because blowing sand plus vehicle instability is worse
    than either alone; set the threshold to ``inf``-like large values
    via a very large number to disable.  The advisory speed reuses
    :func:`fog_speed_advisory` -- dust and fog are the same sight-
    distance physics.  With ``expected_duration_h`` and
    ``traffic_veh_h``, ``vehicles_affected`` counts vehicles that
    would arrive during the episode and ``vehicles_held`` applies
    ``diverted_share`` (share that divert or cancel instead of
    waiting) -- the holding-area / diversion sizing number.  Sand
    deposition depth and post-storm clean-up time are not modelled.
    """
    visibility_m = _nonnegative("visibility_m", visibility_m)
    gust_speed_kmh = _nonnegative("gust_speed_kmh", gust_speed_kmh)
    advisory_below_m = _positive("advisory_below_m", advisory_below_m)
    restricted_below_m = _positive(
        "restricted_below_m", restricted_below_m)
    closure_below_m = _positive("closure_below_m", closure_below_m)
    gust_escalation_kmh = _positive(
        "gust_escalation_kmh", gust_escalation_kmh)
    diverted_share = _share("diverted_share", diverted_share)
    if not closure_below_m < restricted_below_m < advisory_below_m:
        raise ValueError(
            "thresholds must satisfy closure < restricted < advisory")
    if visibility_m >= advisory_below_m:
        level = 0
    elif visibility_m >= restricted_below_m:
        level = 1
    elif visibility_m >= closure_below_m:
        level = 2
    else:
        level = 3
    gust_escalated = gust_speed_kmh >= gust_escalation_kmh and level < 3
    if gust_speed_kmh >= gust_escalation_kmh:
        level = min(3, level + 1)
    status = _DUST_LEVELS[level]
    fog = fog_speed_advisory(visibility_m,
                             posted_speed_kmh=posted_speed_kmh)
    result = {
        "visibility_m": visibility_m,
        "gust_speed_kmh": gust_speed_kmh,
        "status": status,
        "severity_level": level,
        "gust_escalated": bool(gust_escalated),
        "closure_recommended": status == "closure_recommended",
        "recommended_action": _DUST_ACTIONS[status],
        "advisory_speed_kmh": fog["advisory_speed_kmh"],
        "thresholds_m": {
            "advisory_below": advisory_below_m,
            "restricted_below": restricted_below_m,
            "closure_below": closure_below_m,
        },
    }
    if expected_duration_h is not None or traffic_veh_h is not None:
        if expected_duration_h is None or traffic_veh_h is None:
            raise ValueError(
                "expected_duration_h and traffic_veh_h go together")
        expected_duration_h = _nonnegative(
            "expected_duration_h", expected_duration_h)
        traffic_veh_h = _nonnegative("traffic_veh_h", traffic_veh_h)
        affected = traffic_veh_h * expected_duration_h
        result["expected_duration_h"] = expected_duration_h
        result["traffic_veh_h"] = traffic_veh_h
        result["vehicles_affected"] = round(affected, 3)
        result["vehicles_held"] = round(
            affected * (1.0 - diverted_share), 3)
        result["vehicles_diverted_or_cancelled"] = round(
            affected * diverted_share, 3)
    return result


# --------------------------------------------------------------------- heat

def rail_heat_buckling_screen(rail_temp_c, stress_free_temp_c=35.0,
                              critical_temp_rise_c=35.0,
                              rail_area_m2_per_rail=0.0077, rails=2,
                              youngs_modulus_gpa=200.0,
                              thermal_expansion_per_c=12e-6,
                              watch_margin_c=10.0):
    """Rail thermal-force / heat-buckling margin screen.

    Fully restrained continuously-welded rail above its stress-free
    (neutral) temperature carries compressive stress
    ``E * alpha * dT`` (default steel values give 2.4 MPa per degC,
    so 30 degC above neutral is 72 MPa -- about 554 kN per rail at
    the default 7,700 mm2 section).  Below neutral the stress is
    tensile (reported negative; winter pull-apart is the mirror
    risk, not screened further here).  ``margin_to_critical_c``
    compares the rise above neutral with the user-supplied
    ``critical_temp_rise_c`` placeholder: bands are ``normal``
    (margin above ``watch_margin_c``), ``watch``, ``critical``
    (margin <= 0, i.e. at/past the stated critical rise).  The
    critical rise is where local track knowledge must enter --
    ballast, alignment, curvature and recent disturbance move it a
    lot, and this screen knows none of them.  Rail temperature, not
    air temperature, is the input: sun-heated rail commonly runs
    well above air temperature (estimate it, e.g. with the
    ``climate_roads`` surface screen, or measure it).
    """
    rail_temp_c = _finite("rail_temp_c", rail_temp_c)
    stress_free_temp_c = _finite("stress_free_temp_c", stress_free_temp_c)
    critical_temp_rise_c = _positive(
        "critical_temp_rise_c", critical_temp_rise_c)
    rail_area_m2_per_rail = _positive(
        "rail_area_m2_per_rail", rail_area_m2_per_rail)
    if isinstance(rails, bool) or not isinstance(rails, int) or rails < 1:
        raise ValueError("rails must be an integer >= 1")
    youngs_modulus_gpa = _positive(
        "youngs_modulus_gpa", youngs_modulus_gpa)
    thermal_expansion_per_c = _positive(
        "thermal_expansion_per_c", thermal_expansion_per_c)
    watch_margin_c = _nonnegative("watch_margin_c", watch_margin_c)
    rise = rail_temp_c - stress_free_temp_c
    stress_mpa = youngs_modulus_gpa * 1000.0 * thermal_expansion_per_c * rise
    force_per_rail_kn = stress_mpa * 1e6 * rail_area_m2_per_rail / 1000.0
    margin = critical_temp_rise_c - rise
    if margin <= 0.0:
        band = "critical"
    elif margin <= watch_margin_c:
        band = "watch"
    else:
        band = "normal"
    return {
        "rail_temp_c": rail_temp_c,
        "stress_free_temp_c": stress_free_temp_c,
        "temp_rise_above_neutral_c": round(rise, 3),
        "thermal_stress_mpa": round(stress_mpa, 3),
        "compressive": rise > 0,
        "force_per_rail_kn": round(force_per_rail_kn, 3),
        "total_force_kn": round(force_per_rail_kn * rails, 3),
        "critical_rail_temp_c": round(
            stress_free_temp_c + critical_temp_rise_c, 3),
        "margin_to_critical_c": round(margin, 3),
        "utilisation_of_critical_rise": round(
            rise / critical_temp_rise_c, 6),
        "band": band,
    }


def road_heat_buckling_screen(pavement_temp_c, installation_temp_c=25.0,
                              slab_length_m=5.0, joint_gap_mm=10.0,
                              thermal_expansion_per_c=10e-6,
                              watch_utilisation=0.8):
    """Concrete-slab expansion vs joint gap (blow-up) screen.

    A slab installed/last-relieved at ``installation_temp_c`` expands
    by ``alpha * L * dT``; when expansion consumes the joint gap,
    further heating becomes compressive stress and, with locked
    joints/dowels and weak support, slab blow-up risk.  Defaults
    (5 m slab, alpha 10e-6/degC, 10 mm gap) close the gap after a
    200 degC rise -- i.e. a healthy joint is not the constraint --
    while a debris-filled 2 mm effective gap on a 10 m slab closes
    after 20 degC, which a Gulf afternoon can deliver.  The point of
    the screen is exactly that sensitivity to *effective* gap.
    Bands: ``normal`` below ``watch_utilisation`` of the gap,
    ``watch`` up to gap closure, ``critical`` at/past closure.
    Cooling below installation temperature opens the joint
    (negative expansion reported honestly).  Asphalt pavements do
    not blow up this way; use the rutting screen in
    ``climate_roads`` for them.
    """
    pavement_temp_c = _finite("pavement_temp_c", pavement_temp_c)
    installation_temp_c = _finite(
        "installation_temp_c", installation_temp_c)
    slab_length_m = _positive("slab_length_m", slab_length_m)
    joint_gap_mm = _nonnegative("joint_gap_mm", joint_gap_mm)
    thermal_expansion_per_c = _positive(
        "thermal_expansion_per_c", thermal_expansion_per_c)
    watch_utilisation = _share("watch_utilisation", watch_utilisation)
    rise = pavement_temp_c - installation_temp_c
    expansion_mm = thermal_expansion_per_c * slab_length_m * rise * 1000.0
    remaining_gap = joint_gap_mm - expansion_mm
    if joint_gap_mm > 0:
        utilisation = expansion_mm / joint_gap_mm
    else:
        utilisation = math.inf if expansion_mm > 0 else 0.0
    if utilisation >= 1.0:
        band = "critical"
    elif utilisation >= watch_utilisation:
        band = "watch"
    else:
        band = "normal"
    # Temperature rise that exactly closes the gap.
    closure_rise = joint_gap_mm / (
        thermal_expansion_per_c * slab_length_m * 1000.0)
    return {
        "pavement_temp_c": pavement_temp_c,
        "installation_temp_c": installation_temp_c,
        "temp_rise_c": round(rise, 3),
        "slab_length_m": slab_length_m,
        "expansion_mm": round(expansion_mm, 4),
        "joint_gap_mm": joint_gap_mm,
        "remaining_gap_mm": round(remaining_gap, 4),
        "gap_utilisation": round(utilisation, 6)
        if math.isfinite(utilisation) else math.inf,
        "gap_closure_pavement_temp_c": round(
            installation_temp_c + closure_rise, 3),
        "margin_to_closure_c": round(
            installation_temp_c + closure_rise - pavement_temp_c, 3),
        "band": band,
    }


# ---------------------------------------------------------------- lightning

def lightning_distance_from_thunder(seconds_between_flash_and_thunder,
                                    speed_of_sound_m_s=343.0):
    """Strike distance (km) from flash-to-thunder delay.

    ``distance = delay * speed_of_sound``; at the default 343 m/s
    roughly 3 seconds per kilometre.  Sound speed varies with
    temperature/humidity and thunder audibility is unreliable in
    wind/noise -- a rough field estimate, not detection.
    """
    seconds = _nonnegative(
        "seconds_between_flash_and_thunder",
        seconds_between_flash_and_thunder)
    speed_of_sound_m_s = _positive(
        "speed_of_sound_m_s", speed_of_sound_m_s)
    return seconds * speed_of_sound_m_s / 1000.0


def lightning_event_delay(distance_to_last_strike_km,
                          minutes_since_last_strike,
                          suspension_radius_km=10.0,
                          wait_minutes_after_last_strike=30.0,
                          event_minutes_remaining=None,
                          minutes_until_curfew=None):
    """Event suspension/delay screen under a stated lightning policy.

    Policy (placeholders -- use the venue/authority rule): suspend
    while the last strike was within ``suspension_radius_km`` and
    fewer than ``wait_minutes_after_last_strike`` have elapsed since
    it; every new strike inside the radius resets the clock, which
    the caller models by calling again with fresh inputs.
    ``resume_in_minutes`` is the remaining wait (0 if clear).
    With ``event_minutes_remaining`` and ``minutes_until_curfew``
    (e.g. daylight, noise curfew, broadcast window), the result
    flags whether the wait still leaves room to finish
    (``can_finish_before_curfew``) and the shortfall if not -- the
    postpone-vs-abandon decision number.  A strike exactly at the
    radius counts as inside; exactly at the wait limit counts as
    clear to resume.
    """
    distance = _nonnegative(
        "distance_to_last_strike_km", distance_to_last_strike_km)
    elapsed = _nonnegative(
        "minutes_since_last_strike", minutes_since_last_strike)
    radius = _positive("suspension_radius_km", suspension_radius_km)
    wait = _nonnegative(
        "wait_minutes_after_last_strike", wait_minutes_after_last_strike)
    inside = distance <= radius
    resume_in = max(0.0, wait - elapsed) if inside else 0.0
    suspended = inside and elapsed < wait
    result = {
        "distance_to_last_strike_km": distance,
        "minutes_since_last_strike": elapsed,
        "suspension_radius_km": radius,
        "strike_inside_radius": inside,
        "suspended": suspended,
        "status": "suspended" if suspended else "clear_to_resume",
        "resume_in_minutes": round(resume_in, 3),
        "note": "any new strike inside the radius resets the wait",
    }
    if event_minutes_remaining is not None or minutes_until_curfew is not None:
        if event_minutes_remaining is None or minutes_until_curfew is None:
            raise ValueError(
                "event_minutes_remaining and minutes_until_curfew "
                "go together")
        event_minutes_remaining = _nonnegative(
            "event_minutes_remaining", event_minutes_remaining)
        minutes_until_curfew = _nonnegative(
            "minutes_until_curfew", minutes_until_curfew)
        needed = resume_in + event_minutes_remaining
        result["event_minutes_remaining"] = event_minutes_remaining
        result["minutes_until_curfew"] = minutes_until_curfew
        result["minutes_needed_including_wait"] = round(needed, 3)
        result["can_finish_before_curfew"] = needed <= minutes_until_curfew
        result["shortfall_minutes"] = round(
            max(0.0, needed - minutes_until_curfew), 3)
    return result


# ------------------------------------------------------------- wind rollover

def _rollover_moments(mass_kg, side_area_m2, pressure_centre_height_m,
                      track_width_m, drag_coefficient, air_density_kg_m3,
                      curve_speed_kmh, curve_radius_m, cg_height_m):
    restoring = mass_kg * _G * track_width_m / 2.0
    curve_moment = 0.0
    if curve_speed_kmh is not None or curve_radius_m is not None:
        if curve_speed_kmh is None or curve_radius_m is None:
            raise ValueError(
                "curve_speed_kmh and curve_radius_m go together")
        curve_speed_kmh = _nonnegative("curve_speed_kmh", curve_speed_kmh)
        curve_radius_m = _positive("curve_radius_m", curve_radius_m)
        cg_height_m = _positive("cg_height_m", cg_height_m)
        v = curve_speed_kmh / 3.6
        curve_moment = mass_kg * v * v / curve_radius_m * cg_height_m
    return restoring, curve_moment


def critical_crosswind_speed(mass_kg, side_area_m2,
                             pressure_centre_height_m=2.0,
                             track_width_m=1.85, drag_coefficient=1.2,
                             air_density_kg_m3=1.225,
                             curve_speed_kmh=None, curve_radius_m=None,
                             cg_height_m=1.8):
    """Gust speed (km/h) at which the static moment balance tips.

    Solves ``0.5*rho*v^2*Cd*A*h_p + curve_moment = m*g*track/2``.
    Returns 0 if curve moment alone already exceeds the restoring
    moment.  The scaling is the lesson: critical speed grows only
    with the square root of mass, so an empty high-sided truck
    (same area, a third of the mass) tips at roughly 58% of the
    loaded critical gust.  Defaults describe a generic high-sided
    truck/trailer -- state the actual vehicle.
    """
    mass_kg = _positive("mass_kg", mass_kg)
    side_area_m2 = _positive("side_area_m2", side_area_m2)
    pressure_centre_height_m = _positive(
        "pressure_centre_height_m", pressure_centre_height_m)
    track_width_m = _positive("track_width_m", track_width_m)
    drag_coefficient = _positive("drag_coefficient", drag_coefficient)
    air_density_kg_m3 = _positive("air_density_kg_m3", air_density_kg_m3)
    restoring, curve_moment = _rollover_moments(
        mass_kg, side_area_m2, pressure_centre_height_m, track_width_m,
        drag_coefficient, air_density_kg_m3, curve_speed_kmh,
        curve_radius_m, cg_height_m)
    available = restoring - curve_moment
    if available <= 0:
        return 0.0
    v_ms = math.sqrt(available / (
        0.5 * air_density_kg_m3 * drag_coefficient * side_area_m2
        * pressure_centre_height_m))
    return v_ms * 3.6


def wind_truck_rollover_screen(gust_speed_kmh, mass_kg, side_area_m2,
                               pressure_centre_height_m=2.0,
                               track_width_m=1.85, drag_coefficient=1.2,
                               air_density_kg_m3=1.225,
                               curve_speed_kmh=None, curve_radius_m=None,
                               cg_height_m=1.8):
    """Static crosswind rollover screen for a high-sided vehicle.

    Wind force ``0.5*rho*v_gust^2*Cd*A`` at the pressure-centre
    height gives the overturning moment; weight acting at half the
    track width gives the restoring moment; an optional curve adds
    ``m*v^2/r*h_cg`` of overturning moment (crosswind on a curve or
    ramp is the compounding case).  ``safety_factor`` is restoring /
    total overturning; bands: >= 2 ``low``, >= 1.5 ``moderate``,
    >= 1 ``high``, < 1 ``rollover_predicted`` by this static screen.
    ``critical_gust_kmh`` (see :func:`critical_crosswind_speed`) and
    ``gust_margin_kmh`` put the same result in forecast units, which
    is how a restriction threshold ("hold empty trailers above
    X km/h gusts") would actually be written.  Use gust, not mean,
    wind; suspension roll and load shift mean real vehicles can go
    over below the static critical speed, so restrictions should
    bite well before safety factor 1.
    """
    gust_speed_kmh = _nonnegative("gust_speed_kmh", gust_speed_kmh)
    mass_kg = _positive("mass_kg", mass_kg)
    side_area_m2 = _positive("side_area_m2", side_area_m2)
    pressure_centre_height_m = _positive(
        "pressure_centre_height_m", pressure_centre_height_m)
    track_width_m = _positive("track_width_m", track_width_m)
    drag_coefficient = _positive("drag_coefficient", drag_coefficient)
    air_density_kg_m3 = _positive("air_density_kg_m3", air_density_kg_m3)
    restoring, curve_moment = _rollover_moments(
        mass_kg, side_area_m2, pressure_centre_height_m, track_width_m,
        drag_coefficient, air_density_kg_m3, curve_speed_kmh,
        curve_radius_m, cg_height_m)
    v = gust_speed_kmh / 3.6
    wind_force_n = (0.5 * air_density_kg_m3 * v * v
                    * drag_coefficient * side_area_m2)
    wind_moment = wind_force_n * pressure_centre_height_m
    overturning = wind_moment + curve_moment
    safety_factor = (restoring / overturning if overturning > 0
                     else math.inf)
    if safety_factor >= 2.0:
        band = "low"
    elif safety_factor >= 1.5:
        band = "moderate"
    elif safety_factor >= 1.0:
        band = "high"
    else:
        band = "rollover_predicted"
    critical = critical_crosswind_speed(
        mass_kg, side_area_m2,
        pressure_centre_height_m=pressure_centre_height_m,
        track_width_m=track_width_m, drag_coefficient=drag_coefficient,
        air_density_kg_m3=air_density_kg_m3,
        curve_speed_kmh=curve_speed_kmh, curve_radius_m=curve_radius_m,
        cg_height_m=cg_height_m)
    return {
        "gust_speed_kmh": gust_speed_kmh,
        "mass_kg": mass_kg,
        "side_area_m2": side_area_m2,
        "wind_force_n": round(wind_force_n, 3),
        "wind_overturning_moment_nm": round(wind_moment, 3),
        "curve_overturning_moment_nm": round(curve_moment, 3),
        "restoring_moment_nm": round(restoring, 3),
        "safety_factor": round(safety_factor, 6)
        if math.isfinite(safety_factor) else math.inf,
        "band": band,
        "critical_gust_kmh": round(critical, 3),
        "gust_margin_kmh": round(critical - gust_speed_kmh, 3),
        "rollover_predicted": safety_factor < 1.0,
    }


# ------------------------------------------------------------------ summary

def weather_ops_summary(visibility_m=None, rainfall_mm_h=None,
                        gust_speed_kmh=None, rail_temp_c=None,
                        lightning_distance_km=None,
                        minutes_since_lightning=None):
    """Collect the headline flags from whichever inputs are supplied.

    Convenience combiner for a control-room style glance: each
    supplied observation runs its screen at default (placeholder)
    thresholds and contributes flags; ``overall`` is ``act`` if any
    closure/suspension/critical flag fires, ``watch`` if any
    advisory-level flag fires, else ``normal``.  Defaults are the
    module placeholders, so treat this as a triage sketch and call
    the individual functions with local thresholds for decisions.
    At least one input is required.
    """
    if all(v is None for v in (visibility_m, rainfall_mm_h,
                               gust_speed_kmh, rail_temp_c,
                               lightning_distance_km)):
        raise ValueError("supply at least one weather observation")
    flags = []
    details = {}
    act = False
    watch = False
    if visibility_m is not None:
        dust = dust_storm_closure_assessment(
            visibility_m, gust_speed_kmh=gust_speed_kmh or 0.0)
        details["visibility"] = dust
        if dust["closure_recommended"]:
            flags.append("road_closure_recommended_low_visibility")
            act = True
        elif dust["severity_level"] >= 1:
            flags.append(f"low_visibility_{dust['status']}")
            watch = True
    if rainfall_mm_h is not None:
        rain = rain_capacity_reduction(1.0, rainfall_mm_h)
        details["rain"] = rain
        if rain["capacity_reduction_share"] >= 0.20:
            flags.append("rain_capacity_reduction_over_20pct")
            watch = True
        elif rainfall_mm_h > 0:
            flags.append("rain_capacity_reduction")
            watch = True
    if rail_temp_c is not None:
        rail = rail_heat_buckling_screen(rail_temp_c)
        details["rail"] = rail
        if rail["band"] == "critical":
            flags.append("rail_heat_critical")
            act = True
        elif rail["band"] == "watch":
            flags.append("rail_heat_watch")
            watch = True
    if lightning_distance_km is not None:
        if minutes_since_lightning is None:
            raise ValueError(
                "minutes_since_lightning required with "
                "lightning_distance_km")
        lightning = lightning_event_delay(
            lightning_distance_km, minutes_since_lightning)
        details["lightning"] = lightning
        if lightning["suspended"]:
            flags.append("lightning_suspension")
            act = True
    if gust_speed_kmh is not None and visibility_m is None:
        # Gust alone: report it as a watch item for high-sided
        # vehicles; a rollover call needs a specific vehicle.
        details["gust_speed_kmh"] = _nonnegative(
            "gust_speed_kmh", gust_speed_kmh)
        if gust_speed_kmh >= 80.0:
            flags.append("gust_check_high_sided_vehicles")
            watch = True
    overall = "act" if act else ("watch" if watch else "normal")
    return {"overall": overall, "flags": flags, "details": details}
