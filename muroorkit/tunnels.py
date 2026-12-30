"""Road-tunnel operations screens (Saudi/Gulf context).

Preliminary, educational models only -- NOT tunnel ventilation, fire /
life-safety, lighting, structural or dangerous-goods design, and not a
substitute for the governing tunnel code (e.g. PIARC / NFPA 502 /
CIE 88 style guidance), a fire-engineering analysis, or the tunnel
operator's / regulator's dangerous-goods rules.  This module turns
traffic quantities (flow, speed, truck share) and simple tunnel
quantities (length, cross-section, exit spacing, portal capacity)
into screening numbers an engineer can sanity-check against a real
design: fresh-air demand to dilute carbon monoxide, the air movement
traffic itself induces (piston effect), occupant egress time, portal
queueing and spillback, truck speed on the tunnel gradient, daytime
lighting luminance transition at the portal, and a dangerous-goods
restriction screen.

Stated assumptions (calibrate every one locally; none of these is a
Saudi regulation):

* Ventilation is a steady, well-mixed CO mass balance only.  The
  required airflow dilutes the fleet's CO generation from the ambient
  concentration to a user-supplied limit.  NO2, visibility /
  particulates, heat, and -- above all -- smoke control in a fire
  (critical velocity, stratification, extraction) can each govern
  over CO and are out of scope.  Default emission rates (cars
  2.0 g CO/veh-km, trucks 5.0) are fleet-average screening values for
  a mixed, partly congested fleet; a modern catalyst fleet emits far
  less CO and a cold / old / high-altitude fleet far more, so supply
  local factors via ``car_co_g_per_km`` / ``truck_co_g_per_km`` /
  ``emission_multiplier``.  The mg/m3 -> ppm factor 0.873 is for CO
  near 25 degC; hot Gulf portal air shifts it slightly.
* The piston screen balances vehicle aerodynamic drag transferred to
  the tunnel air against tunnel wall / portal friction loss.  It is a
  steady, one-dimensional, incompressible model: no transient
  pressure waves on vehicle entry (only a crude entry-pulse
  estimate), no buoyancy / stack effect from a hot bore or a grade,
  no wind pressure at the portals, no jet-fan interaction.  Opposing
  traffic in the same bore is modelled as drag opposing the flow.
* Egress is RSET arithmetic: detection + pre-movement + walking the
  worst distance to an exit + queueing through the exit width at a
  specific flow (default 1.3 persons/s/m).  It computes no ASET
  (available safe egress time); supply one from a fire analysis to
  get a margin.  Smoke, visibility, wayfinding, mobility-impaired
  occupants and counterflow by firefighters are represented only
  through the walking-speed / smoke factors the user sets.
* The portal queue is a deterministic fluid (point) queue: constant
  arrival and discharge rates over a peak, then a stated post-peak
  arrival rate.  It sizes storage and spillback; it has no random
  bunching, so a checkpoint with document checks is better screened
  with the M/M/c :func:`portal_checkpoint_queue`.
* Truck speed on grade reuses the freight module's power-balance
  crawl speed and exponential speed-decay travel time.  On a descent
  the screen reports the braking power / energy needed to hold a
  target speed (retarder / brake-fade screening), not a brake design.
* Lighting uses the access-luminance (L20) method in screening form:
  threshold luminance ``Lth = k * L20`` (default k = 0.06, within the
  usual 0.04-0.07 screening band) held over a threshold zone of one
  stopping sight distance, then an exponential decay toward the
  interior luminance over the transition zone.  Real CIE 88 design
  sets k from stopping distance and traffic, shapes the transition
  curve differently, and checks uniformity, glare and flicker; none
  of that is modelled.  Bright Gulf daylight makes L20 (and hence
  threshold-zone power) large -- measure it, do not guess it.
* The dangerous-goods screen is an ADR-tunnel-category-*inspired*
  matrix (categories A = least restrictive to E = most) crossed with
  a hazard-severity ranking, aggravated by quantity, length and
  missing egress / ventilation.  It is not the ADR, not a permit
  decision, and quantity thresholds in real rules are
  substance-specific.

Pure standard library.
"""
import math

from .freight import (climbing_lane_screen, crawl_speed_kmh,
                      grade_travel_time, port_gate_queue)
from .geometry import stopping_sight_distance

__all__ = [
    "CO_MG_M3_TO_PPM",
    "DEFAULT_CAR_CO_G_PER_KM",
    "DEFAULT_TRUCK_CO_G_PER_KM",
    "HAZARD_SEVERITY",
    "TUNNEL_CATEGORY_MAX_SEVERITY",
    "vehicles_present",
    "co_generation_rate_mg_s",
    "co_concentration_ppm",
    "ventilation_air_demand",
    "piston_effect_screen",
    "egress_time",
    "egress_screen",
    "portal_capacity_veh_h",
    "portal_queue",
    "portal_checkpoint_queue",
    "gradient_truck_speed",
    "threshold_luminance_cd_m2",
    "lighting_luminance_transition",
    "tunnel_lighting_power",
    "dangerous_goods_restriction_screen",
    "tunnel_operations_screen",
]

#: mg/m3 of CO -> ppm by volume, near 25 degC (24.45 / 28.01).
CO_MG_M3_TO_PPM = 0.873

#: Fleet-average CO emission screening defaults, g per vehicle-km.
DEFAULT_CAR_CO_G_PER_KM = 2.0
DEFAULT_TRUCK_CO_G_PER_KM = 5.0

#: Dangerous-goods hazard severity ranking for the screen (0-4).
HAZARD_SEVERITY = {
    "non_hazardous": 0,
    "corrosive": 1,
    "miscellaneous": 1,
    "flammable_liquid": 2,
    "oxidising": 2,
    "flammable_gas": 3,
    "toxic": 3,
    "radioactive": 3,
    "explosive": 4,
}

#: Highest hazard severity a tunnel category admits outright in the
#: screening matrix (A least restrictive, E most; ADR-inspired).
TUNNEL_CATEGORY_MAX_SEVERITY = {"A": 4, "B": 3, "C": 2, "D": 1, "E": 0}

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


def _bool(name, value):
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool")
    return value


# --------------------------------------------------------------- ventilation

def vehicles_present(flow_veh_h, tunnel_length_m, speed_kmh):
    """Vehicles inside the tunnel at once: flow x travel time.

    ``flow * (length / speed)`` with consistent units -- Little's law
    for the bore.  1,800 veh/h through a 2 km tunnel at 60 km/h keeps
    60 vehicles inside; halve the speed in congestion and the same
    flow keeps 120 inside, which is why congested operation, not free
    flow, usually sizes ventilation and egress.  The flow and speed
    must describe the same traffic state (do not pair peak flow with
    free-flow speed if the tunnel actually congests).
    """
    flow_veh_h = _nonnegative("flow_veh_h", flow_veh_h)
    tunnel_length_m = _positive("tunnel_length_m", tunnel_length_m)
    speed_kmh = _positive("speed_kmh", speed_kmh)
    travel_h = (tunnel_length_m / 1000.0) / speed_kmh
    return flow_veh_h * travel_h


def co_generation_rate_mg_s(flow_veh_h, tunnel_length_m, truck_share=0.15,
                            car_co_g_per_km=DEFAULT_CAR_CO_G_PER_KM,
                            truck_co_g_per_km=DEFAULT_TRUCK_CO_G_PER_KM,
                            emission_multiplier=1.0):
    """Fleet CO generation inside the tunnel, mg/s.

    Each vehicle emits its per-km factor over the tunnel length, so
    generation is ``flow * length_km * fleet_factor`` per hour with
    ``fleet_factor`` the truck-share-weighted mean of the car and
    truck factors.  Note generation does *not* depend on speed in
    this screen -- speed enters through how many vehicles are inside
    (:func:`vehicles_present`) and, in reality, through the emission
    factor itself: crawling, stop-go or steep-grade operation should
    be represented by raising ``emission_multiplier`` (grade, cold
    engines, altitude, fleet age), not by editing the flow.
    """
    flow_veh_h = _nonnegative("flow_veh_h", flow_veh_h)
    tunnel_length_m = _positive("tunnel_length_m", tunnel_length_m)
    truck_share = _share("truck_share", truck_share)
    car_co_g_per_km = _nonnegative("car_co_g_per_km", car_co_g_per_km)
    truck_co_g_per_km = _nonnegative("truck_co_g_per_km",
                                     truck_co_g_per_km)
    emission_multiplier = _nonnegative("emission_multiplier",
                                       emission_multiplier)
    fleet_g_per_km = ((1.0 - truck_share) * car_co_g_per_km
                      + truck_share * truck_co_g_per_km)
    grams_per_h = (flow_veh_h * tunnel_length_m / 1000.0 * fleet_g_per_km
                   * emission_multiplier)
    return grams_per_h * 1000.0 / 3600.0


def co_concentration_ppm(airflow_m3_s, co_generation_mg_s,
                         ambient_co_ppm=2.0):
    """Steady well-mixed CO concentration (ppm) at a given airflow.

    ``ambient + generation / airflow`` converted mg/m3 -> ppm.  This
    is the inverse of :func:`ventilation_air_demand` and the check to
    run on an *existing* tunnel: at zero airflow with any generation
    the concentration is unbounded (``inf``) in this steady model --
    in reality it grows roughly linearly with time until traffic
    stops or someone acts, which is the operational point.
    """
    airflow_m3_s = _nonnegative("airflow_m3_s", airflow_m3_s)
    co_generation_mg_s = _nonnegative("co_generation_mg_s",
                                      co_generation_mg_s)
    ambient_co_ppm = _nonnegative("ambient_co_ppm", ambient_co_ppm)
    if co_generation_mg_s == 0.0:
        return ambient_co_ppm
    if airflow_m3_s == 0.0:
        return math.inf
    return ambient_co_ppm + (co_generation_mg_s / airflow_m3_s) \
        * CO_MG_M3_TO_PPM


def ventilation_air_demand(flow_veh_h, tunnel_length_m,
                           cross_section_m2=60.0, truck_share=0.15,
                           speed_kmh=60.0, co_limit_ppm=70.0,
                           ambient_co_ppm=2.0,
                           car_co_g_per_km=DEFAULT_CAR_CO_G_PER_KM,
                           truck_co_g_per_km=DEFAULT_TRUCK_CO_G_PER_KM,
                           emission_multiplier=1.0,
                           installed_airflow_m3_s=None,
                           fan_capacity_m3_s=None,
                           max_air_velocity_m_s=10.0):
    """Fresh-air demand (m3/s) to dilute CO to a limit.

    Steady mass balance: required airflow is the CO generation rate
    divided by the allowable concentration rise
    ``(co_limit_ppm - ambient_co_ppm)``.  Defaults (70 ppm limit,
    2 ppm ambient) are screening values in the range used for
    congested-tunnel CO design; the governing standard and exposure
    duration must come from the project.  Also returns vehicles
    present, air changes per hour, the longitudinal air velocity the
    demand implies in the bore, and flags when that velocity exceeds
    ``max_air_velocity_m_s`` (default 10 m/s -- beyond this,
    longitudinal ventilation alone is usually impractical / unpleasant
    and semi-transverse or transverse systems, or a bigger bore,
    enter the conversation).  With ``installed_airflow_m3_s`` the
    screen reports utilisation and the concentration the installed
    plant actually achieves; with ``fan_capacity_m3_s`` it counts
    fans (rounded up) to meet the demand.

    CO only: NO2, visibility and fire smoke control may demand more
    air (or a different system entirely) and are not screened here.
    """
    flow_veh_h = _nonnegative("flow_veh_h", flow_veh_h)
    tunnel_length_m = _positive("tunnel_length_m", tunnel_length_m)
    cross_section_m2 = _positive("cross_section_m2", cross_section_m2)
    speed_kmh = _positive("speed_kmh", speed_kmh)
    co_limit_ppm = _positive("co_limit_ppm", co_limit_ppm)
    ambient_co_ppm = _nonnegative("ambient_co_ppm", ambient_co_ppm)
    if co_limit_ppm <= ambient_co_ppm:
        raise ValueError("co_limit_ppm must exceed ambient_co_ppm "
                         "(no dilution headroom otherwise)")
    max_air_velocity_m_s = _positive("max_air_velocity_m_s",
                                     max_air_velocity_m_s)
    if installed_airflow_m3_s is not None:
        installed_airflow_m3_s = _nonnegative("installed_airflow_m3_s",
                                              installed_airflow_m3_s)
    if fan_capacity_m3_s is not None:
        fan_capacity_m3_s = _positive("fan_capacity_m3_s",
                                      fan_capacity_m3_s)
    generation = co_generation_rate_mg_s(
        flow_veh_h, tunnel_length_m, truck_share=truck_share,
        car_co_g_per_km=car_co_g_per_km,
        truck_co_g_per_km=truck_co_g_per_km,
        emission_multiplier=emission_multiplier)
    allowable_mg_m3 = (co_limit_ppm - ambient_co_ppm) / CO_MG_M3_TO_PPM
    required = generation / allowable_mg_m3 if generation > 0 else 0.0
    velocity = required / cross_section_m2
    volume_m3 = cross_section_m2 * tunnel_length_m
    result = {
        "vehicles_present": round(
            vehicles_present(flow_veh_h, tunnel_length_m, speed_kmh), 3),
        "co_generation_mg_s": round(generation, 3),
        "required_airflow_m3_s": round(required, 3),
        "required_airflow_m3_h": round(required * 3600.0, 1),
        "air_changes_per_h": round(required * 3600.0 / volume_m3, 3),
        "longitudinal_velocity_m_s": round(velocity, 3),
        "velocity_exceeds_screen": velocity > max_air_velocity_m_s,
        "screening_only": True,
    }
    if installed_airflow_m3_s is not None:
        result["installed_airflow_m3_s"] = installed_airflow_m3_s
        result["utilisation"] = (
            round(required / installed_airflow_m3_s, 4)
            if installed_airflow_m3_s > 0
            else (0.0 if required == 0 else math.inf))
        achieved = co_concentration_ppm(installed_airflow_m3_s, generation,
                                        ambient_co_ppm=ambient_co_ppm)
        result["achieved_co_ppm"] = (round(achieved, 3)
                                     if math.isfinite(achieved)
                                     else math.inf)
        result["status"] = ("adequate" if required
                            <= 0.85 * installed_airflow_m3_s else
                            "marginal" if required
                            <= installed_airflow_m3_s else "inadequate")
    if fan_capacity_m3_s is not None:
        result["fans_required"] = (int(math.ceil(required
                                                 / fan_capacity_m3_s))
                                   if required > 0 else 0)
    return result


# ------------------------------------------------------------- piston effect

def piston_effect_screen(tunnel_length_m, cross_section_m2=60.0,
                         vehicle_speed_kmh=60.0, vehicles_in_tunnel=None,
                         flow_veh_h=None, opposing_vehicles=0.0,
                         vehicle_frontal_area_m2=6.0,
                         vehicle_drag_coeff=0.8,
                         hydraulic_diameter_m=None,
                         friction_factor=0.02, portal_loss_coeff=1.5,
                         air_density_kg_m3=1.15,
                         required_airflow_m3_s=None):
    """Air movement induced by traffic (piston effect) screen.

    Steady force balance: vehicle drag transferred to the air,
    ``n * Cd * A_veh * (v_veh - u)^2`` (same-direction vehicles),
    minus opposing-vehicle drag ``n_opp * Cd * A_veh * (v_veh + u)^2``,
    balances tunnel friction / portal loss
    ``(lambda*L/Dh + K) * A_tunnel * u^2``; the ``0.5 * rho`` cancels,
    and the balance is solved by bisection for the induced air
    velocity ``u`` (signed: positive with the traffic).  Supply
    ``vehicles_in_tunnel`` directly or ``flow_veh_h`` (converted via
    :func:`vehicles_present` at ``vehicle_speed_kmh``); exactly one
    of the two.  Defaults describe a truck-heavy stream (6 m2 frontal
    area, Cd 0.8) in a 60 m2 bore; a car stream is nearer 2.2 m2 /
    Cd 0.35, and mixing the two is the user's weighting to make.
    ``hydraulic_diameter_m`` defaults to the circular-equivalent
    diameter of the cross-section.

    Returns blockage ratio (one vehicle / bore), induced velocity and
    airflow, the friction pressure differential sustaining it, a crude
    single-vehicle entry pressure pulse
    ``0.5*rho*v^2*beta/(1-beta)^2``, and -- given
    ``required_airflow_m3_s`` from :func:`ventilation_air_demand` --
    how much of the demand the piston effect covers and the mechanical
    supplement still needed.  Status: ``adverse`` (net flow against
    the traffic direction, e.g. a two-way bore), ``negligible``
    (< 0.5 m/s), ``helpful`` (< 3 m/s) or ``strong``.  No buoyancy,
    portal wind or transient wave modelling -- in a hot, graded Gulf
    tunnel those can rival the piston term.
    """
    tunnel_length_m = _positive("tunnel_length_m", tunnel_length_m)
    cross_section_m2 = _positive("cross_section_m2", cross_section_m2)
    vehicle_speed_kmh = _positive("vehicle_speed_kmh", vehicle_speed_kmh)
    if (vehicles_in_tunnel is None) == (flow_veh_h is None):
        raise ValueError("supply exactly one of vehicles_in_tunnel "
                         "and flow_veh_h")
    if vehicles_in_tunnel is None:
        vehicles = vehicles_present(flow_veh_h, tunnel_length_m,
                                    vehicle_speed_kmh)
    else:
        vehicles = _nonnegative("vehicles_in_tunnel", vehicles_in_tunnel)
    opposing_vehicles = _nonnegative("opposing_vehicles",
                                     opposing_vehicles)
    vehicle_frontal_area_m2 = _positive("vehicle_frontal_area_m2",
                                        vehicle_frontal_area_m2)
    vehicle_drag_coeff = _nonnegative("vehicle_drag_coeff",
                                      vehicle_drag_coeff)
    if hydraulic_diameter_m is None:
        hydraulic_diameter_m = 2.0 * math.sqrt(cross_section_m2 / math.pi)
    else:
        hydraulic_diameter_m = _positive("hydraulic_diameter_m",
                                         hydraulic_diameter_m)
    friction_factor = _nonnegative("friction_factor", friction_factor)
    portal_loss_coeff = _nonnegative("portal_loss_coeff",
                                     portal_loss_coeff)
    air_density_kg_m3 = _positive("air_density_kg_m3", air_density_kg_m3)
    if required_airflow_m3_s is not None:
        required_airflow_m3_s = _nonnegative("required_airflow_m3_s",
                                             required_airflow_m3_s)
    v = vehicle_speed_kmh / 3.6
    drag_area = vehicle_drag_coeff * vehicle_frontal_area_m2
    loss_coeff = (friction_factor * tunnel_length_m / hydraulic_diameter_m
                  + portal_loss_coeff)

    def net_force(u):
        # Signed drag balance (0.5*rho factored out); root = steady u.
        rel = v - u
        same = vehicles * drag_area * rel * abs(rel)
        opposing = opposing_vehicles * drag_area * (v + u) ** 2
        friction = loss_coeff * cross_section_m2 * u * abs(u)
        return same - opposing - friction

    if vehicles == 0 and opposing_vehicles == 0:
        u = 0.0
    else:
        lo, hi = -v, v  # air cannot be dragged past vehicle speed
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if net_force(mid) > 0:
                lo = mid
            else:
                hi = mid
        u = 0.5 * (lo + hi)
    airflow = u * cross_section_m2
    blockage = vehicle_frontal_area_m2 / cross_section_m2
    entry_pulse = (0.5 * air_density_kg_m3 * v ** 2
                   * blockage / (1.0 - blockage) ** 2
                   if blockage < 1.0 else math.inf)
    pressure = (loss_coeff * 0.5 * air_density_kg_m3 * u * abs(u))
    status = ("adverse" if u < -0.05 else
              "negligible" if u < 0.5 else
              "helpful" if u < 3.0 else "strong")
    result = {
        "vehicles_in_tunnel": round(vehicles, 3),
        "blockage_ratio": round(blockage, 4),
        "induced_velocity_m_s": round(u, 3),
        "induced_airflow_m3_s": round(airflow, 3),
        "pressure_differential_pa": round(pressure, 3),
        "entry_pressure_pulse_pa": (round(entry_pulse, 3)
                                    if math.isfinite(entry_pulse)
                                    else math.inf),
        "status": status,
        "screening_only": True,
    }
    if required_airflow_m3_s is not None:
        result["piston_share_of_demand"] = (
            round(airflow / required_airflow_m3_s, 4)
            if required_airflow_m3_s > 0 else 0.0)
        result["mechanical_supplement_m3_s"] = round(
            max(0.0, required_airflow_m3_s - airflow), 3)
    return result


# -------------------------------------------------------------------- egress

def egress_time(distance_to_exit_m, occupants=0.0, exit_width_m=1.2,
                walking_speed_m_s=1.2, smoke_speed_factor=1.0,
                detection_time_s=60.0, pre_movement_time_s=60.0,
                specific_flow_persons_s_m=1.3, aset_s=None):
    """Required safe egress time (RSET) for one exit route, seconds.

    ``detection + pre-movement + distance / (walking speed x smoke
    factor) + occupants / (specific flow x exit width)``.  The last
    term is the queue through the exit door / cross-passage: 100
    occupants through a 1.2 m door at 1.3 persons/s/m need about 64 s
    of door time on top of their walk.  Defaults (60 s detection,
    60 s pre-movement, 1.2 m/s walking) are screening values -- a
    tunnel with automatic incident detection and clear voice alarms
    earns less, an unstaffed bore with no detection earns far more.
    With ``aset_s`` (available safe egress time from a fire /
    tenability analysis, not computed here) the margin and a
    pass / marginal / fail status are reported; a positive margin
    under 25% of ASET is ``marginal``, because every input here is
    uncertain in the unsafe direction.
    """
    distance_to_exit_m = _nonnegative("distance_to_exit_m",
                                      distance_to_exit_m)
    occupants = _nonnegative("occupants", occupants)
    exit_width_m = _positive("exit_width_m", exit_width_m)
    walking_speed_m_s = _positive("walking_speed_m_s", walking_speed_m_s)
    smoke_speed_factor = _finite("smoke_speed_factor", smoke_speed_factor)
    if not 0.0 < smoke_speed_factor <= 1.0:
        raise ValueError("smoke_speed_factor must be in (0, 1]")
    detection_time_s = _nonnegative("detection_time_s", detection_time_s)
    pre_movement_time_s = _nonnegative("pre_movement_time_s",
                                       pre_movement_time_s)
    specific_flow_persons_s_m = _positive("specific_flow_persons_s_m",
                                          specific_flow_persons_s_m)
    if aset_s is not None:
        aset_s = _positive("aset_s", aset_s)
    travel = distance_to_exit_m / (walking_speed_m_s * smoke_speed_factor)
    door = occupants / (specific_flow_persons_s_m * exit_width_m)
    rset = detection_time_s + pre_movement_time_s + travel + door
    result = {
        "detection_time_s": round(detection_time_s, 3),
        "pre_movement_time_s": round(pre_movement_time_s, 3),
        "travel_time_s": round(travel, 3),
        "door_queue_time_s": round(door, 3),
        "rset_s": round(rset, 3),
        "rset_min": round(rset / 60.0, 3),
        "screening_only": True,
    }
    if aset_s is not None:
        margin = aset_s - rset
        result["aset_s"] = aset_s
        result["margin_s"] = round(margin, 3)
        result["status"] = ("screen_pass" if margin >= 0.25 * aset_s else
                            "marginal" if margin >= 0 else "screen_fail")
    return result


def egress_screen(tunnel_length_m, occupants, cross_passage_spacing_m=None,
                  exit_width_m=1.2, walking_speed_m_s=1.2,
                  smoke_speed_factor=1.0, detection_time_s=60.0,
                  pre_movement_time_s=60.0,
                  specific_flow_persons_s_m=1.3, aset_s=None,
                  target_rset_s=None):
    """Worst-case egress screen for a tunnel bore.

    With cross-passages every ``cross_passage_spacing_m`` the worst
    occupant walks half a spacing to an exit and the busiest exit
    serves the occupants of one spacing length (uniform distribution
    assumed; capped at half the bore, since with spacing near the
    tunnel length the portals themselves are the busiest exits);
    without them the only exits are the portals, the worst walk is
    half the tunnel, and each portal serves half the occupants.  This
    is why cross-passage spacing dominates long-tunnel egress: halving
    the spacing halves both the worst walk and the door queue.

    ``target_rset_s`` additionally solves for the exit width that
    would meet the target (``None`` when detection + pre-movement +
    travel alone already exceed it -- no door width fixes that;
    shorten the spacing or the alarm chain instead).
    """
    tunnel_length_m = _positive("tunnel_length_m", tunnel_length_m)
    occupants = _nonnegative("occupants", occupants)
    if cross_passage_spacing_m is not None:
        cross_passage_spacing_m = _positive("cross_passage_spacing_m",
                                            cross_passage_spacing_m)
        if cross_passage_spacing_m > tunnel_length_m:
            raise ValueError("cross_passage_spacing_m cannot exceed "
                             "tunnel_length_m")
    if target_rset_s is not None:
        target_rset_s = _positive("target_rset_s", target_rset_s)
    if cross_passage_spacing_m is None:
        exits = 2
        worst_distance = tunnel_length_m / 2.0
        occupants_per_exit = occupants / 2.0
        spacing = None
    else:
        spacing = cross_passage_spacing_m
        # Interior cross-passages plus the two portals as exits.
        exits = int(math.floor(tunnel_length_m / spacing)) + 1
        worst_distance = spacing / 2.0
        occupants_per_exit = (occupants
                              * min(spacing, tunnel_length_m / 2.0)
                              / tunnel_length_m)
    timing = egress_time(
        worst_distance, occupants=occupants_per_exit,
        exit_width_m=exit_width_m, walking_speed_m_s=walking_speed_m_s,
        smoke_speed_factor=smoke_speed_factor,
        detection_time_s=detection_time_s,
        pre_movement_time_s=pre_movement_time_s,
        specific_flow_persons_s_m=specific_flow_persons_s_m,
        aset_s=aset_s)
    result = {
        "exits": exits,
        "cross_passage_spacing_m": spacing,
        "worst_distance_to_exit_m": round(worst_distance, 3),
        "occupants_per_exit": round(occupants_per_exit, 3),
        **timing,
    }
    if target_rset_s is not None:
        fixed = (timing["detection_time_s"] + timing["pre_movement_time_s"]
                 + timing["travel_time_s"])
        door_budget = target_rset_s - fixed
        if occupants_per_exit == 0:
            required_width = 0.0
        elif door_budget <= 0:
            required_width = None
        else:
            required_width = occupants_per_exit / (
                specific_flow_persons_s_m * door_budget)
        result["target_rset_s"] = target_rset_s
        result["required_exit_width_m"] = (
            round(required_width, 3) if required_width is not None
            else None)
        result["meets_target"] = timing["rset_s"] <= target_rset_s
    return result


# --------------------------------------------------------------- portal queue

def portal_capacity_veh_h(lanes, headway_s=2.0):
    """Portal discharge capacity (veh/h): ``lanes * 3600 / headway``.

    The headway is the constraint that actually binds at the portal:
    free-flow lane headway ~2 s (1,800 veh/h/lane), a checkpoint /
    toll / dangerous-goods inspection stop far more -- use
    :func:`portal_checkpoint_queue` when service, not headway, binds.
    A lane drop at the portal (3 approach lanes into a 2-lane bore)
    is simply ``lanes=2`` here with the approach flow as arrivals.
    """
    lanes = _count("lanes", lanes, 1)
    headway_s = _positive("headway_s", headway_s)
    return lanes * 3600.0 / headway_s


def portal_queue(arrival_veh_h, capacity_veh_h=None, lanes=None,
                 headway_s=2.0, duration_h=1.0, initial_queue_veh=0.0,
                 post_peak_arrival_veh_h=0.0, vehicle_spacing_m=7.0,
                 storage_length_m=None):
    """Deterministic fluid queue at a tunnel portal bottleneck.

    Constant arrivals against constant discharge for ``duration_h``,
    then ``post_peak_arrival_veh_h`` (default zero: the peak ends and
    the queue drains into empty road -- set it to the shoulder-hour
    flow for a less flattering clearance).  Capacity comes from
    ``capacity_veh_h`` or from ``lanes`` x ``headway_s``
    (:func:`portal_capacity_veh_h`); supply one.  Returns the maximum
    queue, its physical length (queue split across ``lanes`` -- or one
    lane if capacity was given directly -- at ``vehicle_spacing_m``
    per queued vehicle), total delay (area under the queue curve,
    including clearance), clearance time after the peak, and the wait
    of a vehicle joining at the end of the peak.  With
    ``storage_length_m`` (approach length before the queue spills back
    into an upstream junction / interchange) it flags spillback and
    the excess vehicles that do not fit.

    A fluid queue has no randomness: at utilisation near 1.0 real
    queues form from bunching alone, so treat ``utilisation`` above
    ~0.85 as queued in practice even when this screen says the
    deterministic queue is zero.
    """
    arrival_veh_h = _nonnegative("arrival_veh_h", arrival_veh_h)
    if (capacity_veh_h is None) == (lanes is None):
        raise ValueError("supply exactly one of capacity_veh_h and lanes")
    if lanes is not None:
        capacity = portal_capacity_veh_h(lanes, headway_s)
        queue_lanes = lanes
    else:
        capacity = _positive("capacity_veh_h", capacity_veh_h)
        queue_lanes = 1
        _positive("headway_s", headway_s)
    duration_h = _nonnegative("duration_h", duration_h)
    initial_queue_veh = _nonnegative("initial_queue_veh",
                                     initial_queue_veh)
    post_peak_arrival_veh_h = _nonnegative("post_peak_arrival_veh_h",
                                           post_peak_arrival_veh_h)
    vehicle_spacing_m = _positive("vehicle_spacing_m", vehicle_spacing_m)
    if storage_length_m is not None:
        storage_length_m = _nonnegative("storage_length_m",
                                        storage_length_m)
    net = arrival_veh_h - capacity
    queue_end = max(0.0, initial_queue_veh + net * duration_h)
    if net > 0:
        max_queue = queue_end
        delay_peak = (initial_queue_veh * duration_h
                      + 0.5 * net * duration_h ** 2)
        clears_during_peak_h = None
    elif net < 0 and initial_queue_veh > 0:
        clears_during_peak_h = initial_queue_veh / (-net)
        if clears_during_peak_h <= duration_h:
            max_queue = initial_queue_veh
            delay_peak = 0.5 * initial_queue_veh * clears_during_peak_h
            queue_end = 0.0
        else:
            max_queue = initial_queue_veh
            delay_peak = (initial_queue_veh * duration_h
                          + 0.5 * net * duration_h ** 2)
            clears_during_peak_h = None
    else:
        max_queue = initial_queue_veh
        delay_peak = initial_queue_veh * duration_h
        clears_during_peak_h = None
    # Clearance after the peak.
    if queue_end == 0.0:
        clearance_h = 0.0
        delay_clearance = 0.0
    elif capacity > post_peak_arrival_veh_h:
        clearance_h = queue_end / (capacity - post_peak_arrival_veh_h)
        delay_clearance = 0.5 * queue_end * clearance_h
    else:
        clearance_h = math.inf
        delay_clearance = math.inf
    queue_length = max_queue / queue_lanes * vehicle_spacing_m
    total_delay = delay_peak + delay_clearance
    result = {
        "capacity_veh_h": round(capacity, 3),
        "utilisation": round(arrival_veh_h / capacity, 4),
        "queue_at_end_veh": round(queue_end, 3),
        "max_queue_veh": round(max_queue, 3),
        "max_queue_length_m": round(queue_length, 3),
        "total_delay_veh_h": (round(total_delay, 3)
                              if math.isfinite(total_delay) else math.inf),
        "clearance_time_min": (round(clearance_h * 60.0, 3)
                               if math.isfinite(clearance_h) else math.inf),
        "wait_joining_at_peak_end_min": round(
            60.0 * queue_end / capacity, 3),
        "clears_during_peak_h": (round(clears_during_peak_h, 4)
                                 if clears_during_peak_h is not None
                                 else None),
        "screening_only": True,
    }
    if storage_length_m is not None:
        fits_veh = storage_length_m / vehicle_spacing_m * queue_lanes
        result["storage_length_m"] = storage_length_m
        result["spillback"] = queue_length > storage_length_m
        result["excess_vehicles"] = round(max(0.0, max_queue - fits_veh), 3)
        result["status"] = ("spillback" if result["spillback"] else
                            "queued_within_storage" if max_queue > 0
                            else "free_flow")
    else:
        result["status"] = ("oversaturated" if net > 0 else
                            "queued" if max_queue > 0 else "free_flow")
    return result


def portal_checkpoint_queue(arrivals_veh_h, checkpoint_lanes,
                            service_min_per_vehicle,
                            vehicle_spacing_m=7.0):
    """M/M/c queue at a portal checkpoint (toll / DG inspection).

    Thin wrapper over the freight module's gate queue with portal
    naming: Poisson arrivals, exponential service, identical lanes.
    Use it when every vehicle (or every truck) stops -- service time,
    not headway, then sets capacity, and random bunching queues form
    well below nominal capacity.  An overloaded checkpoint
    (utilisation >= 1) reports ``stable: False`` with ``None`` waits;
    size the peak with :func:`portal_queue` instead.
    """
    q = port_gate_queue(arrivals_veh_h, checkpoint_lanes,
                        service_min_per_vehicle,
                        truck_length_m=vehicle_spacing_m, gap_m=0.0)
    return {
        "checkpoint_lanes": q["gates"],
        "capacity_veh_h": q["capacity_per_h"],
        "utilisation": q["utilization"],
        "stable": q["stable"],
        "prob_wait": q["prob_wait"],
        "avg_queue_veh": q["avg_queue_trucks"],
        "avg_wait_min": q["avg_wait_min"],
        "design_queue_veh": q["design_queue_trucks"],
        "storage_length_m": q["storage_length_m"],
        "screening_only": True,
    }


# --------------------------------------------------------- gradient truck speed

def gradient_truck_speed(mass_t=40.0, power_kw=350.0, grade_pct=3.0,
                         tunnel_length_m=2000.0, entry_speed_kmh=80.0,
                         car_speed_kmh=80.0, speed_limit_kmh=80.0,
                         truck_flow_veh_h=0.0, rolling_resistance=0.01,
                         aero_drag_area_m2=6.0, air_density_kg_m3=1.15):
    """Truck speed, delay and braking load on the tunnel gradient.

    Uphill, the steady crawl speed is the freight module's power
    balance and the transit time its exponential decay from entry
    speed toward crawl; the car-truck speed differential drives the
    climbing-lane study trigger (15 km/h drop with trucks present).
    A long, steep tunnel bore is exactly where that differential
    matters most: no shoulder, no overtaking relief, and slow trucks
    raising vehicles-present (ventilation, egress) for everyone.

    Downhill (``grade_pct < 0``) power does not limit speed, so the
    screen instead reports the braking power and total braking energy
    needed to hold ``speed_limit_kmh`` against gravity net of rolling
    and aerodynamic resistance -- the retarder / brake-fade screening
    numbers.  Energy is also given per tonne so it can be compared
    across vehicles.  Defaults: a loaded 40 t / 350 kW combination
    truck in hot air (density 1.15 kg/m3).
    """
    mass_t = _positive("mass_t", mass_t)
    power_kw = _positive("power_kw", power_kw)
    grade_pct = _finite("grade_pct", grade_pct)
    if abs(grade_pct) > 20.0:
        raise ValueError("grade_pct beyond +/-20% is not a road tunnel")
    tunnel_length_m = _positive("tunnel_length_m", tunnel_length_m)
    entry_speed_kmh = _positive("entry_speed_kmh", entry_speed_kmh)
    car_speed_kmh = _positive("car_speed_kmh", car_speed_kmh)
    speed_limit_kmh = _positive("speed_limit_kmh", speed_limit_kmh)
    truck_flow_veh_h = _nonnegative("truck_flow_veh_h", truck_flow_veh_h)
    rolling_resistance = _nonnegative("rolling_resistance",
                                      rolling_resistance)
    aero_drag_area_m2 = _nonnegative("aero_drag_area_m2",
                                     aero_drag_area_m2)
    air_density_kg_m3 = _positive("air_density_kg_m3", air_density_kg_m3)
    crawl = crawl_speed_kmh(
        mass_t, power_kw, grade_pct,
        rolling_resistance=rolling_resistance,
        aero_drag_area_m2=aero_drag_area_m2,
        air_density_kg_m3=air_density_kg_m3,
        max_speed_kmh=speed_limit_kmh)
    transit = grade_travel_time(tunnel_length_m / 1000.0, entry_speed_kmh,
                                crawl, car_speed_kmh=car_speed_kmh)
    lane = climbing_lane_screen(entry_speed_kmh, crawl,
                                truck_flow_veh_h=truck_flow_veh_h)
    theta = math.atan(grade_pct / 100.0)
    hold_v = speed_limit_kmh / 3.6
    # Force the brakes/retarder must supply on a descent at hold speed.
    brake_force_n = max(
        0.0,
        mass_t * 1000.0 * _GRAVITY_M_S2
        * (-math.sin(theta) - rolling_resistance * math.cos(theta))
        - 0.5 * air_density_kg_m3 * aero_drag_area_m2 * hold_v ** 2)
    brake_power_kw = brake_force_n * hold_v / 1000.0
    brake_energy_mj = brake_force_n * tunnel_length_m / 1e6
    differential = car_speed_kmh - crawl
    return {
        "crawl_speed_kmh": crawl,
        "exit_speed_kmh": transit["exit_speed_kmh"],
        "avg_speed_kmh": transit["avg_speed_kmh"],
        "transit_time_min": transit["time_min"],
        "delay_vs_car_min": transit["delay_min"],
        "speed_differential_kmh": round(differential, 3),
        "study_climbing_lane": lane["study_climbing_lane"],
        "braking_power_kw": round(brake_power_kw, 3),
        "braking_energy_mj": round(brake_energy_mj, 3),
        "braking_energy_mj_per_tonne": round(brake_energy_mj / mass_t, 3),
        "status": ("severe_differential" if differential >= 25.0 else
                   "climbing_lane_study" if differential >= 15.0 else
                   "moderate_differential" if differential >= 8.0
                   else "minor_differential"),
        "screening_only": True,
    }


# ------------------------------------------------------------------- lighting

def threshold_luminance_cd_m2(access_luminance_cd_m2, k_factor=0.06):
    """Threshold-zone luminance ``Lth = k * L20`` (cd/m2).

    ``access_luminance_cd_m2`` is L20, the average luminance in the
    driver's 20-degree cone approaching the portal -- in bright Gulf
    daylight over pale rock / sand / concrete this can reach several
    thousand cd/m2, so even k = 0.06 demands a threshold zone of a few
    hundred cd/m2, orders of magnitude above the interior.  Measure
    L20 (or compute it from the portal surroundings); every lighting
    number downstream scales with it.
    """
    access_luminance_cd_m2 = _nonnegative("access_luminance_cd_m2",
                                          access_luminance_cd_m2)
    k_factor = _finite("k_factor", k_factor)
    if not 0.0 < k_factor <= 1.0:
        raise ValueError("k_factor must be in (0, 1]")
    return k_factor * access_luminance_cd_m2


def lighting_luminance_transition(access_luminance_cd_m2, speed_kmh=80.0,
                                  interior_luminance_cd_m2=2.0,
                                  k_factor=0.06, adaptation_tau_s=4.0,
                                  grade_pct=0.0):
    """Daytime portal lighting transition (threshold + transition zones).

    The threshold zone holds ``Lth = k*L20`` for one stopping sight
    distance (geometry module, so a downgrade portal gets a longer
    threshold zone), then luminance decays exponentially toward the
    interior level, ``L(x) = L_int + (Lth - L_int) * exp(-x/(v*tau))``,
    over a transition zone of three time constants (95% adapted).
    ``adaptation_tau_s`` (default 4 s) is the screening adaptation
    rate; sample luminances at 0/25/50/75/100% of the transition zone
    are returned for luminaire-layout sanity checks.  At night, or
    with a shaded portal, L20 is small and Lth can fall below the
    interior level -- then no transition is needed and the screen
    says so (``transition_needed: False``, zero transition length)
    rather than inventing a brightening ramp.  The exit portal in
    daytime is the reverse problem (dark to bright) and is not
    screened; uniformity, glare and flicker are design checks.
    """
    access_luminance_cd_m2 = _nonnegative("access_luminance_cd_m2",
                                          access_luminance_cd_m2)
    speed_kmh = _positive("speed_kmh", speed_kmh)
    interior_luminance_cd_m2 = _nonnegative("interior_luminance_cd_m2",
                                            interior_luminance_cd_m2)
    adaptation_tau_s = _positive("adaptation_tau_s", adaptation_tau_s)
    grade_pct = _finite("grade_pct", grade_pct)
    lth = threshold_luminance_cd_m2(access_luminance_cd_m2, k_factor)
    ssd = stopping_sight_distance(speed_kmh, grade_pct=grade_pct)
    v = speed_kmh / 3.6
    needed = lth > interior_luminance_cd_m2
    transition_length = 3.0 * v * adaptation_tau_s if needed else 0.0
    samples = []
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = fraction * transition_length
        if needed:
            lum = interior_luminance_cd_m2 + (lth
                                             - interior_luminance_cd_m2) \
                * math.exp(-x / (v * adaptation_tau_s))
        else:
            lum = interior_luminance_cd_m2
        samples.append({"fraction": fraction,
                        "distance_into_transition_m": round(x, 3),
                        "luminance_cd_m2": round(lum, 3)})
    return {
        "access_luminance_cd_m2": access_luminance_cd_m2,
        "threshold_luminance_cd_m2": round(lth, 3),
        "interior_luminance_cd_m2": interior_luminance_cd_m2,
        "luminance_ratio_threshold_to_interior": (
            round(lth / interior_luminance_cd_m2, 3)
            if interior_luminance_cd_m2 > 0 else math.inf),
        "stopping_sight_distance_m": round(ssd, 3),
        "threshold_zone_length_m": round(ssd, 3),
        "transition_zone_length_m": round(transition_length, 3),
        "total_adaptation_length_m": round(ssd + transition_length, 3),
        "transition_needed": needed,
        "samples": samples,
        "screening_only": True,
    }


def tunnel_lighting_power(length_m, width_m, luminance_cd_m2,
                          reflectance=0.25, utilisation_factor=0.6,
                          maintenance_factor=0.8,
                          efficacy_lm_per_w=120.0):
    """Screening lighting power for a uniformly lit tunnel section.

    Road illuminance from luminance for a diffuse surface,
    ``E = pi * L / reflectance`` (lux), then installed power from the
    lumen method: ``P = E * area / (utilisation * maintenance *
    efficacy)``.  The threshold zone of a bright-portal tunnel is
    where this bites: a few hundred cd/m2 over the first hundred
    metres can draw more power than kilometres of 2 cd/m2 interior,
    which is the economic case for portal shading / louvres that cut
    L20 itself.  Reflectance of sooty tunnel walls / asphalt is low
    and falls between cleanings -- the maintenance factor is where
    Gulf dust belongs.
    """
    length_m = _positive("length_m", length_m)
    width_m = _positive("width_m", width_m)
    luminance_cd_m2 = _nonnegative("luminance_cd_m2", luminance_cd_m2)
    reflectance = _finite("reflectance", reflectance)
    if not 0.0 < reflectance <= 1.0:
        raise ValueError("reflectance must be in (0, 1]")
    utilisation_factor = _finite("utilisation_factor", utilisation_factor)
    if not 0.0 < utilisation_factor <= 1.0:
        raise ValueError("utilisation_factor must be in (0, 1]")
    maintenance_factor = _finite("maintenance_factor", maintenance_factor)
    if not 0.0 < maintenance_factor <= 1.0:
        raise ValueError("maintenance_factor must be in (0, 1]")
    efficacy_lm_per_w = _positive("efficacy_lm_per_w", efficacy_lm_per_w)
    illuminance_lux = math.pi * luminance_cd_m2 / reflectance
    area = length_m * width_m
    power_w = (illuminance_lux * area
               / (utilisation_factor * maintenance_factor
                  * efficacy_lm_per_w))
    return {
        "illuminance_lux": round(illuminance_lux, 3),
        "area_m2": round(area, 3),
        "power_kw": round(power_w / 1000.0, 3),
        "power_density_w_m2": round(power_w / area, 3),
        "screening_only": True,
    }


# ------------------------------------------------------------ dangerous goods

def _hazard_class(name):
    if not isinstance(name, str):
        raise ValueError("hazard_class must be a string")
    key = name.strip().lower().replace(" ", "_").replace("-", "_")
    if key not in HAZARD_SEVERITY:
        raise ValueError(
            f"hazard_class must be one of {sorted(HAZARD_SEVERITY)}")
    return key


def dangerous_goods_restriction_screen(hazard_class, tunnel_category="C",
                                       quantity_t=10.0,
                                       tunnel_length_m=2000.0,
                                       has_cross_passages=True,
                                       has_mechanical_ventilation=True,
                                       escorted=False,
                                       alternative_route_available=False):
    """Dangerous-goods restriction screen for one tunnel movement.

    ADR-category-inspired matrix: each tunnel category admits hazard
    severities up to a ceiling (A: 4, B: 3, C: 2, D: 1, E: 0 -- see
    :data:`HAZARD_SEVERITY`).  At or below the ceiling the movement is
    ``allow_with_controls``; one step above it is ``conditional``
    (escort, off-peak window, quantity limit, spacing); further above
    is ``prohibit_reroute``.  Aggravating factors then escalate one
    step each pair: quantity over 20 t, a bore over 3 km without
    cross-passages, and no mechanical ventilation for a flammable-gas
    / toxic load.  An escort mitigates a conditional movement's
    controls but never converts a prohibition into an allowance --
    that asymmetry is deliberate.  ``alternative_route_available``
    only changes the recommendation wording (reroute vs hold for a
    permitted window / mode).

    This is a screening matrix, not the ADR and not a permit:
    substance-specific quantity thresholds, tunnel category assignment
    and enforcement all belong to the regulator / operator.
    """
    hazard = _hazard_class(hazard_class)
    if not isinstance(tunnel_category, str) \
            or tunnel_category.strip().upper() \
            not in TUNNEL_CATEGORY_MAX_SEVERITY:
        raise ValueError("tunnel_category must be one of A, B, C, D, E")
    category = tunnel_category.strip().upper()
    quantity_t = _nonnegative("quantity_t", quantity_t)
    tunnel_length_m = _positive("tunnel_length_m", tunnel_length_m)
    has_cross_passages = _bool("has_cross_passages", has_cross_passages)
    has_mechanical_ventilation = _bool("has_mechanical_ventilation",
                                       has_mechanical_ventilation)
    escorted = _bool("escorted", escorted)
    alternative_route_available = _bool("alternative_route_available",
                                        alternative_route_available)
    severity = HAZARD_SEVERITY[hazard]
    ceiling = TUNNEL_CATEGORY_MAX_SEVERITY[category]
    if severity == 0:
        base = "allow_with_controls"
    elif severity <= ceiling:
        base = "allow_with_controls"
    elif severity == ceiling + 1:
        base = "conditional"
    else:
        base = "prohibit_reroute"
    aggravating = []
    if quantity_t > 20.0 and severity > 0:
        aggravating.append("quantity_over_20t")
    if tunnel_length_m > 3000.0 and not has_cross_passages \
            and severity > 0:
        aggravating.append("long_bore_without_cross_passages")
    if not has_mechanical_ventilation \
            and hazard in ("flammable_gas", "toxic"):
        aggravating.append("no_mechanical_ventilation")
    # Two aggravating factors escalate the decision one step.
    order = ["allow_with_controls", "conditional", "prohibit_reroute"]
    decision = base
    if len(aggravating) >= 2 and severity > 0:
        decision = order[min(order.index(base) + 1, len(order) - 1)]
    if decision == "allow_with_controls":
        controls = ["placarding and documentation check at portal",
                    "minimum spacing from other dangerous-goods vehicles",
                    "no stopping in the bore except emergency"]
        recommendation = "allow under standard tunnel DG controls"
    elif decision == "conditional":
        controls = ["escorted movement" if escorted
                    else "escort required",
                    "off-peak / low-occupancy time window",
                    "quantity limit and vehicle spacing enforced",
                    "portal holding area clear of the queue"]
        recommendation = ("allow only as an escorted, time-windowed "
                          "movement" if escorted else
                          "conditional: arrange escort and time window "
                          "before allowing")
    else:
        controls = ["do not admit to the bore",
                    "portal signage and advance route information"]
        recommendation = ("prohibit and reroute via the alternative "
                          "route" if alternative_route_available else
                          "prohibit; no alternative route identified -- "
                          "hold for a permitted window, mode or route")
    return {
        "hazard_class": hazard,
        "hazard_severity": severity,
        "tunnel_category": category,
        "category_max_severity": ceiling,
        "base_decision": base,
        "aggravating_factors": aggravating,
        "decision": decision,
        "controls": controls,
        "recommendation": recommendation,
        "screening_only": True,
    }


# ------------------------------------------------------------------ combined

def tunnel_operations_screen(tunnel_length_m, flow_veh_h, speed_kmh=60.0,
                             cross_section_m2=60.0, truck_share=0.15,
                             occupants=None, cross_passage_spacing_m=None,
                             aset_s=None, portal_lanes=2,
                             portal_headway_s=2.0, peak_duration_h=1.0,
                             storage_length_m=None, grade_pct=0.0,
                             access_luminance_cd_m2=None,
                             hazard_class=None, tunnel_category="C"):
    """One-call operations screen combining the module's checks.

    Runs CO ventilation demand, piston effect (credited against that
    demand), egress (occupants default to 1.5 per vehicle present),
    the portal fluid queue, gradient truck speed, and -- when the
    inputs are supplied -- daytime lighting transition and the
    dangerous-goods screen.  ``flags`` collects every check that
    deserves a second look in plain language; an empty flag list means
    the *screen* found nothing, not that the tunnel is designed.
    """
    tunnel_length_m = _positive("tunnel_length_m", tunnel_length_m)
    flow_veh_h = _nonnegative("flow_veh_h", flow_veh_h)
    speed_kmh = _positive("speed_kmh", speed_kmh)
    if occupants is None:
        occupants = 1.5 * vehicles_present(flow_veh_h, tunnel_length_m,
                                           speed_kmh)
    else:
        occupants = _nonnegative("occupants", occupants)
    ventilation = ventilation_air_demand(
        flow_veh_h, tunnel_length_m, cross_section_m2=cross_section_m2,
        truck_share=truck_share, speed_kmh=speed_kmh)
    piston = piston_effect_screen(
        tunnel_length_m, cross_section_m2=cross_section_m2,
        vehicle_speed_kmh=speed_kmh, flow_veh_h=flow_veh_h,
        required_airflow_m3_s=ventilation["required_airflow_m3_s"])
    egress = egress_screen(
        tunnel_length_m, occupants,
        cross_passage_spacing_m=cross_passage_spacing_m, aset_s=aset_s)
    queue = portal_queue(flow_veh_h, lanes=portal_lanes,
                         headway_s=portal_headway_s,
                         duration_h=peak_duration_h,
                         storage_length_m=storage_length_m)
    gradient = gradient_truck_speed(
        grade_pct=grade_pct, tunnel_length_m=tunnel_length_m,
        entry_speed_kmh=speed_kmh, car_speed_kmh=speed_kmh,
        speed_limit_kmh=speed_kmh,
        truck_flow_veh_h=flow_veh_h * _share("truck_share", truck_share))
    flags = []
    if ventilation["velocity_exceeds_screen"]:
        flags.append("CO dilution needs longitudinal air velocity "
                     "above the screening limit")
    if piston["status"] == "adverse":
        flags.append("piston effect opposes the ventilation direction")
    if piston["mechanical_supplement_m3_s"] > 0:
        flags.append("mechanical ventilation must supplement the "
                     "piston effect")
    if egress.get("status") in ("marginal", "screen_fail"):
        flags.append(f"egress RSET is {egress['status']} against ASET")
    if queue["status"] in ("spillback", "oversaturated"):
        flags.append(f"portal queue: {queue['status']}")
    if gradient["study_climbing_lane"]:
        flags.append("truck speed drop on grade triggers a "
                     "climbing-lane study")
    result = {
        "ventilation": ventilation,
        "piston": piston,
        "egress": egress,
        "portal_queue": queue,
        "gradient_truck": gradient,
        "flags": flags,
        "screening_only": True,
    }
    if access_luminance_cd_m2 is not None:
        result["lighting"] = lighting_luminance_transition(
            access_luminance_cd_m2, speed_kmh=speed_kmh)
        if result["lighting"]["luminance_ratio_threshold_to_interior"] \
                > 100.0:
            flags.append("threshold-to-interior luminance ratio over "
                         "100: check portal shading / L20")
    if hazard_class is not None:
        result["dangerous_goods"] = dangerous_goods_restriction_screen(
            hazard_class, tunnel_category=tunnel_category,
            tunnel_length_m=tunnel_length_m,
            has_cross_passages=cross_passage_spacing_m is not None)
        if result["dangerous_goods"]["decision"] != "allow_with_controls":
            flags.append("dangerous-goods movement is "
                         + result["dangerous_goods"]["decision"])
    return result
