"""Traffic-structure screening -- walls, box culverts, footbridges, gantries.

Preliminary / educational estimates, in the spirit of the rest of
MuroorKit: every soil parameter, roughness, damping ratio, dynamic
load factor, drag coefficient, comfort band and factor-of-safety
target below is a *stated assumption* to calibrate with site data
(geotechnical investigation, surveyed levels and tailwater, measured
modal frequencies and damping, the governing wind map), not a design
standard and not an official specification of any Saudi authority.
No wall, culvert, bridge or gantry anywhere is described in this
module; all such numbers are inputs.

Four screens that sit where traffic engineering meets structures:

* *Retaining-wall earth pressure* -- Rankine active/passive/at-rest
  coefficients, thrust from soil, traffic surcharge and water behind
  the wall, and rigid-body overturning / sliding / bearing screens.
  The failure modes traffic engineers actually cause are here:
  surcharge from queued trucks behind the wall, and water trapped
  behind it because the weep holes / drainage layer failed.
* *Box-culvert sizing* -- Manning full-flow capacity, critical depth,
  inlet- vs outlet-control headwater, and selection of the smallest
  standard box (and barrel count) that passes a stated design flow
  within stated velocity / headwater limits, including a stated
  blockage share.  A top-slab strip screen covers the earth + live
  load the traffic above puts on the box.
* *Pedestrian-bridge vibration* -- first vertical/lateral frequency
  of a simply supported deck, proximity to walking-frequency bands,
  and a harmonic crowd-acceleration screen against a stated comfort
  allowance, with the damping or crowd limit that would be needed.
  Slender footbridges over wide arterials live or die on this check,
  not on strength.
* *Gantry sign wind load* -- wind pressure, drag on the sign panels,
  base overturning moment per post, truss chord force, and a
  foundation overturning / sliding / bearing screen.  Large
  bilingual direction signs are sails; the foundation, not the
  panel, is usually the argument.

How this composes with neighbours: :mod:`muroorkit.drainage_roads`
screens circular culvert headwater and the runoff that becomes a
box culvert's design flow; :mod:`muroorkit.bridges_traffic` screens
vehicular live load, permit crossings and fatigue on road bridges;
:mod:`muroorkit.signage` sizes the sign panels whose wind load is
screened here; :mod:`muroorkit.earthworks` covers the fill a
retaining wall holds back.

Units are explicit in argument names.  Forces are kN, pressures kPa
(kN/m2), moments kN.m, per-metre-run quantities say ``per_m``.
Shares are fractions in [0, 1], not percent.  Pure standard library.
"""
import math

__all__ = [
    "STANDARD_BOX_SIZES_M",
    "PEDESTRIAN_DIRECTION_SCREEN",
    "WIND_DRAG_COEFFICIENT_SCREEN",
    "earth_pressure_coefficients",
    "earth_pressure_at_depth",
    "retaining_wall_screen",
    "retaining_wall_weight_needed",
    "box_culvert_capacity",
    "box_culvert_sizing",
    "box_culvert_top_slab_screen",
    "natural_frequency_beam",
    "natural_frequency_from_deflection",
    "pedestrian_bridge_vibration_screen",
    "wind_pressure_pa",
    "gantry_sign_wind_load",
    "gantry_foundation_weight_needed",
    "gantry_wind_speed_capacity",
    "structures_traffic_screen",
]

#: Stated standard box-culvert internal sizes (span_m, rise_m) the
#: sizing screen chooses from.  A placeholder catalogue in 0.5 m
#: steps, not any precaster's range: pass ``candidate_sizes`` with
#: the real catalogue.  Spans above 4 m / rises above 3 m are
#: usually multi-cell or a bridge, which is a different screen.
STANDARD_BOX_SIZES_M = tuple(
    (span, rise)
    for span in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
    for rise in (1.0, 1.5, 2.0, 2.5, 3.0)
)

# Stated pedestrian-excitation placeholders by direction: nominal
# walking (step) frequency, first-harmonic dynamic load factor as a
# share of one pedestrian's weight, and a comfort acceleration
# allowance.  Textbook-order values for screening, NOT a comfort
# standard: the governing criterion (and whether the bridge is a
# commuter link or a stadium egress) is an input to pass in.
PEDESTRIAN_DIRECTION_SCREEN = {
    "vertical": {
        "walking_frequency_hz": 2.0,
        "dynamic_load_factor": 0.4,
        "allowable_acceleration_m_s2": 0.7,
    },
    "lateral": {
        "walking_frequency_hz": 1.0,
        "dynamic_load_factor": 0.05,
        "allowable_acceleration_m_s2": 0.2,
    },
}

# Stated drag-coefficient placeholders for sign-like flat plates
# normal to the wind.  Real values depend on aspect ratio, edge
# detail, porosity / lattice backing and shielding: pass the
# governing coefficient in when one is known.
WIND_DRAG_COEFFICIENT_SCREEN = {
    "flat_sign_panel": 1.2,
    "lattice_gantry_truss": 0.8,
    "cylindrical_post": 0.7,
    "porous_sign_panel": 0.9,
}

_GRAVITY_M_S2 = 9.81
_WATER_UNIT_WEIGHT_KN_M3 = 9.81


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


def _bearing(weight_kn, base_width_m, resultant_from_toe_m,
             foundation_length_m=None):
    """Eccentricity and bearing pressures of a rigid base (raw).

    ``resultant_from_toe_m`` is where the vertical resultant cuts
    the base, measured from the toe (the edge toward which the
    horizontal load pushes).  Inside the middle third
    (``|e| <= B/6``) pressure is trapezoidal; outside it the heel
    lifts and contact shrinks to ``3 * x`` with a triangular peak
    ``2W / (3x)`` per metre run; at or beyond the toe there is no
    contact left and the block has overturned.  Pressures are per
    metre run unless ``foundation_length_m`` (the plan dimension
    along the road) turns them into kPa over the pad.
    """
    eccentricity = base_width_m / 2.0 - resultant_from_toe_m
    middle_third = abs(eccentricity) <= base_width_m / 6.0 + 1e-12
    if resultant_from_toe_m <= 0:
        contact = 0.0
        q_max = q_min = None
    elif middle_third:
        contact = base_width_m
        average = weight_kn / base_width_m
        q_max = average * (1.0 + 6.0 * abs(eccentricity) / base_width_m)
        q_min = average * (1.0 - 6.0 * abs(eccentricity) / base_width_m)
    else:
        contact = 3.0 * resultant_from_toe_m
        q_max = 2.0 * weight_kn / contact
        q_min = 0.0
    if foundation_length_m is not None:
        if q_max is not None:
            q_max = q_max / foundation_length_m
            q_min = q_min / foundation_length_m
    return {
        "resultant_from_toe_m": resultant_from_toe_m,
        "eccentricity_m": eccentricity,
        "within_middle_third": bool(middle_third
                                    and resultant_from_toe_m > 0),
        "contact_length_m": contact,
        "q_max": q_max,
        "q_min": q_min,
    }


# ------------------------------------------------------- retaining walls
def _earth_coefficients_raw(phi_deg, beta_deg=0.0):
    """(Ka, Kp, K0-or-None) unrounded; inputs already validated."""
    phi = math.radians(phi_deg)
    beta = math.radians(beta_deg)
    root = math.sqrt(max(math.cos(beta) ** 2 - math.cos(phi) ** 2, 0.0))
    ka = math.cos(beta) * (math.cos(beta) - root) \
        / (math.cos(beta) + root)
    kp = (math.cos(beta) * (math.cos(beta) + root)
          / (math.cos(beta) - root)
          if math.cos(beta) > root else math.inf)
    k0 = 1.0 - math.sin(phi) if beta_deg == 0.0 else None
    return ka, kp, k0


def earth_pressure_coefficients(friction_angle_deg,
                                backfill_slope_deg=0.0):
    """Rankine earth-pressure coefficients Ka, Kp and K0.

    Vertical wall, cohesionless backfill sloping at
    ``backfill_slope_deg`` (beta), soil friction angle phi:

    ``Ka = cos(beta) * (cos(beta) - s) / (cos(beta) + s)`` and
    ``Kp = cos(beta) * (cos(beta) + s) / (cos(beta) - s)`` with
    ``s = sqrt(cos(beta)**2 - cos(phi)**2)``, the resultant thrust
    acting parallel to the backfill surface.  For level backfill
    these reduce to the familiar ``(1 - sin phi) / (1 + sin phi)``
    and its reciprocal: phi = 30 deg gives Ka = 1/3, Kp = 3.
    ``K0 = 1 - sin(phi)`` (Jaky) is the at-rest coefficient for a
    wall that does not yield -- a basement / integral-abutment wall
    feels K0, roughly 1.5x Ka at phi = 30 deg, not Ka; it is only
    stated here for level backfill (``None`` on a slope).

    A backfill slope at or above phi is a slope on the point of
    sliding, not a wall problem, and raises.  Wall friction
    (Coulomb), cohesion, layered soil, compaction-induced pressure
    and seismic (Mononobe-Okabe) increments are not modelled:
    Rankine with no wall friction is the conservative textbook
    screen for active thrust on a yielding wall.
    """
    phi_deg = _finite("friction_angle_deg", friction_angle_deg)
    _require(0.0 <= phi_deg <= 60.0,
             "friction_angle_deg must be between 0 and 60")
    beta_deg = _finite("backfill_slope_deg", backfill_slope_deg)
    _require(0.0 <= beta_deg,
             "backfill_slope_deg must be >= 0 (downward slopes are "
             "not screened)")
    _require(beta_deg < phi_deg or (beta_deg == 0.0 and phi_deg == 0.0),
             "backfill_slope_deg must be < friction_angle_deg "
             "(a slope at phi is itself failing)")
    ka, kp, k0 = _earth_coefficients_raw(phi_deg, beta_deg)
    return {
        "friction_angle_deg": phi_deg,
        "backfill_slope_deg": beta_deg,
        "ka_active": round(ka, 4),
        "kp_passive": round(kp, 4) if math.isfinite(kp) else math.inf,
        "k0_at_rest": (round(k0, 4) if k0 is not None else None),
        "thrust_inclination_deg": beta_deg,
        "screening_only": True,
    }


def earth_pressure_at_depth(depth_m, soil_unit_weight_kn_m3=18.0,
                            friction_angle_deg=30.0, surcharge_kpa=0.0,
                            state="active", water_table_depth_m=None,
                            water_unit_weight_kn_m3=9.81):
    """Lateral earth pressure (kPa) at a depth behind a wall.

    Effective-stress screen: total vertical stress
    ``gamma * z`` (``soil_unit_weight_kn_m3`` is the *total* unit
    weight), pore pressure ``u = gamma_w * (z - z_w)`` below a
    water table at ``water_table_depth_m``, and lateral pressure
    ``K * (sigma'_v + q) + u`` with ``K`` from
    :func:`earth_pressure_coefficients` for ``state`` in
    ``"active" / "passive" / "at_rest"`` and ``q`` the uniform
    traffic surcharge.  The water term is the point: below the
    water table the lateral pressure grows at nearly
    ``gamma_w + Ka * gamma'`` per metre instead of ``Ka * gamma``,
    which is why a blocked drainage layer behind a wall is a
    structural event, not a maintenance nuisance.  Level backfill,
    no cohesion, no wall friction, hydrostatic pore pressure only
    (no seepage forces).
    """
    depth = _nonnegative("depth_m", depth_m)
    gamma = _positive("soil_unit_weight_kn_m3", soil_unit_weight_kn_m3)
    surcharge = _nonnegative("surcharge_kpa", surcharge_kpa)
    gamma_w = _positive("water_unit_weight_kn_m3",
                        water_unit_weight_kn_m3)
    _require(state in ("active", "passive", "at_rest"),
             "state must be 'active', 'passive' or 'at_rest'")
    earth_pressure_coefficients(friction_angle_deg)  # validates phi
    ka, kp, k0 = _earth_coefficients_raw(float(friction_angle_deg))
    coeff = {"active": ka, "passive": kp, "at_rest": k0}[state]
    if water_table_depth_m is None:
        pore = 0.0
        water_depth = None
    else:
        water_depth = _nonnegative("water_table_depth_m",
                                   water_table_depth_m)
        pore = gamma_w * max(0.0, depth - water_depth)
    total_vertical = gamma * depth
    effective_vertical = total_vertical - pore
    _require(effective_vertical >= -1e-9,
             "pore pressure exceeds total stress: check unit weights "
             "and water table depth")
    effective_vertical = max(0.0, effective_vertical)
    soil_pressure = coeff * (effective_vertical + surcharge)
    return {
        "depth_m": depth,
        "state": state,
        "coefficient": round(coeff, 4),
        "total_vertical_stress_kpa": round(total_vertical, 3),
        "pore_pressure_kpa": round(pore, 3),
        "effective_vertical_stress_kpa": round(effective_vertical, 3),
        "surcharge_kpa": surcharge,
        "soil_lateral_pressure_kpa": round(soil_pressure, 3),
        "total_lateral_pressure_kpa": round(soil_pressure + pore, 3),
        "screening_only": True,
    }


def _wall_raw(retained_height_m, base_width_m, wall_weight_kn_per_m,
              gamma, phi_deg, surcharge_kpa, water_depth_m,
              passive_depth_m, base_friction, centroid_from_toe_m,
              gamma_w):
    ka, kp, _ = _earth_coefficients_raw(phi_deg)
    height = retained_height_m
    # Conservative stated simplification: the soil thrust uses the
    # full retained height at the stated unit weight and the
    # hydrostatic thrust is added on top, i.e. no buoyant-weight
    # credit below the water.  Calibrate gamma as an effective
    # weight if that double count matters for a site.
    pa_soil = 0.5 * ka * gamma * height ** 2
    pa_surcharge = ka * surcharge_kpa * height
    pa_water = 0.5 * gamma_w * water_depth_m ** 2
    horizontal = pa_soil + pa_surcharge + pa_water
    overturning = (pa_soil * height / 3.0
                   + pa_surcharge * height / 2.0
                   + pa_water * water_depth_m / 3.0)
    passive = 0.5 * kp * gamma * passive_depth_m ** 2
    passive_moment = passive * passive_depth_m / 3.0
    weight_moment = wall_weight_kn_per_m * centroid_from_toe_m
    resisting = weight_moment + passive_moment
    resultant = (resisting - overturning) / wall_weight_kn_per_m
    bearing = _bearing(wall_weight_kn_per_m, base_width_m, resultant)
    return {
        "ka": ka, "kp": kp,
        "pa_soil": pa_soil, "pa_surcharge": pa_surcharge,
        "pa_water": pa_water, "horizontal": horizontal,
        "overturning": overturning, "passive": passive,
        "passive_moment": passive_moment,
        "weight_moment": weight_moment, "resisting": resisting,
        "fs_overturning": resisting / overturning,
        "fs_overturning_no_passive": weight_moment / overturning,
        "fs_sliding": (base_friction * wall_weight_kn_per_m + passive)
        / horizontal,
        "fs_sliding_no_passive": base_friction * wall_weight_kn_per_m
        / horizontal,
        "bearing": bearing,
    }


def retaining_wall_screen(retained_height_m, base_width_m,
                          wall_weight_kn_per_m,
                          soil_unit_weight_kn_m3=18.0,
                          friction_angle_deg=30.0, surcharge_kpa=0.0,
                          water_depth_behind_m=0.0, passive_depth_m=0.0,
                          base_friction_coeff=None,
                          wall_centroid_from_toe_m=None,
                          allowable_bearing_kpa=None,
                          required_fs_overturning=1.5,
                          required_fs_sliding=1.5,
                          water_unit_weight_kn_m3=9.81):
    """Rigid-body retaining-wall screen, per metre run.

    Level cohesionless backfill, vertical back face, Rankine active
    thrust (soil triangle at H/3, uniform traffic surcharge
    rectangle at H/2, hydrostatic triangle at h_w/3 for water
    standing ``water_depth_behind_m`` deep behind the wall), passive
    thrust on the embedded toe depth ``passive_depth_m`` in front.
    ``wall_weight_kn_per_m`` is the whole stabilising weight (wall
    plus soil over the heel) acting at
    ``wall_centroid_from_toe_m`` (default mid-base: state the real
    centroid for an L/T wall, it is the overturning lever arm).
    Base friction defaults to ``tan(2*phi/3)``, a stated placeholder
    for concrete cast on soil.

    Reported: thrust components, factors of safety against
    overturning and sliding *with and without* passive resistance
    (passive needs wall movement to mobilise and the soil in front
    can be dug away by a future utility trench, so a wall that only
    works with passive is flagged by the gap between the two),
    resultant position, eccentricity against the middle third,
    trapezoidal / triangular bearing pressures, and two sensitivities
    every reviewer asks for: water risen to the full retained height
    (drainage failed) and phi 5 degrees lower (backfill worse than
    assumed).  Rating: ``screen_pass`` when both FS meet the stated
    requirements, the resultant is in the middle third and bearing
    is within the stated allowable; ``screen_fail`` when any FS is
    below 1, the resultant leaves the base, or bearing exceeds the
    allowable; else ``marginal_engineer_review``.

    Not modelled: structural design of stem/base, global slope
    stability, settlement, seismic, cohesion, layered soil, wall
    friction, compaction pressure, frost, scour at the toe.  A
    screen pass is not a wall design.
    """
    height = _positive("retained_height_m", retained_height_m)
    base = _positive("base_width_m", base_width_m)
    weight = _positive("wall_weight_kn_per_m", wall_weight_kn_per_m)
    gamma = _positive("soil_unit_weight_kn_m3", soil_unit_weight_kn_m3)
    surcharge = _nonnegative("surcharge_kpa", surcharge_kpa)
    water = _nonnegative("water_depth_behind_m", water_depth_behind_m)
    _require(water <= height,
             "water_depth_behind_m cannot exceed retained_height_m")
    passive_depth = _nonnegative("passive_depth_m", passive_depth_m)
    gamma_w = _positive("water_unit_weight_kn_m3",
                        water_unit_weight_kn_m3)
    # Validates phi range.
    coeffs = earth_pressure_coefficients(friction_angle_deg)
    phi_deg = coeffs["friction_angle_deg"]
    if base_friction_coeff is None:
        base_friction = math.tan(math.radians(2.0 * phi_deg / 3.0))
    else:
        base_friction = _nonnegative("base_friction_coeff",
                                     base_friction_coeff)
    centroid = (base / 2.0 if wall_centroid_from_toe_m is None
                else _positive("wall_centroid_from_toe_m",
                               wall_centroid_from_toe_m))
    _require(centroid <= base,
             "wall_centroid_from_toe_m cannot exceed base_width_m")
    allowable = (None if allowable_bearing_kpa is None
                 else _positive("allowable_bearing_kpa",
                                allowable_bearing_kpa))
    req_over = _positive("required_fs_overturning",
                         required_fs_overturning)
    req_slide = _positive("required_fs_sliding", required_fs_sliding)

    raw = _wall_raw(height, base, weight, gamma, phi_deg, surcharge,
                    water, passive_depth, base_friction, centroid,
                    gamma_w)
    full_water = _wall_raw(height, base, weight, gamma, phi_deg,
                           surcharge, height, passive_depth,
                           base_friction, centroid, gamma_w)
    weaker_phi = max(0.0, phi_deg - 5.0)
    weaker = _wall_raw(height, base, weight, gamma, weaker_phi,
                       surcharge, water, passive_depth, base_friction,
                       centroid, gamma_w)
    bearing = raw["bearing"]
    q_max = bearing["q_max"]
    bearing_ok = (None if allowable is None or q_max is None
                  else bool(q_max <= allowable + 1e-9))
    ratios = {"overturning": raw["fs_overturning"] / req_over,
              "sliding": raw["fs_sliding"] / req_slide}
    if allowable is not None and q_max:
        ratios["bearing"] = allowable / q_max
    governing = min(ratios, key=ratios.get)
    if (raw["fs_overturning"] < 1.0 or raw["fs_sliding"] < 1.0
            or bearing["resultant_from_toe_m"] <= 0
            or bearing_ok is False):
        rating = "screen_fail"
    elif (raw["fs_overturning"] >= req_over
            and raw["fs_sliding"] >= req_slide
            and bearing["within_middle_third"]):
        rating = "screen_pass"
    else:
        rating = "marginal_engineer_review"
    return {
        "retained_height_m": height,
        "base_width_m": base,
        "wall_weight_kn_per_m": weight,
        "ka_active": raw["ka"],
        "kp_passive": raw["kp"],
        "base_friction_coeff": round(base_friction, 4),
        "active_soil_thrust_kn_per_m": round(raw["pa_soil"], 3),
        "surcharge_thrust_kn_per_m": round(raw["pa_surcharge"], 3),
        "water_thrust_kn_per_m": round(raw["pa_water"], 3),
        "total_horizontal_kn_per_m": round(raw["horizontal"], 3),
        "passive_thrust_kn_per_m": round(raw["passive"], 3),
        "overturning_moment_knm_per_m": round(raw["overturning"], 3),
        "resisting_moment_knm_per_m": round(raw["resisting"], 3),
        "fs_overturning": round(raw["fs_overturning"], 3),
        "fs_overturning_without_passive": round(
            raw["fs_overturning_no_passive"], 3),
        "fs_sliding": round(raw["fs_sliding"], 3),
        "fs_sliding_without_passive": round(
            raw["fs_sliding_no_passive"], 3),
        "required_fs_overturning": req_over,
        "required_fs_sliding": req_slide,
        "resultant_from_toe_m": round(bearing["resultant_from_toe_m"], 3),
        "eccentricity_m": round(bearing["eccentricity_m"], 3),
        "within_middle_third": bearing["within_middle_third"],
        "contact_length_m": round(bearing["contact_length_m"], 3),
        "bearing_q_max_kpa": (round(q_max, 2) if q_max is not None
                              else None),
        "bearing_q_min_kpa": (round(bearing["q_min"], 2)
                              if bearing["q_min"] is not None else None),
        "allowable_bearing_kpa": allowable,
        "bearing_within_allowable": bearing_ok,
        "governing_check": governing,
        "fs_sliding_if_water_full_height": round(
            full_water["fs_sliding"], 3),
        "fs_overturning_if_water_full_height": round(
            full_water["fs_overturning"], 3),
        "fs_sliding_if_phi_minus_5deg": round(weaker["fs_sliding"], 3),
        "fs_overturning_if_phi_minus_5deg": round(
            weaker["fs_overturning"], 3),
        "rating": rating,
        "screening_only": True,
    }


def retaining_wall_weight_needed(retained_height_m, base_width_m,
                                 soil_unit_weight_kn_m3=18.0,
                                 friction_angle_deg=30.0,
                                 surcharge_kpa=0.0,
                                 water_depth_behind_m=0.0,
                                 passive_depth_m=0.0,
                                 base_friction_coeff=None,
                                 wall_centroid_from_toe_m=None,
                                 required_fs_overturning=1.5,
                                 required_fs_sliding=1.5,
                                 count_passive=True):
    """Stabilising weight a wall needs for the stated FS targets.

    Exact inverse of :func:`retaining_wall_screen` for the two
    rigid-body checks, holding the centroid position fixed:
    sliding needs ``W >= (FS * H - Pp) / mu`` and overturning needs
    ``W >= (FS * M_over - M_passive) / x_centroid``.  The governing
    (larger) weight is rounded *up* to 0.1 kN/m, so feeding it back
    into the screen meets both targets.  ``count_passive=False``
    sizes the wall as if the toe soil were not there -- the honest
    assumption where future excavation in front of the wall is
    plausible.  Bearing / middle-third are not inverted here: more
    weight helps overturning but raises bearing pressure, so check
    the returned weight in the full screen.  Zero base friction
    with a sliding target passive alone cannot meet raises, rather
    than returning an infinite weight.
    """
    # Validate through the forward screen with a dummy weight.
    probe = retaining_wall_screen(
        retained_height_m, base_width_m, 100.0,
        soil_unit_weight_kn_m3=soil_unit_weight_kn_m3,
        friction_angle_deg=friction_angle_deg,
        surcharge_kpa=surcharge_kpa,
        water_depth_behind_m=water_depth_behind_m,
        passive_depth_m=passive_depth_m,
        base_friction_coeff=base_friction_coeff,
        wall_centroid_from_toe_m=wall_centroid_from_toe_m,
        required_fs_overturning=required_fs_overturning,
        required_fs_sliding=required_fs_sliding)
    base = float(base_width_m)
    centroid = (base / 2.0 if wall_centroid_from_toe_m is None
                else float(wall_centroid_from_toe_m))
    mu = (math.tan(math.radians(2.0 * float(friction_angle_deg) / 3.0))
          if base_friction_coeff is None
          else float(base_friction_coeff))
    # Unrounded thrusts, so the rounded-up weight fed back into the
    # screen meets the targets exactly, not to rounding error.
    raw = _wall_raw(float(retained_height_m), base, 100.0,
                    float(soil_unit_weight_kn_m3),
                    float(friction_angle_deg), float(surcharge_kpa),
                    float(water_depth_behind_m), float(passive_depth_m),
                    mu, centroid, _WATER_UNIT_WEIGHT_KN_M3)
    horizontal = raw["horizontal"]
    overturning = raw["overturning"]
    passive = raw["passive"] if count_passive else 0.0
    passive_moment = passive * float(passive_depth_m) / 3.0
    req_slide = float(required_fs_sliding)
    req_over = float(required_fs_overturning)
    sliding_demand = req_slide * horizontal - passive
    if sliding_demand > 0:
        _require(mu > 0,
                 "base_friction_coeff is 0 and passive thrust alone "
                 "cannot meet the sliding target: no weight suffices")
        weight_sliding = sliding_demand / mu
    else:
        weight_sliding = 0.0
    weight_overturning = max(
        0.0, (req_over * overturning - passive_moment) / centroid)
    governing = ("sliding" if weight_sliding >= weight_overturning
                 else "overturning")
    needed = _ceil_to(max(weight_sliding, weight_overturning), 1)
    return {
        "weight_needed_kn_per_m": needed,
        "weight_for_sliding_kn_per_m": round(weight_sliding, 3),
        "weight_for_overturning_kn_per_m": round(weight_overturning, 3),
        "governing_check": governing,
        "count_passive": bool(count_passive),
        "required_fs_overturning": req_over,
        "required_fs_sliding": req_slide,
        "screening_only": True,
    }


# ------------------------------------------------------------ box culverts
def _box_headwater(flow_per_barrel, span, rise, length, slope, n,
                   tailwater, entrance_loss_coeff, discharge_coeff,
                   area_eff):
    """(HW inlet, HW outlet, parts) for a rectangular barrel, raw."""
    if flow_per_barrel <= 0:
        return 0.0, tailwater, {
            "critical_depth_m": 0.0, "velocity_m_s": 0.0,
            "entrance_loss_m": 0.0, "friction_loss_m": 0.0,
            "exit_loss_m": 0.0, "total_loss_m": 0.0}
    unit_discharge = flow_per_barrel / span
    critical_depth = (unit_discharge ** 2 / _GRAVITY_M_S2) ** (1.0 / 3.0)
    critical_velocity = unit_discharge / critical_depth
    velocity = flow_per_barrel / area_eff
    velocity_head = velocity ** 2 / (2.0 * _GRAVITY_M_S2)
    # Inlet-control envelope, as in drainage_roads for circular
    # barrels: unsubmerged energy at the critical section, or
    # submerged orifice flow about the barrel centroid.
    hw_energy = critical_depth + critical_velocity ** 2 \
        / (2.0 * _GRAVITY_M_S2)
    hw_orifice = rise / 2.0 + (flow_per_barrel
                               / (discharge_coeff * area_eff)) ** 2 \
        / (2.0 * _GRAVITY_M_S2)
    hw_inlet = max(hw_energy, hw_orifice)
    wetted_perimeter = 2.0 * (span + rise)
    hydraulic_radius = area_eff / wetted_perimeter
    friction_slope = (flow_per_barrel * n
                      / (area_eff * hydraulic_radius ** (2.0 / 3.0))) ** 2
    entrance_loss = entrance_loss_coeff * velocity_head
    friction_loss = friction_slope * length
    exit_loss = velocity_head
    total_loss = entrance_loss + friction_loss + exit_loss
    outlet_depth = max(tailwater, (critical_depth + rise) / 2.0)
    hw_outlet = max(0.0, outlet_depth + total_loss - length * slope)
    return hw_inlet, hw_outlet, {
        "critical_depth_m": critical_depth,
        "velocity_m_s": velocity,
        "entrance_loss_m": entrance_loss,
        "friction_loss_m": friction_loss,
        "exit_loss_m": exit_loss,
        "total_loss_m": total_loss,
    }


def box_culvert_capacity(span_m, rise_m, slope, manning_n=0.013,
                         barrels=1, blockage_share=0.0,
                         design_flow_m3_s=None, length_m=None,
                         tailwater_depth_m=0.0,
                         entrance_loss_coeff=0.5, discharge_coeff=0.6):
    """Box-culvert barrel capacity and headwater screen.

    Manning full-flow capacity per barrel,
    ``Q = (1/n) * A_eff * R**(2/3) * sqrt(S)``, with the full
    rectangular wetted perimeter ``2 * (span + rise)`` and
    ``A_eff = span * rise * (1 - blockage_share)`` -- sediment and
    debris in a wadi box are the normal condition to screen for, so
    blockage derates area (and, through it, velocity, friction and
    orifice head) rather than being a footnote.  Full flow is the
    stated barrel assumption: a box on a flat grade with a drowned
    outlet is governed by headwater, not by this number, which is
    why ``length_m`` unlocks the headwater screen (inlet-control
    envelope vs outlet-control losses, exactly as
    :func:`muroorkit.drainage_roads.culvert_headwater_screen` does
    for circular barrels, with rectangular critical depth
    ``dc = (q**2 / g)**(1/3)``, ``q`` = flow per unit width).

    With ``design_flow_m3_s`` the utilisation, design velocity
    (flow over effective area -- the outlet scour / self-cleansing
    number), critical depth and a full-section Froude screen are
    reported.  Structural design, inlet geometry (wingwalls, bevel,
    apron), outlet scour protection and debris dynamics are not
    modelled; ``discharge_coeff`` / ``entrance_loss_coeff`` are the
    stated inputs that carry entrance shape.
    """
    span = _positive("span_m", span_m)
    rise = _positive("rise_m", rise_m)
    gradient = _nonnegative("slope", slope)
    n = _positive("manning_n", manning_n)
    barrel_count = _whole("barrels", barrels)
    blockage = _share("blockage_share", blockage_share)
    _require(blockage < 1.0,
             "blockage_share must be < 1 (a fully blocked box has "
             "no capacity screen, it has a flood)")
    design = (None if design_flow_m3_s is None
              else _nonnegative("design_flow_m3_s", design_flow_m3_s))
    length = (None if length_m is None
              else _positive("length_m", length_m))
    tailwater = _nonnegative("tailwater_depth_m", tailwater_depth_m)
    ke = _nonnegative("entrance_loss_coeff", entrance_loss_coeff)
    cd = _positive("discharge_coeff", discharge_coeff)
    _require(cd <= 1.0, "discharge_coeff must be <= 1")
    area = span * rise
    area_eff = area * (1.0 - blockage)
    wetted = 2.0 * (span + rise)
    hydraulic_radius = area_eff / wetted
    velocity_full = (1.0 / n) * hydraulic_radius ** (2.0 / 3.0) \
        * math.sqrt(gradient)
    capacity = barrel_count * area_eff * velocity_full
    result = {
        "span_m": span,
        "rise_m": rise,
        "barrels": barrel_count,
        "slope": gradient,
        "manning_n": n,
        "blockage_share": blockage,
        "barrel_area_m2": round(area, 4),
        "effective_area_m2": round(area_eff, 4),
        "total_effective_area_m2": round(barrel_count * area_eff, 4),
        "wetted_perimeter_m": round(wetted, 4),
        "hydraulic_radius_m": round(hydraulic_radius, 4),
        "full_flow_velocity_m_s": round(velocity_full, 3),
        "capacity_m3_s": round(capacity, 4),
        "capacity_per_barrel_m3_s": round(capacity / barrel_count, 4),
        "design_flow_m3_s": design,
        "screening_only": True,
    }
    if design is not None:
        per_barrel = design / barrel_count
        unit_discharge = per_barrel / span
        critical_depth = ((unit_discharge ** 2 / _GRAVITY_M_S2)
                          ** (1.0 / 3.0) if per_barrel > 0 else 0.0)
        design_velocity = design / (barrel_count * area_eff)
        hydraulic_depth = area_eff / span
        result.update({
            "utilisation": (round(design / capacity, 4)
                            if capacity > 0 else
                            (0.0 if design == 0 else math.inf)),
            "spare_capacity_m3_s": round(capacity - design, 4),
            "design_velocity_m_s": round(design_velocity, 3),
            "critical_depth_m": round(critical_depth, 4),
            "critical_depth_ratio": round(critical_depth / rise, 4),
            "froude_full_section": round(
                design_velocity
                / math.sqrt(_GRAVITY_M_S2 * hydraulic_depth), 3),
        })
    else:
        result.update({
            "utilisation": None, "spare_capacity_m3_s": None,
            "design_velocity_m_s": None, "critical_depth_m": None,
            "critical_depth_ratio": None, "froude_full_section": None,
        })
    if length is not None and design is not None:
        hw_inlet, hw_outlet, parts = _box_headwater(
            design / barrel_count, span, rise, length, gradient, n,
            tailwater, ke, cd, area_eff)
        headwater = max(hw_inlet, hw_outlet)
        result.update({
            "length_m": length,
            "tailwater_depth_m": tailwater,
            "headwater_inlet_control_m": round(hw_inlet, 3),
            "headwater_outlet_control_m": round(hw_outlet, 3),
            "headwater_depth_m": round(headwater, 3),
            "headwater_ratio_hw_rise": round(headwater / rise, 3),
            "controlling": ("inlet_control" if hw_inlet >= hw_outlet
                            else "outlet_control"),
            "total_loss_m": round(parts["total_loss_m"], 3),
        })
    else:
        result.update({
            "length_m": length,
            "tailwater_depth_m": tailwater,
            "headwater_inlet_control_m": None,
            "headwater_outlet_control_m": None,
            "headwater_depth_m": None,
            "headwater_ratio_hw_rise": None,
            "controlling": None,
            "total_loss_m": None,
        })
    if design is None:
        result["rating"] = "capacity_calculated"
    elif capacity >= design and design > 0:
        result["rating"] = "passes_design_flow"
    elif design == 0:
        result["rating"] = "no_design_flow"
    else:
        result["rating"] = "undersized_for_design_flow"
    return result


def box_culvert_sizing(design_flow_m3_s, slope, manning_n=0.013,
                       blockage_share=0.0, candidate_sizes=None,
                       max_barrels=3, capacity_factor=1.0,
                       max_velocity_m_s=None, min_velocity_m_s=0.0,
                       length_m=None, tailwater_depth_m=0.0,
                       allowable_headwater_depth_m=None,
                       entrance_loss_coeff=0.5, discharge_coeff=0.6):
    """Smallest standard box (and barrel count) for a design flow.

    Every ``candidate_sizes`` entry (default
    :data:`STANDARD_BOX_SIZES_M`) at 1..``max_barrels`` barrels is
    screened with :func:`box_culvert_capacity` and ranked by total
    opening area, then barrel count, then span -- the cheapest hole
    in the embankment first, roughly, and a single cell preferred
    over twins of the same area (one cell blocks less catastrophically
    and is easier to inspect).  The first candidate meeting *all*
    stated criteria wins: capacity at least
    ``capacity_factor * design_flow`` (state 1.2 for a 20 % margin,
    openly, instead of hiding it in the flow), design velocity
    within [``min_velocity_m_s`` (self-cleansing), ``max_velocity_m_s``
    (outlet scour)] where stated, and headwater within
    ``allowable_headwater_depth_m`` where stated (which needs
    ``length_m``).  Velocity criteria cut both ways: a box big
    enough for capacity can be too big to self-cleanse at the design
    flow, and this screen will then prefer a smaller multi-cell
    arrangement or report no feasible standard size.

    When nothing in the catalogue works, ``feasible`` is False and
    the largest-capacity candidate is returned as ``best_candidate``
    so the shortfall is quantified, not hidden.  The design flow
    itself (return period, climate allowance, catchment) is an
    input -- see :mod:`muroorkit.drainage_roads` for the runoff
    screen that produces it.
    """
    design = _positive("design_flow_m3_s", design_flow_m3_s)
    factor = _positive("capacity_factor", capacity_factor)
    barrel_cap = _whole("max_barrels", max_barrels)
    max_velocity = (None if max_velocity_m_s is None
                    else _positive("max_velocity_m_s", max_velocity_m_s))
    min_velocity = _nonnegative("min_velocity_m_s", min_velocity_m_s)
    _require(max_velocity is None or min_velocity <= max_velocity,
             "min_velocity_m_s cannot exceed max_velocity_m_s")
    allowable_hw = (None if allowable_headwater_depth_m is None
                    else _positive("allowable_headwater_depth_m",
                                   allowable_headwater_depth_m))
    _require(allowable_hw is None or length_m is not None,
             "allowable_headwater_depth_m needs length_m for the "
             "headwater screen")
    if candidate_sizes is None:
        sizes = list(STANDARD_BOX_SIZES_M)
    else:
        _require(isinstance(candidate_sizes, (list, tuple))
                 and candidate_sizes,
                 "candidate_sizes must be a non-empty list of "
                 "(span_m, rise_m) pairs")
        sizes = []
        for entry in candidate_sizes:
            _require(isinstance(entry, (list, tuple))
                     and len(entry) == 2,
                     "each candidate size must be a (span_m, rise_m) "
                     "pair")
            sizes.append((_positive("candidate span_m", entry[0]),
                          _positive("candidate rise_m", entry[1])))
    required_capacity = design * factor
    evaluated = []
    for barrels in range(1, barrel_cap + 1):
        for span, rise in sizes:
            screen = box_culvert_capacity(
                span, rise, slope, manning_n=manning_n,
                barrels=barrels, blockage_share=blockage_share,
                design_flow_m3_s=design, length_m=length_m,
                tailwater_depth_m=tailwater_depth_m,
                entrance_loss_coeff=entrance_loss_coeff,
                discharge_coeff=discharge_coeff)
            checks = {
                "capacity": screen["capacity_m3_s"]
                >= required_capacity - 1e-9,
                "max_velocity": (max_velocity is None
                                 or screen["design_velocity_m_s"]
                                 <= max_velocity + 1e-9),
                "min_velocity": screen["design_velocity_m_s"]
                >= min_velocity - 1e-9,
                "headwater": (allowable_hw is None
                              or screen["headwater_depth_m"]
                              <= allowable_hw + 1e-9),
            }
            evaluated.append({
                "span_m": span, "rise_m": rise, "barrels": barrels,
                "total_opening_area_m2": round(barrels * span * rise, 4),
                "checks": checks,
                "feasible": all(checks.values()),
                "screen": screen,
            })
    ranked = sorted(
        evaluated,
        key=lambda c: (c["total_opening_area_m2"], c["barrels"],
                       c["span_m"], c["rise_m"]))
    feasible = [c for c in ranked if c["feasible"]]
    chosen = feasible[0] if feasible else None
    best = max(evaluated, key=lambda c: c["screen"]["capacity_m3_s"])
    return {
        "design_flow_m3_s": design,
        "capacity_factor": factor,
        "required_capacity_m3_s": round(required_capacity, 4),
        "candidates_evaluated": len(evaluated),
        "feasible": chosen is not None,
        "chosen": chosen,
        "best_candidate": best,
        "rating": ("standard_size_selected" if chosen is not None
                   else "no_standard_size_meets_criteria"),
        "screening_only": True,
    }


def box_culvert_top_slab_screen(clear_span_m, cover_depth_m,
                                soil_unit_weight_kn_m3=18.0,
                                live_surcharge_kpa=10.0,
                                slab_thickness_m=0.3,
                                concrete_unit_weight_kn_m3=25.0,
                                allowable_moment_knm_per_m=None):
    """Top-slab strip screen: earth + live load over a box culvert.

    A 1 m strip of top slab carries ``gamma * cover`` of fill, the
    stated uniform live surcharge (traffic over the crossing,
    smeared -- a wheel load at shallow cover is *not* uniform, so
    raise the surcharge or do a proper distribution check where
    cover is thin), and its own weight.  Effective span is stated
    as clear span plus slab thickness.  Both moment bounds are
    reported: simply supported ``w * L**2 / 8`` and fixed-ended
    ``w * L**2 / 12``; a monolithic box corner is between the two,
    nearer fixed, and the gap between them is the modelling
    uncertainty a frame analysis would remove.  Shear ``w * L / 2``
    is the support value.  With ``allowable_moment_knm_per_m`` (from
    a reinforced-concrete section check by the designer -- this
    screen computes no capacity) utilisation is against the
    simply supported bound, the conservative one.

    Not modelled: frame action / side-wall moments, lateral earth
    pressure on the walls, buoyancy / flotation of an empty box in
    a flooded wadi, differential settlement, joint and waterproofing
    detail.  Cover depth also governs whether the box can be
    inspected and whether a vehicle can fall into the inlet --
    traffic questions this screen does not answer.
    """
    span = _positive("clear_span_m", clear_span_m)
    cover = _nonnegative("cover_depth_m", cover_depth_m)
    gamma = _positive("soil_unit_weight_kn_m3", soil_unit_weight_kn_m3)
    live = _nonnegative("live_surcharge_kpa", live_surcharge_kpa)
    thickness = _positive("slab_thickness_m", slab_thickness_m)
    gamma_c = _positive("concrete_unit_weight_kn_m3",
                        concrete_unit_weight_kn_m3)
    allowable = (None if allowable_moment_knm_per_m is None
                 else _positive("allowable_moment_knm_per_m",
                                allowable_moment_knm_per_m))
    earth_load = gamma * cover
    slab_weight = gamma_c * thickness
    total_load = earth_load + live + slab_weight
    effective_span = span + thickness
    moment_ss = total_load * effective_span ** 2 / 8.0
    moment_fixed = total_load * effective_span ** 2 / 12.0
    shear = total_load * effective_span / 2.0
    utilisation = (moment_ss / allowable if allowable is not None
                   else None)
    if utilisation is None:
        rating = "demand_calculated"
    elif utilisation <= 0.85:
        rating = "within_allowable_moment"
    elif utilisation <= 1.0:
        rating = "marginal_engineer_review"
    else:
        rating = "exceeds_allowable_moment"
    return {
        "clear_span_m": span,
        "effective_span_m": round(effective_span, 3),
        "cover_depth_m": cover,
        "earth_load_kpa": round(earth_load, 3),
        "live_surcharge_kpa": live,
        "slab_self_weight_kpa": round(slab_weight, 3),
        "total_load_kpa": round(total_load, 3),
        "moment_simply_supported_knm_per_m": round(moment_ss, 3),
        "moment_fixed_ended_knm_per_m": round(moment_fixed, 3),
        "support_shear_kn_per_m": round(shear, 3),
        "allowable_moment_knm_per_m": allowable,
        "utilisation": (round(utilisation, 4)
                        if utilisation is not None else None),
        "rating": rating,
        "screening_only": True,
    }


# ------------------------------------------------- pedestrian footbridges
def natural_frequency_beam(span_m, mass_per_m_kg, ei_kn_m2):
    """First frequency (Hz) of a simply supported uniform beam.

    ``f1 = (pi / (2 * L**2)) * sqrt(EI / m)`` with ``EI`` converted
    from kN.m2 and ``m`` the mass per metre *including* surfacing,
    parapets and any crowd mass the analyst chooses to include
    (a dense crowd adds mass and lowers the frequency toward the
    walking band -- check both empty and loaded).  Continuity,
    cable stays, integral abutments, torsion and higher modes are
    not modelled; a measured frequency from an ambient-vibration
    test beats this estimate every time, and
    :func:`pedestrian_bridge_vibration_screen` accepts one directly.
    """
    span = _positive("span_m", span_m)
    mass = _positive("mass_per_m_kg", mass_per_m_kg)
    ei = _positive("ei_kn_m2", ei_kn_m2)
    return (math.pi / (2.0 * span ** 2)) * math.sqrt(ei * 1000.0 / mass)


def natural_frequency_from_deflection(static_deflection_mm):
    """Frequency (Hz) implied by a static midspan deflection.

    ``f = (1 / (2*pi)) * sqrt(g / delta)``, i.e. about
    ``15.8 / sqrt(delta_mm)``: 25 mm of sag under the stated load
    implies roughly 3.2 Hz.  The load whose deflection is stated
    matters (self-weight sag implies the empty-bridge frequency
    only if the mass matches); this is the back-of-envelope cross
    check on :func:`natural_frequency_beam`, not a measurement.
    """
    deflection = _positive("static_deflection_mm", static_deflection_mm)
    return (1.0 / (2.0 * math.pi)) * math.sqrt(
        _GRAVITY_M_S2 / (deflection / 1000.0))


def _crowd_acceleration(force_eq_n, modal_mass_kg, freq_ratio,
                        damping_ratio):
    """Harmonic SDOF acceleration amplitude (m/s2), raw."""
    amplification = 1.0 / math.sqrt(
        (1.0 - freq_ratio ** 2) ** 2
        + (2.0 * damping_ratio * freq_ratio) ** 2)
    return force_eq_n * amplification / modal_mass_kg, amplification


def pedestrian_bridge_vibration_screen(
        span_m, deck_width_m, mass_per_m_kg, ei_kn_m2=None,
        natural_frequency_hz=None, damping_ratio=0.005,
        pedestrian_count=None, pedestrian_density_per_m2=None,
        direction="vertical", walking_frequency_hz=None,
        pedestrian_weight_n=700.0, dynamic_load_factor=None,
        synchronisation_share=1.0,
        allowable_acceleration_m_s2=None):
    """Pedestrian-induced vibration / comfort screen for a footbridge.

    The deck is a simply supported uniform beam: frequency from
    ``ei_kn_m2`` (:func:`natural_frequency_beam`) or stated directly
    as ``natural_frequency_hz`` (exactly one), modal mass
    ``m * L / 2`` (first sine mode).  The crowd is
    ``pedestrian_count`` or ``pedestrian_density_per_m2`` over the
    deck area (neither stated: a stated default density of
    0.5 ped/m2, busy but not crush).  Excitation is one harmonic at
    the walking frequency: each pedestrian applies
    ``dynamic_load_factor * weight`` (defaults in
    :data:`PEDESTRIAN_DIRECTION_SCREEN`: vertical 0.4 at 2.0 Hz,
    lateral 0.05 at 1.0 Hz), and the crowd's equivalent synchronised
    count is ``synchronisation_share * sqrt(N)`` -- random-phase
    pedestrians partly cancel, which is the stated reason a crowd
    of 100 is not 100x one person; set the share lower only with
    evidence, and remember lateral lock-in can drive it toward 1
    once movement is felt.  Acceleration is the SDOF harmonic
    response ``a = F_eq * DAF / M_modal`` with
    ``DAF = 1 / sqrt((1 - r**2)**2 + (2*zeta*r)**2)``,
    ``r = f_walk / f_n``: at resonance this is the familiar
    ``F / (2*zeta*M)``, far from resonance the damping barely
    matters and stiffness / mass are the levers.

    Reported: frequency against the stated critical bands
    (0.8-1.2x and, vertical only, 1.6-2.4x the walking frequency --
    first and second walking harmonics), acceleration against the
    stated comfort allowance, the damping ratio that *would* be
    needed to meet the allowance (bisection, rounded up; ``None``
    if even 30 % damping cannot, which means detune or add mass,
    not dampers alone), the largest crowd meeting the allowance at
    the stated damping (rounded down), static crowd deflection
    where EI is known, and the acceleration if damping were halved
    (the sensitivity that governs every resonant footbridge).
    Rating: ``comfortable_screen`` (a <= allowance),
    ``uncomfortable_engineer_review`` (<= 2.5x allowance),
    ``excessive_screen`` above that -- stated bands, not a comfort
    standard.

    Not modelled: higher / torsional modes, running, jumping,
    vandal loading, wind (vortex shedding on a slender deck is a
    separate screen), crowd mass / stiffness interaction, tuned
    mass damper design.  A screen pass is not a dynamic design.
    """
    span = _positive("span_m", span_m)
    width = _positive("deck_width_m", deck_width_m)
    mass = _positive("mass_per_m_kg", mass_per_m_kg)
    _require((ei_kn_m2 is None) != (natural_frequency_hz is None),
             "pass exactly one of ei_kn_m2 or natural_frequency_hz")
    ei = (None if ei_kn_m2 is None else _positive("ei_kn_m2", ei_kn_m2))
    if natural_frequency_hz is not None:
        frequency = _positive("natural_frequency_hz",
                              natural_frequency_hz)
    else:
        frequency = natural_frequency_beam(span, mass, ei)
    damping = _positive("damping_ratio", damping_ratio)
    _require(damping < 1.0, "damping_ratio must be < 1")
    _require(direction in PEDESTRIAN_DIRECTION_SCREEN,
             f"direction must be one of "
             f"{tuple(PEDESTRIAN_DIRECTION_SCREEN)}")
    defaults = PEDESTRIAN_DIRECTION_SCREEN[direction]
    walking = (defaults["walking_frequency_hz"]
               if walking_frequency_hz is None
               else _positive("walking_frequency_hz",
                              walking_frequency_hz))
    weight = _positive("pedestrian_weight_n", pedestrian_weight_n)
    alpha = (defaults["dynamic_load_factor"]
             if dynamic_load_factor is None
             else _nonnegative("dynamic_load_factor",
                               dynamic_load_factor))
    sync = _share("synchronisation_share", synchronisation_share)
    allowable = (defaults["allowable_acceleration_m_s2"]
                 if allowable_acceleration_m_s2 is None
                 else _positive("allowable_acceleration_m_s2",
                                allowable_acceleration_m_s2))
    _require(not (pedestrian_count is not None
                  and pedestrian_density_per_m2 is not None),
             "pass pedestrian_count or pedestrian_density_per_m2, "
             "not both")
    deck_area = span * width
    if pedestrian_count is not None:
        count = _nonnegative("pedestrian_count", pedestrian_count)
        density = count / deck_area
    else:
        density = (0.5 if pedestrian_density_per_m2 is None
                   else _nonnegative("pedestrian_density_per_m2",
                                     pedestrian_density_per_m2))
        count = density * deck_area
    modal_mass = mass * span / 2.0
    equivalent = sync * math.sqrt(count) if count > 0 else 0.0
    force_eq = alpha * weight * equivalent
    ratio = walking / frequency
    acceleration, amplification = _crowd_acceleration(
        force_eq, modal_mass, ratio, damping)
    half_damping_accel, _ = _crowd_acceleration(
        force_eq, modal_mass, ratio, damping / 2.0)
    # Critical bands as multiples of the walking frequency.
    bands = [(0.8, 1.2)]
    if direction == "vertical":
        bands.append((1.6, 2.4))
    multiple = frequency / walking
    in_band = any(low <= multiple <= high for low, high in bands)
    near_band = any(low * 0.8 <= multiple <= high * 1.25
                    for low, high in bands)
    frequency_risk = ("in_critical_band" if in_band
                      else "near_critical_band" if near_band
                      else "clear_of_walking_bands")
    # Damping needed for the allowance, by bisection on zeta.
    def accel_at(zeta):
        return _crowd_acceleration(force_eq, modal_mass, ratio,
                                   zeta)[0]
    if force_eq == 0 or accel_at(0.0005) <= allowable:
        damping_needed = 0.0005 if force_eq > 0 else 0.0
    elif accel_at(0.30) > allowable:
        damping_needed = None
    else:
        low, high = 0.0005, 0.30
        for _ in range(80):
            mid = (low + high) / 2.0
            if accel_at(mid) <= allowable:
                high = mid
            else:
                low = mid
        damping_needed = _ceil_to(high, 4)
    # Largest crowd meeting the allowance at the stated damping:
    # a is proportional to sqrt(N), so invert exactly.
    if alpha == 0 or sync == 0:
        max_pedestrians = None
    else:
        per_sqrt = alpha * weight * sync * amplification / modal_mass
        max_pedestrians = int(math.floor((allowable / per_sqrt) ** 2))
    static_deflection = None
    if ei is not None:
        crowd_load_n_per_m = count * weight / span
        static_deflection = (5.0 * crowd_load_n_per_m * span ** 4
                             / (384.0 * ei * 1000.0) * 1000.0)
    if acceleration <= allowable:
        rating = "comfortable_screen"
    elif acceleration <= 2.5 * allowable:
        rating = "uncomfortable_engineer_review"
    else:
        rating = "excessive_screen"
    return {
        "span_m": span,
        "deck_width_m": width,
        "direction": direction,
        "natural_frequency_hz": round(frequency, 4),
        "walking_frequency_hz": walking,
        "frequency_ratio_walk_over_natural": round(ratio, 4),
        "frequency_risk": frequency_risk,
        "damping_ratio": damping,
        "pedestrian_count": round(count, 2),
        "pedestrian_density_per_m2": round(density, 4),
        "equivalent_synchronised_pedestrians": round(equivalent, 3),
        "modal_mass_kg": round(modal_mass, 1),
        "equivalent_force_n": round(force_eq, 1),
        "dynamic_amplification": round(amplification, 3),
        "acceleration_m_s2": round(acceleration, 4),
        "acceleration_if_damping_halved_m_s2": round(
            half_damping_accel, 4),
        "allowable_acceleration_m_s2": allowable,
        "utilisation": round(acceleration / allowable, 4),
        "damping_ratio_needed": damping_needed,
        "max_pedestrians_for_allowable": max_pedestrians,
        "static_crowd_deflection_mm": (
            round(static_deflection, 2)
            if static_deflection is not None else None),
        "rating": rating,
        "screening_only": True,
    }


# ------------------------------------------------------------ gantry signs
def _wind_speed_ms(wind_speed_kmh, wind_speed_m_s):
    _require((wind_speed_kmh is None) != (wind_speed_m_s is None),
             "pass exactly one of wind_speed_kmh or wind_speed_m_s")
    if wind_speed_m_s is not None:
        return _nonnegative("wind_speed_m_s", wind_speed_m_s)
    return _nonnegative("wind_speed_kmh", wind_speed_kmh) / 3.6


def wind_pressure_pa(wind_speed_kmh=None, wind_speed_m_s=None,
                     air_density_kg_m3=1.225, gust_factor=1.0):
    """Wind dynamic pressure (Pa): ``gust * 0.5 * rho * v**2``.

    ``gust_factor`` multiplies the *pressure* (a stated allowance
    for gustiness / exposure / height, to come from the governing
    wind map and terrain -- the default 1.0 is bare dynamic
    pressure at the stated speed, and the speed itself, its return
    period and its reference height are inputs, not asserted here).
    Pressure grows with speed squared: 90 km/h is 383 Pa, 130 km/h
    is 799 Pa -- the return-period argument is worth more than any
    refinement of the drag coefficient.
    """
    speed = _wind_speed_ms(wind_speed_kmh, wind_speed_m_s)
    density = _positive("air_density_kg_m3", air_density_kg_m3)
    gust = _positive("gust_factor", gust_factor)
    return gust * 0.5 * density * speed ** 2


def gantry_sign_wind_load(sign_width_m, sign_height_m, centre_height_m,
                          wind_speed_kmh=None, wind_speed_m_s=None,
                          panels=1, drag_coeff=1.2, solidity_share=1.0,
                          air_density_kg_m3=1.225, gust_factor=1.0,
                          posts=2, span_m=None, truss_depth_m=None,
                          eccentricity_m=0.0,
                          foundation_weight_per_post_kn=None,
                          foundation_base_width_m=None,
                          foundation_length_m=None,
                          base_friction_coeff=0.4,
                          allowable_bearing_kpa=None,
                          required_fs_overturning=1.5,
                          required_fs_sliding=1.5):
    """Wind load on a gantry / cantilever sign and its foundations.

    Force ``F = q * Cd * A_solid`` with ``q`` from
    :func:`wind_pressure_pa`, ``A_solid`` the panel area
    (``panels * width * height * solidity_share`` -- a lattice
    backing or perforated panel states its solidity, a solid
    bilingual direction sign is 1.0), and ``drag_coeff`` stated
    (see :data:`WIND_DRAG_COEFFICIENT_SCREEN`).  The resultant acts
    at ``centre_height_m``, so base overturning moment is
    ``F * h``; posts share force and moment equally (stated: a
    cantilever sign has ``posts=1`` and takes it all, plus torsion
    ``F * eccentricity_m`` from the sign centroid to the post).
    With ``span_m`` the wind is also smeared as a UDL along the
    gantry truss, ``M = w * span**2 / 8``, and with
    ``truss_depth_m`` the chord axial force ``M / depth`` -- the
    number that sizes the truss chords, and the reason deep
    trusses are light.

    With ``foundation_weight_per_post_kn`` and
    ``foundation_base_width_m`` (the base dimension in the wind
    direction) each post foundation gets the rigid-body screen:
    FS overturning ``W * B/2 / M_post``, FS sliding
    ``mu * W / F_post``, resultant position / eccentricity, and
    bearing pressures where ``foundation_length_m`` (plan dimension
    along the road) is also stated.  Rating mirrors the retaining
    wall: pass / marginal / fail against the stated FS targets and
    bearing allowable; without foundation inputs the rating is
    ``load_calculated``.

    Not modelled: vortex shedding / fatigue of the posts and
    connections (the usual gantry failure, driven by everyday
    winds, not the design storm), sign-panel and connection
    design, vehicle collision, ice / sand accretion, shielding by
    adjacent structures, wind directionality.  A screen pass is
    not a gantry design.
    """
    width = _positive("sign_width_m", sign_width_m)
    height = _positive("sign_height_m", sign_height_m)
    centre = _positive("centre_height_m", centre_height_m)
    panel_count = _whole("panels", panels)
    drag = _positive("drag_coeff", drag_coeff)
    solidity = _share("solidity_share", solidity_share)
    post_count = _whole("posts", posts)
    span = (None if span_m is None else _positive("span_m", span_m))
    truss_depth = (None if truss_depth_m is None
                   else _positive("truss_depth_m", truss_depth_m))
    _require(truss_depth is None or span is not None,
             "truss_depth_m needs span_m for the truss moment")
    eccentricity = _nonnegative("eccentricity_m", eccentricity_m)
    mu = _nonnegative("base_friction_coeff", base_friction_coeff)
    req_over = _positive("required_fs_overturning",
                         required_fs_overturning)
    req_slide = _positive("required_fs_sliding", required_fs_sliding)
    pressure = wind_pressure_pa(wind_speed_kmh=wind_speed_kmh,
                                wind_speed_m_s=wind_speed_m_s,
                                air_density_kg_m3=air_density_kg_m3,
                                gust_factor=gust_factor)
    speed_ms = _wind_speed_ms(wind_speed_kmh, wind_speed_m_s)
    panel_area = panel_count * width * height
    solid_area = panel_area * solidity
    force_kn = pressure * drag * solid_area / 1000.0
    moment_knm = force_kn * centre
    force_per_post = force_kn / post_count
    moment_per_post = moment_knm / post_count
    result = {
        "wind_speed_kmh": round(speed_ms * 3.6, 2),
        "wind_pressure_pa": round(pressure, 2),
        "wind_pressure_kpa": round(pressure / 1000.0, 4),
        "panel_area_m2": round(panel_area, 3),
        "solid_area_m2": round(solid_area, 3),
        "drag_coeff": drag,
        "wind_force_kn": round(force_kn, 3),
        "base_overturning_moment_knm": round(moment_knm, 3),
        "posts": post_count,
        "force_per_post_kn": round(force_per_post, 3),
        "moment_per_post_knm": round(moment_per_post, 3),
        "torsion_knm": round(force_kn * eccentricity, 3),
        "screening_only": True,
    }
    if span is not None:
        udl = force_kn / span
        truss_moment = udl * span ** 2 / 8.0
        result["truss_udl_kn_per_m"] = round(udl, 4)
        result["truss_moment_knm"] = round(truss_moment, 3)
        result["truss_chord_force_kn"] = (
            round(truss_moment / truss_depth, 3)
            if truss_depth is not None else None)
    else:
        result["truss_udl_kn_per_m"] = None
        result["truss_moment_knm"] = None
        result["truss_chord_force_kn"] = None
    _require((foundation_weight_per_post_kn is None)
             == (foundation_base_width_m is None),
             "foundation_weight_per_post_kn and "
             "foundation_base_width_m must be supplied together")
    if foundation_weight_per_post_kn is None:
        result.update({
            "fs_overturning": None, "fs_sliding": None,
            "resultant_from_toe_m": None, "eccentricity_m": None,
            "within_middle_third": None,
            "bearing_q_max_kpa": None, "bearing_q_min_kpa": None,
            "bearing_within_allowable": None,
            "rating": "load_calculated",
        })
        return result
    weight = _positive("foundation_weight_per_post_kn",
                       foundation_weight_per_post_kn)
    base_width = _positive("foundation_base_width_m",
                           foundation_base_width_m)
    foundation_length = (None if foundation_length_m is None
                         else _positive("foundation_length_m",
                                        foundation_length_m))
    allowable = (None if allowable_bearing_kpa is None
                 else _positive("allowable_bearing_kpa",
                                allowable_bearing_kpa))
    if moment_per_post > 0:
        fs_overturning = weight * base_width / 2.0 / moment_per_post
        resultant = base_width / 2.0 - moment_per_post / weight
    else:
        fs_overturning = math.inf
        resultant = base_width / 2.0
    fs_sliding = (mu * weight / force_per_post
                  if force_per_post > 0 else math.inf)
    bearing = _bearing(weight, base_width, resultant,
                       foundation_length_m=foundation_length)
    q_max = bearing["q_max"] if foundation_length is not None else None
    q_min = bearing["q_min"] if foundation_length is not None else None
    bearing_ok = (None if allowable is None or q_max is None
                  else bool(q_max <= allowable + 1e-9))
    if (fs_overturning < 1.0 or fs_sliding < 1.0 or resultant <= 0
            or bearing_ok is False):
        rating = "screen_fail"
    elif (fs_overturning >= req_over and fs_sliding >= req_slide
            and bearing["within_middle_third"]):
        rating = "screen_pass"
    else:
        rating = "marginal_engineer_review"
    result.update({
        "foundation_weight_per_post_kn": weight,
        "foundation_base_width_m": base_width,
        "fs_overturning": (round(fs_overturning, 3)
                           if math.isfinite(fs_overturning) else math.inf),
        "fs_sliding": (round(fs_sliding, 3)
                       if math.isfinite(fs_sliding) else math.inf),
        "required_fs_overturning": req_over,
        "required_fs_sliding": req_slide,
        "resultant_from_toe_m": round(resultant, 3),
        "eccentricity_m": round(bearing["eccentricity_m"], 3),
        "within_middle_third": bearing["within_middle_third"],
        "bearing_q_max_kpa": (round(q_max, 2) if q_max is not None
                              else None),
        "bearing_q_min_kpa": (round(q_min, 2) if q_min is not None
                              else None),
        "allowable_bearing_kpa": allowable,
        "bearing_within_allowable": bearing_ok,
        "rating": rating,
    })
    return result


def gantry_foundation_weight_needed(force_per_post_kn, centre_height_m,
                                    foundation_base_width_m,
                                    base_friction_coeff=0.4,
                                    required_fs_overturning=1.5,
                                    required_fs_sliding=1.5):
    """Foundation weight per post for the stated FS targets.

    Exact inverse of the foundation screen in
    :func:`gantry_sign_wind_load`: overturning needs
    ``W >= FS * F * h / (B/2)``, sliding needs
    ``W >= FS * F / mu``.  The governing weight is rounded *up* to
    0.1 kN so feeding it back meets both targets.  This is the
    ballast argument in one number: a wide, shallow pad buys
    overturning resistance with geometry, sliding only with weight
    (or a shear key / piles, which this screen does not model).
    Zero friction with a sliding target raises.  Bearing pressure
    is not inverted -- more weight raises it -- so check the
    returned weight in the full screen.
    """
    force = _nonnegative("force_per_post_kn", force_per_post_kn)
    centre = _positive("centre_height_m", centre_height_m)
    base_width = _positive("foundation_base_width_m",
                           foundation_base_width_m)
    mu = _nonnegative("base_friction_coeff", base_friction_coeff)
    req_over = _positive("required_fs_overturning",
                         required_fs_overturning)
    req_slide = _positive("required_fs_sliding", required_fs_sliding)
    weight_overturning = req_over * force * centre / (base_width / 2.0)
    if force > 0 and req_slide > 0:
        _require(mu > 0,
                 "base_friction_coeff is 0: no foundation weight "
                 "meets a sliding target by friction alone")
        weight_sliding = req_slide * force / mu
    else:
        weight_sliding = 0.0
    governing = ("sliding" if weight_sliding >= weight_overturning
                 else "overturning")
    return {
        "weight_needed_per_post_kn": _ceil_to(
            max(weight_overturning, weight_sliding), 1),
        "weight_for_overturning_kn": round(weight_overturning, 3),
        "weight_for_sliding_kn": round(weight_sliding, 3),
        "governing_check": governing,
        "required_fs_overturning": req_over,
        "required_fs_sliding": req_slide,
        "screening_only": True,
    }


def gantry_wind_speed_capacity(solid_area_m2, allowable_force_kn,
                               drag_coeff=1.2, air_density_kg_m3=1.225,
                               gust_factor=1.0):
    """Wind speed at which a stated allowable force is reached.

    Exact inverse of ``F = gust * 0.5 * rho * v**2 * Cd * A``,
    rounded *down* to 0.1 km/h so feeding it back stays within the
    allowable force.  The useful question for an existing gantry
    with a rated connection / foundation: not "what is the design
    wind?" but "what wind speed is this structure actually good
    for, and how often does the site see it?" -- the second half
    needs the local wind record, which is an input elsewhere.
    """
    area = _positive("solid_area_m2", solid_area_m2)
    force = _nonnegative("allowable_force_kn", allowable_force_kn)
    drag = _positive("drag_coeff", drag_coeff)
    density = _positive("air_density_kg_m3", air_density_kg_m3)
    gust = _positive("gust_factor", gust_factor)
    speed_ms = math.sqrt(2.0 * force * 1000.0
                         / (gust * density * drag * area))
    return {
        "wind_speed_capacity_kmh": _floor_to(speed_ms * 3.6, 1),
        "wind_speed_capacity_m_s": _floor_to(speed_ms, 3),
        "allowable_force_kn": force,
        "solid_area_m2": area,
        "screening_only": True,
    }


# -------------------------------------------------------------- integrated
def structures_traffic_screen(retaining_wall=None, box_culvert=None,
                              pedestrian_bridge=None, gantry=None):
    """Run any subset of the four structure screens in one call.

    Each argument is a dict of keyword arguments for the matching
    screen (``retaining_wall_screen``, ``box_culvert_sizing``,
    ``pedestrian_bridge_vibration_screen``, ``gantry_sign_wind_load``)
    or ``None`` to skip it; at least one is required.  The overall
    rating is the worst of the parts on a stated severity order
    (pass / comfortable / selected < marginal / uncomfortable <
    fail / excessive / no standard size), and ``checks`` lists each
    part's rating so the governing structure is named, not averaged
    away.  This is a corridor-review convenience: the four screens
    share no physics, and each keeps its own stated assumptions.
    """
    parts = {}
    if retaining_wall is not None:
        _require(isinstance(retaining_wall, dict),
                 "retaining_wall must be a dict of keyword arguments")
        parts["retaining_wall"] = retaining_wall_screen(**retaining_wall)
    if box_culvert is not None:
        _require(isinstance(box_culvert, dict),
                 "box_culvert must be a dict of keyword arguments")
        parts["box_culvert"] = box_culvert_sizing(**box_culvert)
    if pedestrian_bridge is not None:
        _require(isinstance(pedestrian_bridge, dict),
                 "pedestrian_bridge must be a dict of keyword arguments")
        parts["pedestrian_bridge"] = pedestrian_bridge_vibration_screen(
            **pedestrian_bridge)
    if gantry is not None:
        _require(isinstance(gantry, dict),
            "gantry must be a dict of keyword arguments")
        parts["gantry"] = gantry_sign_wind_load(**gantry)
    _require(parts, "pass at least one of retaining_wall, "
                    "box_culvert, pedestrian_bridge, gantry")
    severity = {
        "screen_pass": 0, "comfortable_screen": 0,
        "standard_size_selected": 0, "load_calculated": 0,
        "marginal_engineer_review": 1,
        "uncomfortable_engineer_review": 1,
        "screen_fail": 2, "excessive_screen": 2,
        "no_standard_size_meets_criteria": 2,
    }
    checks = [{"structure": name, "rating": part["rating"]}
              for name, part in parts.items()]
    worst = max(checks, key=lambda c: severity[c["rating"]])
    overall = {0: "screen_pass", 1: "marginal_engineer_review",
               2: "screen_fail"}[severity[worst["rating"]]]
    return {
        "parts": parts,
        "checks": checks,
        "governing_structure": worst["structure"],
        "overall_rating": overall,
        "screening_only": True,
    }
