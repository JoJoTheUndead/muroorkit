"""Heritage-district traffic screening -- calming, vibration, coaches,
pedestrianisation.

Preliminary / educational estimates, in the spirit of the rest of
MuroorKit: every crossing speed, vibration factor, threshold, dwell
time, evaporation share and uplift below is a *stated assumption* to
calibrate with local survey data (speed surveys, vibration
monitoring at the building line, coach counts at the governing hour,
pedestrian counts before and after), not a design standard, not a
conservation specification, and not an official specification of any
Saudi authority.  In particular the vibration thresholds are
screening placeholders chosen so the arithmetic is transparent and
replaceable -- the governing conservation / structural requirement,
where one exists, is an input to pass in, not a number asserted
here.  No historic district, building or street in any Saudi city is
described anywhere in this module; all such numbers are inputs.

Saudi context that motivates the screens: historic cores with narrow
lanes, earthen or stone fabric that is sensitive to vibration and to
vertical-deflection calming devices, and paving that is itself part
of the heritage; visitor coaches that arrive in platoons, dwell
while a whole group boards, and need shaded waiting space in extreme
heat, not just kerb length; and pedestrianisation proposals whose
case rests on traffic evaporation, reclaimed area and extra visits,
tested honestly against the diversion route's spare capacity and
the access traffic (residents, servicing, emergency) that never
goes away.

How this composes with neighbours: area-scale traffic filtering and
evaporation are in :mod:`muroorkit.urban_design`, plaza and market
capacity in :mod:`muroorkit.public_realm`, and pedestrian level of
service in :mod:`muroorkit.pedestrian`; here the questions are the
heritage-specific prior ones -- how close must calming devices be,
how far must heavy traffic be from fragile fabric, how many coach
bays, and whether pedestrianising pays its way.  Tourism demand
itself is in :mod:`muroorkit.tourism`.

Units are explicit in argument names.  Shares are fractions in
[0, 1], not percent.  Counts of devices, bays and people are whole
numbers (floors for capacity, ceilings for provision, with
float-noise guards so an exact fit is not rounded the wrong way).
Pure standard library.
"""
import math

__all__ = [
    "CALMING_DEVICES",
    "BUILDING_VIBRATION_SCREEN_MM_S",
    "VEHICLE_VIBRATION_FACTOR",
    "SURFACE_VIBRATION_FACTOR",
    "traffic_calming_plan",
    "audit_traffic_calming_spacing",
    "traffic_vibration_screen",
    "vibration_setback_needed",
    "coach_dropoff_capacity",
    "coach_bays_needed",
    "coach_dropoff_curb_layout",
    "pedestrianisation_benefit",
    "pedestrianisation_break_even",
]

# Stated screening values per calming device: the speed a vehicle
# crosses it at, the delay it adds per vehicle, and a heritage
# caution.  Vertical deflection (humps especially) sends vibration
# into adjacent fabric and is hard on historic paving; horizontal
# deflection (chicanes, pinch points) and raised crossings are
# usually the gentler starting point in a historic core -- but every
# number here is a placeholder for a local speed survey.
CALMING_DEVICES = {
    "speed_hump": {
        "crossing_speed_kmh": 10.0,
        "delay_s_per_vehicle": 10.0,
        "heritage_note": "caution_vibration_and_paving",
    },
    "speed_table": {
        "crossing_speed_kmh": 15.0,
        "delay_s_per_vehicle": 7.0,
        "heritage_note": "gentler_vertical_deflection",
    },
    "raised_crossing": {
        "crossing_speed_kmh": 12.0,
        "delay_s_per_vehicle": 6.0,
        "heritage_note": "gentler_vertical_deflection",
    },
    "chicane": {
        "crossing_speed_kmh": 12.0,
        "delay_s_per_vehicle": 5.0,
        "heritage_note": "horizontal_deflection_no_vibration",
    },
    "pinch_point": {
        "crossing_speed_kmh": 15.0,
        "delay_s_per_vehicle": 4.0,
        "heritage_note": "horizontal_deflection_no_vibration",
    },
}

# Stated screening thresholds (peak particle velocity, mm/s) by
# building sensitivity.  Placeholders for comparing options, NOT
# damage limits: a real assessment needs monitoring and a structural
# / conservation engineer, and the governing requirement, where one
# exists, overrides these via threshold_mm_s.
BUILDING_VIBRATION_SCREEN_MM_S = {
    "fragile_earthen": 1.5,
    "historic_masonry": 3.0,
    "robust_modern": 5.0,
}

# Stated relative vibration source factors, heavy truck = 1.
VEHICLE_VIBRATION_FACTOR = {
    "car": 0.25,
    "minibus": 0.5,
    "coach": 0.85,
    "bus": 0.9,
    "heavy_truck": 1.0,
}

# Stated surface-condition multipliers.  The surface is often the
# whole story: a pothole, a sett edge or a hump approach can multiply
# what a smooth street transmits, which is why resurfacing sometimes
# beats rerouting.
SURFACE_VIBRATION_FACTOR = {
    "smooth_asphalt": 1.0,
    "patched": 1.4,
    "sett_or_cobble": 1.8,
    "pothole_or_hump_approach": 2.5,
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


def _share(name, value, allow_zero=True):
    number = _finite(name, value)
    _require(number >= 0 if allow_zero else number > 0,
             f"{name} must be {'>= 0' if allow_zero else '> 0'} "
             "(a fraction, not %)")
    _require(number <= 1, f"{name} must be <= 1 (a fraction, not %)")
    return number


def _ceil_exact(exact):
    """Ceiling that does not round an exact fit up on float noise."""
    return math.ceil(exact - 1e-9) if exact > 0 else 0


def _floor_exact(exact):
    """Floor that does not round an exact fit down on float noise."""
    return math.floor(exact + 1e-9) if exact > 0 else 0


def _ceil_to(value, digits):
    """Round a *needed* quantity up, so feeding it back still works."""
    factor = 10 ** digits
    return math.ceil(value * factor - 1e-9) / factor


def _floor_to(value, digits):
    """Round an *allowable* quantity down, so feeding it back works."""
    factor = 10 ** digits
    return math.floor(value * factor + 1e-9) / factor


def _device(device_type, crossing_speed_kmh):
    _require(isinstance(device_type, str)
             and device_type in CALMING_DEVICES,
             f"device_type must be one of {tuple(CALMING_DEVICES)}")
    preset = CALMING_DEVICES[device_type]
    crossing = (preset["crossing_speed_kmh"]
                if crossing_speed_kmh is None
                else _positive("crossing_speed_kmh", crossing_speed_kmh))
    return preset, crossing


def _max_spacing_for_target(target_kmh, crossing_kmh, gain):
    """Spacing at which mid-gap speed just reaches the target."""
    return 2.0 * (target_kmh - crossing_kmh) / gain


def _mid_gap_speed(spacing_m, crossing_kmh, gain, cap_kmh=None):
    speed = crossing_kmh + gain * spacing_m / 2.0
    return min(speed, cap_kmh) if cap_kmh is not None else speed


# --------------------------------------------------------- traffic calming
def traffic_calming_plan(street_length_m, current_speed_kmh,
                         target_speed_kmh=20.0,
                         device_type="speed_table",
                         crossing_speed_kmh=None,
                         speed_gain_kmh_per_m=0.2,
                         unit_cost=None, daily_vehicles=None):
    """Calming devices a historic street needs to hit a target speed.

    The stated speed model is deliberately crude and transparent: a
    vehicle crosses a device at the device's crossing speed (see
    :data:`CALMING_DEVICES`, overridable) and regains speed linearly
    at ``speed_gain_kmh_per_m`` (default 0.2 km/h per metre, a
    placeholder for a local speed survey) until the next device, so
    the fastest point is mid-gap.  Inverting that gives the widest
    spacing that keeps mid-gap speed at the target,
    ``2 * (target - crossing) / gain``; devices needed is the street
    length over that spacing, rounded up (one device per spacing
    interval, end effects ignored -- junctions and gateways at the
    ends usually help, so this errs on the safe side).

    Three honest outcomes: the street already meets the target (no
    devices, however unfashionable that answer is); the device
    cannot meet the target at any spacing because vehicles cross it
    at or above the target (``feasible: False`` -- pick a stronger
    device or revisit the target, do not just add more of them); or
    a device count with its achieved spacing and predicted mid-gap
    speed.  ``heritage_note`` flags the fabric caution per device
    type: in a historic core the choice of device is a conservation
    decision as well as a speed one, and a hump that calms traffic
    by shaking the buildings has solved the wrong problem (see
    :func:`traffic_vibration_screen`).

    Delay is reported two ways that must not be added together:
    ``device_delay_s_per_vehicle`` (the preset per-device delay
    times the count) and the change in end-to-end travel time
    between the current speed and the predicted speed.  With
    ``daily_vehicles`` the device delay becomes vehicle-hours per
    day -- the number to set against emergency, bus and servicing
    access, which a calming scheme in a lived-in historic district
    must keep working.  ``unit_cost`` prices the device programme.
    """
    length = _positive("street_length_m", street_length_m)
    current = _positive("current_speed_kmh", current_speed_kmh)
    target = _positive("target_speed_kmh", target_speed_kmh)
    preset, crossing = _device(device_type, crossing_speed_kmh)
    gain = _positive("speed_gain_kmh_per_m", speed_gain_kmh_per_m)
    cost = (None if unit_cost is None
            else _nonnegative("unit_cost", unit_cost))
    daily = (None if daily_vehicles is None
             else _nonnegative("daily_vehicles", daily_vehicles))

    base = {
        "street_length_m": length,
        "current_speed_kmh": current,
        "target_speed_kmh": target,
        "device_type": device_type,
        "crossing_speed_kmh": crossing,
        "speed_gain_kmh_per_m": gain,
        "heritage_note": preset["heritage_note"],
        "unit_cost": cost,
        "daily_vehicles": daily,
        "screening_only": True,
    }
    if current <= target:
        return {**base,
                "feasible": True,
                "already_meets_target": True,
                "max_spacing_m": None,
                "devices_needed": 0,
                "achieved_spacing_m": None,
                "predicted_speed_kmh": current,
                "speed_reduction_kmh": 0.0,
                "device_delay_s_per_vehicle": 0.0,
                "travel_time_change_s_per_vehicle": 0.0,
                "daily_delay_vehicle_hours": (
                    0.0 if daily is not None else None),
                "programme_cost": 0.0 if cost is not None else None,
                "rating": "already_meets_target"}
    if target <= crossing:
        return {**base,
                "feasible": False,
                "already_meets_target": False,
                "max_spacing_m": None,
                "devices_needed": None,
                "achieved_spacing_m": None,
                "predicted_speed_kmh": None,
                "speed_reduction_kmh": None,
                "device_delay_s_per_vehicle": None,
                "travel_time_change_s_per_vehicle": None,
                "daily_delay_vehicle_hours": None,
                "programme_cost": None,
                "rating": "device_cannot_meet_target"}
    max_spacing = _max_spacing_for_target(target, crossing, gain)
    devices = _ceil_exact(length / max_spacing)
    achieved = length / devices
    predicted = _mid_gap_speed(achieved, crossing, gain, current)
    delay_s = devices * preset["delay_s_per_vehicle"]
    travel_change_s = (length / 1000.0
                       * (1.0 / predicted - 1.0 / current) * 3600.0)
    return {**base,
            "feasible": True,
            "already_meets_target": False,
            "max_spacing_m": round(max_spacing, 2),
            "devices_needed": devices,
            "achieved_spacing_m": round(achieved, 2),
            "predicted_speed_kmh": round(predicted, 2),
            "speed_reduction_kmh": round(current - predicted, 2),
            "meets_target": bool(predicted <= target + 1e-9),
            "device_delay_s_per_vehicle": round(delay_s, 2),
            "travel_time_change_s_per_vehicle": round(
                travel_change_s, 2),
            "daily_delay_vehicle_hours": (
                round(daily * delay_s / 3600.0, 3)
                if daily is not None else None),
            "programme_cost": (round(devices * cost, 2)
                               if cost is not None else None),
            "rating": "calming_needed"}


def audit_traffic_calming_spacing(street_length_m, device_positions_m,
                                  target_speed_kmh=20.0,
                                  device_type="speed_table",
                                  crossing_speed_kmh=None,
                                  speed_gain_kmh_per_m=0.2,
                                  current_speed_kmh=None):
    """Audit existing calming devices against a target speed.

    The count-based plan cannot see clustering; this can.  Positions
    are distances along the street from one end (any order; they are
    sorted; duplicates and off-street positions raise, since both
    mean the survey and the street length disagree).  Gaps run from
    the street start to the first device, between devices, and from
    the last device to the street end -- the ends are treated as
    slowing points (junctions, gateways), so the same mid-gap speed
    model as :func:`traffic_calming_plan` applies to every gap.
    Five humps bunched by the mosque and none for the last 300 m
    meet the count and fail the street, and the longest gap is where
    the speed -- and the risk to people crossing between parked
    cars in a narrow historic lane -- actually is.

    ``additional_devices_needed`` splits every over-spacing gap into
    sub-gaps within the maximum spacing, and
    ``suggested_new_positions_m`` places them evenly -- a starting
    layout to adjust for driveways, crossings, drainage and historic
    paving, not a setting-out drawing.  ``current_speed_kmh`` caps
    the predicted gap speed at the speed traffic actually reaches.
    A target at or below the device crossing speed raises: no
    spacing of that device can meet it, and an audit that pretended
    otherwise would invent devices forever.
    """
    length = _positive("street_length_m", street_length_m)
    target = _positive("target_speed_kmh", target_speed_kmh)
    preset, crossing = _device(device_type, crossing_speed_kmh)
    gain = _positive("speed_gain_kmh_per_m", speed_gain_kmh_per_m)
    current = (None if current_speed_kmh is None
               else _positive("current_speed_kmh", current_speed_kmh))
    _require(target > crossing,
             "target_speed_kmh must exceed the device crossing speed "
             f"({crossing} km/h for {device_type}); no spacing of "
             "this device can meet it")
    _require(isinstance(device_positions_m, (list, tuple)),
             "device_positions_m must be a list or tuple of positions")
    positions = sorted(
        _nonnegative("device_positions_m entry", p)
        for p in device_positions_m)
    _require(all(p <= length for p in positions),
             "device_positions_m entries must be <= street_length_m")
    _require(len(set(positions)) == len(positions),
             "device_positions_m entries must not repeat")

    max_spacing = _max_spacing_for_target(target, crossing, gain)
    bounds = [0.0] + positions + [length]
    gaps = [bounds[i + 1] - bounds[i] for i in range(len(bounds) - 1)]
    over = [g for g in gaps if g > max_spacing + 1e-9]
    suggested = []
    for i, gap in enumerate(gaps):
        if gap > max_spacing + 1e-9:
            extra = _ceil_exact(gap / max_spacing) - 1
            for k in range(1, extra + 1):
                suggested.append(round(
                    bounds[i] + gap * k / (extra + 1), 2))
    longest = max(gaps)
    predicted_longest = _mid_gap_speed(longest, crossing, gain,
                                       current)
    rating = ("meets_target" if not over else
              "minor_gaps" if longest <= 1.5 * max_spacing else
              "major_gaps")
    return {
        "street_length_m": length,
        "devices_surveyed": len(positions),
        "device_type": device_type,
        "target_speed_kmh": target,
        "crossing_speed_kmh": crossing,
        "heritage_note": preset["heritage_note"],
        "max_spacing_m": round(max_spacing, 2),
        "gaps_m": [round(g, 2) for g in gaps],
        "longest_gap_m": round(longest, 2),
        "mean_gap_m": round(length / len(gaps), 2),
        "gaps_over_max_spacing": len(over),
        "share_of_street_in_over_spacing_gaps": round(
            sum(over) / length, 4),
        "predicted_speed_in_longest_gap_kmh": round(
            predicted_longest, 2),
        "additional_devices_needed": len(suggested),
        "suggested_new_positions_m": suggested,
        "rating": rating,
        "screening_only": True,
    }


# ---------------------------------------------------------------- vibration
def _vibration_inputs(building_type, vehicle_type, surface_type,
                      threshold_mm_s):
    _require(isinstance(building_type, str)
             and building_type in BUILDING_VIBRATION_SCREEN_MM_S,
             f"building_type must be one of "
             f"{tuple(BUILDING_VIBRATION_SCREEN_MM_S)}")
    _require(isinstance(vehicle_type, str)
             and vehicle_type in VEHICLE_VIBRATION_FACTOR,
             f"vehicle_type must be one of "
             f"{tuple(VEHICLE_VIBRATION_FACTOR)}")
    _require(isinstance(surface_type, str)
             and surface_type in SURFACE_VIBRATION_FACTOR,
             f"surface_type must be one of "
             f"{tuple(SURFACE_VIBRATION_FACTOR)}")
    threshold = (BUILDING_VIBRATION_SCREEN_MM_S[building_type]
                 if threshold_mm_s is None
                 else _positive("threshold_mm_s", threshold_mm_s))
    return threshold


def _ppv(distance_m, speed_kmh, vehicle_factor, surface_factor,
         reference_ppv, reference_distance_m, reference_speed_kmh,
         attenuation_exponent, speed_exponent):
    return (reference_ppv
            * (reference_distance_m / distance_m)
            ** attenuation_exponent
            * (speed_kmh / reference_speed_kmh) ** speed_exponent
            * vehicle_factor * surface_factor)


def traffic_vibration_screen(distance_m, speed_kmh,
                             building_type="historic_masonry",
                             vehicle_type="heavy_truck",
                             surface_type="smooth_asphalt",
                             threshold_mm_s=None,
                             reference_ppv_mm_s=2.0,
                             reference_distance_m=10.0,
                             reference_speed_kmh=40.0,
                             attenuation_exponent=1.2,
                             speed_exponent=1.0,
                             heavy_passes_per_day=None):
    """Screen traffic vibration at a heritage building line.

    The stated model is a transparent power law, not a measurement:
    peak particle velocity (PPV) at the building is a reference PPV
    (default 2 mm/s for a heavy truck at 10 m and 40 km/h on smooth
    asphalt -- a placeholder to replace with monitored values)
    scaled by distance attenuation
    ``(reference_distance / distance) ** attenuation_exponent``
    (default exponent 1.2), by speed
    ``(speed / reference_speed) ** speed_exponent`` (default 1.0),
    and by the stated vehicle and surface factors in
    :data:`VEHICLE_VIBRATION_FACTOR` and
    :data:`SURFACE_VIBRATION_FACTOR`.  ``distance_m`` is from the
    traffic lane (the wheel path of the governing vehicle, not the
    street centreline) to the building fabric.  The screen uses the
    governing vehicle, not the average one: one heavy truck on a
    pothole outweighs a hundred cars on smooth asphalt, and an
    average would hide exactly the event that matters.

    The result is banded against the stated screening threshold for
    the building type (fragile earthen 1.5 mm/s, historic masonry
    3.0, robust modern 5.0 -- placeholders, not damage limits; pass
    ``threshold_mm_s`` for the governing requirement).  Bands:
    ``low`` below half the threshold, ``watch`` below it,
    ``exceeds_screen`` up to twice it, ``well_above_screen`` beyond.
    Exceeding a screen is a trigger to monitor and to look at speed,
    surface and routing -- not a finding that damage is occurring.

    With ``heavy_passes_per_day`` the screen also reports how many
    governing-vehicle passes a day exceed the threshold (all of
    them, in this single-vehicle model, or none) and a crude dose
    index, passes times PPV squared, for comparing options only.
    Two sensitivities are always reported -- PPV at half the speed
    and at double the distance -- because they are the two levers a
    traffic scheme actually has, and their relative size is usually
    the decision.
    """
    distance = _positive("distance_m", distance_m)
    speed = _positive("speed_kmh", speed_kmh)
    threshold = _vibration_inputs(building_type, vehicle_type,
                                  surface_type, threshold_mm_s)
    reference_ppv = _positive("reference_ppv_mm_s", reference_ppv_mm_s)
    reference_distance = _positive("reference_distance_m",
                                   reference_distance_m)
    reference_speed = _positive("reference_speed_kmh",
                                reference_speed_kmh)
    attenuation = _positive("attenuation_exponent",
                            attenuation_exponent)
    speed_exp = _positive("speed_exponent", speed_exponent)
    passes = (None if heavy_passes_per_day is None
              else _nonnegative("heavy_passes_per_day",
                                heavy_passes_per_day))
    vehicle_factor = VEHICLE_VIBRATION_FACTOR[vehicle_type]
    surface_factor = SURFACE_VIBRATION_FACTOR[surface_type]

    ppv = _ppv(distance, speed, vehicle_factor, surface_factor,
               reference_ppv, reference_distance, reference_speed,
               attenuation, speed_exp)
    ratio = ppv / threshold
    rating = ("low" if ratio < 0.5 else
              "watch" if ratio < 1.0 else
              "exceeds_screen" if ratio < 2.0 else
              "well_above_screen")
    return {
        "distance_m": distance,
        "speed_kmh": speed,
        "building_type": building_type,
        "vehicle_type": vehicle_type,
        "surface_type": surface_type,
        "vehicle_factor": vehicle_factor,
        "surface_factor": surface_factor,
        "threshold_mm_s": threshold,
        "ppv_mm_s": round(ppv, 3),
        "ppv_to_threshold_ratio": round(ratio, 4),
        "margin_mm_s": round(threshold - ppv, 3),
        "exceeds_threshold": bool(ppv > threshold),
        "rating": rating,
        "ppv_at_half_speed_mm_s": round(_ppv(
            distance, speed / 2.0, vehicle_factor, surface_factor,
            reference_ppv, reference_distance, reference_speed,
            attenuation, speed_exp), 3),
        "ppv_at_double_distance_mm_s": round(_ppv(
            distance * 2.0, speed, vehicle_factor, surface_factor,
            reference_ppv, reference_distance, reference_speed,
            attenuation, speed_exp), 3),
        "heavy_passes_per_day": passes,
        "exceedance_passes_per_day": (
            None if passes is None
            else passes if ppv > threshold else 0.0),
        "daily_dose_index": (None if passes is None
                             else round(passes * ppv ** 2, 2)),
        "screening_only": True,
    }


def vibration_setback_needed(speed_kmh,
                             building_type="historic_masonry",
                             vehicle_type="heavy_truck",
                             surface_type="smooth_asphalt",
                             threshold_mm_s=None,
                             current_distance_m=None,
                             max_available_setback_m=None,
                             reference_ppv_mm_s=2.0,
                             reference_distance_m=10.0,
                             reference_speed_kmh=40.0,
                             attenuation_exponent=1.2,
                             speed_exponent=1.0):
    """Inverse vibration screen: setback, speed or surface that fits.

    Solves the :func:`traffic_vibration_screen` power law three
    ways, because a historic street usually cannot move its
    buildings and the honest answer is which lever is left:

    * ``setback_needed_m`` -- distance from lane to fabric at which
      PPV just meets the threshold at the stated speed (rounded up,
      so feeding it back into the screen passes);
    * with ``current_distance_m``, ``max_speed_at_current_distance``
      -- the speed limit that meets the threshold where the building
      actually is (rounded down, so feeding it back passes), and
      ``max_surface_factor_at_current`` -- how good the surface must
      be (compare :data:`SURFACE_VIBRATION_FACTOR`: below 1.0 means
      even smooth asphalt is not enough and speed, vehicle mix or
      routing must change);
    * with ``max_available_setback_m`` (the widest the street can
      offer), whether setback alone can solve it.  In a narrow
      historic lane it usually cannot, and the rating says so
      instead of recommending a setback through the opposite
      building.

    All coefficients are the stated placeholders of the screen;
    calibrate with monitoring before acting on any of the three.
    """
    speed = _positive("speed_kmh", speed_kmh)
    threshold = _vibration_inputs(building_type, vehicle_type,
                                  surface_type, threshold_mm_s)
    current = (None if current_distance_m is None
               else _positive("current_distance_m", current_distance_m))
    available = (None if max_available_setback_m is None
                 else _positive("max_available_setback_m",
                                max_available_setback_m))
    reference_ppv = _positive("reference_ppv_mm_s", reference_ppv_mm_s)
    reference_distance = _positive("reference_distance_m",
                                   reference_distance_m)
    reference_speed = _positive("reference_speed_kmh",
                                reference_speed_kmh)
    attenuation = _positive("attenuation_exponent",
                            attenuation_exponent)
    speed_exp = _positive("speed_exponent", speed_exponent)
    vehicle_factor = VEHICLE_VIBRATION_FACTOR[vehicle_type]
    surface_factor = SURFACE_VIBRATION_FACTOR[surface_type]

    # PPV at the reference distance, at the stated speed/vehicle/
    # surface; setback then follows from the attenuation law.
    ppv_at_reference = (reference_ppv
                        * (speed / reference_speed) ** speed_exp
                        * vehicle_factor * surface_factor)
    setback_exact = (reference_distance
                     * (ppv_at_reference / threshold)
                     ** (1.0 / attenuation))
    setback_needed = _ceil_to(setback_exact, 2)

    if current is None:
        ppv_current = max_speed = max_surface = None
        additional = None
    else:
        ppv_current = _ppv(current, speed, vehicle_factor,
                           surface_factor, reference_ppv,
                           reference_distance, reference_speed,
                           attenuation, speed_exp)
        # PPV with the speed term removed, then solve for speed.
        ppv_without_speed = (reference_ppv
                             * (reference_distance / current)
                             ** attenuation
                             * vehicle_factor * surface_factor)
        max_speed_exact = (reference_speed
                           * (threshold / ppv_without_speed)
                           ** (1.0 / speed_exp))
        max_speed = _floor_to(max_speed_exact, 1)
        ppv_without_surface = ppv_current / surface_factor
        max_surface = threshold / ppv_without_surface
        additional = max(0.0, setback_needed - current)
    setback_suffices = (None if available is None
                        else bool(setback_needed <= available + 1e-9))
    if current is not None and ppv_current <= threshold:
        rating = "already_within_screen"
    elif setback_suffices is False:
        rating = "setback_not_available_change_speed_surface_or_route"
    elif available is not None:
        rating = "setback_alone_suffices"
    else:
        rating = "setback_calculated"
    return {
        "speed_kmh": speed,
        "building_type": building_type,
        "vehicle_type": vehicle_type,
        "surface_type": surface_type,
        "threshold_mm_s": threshold,
        "setback_needed_m": setback_needed,
        "current_distance_m": current,
        "ppv_at_current_distance_mm_s": (
            round(ppv_current, 3) if ppv_current is not None
            else None),
        "additional_setback_needed_m": (
            round(additional, 2) if additional is not None else None),
        "max_speed_at_current_distance_kmh": max_speed,
        "max_surface_factor_at_current": (
            round(max_surface, 3) if max_surface is not None
            else None),
        "surface_alone_can_fix": (
            None if max_surface is None
            else bool(max_surface >= 1.0)),
        "max_available_setback_m": available,
        "setback_alone_suffices": setback_suffices,
        "rating": rating,
        "screening_only": True,
    }


# ------------------------------------------------------------- coach drop-off
def coach_dropoff_capacity(bays, dwell_min, buffer_min=2.0,
                           visitors_per_coach=45,
                           occupancy_share=0.85,
                           operating_hours=None,
                           peak_coach_arrivals_per_h=None):
    """Visitor throughput of a coach drop-off with a stated dwell.

    A bay turns over every ``dwell_min + buffer_min`` minutes
    (dwell is doors-open to doors-closed for a full group boarding
    or alighting, buffer is manoeuvring in and out -- both stated
    assumptions to time on site; a coach that waits for stragglers
    is dwell, not bad luck, and belongs in the number).  Capacity
    is bays times turnovers per hour, in coaches and in visitors
    (``visitors_per_coach * occupancy_share`` each).  With
    ``operating_hours`` it becomes a daily visitor capacity -- a
    steady-state screen that assumes bays stay busy all day, which
    flatters a site whose coaches all arrive in one morning platoon;
    that platoon is what ``peak_coach_arrivals_per_h`` tests, as
    utilisation of the hourly capacity, banded comfortable
    (<= 0.7), busy (<= 0.85), saturated (<= 1.0) and over capacity.
    Coach arrivals are platooned, not Poisson-smooth, so a bay
    plan at 95 % average utilisation queues on the street -- in a
    historic core, across the junction the scheme was meant to
    protect.  ``max_dwell_min_for_peak`` inverts the test: the
    longest dwell the stated bays can afford at the peak arrival
    rate, which is the number to write into the operator agreement.
    """
    bay_count = _whole("bays", bays, minimum=1)
    dwell = _positive("dwell_min", dwell_min)
    buffer_time = _nonnegative("buffer_min", buffer_min)
    per_coach = _whole("visitors_per_coach", visitors_per_coach,
                       minimum=1)
    occupancy = _share("occupancy_share", occupancy_share,
                       allow_zero=False)
    hours = (None if operating_hours is None
             else _positive("operating_hours", operating_hours))
    _require(hours is None or hours <= 24.0,
             "operating_hours must be <= 24")
    peak = (None if peak_coach_arrivals_per_h is None
            else _nonnegative("peak_coach_arrivals_per_h",
                              peak_coach_arrivals_per_h))

    cycle = dwell + buffer_time
    coaches_per_h = bay_count * 60.0 / cycle
    visitors_per_coach_actual = per_coach * occupancy
    visitors_per_h = coaches_per_h * visitors_per_coach_actual
    utilisation = (None if peak is None else peak / coaches_per_h)
    if peak is None:
        rating = "peak_not_stated"
    elif utilisation <= 0.7:
        rating = "comfortable"
    elif utilisation <= 0.85:
        rating = "busy"
    elif utilisation <= 1.0:
        rating = "saturated"
    else:
        rating = "over_capacity"
    max_dwell = (None if not peak else
                 bay_count * 60.0 / peak - buffer_time)
    return {
        "bays": bay_count,
        "dwell_min": dwell,
        "buffer_min": buffer_time,
        "cycle_min": round(cycle, 2),
        "coaches_per_h": round(coaches_per_h, 3),
        "visitors_per_coach": per_coach,
        "occupancy_share": occupancy,
        "visitors_per_coach_actual": round(visitors_per_coach_actual,
                                           2),
        "visitors_per_h": round(visitors_per_h, 2),
        "operating_hours": hours,
        "coaches_per_day_capacity": (
            round(coaches_per_h * hours, 2)
            if hours is not None else None),
        "visitors_per_day_capacity": (
            round(visitors_per_h * hours, 2)
            if hours is not None else None),
        "peak_coach_arrivals_per_h": peak,
        "peak_utilization": (round(utilisation, 4)
                             if utilisation is not None else None),
        "fits_peak": (None if peak is None
                      else bool(peak <= coaches_per_h + 1e-9)),
        "max_dwell_min_for_peak": (round(max_dwell, 2)
                                   if max_dwell is not None
                                   else None),
        "rating": rating,
        "screening_only": True,
    }


def coach_bays_needed(peak_coach_arrivals_per_h, dwell_min,
                      buffer_min=2.0, target_utilization=0.85,
                      coach_length_m=12.0, gap_between_coaches_m=3.0,
                      existing_bays=0, existing_curb_length_m=None,
                      visitors_per_coach=45, occupancy_share=0.85):
    """Inverse coach screen: bays and kerb length a peak requires.

    Bays needed is the peak arrival rate times the bay cycle
    (``dwell_min + buffer_min``) over 60, divided by
    ``target_utilization`` (default 0.85, stated assumption: bays
    planned at 100 % utilisation queue whenever two coaches arrive
    together, which is how coaches arrive), rounded up.  Kerb
    length is bays times coach length plus the gaps between them
    (defaults 12 m coach, 3 m gap -- state the actual fleet).
    ``existing_bays`` and ``existing_curb_length_m`` turn the answer
    into shortfalls against the drop-off that exists.  Feeding
    ``bays_needed`` back into :func:`coach_dropoff_capacity` serves
    the peak at or below the target utilisation (checked in the
    tests); one bay fewer does not, unless the peak is zero, which
    needs no bays and no kerb -- a site with no coach peak should
    not build a coach layby on spec.
    """
    peak = _nonnegative("peak_coach_arrivals_per_h",
                        peak_coach_arrivals_per_h)
    dwell = _positive("dwell_min", dwell_min)
    buffer_time = _nonnegative("buffer_min", buffer_min)
    target_util = _share("target_utilization", target_utilization,
                         allow_zero=False)
    coach_length = _positive("coach_length_m", coach_length_m)
    gap = _nonnegative("gap_between_coaches_m",
                       gap_between_coaches_m)
    existing = _whole("existing_bays", existing_bays)
    existing_curb = (None if existing_curb_length_m is None
                     else _nonnegative("existing_curb_length_m",
                                       existing_curb_length_m))
    per_coach = _whole("visitors_per_coach", visitors_per_coach,
                       minimum=1)
    occupancy = _share("occupancy_share", occupancy_share,
                       allow_zero=False)

    cycle = dwell + buffer_time
    bays_exact = peak * cycle / 60.0 / target_util
    bays = _ceil_exact(bays_exact)
    curb_needed = (bays * coach_length + (bays - 1) * gap
                   if bays else 0.0)
    capacity = bays * 60.0 / cycle if bays else 0.0
    return {
        "peak_coach_arrivals_per_h": peak,
        "dwell_min": dwell,
        "buffer_min": buffer_time,
        "cycle_min": round(cycle, 2),
        "target_utilization": target_util,
        "bays_exact": round(bays_exact, 3),
        "bays_needed": bays,
        "coach_length_m": coach_length,
        "gap_between_coaches_m": gap,
        "curb_length_needed_m": round(curb_needed, 2),
        "existing_bays": existing,
        "bay_shortfall": max(0, bays - existing),
        "bay_surplus": max(0, existing - bays),
        "existing_curb_length_m": existing_curb,
        "curb_shortfall_m": (
            None if existing_curb is None
            else round(max(0.0, curb_needed - existing_curb), 2)),
        "achieved_capacity_coaches_per_h": round(capacity, 3),
        "achieved_utilization": (round(peak / capacity, 4)
                                 if capacity else None),
        "peak_visitors_per_h": round(peak * per_coach * occupancy, 2),
        "screening_only": True,
    }


def coach_dropoff_curb_layout(curb_length_m, coach_length_m=12.0,
                              gap_between_coaches_m=3.0,
                              reserved_length_m=0.0,
                              visitors_per_coach=45,
                              waiting_share=1.0,
                              area_per_waiting_person_m2=1.0,
                              min_clear_width_m=1.8,
                              existing_footway_width_m=None,
                              shaded_share_of_waiting_area=None):
    """Bays that fit a kerb, and the waiting space behind them.

    Bays are whole coaches: usable kerb (``curb_length_m`` minus
    ``reserved_length_m`` for crossings, junctions and access
    points, which in a historic core are exactly where a coach must
    not stand) fits ``floor((usable + gap) / (coach + gap))`` bays;
    the leftover kerb is reported, because 11 m of leftover is a
    temptation to squeeze in a minibus that blocks the crossing.

    The waiting calculation is the heritage-and-heat part: a coach
    group waits together, so ``waiting_people`` is bays times
    visitors per coach times ``waiting_share`` (default 1.0 -- the
    whole group, stated assumption), needing
    ``area_per_waiting_person_m2`` each (default 1.0 m2, standing
    with bags).  Spread along the usable kerb that is a waiting
    depth, and the footway must hold that depth *plus* a clear
    walking width (``min_clear_width_m``, default 1.8 m screening
    value) for everyone not in the group -- residents included.
    ``existing_footway_width_m`` tests the real footway against
    that.  ``shaded_share_of_waiting_area`` reports how many waiting
    people would be unshaded at the governing hour: in Saudi summer
    an unshaded coach queue is not a minor discomfort, it is the
    design failing, and shade structures in a historic core are a
    conservation conversation to have early, not after opening.
    """
    curb = _positive("curb_length_m", curb_length_m)
    coach_length = _positive("coach_length_m", coach_length_m)
    gap = _nonnegative("gap_between_coaches_m",
                       gap_between_coaches_m)
    reserved = _nonnegative("reserved_length_m", reserved_length_m)
    _require(reserved < curb,
             "reserved_length_m must be < curb_length_m")
    per_coach = _whole("visitors_per_coach", visitors_per_coach,
                       minimum=1)
    waiting_share = _share("waiting_share", waiting_share)
    area_per_person = _positive("area_per_waiting_person_m2",
                                area_per_waiting_person_m2)
    min_clear = _positive("min_clear_width_m", min_clear_width_m)
    existing_width = (None if existing_footway_width_m is None
                      else _positive("existing_footway_width_m",
                                     existing_footway_width_m))
    shaded_share = (None if shaded_share_of_waiting_area is None
                    else _share("shaded_share_of_waiting_area",
                                shaded_share_of_waiting_area))

    usable = curb - reserved
    bays = (_floor_exact((usable + gap) / (coach_length + gap))
            if usable >= coach_length else 0)
    curb_used = (bays * coach_length + (bays - 1) * gap
                 if bays else 0.0)
    waiting_people = bays * per_coach * waiting_share
    waiting_area = waiting_people * area_per_person
    waiting_depth = waiting_area / usable if usable else 0.0
    footway_needed = min_clear + waiting_depth
    rating = ("no_bay_fits" if bays == 0 else
              "layout_viable_footway_unknown"
              if existing_width is None else
              "viable" if existing_width >= footway_needed - 1e-9
              else "footway_too_narrow_for_waiting_group")
    return {
        "curb_length_m": curb,
        "reserved_length_m": reserved,
        "usable_curb_length_m": round(usable, 2),
        "coach_length_m": coach_length,
        "gap_between_coaches_m": gap,
        "bays_that_fit": bays,
        "curb_used_m": round(curb_used, 2),
        "curb_leftover_m": round(usable - curb_used, 2),
        "visitors_per_coach": per_coach,
        "waiting_people": round(waiting_people, 2),
        "waiting_area_needed_m2": round(waiting_area, 2),
        "waiting_depth_m": round(waiting_depth, 3),
        "min_clear_width_m": min_clear,
        "footway_width_needed_m": round(footway_needed, 3),
        "existing_footway_width_m": existing_width,
        "footway_shortfall_m": (
            None if existing_width is None
            else round(max(0.0, footway_needed - existing_width), 3)),
        "footway_is_enough": (
            None if existing_width is None
            else bool(existing_width >= footway_needed - 1e-9)),
        "shaded_share_of_waiting_area": shaded_share,
        "waiting_people_unshaded": (
            None if shaded_share is None
            else round(waiting_people * (1.0 - shaded_share), 2)),
        "rating": rating,
        "screening_only": True,
    }


# -------------------------------------------------------- pedestrianisation
def pedestrianisation_benefit(street_length_m, street_width_m,
                              current_traffic_veh_per_h,
                              current_pedestrians_per_h,
                              access_traffic_share=0.05,
                              evaporation_share=0.2,
                              diversion_spare_capacity_veh_per_h=None,
                              diversion_extra_km_per_vehicle=0.5,
                              evaporated_trip_km=None,
                              pedestrian_uplift_share=0.3,
                              access_lane_width_m=3.5,
                              operating_hours_per_day=12.0,
                              days_per_year=365,
                              pedestrian_dwell_min=45.0,
                              emission_kg_co2_per_veh_km=0.2,
                              value_per_additional_visit=None,
                              annual_operating_cost=None,
                              crashes_per_year=None,
                              crash_reduction_share=0.3,
                              value_per_crash_avoided=None):
    """Screen pedestrianising a historic street: traffic, area, visits.

    Traffic first, honestly.  ``access_traffic_share`` of current
    traffic stays (residents, servicing, emergency, disabled access
    -- default 0.05, stated assumption; a scheme that assumes zero
    access traffic in a lived-in district is fiction).  The rest is
    displaced: an ``evaporation_share`` (default 0.2 -- trips
    retimed, combined, walked, or not made) never reaches the
    diversion, the remainder reroutes and is tested against
    ``diversion_spare_capacity_veh_per_h``.
    ``break_even_evaporation_share`` inverts that test, because the
    assumed evaporation is always the argued-about number.

    Vehicle-kilometres are netted, not cherry-picked: evaporated
    trips save ``evaporated_trip_km`` each (default: just the street
    length -- state the average avoided trip length if it is known,
    since an evaporated trip usually saves more than one street),
    rerouted trips add ``diversion_extra_km_per_vehicle`` each, and
    the net can be
    positive -- a pedestrianisation that lengthens every remaining
    trip can raise emissions while improving the street, and the
    screen says so.  CO2 follows from the stated emission factor
    (default 0.2 kg/veh-km placeholder).  Noise on the street itself
    is ``10 * log10(access_traffic_share)`` dB -- the access traffic
    is what remains to be heard.

    Area reclaimed is length times width minus the access lane that
    stays (default 3.5 m).  Pedestrians grow by
    ``pedestrian_uplift_share`` (default 0.3, stated assumption --
    the single most sensitive number in the screen, to replace with
    counts from a comparable scheme or a trial closure); additional
    visits annualise over the operating hours and days, so a
    evenings-only or weekend-only closure is screened as itself,
    not as a permanent one.  People present at once is the new
    pedestrian flow times ``pedestrian_dwell_min``, giving reclaimed
    area per person present -- the spaciousness the scheme is for.

    Money only if stated: with ``value_per_additional_visit`` and
    ``annual_operating_cost`` the screen reports annual benefit,
    net benefit and benefit-cost ratio; crash savings enter only
    with ``crashes_per_year`` and ``value_per_crash_avoided``.
    Nothing monetary is invented when the inputs are absent.
    """
    length = _positive("street_length_m", street_length_m)
    width = _positive("street_width_m", street_width_m)
    traffic = _nonnegative("current_traffic_veh_per_h",
                           current_traffic_veh_per_h)
    pedestrians = _nonnegative("current_pedestrians_per_h",
                               current_pedestrians_per_h)
    access_share = _share("access_traffic_share", access_traffic_share)
    evaporation = _share("evaporation_share", evaporation_share)
    spare = (None if diversion_spare_capacity_veh_per_h is None
             else _nonnegative("diversion_spare_capacity_veh_per_h",
                               diversion_spare_capacity_veh_per_h))
    extra_km = _nonnegative("diversion_extra_km_per_vehicle",
                            diversion_extra_km_per_vehicle)
    evaporated_trip = (None if evaporated_trip_km is None
                       else _nonnegative("evaporated_trip_km",
                                         evaporated_trip_km))
    uplift = _share("pedestrian_uplift_share", pedestrian_uplift_share)
    access_lane = _nonnegative("access_lane_width_m",
                               access_lane_width_m)
    _require(access_lane <= width,
             "access_lane_width_m cannot exceed street_width_m")
    hours = _positive("operating_hours_per_day",
                      operating_hours_per_day)
    _require(hours <= 24.0, "operating_hours_per_day must be <= 24")
    days = _whole("days_per_year", days_per_year, minimum=1)
    _require(days <= 366, "days_per_year must be <= 366")
    dwell = _positive("pedestrian_dwell_min", pedestrian_dwell_min)
    emission = _nonnegative("emission_kg_co2_per_veh_km",
                            emission_kg_co2_per_veh_km)
    value_visit = (None if value_per_additional_visit is None
                   else _nonnegative("value_per_additional_visit",
                                     value_per_additional_visit))
    annual_cost = (None if annual_operating_cost is None
                   else _nonnegative("annual_operating_cost",
                                     annual_operating_cost))
    crashes = (None if crashes_per_year is None
               else _nonnegative("crashes_per_year", crashes_per_year))
    crash_reduction = _share("crash_reduction_share",
                             crash_reduction_share)
    value_crash = (None if value_per_crash_avoided is None
                   else _nonnegative("value_per_crash_avoided",
                                     value_per_crash_avoided))
    _require(value_crash is None or crashes is not None,
             "value_per_crash_avoided needs crashes_per_year")

    access_traffic = traffic * access_share
    displaced = traffic - access_traffic
    evaporated = displaced * evaporation
    rerouted = displaced - evaporated
    fits = None if spare is None else bool(rerouted <= spare + 1e-9)
    break_even_evaporation = (
        None if spare is None else
        0.0 if displaced == 0 else
        max(0.0, 1.0 - spare / displaced))
    length_km = length / 1000.0
    trip_km = length_km if evaporated_trip is None else evaporated_trip
    net_veh_km_per_h = (-evaporated * trip_km
                        + rerouted * extra_km)
    annual_factor = hours * days
    net_veh_km_year = net_veh_km_per_h * annual_factor
    co2_saved_tonnes = -net_veh_km_year * emission / 1000.0
    noise_change_db = (10.0 * math.log10(access_share)
                       if access_share > 0 else None)
    area_reclaimed = length * (width - access_lane)
    new_pedestrians = pedestrians * (1.0 + uplift)
    additional_per_h = new_pedestrians - pedestrians
    additional_visits_year = additional_per_h * annual_factor
    people_present = new_pedestrians * dwell / 60.0
    crashes_avoided = (None if crashes is None
                       else crashes * crash_reduction)
    visit_benefit = (None if value_visit is None
                     else additional_visits_year * value_visit)
    crash_benefit = (None if crashes_avoided is None
                     or value_crash is None
                     else crashes_avoided * value_crash)
    if visit_benefit is None and crash_benefit is None:
        annual_benefit = None
    else:
        annual_benefit = (visit_benefit or 0.0) + (crash_benefit or 0.0)
    net_benefit = (None if annual_benefit is None or annual_cost is None
                   else annual_benefit - annual_cost)
    bcr = (None if annual_benefit is None or not annual_cost
           else annual_benefit / annual_cost)

    if fits is False:
        rating = "diversion_over_capacity"
    elif net_veh_km_per_h > 0:
        rating = "street_benefit_but_net_veh_km_increases"
    elif spare is None:
        rating = "benefit_screened_diversion_unknown"
    else:
        rating = "viable_on_screen"
    return {
        "street_length_m": length,
        "street_width_m": width,
        "street_area_m2": round(length * width, 2),
        "access_lane_width_m": access_lane,
        "area_reclaimed_m2": round(area_reclaimed, 2),
        "area_reclaimed_share": round(area_reclaimed
                                      / (length * width), 4),
        "current_traffic_veh_per_h": traffic,
        "access_traffic_share": access_share,
        "access_traffic_veh_per_h": round(access_traffic, 2),
        "displaced_veh_per_h": round(displaced, 2),
        "evaporation_share": evaporation,
        "evaporated_veh_per_h": round(evaporated, 2),
        "rerouted_veh_per_h": round(rerouted, 2),
        "diversion_spare_capacity_veh_per_h": spare,
        "diversion_utilization": (
            round(rerouted / spare, 4) if spare else None),
        "fits_diversion": fits,
        # Rounded up, so feeding it back really fits the diversion.
        "break_even_evaporation_share": (
            _ceil_to(break_even_evaporation, 4)
            if break_even_evaporation is not None else None),
        "evaporated_trip_km": round(trip_km, 3),
        "diversion_extra_km_per_vehicle": extra_km,
        "net_veh_km_change_per_h": round(net_veh_km_per_h, 3),
        "net_veh_km_change_per_year": round(net_veh_km_year, 2),
        "co2_saved_tonnes_per_year": round(co2_saved_tonnes, 3),
        "noise_change_db_on_street": (
            round(noise_change_db, 2)
            if noise_change_db is not None else None),
        "current_pedestrians_per_h": pedestrians,
        "pedestrian_uplift_share": uplift,
        "new_pedestrians_per_h": round(new_pedestrians, 2),
        "additional_pedestrians_per_h": round(additional_per_h, 2),
        "operating_hours_per_day": hours,
        "days_per_year": days,
        "additional_visits_per_year": round(additional_visits_year, 2),
        "people_present_at_once": round(people_present, 2),
        "reclaimed_area_per_person_present_m2": (
            round(area_reclaimed / people_present, 2)
            if people_present else None),
        "crashes_avoided_per_year": (
            round(crashes_avoided, 3)
            if crashes_avoided is not None else None),
        "annual_benefit": (round(annual_benefit, 2)
                           if annual_benefit is not None else None),
        "annual_operating_cost": annual_cost,
        "net_annual_benefit": (round(net_benefit, 2)
                               if net_benefit is not None else None),
        "benefit_cost_ratio": (round(bcr, 3) if bcr is not None
                               else None),
        "rating": rating,
        "screening_only": True,
    }


def pedestrianisation_break_even(annual_cost, value_per_additional_visit,
                                 current_pedestrians_per_h,
                                 operating_hours_per_day=12.0,
                                 days_per_year=365,
                                 other_annual_benefit=0.0,
                                 max_plausible_uplift_share=None):
    """Inverse pedestrianisation screen: uplift the scheme must earn.

    Required additional visits a year is the annual cost not already
    covered by ``other_annual_benefit`` (crash savings, rent, a
    grant -- stated, not assumed), divided by the value per
    additional visit.  Required uplift is that visit count over the
    current annual pedestrian flow in the operating hours, so an
    evenings-only closure must earn its cost from evenings-only
    uplift.  Three honest outcomes: already covered by other
    benefits (required uplift zero -- the pedestrian case is then
    about place, not payback, and should be argued as such); a
    required uplift to judge against evidence from comparable
    schemes or a trial, with ``max_plausible_uplift_share`` turning
    that judgement into a feasibility flag; or, with no current
    pedestrians, no uplift percentage exists -- a street nobody
    walks on needs an absolute visitor target, reported as
    additional pedestrians per hour, not a percentage of nothing.
    Feeding ``required_uplift_share`` into
    :func:`pedestrianisation_benefit` at the same hours and days
    recovers at least the required visits (checked in the tests).
    """
    cost = _nonnegative("annual_cost", annual_cost)
    value = _positive("value_per_additional_visit",
                      value_per_additional_visit)
    pedestrians = _nonnegative("current_pedestrians_per_h",
                               current_pedestrians_per_h)
    hours = _positive("operating_hours_per_day",
                      operating_hours_per_day)
    _require(hours <= 24.0, "operating_hours_per_day must be <= 24")
    days = _whole("days_per_year", days_per_year, minimum=1)
    _require(days <= 366, "days_per_year must be <= 366")
    other = _nonnegative("other_annual_benefit", other_annual_benefit)
    max_uplift = (None if max_plausible_uplift_share is None
                  else _nonnegative("max_plausible_uplift_share",
                                    max_plausible_uplift_share))

    uncovered = max(0.0, cost - other)
    required_visits = uncovered / value
    annual_factor = hours * days
    current_visits_year = pedestrians * annual_factor
    required_uplift = (required_visits / current_visits_year
                       if current_visits_year else None)
    feasible = (None if max_uplift is None or required_uplift is None
                else bool(required_uplift <= max_uplift + 1e-9))
    if uncovered == 0:
        rating = "already_covered_by_other_benefits"
    elif required_uplift is None:
        rating = "no_current_pedestrians_absolute_target_needed"
    elif feasible is False:
        rating = "required_uplift_above_plausible"
    elif feasible:
        rating = "required_uplift_within_plausible"
    else:
        rating = "required_uplift_calculated"
    return {
        "annual_cost": cost,
        "other_annual_benefit": other,
        "uncovered_cost": round(uncovered, 2),
        "value_per_additional_visit": value,
        "required_additional_visits_per_year": _ceil_to(
            required_visits, 2),
        "current_pedestrians_per_h": pedestrians,
        "operating_hours_per_day": hours,
        "days_per_year": days,
        "current_visits_per_year": round(current_visits_year, 2),
        # Rounded up, so feeding it back really earns the cost.
        "required_uplift_share": (_ceil_to(required_uplift, 4)
                                  if required_uplift is not None
                                  else None),
        "required_additional_pedestrians_per_h": round(
            required_visits / annual_factor, 3),
        "max_plausible_uplift_share": max_uplift,
        "feasible": feasible,
        "rating": rating,
        "screening_only": True,
    }
