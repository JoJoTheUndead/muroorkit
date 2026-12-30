"""Saudi city transport scenarios -- parameterised templates, NOT data.

Preliminary / educational screening models in the spirit of the rest
of MuroorKit.  This module contains **no claimed real statistics**:
every number attached to Riyadh, Jeddah, Dammam, Makkah or Madinah
below is a labelled *assumed input* in a scenario template, chosen
as a round number so the arithmetic is easy to audit.  In
particular:

* Daily demand defaults to a normalised 1,000,000 person-trips/day
  for *every* city, so profiles compare structure (mode shares,
  speeds, trip length, surge) per million trips -- the default says
  nothing about any city's actual population or trip volume.  Pass
  ``assumed_daily_person_trips`` from a real survey/model to scale.
* Mode shares (including metro shares, which are hypothetical
  scenario levers and do not imply a service exists or is planned
  in that city), speeds, occupancies, road capacities, surge
  factors and the CO2 factor are illustrative assumptions, not
  observed values, official figures or forecasts.
* The congestion index and its bands, and the BPR speed-flow
  coefficients, are stated screening conventions of this module,
  not an official Saudi or international standard.

Replace every assumed input with calibrated local data (counts,
household travel survey, operator boardings, floating-car speeds)
before using any output for a real decision.  Pure standard library.

Covered: labelled city profile templates, a city scenario
calculation (trips by mode, peak car vehicles, v/c, delay, vehicle-
km), a composite congestion index, a BPR speed-flow relation,
metro/bus mode-share shift scenarios (shift drawn from car), the
mode shift required to hit a target v/c, a surge sweep (for
event/pilgrimage-period style peaks), a one-parameter sensitivity
sweep, and a side-by-side comparison of the templates.

Units are explicit in argument/field names.  Shares are fractions
in [0, 1], not percent.  ``assumed_surge_factor`` multiplies
*peak-hour* demand only (an event peak on an otherwise base day);
the daily total is unchanged.
"""
import math

__all__ = [
    "CITY_NAMES",
    "ASSUMPTION_LABEL",
    "illustrative_city_profile",
    "city_scenario",
    "congestion_index",
    "bpr_speed_kmh",
    "mode_share_scenario",
    "required_mode_shift",
    "surge_sweep",
    "sensitivity_sweep",
    "compare_city_scenarios",
]

ASSUMPTION_LABEL = (
    "ILLUSTRATIVE ASSUMED INPUTS - not measured statistics, "
    "not official figures, not a forecast"
)

CITY_NAMES = ("Riyadh", "Jeddah", "Dammam", "Makkah", "Madinah")

# Qualitative template notes only -- no quantities are claimed here.
_CITY_NOTES = {
    "Riyadh": "Capital-city scenario template; metro/bus shares are "
              "scenario levers, not observed shares.",
    "Jeddah": "Coastal-city scenario template; shares, speeds and "
              "capacity are assumed inputs to replace with counts.",
    "Dammam": "Eastern Province city scenario template; intercity "
              "trips to neighbouring cities are out of scope unless "
              "folded into the assumed daily trips.",
    "Makkah": "Pilgrimage-city scenario template; use "
              "assumed_surge_factor for an assumed event-period peak "
              "-- the default factor is illustrative, not observed.",
    "Madinah": "Pilgrimage-city scenario template; use "
               "assumed_surge_factor for an assumed event-period peak "
               "-- the default factor is illustrative, not observed.",
}

# Illustrative round-number defaults, normalised to 1,000,000 assumed
# person-trips/day for every city (see module docstring).  Differences
# between rows are there to exercise the arithmetic and show how the
# levers interact -- they are not measurements and their ordering
# claims nothing about the real cities.
_PROFILE_DEFAULTS = {
    "Riyadh": dict(
        assumed_daily_person_trips=1_000_000,
        assumed_peak_hour_share=0.11,
        assumed_car_share=0.82,
        assumed_metro_share=0.06,
        assumed_bus_share=0.04,
        assumed_walk_other_share=0.08,
        assumed_avg_trip_km=14.0,
        assumed_car_occupancy=1.4,
        assumed_free_flow_speed_kmh=60.0,
        assumed_congested_speed_kmh=32.0,
        assumed_peak_road_capacity_veh_h=70_000,
        assumed_surge_factor=1.0,
        assumed_co2_kg_per_vehicle_km=0.20,
    ),
    "Jeddah": dict(
        assumed_daily_person_trips=1_000_000,
        assumed_peak_hour_share=0.10,
        assumed_car_share=0.84,
        assumed_metro_share=0.02,
        assumed_bus_share=0.05,
        assumed_walk_other_share=0.09,
        assumed_avg_trip_km=13.0,
        assumed_car_occupancy=1.4,
        assumed_free_flow_speed_kmh=55.0,
        assumed_congested_speed_kmh=30.0,
        assumed_peak_road_capacity_veh_h=65_000,
        assumed_surge_factor=1.0,
        assumed_co2_kg_per_vehicle_km=0.20,
    ),
    "Dammam": dict(
        assumed_daily_person_trips=1_000_000,
        assumed_peak_hour_share=0.10,
        assumed_car_share=0.85,
        assumed_metro_share=0.01,
        assumed_bus_share=0.04,
        assumed_walk_other_share=0.10,
        assumed_avg_trip_km=12.0,
        assumed_car_occupancy=1.5,
        assumed_free_flow_speed_kmh=60.0,
        assumed_congested_speed_kmh=38.0,
        assumed_peak_road_capacity_veh_h=60_000,
        assumed_surge_factor=1.0,
        assumed_co2_kg_per_vehicle_km=0.20,
    ),
    "Makkah": dict(
        assumed_daily_person_trips=1_000_000,
        assumed_peak_hour_share=0.09,
        assumed_car_share=0.62,
        assumed_metro_share=0.08,
        assumed_bus_share=0.18,
        assumed_walk_other_share=0.12,
        assumed_avg_trip_km=9.0,
        assumed_car_occupancy=1.8,
        assumed_free_flow_speed_kmh=45.0,
        assumed_congested_speed_kmh=22.0,
        assumed_peak_road_capacity_veh_h=50_000,
        assumed_surge_factor=1.5,
        assumed_co2_kg_per_vehicle_km=0.20,
    ),
    "Madinah": dict(
        assumed_daily_person_trips=1_000_000,
        assumed_peak_hour_share=0.09,
        assumed_car_share=0.70,
        assumed_metro_share=0.03,
        assumed_bus_share=0.12,
        assumed_walk_other_share=0.15,
        assumed_avg_trip_km=8.0,
        assumed_car_occupancy=1.7,
        assumed_free_flow_speed_kmh=50.0,
        assumed_congested_speed_kmh=28.0,
        assumed_peak_road_capacity_veh_h=50_000,
        assumed_surge_factor=1.3,
        assumed_co2_kg_per_vehicle_km=0.20,
    ),
}

_SHARE_FIELDS = (
    "assumed_car_share",
    "assumed_metro_share",
    "assumed_bus_share",
    "assumed_walk_other_share",
)
_PROFILE_FIELDS = tuple(next(iter(_PROFILE_DEFAULTS.values())))


# ---------------------------------------------------------------- helpers
def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(name, value):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool)
             and math.isfinite(value), f"{name} must be a finite number")
    return float(value)


def _positive(name, value):
    number = _finite(name, value)
    _require(number > 0, f"{name} must be > 0")
    return number


def _nonnegative(name, value):
    number = _finite(name, value)
    _require(number >= 0, f"{name} must be >= 0")
    return number


def _share(name, value, allow_zero=True):
    number = _finite(name, value)
    lower_ok = number >= 0 if allow_zero else number > 0
    _require(lower_ok, f"{name} must be {'>= 0' if allow_zero else '> 0'}")
    _require(number <= 1, f"{name} must be <= 1 (a fraction, not %)")
    return number


def _canonical_city(city_name):
    _require(isinstance(city_name, str) and city_name.strip(),
             "city_name must be a non-empty string")
    for name in CITY_NAMES:
        if city_name.strip().lower() == name.lower():
            return name
    raise ValueError(
        f"unknown city {city_name!r}; expected one of {list(CITY_NAMES)} "
        "(templates only -- other cities need their own assumed inputs)")


def _validate_profile(profile):
    """Validate a full assumed-input dict; returns a cleaned copy."""
    cleaned = {}
    cleaned["assumed_daily_person_trips"] = _positive(
        "assumed_daily_person_trips",
        profile["assumed_daily_person_trips"])
    cleaned["assumed_peak_hour_share"] = _share(
        "assumed_peak_hour_share", profile["assumed_peak_hour_share"],
        allow_zero=False)
    for field in _SHARE_FIELDS:
        cleaned[field] = _share(field, profile[field])
    total_share = sum(cleaned[field] for field in _SHARE_FIELDS)
    _require(abs(total_share - 1.0) <= 1e-6,
             "assumed mode shares (car + metro + bus + walk/other) "
             f"must sum to 1, got {total_share:.6f}")
    cleaned["assumed_avg_trip_km"] = _positive(
        "assumed_avg_trip_km", profile["assumed_avg_trip_km"])
    cleaned["assumed_car_occupancy"] = _positive(
        "assumed_car_occupancy", profile["assumed_car_occupancy"])
    cleaned["assumed_free_flow_speed_kmh"] = _positive(
        "assumed_free_flow_speed_kmh",
        profile["assumed_free_flow_speed_kmh"])
    cleaned["assumed_congested_speed_kmh"] = _positive(
        "assumed_congested_speed_kmh",
        profile["assumed_congested_speed_kmh"])
    _require(cleaned["assumed_congested_speed_kmh"]
             <= cleaned["assumed_free_flow_speed_kmh"],
             "assumed_congested_speed_kmh must be <= "
             "assumed_free_flow_speed_kmh in this screening model")
    cleaned["assumed_peak_road_capacity_veh_h"] = _positive(
        "assumed_peak_road_capacity_veh_h",
        profile["assumed_peak_road_capacity_veh_h"])
    cleaned["assumed_surge_factor"] = _positive(
        "assumed_surge_factor", profile["assumed_surge_factor"])
    cleaned["assumed_co2_kg_per_vehicle_km"] = _nonnegative(
        "assumed_co2_kg_per_vehicle_km",
        profile["assumed_co2_kg_per_vehicle_km"])
    return cleaned


# ------------------------------------------------------------- city profile
def illustrative_city_profile(city_name="Riyadh", **overrides):
    """Labelled assumed-input template for one city.

    ``city_name`` is one of :data:`CITY_NAMES` (case-insensitive).
    Any assumed input may be overridden by keyword, e.g.
    ``illustrative_city_profile("Jeddah",
    assumed_daily_person_trips=2_500_000)`` -- that number would then
    be *your* assumption, still not a statistic supplied here.

    Share bookkeeping: if car/metro/bus shares are overridden but
    ``assumed_walk_other_share`` is not, walk/other becomes the
    residual so shares still sum to 1 (and must stay >= 0).  If
    walk/other is overridden explicitly, all four shares must sum
    to 1.  Unknown override keys are rejected so a typo cannot
    silently leave a default in place.

    The result carries ``assumption_label`` and
    ``uses_illustrative_defaults`` (True only when no overrides were
    given) so downstream reports cannot quietly drop the caveat.
    """
    city = _canonical_city(city_name)
    unknown = sorted(set(overrides) - set(_PROFILE_FIELDS))
    _require(not unknown,
             f"unknown assumed-input override(s) {unknown}; "
             f"expected subset of {list(_PROFILE_FIELDS)}")
    profile = dict(_PROFILE_DEFAULTS[city])
    profile.update(overrides)
    if (any(field in overrides for field in _SHARE_FIELDS[:3])
            and "assumed_walk_other_share" not in overrides):
        others = sum(_share(field, profile[field])
                     for field in _SHARE_FIELDS[:3])
        _require(others <= 1.0 + 1e-9,
                 "assumed car + metro + bus shares exceed 1, leaving "
                 "a negative walk/other residual")
        profile["assumed_walk_other_share"] = max(0.0, 1.0 - others)
    cleaned = _validate_profile(profile)
    result = {
        "city": city,
        "assumption_label": ASSUMPTION_LABEL,
        "uses_illustrative_defaults": not overrides,
        "template_note": _CITY_NOTES[city],
    }
    result.update(cleaned)
    return result


# --------------------------------------------------------- congestion index
# Stated screening bands on the 0-100 index, upper bound exclusive
# (except the last).  Not an official standard.
_CONGESTION_BANDS = (
    (10.0, "free-flowing"),
    (25.0, "light"),
    (40.0, "moderate"),
    (55.0, "heavy"),
    (float("inf"), "severe"),
)


def congestion_index(free_flow_speed_kmh, congested_speed_kmh,
                     volume_veh_h=None, capacity_veh_h=None,
                     speed_weight=0.6, vc_weight=0.4,
                     vc_reference=1.5):
    """Composite congestion index, 0 (free) to 100 (worst screened).

    Two stated components, combined with explicit weights:

    * speed component ``1 - congested / free_flow`` -- the share of
      free-flow speed lost (0 at free flow, approaching 1 gridlocked);
    * v/c component ``min(v/c, vc_reference) / vc_reference`` --
      demand against assumed capacity, saturating at ``vc_reference``
      (default 1.5) so extreme oversaturation cannot dominate.

    ``index = 100 * (speed_weight * speed_component
                     + vc_weight * vc_component)
                    / (speed_weight + vc_weight)``

    Supply both ``volume_veh_h`` and ``capacity_veh_h`` or neither;
    with neither, the index is the speed component alone (weights
    ignored).  Bands (upper bound exclusive): <10 free-flowing,
    <25 light, <40 moderate, <55 heavy, else severe -- a screening
    convention of this module, to recalibrate locally, not a
    published standard.  ``travel_time_index`` (congested travel
    time over free-flow time for the same distance) and
    ``extra_time_ratio`` are reported alongside because planners
    often find "trips take 1.9x as long" clearer than an index.
    """
    free = _positive("free_flow_speed_kmh", free_flow_speed_kmh)
    congested = _positive("congested_speed_kmh", congested_speed_kmh)
    _require(congested <= free,
             "congested_speed_kmh must be <= free_flow_speed_kmh")
    w_speed = _nonnegative("speed_weight", speed_weight)
    w_vc = _nonnegative("vc_weight", vc_weight)
    reference = _positive("vc_reference", vc_reference)

    speed_component = 1.0 - congested / free
    vc_ratio = None
    vc_component = None
    if (volume_veh_h is None) != (capacity_veh_h is None):
        raise ValueError("volume_veh_h and capacity_veh_h must be "
                         "supplied together or not at all")
    if volume_veh_h is not None:
        volume = _nonnegative("volume_veh_h", volume_veh_h)
        capacity = _positive("capacity_veh_h", capacity_veh_h)
        vc_ratio = volume / capacity
        vc_component = min(vc_ratio, reference) / reference
        _require(w_speed + w_vc > 0,
                 "speed_weight + vc_weight must be > 0")
        index = 100.0 * (w_speed * speed_component
                         + w_vc * vc_component) / (w_speed + w_vc)
    else:
        index = 100.0 * speed_component
    # Band from the rounded (reported) index so the two never
    # disagree at a boundary through floating-point dust.
    band = next(label for bound, label in _CONGESTION_BANDS
                if round(index, 2) < bound)
    return {
        "free_flow_speed_kmh": free,
        "congested_speed_kmh": congested,
        "speed_retained_fraction": round(congested / free, 4),
        "travel_time_index": round(free / congested, 4),
        "extra_time_ratio": round(free / congested - 1.0, 4),
        "vc_ratio": round(vc_ratio, 4) if vc_ratio is not None else None,
        "speed_component": round(speed_component, 4),
        "vc_component": (round(vc_component, 4)
                         if vc_component is not None else None),
        "congestion_index": round(index, 2),
        "congestion_band": band,
    }


def bpr_speed_kmh(free_flow_speed_kmh, vc_ratio, alpha=0.15, beta=4.0):
    """BPR speed-flow screening relation.

    ``speed = free_flow / (1 + alpha * (v/c) ** beta)`` with the
    classic stated coefficients alpha=0.15, beta=4 as defaults --
    generic screening values to calibrate, not Saudi measurements.
    At v/c = 1 the speed is ``free / 1.15``; the curve is flat at
    low v/c and falls steeply once demand passes capacity, which is
    the behaviour mode-shift scenarios below exploit.
    """
    free = _positive("free_flow_speed_kmh", free_flow_speed_kmh)
    vc = _nonnegative("vc_ratio", vc_ratio)
    a = _nonnegative("alpha", alpha)
    b = _positive("beta", beta)
    travel_time_factor = 1.0 + a * vc ** b
    return {
        "free_flow_speed_kmh": free,
        "vc_ratio": vc,
        "alpha": a,
        "beta": b,
        "travel_time_factor": round(travel_time_factor, 4),
        "speed_kmh": round(free / travel_time_factor, 3),
    }


# ------------------------------------------------------------ city scenario
def _scenario_from_profile(profile):
    """Core arithmetic on an already-validated labelled profile."""
    daily = profile["assumed_daily_person_trips"]
    peak_person = (daily * profile["assumed_peak_hour_share"]
                   * profile["assumed_surge_factor"])
    shares = {
        "car": profile["assumed_car_share"],
        "metro": profile["assumed_metro_share"],
        "bus": profile["assumed_bus_share"],
        "walk_other": profile["assumed_walk_other_share"],
    }
    daily_by_mode = {mode: daily * share for mode, share in shares.items()}
    peak_by_mode = {mode: peak_person * share
                    for mode, share in shares.items()}
    occupancy = profile["assumed_car_occupancy"]
    trip_km = profile["assumed_avg_trip_km"]
    peak_car_veh = peak_by_mode["car"] / occupancy
    daily_car_veh = daily_by_mode["car"] / occupancy
    capacity = profile["assumed_peak_road_capacity_veh_h"]
    free = profile["assumed_free_flow_speed_kmh"]
    congested = profile["assumed_congested_speed_kmh"]
    congestion = congestion_index(free, congested,
                                  volume_veh_h=peak_car_veh,
                                  capacity_veh_h=capacity)
    # Delay per peak car trip vs the same assumed trip at free flow.
    delay_min_per_veh = trip_km * (1.0 / congested - 1.0 / free) * 60.0
    vehicle_km_day = daily_car_veh * trip_km
    result = {
        "city": profile["city"],
        "assumption_label": ASSUMPTION_LABEL,
        "uses_illustrative_defaults":
            profile["uses_illustrative_defaults"],
        "assumed_inputs": {field: profile[field]
                           for field in _PROFILE_FIELDS},
        "mode_shares": {mode: round(share, 6)
                        for mode, share in shares.items()},
        "transit_share": round(shares["metro"] + shares["bus"], 6),
        "daily_person_trips": round(daily, 2),
        "daily_person_trips_by_mode": {
            mode: round(value, 2) for mode, value in daily_by_mode.items()},
        "peak_hour_person_trips": round(peak_person, 2),
        "peak_hour_person_trips_by_mode": {
            mode: round(value, 2) for mode, value in peak_by_mode.items()},
        "peak_car_vehicles_veh_h": round(peak_car_veh, 2),
        "daily_car_vehicle_trips": round(daily_car_veh, 2),
        "vc_ratio": congestion["vc_ratio"],
        "congestion_index": congestion["congestion_index"],
        "congestion_band": congestion["congestion_band"],
        "travel_time_index": congestion["travel_time_index"],
        "delay_min_per_peak_car_trip": round(delay_min_per_veh, 3),
        "peak_delay_vehicle_hours": round(
            peak_car_veh * delay_min_per_veh / 60.0, 2),
        "peak_delay_person_hours": round(
            peak_by_mode["car"] * delay_min_per_veh / 60.0, 2),
        # One assumed average trip length for every mode: a stated
        # simplification, so passenger-km splits exactly by share.
        "daily_passenger_km": round(daily * trip_km, 2),
        "daily_car_vehicle_km": round(vehicle_km_day, 2),
        "daily_co2_tonnes_at_assumed_factor": round(
            vehicle_km_day * profile["assumed_co2_kg_per_vehicle_km"]
            / 1000.0, 3),
    }
    return result


def city_scenario(city_name="Riyadh", **overrides):
    """Run one labelled city template through the screening arithmetic.

    All inputs come from :func:`illustrative_city_profile` (defaults
    illustrative, overrides are the caller's assumptions).  Peak-hour
    person trips are ``daily * peak_hour_share * surge_factor``;
    peak car vehicles divide peak car person-trips by assumed
    occupancy; v/c divides those by the assumed peak road capacity.
    Delay is the assumed average trip driven at the congested rather
    than free-flow speed.  Nothing here is calibrated: identical
    inputs give identical outputs for any city name, by design.
    """
    return _scenario_from_profile(
        illustrative_city_profile(city_name, **overrides))


# -------------------------------------------------------- mode-share shifts
def _shifted_profile(profile, target_metro_share, target_bus_share):
    """Profile with metro/bus shares set; difference drawn from car."""
    metro = _share("target_metro_share", target_metro_share)
    bus = _share("target_bus_share", target_bus_share)
    walk = profile["assumed_walk_other_share"]
    car = 1.0 - metro - bus - walk
    _require(car >= -1e-9,
             "target metro + bus shares leave no room for car at the "
             "assumed walk/other share "
             f"({walk:.4f}); lower a target or the walk/other share")
    shifted = dict(profile)
    shifted["assumed_car_share"] = max(0.0, car)
    shifted["assumed_metro_share"] = metro
    shifted["assumed_bus_share"] = bus
    shifted["uses_illustrative_defaults"] = False
    return shifted


def mode_share_scenario(city_name="Riyadh", target_metro_share=None,
                        target_bus_share=None, bpr_alpha=0.15,
                        bpr_beta=4.0, **overrides):
    """Metro/bus mode-share what-if, shift drawn from car.

    Set either or both target shares (fractions); the other keeps
    its assumed value.  Every point gained by metro/bus comes out
    of the car share (walk/other held fixed), and a target below
    the assumed share hands trips back to car -- so this also models
    a transit cut.  Road capacity and total trips are held fixed:
    no induced demand, no land-use response, no trip suppression --
    state those separately if they matter.

    The after-speed is estimated with a BPR *ratio*: travel-time
    factor ``1 + alpha*(v/c)**beta`` before vs after, applied to
    the assumed congested speed and capped at free flow.  Anchoring
    on the assumed congested speed (rather than predicting it from
    BPR outright) keeps the base case exactly the caller's inputs;
    alpha/beta only govern how much relief a v/c change buys.
    """
    _require(target_metro_share is not None
             or target_bus_share is not None,
             "set target_metro_share and/or target_bus_share")
    a = _nonnegative("bpr_alpha", bpr_alpha)
    b = _positive("bpr_beta", bpr_beta)
    profile = illustrative_city_profile(city_name, **overrides)
    before = _scenario_from_profile(profile)
    metro_target = (profile["assumed_metro_share"]
                    if target_metro_share is None else target_metro_share)
    bus_target = (profile["assumed_bus_share"]
                  if target_bus_share is None else target_bus_share)
    shifted = _shifted_profile(profile, metro_target, bus_target)

    # BPR-ratio speed relief from the v/c change.
    peak_person = (shifted["assumed_daily_person_trips"]
                   * shifted["assumed_peak_hour_share"]
                   * shifted["assumed_surge_factor"])
    peak_car_veh_after = (peak_person * shifted["assumed_car_share"]
                          / shifted["assumed_car_occupancy"])
    vc_after = (peak_car_veh_after
                / shifted["assumed_peak_road_capacity_veh_h"])
    vc_before = before["vc_ratio"]
    time_factor_before = 1.0 + a * vc_before ** b
    time_factor_after = 1.0 + a * vc_after ** b
    free = shifted["assumed_free_flow_speed_kmh"]
    speed_after = min(
        free,
        shifted["assumed_congested_speed_kmh"]
        * time_factor_before / time_factor_after)
    shifted["assumed_congested_speed_kmh"] = speed_after
    after = _scenario_from_profile(shifted)

    return {
        "city": profile["city"],
        "assumption_label": ASSUMPTION_LABEL,
        "shift_drawn_from": "car (walk/other held fixed)",
        "before": before,
        "after": after,
        "metro_share_change": round(
            after["mode_shares"]["metro"]
            - before["mode_shares"]["metro"], 6),
        "bus_share_change": round(
            after["mode_shares"]["bus"] - before["mode_shares"]["bus"], 6),
        "car_share_change": round(
            after["mode_shares"]["car"] - before["mode_shares"]["car"], 6),
        "peak_car_vehicles_removed_veh_h": round(
            before["peak_car_vehicles_veh_h"]
            - after["peak_car_vehicles_veh_h"], 2),
        "daily_car_vehicle_trips_removed": round(
            before["daily_car_vehicle_trips"]
            - after["daily_car_vehicle_trips"], 2),
        "vc_ratio_before": vc_before,
        "vc_ratio_after": after["vc_ratio"],
        "congested_speed_before_kmh":
            profile["assumed_congested_speed_kmh"],
        "congested_speed_after_kmh_bpr_ratio": round(speed_after, 3),
        "congestion_index_before": before["congestion_index"],
        "congestion_index_after": after["congestion_index"],
        "peak_delay_vehicle_hours_saved": round(
            before["peak_delay_vehicle_hours"]
            - after["peak_delay_vehicle_hours"], 2),
        "daily_co2_tonnes_saved_at_assumed_factor": round(
            before["daily_co2_tonnes_at_assumed_factor"]
            - after["daily_co2_tonnes_at_assumed_factor"], 3),
    }


def required_mode_shift(city_name="Riyadh", target_vc_ratio=0.85,
                        metro_fraction_of_shift=0.6, **overrides):
    """Metro+bus shift (from car) needed to hit a target peak v/c.

    Inverts the scenario arithmetic: target v/c fixes peak car
    vehicles, occupancy fixes peak car person-trips, and the peak
    person-trip total fixes the car share that remains.  The freed
    share is split between metro and bus by
    ``metro_fraction_of_shift`` (a policy assumption -- the model
    cannot know which mode would actually attract the trips).
    If the assumed base case already meets the target, the required
    shift is honestly zero.  Speed/congestion after the shift are
    *not* re-estimated here; feed the resulting shares into
    :func:`mode_share_scenario` for that.
    """
    target_vc = _nonnegative("target_vc_ratio", target_vc_ratio)
    metro_fraction = _share("metro_fraction_of_shift",
                            metro_fraction_of_shift)
    profile = illustrative_city_profile(city_name, **overrides)
    before = _scenario_from_profile(profile)
    peak_person = before["peak_hour_person_trips"]
    capacity = profile["assumed_peak_road_capacity_veh_h"]
    required_car_share = (target_vc * capacity
                          * profile["assumed_car_occupancy"]
                          / peak_person)
    shift = max(0.0, profile["assumed_car_share"] - required_car_share)
    metro_add = shift * metro_fraction
    bus_add = shift - metro_add
    return {
        "city": profile["city"],
        "assumption_label": ASSUMPTION_LABEL,
        "target_vc_ratio": target_vc,
        "vc_ratio_before": before["vc_ratio"],
        "already_meets_target": bool(before["vc_ratio"] <= target_vc),
        "required_total_shift_from_car": round(shift, 6),
        "required_metro_share": round(
            profile["assumed_metro_share"] + metro_add, 6),
        "required_bus_share": round(
            profile["assumed_bus_share"] + bus_add, 6),
        "resulting_car_share": round(
            profile["assumed_car_share"] - shift, 6),
        "walk_other_share_unchanged":
            profile["assumed_walk_other_share"],
        "peak_car_vehicles_removed_veh_h": round(
            shift * peak_person / profile["assumed_car_occupancy"], 2),
        "daily_car_vehicle_trips_removed": round(
            shift * profile["assumed_daily_person_trips"]
            / profile["assumed_car_occupancy"], 2),
    }


# ------------------------------------------------------------------- sweeps
def _check_values(name, values):
    _require(isinstance(values, (list, tuple)) and len(values) > 0,
             f"{name} must be a non-empty list or tuple")
    return list(values)


def surge_sweep(city_name="Makkah", surge_factors=(1.0, 1.25, 1.5, 2.0),
                **overrides):
    """Peak outcomes across assumed surge factors for one template.

    Built for event/pilgrimage-period style what-ifs: the surge
    multiplies peak-hour demand only, so daily totals stay fixed
    while peak car vehicles, v/c and delay scale with it.  Speed is
    held at the assumed congested speed -- pair with
    :func:`bpr_speed_kmh` if the surge should also slow traffic.
    The factors are the caller's assumptions, not observed surges.
    """
    rows = []
    for factor in _check_values("surge_factors", surge_factors):
        scenario = city_scenario(
            city_name, assumed_surge_factor=factor, **overrides)
        rows.append({
            "city": scenario["city"],
            "assumption_label": ASSUMPTION_LABEL,
            "assumed_surge_factor": float(factor),
            "peak_hour_person_trips": scenario["peak_hour_person_trips"],
            "peak_car_vehicles_veh_h":
                scenario["peak_car_vehicles_veh_h"],
            "vc_ratio": scenario["vc_ratio"],
            "congestion_index": scenario["congestion_index"],
            "congestion_band": scenario["congestion_band"],
            "peak_delay_vehicle_hours":
                scenario["peak_delay_vehicle_hours"],
        })
    return rows


# Short parameter names accepted by sensitivity_sweep, mapped to the
# assumed-input field each one drives.
_SENSITIVITY_PARAMETERS = {
    "daily_person_trips": "assumed_daily_person_trips",
    "peak_hour_share": "assumed_peak_hour_share",
    "car_share": "assumed_car_share",
    "metro_share": "assumed_metro_share",
    "bus_share": "assumed_bus_share",
    "avg_trip_km": "assumed_avg_trip_km",
    "car_occupancy": "assumed_car_occupancy",
    "free_flow_speed_kmh": "assumed_free_flow_speed_kmh",
    "congested_speed_kmh": "assumed_congested_speed_kmh",
    "peak_road_capacity_veh_h": "assumed_peak_road_capacity_veh_h",
    "surge_factor": "assumed_surge_factor",
    "co2_kg_per_vehicle_km": "assumed_co2_kg_per_vehicle_km",
}


def sensitivity_sweep(city_name="Riyadh", parameter="metro_share",
                      values=(0.05, 0.10, 0.15, 0.20), **overrides):
    """One-parameter sensitivity of a city template.

    ``parameter`` is a short name (see module source for the list).
    Metro/bus sweeps draw the change from car, exactly as
    :func:`mode_share_scenario` but without the BPR speed relief
    (speed held at the assumed congested value, so the sweep
    isolates the demand effect); a car-share sweep lets walk/other
    absorb the residual.  Every other parameter simply overrides
    that assumed input.  Returns one summary row per value, in the
    order given.
    """
    _require(parameter in _SENSITIVITY_PARAMETERS,
             f"unknown parameter {parameter!r}; expected one of "
             f"{sorted(_SENSITIVITY_PARAMETERS)}")
    profile = illustrative_city_profile(city_name, **overrides)
    rows = []
    for value in _check_values("values", values):
        if parameter in ("metro_share", "bus_share"):
            shifted = _shifted_profile(
                profile,
                value if parameter == "metro_share"
                else profile["assumed_metro_share"],
                value if parameter == "bus_share"
                else profile["assumed_bus_share"])
            scenario = _scenario_from_profile(shifted)
        else:
            field = _SENSITIVITY_PARAMETERS[parameter]
            scenario = city_scenario(city_name, **{**overrides,
                                                   field: value})
        rows.append({
            "city": scenario["city"],
            "assumption_label": ASSUMPTION_LABEL,
            "parameter": parameter,
            "value": value,
            "mode_shares": scenario["mode_shares"],
            "transit_share": scenario["transit_share"],
            "peak_car_vehicles_veh_h":
                scenario["peak_car_vehicles_veh_h"],
            "vc_ratio": scenario["vc_ratio"],
            "congestion_index": scenario["congestion_index"],
            "congestion_band": scenario["congestion_band"],
            "peak_delay_vehicle_hours":
                scenario["peak_delay_vehicle_hours"],
            "daily_car_vehicle_km": scenario["daily_car_vehicle_km"],
        })
    return rows


def compare_city_scenarios(city_names=None, overrides_by_city=None):
    """Side-by-side summary rows for the templates (order preserved).

    ``city_names`` defaults to all five templates; duplicates are
    rejected.  ``overrides_by_city`` maps a city name to a dict of
    assumed-input overrides for that row only.  Rows are *not*
    ranked: with illustrative defaults any ordering is an artefact
    of the assumed inputs, so the caller must not read this as a
    league table of real cities.
    """
    names = list(CITY_NAMES) if city_names is None else _check_values(
        "city_names", city_names)
    canonical = [_canonical_city(name) for name in names]
    _require(len(set(canonical)) == len(canonical),
             "city_names must not contain duplicates")
    overrides_by_city = overrides_by_city or {}
    _require(isinstance(overrides_by_city, dict),
             "overrides_by_city must be a dict of city -> overrides")
    unknown_cities = [name for name in overrides_by_city
                      if _canonical_city(name) not in canonical]
    _require(not unknown_cities,
             f"overrides given for cities not compared: {unknown_cities}")
    rows = []
    for city in canonical:
        overrides = {}
        for name, city_overrides in overrides_by_city.items():
            if _canonical_city(name) == city:
                _require(isinstance(city_overrides, dict),
                         f"overrides for {name!r} must be a dict")
                overrides = city_overrides
        scenario = city_scenario(city, **overrides)
        rows.append({
            "city": city,
            "assumption_label": ASSUMPTION_LABEL,
            "uses_illustrative_defaults":
                scenario["uses_illustrative_defaults"],
            "daily_person_trips_assumed":
                scenario["daily_person_trips"],
            "mode_shares": scenario["mode_shares"],
            "transit_share": scenario["transit_share"],
            "peak_car_vehicles_veh_h":
                scenario["peak_car_vehicles_veh_h"],
            "vc_ratio": scenario["vc_ratio"],
            "congestion_index": scenario["congestion_index"],
            "congestion_band": scenario["congestion_band"],
            "travel_time_index": scenario["travel_time_index"],
            "peak_delay_vehicle_hours":
                scenario["peak_delay_vehicle_hours"],
            "daily_car_vehicle_km": scenario["daily_car_vehicle_km"],
        })
    return rows
