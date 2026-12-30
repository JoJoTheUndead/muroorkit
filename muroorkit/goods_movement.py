"""Urban goods-movement screening (city freight, docks, truck routes).

Preliminary, educational models only -- every default below is a stated
assumption to calibrate with local cordon counts, delivery surveys,
dock logs and authority conditions, not a design standard, a regulation,
or a forecast.  Pure standard library.

Complement to :mod:`muroorkit.freight` (truck PCE / grades, port gates,
warehouse trip generation and dock doors from a *peak arrival rate*,
last-mile routing, truck parking, oversize loads) and
:mod:`muroorkit.logistics_city` (dark stores, consolidation centres,
construction logistics, waste): this module works at city / building
scale -- urban freight cordon balance and restriction impacts, delivery
generation by land use, loading-dock sizing from *daily* deliveries
(including staging and apron area), dock surge queues and appointment
capacity, kerb loading demand, truck-route designation screening and
detour impact, and off-hour (night) delivery benefit and receiver
eligibility.

Nothing here asserts a Saudi rule: restricted hours, weight / clearance
limits, noise conditions and receiver staffing are all inputs the user
must supply from the actual scheme.  Noise, enforcement cost and
receiver inconvenience are flagged, not monetised, unless the caller
prices them explicitly.
"""
import math

__all__ = [
    "urban_freight_cordon", "cordon_hourly_profile",
    "cordon_restriction_impact", "land_use_delivery_generation",
    "loading_dock_sizing", "dock_fluid_queue",
    "dock_appointment_capacity", "curb_loading_demand",
    "truck_route_designation_screen", "truck_route_detour_impact",
    "off_hour_delivery_benefit", "off_hour_eligibility_screen",
    "DELIVERY_RATES_PER_1000M2_DAY",
]

# ASSUMPTION table (deliveries per 1,000 m2 per day, screening placeholders
# only -- published freight-generation rates vary widely by tenant, city
# and survey method; replace with a local delivery survey).  A "delivery"
# is one goods vehicle arrival at the building, any size.
DELIVERY_RATES_PER_1000M2_DAY = {
    "retail": 8.0, "supermarket": 12.0, "restaurant": 10.0,
    "office": 3.0, "hotel": 6.0, "hospital": 7.0,
    "industrial": 4.0, "warehouse": 2.0,
}


# ------------------------------------------------------------------ helpers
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


def _count(name, value, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) \
            or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _utilisation(name, value):
    value = _finite(name, value)
    if not 0.0 < value <= 1.0:
        raise ValueError(f"{name} must be in (0, 1]")
    return value


def _ceil_eps(x):
    """Ceiling tolerant of float dust at exact fits (2.0000000001 -> 2)."""
    return math.ceil(x - 1e-9) if x > 0 else 0


def _floor_eps(x):
    return math.floor(x + 1e-9) if x > 0 else 0


def _clamp100(x):
    return max(0.0, min(100.0, x))


# ------------------------------------------------------------- freight cordon
def urban_freight_cordon(inbound_veh_per_day, outbound_veh_per_day,
                         through_share=0.20, empty_inbound_share=0.25,
                         empty_outbound_share=0.35,
                         avg_payload_t_inbound=6.0,
                         avg_payload_t_outbound=4.0,
                         avg_internal_km=5.0, avg_through_km=12.0,
                         truck_pce=2.5):
    """Daily goods-vehicle balance across an urban cordon.

    Assumptions: ``through_share`` is the share of *inbound* vehicles
    that pass through the area and exit again (so outbound must at
    least cover them, else the counts are inconsistent and this raises);
    the rest terminate inside, and outbound beyond the through flow
    originates inside.  Empty shares apply to all crossings in each
    direction; payloads apply to loaded vehicles only.  Internal
    vehicle-km charge terminating / originating vehicles
    ``avg_internal_km`` each inside the cordon and through vehicles
    ``avg_through_km``; ``truck_pce`` (default 2.5, a screening value)
    converts that to passenger-car-equivalent-km.  A one-day snapshot:
    net tonnes retained is not stock change unless the day is typical
    and storage inside the cordon is accounted for.
    """
    inbound = _nonnegative("inbound_veh_per_day", inbound_veh_per_day)
    outbound = _nonnegative("outbound_veh_per_day", outbound_veh_per_day)
    through_share = _share("through_share", through_share)
    empty_in = _share("empty_inbound_share", empty_inbound_share)
    empty_out = _share("empty_outbound_share", empty_outbound_share)
    payload_in = _nonnegative("avg_payload_t_inbound", avg_payload_t_inbound)
    payload_out = _nonnegative("avg_payload_t_outbound",
                               avg_payload_t_outbound)
    internal_km = _nonnegative("avg_internal_km", avg_internal_km)
    through_km = _nonnegative("avg_through_km", avg_through_km)
    pce = _positive("truck_pce", truck_pce)

    through = inbound * through_share
    if outbound < through - 1e-9:
        raise ValueError("outbound_veh_per_day is less than the through "
                         "flow implied by through_share; counts inconsistent")
    terminating = inbound - through
    originating = outbound - through
    loaded_in = inbound * (1.0 - empty_in)
    loaded_out = outbound * (1.0 - empty_out)
    tonnes_in = loaded_in * payload_in
    tonnes_out = loaded_out * payload_out
    veh_km = (terminating + originating) * internal_km \
        + through * through_km
    return {
        "total_crossings_per_day": round(inbound + outbound, 3),
        "through_veh_per_day": round(through, 3),
        "terminating_veh_per_day": round(terminating, 3),
        "originating_veh_per_day": round(originating, 3),
        "empty_inbound_veh_per_day": round(inbound * empty_in, 3),
        "empty_outbound_veh_per_day": round(outbound * empty_out, 3),
        "loaded_inbound_veh_per_day": round(loaded_in, 3),
        "loaded_outbound_veh_per_day": round(loaded_out, 3),
        "tonnes_in_per_day": round(tonnes_in, 3),
        "tonnes_out_per_day": round(tonnes_out, 3),
        "net_tonnes_retained_per_day": round(tonnes_in - tonnes_out, 3),
        "internal_veh_km_per_day": round(veh_km, 3),
        "internal_pce_km_per_day": round(veh_km * pce, 3),
    }


def cordon_hourly_profile(hourly_crossings, capacity_veh_per_h=None):
    """Peakiness of an hourly cordon count profile.

    ``hourly_crossings`` is a non-empty sequence of counts (usually 24,
    starting at midnight -- the peak index is reported in the caller's
    own indexing).  Reports total, peak hour (first maximum), peak
    share, peak-to-mean ratio and the share in the busiest three hours;
    with ``capacity_veh_per_h`` also the hours over capacity and the
    worst excess.  Descriptive only: one counted day does not establish
    a design hour.
    """
    if isinstance(hourly_crossings, (str, bytes)) \
            or not hasattr(hourly_crossings, "__iter__"):
        raise ValueError("hourly_crossings must be a sequence of numbers")
    counts = [_nonnegative("hourly_crossings entry", c)
              for c in hourly_crossings]
    if not counts:
        raise ValueError("hourly_crossings must not be empty")
    capacity = None
    if capacity_veh_per_h is not None:
        capacity = _positive("capacity_veh_per_h", capacity_veh_per_h)
    total = sum(counts)
    peak = max(counts)
    peak_hour = counts.index(peak)
    mean = total / len(counts)
    top3 = sum(sorted(counts, reverse=True)[:3])
    result = {
        "hours": len(counts),
        "total_crossings": round(total, 3),
        "peak_hour_index": peak_hour,
        "peak_crossings": round(peak, 3),
        "peak_share": round(peak / total, 6) if total else 0.0,
        "mean_crossings_per_h": round(mean, 3),
        "peak_to_mean": round(peak / mean, 6) if mean else 0.0,
        "top3_hours_share": round(top3 / total, 6) if total else 0.0,
        "hours_over_capacity": None,
        "max_excess_veh_per_h": None,
    }
    if capacity is not None:
        result["hours_over_capacity"] = sum(1 for c in counts
                                            if c > capacity)
        result["max_excess_veh_per_h"] = round(max(0.0, peak - capacity), 3)
    return result


def cordon_restriction_impact(daily_truck_entries, restricted_share,
                              exempt_share=0.10, shift_share=0.50,
                              divert_share=0.20, compliance_share=1.0,
                              extra_km_per_diverted=8.0,
                              extra_km_per_shifted=0.0):
    """Screen a time / class restriction on trucks entering a cordon.

    Partition model (all shares stated by the caller): of the entries
    in the restricted period or class (``restricted_share`` of daily
    entries), ``exempt_share`` may still enter; of the rest, only
    ``compliance_share`` actually comply.  Complying affected entries
    split into ``shift_share`` retimed outside the restriction (still
    entering that day), ``divert_share`` rerouted around / served from
    outside (no longer entering, at ``extra_km_per_diverted`` each),
    and the remainder assumed consolidated or suppressed (no longer
    entering).  ``shift_share + divert_share`` must not exceed 1.
    Enforcement cost, receiver impact and emissions of the longer
    diverted trips beyond the extra vehicle-km are not included.
    """
    entries = _nonnegative("daily_truck_entries", daily_truck_entries)
    restricted_share = _share("restricted_share", restricted_share)
    exempt = _share("exempt_share", exempt_share)
    shift = _share("shift_share", shift_share)
    divert = _share("divert_share", divert_share)
    if shift + divert > 1.0 + 1e-9:
        raise ValueError("shift_share + divert_share must not exceed 1")
    compliance = _share("compliance_share", compliance_share)
    extra_diverted = _nonnegative("extra_km_per_diverted",
                                  extra_km_per_diverted)
    extra_shifted = _nonnegative("extra_km_per_shifted",
                                 extra_km_per_shifted)

    restricted = entries * restricted_share
    affected = restricted * (1.0 - exempt) * compliance
    shifted = affected * shift
    diverted = affected * divert
    suppressed = affected - shifted - diverted
    restricted_after = restricted - affected
    return {
        "restricted_period_entries_before": round(restricted, 3),
        "exempt_entries": round(restricted * exempt, 3),
        "affected_entries": round(affected, 3),
        "shifted_entries": round(shifted, 3),
        "diverted_entries": round(diverted, 3),
        "suppressed_or_consolidated_entries": round(suppressed, 3),
        "restricted_period_entries_after": round(restricted_after, 3),
        "restricted_period_reduction_pct": round(
            100.0 * affected / restricted, 2) if restricted else 0.0,
        "daily_entries_after": round(entries - diverted - suppressed, 3),
        "extra_veh_km_per_day": round(
            diverted * extra_diverted + shifted * extra_shifted, 3),
    }


# ------------------------------------------------------- delivery generation
def land_use_delivery_generation(floor_area_m2, land_use="retail",
                                rate_per_1000m2_day=None,
                                peak_hour_share=0.15,
                                operating_days_per_week=6.0):
    """Goods deliveries generated by a building, by land use.

    Default rates are the stated assumptions in
    ``DELIVERY_RATES_PER_1000M2_DAY`` (deliveries per 1,000 m2 per
    day); pass ``rate_per_1000m2_day`` to override with a surveyed
    rate.  ``peak_hour_share`` (default 0.15) of daily deliveries is
    assumed in the busiest hour -- feed that peak rate, or the daily
    total, into the dock / kerb sizing below.  Servicing trips that
    are not goods deliveries (waste, maintenance, couriers on bikes)
    are outside this rate unless the caller's rate includes them.
    """
    area = _nonnegative("floor_area_m2", floor_area_m2)
    if not isinstance(land_use, str) \
            or land_use not in DELIVERY_RATES_PER_1000M2_DAY:
        raise ValueError("land_use must be one of "
                         + ", ".join(sorted(DELIVERY_RATES_PER_1000M2_DAY)))
    rate = (DELIVERY_RATES_PER_1000M2_DAY[land_use]
            if rate_per_1000m2_day is None
            else _nonnegative("rate_per_1000m2_day", rate_per_1000m2_day))
    peak_share = _share("peak_hour_share", peak_hour_share)
    days = _finite("operating_days_per_week", operating_days_per_week)
    if not 0.0 <= days <= 7.0:
        raise ValueError("operating_days_per_week must be between 0 and 7")
    daily = area / 1000.0 * rate
    return {
        "land_use": land_use,
        "rate_per_1000m2_day": rate,
        "deliveries_per_day": round(daily, 3),
        "deliveries_per_week": round(daily * days, 3),
        "peak_hour_deliveries": round(daily * peak_share, 3),
    }


# --------------------------------------------------------------------- docks
def loading_dock_sizing(deliveries_per_day, peak_hour_share=0.15,
                        dwell_min=45.0, dock_open_h=10.0,
                        target_utilisation=0.75,
                        pallets_per_delivery=6.0,
                        pallet_footprint_m2=1.44,
                        staging_aisle_factor=1.8,
                        vehicle_length_m=10.0, bay_width_m=4.0,
                        manoeuvre_factor=1.5):
    """Loading-dock doors, staging and apron from *daily* deliveries.

    Complement to ``freight.dock_doors_needed`` (which takes a peak
    arrival rate directly): here the peak rate is derived as
    ``deliveries_per_day * peak_hour_share`` and doors follow Little's
    law at ``target_utilisation`` (default 0.75, leaving slack for late
    trucks).  Staging assumes every door is simultaneously unloading
    ``pallets_per_delivery`` pallets of ``pallet_footprint_m2``
    (default 1.44 m2 = 1.2 x 1.2 m) grossed up by
    ``staging_aisle_factor``; the apron is dock frontage
    (doors x ``bay_width_m``) by ``vehicle_length_m`` x
    ``manoeuvre_factor`` deep.  All geometry factors are placeholders
    for the actual vehicle mix and dock layout -- a dock that fits on
    paper still needs swept-path checks.
    """
    deliveries = _nonnegative("deliveries_per_day", deliveries_per_day)
    peak_share = _share("peak_hour_share", peak_hour_share)
    dwell = _positive("dwell_min", dwell_min)
    open_h = _positive("dock_open_h", dock_open_h)
    util = _utilisation("target_utilisation", target_utilisation)
    pallets = _nonnegative("pallets_per_delivery", pallets_per_delivery)
    footprint = _nonnegative("pallet_footprint_m2", pallet_footprint_m2)
    aisle = _finite("staging_aisle_factor", staging_aisle_factor)
    if aisle < 1.0:
        raise ValueError("staging_aisle_factor must be >= 1")
    veh_len = _positive("vehicle_length_m", vehicle_length_m)
    bay_width = _positive("bay_width_m", bay_width_m)
    manoeuvre = _finite("manoeuvre_factor", manoeuvre_factor)
    if manoeuvre < 1.0:
        raise ValueError("manoeuvre_factor must be >= 1")

    peak_arrivals = deliveries * peak_share
    avg_arrivals = deliveries / open_h
    doors = _ceil_eps(peak_arrivals * dwell / 60.0 / util)
    doors_avg = _ceil_eps(avg_arrivals * dwell / 60.0 / util)
    staging_pallets = doors * pallets
    staging_area = staging_pallets * footprint * aisle
    frontage = doors * bay_width
    apron_depth = veh_len * manoeuvre
    apron_area = frontage * apron_depth
    return {
        "peak_arrivals_per_h": round(peak_arrivals, 3),
        "avg_arrivals_per_h": round(avg_arrivals, 3),
        "dock_doors": doors,
        "dock_doors_for_average": doors_avg,
        "peak_utilisation_with_doors": round(
            peak_arrivals * dwell / 60.0 / doors, 6) if doors else 0.0,
        "staging_pallets": round(staging_pallets, 3),
        "staging_area_m2": round(staging_area, 3),
        "dock_frontage_m": round(frontage, 3),
        "apron_depth_m": round(apron_depth, 3),
        "apron_area_m2": round(apron_area, 3),
        "total_dock_area_m2": round(staging_area + apron_area, 3),
    }


def dock_fluid_queue(arrivals_per_h, doors, dwell_min=45.0,
                     surge_duration_h=2.0, initial_queue=0.0,
                     post_surge_arrivals_per_h=0.0):
    """Deterministic (fluid) queue at a dock during an arrival surge.

    Service rate is ``doors * 60 / dwell_min`` trucks/h.  While
    arrivals exceed it the queue grows linearly; while they fall short
    an existing queue drains (never below zero).  After the surge,
    arrivals drop to ``post_surge_arrivals_per_h`` and the clearance
    time for the queue left at surge end is reported -- ``None`` (with
    ``clears_after_surge`` false) if post-surge arrivals still meet or
    exceed service, so the queue never clears.  ``max_wait_min`` is
    the fluid FIFO wait implied by the surge-end queue.  Unlike the
    M/M/c screen in ``freight.port_gate_queue`` this ignores random
    bunching, so treat waits as a floor, not a percentile.
    """
    arrivals = _nonnegative("arrivals_per_h", arrivals_per_h)
    doors = _count("doors", doors, minimum=1)
    dwell = _positive("dwell_min", dwell_min)
    surge_h = _nonnegative("surge_duration_h", surge_duration_h)
    initial = _nonnegative("initial_queue", initial_queue)
    post = _nonnegative("post_surge_arrivals_per_h",
                        post_surge_arrivals_per_h)
    service = doors * 60.0 / dwell
    queue_end = max(0.0, initial + (arrivals - service) * surge_h)
    if queue_end <= 0.0:
        clearance_h, clears = 0.0, True
    elif post < service:
        clearance_h, clears = queue_end / (service - post), True
    else:
        clearance_h, clears = None, False
    return {
        "service_rate_per_h": round(service, 3),
        "utilisation": round(arrivals / service, 6),
        "stable_during_surge": arrivals < service,
        "queue_growth_per_h": round(max(0.0, arrivals - service), 3),
        "queue_at_surge_end": round(queue_end, 3),
        "max_wait_min": round(queue_end / service * 60.0, 3),
        "clearance_time_h_after_surge": (round(clearance_h, 3)
                                         if clearance_h is not None
                                         else None),
        "clears_after_surge": clears,
    }


def dock_appointment_capacity(doors, dock_open_h=10.0, slot_min=60.0,
                              buffer_share=0.10, deliveries_per_day=None):
    """Bookable delivery slots under a dock appointment system.

    Total slots are ``floor(doors * open minutes / slot_min)``;
    ``buffer_share`` of them are held empty for late / urgent trucks,
    leaving usable slots (floored again).  With
    ``deliveries_per_day`` given, reports utilisation of usable slots,
    headroom and whether demand fits.  Assumes every delivery takes
    exactly one slot -- mixed vehicle sizes need slot lengths by class.
    """
    doors = _count("doors", doors, minimum=1)
    open_h = _positive("dock_open_h", dock_open_h)
    slot = _positive("slot_min", slot_min)
    buffer_share = _share("buffer_share", buffer_share)
    total_slots = _floor_eps(doors * open_h * 60.0 / slot)
    usable = _floor_eps(total_slots * (1.0 - buffer_share))
    result = {"total_slots_per_day": total_slots,
              "usable_slots_per_day": usable,
              "buffer_slots_per_day": total_slots - usable,
              "slot_utilisation": None, "headroom_slots": None,
              "demand_fits": None}
    if deliveries_per_day is not None:
        demand = _nonnegative("deliveries_per_day", deliveries_per_day)
        result["slot_utilisation"] = (round(demand / usable, 6)
                                      if usable else None)
        result["headroom_slots"] = round(usable - demand, 3)
        result["demand_fits"] = demand <= usable
    return result


def curb_loading_demand(deliveries_per_h, dwell_min=20.0,
                        target_utilisation=0.85, bay_length_m=8.0,
                        available_curb_m=None):
    """Kerb loading bays needed, and overflow against available kerb.

    Bays follow Little's law at ``target_utilisation`` (default 0.85:
    kerb bays are run hotter than dock doors, at the cost of occasional
    double-parking).  With ``available_curb_m`` given, bays that fit,
    the shortfall, overflow deliveries that cannot be served at target
    utilisation, and a double-parking risk band from fitted-bay
    utilisation (assumption thresholds: <= 0.70 low, <= 0.90 moderate,
    above that -- or no bay fits while deliveries arrive -- high).
    Enforcement and illegal parking in bus / cycle lanes are not
    modelled; high risk means plan enforcement or off-street space.
    """
    deliveries = _nonnegative("deliveries_per_h", deliveries_per_h)
    dwell = _positive("dwell_min", dwell_min)
    util = _utilisation("target_utilisation", target_utilisation)
    bay_length = _positive("bay_length_m", bay_length_m)
    demand_bays = deliveries * dwell / 60.0
    bays = _ceil_eps(demand_bays / util)
    result = {
        "demand_bays_exact": round(demand_bays, 3),
        "bays_needed": bays,
        "curb_length_needed_m": round(bays * bay_length, 3),
        "utilisation_with_needed_bays": round(demand_bays / bays, 6)
        if bays else 0.0,
        "bays_that_fit": None, "bay_shortfall": None,
        "overflow_deliveries_per_h": None,
        "utilisation_of_fitted_bays": None,
        "double_parking_risk": None,
    }
    if available_curb_m is not None:
        available = _nonnegative("available_curb_m", available_curb_m)
        fit = _floor_eps(available / bay_length)
        capacity = fit * 60.0 / dwell * util
        result["bays_that_fit"] = fit
        result["bay_shortfall"] = max(0, bays - fit)
        result["overflow_deliveries_per_h"] = round(
            max(0.0, deliveries - capacity), 3)
        if fit:
            fit_util = demand_bays / fit
            result["utilisation_of_fitted_bays"] = round(fit_util, 6)
            risk = ("low" if fit_util <= 0.70
                    else "moderate" if fit_util <= 0.90 else "high")
        else:
            risk = "high" if deliveries > 0 else "low"
        result["double_parking_risk"] = risk
    return result


# --------------------------------------------------------------- truck routes
def truck_route_designation_screen(trucks_per_day, lane_width_m,
                                   vertical_clearance_m,
                                   required_clearance_m=4.6,
                                   posted_weight_limit_t=40.0,
                                   design_vehicle_weight_t=36.0,
                                   sensitive_frontage_share=0.20,
                                   pavement_score=70.0,
                                   crash_rate_per_100m_veh_km=5.0,
                                   demand_for_full_score=2000.0,
                                   min_lane_width_m=3.0):
    """Weighted screen for designating a street as a truck route.

    Component scores (0-100, all scales stated assumptions): demand
    reaches 100 at ``demand_for_full_score`` trucks/day; geometry maps
    lane width 3.0 m -> 0 and 3.65 m -> 100; clearance maps the margin
    over ``required_clearance_m`` (0 m -> 0, 0.5 m -> 100); pavement is
    the caller's 0-100 condition score; sensitivity is
    ``(1 - sensitive_frontage_share) * 100`` (schools, hospitals,
    dense housing frontage counts against); safety maps crash rate
    0 -> 100 falling 10 points per crash per 100M veh-km.  Weights:
    demand 0.25, geometry 0.20, clearance 0.10, pavement 0.15,
    sensitivity 0.15, safety 0.15.  Hard fails override the score:
    clearance below required, posted weight limit below the design
    vehicle, or lane width below ``min_lane_width_m`` give
    ``not_designate_until_fixed``.  Otherwise >= 70 ``designate``,
    >= 50 ``conditional``, else ``not_recommended``.  A screen, not a
    designation decision: network connectivity and the alternative
    route (see ``truck_route_detour_impact``) still decide.
    """
    trucks = _nonnegative("trucks_per_day", trucks_per_day)
    lane = _positive("lane_width_m", lane_width_m)
    clearance = _positive("vertical_clearance_m", vertical_clearance_m)
    required = _positive("required_clearance_m", required_clearance_m)
    weight_limit = _positive("posted_weight_limit_t", posted_weight_limit_t)
    design_weight = _positive("design_vehicle_weight_t",
                              design_vehicle_weight_t)
    sensitive = _share("sensitive_frontage_share", sensitive_frontage_share)
    pavement = _finite("pavement_score", pavement_score)
    if not 0.0 <= pavement <= 100.0:
        raise ValueError("pavement_score must be between 0 and 100")
    crash_rate = _nonnegative("crash_rate_per_100m_veh_km",
                              crash_rate_per_100m_veh_km)
    full_demand = _positive("demand_for_full_score", demand_for_full_score)
    min_lane = _positive("min_lane_width_m", min_lane_width_m)

    scores = {
        "demand": _clamp100(100.0 * trucks / full_demand),
        "geometry": _clamp100((lane - 3.0) / 0.65 * 100.0),
        "clearance": _clamp100((clearance - required) / 0.5 * 100.0),
        "pavement": pavement,
        "sensitivity": (1.0 - sensitive) * 100.0,
        "safety": _clamp100(100.0 - 10.0 * crash_rate),
    }
    weights = {"demand": 0.25, "geometry": 0.20, "clearance": 0.10,
               "pavement": 0.15, "sensitivity": 0.15, "safety": 0.15}
    total = sum(scores[k] * weights[k] for k in scores)
    hard_fails = []
    if clearance < required:
        hard_fails.append("vertical_clearance_below_required")
    if weight_limit < design_weight:
        hard_fails.append("posted_weight_limit_below_design_vehicle")
    if lane < min_lane:
        hard_fails.append("lane_width_below_minimum")
    if hard_fails:
        recommendation = "not_designate_until_fixed"
    elif total >= 70.0:
        recommendation = "designate"
    elif total >= 50.0:
        recommendation = "conditional"
    else:
        recommendation = "not_recommended"
    return {
        "component_scores": {k: round(v, 2) for k, v in scores.items()},
        "weighted_score": round(total, 2),
        "hard_fails": hard_fails,
        "recommendation": recommendation,
    }


def truck_route_detour_impact(trucks_per_day, direct_km, designated_km,
                              direct_speed_kmh=25.0,
                              designated_speed_kmh=45.0,
                              cost_per_km_sar=2.50,
                              value_of_time_sar_per_h=80.0,
                              sensitive_km_on_direct=0.0,
                              compliance_share=1.0,
                              co2_kg_per_km=0.60,
                              operating_days_per_year=300.0):
    """Cost of sending trucks via a designated route instead of direct.

    Per-truck extra distance / time can be negative (a faster, shorter
    designated route is a win-win and reported as such).  Daily and
    annual aggregates scale by ``compliance_share`` -- non-complying
    trucks keep using the direct street, so the sensitive-frontage
    truck-km removed (``sensitive_km_on_direct`` per complying truck,
    at most ``direct_km``) also scale with compliance.  Operator cost
    only: pavement damage, crash and noise changes on either street
    are not priced here.
    """
    trucks = _nonnegative("trucks_per_day", trucks_per_day)
    direct = _nonnegative("direct_km", direct_km)
    designated = _nonnegative("designated_km", designated_km)
    direct_speed = _positive("direct_speed_kmh", direct_speed_kmh)
    designated_speed = _positive("designated_speed_kmh",
                                 designated_speed_kmh)
    cost_km = _nonnegative("cost_per_km_sar", cost_per_km_sar)
    vot = _nonnegative("value_of_time_sar_per_h", value_of_time_sar_per_h)
    sensitive_km = _nonnegative("sensitive_km_on_direct",
                                sensitive_km_on_direct)
    if sensitive_km > direct + 1e-9:
        raise ValueError("sensitive_km_on_direct must not exceed direct_km")
    compliance = _share("compliance_share", compliance_share)
    co2 = _nonnegative("co2_kg_per_km", co2_kg_per_km)
    days = _nonnegative("operating_days_per_year", operating_days_per_year)

    extra_km = designated - direct
    extra_h = designated / designated_speed - direct / direct_speed
    complying = trucks * compliance
    cost_per_truck = extra_km * cost_km + extra_h * vot
    daily_cost = complying * cost_per_truck
    return {
        "extra_km_per_truck": round(extra_km, 3),
        "extra_time_min_per_truck": round(extra_h * 60.0, 3),
        "extra_cost_sar_per_truck": round(cost_per_truck, 2),
        "complying_trucks_per_day": round(complying, 3),
        "extra_veh_km_per_day": round(complying * extra_km, 3),
        "extra_vehicle_h_per_day": round(complying * extra_h, 3),
        "extra_cost_sar_per_day": round(daily_cost, 2),
        "extra_cost_sar_per_year": round(daily_cost * days, 2),
        "co2_change_kg_per_day": round(complying * extra_km * co2, 3),
        "sensitive_truck_km_removed_per_day": round(
            complying * sensitive_km, 3),
    }


# ------------------------------------------------------------ off-hour delivery
def off_hour_delivery_benefit(deliveries_per_day, shift_share=0.30,
                              distance_km_per_delivery=20.0,
                              day_speed_kmh=22.0, night_speed_kmh=38.0,
                              day_service_min=25.0, night_service_min=20.0,
                              vehicle_cost_sar_per_h=90.0,
                              night_premium_sar_per_delivery=15.0,
                              receiver_cost_sar_per_delivery=10.0,
                              day_co2_kg_per_km=0.35,
                              night_co2_kg_per_km=0.30,
                              shifted_from_peak_share=1.0):
    """Benefit of shifting a share of deliveries to off-hours (night).

    Per shifted delivery, time is ``distance / speed + service`` by day
    versus night (defaults are congested-day / free-night placeholders:
    22 vs 38 km/h, 25 vs 20 min service -- calibrate with GPS traces).
    Vehicle-hours saved are valued at ``vehicle_cost_sar_per_h``;
    against that stand the driver night premium and the receiver's
    staffing / secure-drop cost per delivery.  ``breakeven_extra_cost_
    sar_per_delivery`` is the combined premium + receiver cost at
    which the shift stops paying.  CO2 uses separate day / night
    per-km factors (less idling at night).  Noise disturbance to
    residents is *not* monetised -- screen it with
    ``off_hour_eligibility_screen`` and local conditions.
    """
    deliveries = _nonnegative("deliveries_per_day", deliveries_per_day)
    shift = _share("shift_share", shift_share)
    distance = _nonnegative("distance_km_per_delivery",
                            distance_km_per_delivery)
    day_speed = _positive("day_speed_kmh", day_speed_kmh)
    night_speed = _positive("night_speed_kmh", night_speed_kmh)
    day_service = _nonnegative("day_service_min", day_service_min)
    night_service = _nonnegative("night_service_min", night_service_min)
    veh_cost = _nonnegative("vehicle_cost_sar_per_h", vehicle_cost_sar_per_h)
    premium = _nonnegative("night_premium_sar_per_delivery",
                           night_premium_sar_per_delivery)
    receiver = _nonnegative("receiver_cost_sar_per_delivery",
                            receiver_cost_sar_per_delivery)
    day_co2 = _nonnegative("day_co2_kg_per_km", day_co2_kg_per_km)
    night_co2 = _nonnegative("night_co2_kg_per_km", night_co2_kg_per_km)
    from_peak = _share("shifted_from_peak_share", shifted_from_peak_share)

    shifted = deliveries * shift
    day_min = distance / day_speed * 60.0 + day_service
    night_min = distance / night_speed * 60.0 + night_service
    saved_min = day_min - night_min
    hours_saved = shifted * saved_min / 60.0
    gross = hours_saved * veh_cost
    extra_cost = shifted * (premium + receiver)
    return {
        "shifted_deliveries_per_day": round(shifted, 3),
        "day_time_min_per_delivery": round(day_min, 3),
        "night_time_min_per_delivery": round(night_min, 3),
        "time_saved_min_per_delivery": round(saved_min, 3),
        "vehicle_h_saved_per_day": round(hours_saved, 3),
        "gross_saving_sar_per_day": round(gross, 2),
        "extra_cost_sar_per_day": round(extra_cost, 2),
        "net_saving_sar_per_day": round(gross - extra_cost, 2),
        "breakeven_extra_cost_sar_per_delivery": (
            round(gross / shifted, 2) if shifted else None),
        "peak_deliveries_removed_per_day": round(shifted * from_peak, 3),
        "co2_change_kg_per_day": round(
            shifted * distance * (night_co2 - day_co2), 3),
        "worthwhile_on_cost": gross > extra_cost,
    }


def off_hour_eligibility_screen(receivers, staffed_night_share=0.25,
                                secure_unattended_share=0.35,
                                noise_sensitive_share=0.30,
                                noise_mitigation_share=0.0,
                                deliveries_per_receiver_per_day=1.0):
    """How many receivers could actually take off-hour deliveries.

    A receiver is ready if staffed at night *or* equipped for secure
    unattended drop (shares of all receivers; they must not sum above
    1).  Noise sensitivity then excludes a share of the ready pool,
    reduced by ``noise_mitigation_share`` (quiet vehicles / equipment,
    indoor docks).  This multiplies the shares as if readiness and
    noise sensitivity were independent -- a stated simplification;
    survey the actual receiver list before promising a shift share to
    ``off_hour_delivery_benefit``.  Counts are expected values, not
    rounded-up promises.
    """
    receivers = _count("receivers", receivers, minimum=0)
    staffed = _share("staffed_night_share", staffed_night_share)
    secure = _share("secure_unattended_share", secure_unattended_share)
    if staffed + secure > 1.0 + 1e-9:
        raise ValueError("staffed_night_share + secure_unattended_share "
                         "must not exceed 1")
    noise = _share("noise_sensitive_share", noise_sensitive_share)
    mitigation = _share("noise_mitigation_share", noise_mitigation_share)
    per_receiver = _nonnegative("deliveries_per_receiver_per_day",
                                deliveries_per_receiver_per_day)
    ready_share = staffed + secure
    eligible_share = ready_share * (1.0 - noise * (1.0 - mitigation))
    eligible = receivers * eligible_share
    return {
        "ready_receivers": round(receivers * ready_share, 3),
        "eligible_receivers": round(eligible, 3),
        "eligible_share": round(eligible_share, 6),
        "ineligible_receivers": round(receivers - eligible, 3),
        "eligible_deliveries_per_day": round(eligible * per_receiver, 3),
        "total_deliveries_per_day": round(receivers * per_receiver, 3),
    }
