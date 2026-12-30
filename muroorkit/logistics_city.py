"""City logistics screening for Saudi urban context.

Preliminary, educational models only -- every default below is a stated
assumption to calibrate with local operator data (order logs, rider GPS,
gate bookings, weighbridge records), not a design standard, a regulation,
or a commercial forecast.  Pure standard library.

Covered: dark-store (quick-commerce) delivery radius / catchment /
throughput, a *speculative* drone-delivery screen, cargo-bike versus van
last-mile comparison, urban consolidation-centre benefit, construction
logistics for large Riyadh-style mega-projects (truck trips, gate/bay
scheduling, concrete-pour fleets, peak traffic impact), and municipal
waste-collection routing estimates.

Saudi-context notes are assumptions, not asserted rules: congested
average speeds, superblock circuity, summer-heat derating / rider-heat
flags, and delivery windows that avoid peaks must all be replaced with
the operator's / authority's actual conditions for any real scheme.
Drone results in particular are labelled speculative throughout: they
say nothing about airspace approval, licensing, or safety certification.
"""
import math

__all__ = [
    "dark_store_delivery_radius", "dark_store_catchment",
    "dark_stores_needed", "dark_store_throughput",
    "drone_delivery_screen", "drone_fleet_needed",
    "cargo_bike_vs_van",
    "consolidation_centre_benefit",
    "construction_truck_trips", "construction_truck_schedule",
    "concrete_pour_logistics", "construction_traffic_impact",
    "waste_generation", "waste_collection_estimate",
    "transfer_station_benefit", "container_collection_frequency",
]

SPECULATIVE_LABEL = ("SPECULATIVE screen only -- not an airspace, licensing, "
                     "or safety approval; verify current Saudi regulation "
                     "and operator certification before any use")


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


def _circuity(name, value):
    value = _finite(name, value)
    if value < 1.0:
        raise ValueError(f"{name} must be >= 1")
    return value


def _ceil_eps(x):
    """Ceiling tolerant of float dust at exact fits (2.0000000001 -> 2)."""
    return math.ceil(x - 1e-9) if x > 0 else 0


# --------------------------------------------------------------- dark stores
def dark_store_delivery_radius(promise_min, prep_min=5.0, handover_min=3.0,
                               rider_speed_kmh=28.0, circuity_factor=1.3):
    """Straight-line delivery radius implied by a delivery-time promise.

    Assumptions: the promise is order-to-door; picking/packing
    (``prep_min``, default 5) and doorstep handover (default 3) come off
    the top; the rider then travels one-way at a constant congested
    average speed (default 28 km/h, a Riyadh-peak placeholder) over road
    distance = straight-line distance x ``circuity_factor`` (default 1.3
    for a superblock grid).  No batching of multiple orders per trip --
    batching stretches effective radius per order but delays each drop.
    A promise no longer than prep + handover leaves no travel time and
    a radius of exactly zero.
    """
    promise_min = _positive("promise_min", promise_min)
    prep_min = _nonnegative("prep_min", prep_min)
    handover_min = _nonnegative("handover_min", handover_min)
    speed = _positive("rider_speed_kmh", rider_speed_kmh)
    circuity = _circuity("circuity_factor", circuity_factor)
    travel_min = max(0.0, promise_min - prep_min - handover_min)
    road_km = speed * travel_min / 60.0
    radius_km = road_km / circuity
    return {"travel_budget_min": round(travel_min, 3),
            "road_distance_km": round(road_km, 3),
            "radius_km": round(radius_km, 3),
            "catchment_area_km2": round(math.pi * radius_km ** 2, 3)}


def dark_store_catchment(radius_km, population_density_per_km2,
                         orders_per_1000_pop_per_day=8.0,
                         capture_share=0.25):
    """Population and order demand inside a circular dark-store catchment.

    Assumptions: uniform density over the circle (real catchments follow
    the road network and competitor locations); default demand of 8
    quick-commerce orders per 1,000 residents per day at a 25% capture
    share are placeholders spanning typical operator claims -- calibrate
    from order history, and expect strong day-of-week / Ramadan /
    payday variation the daily average hides.
    """
    radius_km = _nonnegative("radius_km", radius_km)
    density = _nonnegative("population_density_per_km2",
                           population_density_per_km2)
    rate = _nonnegative("orders_per_1000_pop_per_day",
                        orders_per_1000_pop_per_day)
    capture = _share("capture_share", capture_share)
    area = math.pi * radius_km ** 2
    population = area * density
    market_orders = population / 1000.0 * rate
    return {"catchment_area_km2": round(area, 3),
            "population": round(population, 1),
            "market_orders_per_day": round(market_orders, 2),
            "captured_orders_per_day": round(market_orders * capture, 2)}


def dark_stores_needed(city_area_km2, radius_km, overlap_factor=1.25):
    """Dark stores to tile a service area with circular catchments.

    Assumptions: ``overlap_factor`` (default 1.25, must be >= 1) inflates
    the naive area ratio for circle-packing gaps, overlap needed so
    edge customers stay inside the time promise, and unusable land
    (wadis, compounds, highways).  It is a coverage count, not a
    profitability count -- check each store against
    :func:`dark_store_catchment` demand and :func:`dark_store_throughput`.
    """
    area = _nonnegative("city_area_km2", city_area_km2)
    radius_km = _positive("radius_km", radius_km)
    overlap = _finite("overlap_factor", overlap_factor)
    if overlap < 1.0:
        raise ValueError("overlap_factor must be >= 1")
    if area == 0:
        return 0
    return _ceil_eps(area * overlap / (math.pi * radius_km ** 2))


def dark_store_throughput(pickers, pick_min_per_order, riders,
                          round_trip_min, shift_h=10.0, utilization=0.85):
    """Orders per shift a dark store can fulfil: pickers vs riders.

    Assumptions: each order is picked by one picker in
    ``pick_min_per_order`` and delivered on one rider round trip of
    ``round_trip_min`` (out, handover, back -- no batching);
    ``utilization`` (default 0.85) discounts breaks, prayer-time and
    peak-bunching slack over the shift.  The smaller of the two
    capacities governs and is named as the bottleneck; adding the
    non-bottleneck resource changes nothing, which the tests pin down.
    """
    pickers = _count("pickers", pickers)
    pick_min = _positive("pick_min_per_order", pick_min_per_order)
    riders = _count("riders", riders)
    round_trip_min = _positive("round_trip_min", round_trip_min)
    shift_h = _positive("shift_h", shift_h)
    util = _finite("utilization", utilization)
    if not 0.0 < util <= 1.0:
        raise ValueError("utilization must be in (0, 1]")
    minutes = shift_h * 60.0 * util
    pick_capacity = pickers * minutes / pick_min
    rider_capacity = riders * minutes / round_trip_min
    bottleneck = ("pickers" if pick_capacity < rider_capacity else
                  "riders" if rider_capacity < pick_capacity else "balanced")
    return {"pick_capacity_orders": round(pick_capacity, 2),
            "rider_capacity_orders": round(rider_capacity, 2),
            "orders_per_shift": round(min(pick_capacity, rider_capacity), 2),
            "bottleneck": bottleneck}


# --------------------------------------------------------------------- drone
def drone_delivery_screen(distance_km, payload_kg, max_payload_kg=2.5,
                          cruise_speed_kmh=60.0, max_range_km=20.0,
                          reserve_km=2.0, load_min=3.0, unload_min=2.0,
                          temperature_c=40.0, wind_kmh=10.0,
                          max_wind_kmh=35.0, max_temperature_c=50.0):
    """SPECULATIVE screen: could a delivery drone make this round trip?

    This is a physics/energy sanity screen only -- see
    ``SPECULATIVE_LABEL`` in the result.  It asserts nothing about
    Saudi airspace approval, licensing, beyond-visual-line-of-sight
    permission, or safety certification, all of which govern in reality.

    Assumptions (all placeholders to replace with a specific aircraft's
    tested data): ``max_range_km`` is the still-air, zero-payload,
    35 degC range; usable range is derated by payload
    (``1 - 0.30 * payload / max_payload``), by heat above 35 degC
    (-1%/degC, floored at 50% -- Saudi summer afternoons bite), and by
    wind (``1 - 0.5 * wind / max_wind``).  The aircraft must fly out
    and back plus ``reserve_km``; cruise speed is constant and ground
    speed is not wind-adjusted (optimistic).  Payload over the limit,
    wind over ``max_wind_kmh``, or temperature over
    ``max_temperature_c`` fail the screen outright.
    """
    distance_km = _nonnegative("distance_km", distance_km)
    payload_kg = _nonnegative("payload_kg", payload_kg)
    max_payload_kg = _positive("max_payload_kg", max_payload_kg)
    speed = _positive("cruise_speed_kmh", cruise_speed_kmh)
    max_range_km = _positive("max_range_km", max_range_km)
    reserve_km = _nonnegative("reserve_km", reserve_km)
    load_min = _nonnegative("load_min", load_min)
    unload_min = _nonnegative("unload_min", unload_min)
    temperature_c = _finite("temperature_c", temperature_c)
    wind_kmh = _nonnegative("wind_kmh", wind_kmh)
    max_wind_kmh = _positive("max_wind_kmh", max_wind_kmh)
    max_temperature_c = _finite("max_temperature_c", max_temperature_c)

    payload_factor = 1.0 - 0.30 * min(1.0, payload_kg / max_payload_kg)
    heat_factor = max(0.50, 1.0 - 0.01 * max(0.0, temperature_c - 35.0))
    wind_factor = 1.0 - 0.5 * min(1.0, wind_kmh / max_wind_kmh)
    effective_range = max_range_km * payload_factor * heat_factor \
        * wind_factor
    required_km = 2.0 * distance_km + reserve_km
    reasons = []
    if payload_kg > max_payload_kg:
        reasons.append("payload exceeds max_payload_kg")
    if wind_kmh > max_wind_kmh:
        reasons.append("wind exceeds max_wind_kmh")
    if temperature_c > max_temperature_c:
        reasons.append("temperature exceeds max_temperature_c")
    if required_km > effective_range:
        reasons.append("round trip + reserve exceeds derated range")
    one_way_min = 60.0 * distance_km / speed
    return {"speculative": True, "label": SPECULATIVE_LABEL,
            "feasible": not reasons, "reasons": reasons,
            "effective_range_km": round(effective_range, 3),
            "required_range_km": round(required_km, 3),
            "range_margin_km": round(effective_range - required_km, 3),
            "delivery_time_min": round(load_min + one_way_min
                                       + unload_min, 3),
            "cycle_time_min": round(load_min + 2.0 * one_way_min
                                    + unload_min, 3)}


def drone_fleet_needed(orders_per_h, cycle_time_min, availability=0.8,
                       utilization=0.85):
    """SPECULATIVE: drones to sustain an order rate (Little's law).

    Assumptions: one parcel per flight; ``availability`` (default 0.8)
    discounts charging, maintenance and weather holds;
    ``utilization`` (default 0.85) leaves dispatch slack.  See
    :func:`drone_delivery_screen` for the speculative labelling.
    """
    orders_per_h = _nonnegative("orders_per_h", orders_per_h)
    cycle_time_min = _positive("cycle_time_min", cycle_time_min)
    availability = _finite("availability", availability)
    utilization = _finite("utilization", utilization)
    for name, v in (("availability", availability),
                    ("utilization", utilization)):
        if not 0.0 < v <= 1.0:
            raise ValueError(f"{name} must be in (0, 1]")
    exact = orders_per_h * cycle_time_min / 60.0 \
        / (availability * utilization)
    return _ceil_eps(exact)


# --------------------------------------------------------- cargo bike vs van
def _mode_estimate(stops, parcels, area_km2, stem_km, capacity_parcels,
                   speed_kmh, service_min_per_stop, circuity,
                   cost_per_km_sar, labour_sar_per_h, co2_kg_per_km):
    trips = _ceil_eps(parcels / capacity_parcels) if parcels else 0
    # Local tour: Beardwood-Halton-Hammersley 0.712*sqrt(n*A), split over
    # trips (sub-areas sum back to the same total); stem repeats per trip.
    local_km = 0.712 * math.sqrt(stops * area_km2) * circuity
    total_km = trips * 2.0 * stem_km + (local_km if trips else 0.0)
    drive_h = total_km / speed_kmh
    service_h = stops * service_min_per_stop / 60.0
    labour_h = drive_h + service_h
    return {"trips": trips, "total_km": round(total_km, 3),
            "labour_h": round(labour_h, 3),
            "cost_sar": round(total_km * cost_per_km_sar
                              + labour_h * labour_sar_per_h, 2),
            "co2_kg": round(total_km * co2_kg_per_km, 3)}


def cargo_bike_vs_van(stops, parcels, area_km2, stem_km,
                      max_parcel_kg=5.0, temperature_c=38.0,
                      bike_capacity_parcels=30, van_capacity_parcels=120,
                      bike_max_parcel_kg=25.0, bike_max_stem_km=8.0,
                      bike_speed_kmh=16.0, van_speed_kmh=28.0,
                      bike_service_min=3.0, van_service_min=5.0,
                      bike_circuity=1.15, van_circuity=1.3,
                      bike_cost_per_km_sar=0.35, van_cost_per_km_sar=1.80,
                      bike_labour_sar_per_h=30.0,
                      van_labour_sar_per_h=40.0,
                      bike_co2_kg_per_km=0.01, van_co2_kg_per_km=0.25):
    """Compare e-cargo-bike and van for one delivery round / day's drops.

    Assumptions (placeholders -- calibrate): local route length by the
    Beardwood-Halton-Hammersley estimate ``0.712*sqrt(stops*area)`` times
    a mode circuity (bike 1.15 -- cut-throughs, no parking search; van
    1.3 superblock grid); each trip also drives the depot ``stem_km``
    out and back; trips = ceil(parcels / capacity) (bike 30, van 120);
    speeds 16 vs 28 km/h and stop service 3 vs 5 min (van parking /
    compound-gate delays); vehicle costs SAR 0.35 vs 1.80/km, labour
    SAR 30 vs 40/h, CO2 0.01 (e-bike electricity) vs 0.25 kg/km.
    A bike is screened out if the heaviest parcel exceeds
    ``bike_max_parcel_kg`` or the stem exceeds ``bike_max_stem_km``
    (range / rider endurance); at ``temperature_c`` >= 45 the bike is
    flagged ``heat_risk: high`` -- Saudi summer midday riding needs a
    heat plan, shorter shifts or night windows, which this cost screen
    does not price.  ``winner_by_cost`` compares feasible modes only.
    """
    stops = _count("stops", stops)
    parcels = _nonnegative("parcels", parcels)
    area_km2 = _nonnegative("area_km2", area_km2)
    stem_km = _nonnegative("stem_km", stem_km)
    max_parcel_kg = _nonnegative("max_parcel_kg", max_parcel_kg)
    temperature_c = _finite("temperature_c", temperature_c)
    bike_cap = _positive("bike_capacity_parcels", bike_capacity_parcels)
    van_cap = _positive("van_capacity_parcels", van_capacity_parcels)
    bike_max_parcel_kg = _positive("bike_max_parcel_kg", bike_max_parcel_kg)
    bike_max_stem_km = _nonnegative("bike_max_stem_km", bike_max_stem_km)
    for name, v in (("bike_speed_kmh", bike_speed_kmh),
                    ("van_speed_kmh", van_speed_kmh)):
        _positive(name, v)
    for name, v in (("bike_service_min", bike_service_min),
                    ("van_service_min", van_service_min),
                    ("bike_cost_per_km_sar", bike_cost_per_km_sar),
                    ("van_cost_per_km_sar", van_cost_per_km_sar),
                    ("bike_labour_sar_per_h", bike_labour_sar_per_h),
                    ("van_labour_sar_per_h", van_labour_sar_per_h),
                    ("bike_co2_kg_per_km", bike_co2_kg_per_km),
                    ("van_co2_kg_per_km", van_co2_kg_per_km)):
        _nonnegative(name, v)
    bike_circuity = _circuity("bike_circuity", bike_circuity)
    van_circuity = _circuity("van_circuity", van_circuity)

    bike = _mode_estimate(stops, parcels, area_km2, stem_km, bike_cap,
                          bike_speed_kmh, bike_service_min, bike_circuity,
                          bike_cost_per_km_sar, bike_labour_sar_per_h,
                          bike_co2_kg_per_km)
    van = _mode_estimate(stops, parcels, area_km2, stem_km, van_cap,
                         van_speed_kmh, van_service_min, van_circuity,
                         van_cost_per_km_sar, van_labour_sar_per_h,
                         van_co2_kg_per_km)
    bike_reasons = []
    if max_parcel_kg > bike_max_parcel_kg:
        bike_reasons.append("heaviest parcel exceeds bike limit")
    if stem_km > bike_max_stem_km:
        bike_reasons.append("stem exceeds bike range/endurance limit")
    bike["feasible"] = not bike_reasons
    bike["infeasible_reasons"] = bike_reasons
    bike["heat_risk"] = ("high" if temperature_c >= 45.0 else
                         "moderate" if temperature_c >= 40.0 else "low")
    van["feasible"] = True
    van["infeasible_reasons"] = []
    if bike["feasible"] and bike["cost_sar"] < van["cost_sar"]:
        winner = "cargo_bike"
    elif bike["feasible"] and bike["cost_sar"] == van["cost_sar"]:
        winner = "tie"
    else:
        winner = "van"
    return {"cargo_bike": bike, "van": van, "winner_by_cost": winner,
            "cost_saving_sar": round(abs(van["cost_sar"]
                                         - bike["cost_sar"]), 2),
            "co2_saving_kg_if_bike": round(van["co2_kg"] - bike["co2_kg"], 3)}


# ------------------------------------------------------ consolidation centre
def consolidation_centre_benefit(daily_parcels, participation_share=1.0,
                                 parcels_per_direct_vehicle=40,
                                 parcels_per_trunk_vehicle=200,
                                 parcels_per_last_mile_vehicle=60,
                                 direct_round_trip_km=30.0,
                                 trunk_round_trip_km=24.0,
                                 last_mile_round_trip_km=12.0,
                                 direct_cost_per_km_sar=1.80,
                                 trunk_cost_per_km_sar=2.50,
                                 last_mile_cost_per_km_sar=1.20,
                                 handling_cost_per_parcel_sar=1.50,
                                 direct_co2_kg_per_km=0.25,
                                 trunk_co2_kg_per_km=0.60,
                                 last_mile_co2_kg_per_km=0.15):
    """Benefit of routing deliveries through an urban consolidation centre.

    Assumptions: without the centre every parcel arrives on a direct
    vehicle (default 40 parcels, 30 km round trip into the district);
    the participating share instead arrives on fuller trunk vehicles to
    the centre (200 parcels, 24 km, staying out of the centre) and
    leaves on well-loaded last-mile vehicles (60 parcels, 12 km).
    Trip counts are ceilings per leg; non-participating parcels keep
    travelling direct.  Costs are vehicle-km costs plus a per-parcel
    handling charge on participating parcels only.  The headline city
    benefit is ``centre_vehicle_km``: direct km into the district
    before, versus last-mile km only after (trunk km excluded).
    ``breakeven_handling_sar_per_parcel`` is the handling charge at
    which total cost is unchanged -- negative means consolidation
    loses money even with free handling.  Defaults are placeholders;
    real schemes live or die on participation share and handling cost.
    """
    daily_parcels = _nonnegative("daily_parcels", daily_parcels)
    participation = _share("participation_share", participation_share)
    caps = {}
    for name, v in (("parcels_per_direct_vehicle",
                     parcels_per_direct_vehicle),
                    ("parcels_per_trunk_vehicle", parcels_per_trunk_vehicle),
                    ("parcels_per_last_mile_vehicle",
                     parcels_per_last_mile_vehicle)):
        caps[name] = _positive(name, v)
    kms = {}
    for name, v in (("direct_round_trip_km", direct_round_trip_km),
                    ("trunk_round_trip_km", trunk_round_trip_km),
                    ("last_mile_round_trip_km", last_mile_round_trip_km),
                    ("direct_cost_per_km_sar", direct_cost_per_km_sar),
                    ("trunk_cost_per_km_sar", trunk_cost_per_km_sar),
                    ("last_mile_cost_per_km_sar", last_mile_cost_per_km_sar),
                    ("handling_cost_per_parcel_sar",
                     handling_cost_per_parcel_sar),
                    ("direct_co2_kg_per_km", direct_co2_kg_per_km),
                    ("trunk_co2_kg_per_km", trunk_co2_kg_per_km),
                    ("last_mile_co2_kg_per_km", last_mile_co2_kg_per_km)):
        kms[name] = _nonnegative(name, v)

    participating = daily_parcels * participation
    remaining_direct = daily_parcels - participating

    def trips(parcels, capacity):
        return _ceil_eps(parcels / capacity) if parcels else 0

    direct_before = trips(daily_parcels, caps["parcels_per_direct_vehicle"])
    direct_after = trips(remaining_direct,
                         caps["parcels_per_direct_vehicle"])
    trunk_trips = trips(participating, caps["parcels_per_trunk_vehicle"])
    last_trips = trips(participating,
                       caps["parcels_per_last_mile_vehicle"])

    km_before = direct_before * kms["direct_round_trip_km"]
    centre_km_before = km_before
    direct_km_after = direct_after * kms["direct_round_trip_km"]
    trunk_km = trunk_trips * kms["trunk_round_trip_km"]
    last_km = last_trips * kms["last_mile_round_trip_km"]
    km_after = direct_km_after + trunk_km + last_km
    centre_km_after = direct_km_after + last_km

    cost_before = km_before * kms["direct_cost_per_km_sar"]
    transport_after = (direct_km_after * kms["direct_cost_per_km_sar"]
                       + trunk_km * kms["trunk_cost_per_km_sar"]
                       + last_km * kms["last_mile_cost_per_km_sar"])
    handling = participating * kms["handling_cost_per_parcel_sar"]
    cost_after = transport_after + handling
    co2_before = km_before * kms["direct_co2_kg_per_km"]
    co2_after = (direct_km_after * kms["direct_co2_kg_per_km"]
                 + trunk_km * kms["trunk_co2_kg_per_km"]
                 + last_km * kms["last_mile_co2_kg_per_km"])
    breakeven = ((cost_before - transport_after) / participating
                 if participating else None)
    return {
        "participating_parcels": round(participating, 2),
        "trips_before": direct_before,
        "trips_after": direct_after + trunk_trips + last_trips,
        "direct_trips_after": direct_after, "trunk_trips": trunk_trips,
        "last_mile_trips": last_trips,
        "vehicle_km_before": round(km_before, 3),
        "vehicle_km_after": round(km_after, 3),
        "vehicle_km_saving": round(km_before - km_after, 3),
        "centre_vehicle_km_before": round(centre_km_before, 3),
        "centre_vehicle_km_after": round(centre_km_after, 3),
        "centre_vehicle_km_saving_pct": round(
            100.0 * (centre_km_before - centre_km_after)
            / centre_km_before, 2) if centre_km_before else 0.0,
        "cost_before_sar": round(cost_before, 2),
        "cost_after_sar": round(cost_after, 2),
        "net_saving_sar": round(cost_before - cost_after, 2),
        "co2_before_kg": round(co2_before, 3),
        "co2_after_kg": round(co2_after, 3),
        "breakeven_handling_sar_per_parcel":
            round(breakeven, 3) if breakeven is not None else None,
    }


# ------------------------------------------------------- construction logistics
def construction_truck_trips(material_quantity, truck_capacity,
                             wastage_factor=1.05, working_days=1,
                             peak_hour_share=0.15):
    """Truck loads for a quantity of construction material.

    Assumptions: ``material_quantity`` and ``truck_capacity`` share
    units (m3 of spoil / concrete, tonnes of aggregate -- caller keeps
    them consistent); ``wastage_factor`` (default 1.05, must be >= 1)
    inflates for bulking, spillage and over-order; loads are a ceiling
    (a part load still sends a truck); each load is two movements
    (arrive + depart); ``peak_hour_share`` (default 0.15) of daily
    loads arrive in the peak hour -- on Riyadh mega-projects the
    binding constraint is usually the booked gate slot, not the day
    total, see :func:`construction_truck_schedule`.
    """
    quantity = _nonnegative("material_quantity", material_quantity)
    capacity = _positive("truck_capacity", truck_capacity)
    wastage = _finite("wastage_factor", wastage_factor)
    if wastage < 1.0:
        raise ValueError("wastage_factor must be >= 1")
    working_days = _positive("working_days", working_days)
    peak_share = _share("peak_hour_share", peak_hour_share)
    loads = _ceil_eps(quantity * wastage / capacity) if quantity else 0
    loads_per_day = loads / working_days
    return {"total_loads": loads,
            "loads_per_day": round(loads_per_day, 3),
            "movements_per_day": round(2.0 * loads_per_day, 3),
            "peak_hour_loads": round(loads_per_day * peak_share, 3),
            "peak_hour_movements": round(2.0 * loads_per_day
                                         * peak_share, 3)}


def construction_truck_schedule(loads_per_day, delivery_window_h=10.0,
                                gates=2, gate_service_min=4.0,
                                unloading_bays=4, unloading_min=30.0,
                                target_utilization=0.85):
    """Can the site gate + unloading bays absorb a day's truck loads?

    Assumptions: loads are booked evenly over ``delivery_window_h``
    (default 10 h -- e.g. a window avoiding the morning/evening peaks
    and any truck-restriction hours; use the project's actual permit
    conditions, this function asserts none); each load occupies a gate
    for ``gate_service_min`` (check-in / inspection) and an unloading
    bay for ``unloading_min``; capacities are discounted by
    ``target_utilization`` (default 0.85) for late / bunched arrivals.
    ``slot_interval_min`` is the even headway between booked arrivals;
    if required rate exceeds the bottleneck capacity the fluid backlog
    at window end and its clearance time (arrivals stopped) are given.
    """
    loads_per_day = _nonnegative("loads_per_day", loads_per_day)
    window = _positive("delivery_window_h", delivery_window_h)
    gates = _count("gates", gates, minimum=1)
    gate_service_min = _positive("gate_service_min", gate_service_min)
    bays = _count("unloading_bays", unloading_bays, minimum=1)
    unloading_min = _positive("unloading_min", unloading_min)
    util = _finite("target_utilization", target_utilization)
    if not 0.0 < util <= 1.0:
        raise ValueError("target_utilization must be in (0, 1]")
    required_per_h = loads_per_day / window
    gate_capacity = gates * 60.0 / gate_service_min * util
    bay_capacity = bays * 60.0 / unloading_min * util
    bottleneck_capacity = min(gate_capacity, bay_capacity)
    bottleneck = ("gates" if gate_capacity < bay_capacity else
                  "unloading_bays" if bay_capacity < gate_capacity
                  else "balanced")
    max_loads = bottleneck_capacity * window
    backlog = max(0.0, loads_per_day - max_loads)
    return {"required_arrivals_per_h": round(required_per_h, 3),
            "gate_capacity_per_h": round(gate_capacity, 3),
            "bay_capacity_per_h": round(bay_capacity, 3),
            "bottleneck": bottleneck,
            "feasible": bool(required_per_h <= bottleneck_capacity),
            "max_loads_in_window": round(max_loads, 2),
            "slot_interval_min": round(60.0 * window / loads_per_day, 3)
            if loads_per_day else None,
            "backlog_at_window_end_loads": round(backlog, 3),
            "clearance_min_after_window": round(
                60.0 * backlog / bottleneck_capacity, 3)
            if bottleneck_capacity else None}


def concrete_pour_logistics(pour_volume_m3, mixer_capacity_m3=8.0,
                            pour_rate_m3_per_h=60.0, round_trip_min=90.0,
                            loading_min=15.0, washout_min=10.0,
                            temperature_c=38.0, fleet_available=None):
    """Mixer-truck fleet to sustain a continuous concrete pour.

    Assumptions: mixers cycle through loading + round trip (batching
    plant to site and back, including discharge wait) + washout;
    Little's law gives trucks in cycle = arrival rate x cycle time,
    with arrival rate = pour rate / mixer capacity; fleet is that
    ceiling (a fractional truck cannot be hired).  In Saudi summer
    heat a pour at ``temperature_c`` >= 40 is flagged
    ``heat_caution`` -- evaporation / slump loss and night-pour
    scheduling are project decisions this screen only prompts.
    ``fleet_available`` optionally checks a hired fleet for continuity:
    a short fleet caps the achievable pour rate proportionally.
    """
    volume = _nonnegative("pour_volume_m3", pour_volume_m3)
    capacity = _positive("mixer_capacity_m3", mixer_capacity_m3)
    pour_rate = _positive("pour_rate_m3_per_h", pour_rate_m3_per_h)
    round_trip_min = _nonnegative("round_trip_min", round_trip_min)
    loading_min = _nonnegative("loading_min", loading_min)
    washout_min = _nonnegative("washout_min", washout_min)
    temperature_c = _finite("temperature_c", temperature_c)
    cycle_min = loading_min + round_trip_min + washout_min
    if cycle_min <= 0:
        raise ValueError("cycle time (loading+round trip+washout) must be > 0")
    arrivals_per_h = pour_rate / capacity
    mixers_needed = _ceil_eps(arrivals_per_h * cycle_min / 60.0) \
        if volume else 0
    result = {"total_loads": _ceil_eps(volume / capacity) if volume else 0,
              "pour_duration_h": round(volume / pour_rate, 3),
              "arrivals_per_h": round(arrivals_per_h, 3),
              "arrival_interval_min": round(60.0 / arrivals_per_h, 3),
              "cycle_time_min": round(cycle_min, 3),
              "mixers_needed": mixers_needed,
              "heat_caution": bool(temperature_c >= 40.0)}
    if fleet_available is not None:
        fleet = _count("fleet_available", fleet_available)
        achievable = fleet * capacity * 60.0 / cycle_min
        result["fleet_available"] = fleet
        result["continuous_pour_feasible"] = bool(fleet >= mixers_needed)
        result["achievable_pour_rate_m3_per_h"] = round(
            min(pour_rate, achievable), 3)
    return result


def construction_traffic_impact(loads_per_day, background_veh_per_h,
                                capacity_pc_per_h, peak_hour_share=0.15,
                                truck_pce=2.5):
    """Peak-hour traffic impact of construction trucks on an access road.

    Assumptions: peak construction movements (arrive + depart) are
    ``2 * loads_per_day * peak_hour_share`` trucks/h, converted at
    ``truck_pce`` passenger-car equivalents (default 2.5, matching
    ``freight.pce_factor`` for a combination truck on the level);
    background flow is already in veh/h treated as pc/h.  Volume /
    capacity ratios are reported before and after -- a screening
    ratio, not a junction capacity analysis.
    """
    loads_per_day = _nonnegative("loads_per_day", loads_per_day)
    background = _nonnegative("background_veh_per_h", background_veh_per_h)
    capacity = _positive("capacity_pc_per_h", capacity_pc_per_h)
    peak_share = _share("peak_hour_share", peak_hour_share)
    pce = _positive("truck_pce", truck_pce)
    peak_trucks = 2.0 * loads_per_day * peak_share
    added_pc = peak_trucks * pce
    return {"peak_truck_movements_per_h": round(peak_trucks, 3),
            "added_pc_per_h": round(added_pc, 3),
            "vc_before": round(background / capacity, 4),
            "vc_after": round((background + added_pc) / capacity, 4),
            "vc_increase": round(added_pc / capacity, 4)}


# ------------------------------------------------------------- waste routing
def waste_generation(population, kg_per_capita_per_day=1.4,
                     collection_share=0.95, seasonal_factor=1.0):
    """Municipal waste tonnage from population.

    Assumptions: default 1.4 kg/capita/day generated and 95% collected
    are placeholders spanning published Gulf-city ranges -- replace
    with the municipality's weighbridge data; ``seasonal_factor``
    (default 1.0) lets the caller model Ramadan / Eid / summer peaks
    explicitly rather than this module asserting their size.
    """
    population = _nonnegative("population", population)
    rate = _nonnegative("kg_per_capita_per_day", kg_per_capita_per_day)
    share = _share("collection_share", collection_share)
    seasonal = _positive("seasonal_factor", seasonal_factor)
    generated_t = population * rate * seasonal / 1000.0
    return {"generated_tonnes_per_day": round(generated_t, 3),
            "collected_tonnes_per_day": round(generated_t * share, 3)}


def waste_collection_estimate(stops, area_km2, waste_tonnes,
                              truck_capacity_t=10.0, fill_factor=0.9,
                              service_min_per_stop=1.5,
                              collection_speed_kmh=18.0,
                              haul_distance_km=15.0, unload_min=20.0,
                              circuity_factor=1.3, shift_h=8.0,
                              utilization=0.85):
    """Collection routing estimate: loads, km, hours, trucks per shift.

    Assumptions: stops (containers / collection points) spread over
    ``area_km2``; collection route length by Beardwood-Halton-
    Hammersley ``0.712*sqrt(stops*area)`` x circuity (default 1.3);
    loads = ceil(tonnes / (capacity x fill factor)); each load hauls
    ``haul_distance_km`` each way to transfer / disposal and spends
    ``unload_min`` tipping; collection driving at 18 km/h average
    (stop-start), haul driving at the same speed unless the caller
    folds a faster haul into a shorter effective distance -- a stated
    simplification.  Trucks needed = total work hours / (shift x
    utilization), ceiling.  One shift collects the day's waste.
    """
    stops = _count("stops", stops)
    area_km2 = _nonnegative("area_km2", area_km2)
    waste_tonnes = _nonnegative("waste_tonnes", waste_tonnes)
    capacity = _positive("truck_capacity_t", truck_capacity_t)
    fill = _finite("fill_factor", fill_factor)
    if not 0.0 < fill <= 1.0:
        raise ValueError("fill_factor must be in (0, 1]")
    service_min = _nonnegative("service_min_per_stop", service_min_per_stop)
    speed = _positive("collection_speed_kmh", collection_speed_kmh)
    haul_km = _nonnegative("haul_distance_km", haul_distance_km)
    unload_min = _nonnegative("unload_min", unload_min)
    circuity = _circuity("circuity_factor", circuity_factor)
    shift_h = _positive("shift_h", shift_h)
    util = _finite("utilization", utilization)
    if not 0.0 < util <= 1.0:
        raise ValueError("utilization must be in (0, 1]")

    loads = _ceil_eps(waste_tonnes / (capacity * fill)) if waste_tonnes else 0
    collection_km = 0.712 * math.sqrt(stops * area_km2) * circuity \
        if stops else 0.0
    haul_total_km = loads * 2.0 * haul_km
    total_km = collection_km + haul_total_km
    drive_h = total_km / speed
    service_h = stops * service_min / 60.0
    unload_h = loads * unload_min / 60.0
    work_h = drive_h + service_h + unload_h
    trucks = _ceil_eps(work_h / (shift_h * util)) if work_h else 0
    return {"loads": loads,
            "collection_km": round(collection_km, 3),
            "haul_km": round(haul_total_km, 3),
            "total_km": round(total_km, 3),
            "drive_h": round(drive_h, 3), "service_h": round(service_h, 3),
            "unload_h": round(unload_h, 3),
            "total_work_h": round(work_h, 3), "trucks_needed": trucks,
            "stops_per_truck": round(stops / trucks, 2) if trucks else None,
            "tonnes_per_truck": round(waste_tonnes / trucks, 3)
            if trucks else None}


def transfer_station_benefit(waste_tonnes_per_day,
                             collection_capacity_t=10.0,
                             bulk_capacity_t=25.0,
                             direct_haul_km=40.0, transfer_haul_km=10.0,
                             bulk_haul_km=35.0,
                             collection_cost_per_km_sar=3.0,
                             bulk_cost_per_km_sar=4.0,
                             handling_cost_per_tonne_sar=15.0):
    """Direct haul to disposal vs via a transfer station with bulk haul.

    Assumptions: distances are one-way from the collection area;
    collection trucks either haul direct (round trip 2 x
    ``direct_haul_km`` per load) or tip at a transfer station
    (2 x ``transfer_haul_km``), from where bulk vehicles
    (``bulk_capacity_t``) haul 2 x ``bulk_haul_km``; handling is charged
    per tonne at the station.  Only the haul legs are compared --
    collection-route km inside the district is identical either way
    and excluded.  ``breakeven_handling_sar_per_tonne`` is the handling
    charge at which costs tie (negative: transfer loses even free).
    """
    tonnes = _nonnegative("waste_tonnes_per_day", waste_tonnes_per_day)
    coll_cap = _positive("collection_capacity_t", collection_capacity_t)
    bulk_cap = _positive("bulk_capacity_t", bulk_capacity_t)
    vals = {}
    for name, v in (("direct_haul_km", direct_haul_km),
                    ("transfer_haul_km", transfer_haul_km),
                    ("bulk_haul_km", bulk_haul_km),
                    ("collection_cost_per_km_sar",
                     collection_cost_per_km_sar),
                    ("bulk_cost_per_km_sar", bulk_cost_per_km_sar),
                    ("handling_cost_per_tonne_sar",
                     handling_cost_per_tonne_sar)):
        vals[name] = _nonnegative(name, v)
    coll_loads = _ceil_eps(tonnes / coll_cap) if tonnes else 0
    bulk_loads = _ceil_eps(tonnes / bulk_cap) if tonnes else 0
    km_direct = coll_loads * 2.0 * vals["direct_haul_km"]
    km_transfer = (coll_loads * 2.0 * vals["transfer_haul_km"]
                   + bulk_loads * 2.0 * vals["bulk_haul_km"])
    cost_direct = km_direct * vals["collection_cost_per_km_sar"]
    transport_transfer = (
        coll_loads * 2.0 * vals["transfer_haul_km"]
        * vals["collection_cost_per_km_sar"]
        + bulk_loads * 2.0 * vals["bulk_haul_km"]
        * vals["bulk_cost_per_km_sar"])
    cost_transfer = transport_transfer \
        + tonnes * vals["handling_cost_per_tonne_sar"]
    return {"collection_loads": coll_loads, "bulk_loads": bulk_loads,
            "haul_km_direct": round(km_direct, 3),
            "haul_km_via_transfer": round(km_transfer, 3),
            "cost_direct_sar": round(cost_direct, 2),
            "cost_via_transfer_sar": round(cost_transfer, 2),
            "net_saving_sar": round(cost_direct - cost_transfer, 2),
            "breakeven_handling_sar_per_tonne": round(
                (cost_direct - transport_transfer) / tonnes, 3)
            if tonnes else None}


def container_collection_frequency(container_capacity_l,
                                   waste_l_per_day, fill_threshold=0.85,
                                   max_storage_days=3.0):
    """How often a waste container must be emptied before it overflows.

    Assumptions: waste accumulates linearly at ``waste_l_per_day``;
    collection is triggered at ``fill_threshold`` (default 85% full,
    leaving headroom for a missed / delayed round); in Saudi summer
    heat stored waste is also capped at ``max_storage_days``
    (default 3, a placeholder for odour / pest control -- use the
    municipality's actual requirement), whichever binds first.
    Collections per week rounds up: a fractional round still sends a
    truck that week.
    """
    capacity = _positive("container_capacity_l", container_capacity_l)
    rate = _positive("waste_l_per_day", waste_l_per_day)
    threshold = _finite("fill_threshold", fill_threshold)
    if not 0.0 < threshold <= 1.0:
        raise ValueError("fill_threshold must be in (0, 1]")
    max_storage = _positive("max_storage_days", max_storage_days)
    days_to_threshold = capacity * threshold / rate
    interval = min(days_to_threshold, max_storage)
    return {"days_to_fill_threshold": round(days_to_threshold, 3),
            "collection_interval_days": round(interval, 3),
            "binding_constraint": ("storage_days"
                                   if max_storage < days_to_threshold
                                   else "fill_threshold"),
            "collections_per_week": _ceil_eps(7.0 / interval)}
