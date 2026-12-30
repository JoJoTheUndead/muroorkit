"""Traffic loading for pavement design screening (Saudi/Gulf context).

Preliminary, educational models only -- NOT a pavement design.  This
module converts traffic (axle loads, truck volumes, growth) into the
loading quantities an AASHTO-style design consumes: equivalent single
axle loads (ESALs), design-lane cumulative traffic ``W18``, truck
factors, remaining life, and two Gulf-specific screens (overloaded
trucks and heat-driven asphalt rutting).  Structural design itself
(layer thicknesses, structural number, mechanistic-empirical distress
prediction) is out of scope and needs local materials, subgrade and
climate inputs plus the governing design guide.

Stated assumptions (calibrate every one with local weigh-in-motion,
classification counts and temperature data):

* Load equivalency follows the classic fourth-power law relative to
  the 80 kN (18 kip) standard single axle: ``LEF = (P / 80)^4``.
  The exponent is exposed because real damage exponents vary by
  distress and pavement type (roughly 3-5); 4 is the screening default,
  not a physical constant.  AASHTO load-equivalency tables also vary
  with structural number and terminal serviceability -- that refinement
  is deliberately not reproduced here.
* Axle groups (tandem/tridem/quad) are modelled as the group load
  shared equally over its axles, each damaging by the fourth-power
  law.  That gives a group reference load of ``80 * k**(3/4)`` kN for
  ``k`` axles and ignores axle-spacing interaction, so group LEFs are
  somewhat conservative versus AASHTO tables.
* Cars are not literally zero-damage, but a 20 kN car axle has
  LEF ~0.004, so design traffic here is built from trucks; add car
  ESALs explicitly via the spectra functions if a study needs them.
* Growth is a constant annual rate compounded over the design period;
  directional and lane distribution factors split two-way traffic to
  the design lane.  Seasonal/monthly truck variation is not modelled.
* Overload and temperature screens use transparent multiplier models
  stated in each docstring; neither is a Saudi regulation, a legal
  axle limit, or a binder specification.

Pure standard library.
"""
import math

__all__ = [
    "STANDARD_AXLE_KN",
    "AXLES_PER_GROUP",
    "axle_lef",
    "group_reference_load_kn",
    "vehicle_esal",
    "truck_factor",
    "axle_spectra_summary",
    "growth_factor",
    "cumulative_esal",
    "lane_distribution_factor",
    "annual_design_lane_esal",
    "design_traffic_w18",
    "overload_damage_multiplier",
    "overload_fleet_multiplier",
    "remaining_life_years",
    "pavement_life_assessment",
    "asphalt_temperature_estimate",
    "rutting_temperature_factor",
    "rutting_screen",
]

#: Standard (reference) single-axle load, kN -- the 18-kip AASHTO axle.
STANDARD_AXLE_KN = 80.0

#: Axles in each recognised axle-group type.
AXLES_PER_GROUP = {"single": 1, "tandem": 2, "tridem": 3, "quad": 4}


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


def _growth_rate(value):
    value = _finite("growth_rate", value)
    if value <= -1.0:
        raise ValueError("growth_rate must be > -1 (traffic cannot "
                         "shrink by 100% or more per year)")
    return value


def _axle_type(name):
    if name not in AXLES_PER_GROUP:
        raise ValueError(
            f"axle_type must be one of {sorted(AXLES_PER_GROUP)}")
    return name


# ------------------------------------------------------- load equivalency

def group_reference_load_kn(axle_type="single", exponent=4.0):
    """Group load (kN) whose LEF is exactly 1 under this module's model.

    Assumption: the group load is shared equally over its ``k`` axles
    and each axle damages as ``(P_axle / 80)^exponent``, so the group
    LEF is ``k * ((P/k)/80)^exponent`` and the LEF-1 load is
    ``80 * k**(1 - 1/exponent)`` -- 80 kN single, ~134.5 kN tandem,
    ~182.3 kN tridem at the default exponent 4.  Axle-spacing
    interaction (which AASHTO tables include) is ignored, making group
    LEFs conservative; pass ``reference_kn`` to :func:`axle_lef` to use
    a table-based reference instead.
    """
    _axle_type(axle_type)
    exponent = _positive("exponent", exponent)
    k = AXLES_PER_GROUP[axle_type]
    return STANDARD_AXLE_KN * k ** (1.0 - 1.0 / exponent)


def axle_lef(load_kn, axle_type="single", exponent=4.0, reference_kn=None):
    """Load equivalency factor of one axle (group): ``(P / P_ref)^n``.

    ``load_kn`` is the total load on the axle group.  The default
    reference is :func:`group_reference_load_kn` (80 kN for a single
    axle, so an 80 kN single axle has LEF exactly 1, a 160 kN single
    axle LEF 16, and a 40 kN single axle LEF 1/16 -- the fourth-power
    law in one line).  ``exponent`` defaults to 4; use ~3-5 to test
    sensitivity to the distress/pavement assumption.  A zero load has
    LEF 0.  This is a screening equivalency, not an AASHTO table value
    (which also depends on structural number and serviceability).
    """
    load_kn = _nonnegative("load_kn", load_kn)
    exponent = _positive("exponent", exponent)
    if reference_kn is None:
        reference_kn = group_reference_load_kn(axle_type, exponent)
    else:
        _axle_type(axle_type)
        reference_kn = _positive("reference_kn", reference_kn)
    return (load_kn / reference_kn) ** exponent


def vehicle_esal(axle_groups, exponent=4.0):
    """ESALs per pass of one vehicle: sum of its axle-group LEFs.

    ``axle_groups`` is an iterable of ``(axle_type, load_kn)`` pairs,
    e.g. a loaded 5-axle semi as ``[("single", 60), ("tandem", 170),
    ("tandem", 170)]`` (steer + two tandems).  An empty iterable is a
    vehicle with no axles and returns 0.0 -- pass real groups for real
    vehicles.  Loads are group totals in kN.
    """
    exponent = _positive("exponent", exponent)
    total = 0.0
    for i, group in enumerate(axle_groups):
        try:
            axle_type, load_kn = group
        except (TypeError, ValueError):
            raise ValueError(
                f"axle_groups[{i}] must be an (axle_type, load_kn) pair"
            ) from None
        total += axle_lef(load_kn, axle_type=axle_type, exponent=exponent)
    return total


def truck_factor(vehicle_classes):
    """Fleet truck factor: mean ESALs per truck, count-weighted.

    ``vehicle_classes`` is an iterable of ``(esal_per_vehicle, count)``
    pairs -- counts may be vehicles/day or shares, only their ratios
    matter.  Example: half the trucks at 1.0 ESAL and half at 3.0 gives
    a truck factor of 2.0.  This single number is what
    :func:`design_traffic_w18` multiplies by truck volume, so a fleet
    with a few very heavy (or overloaded) classes can have a truck
    factor dominated by them -- check with :func:`axle_spectra_summary`
    before trusting an average.
    """
    weighted = 0.0
    total_count = 0.0
    for i, entry in enumerate(vehicle_classes):
        try:
            esal, count = entry
        except (TypeError, ValueError):
            raise ValueError(
                f"vehicle_classes[{i}] must be an "
                "(esal_per_vehicle, count) pair") from None
        esal = _nonnegative(f"vehicle_classes[{i}] esal", esal)
        count = _nonnegative(f"vehicle_classes[{i}] count", count)
        weighted += esal * count
        total_count += count
    if total_count <= 0:
        raise ValueError("vehicle_classes must contain a positive count")
    return weighted / total_count


# ------------------------------------------------------------ axle spectra

def _parse_spectrum(bins):
    """Normalise spectrum bins to (load_kn, count, axle_type) triples."""
    parsed = []
    for i, entry in enumerate(bins):
        try:
            parts = tuple(entry)
        except TypeError:
            raise ValueError(
                f"bins[{i}] must be a (load_kn, count) or "
                "(load_kn, count, axle_type) tuple") from None
        if len(parts) == 2:
            load_kn, count = parts
            axle_type = "single"
        elif len(parts) == 3:
            load_kn, count, axle_type = parts
        else:
            raise ValueError(
                f"bins[{i}] must be a (load_kn, count) or "
                "(load_kn, count, axle_type) tuple")
        load_kn = _nonnegative(f"bins[{i}] load_kn", load_kn)
        count = _nonnegative(f"bins[{i}] count", count)
        _axle_type(axle_type)
        if count > 0:
            parsed.append((load_kn, count, axle_type))
    if not parsed:
        raise ValueError("bins must contain at least one positive count")
    return parsed


def _weighted_percentile(sorted_bins, total_count, pct):
    """Smallest load at which cumulative count reaches ``pct`` of total.

    Bins are treated as point masses at their load (no interpolation
    inside a bin) -- with wide WIM bins, report the bin edges alongside.
    """
    target = pct / 100.0 * total_count
    cumulative = 0.0
    for load_kn, count, _ in sorted_bins:
        cumulative += count
        if cumulative >= target:
            return load_kn
    return sorted_bins[-1][0]  # pragma: no cover - target <= total


def _top_damage_share(parsed, total_count, total_esal, fraction=0.10):
    """Share of total ESAL caused by the heaviest ``fraction`` of axles.

    The boundary bin is prorated by count, so the heaviest 10% of a
    single-bin spectrum causes exactly 10% of the damage.
    """
    if total_esal <= 0:
        return 0.0
    remaining = fraction * total_count
    damage = 0.0
    for load_kn, count, axle_type in sorted(
            parsed, key=lambda b: b[0] / group_reference_load_kn(b[2]),
            reverse=True):
        take = min(count, remaining)
        damage += take * axle_lef(load_kn, axle_type=axle_type)
        remaining -= take
        if remaining <= 0:
            break
    return damage / total_esal


def axle_spectra_summary(bins):
    """Summarise an axle load spectrum (e.g. from weigh-in-motion).

    ``bins`` is an iterable of ``(load_kn, count)`` or ``(load_kn,
    count, axle_type)`` tuples; counts are axle-group passes in the
    survey period (any consistent period -- totals scale with it).
    Returns total groups, total ESALs, ESALs per group, count-weighted
    mean load, load percentiles (p50/p85/p95, point-mass bins), the
    share of groups loaded above their LEF-1 reference load and the
    share of *damage* those groups cause, and the damage share of the
    heaviest 10% of groups.  The last two are the overload story in
    numbers: typically a small share of axles causes most of the
    damage, which is why average axle load is a poor design input.
    "Overloaded" here means above the LEF-1 reference load, not above
    any legal limit -- supply legal-limit bins yourself for compliance.
    """
    parsed = _parse_spectrum(bins)
    total_count = sum(count for _, count, _ in parsed)
    esals = [count * axle_lef(load, axle_type=axle_type)
             for load, count, axle_type in parsed]
    total_esal = sum(esals)
    mean_load = sum(load * count for load, count, _ in parsed) / total_count
    by_load = sorted(parsed, key=lambda b: b[0])
    overloaded = [(load, count, axle_type)
                  for load, count, axle_type in parsed
                  if load > group_reference_load_kn(axle_type)]
    overloaded_count = sum(count for _, count, _ in overloaded)
    overloaded_esal = sum(
        count * axle_lef(load, axle_type=axle_type)
        for load, count, axle_type in overloaded)
    return {
        "total_axle_groups": round(total_count, 3),
        "total_esal": round(total_esal, 3),
        "esal_per_axle_group": round(total_esal / total_count, 4),
        "mean_load_kn": round(mean_load, 3),
        "p50_load_kn": _weighted_percentile(by_load, total_count, 50),
        "p85_load_kn": _weighted_percentile(by_load, total_count, 85),
        "p95_load_kn": _weighted_percentile(by_load, total_count, 95),
        "max_load_kn": by_load[-1][0],
        "overloaded_share_of_groups": round(
            overloaded_count / total_count, 4),
        "overloaded_share_of_esal": round(
            overloaded_esal / total_esal, 4) if total_esal > 0 else 0.0,
        "heaviest_10pct_share_of_esal": round(
            _top_damage_share(parsed, total_count, total_esal), 4),
    }


# --------------------------------------------------------- design traffic

def growth_factor(growth_rate, years):
    """Cumulative-traffic multiplier for constant annual growth.

    Sum of ``(1 + r)^t`` for ``t = 0 .. years-1`` (first year at
    today's traffic): ``((1 + r)^years - 1) / r``, or ``years`` when
    ``r = 0``.  Fractional years interpolate the same formula (a
    screening convenience, exact for whole years).  Negative growth
    (down to but not including -100%/yr) is allowed for declining
    corridors.  At 3%/yr over 20 years the factor is ~26.87, i.e.
    growth adds about a third on top of 20 flat years.
    """
    growth_rate = _growth_rate(growth_rate)
    years = _nonnegative("years", years)
    if years == 0:
        return 0.0
    if growth_rate == 0.0:
        return years
    return ((1.0 + growth_rate) ** years - 1.0) / growth_rate


def cumulative_esal(annual_esal, years, growth_rate=0.0):
    """ESALs accumulated over ``years`` from a first-year annual ESAL.

    ``annual_esal * growth_factor(growth_rate, years)``.  This is the
    forward half of the remaining-life calculation and the check that
    :func:`remaining_life_years` inverts it.
    """
    annual_esal = _nonnegative("annual_esal", annual_esal)
    return annual_esal * growth_factor(growth_rate, years)


def lane_distribution_factor(lanes_per_direction):
    """Share of directional ESALs carried by the design (heaviest) lane.

    AASHTO-style screening values (midpoints of the usual ranges):
    1 lane 1.00, 2 lanes 0.90, 3 lanes 0.70, 4+ lanes 0.60.  Trucks
    concentrate in the slow lane, so the design lane of a 2-lane
    direction still sees ~90% of directional truck damage.  Calibrate
    with lane-by-lane classification counts where available; climbing
    lanes and truck lane restrictions change this materially.
    """
    if isinstance(lanes_per_direction, bool) \
            or not isinstance(lanes_per_direction, int) \
            or lanes_per_direction < 1:
        raise ValueError("lanes_per_direction must be an integer >= 1")
    return {1: 1.0, 2: 0.90, 3: 0.70}.get(lanes_per_direction, 0.60)


def annual_design_lane_esal(aadt, truck_share, truck_factor_esal,
                            directional_factor=0.5, lane_factor=1.0,
                            days_per_year=365.0):
    """First-year ESALs on the design lane.

    ``AADT * truck_share * truck_factor * 365 * directional * lane``.
    ``aadt`` is two-way vehicles/day; ``truck_share`` the truck
    fraction of it; ``truck_factor_esal`` mean ESALs per truck (see
    :func:`truck_factor`).  ``directional_factor`` defaults to 0.5
    (balanced directions -- use more for loaded-direction corridors,
    e.g. port/quarry routes where trucks return empty) and
    ``lane_factor`` to 1.0 (see :func:`lane_distribution_factor`).
    """
    aadt = _nonnegative("aadt", aadt)
    truck_share = _share("truck_share", truck_share)
    truck_factor_esal = _nonnegative("truck_factor_esal", truck_factor_esal)
    directional_factor = _share("directional_factor", directional_factor)
    lane_factor = _share("lane_factor", lane_factor)
    days_per_year = _positive("days_per_year", days_per_year)
    return (aadt * truck_share * truck_factor_esal * days_per_year
            * directional_factor * lane_factor)


def design_traffic_w18(aadt, truck_share, truck_factor_esal,
                       design_years=20.0, growth_rate=0.03,
                       directional_factor=0.5, lane_factor=1.0,
                       days_per_year=365.0):
    """Design traffic ``W18``: cumulative design-lane ESALs.

    AASHTO-style: first-year design-lane ESALs (see
    :func:`annual_design_lane_esal`) accumulated over ``design_years``
    at constant ``growth_rate`` (default 20 years at 3%/yr -- state
    your own; Saudi intercity corridors have seen both faster growth
    and step changes from new developments that a constant rate cannot
    represent).  Returns the inputs' derived quantities so the build-up
    can be audited: trucks/day, first-year and final-year design-lane
    ESALs, the growth factor, and ``w18`` itself.  ``w18`` is the
    number a structural design must carry; this function does not
    design the pavement.
    """
    design_years = _positive("design_years", design_years)
    growth_rate = _growth_rate(growth_rate)
    annual = annual_design_lane_esal(
        aadt, truck_share, truck_factor_esal,
        directional_factor=directional_factor, lane_factor=lane_factor,
        days_per_year=days_per_year)
    factor = growth_factor(growth_rate, design_years)
    return {
        "trucks_per_day_two_way": round(
            _nonnegative("aadt", aadt) * _share("truck_share", truck_share), 3),
        "first_year_design_lane_esal": round(annual, 3),
        "final_year_design_lane_esal": round(
            annual * (1.0 + growth_rate) ** (design_years - 1.0), 3)
        if design_years >= 1.0 else round(annual, 3),
        "growth_factor": round(factor, 4),
        "design_years": design_years,
        "w18": round(annual * factor, 3),
    }


# ---------------------------------------------------------------- overload

def overload_damage_multiplier(actual_load_kn, legal_load_kn, exponent=4.0):
    """Damage multiplier from overloading one axle (group).

    ``(actual / legal)^exponent`` -- the fourth-power law applied to
    enforcement: 10% over legal load is ~1.46x the damage, 20% over is
    ~2.07x, 50% over is ~5.06x, double is 16x.  ``legal_load_kn`` is
    whatever limit applies to the operation (this module asserts no
    Saudi legal limit); values below 1 mean the axle is underloaded
    relative to that limit.  Saudi/Gulf context: where overloaded
    trucks are common on freight corridors, this multiplier -- not
    traffic growth -- is often what consumes pavement life early.
    """
    actual_load_kn = _nonnegative("actual_load_kn", actual_load_kn)
    legal_load_kn = _positive("legal_load_kn", legal_load_kn)
    exponent = _positive("exponent", exponent)
    return (actual_load_kn / legal_load_kn) ** exponent


def overload_fleet_multiplier(overloaded_share, overload_ratio,
                              exponent=4.0):
    """Fleet damage multiplier when a share of trucks run overloaded.

    Assumption: ``overloaded_share`` of trucks carry ``overload_ratio``
    times the legal load on the axles that matter (e.g. 1.3 = 30%
    over) and the rest run exactly at legal load, so the fleet
    multiplier is ``(1 - s) + s * ratio^exponent``.  Returns that
    multiplier, the extra damage as a percent, the per-overloaded-truck
    multiplier, and ``life_factor`` = 1/multiplier: the fraction of
    design life the pavement actually gets if loading stays that way
    (before growth).  Example: 20% of trucks 30% overloaded gives a
    fleet multiplier of ~1.37 -- over a third more damage, life cut to
    ~73% -- from a minority of trucks.  Enforcement or weigh-station
    scenarios can be screened by re-running with a lower share.
    """
    overloaded_share = _share("overloaded_share", overloaded_share)
    overload_ratio = _nonnegative("overload_ratio", overload_ratio)
    exponent = _positive("exponent", exponent)
    per_truck = overload_ratio ** exponent
    fleet = (1.0 - overloaded_share) + overloaded_share * per_truck
    return {
        "per_overloaded_truck_multiplier": round(per_truck, 4),
        "fleet_damage_multiplier": round(fleet, 4),
        "extra_damage_pct": round(100.0 * (fleet - 1.0), 2),
        "life_factor": round(1.0 / fleet, 4) if fleet > 0 else math.inf,
    }


# ----------------------------------------------------------- remaining life

def remaining_life_years(design_w18, annual_esal, growth_rate=0.0,
                         consumed_esal=0.0):
    """Years until cumulative ESALs reach the design capacity ``W18``.

    Inverts :func:`cumulative_esal`: with remaining capacity
    ``R = design_w18 - consumed_esal`` and first-year (from now)
    traffic ``annual_esal`` growing at ``growth_rate``, the life is
    ``R / annual_esal`` flat, or
    ``log(1 + r * R / annual_esal) / log(1 + r)`` with growth.
    Returns 0.0 if capacity is already consumed, and ``math.inf`` if
    there is no traffic (or traffic declines so fast the remaining
    capacity is never reached -- with negative growth the cumulative
    total is bounded).  ``annual_esal`` must be design-lane ESALs in
    the coming year, e.g. from :func:`annual_design_lane_esal`
    updated to today's counts, not the original design year's.
    """
    design_w18 = _nonnegative("design_w18", design_w18)
    annual_esal = _nonnegative("annual_esal", annual_esal)
    growth_rate = _growth_rate(growth_rate)
    consumed_esal = _nonnegative("consumed_esal", consumed_esal)
    remaining = design_w18 - consumed_esal
    if remaining <= 0:
        return 0.0
    if annual_esal == 0:
        return math.inf
    if growth_rate == 0.0:
        return remaining / annual_esal
    # Cumulative capacity of a declining stream is annual/|r| in the
    # limit; beyond that the design load is never reached.
    argument = 1.0 + growth_rate * remaining / annual_esal
    if argument <= 0:
        return math.inf
    return math.log(argument) / math.log1p(growth_rate)


def pavement_life_assessment(design_w18, annual_esal, growth_rate=0.0,
                             consumed_esal=0.0, design_years=None):
    """Remaining-life summary for an existing pavement.

    Wraps :func:`remaining_life_years` with the consumed share of
    design capacity and a screening status: ``exhausted`` (capacity
    reached), ``critical`` (< 2 years left), ``watch`` (< 5 years) or
    ``adequate``.  Those bands are planning placeholders for
    prioritising investigation, not intervention standards -- a
    pavement can need resurfacing for rutting/cracking (see
    :func:`rutting_screen`) well before its ESAL capacity is consumed,
    and can also outlive its nominal W18 if it was over-designed.
    ``life_vs_design`` compares remaining years to ``design_years``
    when supplied.
    """
    design_w18 = _positive("design_w18", design_w18)
    consumed_esal = _nonnegative("consumed_esal", consumed_esal)
    years = remaining_life_years(design_w18, annual_esal,
                                 growth_rate=growth_rate,
                                 consumed_esal=consumed_esal)
    if years == 0.0:
        status = "exhausted"
    elif years < 2.0:
        status = "critical"
    elif years < 5.0:
        status = "watch"
    else:
        status = "adequate"
    result = {
        "design_w18": design_w18,
        "consumed_esal": consumed_esal,
        "consumed_share": round(consumed_esal / design_w18, 4),
        "remaining_esal": round(max(0.0, design_w18 - consumed_esal), 3),
        "remaining_life_years": (round(years, 3)
                                 if math.isfinite(years) else math.inf),
        "status": status,
    }
    if design_years is not None:
        design_years = _positive("design_years", design_years)
        result["life_vs_design"] = (
            round(years / design_years, 4) if math.isfinite(years)
            else math.inf)
    return result


# ------------------------------------------------- Gulf heat / rutting

def asphalt_temperature_estimate(air_temp_c, solar_exposure=1.0,
                                depth_mm=20.0):
    """Estimate asphalt temperature from air temperature (Gulf summer).

    Screening model: sun heats the surface above air temperature by
    ``22 * solar_exposure`` degC (``solar_exposure`` 1 = clear midday
    sun, 0 = night/shade), decaying exponentially with depth with a
    50 mm scale, so at the default 20 mm depth the excess is ~14.7
    degC at full sun.  Returns surface and at-depth temperatures.
    Real pavement temperature also depends on wind, albedo/ageing,
    layer structure and time of day -- at 50 degC air (a routine Saudi
    summer afternoon) this screen puts the surface near 72 degC and
    20 mm depth near 65 degC, which is the regime where binder choice
    and rutting, not fatigue, usually govern.  Calibrate with embedded
    sensors before using for specification.
    """
    air_temp_c = _finite("air_temp_c", air_temp_c)
    solar_exposure = _share("solar_exposure", solar_exposure)
    depth_mm = _nonnegative("depth_mm", depth_mm)
    surface_excess = 22.0 * solar_exposure
    depth_excess = surface_excess * math.exp(-depth_mm / 50.0)
    return {
        "air_temp_c": air_temp_c,
        "surface_temp_c": round(air_temp_c + surface_excess, 3),
        "temp_at_depth_c": round(air_temp_c + depth_excess, 3),
        "depth_mm": depth_mm,
    }


def rutting_temperature_factor(pavement_temp_c, reference_c=60.0,
                               doubling_interval_c=10.0):
    """Relative asphalt rutting rate vs a reference pavement temperature.

    Assumption: rutting rate doubles for every ``doubling_interval_c``
    (default 10 degC) of pavement temperature above ``reference_c``
    (default 60 degC), i.e. ``2 ** ((T - 60) / 10)`` -- 1.0 at 60,
    2.0 at 70, 0.5 at 50 degC.  This is a screening sensitivity in the
    spirit of temperature-shifted binder stiffness, not a rut-depth
    prediction: absolute rutting also needs binder/mix properties,
    layer thickness, load repetitions and speed (see
    :func:`rutting_screen` for the combined screen).
    """
    pavement_temp_c = _finite("pavement_temp_c", pavement_temp_c)
    reference_c = _finite("reference_c", reference_c)
    doubling_interval_c = _positive("doubling_interval_c",
                                    doubling_interval_c)
    return 2.0 ** ((pavement_temp_c - reference_c) / doubling_interval_c)


def rutting_screen(air_temp_c, binder_pg_high_c=70.0, solar_exposure=1.0,
                   speed_kmh=None, overloaded_share=0.0,
                   overload_ratio=1.0):
    """Screen asphalt rutting risk under Gulf heat, speed and overload.

    Combines :func:`asphalt_temperature_estimate` (20 mm depth) with
    three multipliers on rutting rate relative to 60 degC pavement,
    free-flowing traffic and legal loads:

    * temperature: :func:`rutting_temperature_factor` at depth;
    * speed: slow heavy traffic loads the asphalt longer per pass --
      factor ``sqrt(50 / speed)`` capped at 3 (intersections, port
      gates and climbing lanes rut first); omitted = free flow, 1.0;
    * overload: :func:`overload_fleet_multiplier` for the truck fleet.

    ``binder_pg_high_c`` is the binder's high-temperature performance
    grade (default PG 70, a common hot-climate assumption -- not a
    specification); ``pg_margin_c`` is how far the at-depth pavement
    temperature sits below it.  Bands on the combined multiplier:
    < 1.5 low, < 3 moderate, < 6 high, otherwise severe.  This ranks
    *where/when* to worry and whether a stiffer/polymer-modified binder
    or overload enforcement buys more; it does not predict rut depth.
    """
    binder_pg_high_c = _finite("binder_pg_high_c", binder_pg_high_c)
    temps = asphalt_temperature_estimate(air_temp_c,
                                         solar_exposure=solar_exposure,
                                         depth_mm=20.0)
    temp_factor = rutting_temperature_factor(temps["temp_at_depth_c"])
    if speed_kmh is None:
        speed_factor = 1.0
    else:
        speed_kmh = _positive("speed_kmh", speed_kmh)
        speed_factor = min(3.0, math.sqrt(50.0 / speed_kmh))
    overload_factor = overload_fleet_multiplier(
        overloaded_share, overload_ratio)["fleet_damage_multiplier"]
    combined = temp_factor * speed_factor * overload_factor
    if combined < 1.5:
        band = "low"
    elif combined < 3.0:
        band = "moderate"
    elif combined < 6.0:
        band = "high"
    else:
        band = "severe"
    return {
        "surface_temp_c": temps["surface_temp_c"],
        "pavement_temp_c": temps["temp_at_depth_c"],
        "pg_margin_c": round(binder_pg_high_c - temps["temp_at_depth_c"], 3),
        "temperature_factor": round(temp_factor, 4),
        "speed_factor": round(speed_factor, 4),
        "overload_factor": round(overload_factor, 4),
        "combined_rutting_multiplier": round(combined, 4),
        "band": band,
    }
