"""Deep parking screening models -- Saudi mixed-use context.

Preliminary / educational estimates, in the spirit of the rest of
MuroorKit: every rate, profile factor, capacity and threshold below
is a *stated assumption* to calibrate with local counts (accumulation
surveys by hour, Friday-prayer counts, garage entry/exit logs, valet
cycle observations), not a design standard, not the Saudi Building
Code, and not an official requirement of any authority.  In
particular:

* the parking-generation rates are round screening numbers, not ITE
  Parking Generation or ULI Shared Parking values -- the *method*
  (base peak demand x time-of-day presence factor, summed by hour)
  follows the ULI shared-parking idea, the numbers do not;
* the accessible-space table is an ADA-*style* screening table, used
  because it is a transparent published shape; verify the governing
  Saudi / municipal requirement before designing to it;
* EV-space shares are future-proofing policy assumptions, not a code
  citation;
* prayer-hour profile bumps sit in fixed clock hours (Fajr ~05,
  Dhuhr/Jumu'ah ~12, Asr ~15, Maghrib ~18, Isha ~20).  Real prayer
  times move with season and city, so shift the mosque profile to
  local times for a real study.

Day types: ``"weekday"`` is a Saudi working day (Sun-Thu),
``"friday"`` is Friday with Jumu'ah prayer, and ``"weekend"`` is the
other weekend day (Saturday-type, no Jumu'ah peak).  Retail and
majlis demand peak in the evening, office/school/clinic in the
morning, mosque demand pulses at prayer times -- that non-coincidence
is exactly what shared parking exploits, and what a single
sum-of-peaks number hides.

Pure standard library.  Units are explicit in argument names;
fractions (shares, occupancy, utilisation) are in [0, 1]-style form,
not percent.  Hours are hour-starting clock hours, 0..23.
"""
import math

__all__ = [
    "PARKING_GENERATION_RATES",
    "TIME_OF_DAY_PROFILES",
    "DAY_TYPES",
    "parking_generation",
    "time_of_day_profile",
    "profile_factor",
    "shared_parking_demand",
    "mixed_use_peak_mosque_retail_majlis",
    "garage_ramp_aisle_capacity",
    "valet_throughput",
    "accessible_spaces_requirement",
    "ev_spaces_requirement",
    "parking_search_time",
]

DAY_TYPES = ("weekday", "friday", "weekend")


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


def _whole(name, value, minimum=1):
    number = _finite(name, value)
    _require(number == int(number) and number >= minimum,
             f"{name} must be a whole number >= {minimum}")
    return int(number)


def _fraction(name, value, allow_zero=False, allow_one=True):
    number = _finite(name, value)
    lower_ok = number >= 0 if allow_zero else number > 0
    _require(lower_ok, f"{name} must be {'>= 0' if allow_zero else '> 0'}")
    upper_ok = number <= 1 if allow_one else number < 1
    _require(upper_ok,
             f"{name} must be {'<= 1' if allow_one else '< 1'} "
             "(a fraction, not %)")
    return number


def _land_use(land_use):
    _require(isinstance(land_use, str)
             and land_use in PARKING_GENERATION_RATES,
             "land_use must be one of "
             + ", ".join(sorted(PARKING_GENERATION_RATES)))
    return land_use


def _day_type(day_type):
    _require(day_type in DAY_TYPES,
             "day_type must be one of " + ", ".join(DAY_TYPES))
    return day_type


# ------------------------------------------------------- generation rates
# Stated screening rates: spaces per ``per_quantity`` of ``unit`` at
# the use's own design peak (before captive / non-auto adjustments).
# Saudi context baked into the round numbers: high car ownership and
# large households push residential up; mosque/majlis rates are per
# person at the Friday/evening peak and already assume substantial
# walking from the surrounding neighbourhood (calibrate car share and
# vehicle occupancy locally -- cf. muroorkit.mosque.friday_peak).
PARKING_GENERATION_RATES = {
    "office": {"rate": 3.0, "per_quantity": 100.0, "unit": "m2_gfa"},
    "retail": {"rate": 4.5, "per_quantity": 100.0, "unit": "m2_gfa"},
    "restaurant": {"rate": 12.0, "per_quantity": 100.0, "unit": "m2_gfa"},
    "residential": {"rate": 1.5, "per_quantity": 1.0,
                    "unit": "dwelling_unit"},
    "hotel": {"rate": 0.8, "per_quantity": 1.0, "unit": "guest_room"},
    "mosque": {"rate": 25.0, "per_quantity": 100.0, "unit": "worshipper"},
    "majlis": {"rate": 35.0, "per_quantity": 100.0, "unit": "guest"},
    "school": {"rate": 8.0, "per_quantity": 100.0, "unit": "student"},
    "clinic": {"rate": 4.0, "per_quantity": 100.0, "unit": "m2_gfa"},
    "warehouse": {"rate": 0.8, "per_quantity": 100.0, "unit": "m2_gfa"},
}


def parking_generation(land_use, quantity, rate_override=None,
                       captive_share=0.0, non_auto_share=0.0,
                       design_occupancy=0.90):
    """Peak parking demand generated by one land use.

    ``base_peak_spaces = quantity / per_quantity * rate`` with the
    stated rate for ``land_use`` (see
    :data:`PARKING_GENERATION_RATES`; ``rate_override`` replaces the
    rate but keeps its per-quantity basis, e.g. spaces per 100 m2 for
    office).  Two multiplicative adjustments then apply, ULI-style:

    * ``captive_share`` -- fraction of trips already on site for
      another use (a mall shopper who also eats), needing no second
      space;
    * ``non_auto_share`` -- fraction arriving by metro, bus, taxi,
      walking etc., needing no space at all.

    ``demand_spaces`` is the adjusted peak accumulation.
    ``recommended_supply_spaces`` divides by ``design_occupancy``
    (default 0.90): a car park planned to be 100 % full at the peak
    has no vacant space to find, so supply is sized to leave a
    working margin -- the search-time cost of ignoring this is
    quantified in :func:`parking_search_time`.  Set
    ``design_occupancy=1`` for the raw demand-as-supply number.
    """
    use = _land_use(land_use)
    qty = _nonnegative("quantity", quantity)
    spec = PARKING_GENERATION_RATES[use]
    rate = (_positive("rate_override", rate_override)
            if rate_override is not None else spec["rate"])
    captive = _fraction("captive_share", captive_share, allow_zero=True)
    non_auto = _fraction("non_auto_share", non_auto_share, allow_zero=True)
    occupancy = _fraction("design_occupancy", design_occupancy)

    base = qty / spec["per_quantity"] * rate
    adjusted = base * (1.0 - captive) * (1.0 - non_auto)
    return {
        "land_use": use,
        "quantity": qty,
        "unit": spec["unit"],
        "rate_spaces_per_basis": rate,
        "per_quantity": spec["per_quantity"],
        "base_peak_spaces_exact": round(base, 2),
        "captive_share": captive,
        "non_auto_share": non_auto,
        "adjustment_factor": round((1.0 - captive) * (1.0 - non_auto), 4),
        "demand_spaces_exact": round(adjusted, 2),
        "demand_spaces": math.ceil(adjusted),
        "design_occupancy": occupancy,
        "recommended_supply_spaces": math.ceil(adjusted / occupancy),
    }


# --------------------------------------------------- time-of-day profiles
# Presence factors: fraction of the use's own design-peak demand
# present in each hour-starting clock hour.  Max is 1.0 on the use's
# design day (mosque: Friday noon; office/school/clinic: weekday
# morning; retail/restaurant/majlis: evening) and can be well below
# 1.0 on other day types (office on Friday, mosque at a weekday
# Dhuhr).  Stated screening shapes -- replace with counted
# accumulation profiles where they exist.
_OFFICE_WEEKDAY = (0.02, 0.01, 0.01, 0.01, 0.02, 0.05, 0.15, 0.45,
                   0.80, 0.95, 1.00, 1.00, 0.90, 0.85, 0.95, 0.90,
                   0.75, 0.50, 0.30, 0.15, 0.08, 0.05, 0.03, 0.02)
_OFFICE_OFF = (0.02, 0.01, 0.01, 0.01, 0.01, 0.02, 0.03, 0.05,
               0.06, 0.07, 0.08, 0.08, 0.07, 0.06, 0.06, 0.05,
               0.05, 0.04, 0.03, 0.03, 0.02, 0.02, 0.02, 0.02)
_RETAIL_WEEKDAY = (0.10, 0.05, 0.02, 0.01, 0.01, 0.02, 0.03, 0.05,
                   0.10, 0.25, 0.40, 0.50, 0.45, 0.40, 0.45, 0.55,
                   0.70, 0.80, 0.90, 1.00, 1.00, 0.95, 0.80, 0.40)
_RETAIL_FRIDAY = (0.10, 0.05, 0.02, 0.01, 0.01, 0.02, 0.02, 0.03,
                  0.05, 0.08, 0.10, 0.10, 0.08, 0.20, 0.35, 0.50,
                  0.65, 0.80, 0.90, 1.00, 1.00, 0.95, 0.80, 0.40)
_RETAIL_WEEKEND = (0.10, 0.05, 0.02, 0.01, 0.01, 0.02, 0.03, 0.05,
                   0.10, 0.20, 0.35, 0.45, 0.50, 0.45, 0.50, 0.60,
                   0.75, 0.85, 0.95, 1.00, 1.00, 0.95, 0.80, 0.40)
_RESTAURANT_WEEKDAY = (0.15, 0.05, 0.02, 0.01, 0.01, 0.02, 0.03, 0.05,
                       0.08, 0.12, 0.25, 0.55, 0.80, 0.75, 0.45, 0.30,
                       0.35, 0.55, 0.80, 0.95, 1.00, 0.95, 0.70, 0.35)
_RESTAURANT_FRIDAY = (0.15, 0.05, 0.02, 0.01, 0.01, 0.02, 0.02, 0.03,
                      0.05, 0.08, 0.12, 0.15, 0.10, 0.35, 0.60, 0.55,
                      0.45, 0.60, 0.85, 1.00, 1.00, 0.95, 0.70, 0.35)
_RESIDENTIAL_WEEKDAY = (1.00, 1.00, 1.00, 1.00, 0.98, 0.95, 0.85, 0.65,
                        0.55, 0.50, 0.48, 0.48, 0.50, 0.50, 0.52, 0.55,
                        0.65, 0.75, 0.85, 0.92, 0.96, 0.98, 1.00, 1.00)
_RESIDENTIAL_OFF = (1.00, 1.00, 1.00, 1.00, 0.99, 0.97, 0.92, 0.80,
                    0.70, 0.65, 0.62, 0.62, 0.65, 0.65, 0.65, 0.68,
                    0.75, 0.82, 0.88, 0.93, 0.96, 0.98, 1.00, 1.00)
_HOTEL = (1.00, 1.00, 1.00, 1.00, 0.98, 0.95, 0.88, 0.75,
          0.65, 0.58, 0.55, 0.55, 0.58, 0.58, 0.60, 0.65,
          0.72, 0.80, 0.88, 0.93, 0.96, 0.98, 1.00, 1.00)
_MOSQUE_WEEKDAY = (0.05, 0.02, 0.01, 0.01, 0.05, 0.25, 0.15, 0.05,
                   0.03, 0.03, 0.05, 0.15, 0.30, 0.12, 0.08, 0.25,
                   0.10, 0.15, 0.35, 0.30, 0.35, 0.20, 0.10, 0.05)
_MOSQUE_FRIDAY = (0.05, 0.02, 0.01, 0.01, 0.05, 0.25, 0.15, 0.05,
                  0.03, 0.05, 0.20, 0.60, 1.00, 0.45, 0.15, 0.25,
                  0.10, 0.15, 0.35, 0.30, 0.35, 0.20, 0.10, 0.05)
_MAJLIS_WEEKDAY = (0.05, 0.02, 0.01, 0.01, 0.01, 0.01, 0.02, 0.03,
                   0.03, 0.03, 0.05, 0.05, 0.08, 0.08, 0.10, 0.15,
                   0.25, 0.40, 0.60, 0.80, 0.95, 1.00, 0.90, 0.50)
_MAJLIS_OFF = (0.05, 0.02, 0.01, 0.01, 0.01, 0.01, 0.02, 0.03,
               0.03, 0.05, 0.08, 0.10, 0.08, 0.15, 0.30, 0.45,
               0.55, 0.65, 0.80, 0.95, 1.00, 1.00, 0.90, 0.50)
_SCHOOL_WEEKDAY = (0.01, 0.01, 0.01, 0.01, 0.02, 0.05, 0.35, 0.90,
                   1.00, 0.95, 0.95, 0.90, 0.70, 0.35, 0.10, 0.05,
                   0.03, 0.02, 0.02, 0.02, 0.01, 0.01, 0.01, 0.01)
_SCHOOL_OFF = (0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.02,
               0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03,
               0.03, 0.03, 0.04, 0.05, 0.05, 0.03, 0.02, 0.01)
_CLINIC_WEEKDAY = (0.05, 0.03, 0.02, 0.02, 0.03, 0.08, 0.20, 0.45,
                   0.75, 0.95, 1.00, 1.00, 0.90, 0.85, 0.90, 0.85,
                   0.70, 0.50, 0.35, 0.25, 0.18, 0.12, 0.08, 0.05)
_CLINIC_FRIDAY = (0.05, 0.03, 0.02, 0.02, 0.03, 0.05, 0.08, 0.10,
                  0.12, 0.15, 0.15, 0.12, 0.10, 0.15, 0.20, 0.20,
                  0.20, 0.18, 0.15, 0.12, 0.10, 0.08, 0.06, 0.05)
_CLINIC_WEEKEND = (0.05, 0.03, 0.02, 0.02, 0.03, 0.05, 0.10, 0.20,
                   0.35, 0.50, 0.55, 0.55, 0.50, 0.45, 0.45, 0.40,
                   0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.08, 0.05)
_WAREHOUSE_WEEKDAY = (0.05, 0.03, 0.02, 0.02, 0.05, 0.20, 0.55, 0.85,
                      1.00, 1.00, 0.95, 0.85, 0.80, 0.90, 0.95, 0.85,
                      0.65, 0.40, 0.20, 0.10, 0.07, 0.05, 0.05, 0.05)
_WAREHOUSE_OFF = (0.05, 0.03, 0.02, 0.02, 0.02, 0.03, 0.05, 0.08,
                  0.12, 0.15, 0.15, 0.12, 0.10, 0.12, 0.12, 0.10,
                  0.08, 0.06, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05)

TIME_OF_DAY_PROFILES = {
    "office": {"weekday": _OFFICE_WEEKDAY, "friday": _OFFICE_OFF,
               "weekend": _OFFICE_OFF},
    "retail": {"weekday": _RETAIL_WEEKDAY, "friday": _RETAIL_FRIDAY,
               "weekend": _RETAIL_WEEKEND},
    "restaurant": {"weekday": _RESTAURANT_WEEKDAY,
                   "friday": _RESTAURANT_FRIDAY,
                   "weekend": _RESTAURANT_WEEKDAY},
    "residential": {"weekday": _RESIDENTIAL_WEEKDAY,
                    "friday": _RESIDENTIAL_OFF,
                    "weekend": _RESIDENTIAL_OFF},
    "hotel": {"weekday": _HOTEL, "friday": _HOTEL, "weekend": _HOTEL},
    "mosque": {"weekday": _MOSQUE_WEEKDAY, "friday": _MOSQUE_FRIDAY,
               "weekend": _MOSQUE_WEEKDAY},
    "majlis": {"weekday": _MAJLIS_WEEKDAY, "friday": _MAJLIS_OFF,
               "weekend": _MAJLIS_OFF},
    "school": {"weekday": _SCHOOL_WEEKDAY, "friday": _SCHOOL_OFF,
               "weekend": _SCHOOL_OFF},
    "clinic": {"weekday": _CLINIC_WEEKDAY, "friday": _CLINIC_FRIDAY,
               "weekend": _CLINIC_WEEKEND},
    "warehouse": {"weekday": _WAREHOUSE_WEEKDAY, "friday": _WAREHOUSE_OFF,
                  "weekend": _WAREHOUSE_OFF},
}


def time_of_day_profile(land_use, day_type="weekday"):
    """Hourly presence factors for one use and day type.

    Returns a copy of the 24 factors (hour-starting, 0..23) plus the
    peak factor and the hour(s) attaining it.  A peak factor below
    1.0 means the use never reaches its design peak on that day type
    (office on Friday peaks at 0.08 of its weekday design peak).
    """
    use = _land_use(land_use)
    day = _day_type(day_type)
    factors = list(TIME_OF_DAY_PROFILES[use][day])
    peak = max(factors)
    return {
        "land_use": use,
        "day_type": day,
        "hourly_factors": factors,
        "peak_factor": peak,
        "peak_hours": [h for h, f in enumerate(factors) if f == peak],
        "mean_factor": round(sum(factors) / 24.0, 4),
    }


def profile_factor(land_use, hour, day_type="weekday"):
    """Presence factor for one use at one hour-starting clock hour."""
    use = _land_use(land_use)
    day = _day_type(day_type)
    h = _whole("hour", hour, minimum=0)
    _require(h <= 23, "hour must be <= 23")
    return TIME_OF_DAY_PROFILES[use][day][h]


# ---------------------------------------------------------- shared parking
def _component_demand(entry, index, day_type):
    _require(isinstance(entry, dict), f"uses[{index}] must be a dict")
    use = _land_use(entry.get("land_use"))
    has_qty = entry.get("quantity") is not None
    has_peak = entry.get("peak_spaces") is not None
    _require(has_qty != has_peak,
             f"uses[{index}] needs exactly one of quantity / peak_spaces")
    captive = _fraction(f"uses[{index}].captive_share",
                        entry.get("captive_share", 0.0), allow_zero=True)
    non_auto = _fraction(f"uses[{index}].non_auto_share",
                         entry.get("non_auto_share", 0.0), allow_zero=True)
    if has_qty:
        gen = parking_generation(
            use, entry["quantity"],
            rate_override=entry.get("rate_override"),
            captive_share=captive, non_auto_share=non_auto,
            design_occupancy=1.0)
        base_peak = gen["demand_spaces_exact"]
    else:
        _require(entry.get("rate_override") is None,
                 f"uses[{index}].rate_override needs quantity, "
                 "not peak_spaces")
        base_peak = (_nonnegative(f"uses[{index}].peak_spaces",
                                  entry["peak_spaces"])
                     * (1.0 - captive) * (1.0 - non_auto))
    custom = entry.get("hourly_factors")
    if custom is None:
        factors = list(TIME_OF_DAY_PROFILES[use][day_type])
    else:
        _require(isinstance(custom, (list, tuple)) and len(custom) == 24,
                 f"uses[{index}].hourly_factors must have 24 values")
        factors = [_fraction(f"uses[{index}].hourly_factors[{h}]", f,
                             allow_zero=True)
                   for h, f in enumerate(custom)]
    name = entry.get("name", use)
    _require(isinstance(name, str) and name,
             f"uses[{index}].name must be a non-empty string")
    hourly = [base_peak * f for f in factors]
    return name, use, base_peak, factors, hourly


def shared_parking_demand(uses, day_type="weekday", design_occupancy=0.90):
    """ULI-style shared parking: sum hourly demands, take the peak.

    ``uses`` is a sequence of dicts, each with ``land_use`` and
    exactly one of ``quantity`` (demand from
    :func:`parking_generation`, honouring optional ``rate_override``,
    ``captive_share`` and ``non_auto_share``) or ``peak_spaces`` (a
    directly counted/specified design-peak demand, still honouring
    the two shares).  An entry may carry a ``name`` and a custom
    24-value ``hourly_factors`` profile (each in [0, 1]) replacing
    the stated profile for that use/day type.

    The shared peak is the maximum over hours of the summed hourly
    demand -- never the sum of the individual peaks, which is
    reported separately so the saving from non-coincidence is
    explicit.  ``sum_base_peak_spaces`` sums design peaks across day
    types (what separate provision sized for each use's worst day
    would build); ``sum_day_type_individual_peaks`` sums each use's
    peak *on this day type*, the fairer denominator for the saving.
    ``recommended_supply_spaces`` inflates the shared peak by
    ``design_occupancy`` as in :func:`parking_generation`.
    """
    day = _day_type(day_type)
    occupancy = _fraction("design_occupancy", design_occupancy)
    _require(isinstance(uses, (list, tuple)) and len(uses) > 0,
             "uses must be a non-empty list or tuple of dicts")

    components = []
    hourly_total = [0.0] * 24
    for i, entry in enumerate(uses):
        name, use, base_peak, factors, hourly = _component_demand(
            entry, i, day)
        for h in range(24):
            hourly_total[h] += hourly[h]
        peak_hour = max(range(24), key=lambda h: hourly[h])
        components.append({
            "name": name,
            "land_use": use,
            "base_peak_spaces": round(base_peak, 2),
            "day_type_peak_spaces": round(hourly[peak_hour], 2),
            "day_type_peak_hour": peak_hour,
            "hourly_demand_spaces": [round(v, 2) for v in hourly],
        })

    shared_peak = max(hourly_total)
    peak_hours = [h for h, v in enumerate(hourly_total)
                  if v == shared_peak]
    sum_base = sum(c["base_peak_spaces"] for c in components)
    sum_day_peaks = sum(c["day_type_peak_spaces"] for c in components)
    return {
        "day_type": day,
        "components": components,
        "hourly_total_spaces": [round(v, 2) for v in hourly_total],
        "shared_peak_spaces_exact": round(shared_peak, 2),
        "shared_peak_spaces": math.ceil(shared_peak),
        "peak_hour": peak_hours[0],
        "peak_hours": peak_hours,
        "sum_base_peak_spaces": round(sum_base, 2),
        "sum_day_type_individual_peaks": round(sum_day_peaks, 2),
        "saving_vs_day_type_peaks_spaces": round(
            sum_day_peaks - shared_peak, 2),
        "saving_vs_day_type_peaks_pct": (
            round((sum_day_peaks - shared_peak) / sum_day_peaks * 100.0, 2)
            if sum_day_peaks > 0 else None),
        "design_occupancy": occupancy,
        "recommended_supply_spaces": math.ceil(shared_peak / occupancy),
    }


def mixed_use_peak_mosque_retail_majlis(
        mosque_worshippers, retail_gfa_m2, majlis_guests,
        day_types=("weekday", "friday", "weekend"),
        design_occupancy=0.90, rate_overrides=None):
    """Shared-parking peak for a mosque + retail + majlis development.

    The classic Saudi mixed-use trap: sizing for the Friday-noon
    Jumu'ah surge *plus* the evening retail/majlis peak as if they
    coincided.  They do not -- retail is near-empty at Friday noon
    and the mosque is back to daily-prayer levels by the evening
    retail/majlis peak -- so each day type is run through
    :func:`shared_parking_demand` with the stated profiles and the
    governing (largest) shared peak sizes the car park.  Which peak
    governs depends on the mix: a large mosque with small retail is
    governed by Friday noon, a large retail/majlis component by the
    evening.  ``rate_overrides`` may map a land use to a replacement
    generation rate (same per-quantity basis as
    :data:`PARKING_GENERATION_RATES`).

    The Friday-noon demand is reported explicitly alongside the
    governing peak, because Friday spillover onto surrounding streets
    is usually the politically binding constraint even when the
    evening peak sizes the supply.
    """
    worshippers = _nonnegative("mosque_worshippers", mosque_worshippers)
    retail_gfa = _nonnegative("retail_gfa_m2", retail_gfa_m2)
    guests = _nonnegative("majlis_guests", majlis_guests)
    occupancy = _fraction("design_occupancy", design_occupancy)
    _require(isinstance(day_types, (list, tuple)) and len(day_types) > 0,
             "day_types must be a non-empty list or tuple")
    days = [_day_type(d) for d in day_types]
    _require(len(set(days)) == len(days), "day_types must not repeat")
    overrides = {}
    if rate_overrides is not None:
        _require(isinstance(rate_overrides, dict),
                 "rate_overrides must be a dict of land_use -> rate")
        for use, rate in rate_overrides.items():
            _require(use in ("mosque", "retail", "majlis"),
                     "rate_overrides keys must be mosque / retail / majlis")
            overrides[use] = _positive(f"rate_overrides[{use!r}]", rate)

    uses = [
        {"land_use": "mosque", "quantity": worshippers,
         "rate_override": overrides.get("mosque")},
        {"land_use": "retail", "quantity": retail_gfa,
         "rate_override": overrides.get("retail")},
        {"land_use": "majlis", "quantity": guests,
         "rate_override": overrides.get("majlis")},
    ]
    scenarios = {day: shared_parking_demand(
        uses, day_type=day, design_occupancy=occupancy) for day in days}
    governing_day = max(days, key=lambda d: scenarios[d]
                        ["shared_peak_spaces_exact"])
    governing = scenarios[governing_day]
    friday = scenarios.get("friday")
    return {
        "mosque_worshippers": worshippers,
        "retail_gfa_m2": retail_gfa,
        "majlis_guests": guests,
        "component_base_peak_spaces": {
            c["land_use"]: c["base_peak_spaces"]
            for c in governing["components"]},
        "scenarios": scenarios,
        "governing_day_type": governing_day,
        "governing_peak_hour": governing["peak_hour"],
        "governing_peak_spaces_exact": governing["shared_peak_spaces_exact"],
        "governing_peak_spaces": governing["shared_peak_spaces"],
        "sum_base_peak_spaces": governing["sum_base_peak_spaces"],
        "saving_vs_sum_of_base_peaks_spaces": round(
            governing["sum_base_peak_spaces"]
            - governing["shared_peak_spaces_exact"], 2),
        "design_occupancy": occupancy,
        "recommended_supply_spaces": governing["recommended_supply_spaces"],
        "friday_noon_demand_spaces": (
            friday["hourly_total_spaces"][12] if friday else None),
        "friday_peak_hour": friday["peak_hour"] if friday else None,
    }


# ---------------------------------------------------- garage ramp / aisle
def garage_ramp_aisle_capacity(
        spaces, entry_lanes=1, exit_lanes=1,
        entry_headway_s=6.0, exit_headway_s=6.0,
        entry_gate_service_s=None, exit_gate_service_s=None,
        aisle_count=2, aisle_capacity_veh_h=450.0,
        two_way_aisles=True, two_way_conflict_factor=0.85,
        occupancy_fraction=0.90,
        demand_in_veh_h=None, demand_out_veh_h=None,
        ramp_grade_pct=None, max_ramp_grade_pct=16.0,
        aisle_width_m=None, min_aisle_width_m=None):
    """Garage throughput screen: entry/exit ramps, gates and aisles.

    Each ramp lane passes ``3600 / headway_s`` veh/h; a ticket/
    barrier gate on the lane caps it further at
    ``3600 / gate_service_s`` when given (the gate, not the ramp, is
    usually the real entry bottleneck at a paid Saudi mall garage).
    Aisles pass ``aisle_capacity_veh_h`` movements/h each (stated
    screening value, parking manoeuvres included), derated by
    ``two_way_conflict_factor`` for two-way aisles where opposing
    streams and reversing cars block each other.

    ``balanced_throughput_veh_h`` is the largest equal in/out flow
    the garage sustains: entry capacity, exit capacity, and half the
    aisle movement capacity (each balanced vehicle uses the aisles
    twice, once in and once out).  Clearance/fill times assume every
    aisle movement is in one direction, so the effective rate is
    ``min(ramp capacity, total aisle capacity)``; level-by-level
    distribution, ramp merging between floors and pedestrian
    crossings are out of scope and all make reality slower.

    With ``demand_in_veh_h`` / ``demand_out_veh_h`` (either may be
    given alone; the other counts as zero) volume/capacity ratios
    per element and the bottleneck element are reported.  Optional
    geometry screens compare ``ramp_grade_pct`` with
    ``max_ramp_grade_pct`` (default 16 %, a stated screening value
    for a straight ramp) and ``aisle_width_m`` with
    ``min_aisle_width_m`` (default 6.0 m two-way / 3.5 m one-way,
    stated screening values).
    """
    total_spaces = _whole("spaces", spaces)
    lanes_in = _whole("entry_lanes", entry_lanes)
    lanes_out = _whole("exit_lanes", exit_lanes)
    headway_in = _positive("entry_headway_s", entry_headway_s)
    headway_out = _positive("exit_headway_s", exit_headway_s)
    aisles = _whole("aisle_count", aisle_count)
    aisle_cap = _positive("aisle_capacity_veh_h", aisle_capacity_veh_h)
    _require(isinstance(two_way_aisles, bool),
             "two_way_aisles must be a bool")
    conflict = _fraction("two_way_conflict_factor", two_way_conflict_factor)
    occupancy = _fraction("occupancy_fraction", occupancy_fraction,
                          allow_zero=True)
    max_grade = _positive("max_ramp_grade_pct", max_ramp_grade_pct)

    def lane_capacity(headway_s, gate_service_s, gate_name):
        cap = 3600.0 / headway_s
        if gate_service_s is not None:
            cap = min(cap, 3600.0 / _positive(gate_name, gate_service_s))
        return cap

    entry_cap = lanes_in * lane_capacity(
        headway_in, entry_gate_service_s, "entry_gate_service_s")
    exit_cap = lanes_out * lane_capacity(
        headway_out, exit_gate_service_s, "exit_gate_service_s")
    aisle_total = aisles * aisle_cap * (conflict if two_way_aisles else 1.0)
    balanced = min(entry_cap, exit_cap, aisle_total / 2.0)
    occupied = total_spaces * occupancy
    effective_exit = min(exit_cap, aisle_total)
    effective_entry = min(entry_cap, aisle_total)

    result = {
        "spaces": total_spaces,
        "entry_lanes": lanes_in,
        "exit_lanes": lanes_out,
        "entry_capacity_veh_h": round(entry_cap, 2),
        "exit_capacity_veh_h": round(exit_cap, 2),
        "aisle_count": aisles,
        "aisle_capacity_total_movements_h": round(aisle_total, 2),
        "balanced_throughput_veh_h": round(balanced, 2),
        "occupancy_fraction": occupancy,
        "occupied_spaces": round(occupied, 2),
        "clearance_time_min": round(occupied / effective_exit * 60.0, 2),
        "fill_time_min": round(occupied / effective_entry * 60.0, 2),
        "demand_in_veh_h": None,
        "demand_out_veh_h": None,
        "entry_vc_ratio": None,
        "exit_vc_ratio": None,
        "aisle_vc_ratio": None,
        "bottleneck": None,
        "adequate": None,
        "ramp_grade_pct": None,
        "max_ramp_grade_pct": max_grade,
        "ramp_grade_ok": None,
        "aisle_width_m": None,
        "min_aisle_width_m": None,
        "aisle_width_ok": None,
    }
    if demand_in_veh_h is not None or demand_out_veh_h is not None:
        d_in = (_nonnegative("demand_in_veh_h", demand_in_veh_h)
                if demand_in_veh_h is not None else 0.0)
        d_out = (_nonnegative("demand_out_veh_h", demand_out_veh_h)
                 if demand_out_veh_h is not None else 0.0)
        vcs = {"entry": d_in / entry_cap, "exit": d_out / exit_cap,
               "aisle": (d_in + d_out) / aisle_total}
        result.update({
            "demand_in_veh_h": d_in,
            "demand_out_veh_h": d_out,
            "entry_vc_ratio": round(vcs["entry"], 4),
            "exit_vc_ratio": round(vcs["exit"], 4),
            "aisle_vc_ratio": round(vcs["aisle"], 4),
            "bottleneck": max(vcs, key=vcs.get),
            "adequate": bool(max(vcs.values()) <= 1.0),
        })
    if ramp_grade_pct is not None:
        grade = _nonnegative("ramp_grade_pct", ramp_grade_pct)
        result["ramp_grade_pct"] = grade
        result["ramp_grade_ok"] = bool(grade <= max_grade)
    if aisle_width_m is not None:
        width = _positive("aisle_width_m", aisle_width_m)
        minimum = (_positive("min_aisle_width_m", min_aisle_width_m)
                   if min_aisle_width_m is not None
                   else (6.0 if two_way_aisles else 3.5))
        result["aisle_width_m"] = width
        result["min_aisle_width_m"] = minimum
        result["aisle_width_ok"] = bool(width >= minimum)
    elif min_aisle_width_m is not None:
        _positive("min_aisle_width_m", min_aisle_width_m)
    return result


# ------------------------------------------------------------------- valet
def _erlang_c_probability_wait(servers, offered_load_erlangs):
    """Erlang-C P(wait > 0) for M/M/c, stable iterative form."""
    a = offered_load_erlangs
    if a <= 0:
        return 0.0
    # term_k = a^k / k!, built iteratively to avoid overflow.
    term = 1.0
    total = 1.0                       # k = 0 term
    for k in range(1, servers):
        term *= a / k
        total += term
    term *= a / servers               # k = c term
    tail = term * servers / (servers - a)
    return tail / (total + tail)


def valet_throughput(attendants, arrivals_per_h=None, retrievals_per_h=None,
                     park_cycle_min=5.0, retrieve_cycle_min=5.0,
                     target_utilization=0.85, staging_spaces=None):
    """Valet podium throughput and attendant queue (M/M/c screen).

    One pooled attendant team serves both movements: parking an
    arriving car (``park_cycle_min``: podium to space and attendant
    back) and retrieving one (``retrieve_cycle_min``: podium to space
    and car back).  Capacity is ``attendants * 60 / mean cycle``,
    the mean cycle weighted by the arrival/retrieval mix (equal mix
    assumed when no demand is given).  In Saudi summer heat, long
    walks to a remote valet lot and air-conditioning cool-down
    expectations lengthen real cycles -- measure them, do not trust
    the 5-minute default.

    With demand given, utilisation, the Erlang-C probability an
    arriving driver waits for a free attendant, mean queue wait and
    mean queue (vehicles at the podium) follow M/M/c assumptions:
    Poisson arrivals, exponential cycles.  A wedding/majlis exit
    surge is *not* Poisson -- everyone asks at once -- so treat the
    wait as a lower bound there and size staging for the surge.
    ``attendants_required_at_target`` keeps utilisation at or below
    ``target_utilization`` (default 0.85; queues grow sharply above
    it).  At or above capacity the queue is unstable: waits are
    ``None`` and the queue growth rate is reported instead.
    ``staging_spaces_needed_mean_queue`` is the mean queue rounded
    up -- a floor for podium storage, not a design percentile.
    """
    servers = _whole("attendants", attendants)
    park_cycle = _positive("park_cycle_min", park_cycle_min)
    retrieve_cycle = _positive("retrieve_cycle_min", retrieve_cycle_min)
    target = _fraction("target_utilization", target_utilization)
    arrivals = (_nonnegative("arrivals_per_h", arrivals_per_h)
                if arrivals_per_h is not None else 0.0)
    retrievals = (_nonnegative("retrievals_per_h", retrievals_per_h)
                  if retrievals_per_h is not None else 0.0)
    demand = arrivals + retrievals
    mean_cycle = ((arrivals * park_cycle + retrievals * retrieve_cycle)
                  / demand if demand > 0
                  else (park_cycle + retrieve_cycle) / 2.0)
    per_attendant = 60.0 / mean_cycle
    capacity = servers * per_attendant
    utilization = demand / capacity if capacity > 0 else 0.0
    stable = demand < capacity

    result = {
        "attendants": servers,
        "arrivals_per_h": arrivals,
        "retrievals_per_h": retrievals,
        "demand_movements_per_h": round(demand, 2),
        "mean_cycle_min": round(mean_cycle, 3),
        "capacity_movements_per_h": round(capacity, 2),
        "capacity_at_target_utilization_per_h": round(capacity * target, 2),
        "target_utilization": target,
        "utilization": round(utilization, 4),
        "stable": bool(stable),
        "probability_wait": None,
        "mean_queue_wait_min": None,
        "mean_total_time_min": None,
        "mean_queue_veh": None,
        "queue_growth_veh_h": round(max(0.0, demand - capacity), 2),
        "attendants_required_at_target": (
            math.ceil(demand / (per_attendant * target)) if demand > 0
            else 0),
        "headroom_movements_per_h": round(capacity * target - demand, 2),
        "staging_spaces": None,
        "staging_spaces_needed_mean_queue": None,
        "staging_adequate_for_mean_queue": None,
    }
    if stable:
        p_wait = _erlang_c_probability_wait(servers, demand / per_attendant)
        wait_h = p_wait / (capacity - demand) if demand > 0 else 0.0
        mean_queue = demand * wait_h
        result.update({
            "probability_wait": round(p_wait, 4),
            "mean_queue_wait_min": round(wait_h * 60.0, 3),
            "mean_total_time_min": round(wait_h * 60.0 + mean_cycle, 3),
            "mean_queue_veh": round(mean_queue, 3),
            "staging_spaces_needed_mean_queue": math.ceil(mean_queue),
        })
    else:
        result["probability_wait"] = 1.0
    if staging_spaces is not None:
        staging = _whole("staging_spaces", staging_spaces, minimum=0)
        result["staging_spaces"] = staging
        needed = result["staging_spaces_needed_mean_queue"]
        result["staging_adequate_for_mean_queue"] = (
            bool(staging >= needed) if needed is not None else False)
    return result


# ------------------------------------------------------ accessible spaces
# ADA-style screening table (upper bound of total spaces, accessible
# spaces required).  Above 1000: 20 plus 1 per 100 spaces over 1000.
# Stated assumption for screening only -- verify the governing Saudi
# requirement; do not cite this table as code.
_ACCESSIBLE_TABLE = (
    (25, 1), (50, 2), (75, 3), (100, 4), (150, 5), (200, 6),
    (300, 7), (400, 8), (500, 9),
)
# Facility types whose accessible demand is far above the general
# table, as a stated share of total spaces (screening values in the
# spirit of hospital-outpatient / rehabilitation exceptions).
_ACCESSIBLE_FACILITY_SHARES = {
    "general": None,
    "hospital_outpatient": 0.10,
    "rehabilitation": 0.20,
}


def _accessible_table_spaces(total_spaces):
    if total_spaces == 0:
        return 0
    for upper, required in _ACCESSIBLE_TABLE:
        if total_spaces <= upper:
            return required
    if total_spaces <= 1000:
        return math.ceil(0.02 * total_spaces)
    return 20 + math.ceil((total_spaces - 1000) / 100.0)


def accessible_spaces_requirement(total_spaces, facility_type="general",
                                  provided_accessible=None):
    """Accessible-space requirement screen for a car park.

    Applies the stated ADA-style table in this module (1 accessible
    space up to 25 total, rising to 2 % of total between 501 and
    1000, then 20 + 1 per 100 above 1000) and, for
    ``facility_type="hospital_outpatient"`` / ``"rehabilitation"``,
    a stated share-of-total floor (10 % / 20 %) that governs when it
    exceeds the table.  Van-accessible spaces are at least 1 of
    every 6 accessible spaces, rounded up.  Accessible spaces are
    *part of* ``total_spaces``, not additional to it, so
    ``general_spaces_remaining`` is total minus accessible.

    This is a screening shape, not a Saudi code citation: confirm
    the governing requirement, dimensions, access aisles and
    location (shortest accessible route, shade in Saudi summer)
    with the authority having jurisdiction.
    """
    total = _whole("total_spaces", total_spaces, minimum=0)
    _require(facility_type in _ACCESSIBLE_FACILITY_SHARES,
             "facility_type must be one of "
             + ", ".join(sorted(_ACCESSIBLE_FACILITY_SHARES)))
    table = _accessible_table_spaces(total)
    share = _ACCESSIBLE_FACILITY_SHARES[facility_type]
    share_based = math.ceil(share * total) if share is not None else 0
    required = max(table, share_based)
    van = math.ceil(required / 6.0) if required > 0 else 0
    result = {
        "total_spaces": total,
        "facility_type": facility_type,
        "table_spaces": table,
        "share_based_spaces": share_based,
        "accessible_spaces_required": required,
        "van_accessible_spaces_required": van,
        "standard_accessible_spaces": required - van,
        "accessible_share_of_total": (
            round(required / total, 4) if total > 0 else None),
        "general_spaces_remaining": total - required,
        "provided_accessible": None,
        "shortfall_spaces": None,
        "adequate": None,
    }
    if provided_accessible is not None:
        provided = _whole("provided_accessible", provided_accessible,
                          minimum=0)
        result["provided_accessible"] = provided
        result["shortfall_spaces"] = max(0, required - provided)
        result["adequate"] = bool(provided >= required)
    return result


# ---------------------------------------------------------------- EV spaces
def ev_spaces_requirement(total_spaces, installed_share=0.05,
                          ev_ready_share=0.20,
                          provided_installed=None, provided_ready=None,
                          charger_power_kw=7.4, simultaneity_factor=0.60,
                          accessible_ev_share=0.05):
    """EV charging / EV-ready space screen and electrical load.

    Two policy shares, both stated assumptions to set from the
    project's EV strategy (not a code citation): ``installed_share``
    of spaces get a working charger now (default 5 %), and
    ``ev_ready_share`` are EV-capable in total -- conduit, panel
    capacity and space reserved (default 20 %) -- so later conversion
    is a charger install, not a garage retrofit.  ``ev_ready_share``
    must be at least ``installed_share``; the difference is the
    future-conversion count.  Counts round up, so any positive share
    on a non-empty car park yields at least one space.

    Electrical screen: ``peak_charging_load_kw`` is installed
    chargers x ``charger_power_kw`` (default 7.4 kW AC) x
    ``simultaneity_factor`` (default 0.60, not every charger draws
    full power at once; load management can justify less).
    ``accessible_ev_spaces`` reserves a stated share of installed EV
    spaces as accessible EV spaces (minimum 1 when any charger is
    installed) -- locate them on the accessible route, not at the
    far end of the basement.
    """
    total = _whole("total_spaces", total_spaces, minimum=0)
    installed_s = _fraction("installed_share", installed_share,
                            allow_zero=True)
    ready_s = _fraction("ev_ready_share", ev_ready_share, allow_zero=True)
    _require(ready_s >= installed_s,
             "ev_ready_share must be >= installed_share "
             "(ready includes installed)")
    power = _positive("charger_power_kw", charger_power_kw)
    simultaneity = _fraction("simultaneity_factor", simultaneity_factor)
    accessible_s = _fraction("accessible_ev_share", accessible_ev_share,
                             allow_zero=True)

    installed = math.ceil(installed_s * total)
    ready = math.ceil(ready_s * total)
    result = {
        "total_spaces": total,
        "installed_share": installed_s,
        "ev_ready_share": ready_s,
        "installed_chargers_required": installed,
        "ev_ready_spaces_required": ready,
        "future_conversion_spaces": ready - installed,
        "non_ev_spaces": total - ready,
        "accessible_ev_spaces": (
            max(1, math.ceil(accessible_s * installed))
            if installed > 0 else 0),
        "charger_power_kw": power,
        "simultaneity_factor": simultaneity,
        "connected_load_kw": round(installed * power, 2),
        "peak_charging_load_kw": round(installed * power * simultaneity, 2),
        "provided_installed": None,
        "provided_ready": None,
        "installed_shortfall": None,
        "ready_shortfall": None,
        "adequate": None,
    }
    if provided_installed is not None or provided_ready is not None:
        p_installed = (_whole("provided_installed", provided_installed,
                              minimum=0)
                       if provided_installed is not None else 0)
        p_ready = (_whole("provided_ready", provided_ready, minimum=0)
                   if provided_ready is not None else 0)
        result.update({
            "provided_installed": p_installed,
            "provided_ready": p_ready,
            "installed_shortfall": max(0, installed - p_installed),
            "ready_shortfall": max(0, ready - p_ready),
            "adequate": bool(p_installed >= installed and p_ready >= ready),
        })
    return result


# ------------------------------------------------------------ search time
def parking_search_time(occupancy_fraction=None, total_spaces=None,
                        occupied_spaces=None, fixed_time_min=0.5,
                        parking_maneuver_min=0.5, space_spacing_m=2.5,
                        search_speed_kmh=5.0,
                        conflict_delay_s_per_space=3.2,
                        guidance_system=False,
                        guidance_factor=0.50):
    """Expected parking search (cruising) time vs occupancy.

    Geometric search model: driving past spaces, each space is
    vacant with probability ``1 - occupancy`` (random mixing), so
    the expected number of *occupied* spaces passed before a vacant
    one is ``occupancy / (1 - occupancy)``.  Passing one space
    takes ``space_spacing_m`` at ``search_speed_kmh`` plus
    ``conflict_delay_s_per_space`` of slowing for pedestrians,
    reversing cars and aisle turns amortised per space passed
    (defaults: 1.8 s travel + 3.2 s conflict = 5.0 s/space); add
    ``fixed_time_min`` (entry to first aisle) and
    ``parking_maneuver_min`` (the manoeuvre itself).  The model is
    deliberately honest about the cliff: search time is a few
    seconds of cruising at 70 % occupancy, ~9 spaces passed at
    90 %, ~19 at 95 % and ~99 at 99 % -- which is why supply is
    sized to a design occupancy below 100 % (see
    :func:`parking_generation`) and why guidance systems
    (``guidance_system=True`` multiplies the cruising component by
    ``guidance_factor``, default 0.50, by sending drivers straight
    to a vacant aisle) pay off exactly when occupancy is high.

    Occupancy may be given as ``occupancy_fraction`` (optionally
    with ``total_spaces`` for vacant-space counts) or as
    ``occupied_spaces`` + ``total_spaces``.  At 100 % occupancy the
    expected search never ends: times are ``None`` and the condition
    is ``"full"`` rather than a fake large number.  Condition bands
    (stated): < 0.70 easy, < 0.85 moderate, < 0.95 difficult,
    < 1.00 severe.  ``marginal_search_min_per_occupancy_point`` is
    the derivative per percentage point of occupancy -- the price,
    in search minutes, of letting occupancy creep up.
    """
    fixed = _nonnegative("fixed_time_min", fixed_time_min)
    maneuver = _nonnegative("parking_maneuver_min", parking_maneuver_min)
    spacing = _positive("space_spacing_m", space_spacing_m)
    speed = _positive("search_speed_kmh", search_speed_kmh)
    conflict_delay = _nonnegative("conflict_delay_s_per_space",
                                  conflict_delay_s_per_space)
    _require(isinstance(guidance_system, bool),
             "guidance_system must be a bool")
    g_factor = _fraction("guidance_factor", guidance_factor)

    total = (_whole("total_spaces", total_spaces)
             if total_spaces is not None else None)
    if occupied_spaces is not None:
        _require(total is not None,
                 "total_spaces is required with occupied_spaces")
        occupied = _whole("occupied_spaces", occupied_spaces, minimum=0)
        _require(occupied <= total,
                 "occupied_spaces must be <= total_spaces")
        occupancy = occupied / total
        if occupancy_fraction is not None:
            stated = _fraction("occupancy_fraction", occupancy_fraction,
                               allow_zero=True)
            _require(abs(stated - occupancy) < 1e-9,
                     "occupancy_fraction disagrees with "
                     "occupied_spaces / total_spaces")
    else:
        _require(occupancy_fraction is not None,
                 "give occupancy_fraction or occupied_spaces + "
                 "total_spaces")
        occupancy = _fraction("occupancy_fraction", occupancy_fraction,
                              allow_zero=True)
        occupied = (round(occupancy * total, 2)
                    if total is not None else None)

    seconds_per_space = (spacing / (speed * 1000.0 / 3600.0)
                         + conflict_delay)
    if occupancy >= 1.0:
        condition = "full"
    elif occupancy < 0.70:
        condition = "easy"
    elif occupancy < 0.85:
        condition = "moderate"
    elif occupancy < 0.95:
        condition = "difficult"
    else:
        condition = "severe"

    result = {
        "occupancy_fraction": round(occupancy, 4),
        "total_spaces": total,
        "occupied_spaces": occupied,
        "vacant_spaces": (round(total - occupied, 2)
                          if total is not None else None),
        "vacant_probability": round(1.0 - occupancy, 4),
        "condition": condition,
        "guidance_system": guidance_system,
        "seconds_per_space_passed": round(seconds_per_space, 3),
        "expected_spaces_passed": None,
        "cruising_distance_m": None,
        "cruising_time_min": None,
        "fixed_time_min": fixed,
        "parking_maneuver_min": maneuver,
        "search_time_min": None,
        "marginal_search_min_per_occupancy_point": None,
    }
    if occupancy < 1.0:
        spaces_passed = occupancy / (1.0 - occupancy)
        cruising_min = spaces_passed * seconds_per_space / 60.0
        if guidance_system:
            cruising_min *= g_factor
        # d(cruising)/d(occupancy), per percentage point (0.01).
        marginal = (seconds_per_space / 60.0
                    / (1.0 - occupancy) ** 2 * 0.01
                    * (g_factor if guidance_system else 1.0))
        result.update({
            "expected_spaces_passed": round(spaces_passed, 3),
            "cruising_distance_m": round(spaces_passed * spacing, 2),
            "cruising_time_min": round(cruising_min, 4),
            "search_time_min": round(fixed + cruising_min + maneuver, 4),
            "marginal_search_min_per_occupancy_point": round(marginal, 5),
        })
    return result
