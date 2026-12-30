"""Agriculture-and-transport screening for Saudi farm logistics.

Preliminary, educational screening only -- NOT farm design, veterinary or
animal-welfare advice, food-safety assessment, irrigation design, or road
investment appraisal.  Every model below is a transparent approximation
whose assumptions are stated so a caller can replace them with local data
(Al-Qassim / Al-Ahsa date harvests, Al-Jouf centre pivots, livestock moved
to market in summer heat, tanker-supplied farms, and rural-road upgrades
are the motivating Saudi settings, but no Saudi standard, regulation, or
official rate is asserted anywhere in this module).

Stated assumptions and limits:

* Date harvest logistics are mass-balance identities: palms x yield per
  palm, spread over a caller-supplied harvest window with a peak-day
  factor, divided by caller-supplied picker productivity, crate size, and
  truck capacity.  Yield, ripening profile, picker rate, and packing
  capacity are caller assumptions; cultivar (Sukkari, Khalas, Ajwa, ...),
  tree age, irrigation, and weather move all of them.  A daily-share
  profile must be supplied by the caller -- this module does not predict
  ripening.  "Pickers needed" assumes every picker works every day of the
  window at the stated rate.
* Livestock heat screening uses the temperature-humidity index
  THI = (1.8T + 32) - (0.55 - 0.0055*RH) * (1.8T - 26) (T in C, RH in %,
  the common Fahrenheit-scale form, so thresholds sit near 68-85) and
  species alert/danger THI
  thresholds plus floor areas and water rates that are screening teaching
  values in this module, NOT a Saudi animal-welfare regulation, a
  veterinary limit, or a transport standard; verify against current
  Ministry of Environment, Water and Agriculture (MEWA) guidance and
  veterinary advice before moving animals.  The maximum-duration curve
  (full base duration at/below the alert THI, half at the danger THI,
  zero 4 THI points above danger) is an invented screening shape to make
  heat/duration trade-offs visible, not an evidence-based safe duration.
  Shade/ventilation enters only as a caller-supplied THI credit; solar
  load, stocking density heat, breed, acclimatisation, fleece, journey
  vibration, and loading stress are absent.  Stocking is a floor-area
  identity (head x area per head vs deck area); it says nothing about
  penning, partitions, headroom, or axle loads.
* Irrigation tanker scheduling is a cycle-time identity: trips are
  demand divided by usable tanker capacity (rounded up), cycle time is
  loaded+empty running at one average speed plus loading/unloading, and
  trips per tanker per day is the whole number of cycles fitting the
  operating day (part cycles do not deliver).  There is no routing,
  queueing at the filling point, water-quality or source-capacity check,
  driver-hours rule, or road restriction.  The multi-field fleet figure
  is a vehicle-hour lower bound for a shared fleet (indivisible trips
  and geography can only push the real fleet up), bracketed by the
  dedicated-fleet total.  Crop water demand is area x depth / efficiency;
  evapotranspiration, soil, salinity, and scheduling are the caller's.
* Rural-road upgrading benefit is a constant-annual-benefit screen:
  vehicle-hours saved (AADT x 365 x length x (1/v_before - 1/v_after))
  at a caller value of time per vehicle-hour, plus vehicle-operating-cost
  saving per vehicle-km, plus an optional produce-loss saving, minus any
  maintenance change, discounted as a (possibly growing) annuity.  It
  assumes AADT, speeds, and unit values stay at the stated levels, no
  induced traffic, no safety/environmental benefit, no construction
  disruption, and no residual value.  It is not a Saudi appraisal
  framework and the discount rate, value of time, and VOC figures are
  caller assumptions.  Prioritisation by benefit-cost ratio is greedy
  under a budget, not a knapsack optimum.
* Cold-chain loss is exponential decay of saleable mass/value:
  survival = (1 - handling loss) * exp(-k * Q10**((T - T_ref)/10) * t),
  with product loss rates k, reference temperatures, and Q10 values that
  are screening teaching values, not measured Saudi shelf-life data and
  not a food-safety model (a load can be unsafe long before it is
  unsaleable, and dates at ambient temperature are a different problem
  from milk without refrigeration).  Temperature is a single constant;
  door openings, pre-cooling, solar gain on a parked truck, and microbial
  growth are absent.  Value loss assumes lost mass had the full unit
  value; downgrading to a lower grade is not modelled.
* Centre-pivot geometry is exact circle/square geometry (irrigated area
  pi*r^2, corners of the circumscribing square unirrigated unless a
  corner-irrigation share is supplied).  Access tracks are radial (and
  optionally perimeter) strips of caller width; the farm layout screen
  arranges pivots on a rectangular grid with straight internal roads and
  ignores wadis, dunes, rock, power/water corridors, and land tenure.

Pure standard library.
"""

import math

__all__ = [
    "LIVESTOCK_PROFILES",
    "COLD_CHAIN_PROFILES",
    "ROAD_SURFACES",
    "date_harvest_logistics",
    "date_harvest_profile",
    "packing_line_requirement",
    "temperature_humidity_index",
    "livestock_heat_screen",
    "livestock_stocking",
    "livestock_journey_plan",
    "irrigation_water_demand",
    "irrigation_tanker_schedule",
    "tanker_schedule_for_fields",
    "rural_road_upgrade_benefit",
    "rural_road_prioritisation",
    "cold_chain_loss_fraction",
    "cold_chain_shipment",
    "cold_chain_max_travel_time_h",
    "cold_chain_temperature_ceiling_c",
    "cold_chain_option_comparison",
    "centre_pivot_geometry",
    "centre_pivot_access",
    "pivot_farm_layout",
    "farm_access_route",
    "harvest_peak_traffic",
    "farm_to_market_screen",
]

# Screening livestock values: THI alert/danger thresholds, floor area per
# head, base journey duration at/below alert, drinking-water rate.
# Teaching values only -- see module docstring.
LIVESTOCK_PROFILES = {
    "sheep": {"thi_alert": 72.0, "thi_danger": 79.0,
              "area_m2_per_head": 0.35, "base_journey_h": 12.0,
              "water_l_per_head_per_h": 0.25},
    "goat": {"thi_alert": 72.0, "thi_danger": 79.0,
             "area_m2_per_head": 0.35, "base_journey_h": 12.0,
             "water_l_per_head_per_h": 0.25},
    "cattle": {"thi_alert": 68.0, "thi_danger": 75.0,
               "area_m2_per_head": 1.6, "base_journey_h": 12.0,
               "water_l_per_head_per_h": 2.0},
    "camel": {"thi_alert": 78.0, "thi_danger": 85.0,
              "area_m2_per_head": 2.5, "base_journey_h": 16.0,
              "water_l_per_head_per_h": 1.0},
    "poultry": {"thi_alert": 70.0, "thi_danger": 77.0,
                "area_m2_per_head": 0.05, "base_journey_h": 8.0,
                "water_l_per_head_per_h": 0.01},
}

_LIVESTOCK_ALIASES = {
    "sheep": "sheep", "lamb": "sheep", "lambs": "sheep",
    "goat": "goat", "goats": "goat",
    "cattle": "cattle", "cow": "cattle", "cows": "cattle",
    "bull": "cattle", "bulls": "cattle",
    "camel": "camel", "camels": "camel",
    "poultry": "poultry", "chicken": "poultry", "chickens": "poultry",
    "broiler": "poultry", "broilers": "poultry",
}

# Screening cold-chain loss rates: fractional loss rate k per hour at the
# reference temperature, scaled by Q10 per 10 C.  Teaching values only.
COLD_CHAIN_PROFILES = {
    "dates": {"loss_rate_per_h": 0.002, "reference_temp_c": 25.0,
              "q10": 2.0},
    "milk": {"loss_rate_per_h": 0.02, "reference_temp_c": 4.0, "q10": 3.0},
    "meat": {"loss_rate_per_h": 0.01, "reference_temp_c": 4.0, "q10": 3.0},
    "tomatoes": {"loss_rate_per_h": 0.008, "reference_temp_c": 20.0,
                 "q10": 2.5},
    "leafy_vegetables": {"loss_rate_per_h": 0.015,
                         "reference_temp_c": 5.0, "q10": 3.0},
    "eggs": {"loss_rate_per_h": 0.004, "reference_temp_c": 15.0,
             "q10": 2.0},
}

# Screening farm-access surface defaults: average speed and a relative
# vehicle-operating-cost index (paved = 1).  Caller-overridable.
ROAD_SURFACES = {
    "earth": {"speed_kmh": 25.0, "voc_index": 1.6},
    "gravel": {"speed_kmh": 40.0, "voc_index": 1.3},
    "paved": {"speed_kmh": 70.0, "voc_index": 1.0},
}


# ---------------------------------------------------------------- validation
def _num(name, value, *, allow_zero=False, signed=False, maximum=None,
         minimum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if not signed:
        if allow_zero:
            if value < 0:
                raise ValueError(f"{name} must be >= 0, got {value!r}")
        elif value <= 0:
            raise ValueError(f"{name} must be > 0, got {value!r}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    return float(value)


def _int(name, value, *, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value!r}")
    return value


def _share(name, value, *, allow_zero=True, allow_one=True):
    v = _num(name, value, allow_zero=True)
    if v > 1.0 or (not allow_zero and v == 0.0) or (not allow_one and v == 1.0):
        lo = "[" if allow_zero else "("
        hi = "]" if allow_one else ")"
        raise ValueError(f"{name} must be in {lo}0, 1{hi}, got {value!r}")
    return v


def _sequence(name, values):
    if isinstance(values, (str, bytes, dict)) or not hasattr(values, "__iter__"):
        raise TypeError(f"{name} must be a sequence")
    return list(values)


def _name(value, fallback):
    if value is None:
        return fallback
    if not isinstance(value, str) or not value.strip():
        raise TypeError("names must be non-empty strings")
    return value


def _species(value):
    if not isinstance(value, str):
        raise TypeError("species must be a string")
    key = value.strip().lower().replace(" ", "_").replace("-", "_")
    if key not in _LIVESTOCK_ALIASES:
        raise ValueError(
            f"species must be one of {sorted(LIVESTOCK_PROFILES)}, "
            f"got {value!r}")
    return _LIVESTOCK_ALIASES[key]


def _product(value):
    if not isinstance(value, str):
        raise TypeError("product must be a string")
    key = value.strip().lower().replace(" ", "_").replace("-", "_")
    aliases = {"date": "dates", "tomato": "tomatoes", "egg": "eggs",
               "leafy_vegetable": "leafy_vegetables",
               "leafy_greens": "leafy_vegetables"}
    key = aliases.get(key, key)
    if key not in COLD_CHAIN_PROFILES:
        raise ValueError(
            f"product must be one of {sorted(COLD_CHAIN_PROFILES)}, "
            f"got {value!r}")
    return key


def _cold_params(product, temp_c, loss_rate_per_h, q10, reference_temp_c):
    profile = COLD_CHAIN_PROFILES[_product(product)]
    k = (profile["loss_rate_per_h"] if loss_rate_per_h is None
         else _num("loss_rate_per_h", loss_rate_per_h))
    q = profile["q10"] if q10 is None else _num("q10", q10)
    if q < 1.0:
        raise ValueError(
            f"q10 must be >= 1 (loss does not fall as temperature rises "
            f"in this model), got {q10!r}")
    ref = (profile["reference_temp_c"] if reference_temp_c is None
           else _num("reference_temp_c", reference_temp_c, signed=True,
                     minimum=-30.0, maximum=60.0))
    temp = (ref if temp_c is None
            else _num("temp_c", temp_c, signed=True,
                      minimum=-30.0, maximum=70.0))
    effective_k = k * q ** ((temp - ref) / 10.0)
    return k, q, ref, temp, effective_k


def _travel_hours(travel_h, distance_km, speed_kmh, where=""):
    """Exactly one of travel_h or (distance_km, speed_kmh)."""
    if travel_h is not None and (distance_km is not None
                                 or speed_kmh is not None):
        raise ValueError(
            f"{where}give travel_h or distance_km+speed_kmh, not both")
    if travel_h is not None:
        return _num(f"{where}travel_h", travel_h, allow_zero=True)
    if distance_km is None or speed_kmh is None:
        raise ValueError(
            f"{where}give travel_h or both distance_km and speed_kmh")
    dist = _num(f"{where}distance_km", distance_km, allow_zero=True)
    speed = _num(f"{where}speed_kmh", speed_kmh)
    return dist / speed


# ------------------------------------------------------------- date harvest
def date_harvest_logistics(palms, yield_kg_per_palm, harvest_window_days, *,
                           truck_capacity_t=10.0, picker_kg_per_day=150.0,
                           crate_kg=10.0, peak_factor=1.3,
                           packing_capacity_t_per_day=None):
    """Date harvest mass, labour, crates, and truck loads (screening).

    Total mass is ``palms * yield_kg_per_palm``; the average day spreads
    it evenly over the window and the peak day is the average times
    ``peak_factor`` (which therefore cannot exceed the window length, or
    the peak day would exceed the whole harvest).  Pickers and truck
    loads round up; picker-days and crates do not hide the rounding.
    """
    palms_v = _int("palms", palms, minimum=0)
    yield_kg = _num("yield_kg_per_palm", yield_kg_per_palm, allow_zero=True)
    window = _int("harvest_window_days", harvest_window_days, minimum=1)
    capacity_t = _num("truck_capacity_t", truck_capacity_t)
    picker_rate = _num("picker_kg_per_day", picker_kg_per_day)
    crate = _num("crate_kg", crate_kg)
    peak = _num("peak_factor", peak_factor)
    if peak < 1.0:
        raise ValueError(f"peak_factor must be >= 1, got {peak_factor!r}")
    if peak > window:
        raise ValueError(
            f"peak_factor ({peak}) exceeds harvest_window_days ({window}): "
            "the peak day would exceed the whole harvest")
    packing = (None if packing_capacity_t_per_day is None
               else _num("packing_capacity_t_per_day",
                         packing_capacity_t_per_day))

    total_kg = palms_v * yield_kg
    total_t = total_kg / 1000.0
    avg_daily_t = total_t / window
    peak_daily_t = avg_daily_t * peak
    picker_days = total_kg / picker_rate
    return {
        "palms": palms_v,
        "total_kg": round(total_kg, 4),
        "total_t": round(total_t, 4),
        "harvest_window_days": window,
        "avg_daily_t": round(avg_daily_t, 4),
        "peak_daily_t": round(peak_daily_t, 4),
        "crates_total": math.ceil(total_kg / crate) if total_kg > 0 else 0,
        "crates_peak_day": (math.ceil(peak_daily_t * 1000.0 / crate)
                            if peak_daily_t > 0 else 0),
        "picker_days": round(picker_days, 4),
        "pickers_needed": (math.ceil(picker_days / window)
                           if picker_days > 0 else 0),
        "truck_loads_total": (math.ceil(total_t / capacity_t)
                              if total_t > 0 else 0),
        "truck_loads_peak_day": (math.ceil(peak_daily_t / capacity_t)
                                 if peak_daily_t > 0 else 0),
        "truck_capacity_t": capacity_t,
        "packing_capacity_t_per_day": packing,
        "packing_keeps_up_with_peak": (
            None if packing is None else packing >= peak_daily_t),
        "packing_days_to_clear_total": (
            None if packing is None else round(total_t / packing, 4)),
        "assumption": "mass-balance identities with caller yield, picker "
                      "rate, crate and truck size; no ripening forecast",
    }


def date_harvest_profile(total_tonnes, daily_shares):
    """Daily harvest tonnages from caller-supplied shares of the total.

    ``daily_shares`` must be non-negative and sum to 1 (within 1e-6);
    shares are used as given, never silently renormalised, because a
    profile summing to 0.9 is a data error, not a rounding choice.
    """
    total = _num("total_tonnes", total_tonnes, allow_zero=True)
    shares = [_share(f"daily_shares[{i}]", s)
              for i, s in enumerate(_sequence("daily_shares", daily_shares))]
    if not shares:
        raise ValueError("daily_shares must not be empty")
    if abs(sum(shares) - 1.0) > 1e-6:
        raise ValueError(
            f"daily_shares must sum to 1, got {sum(shares)!r}")
    rows, cumulative = [], 0.0
    for i, share in enumerate(shares):
        cumulative += share
        rows.append({
            "day": i + 1,
            "share": share,
            "tonnes": round(total * share, 4),
            "cumulative_share": round(cumulative, 6),
            "cumulative_tonnes": round(total * cumulative, 4),
        })
    peak = max(rows, key=lambda r: r["share"])

    def day_reaching(fraction):
        for row in rows:
            if row["cumulative_share"] >= fraction - 1e-9:
                return row["day"]
        return None  # pragma: no cover - shares sum to 1

    return {
        "total_tonnes": total,
        "days": rows,
        "window_days": len(rows),
        "peak_day": peak["day"],
        "peak_day_tonnes": peak["tonnes"],
        "peak_share": peak["share"],
        "avg_daily_tonnes": round(total / len(rows), 4),
        "peak_to_average_ratio": (
            round(peak["share"] * len(rows), 4) if total > 0 else None),
        "day_reaching_half": day_reaching(0.5),
        "day_reaching_90pct": day_reaching(0.9),
        "assumption": "caller-supplied ripening shares, used as given",
    }


def packing_line_requirement(daily_tonnes, line_capacity_t_per_hour, *,
                             operating_hours_per_day=10.0,
                             target_utilisation=0.85):
    """Packing lines so utilisation stays at/below a target (identity)."""
    daily = _num("daily_tonnes", daily_tonnes, allow_zero=True)
    line_cap = _num("line_capacity_t_per_hour", line_capacity_t_per_hour)
    hours = _num("operating_hours_per_day", operating_hours_per_day,
                 maximum=24.0)
    util_target = _share("target_utilisation", target_utilisation,
                         allow_zero=False)
    per_line_day = line_cap * hours
    required = (math.ceil(daily / (per_line_day * util_target))
                if daily > 0 else 0)
    return {
        "daily_tonnes": daily,
        "capacity_per_line_t_per_day": round(per_line_day, 4),
        "target_utilisation": util_target,
        "required_lines": required,
        "installed_capacity_t_per_day": round(required * per_line_day, 4),
        "utilisation_at_required": (
            round(daily / (required * per_line_day), 4)
            if required > 0 else None),
        "utilisation_with_one_fewer": (
            round(daily / ((required - 1) * per_line_day), 4)
            if required > 1 else None),
        "assumption": "utilisation identity; grade-out, downtime beyond "
                      "the utilisation target, and labour not modelled",
    }


# ------------------------------------------------------------- livestock
def temperature_humidity_index(temp_c, relative_humidity_pct):
    """THI = (1.8T + 32) - (0.55 - 0.0055*RH) * (1.8T - 26).

    T is in C and RH in %; the result is on the common Fahrenheit-scale
    THI (alert thresholds near 68-78 in the species profiles).  At 100%
    RH the index equals air temperature in Fahrenheit by construction;
    dry desert air pulls it well below that, which is why air
    temperature alone misleads for Gulf summer transport.
    """
    temp = _num("temp_c", temp_c, signed=True, minimum=-20.0, maximum=65.0)
    rh = _num("relative_humidity_pct", relative_humidity_pct,
              allow_zero=True, maximum=100.0)
    return round((1.8 * temp + 32.0)
                 - (0.55 - 0.0055 * rh) * (1.8 * temp - 26.0), 4)


def livestock_heat_screen(species, temp_c, relative_humidity_pct,
                          journey_h, *, ventilation_credit_thi=0.0,
                          base_journey_h=None):
    """Heat screen for a livestock journey of a stated duration.

    Effective THI is ambient THI minus a caller ``ventilation_credit_thi``
    (shade, fans, night running -- the caller owns the size of the
    credit, capped at 5 points so it cannot wish away a heatwave).
    Maximum screened duration falls from the species base at/below the
    alert THI to half at the danger THI and to zero 4 points above it;
    see the module docstring -- this shape is a screening device, not a
    welfare standard.
    """
    key = _species(species)
    profile = LIVESTOCK_PROFILES[key]
    journey = _num("journey_h", journey_h, allow_zero=True)
    credit = _num("ventilation_credit_thi", ventilation_credit_thi,
                  allow_zero=True, maximum=5.0)
    base = (profile["base_journey_h"] if base_journey_h is None
            else _num("base_journey_h", base_journey_h))
    thi = temperature_humidity_index(temp_c, relative_humidity_pct)
    effective = thi - credit
    alert, danger = profile["thi_alert"], profile["thi_danger"]
    if effective <= alert:
        band, fraction = "below_alert", 1.0
    elif effective <= danger:
        band = "alert"
        fraction = 1.0 - 0.5 * (effective - alert) / (danger - alert)
    elif effective <= danger + 4.0:
        band = "danger"
        fraction = 0.5 - 0.5 * (effective - danger) / 4.0
    else:
        band, fraction = "emergency", 0.0
    max_h = base * fraction
    return {
        "species": key,
        "temp_c": _num("temp_c", temp_c, signed=True),
        "relative_humidity_pct": _num(
            "relative_humidity_pct", relative_humidity_pct, allow_zero=True),
        "thi": thi,
        "ventilation_credit_thi": credit,
        "effective_thi": round(effective, 4),
        "thi_alert": alert,
        "thi_danger": danger,
        "band": band,
        "base_journey_h": base,
        "max_screened_duration_h": round(max_h, 4),
        "journey_h": journey,
        "within_screen": journey <= max_h and max_h > 0,
        "consider_night_departure": band in ("danger", "emergency"),
        "assumption": "screening THI thresholds and duration curve; not "
                      "a welfare regulation or veterinary limit",
    }


def livestock_stocking(head, species, deck_area_m2, *,
                       max_decks_per_truck=2, area_m2_per_head=None):
    """Decks/trucks for a consignment from a floor-area identity.

    Head per deck rounds down (a part animal does not fit), decks and
    trucks round up.  A deck too small for one animal is an error, not a
    zero-capacity truck.
    """
    head_v = _int("head", head, minimum=0)
    key = _species(species)
    deck = _num("deck_area_m2", deck_area_m2)
    max_decks = _int("max_decks_per_truck", max_decks_per_truck, minimum=1)
    per_head = (LIVESTOCK_PROFILES[key]["area_m2_per_head"]
                if area_m2_per_head is None
                else _num("area_m2_per_head", area_m2_per_head))
    head_per_deck = math.floor(deck / per_head)
    if head_per_deck < 1:
        raise ValueError(
            f"deck_area_m2 ({deck}) fits no {key} at {per_head} m2/head")
    decks = math.ceil(head_v / head_per_deck) if head_v > 0 else 0
    trucks = math.ceil(decks / max_decks) if decks > 0 else 0
    capacity = trucks * max_decks * head_per_deck
    return {
        "species": key,
        "head": head_v,
        "area_m2_per_head": per_head,
        "area_required_m2": round(head_v * per_head, 4),
        "deck_area_m2": deck,
        "head_per_deck": head_per_deck,
        "decks_required": decks,
        "max_decks_per_truck": max_decks,
        "trucks_required": trucks,
        "capacity_head": capacity,
        "utilisation": round(head_v / capacity, 4) if capacity else None,
        "assumption": "floor-area identity with screening area per head; "
                      "penning, headroom and axle loads not modelled",
    }


def livestock_journey_plan(head, species, distance_km, avg_speed_kmh,
                           temp_c, relative_humidity_pct, *,
                           deck_area_m2=None, max_decks_per_truck=2,
                           rest_interval_h=None, rest_duration_h=0.5,
                           ventilation_credit_thi=0.0,
                           water_l_per_head_per_h=None):
    """Journey time, rests, water, stocking, and heat screen together.

    Rests are intermediate stops: a journey of exactly one rest interval
    needs none, twice the interval needs one.  ``rest_interval_h``
    defaults to the species base journey duration.  The heat screen is
    applied to elapsed time including rests (stated assumption; shaded
    unloading would argue for driving time only).  Water is a caller/
    profile rate times head times elapsed hours -- a planning quantity,
    not a watering regime.
    """
    head_v = _int("head", head, minimum=0)
    key = _species(species)
    profile = LIVESTOCK_PROFILES[key]
    distance = _num("distance_km", distance_km, allow_zero=True)
    speed = _num("avg_speed_kmh", avg_speed_kmh)
    interval = (profile["base_journey_h"] if rest_interval_h is None
                else _num("rest_interval_h", rest_interval_h))
    rest_dur = _num("rest_duration_h", rest_duration_h, allow_zero=True)
    water_rate = (profile["water_l_per_head_per_h"]
                  if water_l_per_head_per_h is None
                  else _num("water_l_per_head_per_h",
                            water_l_per_head_per_h, allow_zero=True))
    driving_h = distance / speed
    rests = (max(0, math.ceil(driving_h / interval) - 1)
             if driving_h > 0 else 0)
    elapsed_h = driving_h + rests * rest_dur
    heat = livestock_heat_screen(
        key, temp_c, relative_humidity_pct, elapsed_h,
        ventilation_credit_thi=ventilation_credit_thi)
    stocking = (None if deck_area_m2 is None else livestock_stocking(
        head_v, key, deck_area_m2, max_decks_per_truck=max_decks_per_truck))
    return {
        "species": key,
        "head": head_v,
        "distance_km": distance,
        "driving_h": round(driving_h, 4),
        "rest_interval_h": interval,
        "rests": rests,
        "rest_duration_h": rest_dur,
        "elapsed_h": round(elapsed_h, 4),
        "water_l": round(head_v * water_rate * elapsed_h, 4),
        "water_l_per_head": round(water_rate * elapsed_h, 4),
        "heat": heat,
        "stocking": stocking,
        "flags": (["heat_screen_exceeded"] if not heat["within_screen"]
                  else []) + (["consider_night_departure"]
                              if heat["consider_night_departure"] else []),
        "assumption": "heat screen on elapsed time incl. rests; screening "
                      "thresholds, not a welfare standard",
    }


# ------------------------------------------------------------- irrigation
def irrigation_water_demand(area_ha, application_mm_per_day, *,
                            application_efficiency=0.85,
                            leaching_fraction=0.0):
    """Daily irrigation water volume from area and application depth.

    Net volume is area x depth (1 ha x 1 mm = 10 m3); gross volume adds
    the leaching fraction and divides by application efficiency.
    """
    area = _num("area_ha", area_ha, allow_zero=True)
    depth = _num("application_mm_per_day", application_mm_per_day,
                 allow_zero=True)
    efficiency = _share("application_efficiency", application_efficiency,
                        allow_zero=False)
    leaching = _share("leaching_fraction", leaching_fraction)
    net = area * depth * 10.0
    gross = net * (1.0 + leaching) / efficiency
    return {
        "area_ha": area,
        "application_mm_per_day": depth,
        "net_m3_per_day": round(net, 4),
        "gross_m3_per_day": round(gross, 4),
        "gross_litres_per_second_continuous": round(gross * 1000.0 / 86400.0, 4),
        "application_efficiency": efficiency,
        "leaching_fraction": leaching,
        "assumption": "area x depth / efficiency; crop ET, soil and "
                      "salinity are caller inputs, not modelled",
    }


def irrigation_tanker_schedule(daily_demand_m3, tanker_capacity_m3,
                               one_way_distance_km, avg_speed_kmh, *,
                               loading_min=15.0, unloading_min=15.0,
                               operating_hours_per_day=12.0,
                               usable_capacity_share=0.95,
                               fleet_size=None):
    """Tanker trips and fleet for a daily irrigation demand (identity).

    Trips round up on usable capacity; trips per tanker per day is the
    whole number of cycles fitting the operating day.  If one cycle is
    longer than the operating day the schedule is reported infeasible
    with ``tankers_required=None`` rather than inventing a fleet.
    """
    demand = _num("daily_demand_m3", daily_demand_m3, allow_zero=True)
    capacity = _num("tanker_capacity_m3", tanker_capacity_m3)
    distance = _num("one_way_distance_km", one_way_distance_km,
                    allow_zero=True)
    speed = _num("avg_speed_kmh", avg_speed_kmh)
    loading = _num("loading_min", loading_min, allow_zero=True)
    unloading = _num("unloading_min", unloading_min, allow_zero=True)
    operating = _num("operating_hours_per_day", operating_hours_per_day,
                     maximum=24.0)
    usable_share = _share("usable_capacity_share", usable_capacity_share,
                          allow_zero=False)
    fleet = (None if fleet_size is None
             else _int("fleet_size", fleet_size, minimum=0))
    usable = capacity * usable_share
    trips = math.ceil(demand / usable) if demand > 0 else 0
    cycle_h = 2.0 * distance / speed + (loading + unloading) / 60.0
    trips_per_tanker = math.floor(operating / cycle_h) if cycle_h > 0 else 0
    feasible = trips == 0 or trips_per_tanker > 0
    tankers = (math.ceil(trips / trips_per_tanker)
               if trips > 0 and trips_per_tanker > 0 else
               0 if trips == 0 else None)
    vehicle_hours = trips * cycle_h
    fleet_trips = None if fleet is None else fleet * trips_per_tanker
    delivered = (None if fleet is None
                 else min(demand, fleet_trips * usable))
    return {
        "daily_demand_m3": demand,
        "usable_capacity_m3": round(usable, 4),
        "trips_required": trips,
        "cycle_h": round(cycle_h, 4),
        "round_trip_km": round(2.0 * distance, 4),
        "vehicle_km_per_day": round(trips * 2.0 * distance, 4),
        "vehicle_hours_per_day": round(vehicle_hours, 4),
        "operating_hours_per_day": operating,
        "trips_per_tanker_per_day": trips_per_tanker,
        "feasible_within_operating_day": feasible,
        "tankers_required": tankers,
        "utilisation_at_required": (
            round(vehicle_hours / (tankers * operating), 4)
            if tankers else None),
        "delivered_capacity_m3": round(trips * usable, 4),
        "surplus_capacity_m3": round(trips * usable - demand, 4),
        "fleet_size": fleet,
        "fleet_trips_per_day": fleet_trips,
        "fleet_delivered_m3": (None if delivered is None
                               else round(delivered, 4)),
        "shortfall_m3": (None if delivered is None
                         else round(demand - delivered, 4)),
        "fleet_meets_demand": (None if delivered is None
                               else delivered >= demand - 1e-9),
        "assumption": "cycle-time identity; no routing, filling-point "
                      "queue, source capacity, or driver-hours rule",
    }


def tanker_schedule_for_fields(fields, tanker_capacity_m3, *,
                               avg_speed_kmh=40.0, loading_min=15.0,
                               unloading_min=15.0,
                               operating_hours_per_day=12.0,
                               usable_capacity_share=0.95,
                               target_utilisation=0.85):
    """Tanker work for several fields, with shared/dedicated fleet bounds.

    Each field is a dict: ``name``, ``daily_demand_m3``,
    ``one_way_distance_km``, optional ``avg_speed_kmh``.  The shared
    fleet is a vehicle-hour lower bound at the target utilisation;
    indivisible trips and geography can only raise the real fleet, and
    the dedicated total (one fleet per field) brackets it from above.
    """
    operating = _num("operating_hours_per_day", operating_hours_per_day,
                     maximum=24.0)
    util_target = _share("target_utilisation", target_utilisation,
                         allow_zero=False)
    raw = _sequence("fields", fields)
    if not raw:
        raise ValueError("fields must not be empty")
    rows, seen = [], set()
    for i, field in enumerate(raw):
        if not isinstance(field, dict):
            raise TypeError(f"fields[{i}] must be a dict")
        name = _name(field.get("name"), f"field_{i + 1}")
        if name in seen:
            raise ValueError(f"duplicate field name {name!r}")
        seen.add(name)
        if "daily_demand_m3" not in field or \
                "one_way_distance_km" not in field:
            raise ValueError(
                f"fields[{i}] needs 'daily_demand_m3' and "
                "'one_way_distance_km'")
        schedule = irrigation_tanker_schedule(
            field["daily_demand_m3"], tanker_capacity_m3,
            field["one_way_distance_km"],
            field.get("avg_speed_kmh", avg_speed_kmh),
            loading_min=loading_min, unloading_min=unloading_min,
            operating_hours_per_day=operating,
            usable_capacity_share=usable_capacity_share)
        rows.append({"name": name, **schedule})
    total_demand = sum(r["daily_demand_m3"] for r in rows)
    total_trips = sum(r["trips_required"] for r in rows)
    total_vh = sum(r["vehicle_hours_per_day"] for r in rows)
    dedicated = (sum(r["tankers_required"] for r in rows)
                 if all(r["tankers_required"] is not None for r in rows)
                 else None)
    shared = (math.ceil(total_vh / (operating * util_target))
              if total_vh > 0 else 0)
    return {
        "fields": rows,
        "total_daily_demand_m3": round(total_demand, 4),
        "total_trips_per_day": total_trips,
        "total_vehicle_km_per_day": round(
            sum(r["vehicle_km_per_day"] for r in rows), 4),
        "total_vehicle_hours_per_day": round(total_vh, 4),
        "target_utilisation": util_target,
        "shared_fleet_lower_bound": shared,
        "dedicated_fleet_total": dedicated,
        "all_fields_feasible": all(
            r["feasible_within_operating_day"] for r in rows),
        "assumption": "shared fleet is a vehicle-hour lower bound, not a "
                      "routed schedule; dedicated total brackets it above",
    }


# ------------------------------------------------------------- rural roads
def rural_road_upgrade_benefit(length_km, aadt, speed_before_kmh,
                               speed_after_kmh, voc_before_sar_per_km,
                               voc_after_sar_per_km,
                               value_of_time_sar_per_vehicle_hour,
                               capex_sar, *,
                               annual_maintenance_change_sar=0.0,
                               discount_rate=0.06, appraisal_years=20,
                               annual_benefit_growth_rate=0.0,
                               produce_tonnes_per_year=None,
                               produce_value_sar_per_tonne=None,
                               produce_loss_before_share=None,
                               produce_loss_after_share=None):
    """Annual benefit, NPV, and BCR of a rural-road upgrade (screen).

    Benefits are time saved at a caller value per vehicle-hour plus VOC
    saving per vehicle-km plus an optional produce-loss saving (all four
    produce parameters together, or none).  A signed result is returned
    as computed -- an "upgrade" that slows traffic shows a negative time
    benefit rather than being quietly floored at zero.  See the module
    docstring for what is excluded.
    """
    length = _num("length_km", length_km)
    aadt_v = _num("aadt", aadt, allow_zero=True)
    speed_b = _num("speed_before_kmh", speed_before_kmh)
    speed_a = _num("speed_after_kmh", speed_after_kmh)
    voc_b = _num("voc_before_sar_per_km", voc_before_sar_per_km,
                 allow_zero=True)
    voc_a = _num("voc_after_sar_per_km", voc_after_sar_per_km,
                 allow_zero=True)
    vot = _num("value_of_time_sar_per_vehicle_hour",
               value_of_time_sar_per_vehicle_hour, allow_zero=True)
    capex = _num("capex_sar", capex_sar, allow_zero=True)
    maintenance = _num("annual_maintenance_change_sar",
                       annual_maintenance_change_sar, signed=True)
    discount = _num("discount_rate", discount_rate, allow_zero=True,
                    maximum=0.5)
    years = _int("appraisal_years", appraisal_years, minimum=1, maximum=100)
    growth = _num("annual_benefit_growth_rate",
                  annual_benefit_growth_rate, signed=True,
                  minimum=-0.5, maximum=0.5)
    produce = (produce_tonnes_per_year, produce_value_sar_per_tonne,
               produce_loss_before_share, produce_loss_after_share)
    if any(p is None for p in produce) and any(p is not None for p in produce):
        raise ValueError(
            "produce benefit needs all of produce_tonnes_per_year, "
            "produce_value_sar_per_tonne, produce_loss_before_share and "
            "produce_loss_after_share, or none of them")
    produce_benefit = 0.0
    if produce[0] is not None:
        tonnes = _num("produce_tonnes_per_year", produce[0], allow_zero=True)
        value = _num("produce_value_sar_per_tonne", produce[1],
                     allow_zero=True)
        loss_b = _share("produce_loss_before_share", produce[2])
        loss_a = _share("produce_loss_after_share", produce[3])
        produce_benefit = tonnes * value * (loss_b - loss_a)

    vehicle_km = aadt_v * 365.0 * length
    hours_saved = aadt_v * 365.0 * length * (1.0 / speed_b - 1.0 / speed_a)
    time_benefit = hours_saved * vot
    voc_benefit = vehicle_km * (voc_b - voc_a)
    gross = time_benefit + voc_benefit + produce_benefit
    net_annual = gross - maintenance
    if discount == growth:
        annuity = years / (1.0 + discount)
    else:
        annuity = (1.0 - ((1.0 + growth) / (1.0 + discount)) ** years) \
            / (discount - growth)
    pv_benefits = net_annual * annuity
    discounted_payback = None
    cumulative = 0.0
    for year in range(1, years + 1):
        cumulative += net_annual * (1.0 + growth) ** (year - 1) \
            / (1.0 + discount) ** year
        if cumulative >= capex:
            discounted_payback = year
            break
    return {
        "length_km": length,
        "aadt": aadt_v,
        "annual_vehicle_km": round(vehicle_km, 4),
        "travel_time_before_min": round(length / speed_b * 60.0, 4),
        "travel_time_after_min": round(length / speed_a * 60.0, 4),
        "vehicle_hours_saved_per_year": round(hours_saved, 4),
        "time_benefit_sar_per_year": round(time_benefit, 2),
        "voc_benefit_sar_per_year": round(voc_benefit, 2),
        "produce_loss_benefit_sar_per_year": round(produce_benefit, 2),
        "gross_benefit_sar_per_year": round(gross, 2),
        "annual_maintenance_change_sar": maintenance,
        "net_annual_benefit_sar": round(net_annual, 2),
        "capex_sar": capex,
        "discount_rate": discount,
        "appraisal_years": years,
        "annuity_factor": round(annuity, 6),
        "pv_net_benefits_sar": round(pv_benefits, 2),
        "npv_sar": round(pv_benefits - capex, 2),
        "benefit_cost_ratio": (round(pv_benefits / capex, 4)
                               if capex > 0 else None),
        "simple_payback_years": (round(capex / net_annual, 4)
                                 if net_annual > 0 else None),
        "discounted_payback_year": discounted_payback,
        "assumption": "constant AADT/speeds/unit values, growing-annuity "
                      "discounting; no induced traffic, safety or "
                      "environmental benefit, or residual value",
    }


def rural_road_prioritisation(projects, *, budget_sar=None):
    """Rank road-upgrade projects by BCR, greedy-select under a budget.

    Each project is a dict with ``name`` plus the keyword arguments of
    :func:`rural_road_upgrade_benefit`.  Ranking is BCR descending, then
    NPV descending, then name (deterministic); a zero-capex project has
    no BCR and ranks by NPV ahead of ratio-ranked projects only if its
    NPV is positive -- stated here because any such rule is a choice.
    Greedy selection takes projects in rank order while they fit the
    remaining budget; it is not a knapsack optimum.
    """
    budget = (None if budget_sar is None
              else _num("budget_sar", budget_sar, allow_zero=True))
    raw = _sequence("projects", projects)
    if not raw:
        raise ValueError("projects must not be empty")
    rows, seen = [], set()
    for i, project in enumerate(raw):
        if not isinstance(project, dict):
            raise TypeError(f"projects[{i}] must be a dict")
        name = _name(project.get("name"), f"project_{i + 1}")
        if name in seen:
            raise ValueError(f"duplicate project name {name!r}")
        seen.add(name)
        kwargs = {k: v for k, v in project.items() if k != "name"}
        try:
            result = rural_road_upgrade_benefit(**kwargs)
        except TypeError as exc:
            raise ValueError(f"projects[{i}] ({name}): {exc}") from exc
        rows.append({"name": name, **result})

    def rank_key(row):
        bcr = row["benefit_cost_ratio"]
        # Zero-capex positive-NPV projects first, then BCR, NPV, name.
        return (0 if bcr is None and row["npv_sar"] > 0 else 1,
                -(bcr if bcr is not None else 0.0),
                -row["npv_sar"], row["name"])

    rows.sort(key=rank_key)
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    if budget is None:
        selected = [r["name"] for r in rows]
        spent = sum(r["capex_sar"] for r in rows)
    else:
        selected, spent = [], 0.0
        for row in rows:
            if spent + row["capex_sar"] <= budget + 1e-9:
                selected.append(row["name"])
                spent += row["capex_sar"]
    selected_rows = [r for r in rows if r["name"] in set(selected)]
    total_capex = sum(r["capex_sar"] for r in rows)
    total_pv = sum(r["pv_net_benefits_sar"] for r in rows)
    return {
        "projects": rows,
        "ranking": [r["name"] for r in rows],
        "total_capex_sar": round(total_capex, 2),
        "total_npv_sar": round(sum(r["npv_sar"] for r in rows), 2),
        "portfolio_benefit_cost_ratio": (
            round(total_pv / total_capex, 4) if total_capex > 0 else None),
        "budget_sar": budget,
        "selected_projects": selected,
        "selected_capex_sar": round(spent, 2),
        "budget_remaining_sar": (None if budget is None
                                 else round(budget - spent, 2)),
        "selected_npv_sar": round(
            sum(r["npv_sar"] for r in selected_rows), 2),
        "assumption": "ranked by BCR then NPV; budget selection is "
                      "greedy in rank order, not a knapsack optimum",
    }


# ------------------------------------------------------------- cold chain
def cold_chain_loss_fraction(travel_h, product="dates", *, temp_c=None,
                             handling_loss_share=0.0, loss_rate_per_h=None,
                             q10=None, reference_temp_c=None):
    """Fraction of saleable mass/value lost over a journey (screen).

    ``1 - (1 - handling) * exp(-k_eff * t)`` with
    ``k_eff = k * Q10**((T - T_ref)/10)``.  At zero travel time the loss
    is exactly the handling loss; it approaches 1 (and rounds to
    1.0 at extreme heat/time).
    """
    hours = _num("travel_h", travel_h, allow_zero=True)
    handling = _share("handling_loss_share", handling_loss_share,
                      allow_one=False)
    _, _, _, _, effective_k = _cold_params(
        product, temp_c, loss_rate_per_h, q10, reference_temp_c)
    return round(1.0 - (1.0 - handling) * math.exp(-effective_k * hours), 6)


def cold_chain_shipment(tonnes, value_sar_per_tonne, *, travel_h=None,
                        distance_km=None, speed_kmh=None, product="dates",
                        temp_c=None, handling_loss_share=0.0,
                        transport_cost_sar=0.0, refrigeration_cost_sar=0.0,
                        loss_rate_per_h=None, q10=None,
                        reference_temp_c=None):
    """Delivered mass/value of one shipment after cold-chain loss.

    Give exactly one of ``travel_h`` or ``distance_km`` + ``speed_kmh``.
    Net value subtracts transport and refrigeration costs from the
    delivered value; lost mass is valued at the full unit value.
    """
    tonnes_v = _num("tonnes", tonnes, allow_zero=True)
    value = _num("value_sar_per_tonne", value_sar_per_tonne, allow_zero=True)
    hours = _travel_hours(travel_h, distance_km, speed_kmh)
    transport = _num("transport_cost_sar", transport_cost_sar,
                     allow_zero=True)
    refrigeration = _num("refrigeration_cost_sar", refrigeration_cost_sar,
                         allow_zero=True)
    k, q, ref, temp, effective_k = _cold_params(
        product, temp_c, loss_rate_per_h, q10, reference_temp_c)
    loss = cold_chain_loss_fraction(
        hours, product, temp_c=temp, handling_loss_share=handling_loss_share,
        loss_rate_per_h=k, q10=q, reference_temp_c=ref)
    initial_value = tonnes_v * value
    delivered_value = initial_value * (1.0 - loss)
    return {
        "product": _product(product),
        "tonnes": tonnes_v,
        "travel_h": round(hours, 4),
        "temp_c": temp,
        "reference_temp_c": ref,
        "effective_loss_rate_per_h": round(effective_k, 6),
        "loss_fraction": loss,
        "loss_pct": round(100.0 * loss, 4),
        "lost_tonnes": round(tonnes_v * loss, 4),
        "delivered_tonnes": round(tonnes_v * (1.0 - loss), 4),
        "initial_value_sar": round(initial_value, 2),
        "lost_value_sar": round(initial_value * loss, 2),
        "delivered_value_sar": round(delivered_value, 2),
        "transport_cost_sar": transport,
        "refrigeration_cost_sar": refrigeration,
        "net_value_sar": round(delivered_value - transport
                               - refrigeration, 2),
        "net_value_per_initial_tonne_sar": (
            round((delivered_value - transport - refrigeration) / tonnes_v, 2)
            if tonnes_v > 0 else None),
        "assumption": "exponential saleable-mass decay at constant "
                      "temperature; screening rates, not food safety",
    }


def cold_chain_max_travel_time_h(max_loss_fraction, product="dates", *,
                                 temp_c=None, handling_loss_share=0.0,
                                 loss_rate_per_h=None, q10=None,
                                 reference_temp_c=None):
    """Longest travel time keeping loss at/below a ceiling (exact inverse).

    Raises if the handling loss alone exceeds the ceiling -- no travel
    time, not even zero, can then meet it, and returning 0 would hide
    that.  Handling exactly equal to the ceiling gives 0 hours.
    """
    ceiling = _share("max_loss_fraction", max_loss_fraction,
                     allow_zero=False, allow_one=False)
    handling = _share("handling_loss_share", handling_loss_share,
                      allow_one=False)
    if handling > ceiling:
        raise ValueError(
            f"handling_loss_share ({handling}) exceeds max_loss_fraction "
            f"({ceiling}): ceiling unreachable even at zero travel time")
    _, _, _, _, effective_k = _cold_params(
        product, temp_c, loss_rate_per_h, q10, reference_temp_c)
    if handling == ceiling:
        return 0.0
    return round(-math.log((1.0 - ceiling) / (1.0 - handling))
                 / effective_k, 4)


def cold_chain_temperature_ceiling_c(max_loss_fraction, travel_h,
                                     product="dates", *,
                                     handling_loss_share=0.0,
                                     loss_rate_per_h=None, q10=None,
                                     reference_temp_c=None):
    """Highest constant temperature keeping loss at/below a ceiling.

    Exact inverse of :func:`cold_chain_loss_fraction` in temperature.
    Requires a positive travel time and Q10 > 1 (with Q10 = 1 temperature
    does not move the loss, so no ceiling exists to solve for).
    """
    ceiling = _share("max_loss_fraction", max_loss_fraction,
                     allow_zero=False, allow_one=False)
    handling = _share("handling_loss_share", handling_loss_share,
                      allow_one=False)
    hours = _num("travel_h", travel_h)
    if handling >= ceiling:
        raise ValueError(
            f"handling_loss_share ({handling}) >= max_loss_fraction "
            f"({ceiling}): no temperature can meet the ceiling")
    k, q, ref, _, _ = _cold_params(product, None, loss_rate_per_h, q10,
                                   reference_temp_c)
    if q == 1.0:
        raise ValueError("q10 must be > 1 to solve for a temperature ceiling")
    k_needed = -math.log((1.0 - ceiling) / (1.0 - handling)) / hours
    return round(ref + 10.0 * math.log(k_needed / k) / math.log(q), 4)


def cold_chain_option_comparison(tonnes, value_sar_per_tonne, options, *,
                                 product="dates"):
    """Compare transport options (speed/temperature/cost) on net value.

    Each option is a dict: ``name``, exactly one of ``travel_h`` or
    ``distance_km`` + ``speed_kmh``, optional ``temp_c``,
    ``handling_loss_share``, ``transport_cost_sar``,
    ``refrigeration_cost_sar``, and ``product`` (overrides the default).
    Rows keep input order; the best option is by net value, ties by name.
    """
    raw = _sequence("options", options)
    if not raw:
        raise ValueError("options must not be empty")
    rows, seen = [], set()
    for i, option in enumerate(raw):
        if not isinstance(option, dict):
            raise TypeError(f"options[{i}] must be a dict")
        name = _name(option.get("name"), f"option_{i + 1}")
        if name in seen:
            raise ValueError(f"duplicate option name {name!r}")
        seen.add(name)
        shipment = cold_chain_shipment(
            tonnes, value_sar_per_tonne,
            travel_h=option.get("travel_h"),
            distance_km=option.get("distance_km"),
            speed_kmh=option.get("speed_kmh"),
            product=option.get("product", product),
            temp_c=option.get("temp_c"),
            handling_loss_share=option.get("handling_loss_share", 0.0),
            transport_cost_sar=option.get("transport_cost_sar", 0.0),
            refrigeration_cost_sar=option.get("refrigeration_cost_sar", 0.0))
        rows.append({"name": name, **shipment})
    best = max(rows, key=lambda r: (r["net_value_sar"],))
    best_net = best["net_value_sar"]
    # Deterministic tie-break by name among options at the best net value.
    best_name = min(r["name"] for r in rows
                    if r["net_value_sar"] == best_net)
    for row in rows:
        row["net_value_vs_best_sar"] = round(row["net_value_sar"] - best_net, 2)
    cheapest_loss = min(rows, key=lambda r: r["loss_fraction"])
    return {
        "options": rows,
        "best_option": best_name,
        "best_net_value_sar": best_net,
        "lowest_loss_option": cheapest_loss["name"],
        "assumption": "options compared on delivered value net of stated "
                      "costs; screening loss rates (module docstring)",
    }


# ------------------------------------------------------------- centre pivot
def centre_pivot_geometry(radius_m, *, corner_irrigation_share=0.0):
    """Centre-pivot irrigated area and unirrigated corners (exact geometry).

    The circumscribing square has side 2r; the circle covers pi/4 of it.
    ``corner_irrigation_share`` is the share of the corner area brought
    under irrigation (corner arms, end guns) as a caller assumption.
    """
    radius = _num("radius_m", radius_m)
    corner_share = _share("corner_irrigation_share", corner_irrigation_share)
    circle_ha = math.pi * radius ** 2 / 10_000.0
    square_ha = (2.0 * radius) ** 2 / 10_000.0
    corners_ha = square_ha - circle_ha
    effective = circle_ha + corner_share * corners_ha
    return {
        "radius_m": radius,
        "diameter_m": round(2.0 * radius, 4),
        "circumference_m": round(2.0 * math.pi * radius, 4),
        "irrigated_area_ha": round(circle_ha, 4),
        "square_field_area_ha": round(square_ha, 4),
        "corner_area_ha": round(corners_ha, 4),
        "irrigated_share_of_square_pct": round(
            100.0 * circle_ha / square_ha, 4),
        "corner_irrigation_share": corner_share,
        "effective_irrigated_area_ha": round(effective, 4),
        "effective_share_of_square_pct": round(
            100.0 * effective / square_ha, 4),
        "assumption": "exact circle/square geometry; corner share is a "
                      "caller assumption",
    }


def centre_pivot_access(radius_m, *, access_track_width_m=4.0,
                        radial_tracks=1, perimeter_track=False,
                        service_speed_kmh=15.0, service_trips_per_week=7.0):
    """Access-track land take and service travel for one pivot (screen).

    Radial tracks run centre-to-edge; a perimeter track follows the
    circumference.  Track area is length x width with no allowance for
    overlaps at the centre or junctions (small, and stated).
    """
    radius = _num("radius_m", radius_m)
    width = _num("access_track_width_m", access_track_width_m, allow_zero=True)
    tracks = _int("radial_tracks", radial_tracks, minimum=0)
    if not isinstance(perimeter_track, bool):
        raise TypeError("perimeter_track must be a bool")
    speed = _num("service_speed_kmh", service_speed_kmh)
    trips = _num("service_trips_per_week", service_trips_per_week,
                 allow_zero=True, maximum=200.0)
    radial_length = tracks * radius
    perimeter_length = 2.0 * math.pi * radius if perimeter_track else 0.0
    total_length = radial_length + perimeter_length
    track_ha = total_length * width / 10_000.0
    pivot_ha = math.pi * radius ** 2 / 10_000.0
    one_way_min = radius / 1000.0 / speed * 60.0
    return {
        "radius_m": radius,
        "radial_track_length_m": round(radial_length, 4),
        "perimeter_track_length_m": round(perimeter_length, 4),
        "total_track_length_m": round(total_length, 4),
        "track_area_ha": round(track_ha, 4),
        "track_share_of_pivot_area_pct": round(100.0 * track_ha / pivot_ha, 4),
        "centre_one_way_min": round(one_way_min, 4),
        "centre_round_trip_min": round(2.0 * one_way_min, 4),
        "service_km_per_week": round(trips * 2.0 * radius / 1000.0, 4),
        "service_hours_per_week": round(
            trips * 2.0 * one_way_min / 60.0, 4),
        "assumption": "straight radial/perimeter tracks, no overlap "
                      "allowance; one service speed",
    }


def pivot_farm_layout(n_pivots, radius_m, *, spacing_m=None,
                      include_perimeter_road=False):
    """Rectangular-grid layout screen for a multi-pivot farm.

    Pivots sit on a near-square grid (columns = ceil(sqrt(n))) at
    ``spacing_m`` centres (default 2r, pivots just touching; spacing
    below 2r would overlap the circles and is rejected).  Internal roads
    run between grid rows/columns; the envelope is columns x rows cells
    of spacing x spacing, so a part-filled last row still counts its
    land -- stated, because that is the land a rectangular farm takes.
    """
    n = _int("n_pivots", n_pivots, minimum=1)
    radius = _num("radius_m", radius_m)
    spacing = (2.0 * radius if spacing_m is None
               else _num("spacing_m", spacing_m))
    if spacing < 2.0 * radius:
        raise ValueError(
            f"spacing_m ({spacing}) < diameter ({2.0 * radius}): "
            "pivot circles would overlap")
    if not isinstance(include_perimeter_road, bool):
        raise TypeError("include_perimeter_road must be a bool")
    columns = math.ceil(math.sqrt(n))
    rows = math.ceil(n / columns)
    width_m, depth_m = columns * spacing, rows * spacing
    envelope_ha = width_m * depth_m / 10_000.0
    irrigated_ha = n * math.pi * radius ** 2 / 10_000.0
    internal_road_m = (columns - 1) * depth_m + (rows - 1) * width_m
    perimeter_road_m = 2.0 * (width_m + depth_m) if include_perimeter_road \
        else 0.0
    return {
        "n_pivots": n,
        "radius_m": radius,
        "spacing_m": spacing,
        "columns": columns,
        "rows": rows,
        "envelope_width_m": round(width_m, 4),
        "envelope_depth_m": round(depth_m, 4),
        "envelope_area_ha": round(envelope_ha, 4),
        "irrigated_area_ha": round(irrigated_ha, 4),
        "irrigated_share_of_envelope_pct": round(
            100.0 * irrigated_ha / envelope_ha, 4),
        "internal_road_km": round(internal_road_m / 1000.0, 4),
        "perimeter_road_km": round(perimeter_road_m / 1000.0, 4),
        "total_road_km": round((internal_road_m + perimeter_road_m)
                               / 1000.0, 4),
        "road_km_per_irrigated_ha": round(
            (internal_road_m + perimeter_road_m) / 1000.0 / irrigated_ha, 6),
        "assumption": "rectangular grid, part-filled last row counts its "
                      "land; terrain and corridors ignored",
    }


# ------------------------------------------------------------- farm access
def farm_access_route(segments):
    """Travel time along a farm-access route of surface segments.

    Each segment is a dict: ``length_km`` and either ``surface`` (earth /
    gravel / paved, screening speed and VOC index) or an explicit
    ``speed_kmh`` (with optional ``voc_index``); optional ``name``.
    Returns total time/distance, average speed, length-weighted VOC
    index, and each segment's time share -- a short earth section can
    dominate the journey, which is the point of the screen.
    """
    raw = _sequence("segments", segments)
    if not raw:
        raise ValueError("segments must not be empty")
    rows, seen = [], set()
    for i, segment in enumerate(raw):
        if not isinstance(segment, dict):
            raise TypeError(f"segments[{i}] must be a dict")
        name = _name(segment.get("name"), f"segment_{i + 1}")
        if name in seen:
            raise ValueError(f"duplicate segment name {name!r}")
        seen.add(name)
        if "length_km" not in segment:
            raise ValueError(f"segments[{i}] needs 'length_km'")
        length = _num(f"segments[{i}] length_km", segment["length_km"],
                      allow_zero=True)
        surface = segment.get("surface")
        if surface is not None:
            if not isinstance(surface, str) or \
                    surface.strip().lower() not in ROAD_SURFACES:
                raise ValueError(
                    f"segments[{i}] surface must be one of "
                    f"{sorted(ROAD_SURFACES)}, got {surface!r}")
            defaults = ROAD_SURFACES[surface.strip().lower()]
            speed = _num(f"segments[{i}] speed_kmh",
                         segment.get("speed_kmh", defaults["speed_kmh"]))
            voc_index = _num(f"segments[{i}] voc_index",
                             segment.get("voc_index", defaults["voc_index"]),
                             allow_zero=True)
            surface_key = surface.strip().lower()
        elif "speed_kmh" in segment:
            speed = _num(f"segments[{i}] speed_kmh", segment["speed_kmh"])
            voc_index = _num(f"segments[{i}] voc_index",
                             segment.get("voc_index", 1.0), allow_zero=True)
            surface_key = None
        else:
            raise ValueError(
                f"segments[{i}] needs 'surface' or 'speed_kmh'")
        duration_min = length / speed * 60.0
        rows.append({
            "name": name,
            "length_km": length,
            "surface": surface_key,
            "speed_kmh": speed,
            "voc_index": voc_index,
            "duration_min": round(duration_min, 4),
            "_duration_raw": duration_min,
        })
    total_length = sum(r["length_km"] for r in rows)
    total_min = sum(r["_duration_raw"] for r in rows)
    for row in rows:
        row["time_share_pct"] = (round(100.0 * row["_duration_raw"]
                                       / total_min, 4)
                                 if total_min > 0 else None)
        del row["_duration_raw"]
    slowest = max(rows, key=lambda r: r["duration_min"])
    return {
        "segments": rows,
        "total_length_km": round(total_length, 4),
        "total_duration_min": round(total_min, 4),
        "total_duration_h": round(total_min / 60.0, 4),
        "average_speed_kmh": (round(total_length / (total_min / 60.0), 4)
                              if total_min > 0 else None),
        "length_weighted_voc_index": (
            round(sum(r["voc_index"] * r["length_km"] for r in rows)
                  / total_length, 4) if total_length > 0 else None),
        "slowest_segment": slowest["name"],
        "assumption": "screening surface speeds/VOC indices unless "
                      "overridden; no weather or load effect",
    }


def harvest_peak_traffic(peak_daily_tonnes, truck_capacity_t, *,
                         season_days, operating_hours_per_day=12.0,
                         peak_hour_share=0.15):
    """Truck movements generated by a harvest peak day (screen).

    Each loaded outbound truck also arrives empty, so movements are
    twice the loaded trips.  ``peak_hour_share`` is the share of the
    day's movements in the busiest hour (caller assumption; uniform
    running over the operating day would be 1/operating_hours).
    """
    daily = _num("peak_daily_tonnes", peak_daily_tonnes, allow_zero=True)
    capacity = _num("truck_capacity_t", truck_capacity_t)
    season = _int("season_days", season_days, minimum=1, maximum=366)
    operating = _num("operating_hours_per_day", operating_hours_per_day,
                     maximum=24.0)
    peak_share = _share("peak_hour_share", peak_hour_share, allow_zero=False)
    loaded_trips = daily / capacity
    movements = 2.0 * loaded_trips
    return {
        "peak_daily_tonnes": daily,
        "loaded_trips_per_day": round(loaded_trips, 4),
        "loaded_trucks_per_day_rounded_up": (
            math.ceil(loaded_trips) if loaded_trips > 0 else 0),
        "vehicle_movements_per_day": round(movements, 4),
        "movements_per_operating_hour": round(movements / operating, 4),
        "peak_hour_movements": round(movements * peak_share, 4),
        "season_days": season,
        "season_movements_at_peak_rate": round(movements * season, 4),
        "aadt_equivalent_contribution": round(
            movements * season / 365.0, 4),
        "assumption": "empty return per loaded trip; peak-hour share is "
                      "a caller assumption",
    }


def farm_to_market_screen(tonnes, value_sar_per_tonne, distance_km, *,
                          speed_before_kmh, speed_after_kmh,
                          product="dates", temp_c=None,
                          handling_loss_share=0.0,
                          loss_threshold_share=0.10):
    """Cold-chain loss before/after a faster farm-to-market road.

    Composes :func:`cold_chain_shipment` at the two speeds over the same
    distance and temperature, so the only change is travel time.  Flags
    are reported side by side; there is no composite score, and the road
    cost itself belongs in :func:`rural_road_upgrade_benefit`.
    """
    distance = _num("distance_km", distance_km, allow_zero=True)
    threshold = _share("loss_threshold_share", loss_threshold_share)
    before = cold_chain_shipment(
        tonnes, value_sar_per_tonne, distance_km=distance,
        speed_kmh=speed_before_kmh, product=product, temp_c=temp_c,
        handling_loss_share=handling_loss_share)
    after = cold_chain_shipment(
        tonnes, value_sar_per_tonne, distance_km=distance,
        speed_kmh=speed_after_kmh, product=product, temp_c=temp_c,
        handling_loss_share=handling_loss_share)
    flags = []
    if before["loss_fraction"] > threshold:
        flags.append("loss_before_above_threshold")
    if after["loss_fraction"] > threshold:
        flags.append("loss_after_above_threshold")
    if after["travel_h"] >= before["travel_h"] and distance > 0:
        flags.append("after_not_faster")
    return {
        "distance_km": distance,
        "before": before,
        "after": after,
        "travel_time_saved_h": round(before["travel_h"]
                                     - after["travel_h"], 4),
        "loss_reduction_percentage_points": round(
            100.0 * (before["loss_fraction"] - after["loss_fraction"]), 4),
        "value_saved_sar": round(after["delivered_value_sar"]
                                 - before["delivered_value_sar"], 2),
        "tonnes_saved": round(after["delivered_tonnes"]
                              - before["delivered_tonnes"], 4),
        "loss_threshold_share": threshold,
        "flags": flags,
        "assumption": "same load, temperature and handling; only travel "
                      "time changes; screening loss rates",
    }
