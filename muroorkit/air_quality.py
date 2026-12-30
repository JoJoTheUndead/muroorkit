"""Roadside air-quality screening -- dispersion box, AQI, unpaved-road
dust, and low-emission-zone benefit.

Preliminary / educational estimates, in the spirit of the rest of
MuroorKit.  This module complements :mod:`muroorkit.emissions`, which
estimates *how much* is emitted (CO2 per km, idling, a simple PM10
resuspension screen).  Here the questions are the next ones along the
chain: what *concentration* a roadside receptor might see for a given
emission rate and weather, how a concentration translates into an air
quality index, how much dust an unpaved road raises as a function of
its silt and the vehicles on it, and what a low-emission zone actually
saves once non-compliance, displacement and replacement vehicles are
counted honestly.

Nothing here is a dispersion model for permitting, an EIA, or a
substitute for monitored data or a calibrated model (AERMOD / CALINE /
ADMS-style, with local meteorology, terrain, building downwash and
chemistry).  Every coefficient is a stated assumption to replace with
local data:

  * Box model: a road segment's emissions are assumed instantly and
    uniformly mixed through a box of height ``mixing_height_m`` and
    crosswind width ``crosswind_width_m``, flushed by wind
    ``wind_speed_m_s``.  Steady state, inert pollutant, no chemistry,
    no deposition, no street-canyon recirculation, no plume rise.
    It answers "order of magnitude, and how does it scale with wind /
    mixing / emissions?" -- not "what will the monitor read at 08:00?".
    Calm conditions (wind -> 0) are outside the model: the formula
    diverges, which is the model telling you it does not apply.
  * AQI: US-EPA-*style* piecewise-linear breakpoints, tabulated in
    ``AQI_BREAKPOINTS`` so they can be inspected and replaced.  They
    are the classic published table (PM2.5 "good" up to 12 ug/m3);
    agencies revise breakpoints and Saudi practice may use its own
    index, so check the governing table before publishing an AQI.
    Averaging periods matter and are named per pollutant: a 1-hour
    PM2.5 reading fed into a 24-hour breakpoint table is not an AQI.
  * Unpaved-road dust: AP-42-*style* equation
    ``E = k * (s/12)^a * (W/3)^b`` (lb per vehicle-mile travelled,
    silt content ``s`` in %, mean vehicle weight ``W`` in tonnes),
    with the published industrial-unpaved-road constants in
    ``UNPAVED_PM_CONSTANTS``, converted to g/veh-km, an optional
    rainy-day correction ``(365 - p)/365`` and a control efficiency.
    Note this gives far larger factors than the simple resuspension
    screen in :mod:`muroorkit.emissions` (which is a paved-road order
    of magnitude): loose silt on an unpaved surface really is a
    different regime, and the two numbers must not be mixed.  Speed,
    surface moisture beyond the rainy-day term, and crusting are not
    in this equation.
  * Low-emission zone: arithmetic on stated shares.  The dirty
    minority's share of *emissions* (not just of vehicles), the
    compliance rate, and what compliant dirty trips do instead
    (cleaner replacement, mode shift, displacement to a longer route
    outside the zone, or suppression) are all inputs.  Zone air
    quality and network-wide emissions are reported separately,
    because displacement improves the first while worsening the
    second -- conflating them is the classic LEZ accounting error.
    Concentration response assumes the road increment scales in
    proportion to zone emissions (the box model above); background
    is untouched.

Units are explicit in argument names.  Shares are fractions in
[0, 1], not percent.  Pure standard library.
"""

import math

__all__ = [
    "AQI_BREAKPOINTS",
    "AQI_CATEGORIES",
    "UNPAVED_PM_CONSTANTS",
    "roadside_box_model",
    "max_emission_rate_for_limit",
    "roadside_decay_profile",
    "aqi_subindex",
    "aqi_category",
    "overall_aqi",
    "unpaved_road_dust_pm",
    "dust_control_needed",
    "low_emission_zone_benefit",
    "lez_break_even_compliance",
]

# US-EPA-style AQI breakpoints: (conc_low, conc_high, aqi_low, aqi_high)
# per segment, with the averaging period the concentration must be.
# "truncate_decimals" is the EPA-style truncation applied before lookup
# (PM2.5 to 0.1 ug/m3, PM10/NO2/SO2 to whole units, O3 to 0.001 ppm,
# CO to 0.1 ppm).  Replace this table with the governing local one.
AQI_BREAKPOINTS = {
    "pm25_ug_m3": {
        "averaging": "24h",
        "truncate_decimals": 1,
        "segments": [
            (0.0, 12.0, 0, 50), (12.1, 35.4, 51, 100),
            (35.5, 55.4, 101, 150), (55.5, 150.4, 151, 200),
            (150.5, 250.4, 201, 300), (250.5, 500.4, 301, 500),
        ],
    },
    "pm10_ug_m3": {
        "averaging": "24h",
        "truncate_decimals": 0,
        "segments": [
            (0, 54, 0, 50), (55, 154, 51, 100), (155, 254, 101, 150),
            (255, 354, 151, 200), (355, 424, 201, 300),
            (425, 604, 301, 500),
        ],
    },
    "no2_ppb": {
        "averaging": "1h",
        "truncate_decimals": 0,
        "segments": [
            (0, 53, 0, 50), (54, 100, 51, 100), (101, 360, 101, 150),
            (361, 649, 151, 200), (650, 1249, 201, 300),
            (1250, 2049, 301, 500),
        ],
    },
    # 8-hour ozone table only runs to AQI 300; above 0.200 ppm the
    # 1-hour table governs in EPA practice, so we cap and flag.
    "o3_ppm": {
        "averaging": "8h",
        "truncate_decimals": 3,
        "segments": [
            (0.000, 0.054, 0, 50), (0.055, 0.070, 51, 100),
            (0.071, 0.085, 101, 150), (0.086, 0.105, 151, 200),
            (0.106, 0.200, 201, 300),
        ],
    },
    "co_ppm": {
        "averaging": "8h",
        "truncate_decimals": 1,
        "segments": [
            (0.0, 4.4, 0, 50), (4.5, 9.4, 51, 100),
            (9.5, 12.4, 101, 150), (12.5, 15.4, 151, 200),
            (15.5, 30.4, 201, 300), (30.5, 50.4, 301, 500),
        ],
    },
    "so2_ppb": {
        "averaging": "1h",
        "truncate_decimals": 0,
        "segments": [
            (0, 35, 0, 50), (36, 75, 51, 100), (76, 185, 101, 150),
            (186, 304, 151, 200), (305, 604, 201, 300),
            (605, 1004, 301, 500),
        ],
    },
}

# (aqi_high_inclusive, category) in ascending order.
AQI_CATEGORIES = [
    (50, "good"),
    (100, "moderate"),
    (150, "unhealthy_for_sensitive_groups"),
    (200, "unhealthy"),
    (300, "very_unhealthy"),
    (500, "hazardous"),
]

# AP-42-style industrial unpaved-road constants:
# E [lb/veh-mile] = k * (silt_pct/12)^a * (weight_t/3)^b.
UNPAVED_PM_CONSTANTS = {
    "pm10": {"k_lb_per_veh_mile": 1.5, "a_silt": 0.9, "b_weight": 0.45},
    "pm25": {"k_lb_per_veh_mile": 0.15, "a_silt": 0.9, "b_weight": 0.45},
}

# 1 lb = 453.59237 g; 1 mile = 1.609344 km -> g/veh-km per lb/veh-mile.
_LB_PER_MILE_TO_G_PER_KM = 453.59237 / 1.609344


def _num(name, value, *, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if allow_zero:
        if value < 0:
            raise ValueError(f"{name} must be >= 0, got {value!r}")
    elif value <= 0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return float(value)


def _share(name, value):
    v = _num(name, value, allow_zero=True)
    if v > 1:
        raise ValueError(f"{name} must be a fraction in [0, 1], got {value!r}")
    return v


# ------------------------------------------------------------------- box
def roadside_box_model(emission_rate_g_per_s, wind_speed_m_s,
                       mixing_height_m, crosswind_width_m,
                       background_ug_m3=0.0, limit_ug_m3=None,
                       along_wind_length_m=None):
    """Steady-state box-model roadside concentration (ug/m3).

    ``increment = Q * 1e6 / (u * H * W)`` with ``Q`` in g/s, wind
    ``u`` m/s flushing a box of mixing height ``H`` and crosswind
    width ``W``; total = background + increment.  Doubling wind,
    mixing height or width halves the increment; doubling emissions
    doubles it -- that scaling, not the absolute number, is the
    reliable output.  ``along_wind_length_m`` (fetch across the box)
    only adds residence time / box volume; it does not change the
    steady-state concentration.  Wind must be > 0: in near-calm
    conditions this model does not apply (real concentrations then
    depend on meander, stability and canyon effects).
    """
    q = _num("emission_rate_g_per_s", emission_rate_g_per_s, allow_zero=True)
    u = _num("wind_speed_m_s", wind_speed_m_s)
    h = _num("mixing_height_m", mixing_height_m)
    w = _num("crosswind_width_m", crosswind_width_m)
    bg = _num("background_ug_m3", background_ug_m3, allow_zero=True)
    ventilation = u * h * w                      # m3/s through the box
    increment = q * 1e6 / ventilation            # ug/m3
    total = bg + increment
    result = {
        "increment_ug_m3": round(increment, 2),
        "background_ug_m3": round(bg, 2),
        "total_ug_m3": round(total, 2),
        "ventilation_m3_per_s": round(ventilation, 1),
        "increment_share_of_total": (round(increment / total, 3)
                                     if total > 0 else 0.0),
        "residence_time_s": None,
        "limit_ug_m3": None,
        "exceeds_limit": None,
        "headroom_ug_m3": None,
        "screening_only": True,
        "note": "well-mixed steady-state box; inert pollutant, "
                "no chemistry/deposition/canyon effects",
    }
    if along_wind_length_m is not None:
        fetch = _num("along_wind_length_m", along_wind_length_m)
        result["residence_time_s"] = round(fetch / u, 1)
    if limit_ug_m3 is not None:
        limit = _num("limit_ug_m3", limit_ug_m3)
        result["limit_ug_m3"] = limit
        result["exceeds_limit"] = total > limit
        result["headroom_ug_m3"] = round(limit - total, 2)
    return result


def max_emission_rate_for_limit(limit_ug_m3, wind_speed_m_s,
                                mixing_height_m, crosswind_width_m,
                                background_ug_m3=0.0,
                                current_emission_rate_g_per_s=None):
    """Inverse box model: largest emission rate meeting a limit.

    ``Q_max = (limit - background) * u * H * W / 1e6`` g/s.  If the
    background alone is at or above the limit, ``Q_max`` is <= 0 and
    no local emission cut can meet the limit -- reported as
    ``background_alone_exceeds`` rather than a meaningless negative
    allowance.  With a current rate, also reports the cut required.
    """
    limit = _num("limit_ug_m3", limit_ug_m3)
    u = _num("wind_speed_m_s", wind_speed_m_s)
    h = _num("mixing_height_m", mixing_height_m)
    w = _num("crosswind_width_m", crosswind_width_m)
    bg = _num("background_ug_m3", background_ug_m3, allow_zero=True)
    allowable_increment = limit - bg
    q_max = allowable_increment * u * h * w / 1e6
    result = {
        "allowable_increment_ug_m3": round(allowable_increment, 2),
        "max_emission_rate_g_per_s": round(q_max, 4),
        "background_alone_exceeds": bg >= limit,
        "current_emission_rate_g_per_s": None,
        "required_cut_g_per_s": None,
        "required_cut_share": None,
        "screening_only": True,
    }
    if current_emission_rate_g_per_s is not None:
        current = _num("current_emission_rate_g_per_s",
                       current_emission_rate_g_per_s, allow_zero=True)
        cut = max(0.0, current - q_max)
        result["current_emission_rate_g_per_s"] = current
        result["required_cut_g_per_s"] = round(cut, 4)
        result["required_cut_share"] = (round(cut / current, 3)
                                        if current > 0 else 0.0)
    return result


def roadside_decay_profile(kerbside_increment_ug_m3, distances_m,
                           decay_length_m=50.0, background_ug_m3=0.0):
    """Exponential fall-off of the road increment with distance.

    ``increment(x) = kerbside * exp(-x / L)``; ``L`` (default 50 m)
    is a stated screening assumption -- near-road studies commonly
    find most of the increment gone within 100-300 m, but the real
    profile depends on wind direction, barriers and buildings, and
    downwind is not upwind.  Returns one row per distance, in the
    order given (distances need not be sorted, but usually are).
    """
    kerb = _num("kerbside_increment_ug_m3", kerbside_increment_ug_m3,
                allow_zero=True)
    length = _num("decay_length_m", decay_length_m)
    bg = _num("background_ug_m3", background_ug_m3, allow_zero=True)
    if isinstance(distances_m, (str, bytes)) or not hasattr(
            distances_m, "__iter__"):
        raise TypeError("distances_m must be an iterable of numbers")
    rows = []
    for d in distances_m:
        x = _num("distance_m", d, allow_zero=True)
        increment = kerb * math.exp(-x / length)
        rows.append({
            "distance_m": x,
            "increment_ug_m3": round(increment, 2),
            "total_ug_m3": round(bg + increment, 2),
            "increment_share_of_kerbside": round(
                increment / kerb, 3) if kerb > 0 else 0.0,
        })
    if not rows:
        raise ValueError("distances_m must not be empty")
    return rows


# ------------------------------------------------------------------- AQI
def aqi_category(aqi):
    """Category name for an AQI value in [0, 500]."""
    value = _num("aqi", aqi, allow_zero=True)
    if value > 500:
        raise ValueError(f"aqi must be <= 500, got {aqi!r}")
    for high, name in AQI_CATEGORIES:
        if value <= high:
            return name
    raise AssertionError("unreachable")  # pragma: no cover


def aqi_subindex(pollutant, concentration):
    """AQI sub-index for one pollutant concentration.

    ``pollutant`` is a key of ``AQI_BREAKPOINTS`` (the key names the
    unit; the averaging period is in the table and echoed back).
    Piecewise-linear interpolation within the segment, after
    EPA-style truncation, rounded to the nearest integer.  Above the
    top breakpoint the sub-index is capped at the table maximum and
    ``beyond_scale`` is set -- the true index there is "500+" (or
    "300+" for 8h ozone), not a precise number.
    """
    if pollutant not in AQI_BREAKPOINTS:
        raise ValueError(
            f"unknown pollutant {pollutant!r}; "
            f"choose from {sorted(AQI_BREAKPOINTS)}")
    conc = _num("concentration", concentration, allow_zero=True)
    spec = AQI_BREAKPOINTS[pollutant]
    factor = 10 ** spec["truncate_decimals"]
    truncated = math.floor(conc * factor + 1e-9) / factor
    segments = spec["segments"]
    beyond = truncated > segments[-1][1]
    if beyond:
        aqi = segments[-1][3]
    else:
        aqi = None
        for c_lo, c_hi, i_lo, i_hi in segments:
            if c_lo <= truncated <= c_hi:
                aqi = i_lo + (i_hi - i_lo) * (truncated - c_lo) / (c_hi - c_lo)
                break
        if aqi is None:  # pragma: no cover - truncation prevents gaps
            raise AssertionError("concentration fell in a breakpoint gap")
    aqi_int = int(round(aqi))
    return {
        "pollutant": pollutant,
        "averaging": spec["averaging"],
        "concentration": conc,
        "truncated_concentration": truncated,
        "aqi": aqi_int,
        "category": aqi_category(aqi_int),
        "beyond_scale": beyond,
    }


def overall_aqi(concentrations):
    """Overall AQI from a dict of pollutant -> concentration.

    The overall AQI is the *maximum* sub-index (not an average), and
    the pollutant attaining it is the dominant pollutant -- ties are
    all listed in ``dominant_pollutants``.  Keys must be
    ``AQI_BREAKPOINTS`` keys, each concentration already averaged
    over that pollutant's period.
    """
    if not isinstance(concentrations, dict):
        raise TypeError("concentrations must be a dict")
    if not concentrations:
        raise ValueError("concentrations must not be empty")
    sub = {p: aqi_subindex(p, c) for p, c in concentrations.items()}
    worst = max(s["aqi"] for s in sub.values())
    dominant = sorted(p for p, s in sub.items() if s["aqi"] == worst)
    return {
        "aqi": worst,
        "category": aqi_category(worst),
        "dominant_pollutants": dominant,
        "subindices": {p: s["aqi"] for p, s in sorted(sub.items())},
        "beyond_scale": any(s["beyond_scale"] for s in sub.values()),
        "note": "max sub-index, not an average; check averaging "
                "periods and the governing local breakpoint table",
    }


# ------------------------------------------------------- unpaved dust PM
def unpaved_road_dust_pm(silt_percent, mean_vehicle_weight_t,
                         vehicles_per_day, length_km, pm="pm10",
                         rainy_days_per_year=0.0, control_efficiency=0.0,
                         road_width_m=None, watering_l_per_m2=None,
                         watering_passes_per_day=0.0):
    """Dust PM from traffic on an unpaved road (AP-42-style screen).

    ``E = k * (s/12)^a * (W/3)^b`` lb/veh-mile, converted to
    g/veh-km, then ``kg/day = E * vehicles * length / 1000``, scaled
    by ``(365 - rainy_days)/365`` and ``(1 - control_efficiency)``
    (watering / chemical suppressant / partial paving -- the
    efficiency is an input, not asserted here).  Silt content is the
    dominant lever: doubling silt multiplies PM10 by 2^0.9 ~ 1.87.
    Optionally reports watering volume (width x length x rate x
    passes) so the water cost of control is visible -- in an arid
    context that trade-off is the decision, not a footnote.
    """
    silt = _num("silt_percent", silt_percent)
    if silt > 100:
        raise ValueError(f"silt_percent must be <= 100, got {silt_percent!r}")
    weight = _num("mean_vehicle_weight_t", mean_vehicle_weight_t)
    vehicles = _num("vehicles_per_day", vehicles_per_day, allow_zero=True)
    length = _num("length_km", length_km, allow_zero=True)
    rainy = _num("rainy_days_per_year", rainy_days_per_year, allow_zero=True)
    if rainy > 365:
        raise ValueError("rainy_days_per_year must be <= 365")
    control = _share("control_efficiency", control_efficiency)
    if pm not in UNPAVED_PM_CONSTANTS:
        raise ValueError(
            f"unknown pm {pm!r}; choose from {sorted(UNPAVED_PM_CONSTANTS)}")
    const = UNPAVED_PM_CONSTANTS[pm]
    e_lb = (const["k_lb_per_veh_mile"] * (silt / 12.0) ** const["a_silt"]
            * (weight / 3.0) ** const["b_weight"])
    e_g_per_vkm = e_lb * _LB_PER_MILE_TO_G_PER_KM
    uncontrolled = e_g_per_vkm * vehicles * length / 1000.0
    rain_factor = (365.0 - rainy) / 365.0
    controlled = uncontrolled * rain_factor * (1.0 - control)
    water_l_per_day = None
    if watering_l_per_m2 is not None:
        if road_width_m is None:
            raise ValueError("road_width_m is required with watering_l_per_m2")
        width = _num("road_width_m", road_width_m)
        rate = _num("watering_l_per_m2", watering_l_per_m2, allow_zero=True)
        passes = _num("watering_passes_per_day", watering_passes_per_day,
                      allow_zero=True)
        water_l_per_day = round(width * length * 1000.0 * rate * passes, 1)
    elif road_width_m is not None:
        _num("road_width_m", road_width_m)  # validate even if unused
    return {
        "pm": pm,
        "emission_factor_g_per_veh_km": round(e_g_per_vkm, 1),
        "uncontrolled_kg_per_day": round(uncontrolled, 2),
        "rain_factor": round(rain_factor, 3),
        "control_efficiency": control,
        "kg_per_day": round(controlled, 2),
        "tonnes_per_year": round(controlled * 365.0 / 1000.0, 2),
        "water_l_per_day": water_l_per_day,
        "note": "AP-42-style silt/weight screen; speed and surface "
                "moisture beyond rainy days not modelled",
    }


def dust_control_needed(uncontrolled_kg_per_day, target_kg_per_day,
                        efficiency_per_watering_pass=0.5):
    """Control efficiency (and watering passes) to hit a dust target.

    ``required = 1 - target/uncontrolled``.  Watering passes assume
    each pass removes ``efficiency_per_watering_pass`` of what
    remains (diminishing returns), so passes grow logarithmically --
    past a point paving or chemical treatment beats more water.  A
    zero target needs 100% control, which watering cannot deliver:
    reported as infeasible-by-watering, not as a huge pass count.
    """
    uncontrolled = _num("uncontrolled_kg_per_day", uncontrolled_kg_per_day)
    target = _num("target_kg_per_day", target_kg_per_day, allow_zero=True)
    per_pass = _share("efficiency_per_watering_pass",
                      efficiency_per_watering_pass)
    if per_pass <= 0:
        raise ValueError("efficiency_per_watering_pass must be > 0")
    required = max(0.0, 1.0 - target / uncontrolled)
    if required <= 0:
        passes, feasible = 0, True
    elif required >= 1.0 or per_pass >= 1.0:
        # per_pass == 1 would do it in one pass; required == 1 with
        # per_pass < 1 never quite gets there.
        passes = 1 if (per_pass >= 1.0 and required <= 1.0) else None
        feasible = passes is not None
    else:
        passes = math.ceil(math.log(1.0 - required)
                           / math.log(1.0 - per_pass) - 1e-9)
        feasible = True
    return {
        "required_control_efficiency": round(required, 3),
        "already_meets_target": target >= uncontrolled,
        "watering_passes_needed": passes,
        "feasible_by_watering": feasible,
        "efficiency_per_watering_pass": per_pass,
    }


# ------------------------------------------------------------ LEZ benefit
def _lez_brackets(replaced_share, cleaner_emission_ratio, mode_shift_share,
                  displaced_share, rerouted_emission_ratio,
                  suppressed_share):
    """Per-compliant-dirty-trip emission saving fractions.

    Zone bracket: displaced trips leave the zone entirely (saving 1.0
    *in the zone*).  Network bracket: displaced trips emit
    ``rerouted_emission_ratio`` times their original emissions on the
    longer route, so their saving is ``1 - ratio`` (negative if the
    detour is longer).  Unaccounted share (shares summing to < 1) is
    treated as trips that still happen as before -- no saving.
    """
    zone = (replaced_share * (1.0 - cleaner_emission_ratio)
            + mode_shift_share + displaced_share + suppressed_share)
    network = (replaced_share * (1.0 - cleaner_emission_ratio)
               + mode_shift_share
               + displaced_share * (1.0 - rerouted_emission_ratio)
               + suppressed_share)
    return zone, network


def _lez_inputs(dirty_emission_share, compliance_rate, replaced_share,
                cleaner_emission_ratio, mode_shift_share, displaced_share,
                rerouted_emission_ratio, suppressed_share):
    dirty = _share("dirty_emission_share", dirty_emission_share)
    compliance = _share("compliance_rate", compliance_rate)
    replaced = _share("replaced_share", replaced_share)
    cleaner = _share("cleaner_emission_ratio", cleaner_emission_ratio)
    mode = _share("mode_shift_share", mode_shift_share)
    displaced = _share("displaced_share", displaced_share)
    suppressed = _share("suppressed_share", suppressed_share)
    rerouted = _num("rerouted_emission_ratio", rerouted_emission_ratio,
                    allow_zero=True)
    total_share = replaced + mode + displaced + suppressed
    if total_share > 1.0 + 1e-9:
        raise ValueError(
            "replaced+mode_shift+displaced+suppressed shares must "
            f"sum to <= 1, got {total_share:.3f}")
    return dirty, compliance, replaced, cleaner, mode, displaced, \
        rerouted, suppressed


def low_emission_zone_benefit(baseline_emission_kg_per_day,
                              dirty_emission_share, compliance_rate,
                              replaced_share=0.5,
                              cleaner_emission_ratio=0.2,
                              mode_shift_share=0.2, displaced_share=0.2,
                              rerouted_emission_ratio=1.25,
                              suppressed_share=0.1,
                              background_ug_m3=None,
                              road_increment_ug_m3=None,
                              annual_cost=None, exposed_population=None):
    """Emission (and optionally concentration) benefit of an LEZ.

    ``baseline_emission_kg_per_day`` is zone traffic emissions of the
    pollutant of interest (e.g. NOx or PM) before the zone.
    ``dirty_emission_share`` is the banned class's share of those
    *emissions* -- typically far larger than its share of vehicles,
    which is the whole point of targeting it.  Of the dirty trips
    that comply, the shares say what they do instead; shares summing
    to less than 1 leave a remainder that still travels as before.

    Reports zone and network savings separately (displacement helps
    one, hurts the other).  With background + road increment, the
    new roadside total assumes the increment scales with zone
    emissions.  With annual cost (and optionally exposed population)
    reports cost per kg saved network-wide and per person per
    ug/m3 -- stated-input arithmetic, not a valuation.
    """
    baseline = _num("baseline_emission_kg_per_day",
                    baseline_emission_kg_per_day, allow_zero=True)
    (dirty, compliance, replaced, cleaner, mode, displaced,
     rerouted, suppressed) = _lez_inputs(
        dirty_emission_share, compliance_rate, replaced_share,
        cleaner_emission_ratio, mode_shift_share, displaced_share,
        rerouted_emission_ratio, suppressed_share)
    zone_bracket, network_bracket = _lez_brackets(
        replaced, cleaner, mode, displaced, rerouted, suppressed)
    zone_frac = dirty * compliance * zone_bracket
    network_frac = dirty * compliance * network_bracket
    result = {
        "zone_emission_reduction_share": round(zone_frac, 4),
        "network_emission_reduction_share": round(network_frac, 4),
        "zone_saved_kg_per_day": round(baseline * zone_frac, 2),
        "network_saved_kg_per_day": round(baseline * network_frac, 2),
        "zone_emission_after_kg_per_day": round(
            baseline * (1.0 - zone_frac), 2),
        "network_saved_tonnes_per_year": round(
            baseline * network_frac * 365.0 / 1000.0, 2),
        "displacement_penalty_share": round(zone_frac - network_frac, 4),
        "new_total_ug_m3": None,
        "concentration_reduction_ug_m3": None,
        "cost_per_kg_saved_network": None,
        "cost_per_person_per_ug_m3": None,
        "screening_only": True,
        "note": "zone vs network reported separately; displacement "
                "improves zone air, worsens network emissions",
    }
    conc_reduction = None
    if background_ug_m3 is not None or road_increment_ug_m3 is not None:
        if background_ug_m3 is None or road_increment_ug_m3 is None:
            raise ValueError("background_ug_m3 and road_increment_ug_m3 "
                             "must be given together")
        bg = _num("background_ug_m3", background_ug_m3, allow_zero=True)
        increment = _num("road_increment_ug_m3", road_increment_ug_m3,
                         allow_zero=True)
        conc_reduction = increment * zone_frac
        result["new_total_ug_m3"] = round(
            bg + increment * (1.0 - zone_frac), 2)
        result["concentration_reduction_ug_m3"] = round(conc_reduction, 2)
    if annual_cost is not None:
        cost = _num("annual_cost", annual_cost, allow_zero=True)
        annual_kg = baseline * network_frac * 365.0
        result["cost_per_kg_saved_network"] = (
            round(cost / annual_kg, 2) if annual_kg > 0 else None)
        if exposed_population is not None:
            pop = _num("exposed_population", exposed_population)
            if conc_reduction:
                result["cost_per_person_per_ug_m3"] = round(
                    cost / (pop * conc_reduction), 4)
    elif exposed_population is not None:
        _num("exposed_population", exposed_population)
    return result


def lez_break_even_compliance(target_reduction_share,
                              dirty_emission_share,
                              replaced_share=0.5,
                              cleaner_emission_ratio=0.2,
                              mode_shift_share=0.2, displaced_share=0.2,
                              rerouted_emission_ratio=1.25,
                              suppressed_share=0.1, basis="network"):
    """Compliance rate needed for a target emission reduction.

    Reduction is linear in compliance, so
    ``compliance = target / (dirty_share * bracket)`` on the chosen
    basis ("network" counts displaced detour emissions, "zone" does
    not).  If even 100% compliance cannot reach the target -- the
    dirty share or the per-trip saving is too small -- that is
    reported plainly with the maximum achievable reduction, because
    no enforcement effort fixes a zone aimed at the wrong fleet.
    """
    target = _share("target_reduction_share", target_reduction_share)
    if basis not in ("network", "zone"):
        raise ValueError(f"basis must be 'network' or 'zone', got {basis!r}")
    (dirty, _compliance, replaced, cleaner, mode, displaced,
     rerouted, suppressed) = _lez_inputs(
        dirty_emission_share, 1.0, replaced_share,
        cleaner_emission_ratio, mode_shift_share, displaced_share,
        rerouted_emission_ratio, suppressed_share)
    zone_bracket, network_bracket = _lez_brackets(
        replaced, cleaner, mode, displaced, rerouted, suppressed)
    bracket = network_bracket if basis == "network" else zone_bracket
    max_reduction = dirty * bracket
    if target <= 0:
        needed, feasible = 0.0, True
    elif max_reduction <= 0:
        needed, feasible = None, False
    else:
        needed = target / max_reduction
        feasible = needed <= 1.0 + 1e-9
        if not feasible:
            needed = None
    return {
        "basis": basis,
        "target_reduction_share": target,
        "max_reduction_share_at_full_compliance": round(max_reduction, 4),
        "compliance_needed": (round(min(needed, 1.0), 4)
                              if needed is not None else None),
        "feasible": feasible,
        "screening_only": True,
    }
