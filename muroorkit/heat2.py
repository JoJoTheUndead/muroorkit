"""Heat, shade and travel behaviour screening (second heat module).

Preliminary, educational models only -- NOT a public-health, urban-design,
transit-planning or vehicle-engineering standard, and never a substitute
for measured microclimate, a shade audit in the field, local travel
surveys, or the vehicle manufacturer's data.  ``climate_roads`` screens a
single shade structure and a single cool-pavement surface; this module
asks the network / behaviour questions that sit on top of those screens
in a hot Saudi/Gulf city:

* does a *corridor* of shaded segments add up to a usable shaded network,
  or is it fragments separated by long unshaded gaps?
* how does a bus stop score on a repeatable shade audit, and which
  deficiency costs it the most points?
* what happens when cool pavement and shade are combined -- the two
  measures overlap (shade removes the sunlight the pale surface would
  have reflected), and a pale surface can bounce extra radiation onto
  the very pedestrians it is meant to help?
* how much daytime traffic plausibly shifts into the night as daytime
  heat rises, and what does that do to the hourly profile?
* how much extra fuel does vehicle air-conditioning burn as ambient
  temperature climbs -- and why is the per-kilometre penalty worst in
  slow traffic?
* when is a longer shaded walking route worth the detour?

Stated assumptions (calibrate every one locally):

* Every coefficient below is a placeholder with the right sign and a
  plausible magnitude, exposed as a parameter.  None is a measured
  Saudi value.  Operative-temperature reductions, audit weights, logit
  scales, shift elasticities and AC compressor powers must be replaced
  with local measurements before any real decision.
* Corridor benefit is length- and pedestrian-weighted arithmetic over
  caller-supplied segments.  Each segment's unshaded length is treated
  as one contiguous gap (the worst arrangement for that segment, and
  the only one computable without within-segment geometry); gaps are
  not merged across segment boundaries.  Shade benefit scales linearly
  with solar irradiance relative to a stated reference.
* The bus-stop audit is a points scheme, not a thermal model: weights
  (coverage 35, peak-hour coverage 20, shaded seating 15, material
  quality 15, condition 10, green surroundings 5) are stated so a city
  can argue with them.  Material quality and condition only earn points
  in proportion to coverage -- a pristine shade sail that shades nobody
  scores nothing for quality.
* Cool pavement + shade uses a one-node surface balance,
  ``T_surf = T_air + (1-albedo)*solar*shade_factor/h``.  Longwave
  exchange, thermal mass, moisture, ageing/soiling of albedo and wind
  variation are excluded (``h`` is the caller's lump for all of them).
  The pedestrian radiant-load proxy counts direct sun on the person
  plus ground-reflected sun; it exists to surface the reflected-radiation
  trade-off, not to predict a heat-stress index.
* Night-shift is a saturating screen: only the discretionary share of
  trips can move, the shift grows with daytime heat above a threshold
  and with how much cooler the night actually is.  Work/school start
  times, prayer and retail hours, safety after dark and household
  constraints are not modelled.
* AC fuel penalty is compressor power (linear in ambient temperature
  above an on-threshold, capped) converted through a stated marginal
  engine efficiency and fuel energy density.  Because compressor load
  is roughly per-hour while distance is per-kilometre, the penalty per
  100 km rises sharply as speed falls.  Cabin pull-down after parking
  in sun, humidity, refrigerant state and hybrid/EV operation are
  excluded.
* Pedestrian route choice prices an unshaded metre at ``w`` equivalent
  metres, ``w`` growing linearly with temperature above a comfort
  threshold, and turns generalised cost into choice shares with a
  logit of stated scale.  Safety, pavement quality, crowding, gradient
  and personal heat tolerance are excluded unless the caller folds
  them into crossing/delay terms.

Pure standard library.
"""
import math

__all__ = [
    "shaded_corridor_network_benefit",
    "additional_shade_for_target",
    "bus_stop_shade_audit_score",
    "rank_bus_stop_shade_audits",
    "cool_pavement_shade_combined",
    "required_shade_share_for_surface_temp",
    "required_albedo_for_surface_temp",
    "night_time_heat_traffic_shift",
    "redistribute_trips_to_night",
    "ac_fuel_penalty",
    "temperature_for_ac_penalty_share",
    "fleet_ac_fuel_penalty",
    "pedestrian_route_heat_cost",
    "compare_pedestrian_routes",
    "shade_detour_breakeven",
    "required_shade_share_for_detour",
]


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


def _name(value, fallback):
    if value is None:
        return fallback
    if not isinstance(value, str) or not value.strip():
        raise ValueError("name must be a non-empty string")
    return value


def _round(value, digits=3):
    return round(value, digits) if math.isfinite(value) else value


# ------------------------------------------------- shaded corridor network

def shaded_corridor_network_benefit(
        segments, air_temp_c=42.0, solar_irradiance_w_m2=900.0,
        reference_solar_w_m2=900.0, full_shade_reduction_c=9.0,
        walking_speed_kmh=4.8, target_shade_share=0.8,
        max_gap_m=100.0, shade_cost_per_m=None, days_per_year=300):
    """Network benefit of a shaded pedestrian corridor (screen).

    ``segments`` is a non-empty sequence of mappings with ``length_m``
    (> 0), ``shade_share`` (0-1), optional ``pedestrians_per_day``
    (>= 0, default 0) and optional ``name``.  Full shade is assumed to
    cut operative temperature by ``full_shade_reduction_c`` at
    ``reference_solar_w_m2``, scaling linearly with actual solar
    irradiance; partial shade earns that cut in proportion to its
    share.  Exposure saved is pedestrian degree-minutes per day versus
    the same corridor with no shade at all.

    The headline trap this screens for: a corridor can average a
    respectable shade share while still forcing every walker through
    one long unshaded gap.  ``longest_unshaded_gap_m`` (each segment's
    unshaded length treated as one contiguous gap) and
    ``gaps_over_max`` therefore sit next to the average, and the band
    (``continuous`` >= 0.8 length-weighted shade, ``partial`` >= 0.6,
    ``fragmented`` >= 0.4, else ``sparse``) never overrides them.
    ``additional_shaded_m_for_target`` is the extra shaded length that
    lifts the length-weighted share to ``target_shade_share``; with
    ``shade_cost_per_m`` it is priced, and annualised exposure saved
    over ``days_per_year`` gives a crude cost per person-degree-minute
    for ranking corridors against each other -- nothing more.
    """
    if isinstance(segments, (str, bytes)) or not hasattr(segments, "__iter__"):
        raise ValueError("segments must be a sequence of mappings")
    segments = list(segments)
    if not segments:
        raise ValueError("segments must be non-empty")
    air_temp_c = _finite("air_temp_c", air_temp_c)
    solar_irradiance_w_m2 = _nonnegative(
        "solar_irradiance_w_m2", solar_irradiance_w_m2)
    reference_solar_w_m2 = _positive(
        "reference_solar_w_m2", reference_solar_w_m2)
    full_shade_reduction_c = _nonnegative(
        "full_shade_reduction_c", full_shade_reduction_c)
    walking_speed_kmh = _positive("walking_speed_kmh", walking_speed_kmh)
    target_shade_share = _share("target_shade_share", target_shade_share)
    max_gap_m = _nonnegative("max_gap_m", max_gap_m)
    days_per_year = _positive("days_per_year", days_per_year)
    if shade_cost_per_m is not None:
        shade_cost_per_m = _nonnegative(
            "shade_cost_per_m", shade_cost_per_m)

    full_reduction = full_shade_reduction_c \
        * solar_irradiance_w_m2 / reference_solar_w_m2
    speed_m_min = walking_speed_kmh * 1000.0 / 60.0

    detail = []
    total_m = shaded_m = 0.0
    person_km = person_km_shaded = 0.0
    exposure_saved = 0.0
    ped_weighted_reduction = 0.0
    total_pedestrians = 0.0
    for i, segment in enumerate(segments):
        if not isinstance(segment, dict):
            raise ValueError(f"segments[{i}] must be a mapping")
        length = _positive(f"segments[{i}].length_m",
                           segment.get("length_m"))
        share = _share(f"segments[{i}].shade_share",
                       segment.get("shade_share"))
        peds = _nonnegative(f"segments[{i}].pedestrians_per_day",
                            segment.get("pedestrians_per_day", 0.0))
        seg_shaded = length * share
        seg_unshaded = length - seg_shaded
        total_m += length
        shaded_m += seg_shaded
        person_km += peds * length / 1000.0
        person_km_shaded += peds * seg_shaded / 1000.0
        exposure_saved += peds * seg_shaded / speed_m_min * full_reduction
        ped_weighted_reduction += peds * share * full_reduction
        total_pedestrians += peds
        detail.append({
            "name": _name(segment.get("name"), f"segment_{i + 1}"),
            "length_m": length,
            "shade_share": share,
            "shaded_m": _round(seg_shaded),
            "unshaded_gap_m": _round(seg_unshaded),
            "pedestrians_per_day": peds,
            "gap_over_max": seg_unshaded > max_gap_m,
            "below_target": share < target_shade_share,
        })

    unshaded_m = total_m - shaded_m
    weighted_share = shaded_m / total_m
    longest_gap = max(d["unshaded_gap_m"] for d in detail)
    gaps_over = sum(1 for d in detail if d["gap_over_max"])
    additional = max(0.0, target_shade_share * total_m - shaded_m)
    worst = min(detail, key=lambda d: (d["shade_share"],
                                       -d["unshaded_gap_m"]))
    if weighted_share >= 0.8:
        band = "continuous"
    elif weighted_share >= 0.6:
        band = "partial"
    elif weighted_share >= 0.4:
        band = "fragmented"
    else:
        band = "sparse"
    result = {
        "segment_count": len(detail),
        "air_temp_c": air_temp_c,
        "total_length_m": _round(total_m),
        "shaded_length_m": _round(shaded_m),
        "unshaded_length_m": _round(unshaded_m),
        "length_weighted_shade_share": _round(weighted_share, 6),
        "band": band,
        "meets_target": weighted_share >= target_shade_share,
        "target_shade_share": target_shade_share,
        "additional_shaded_m_for_target": _round(additional),
        "longest_unshaded_gap_m": longest_gap,
        "max_gap_m": max_gap_m,
        "gaps_over_max": gaps_over,
        "segments_below_target": sum(
            1 for d in detail if d["below_target"]),
        "worst_segment": worst["name"],
        "full_shade_reduction_c": _round(full_reduction),
        "length_weighted_reduction_c": _round(
            weighted_share * full_reduction),
        "pedestrian_weighted_reduction_c": (
            _round(ped_weighted_reduction / total_pedestrians)
            if total_pedestrians > 0 else None),
        "person_km_per_day": _round(person_km),
        "person_km_shaded_per_day": _round(person_km_shaded),
        "person_km_unshaded_per_day": _round(person_km - person_km_shaded),
        "shaded_person_km_share": (
            _round(person_km_shaded / person_km, 6)
            if person_km > 0 else None),
        "exposure_saved_person_degree_min_per_day": _round(exposure_saved),
        "exposure_saved_person_degree_min_per_year": _round(
            exposure_saved * days_per_year),
        "segments": detail,
    }
    if shade_cost_per_m is not None:
        cost = additional * shade_cost_per_m
        result["shade_cost_per_m"] = shade_cost_per_m
        result["cost_to_reach_target"] = _round(cost, 2)
        annual = exposure_saved * days_per_year
        result["cost_per_annual_person_degree_min"] = (
            _round(cost / annual, 6) if annual > 0 and cost > 0 else None)
    return result


def additional_shade_for_target(total_length_m, current_shaded_m,
                                target_shade_share=0.8):
    """Extra shaded metres to lift a corridor to a target shade share.

    Pure arithmetic inverse of the corridor average:
    ``max(0, target*total - current)``.  It says nothing about *where*
    the shade goes -- closing the longest gap usually beats scattering
    the same metres, which is what the corridor screen's gap fields
    are for.
    """
    total_length_m = _positive("total_length_m", total_length_m)
    current_shaded_m = _nonnegative("current_shaded_m", current_shaded_m)
    if current_shaded_m > total_length_m:
        raise ValueError("current_shaded_m cannot exceed total_length_m")
    target_shade_share = _share("target_shade_share", target_shade_share)
    additional = max(0.0, target_shade_share * total_length_m
                     - current_shaded_m)
    return {
        "total_length_m": total_length_m,
        "current_shaded_m": current_shaded_m,
        "current_shade_share": _round(
            current_shaded_m / total_length_m, 6),
        "target_shade_share": target_shade_share,
        "additional_shaded_m": _round(additional),
        "resulting_shaded_m": _round(current_shaded_m + additional),
        "already_meets_target": additional == 0.0,
        "unshaded_m_remaining": _round(
            total_length_m - current_shaded_m - additional),
    }


# ------------------------------------------------------- bus stop shade audit

_AUDIT_WEIGHTS = {
    "shade_coverage": 35.0,
    "peak_hour_coverage": 20.0,
    "shaded_seating": 15.0,
    "shade_material_quality": 15.0,
    "shade_condition": 10.0,
    "green_surroundings": 5.0,
}


def bus_stop_shade_audit_score(
        shade_coverage_share, peak_hour_shade_share=None,
        shaded_seating_share=0.0, shade_transmissivity=0.2,
        condition_share=1.0, green_surroundings_share=0.0,
        pass_score=70.0, average_wait_min=None, air_temp_c=None):
    """Repeatable 0-100 shade audit score for one bus stop (screen).

    Components and stated weights: shade coverage of the waiting area
    35, coverage during the peak-heat hours 20 (defaults to overall
    coverage -- a shelter that shades the bench at 09:00 but not at
    15:00 should be entered honestly here), shaded seating 15, shade
    material quality ``15 * coverage * (1 - transmissivity)``, fabric /
    structure condition ``10 * coverage * condition_share``, and green
    surroundings 5.  Quality and condition are scaled by coverage so
    they cannot earn points where there is no shade to be in good
    condition.  Grades: A >= 85, B >= 70, C >= 55, D >= 40, else F;
    ``passes`` compares against ``pass_score``.

    ``deficiencies`` lists every component below its stated threshold
    and ``priority_actions`` ranks components by points lost, biggest
    first -- the cheapest point is usually not where the most points
    are, but this is where they are.  With ``average_wait_min`` (and
    optionally ``air_temp_c``) the audit also estimates effective
    sun-exposed waiting minutes: wait time scaled by the unshaded
    share plus the fraction of sun leaking through the shade material.
    """
    coverage = _share("shade_coverage_share", shade_coverage_share)
    peak = coverage if peak_hour_shade_share is None else _share(
        "peak_hour_shade_share", peak_hour_shade_share)
    seating = _share("shaded_seating_share", shaded_seating_share)
    transmissivity = _share("shade_transmissivity", shade_transmissivity)
    condition = _share("condition_share", condition_share)
    green = _share("green_surroundings_share", green_surroundings_share)
    pass_score = _finite("pass_score", pass_score)
    if not 0.0 <= pass_score <= 100.0:
        raise ValueError("pass_score must be between 0 and 100")

    earned = {
        "shade_coverage": 35.0 * coverage,
        "peak_hour_coverage": 20.0 * peak,
        "shaded_seating": 15.0 * seating,
        "shade_material_quality": 15.0 * coverage * (1.0 - transmissivity),
        "shade_condition": 10.0 * coverage * condition,
        "green_surroundings": 5.0 * green,
    }
    score = sum(earned.values())
    if score >= 85.0:
        grade = "A"
    elif score >= 70.0:
        grade = "B"
    elif score >= 55.0:
        grade = "C"
    elif score >= 40.0:
        grade = "D"
    else:
        grade = "F"

    deficiencies = []
    if coverage < 0.8:
        deficiencies.append("shade_coverage_below_80pct")
    if peak < 0.7:
        deficiencies.append("peak_hour_coverage_below_70pct")
    if seating < 0.5:
        deficiencies.append("shaded_seating_below_50pct")
    if coverage > 0 and transmissivity > 0.3:
        deficiencies.append("shade_material_too_transmissive")
    if coverage > 0 and condition < 0.7:
        deficiencies.append("shade_in_poor_condition")
    if green < 0.2:
        deficiencies.append("little_green_surroundings")

    actions = sorted(
        ({"component": key,
          "points_earned": _round(earned[key]),
          "points_lost": _round(_AUDIT_WEIGHTS[key] - earned[key])}
         for key in _AUDIT_WEIGHTS),
        key=lambda a: -a["points_lost"])
    result = {
        "score": _round(score),
        "grade": grade,
        "passes": score >= pass_score,
        "pass_score": pass_score,
        "points_to_pass": _round(max(0.0, pass_score - score)),
        "components": {key: _round(earned[key]) for key in _AUDIT_WEIGHTS},
        "component_maxima": dict(_AUDIT_WEIGHTS),
        "deficiencies": deficiencies,
        "priority_actions": [a for a in actions if a["points_lost"] > 0],
    }
    if average_wait_min is not None:
        wait = _nonnegative("average_wait_min", average_wait_min)
        sun_share = (1.0 - coverage) + coverage * transmissivity
        result["average_wait_min"] = wait
        result["effective_sun_share"] = _round(sun_share, 6)
        result["sun_exposed_wait_min"] = _round(wait * sun_share)
        if air_temp_c is not None:
            air_temp_c = _finite("air_temp_c", air_temp_c)
            result["air_temp_c"] = air_temp_c
            result["heat_exposure_index"] = _round(
                wait * sun_share * max(0.0, air_temp_c - 35.0))
    elif air_temp_c is not None:
        result["air_temp_c"] = _finite("air_temp_c", air_temp_c)
    return result


def rank_bus_stop_shade_audits(stops, pass_score=70.0):
    """Rank bus stops worst-first by shade audit score.

    ``stops`` is a non-empty sequence of mappings, each with a unique
    ``name`` plus the keyword arguments of
    :func:`bus_stop_shade_audit_score`.  Worst-first is deliberate:
    a shade programme spends its first riyal at the bottom of this
    list, not on polishing the best stop.  Ties break by name so the
    ranking is deterministic.
    """
    if isinstance(stops, (str, bytes)) or not hasattr(stops, "__iter__"):
        raise ValueError("stops must be a sequence of mappings")
    stops = list(stops)
    if not stops:
        raise ValueError("stops must be non-empty")
    pass_score = _finite("pass_score", pass_score)
    if not 0.0 <= pass_score <= 100.0:
        raise ValueError("pass_score must be between 0 and 100")
    ranked = []
    seen = set()
    for i, stop in enumerate(stops):
        if not isinstance(stop, dict):
            raise ValueError(f"stops[{i}] must be a mapping")
        name = _name(stop.get("name"), None)
        if name is None:
            raise ValueError(f"stops[{i}] needs a name")
        if name in seen:
            raise ValueError(f"duplicate stop name: {name}")
        seen.add(name)
        kwargs = {k: v for k, v in stop.items() if k != "name"}
        if "pass_score" in kwargs:
            raise ValueError("pass_score is set once for the ranking")
        audit = bus_stop_shade_audit_score(pass_score=pass_score, **kwargs)
        ranked.append({"name": name, "score": audit["score"],
                       "grade": audit["grade"],
                       "passes": audit["passes"],
                       "deficiencies": audit["deficiencies"],
                       "top_priority": (audit["priority_actions"][0]
                                        ["component"]
                                        if audit["priority_actions"]
                                        else None)})
    ranked.sort(key=lambda r: (r["score"], r["name"]))
    for rank, entry in enumerate(ranked, start=1):
        entry["rank_worst_first"] = rank
    scores = sorted(r["score"] for r in ranked)
    mid = len(scores) // 2
    median = scores[mid] if len(scores) % 2 else \
        (scores[mid - 1] + scores[mid]) / 2.0
    passing = sum(1 for r in ranked if r["passes"])
    return {
        "stop_count": len(ranked),
        "mean_score": _round(sum(scores) / len(scores)),
        "median_score": _round(median),
        "worst_stop": ranked[0]["name"],
        "best_stop": ranked[-1]["name"],
        "passing_count": passing,
        "passing_share": _round(passing / len(ranked), 6),
        "ranked_worst_first": ranked,
    }


# ------------------------------------------- cool pavement + shade combined

def _shade_factor(shade_share, transmissivity):
    """Fraction of solar still reaching a surface/person under shade."""
    return (1.0 - shade_share) + shade_share * transmissivity


def cool_pavement_shade_combined(
        air_temp_c=42.0, solar_irradiance_w_m2=900.0,
        baseline_albedo=0.15, cool_albedo=0.45, shade_share=0.5,
        shade_transmissivity=0.15, heat_transfer_w_m2_k=30.0,
        person_direct_factor=0.35, person_ground_view_factor=0.25,
        area_m2=None, cool_pavement_cost_per_m2=None,
        shade_cost_per_m2=None):
    """Combined cool-pavement + shade surface screen, with the overlap.

    One-node balance ``T_surf = T_air + (1-albedo)*solar*shade_factor/h``
    evaluated four ways: baseline, cool pavement only, shade only, and
    both.  The combined reduction is *less* than the sum of the two
    single-measure reductions -- shade removes sunlight the pale
    surface would have reflected -- and ``overlap_reduction_c`` is
    exactly that double-count, the number that inflated business cases
    forget.  ``combined_share_of_naive_sum`` says how much of the naive
    sum survives.

    The pedestrian proxy is the second trap: radiant load on a person
    is modelled as ``solar*shade_factor*(direct_factor +
    ground_view_factor*albedo)``, so a pale surface with little shade
    *raises* the load on pedestrians (reflected sun) even while the
    pavement itself cools.  ``reflected_radiation_tradeoff`` flags
    exactly that; adding shade turns it off.  At night
    (``solar_irradiance_w_m2=0``) both measures do nothing in this
    screen -- thermal-mass release after dark is excluded, so do not
    read a zero here as "no night effect in reality".

    With ``area_m2`` and unit costs, total cost and cost per degree of
    combined surface reduction are reported for ranking options.
    Shade cost is charged on the shaded area only.
    """
    air_temp_c = _finite("air_temp_c", air_temp_c)
    solar = _nonnegative("solar_irradiance_w_m2", solar_irradiance_w_m2)
    baseline_albedo = _share("baseline_albedo", baseline_albedo)
    cool_albedo = _share("cool_albedo", cool_albedo)
    shade_share = _share("shade_share", shade_share)
    shade_transmissivity = _share(
        "shade_transmissivity", shade_transmissivity)
    h = _positive("heat_transfer_w_m2_k", heat_transfer_w_m2_k)
    person_direct_factor = _nonnegative(
        "person_direct_factor", person_direct_factor)
    person_ground_view_factor = _nonnegative(
        "person_ground_view_factor", person_ground_view_factor)

    factor = _shade_factor(shade_share, shade_transmissivity)

    def surface(albedo, shade_f):
        return air_temp_c + (1.0 - albedo) * solar * shade_f / h

    def person_load(albedo, shade_f):
        return solar * shade_f * (person_direct_factor
                                  + person_ground_view_factor * albedo)

    baseline = surface(baseline_albedo, 1.0)
    cool_only = surface(cool_albedo, 1.0)
    shade_only = surface(baseline_albedo, factor)
    combined = surface(cool_albedo, factor)
    cool_reduction = baseline - cool_only
    shade_reduction = baseline - shade_only
    combined_reduction = baseline - combined
    naive_sum = cool_reduction + shade_reduction
    load_baseline = person_load(baseline_albedo, 1.0)
    load_cool = person_load(cool_albedo, 1.0)
    load_combined = person_load(cool_albedo, factor)
    result = {
        "air_temp_c": air_temp_c,
        "solar_irradiance_w_m2": solar,
        "shade_factor": _round(factor, 6),
        "baseline_surface_temp_c": _round(baseline),
        "cool_only_surface_temp_c": _round(cool_only),
        "shade_only_surface_temp_c": _round(shade_only),
        "combined_surface_temp_c": _round(combined),
        "cool_only_reduction_c": _round(cool_reduction),
        "shade_only_reduction_c": _round(shade_reduction),
        "combined_reduction_c": _round(combined_reduction),
        "naive_sum_reduction_c": _round(naive_sum),
        "overlap_reduction_c": _round(naive_sum - combined_reduction),
        "combined_share_of_naive_sum": (
            _round(combined_reduction / naive_sum, 6)
            if naive_sum > 0 else None),
        "pedestrian_radiant_load_baseline_w_m2": _round(load_baseline),
        "pedestrian_radiant_load_cool_only_w_m2": _round(load_cool),
        "pedestrian_radiant_load_combined_w_m2": _round(load_combined),
        "pedestrian_load_change_combined_w_m2": _round(
            load_combined - load_baseline),
        "reflected_radiation_tradeoff": load_combined > load_baseline,
        "cool_only_raises_pedestrian_load": load_cool > load_baseline,
        "night_no_solar_benefit": solar == 0.0,
    }
    if area_m2 is not None:
        area_m2 = _positive("area_m2", area_m2)
        result["area_m2"] = area_m2
        total_cost = None
        if cool_pavement_cost_per_m2 is not None:
            cool_cost = _nonnegative(
                "cool_pavement_cost_per_m2", cool_pavement_cost_per_m2)
            result["cool_pavement_cost"] = _round(area_m2 * cool_cost, 2)
            total_cost = area_m2 * cool_cost
        if shade_cost_per_m2 is not None:
            shade_cost = _nonnegative(
                "shade_cost_per_m2", shade_cost_per_m2)
            shaded_area = area_m2 * shade_share
            result["shaded_area_m2"] = _round(shaded_area)
            result["shade_cost"] = _round(shaded_area * shade_cost, 2)
            total_cost = (total_cost or 0.0) + shaded_area * shade_cost
        if total_cost is not None:
            result["total_cost"] = _round(total_cost, 2)
            result["cost_per_degree_reduction"] = (
                _round(total_cost / combined_reduction, 2)
                if combined_reduction > 0 else None)
    elif cool_pavement_cost_per_m2 is not None \
            or shade_cost_per_m2 is not None:
        raise ValueError("unit costs need area_m2")
    return result


def required_shade_share_for_surface_temp(
        target_surface_temp_c, air_temp_c=42.0,
        solar_irradiance_w_m2=900.0, albedo=0.45,
        shade_transmissivity=0.15, heat_transfer_w_m2_k=30.0):
    """Shade share needed to hold a surface at/below a target (inverse).

    Solves the one-node balance for the shade factor, then for the
    share.  ``feasible`` is False when even full shade (factor =
    transmissivity) cannot reach the target -- the honest answer is
    then "raise albedo, raise h (wind), or lower the target", and
    ``required_shade_share_raw`` (> 1) shows by how much it misses.
    With no sun the surface sits at air temperature whatever the shade.
    """
    target = _finite("target_surface_temp_c", target_surface_temp_c)
    air_temp_c = _finite("air_temp_c", air_temp_c)
    solar = _nonnegative("solar_irradiance_w_m2", solar_irradiance_w_m2)
    albedo = _share("albedo", albedo)
    transmissivity = _share("shade_transmissivity", shade_transmissivity)
    h = _positive("heat_transfer_w_m2_k", heat_transfer_w_m2_k)
    unshaded = air_temp_c + (1.0 - albedo) * solar / h
    full_shade = air_temp_c + (1.0 - albedo) * solar * transmissivity / h
    if solar == 0.0 or albedo == 1.0:
        feasible = air_temp_c <= target
        return {"target_surface_temp_c": target,
                "unshaded_surface_temp_c": _round(unshaded),
                "full_shade_surface_temp_c": _round(full_shade),
                "required_shade_share": 0.0 if feasible else None,
                "required_shade_share_raw": 0.0 if feasible else None,
                "feasible": feasible, "already_met_unshaded": feasible}
    factor_needed = (target - air_temp_c) * h / ((1.0 - albedo) * solar)
    if factor_needed >= 1.0:
        raw = 0.0
    elif transmissivity >= 1.0:
        raw = math.inf
    else:
        raw = (1.0 - factor_needed) / (1.0 - transmissivity)
    feasible = raw <= 1.0
    return {
        "target_surface_temp_c": target,
        "unshaded_surface_temp_c": _round(unshaded),
        "full_shade_surface_temp_c": _round(full_shade),
        "required_shade_share": _round(raw, 6) if feasible else None,
        "required_shade_share_raw": _round(raw, 6),
        "feasible": feasible,
        "already_met_unshaded": factor_needed >= 1.0,
    }


def required_albedo_for_surface_temp(
        target_surface_temp_c, air_temp_c=42.0,
        solar_irradiance_w_m2=900.0, shade_share=0.0,
        shade_transmissivity=0.15, heat_transfer_w_m2_k=30.0):
    """Albedo needed to hold a surface at/below a target (inverse).

    Mirror of :func:`required_shade_share_for_surface_temp`: solves
    ``(1-albedo) = (target-air)*h/(solar*shade_factor)``.  Infeasible
    (raw albedo > 1) means no real coating gets there under the stated
    sun and shade -- check the pedestrian reflected-load trade-off in
    :func:`cool_pavement_shade_combined` before chasing very high
    albedo where people walk.
    """
    target = _finite("target_surface_temp_c", target_surface_temp_c)
    air_temp_c = _finite("air_temp_c", air_temp_c)
    solar = _nonnegative("solar_irradiance_w_m2", solar_irradiance_w_m2)
    shade_share = _share("shade_share", shade_share)
    transmissivity = _share("shade_transmissivity", shade_transmissivity)
    h = _positive("heat_transfer_w_m2_k", heat_transfer_w_m2_k)
    factor = _shade_factor(shade_share, transmissivity)
    if solar == 0.0 or factor == 0.0:
        feasible = air_temp_c <= target
        return {"target_surface_temp_c": target,
                "shade_factor": _round(factor, 6),
                "required_albedo": 0.0 if feasible else None,
                "required_albedo_raw": 0.0 if feasible else None,
                "feasible": feasible, "already_met": feasible}
    raw = 1.0 - (target - air_temp_c) * h / (solar * factor)
    if raw <= 0.0:
        return {"target_surface_temp_c": target,
                "shade_factor": _round(factor, 6),
                "required_albedo": 0.0,
                "required_albedo_raw": _round(raw, 6),
                "feasible": True, "already_met": True}
    feasible = raw <= 1.0
    return {
        "target_surface_temp_c": target,
        "shade_factor": _round(factor, 6),
        "required_albedo": _round(raw, 6) if feasible else None,
        "required_albedo_raw": _round(raw, 6),
        "feasible": feasible,
        "already_met": False,
    }


# ------------------------------------------------- night-time traffic shift

def night_time_heat_traffic_shift(
        daytime_trips, daytime_temp_c, night_temp_c,
        discretionary_share=0.4, max_shift_share=0.5,
        heat_threshold_c=35.0, heat_scale_c=6.0,
        reference_cooling_c=10.0, existing_night_trips=0.0,
        daytime_capacity_trips=None, night_capacity_trips=None):
    """Share of daytime trips shifting to night under extreme heat.

    Screen: ``shifted = daytime_trips * discretionary_share *
    max_shift_share * heat_factor * cooling_factor`` where
    ``heat_factor = 1 - exp(-max(0, T_day-threshold)/scale)`` saturates
    (the first degrees above the threshold move the most trips) and
    ``cooling_factor = clamp((T_day-T_night)/reference_cooling, 0, 1)``
    -- nobody shifts into a night that is just as hot.  Only
    discretionary trips can move; commuting tied to work/school hours
    is in the unshiftable remainder by construction.

    With capacities, day/night volume-capacity ratios before and after
    show the real planning question: relief of the daytime peak bought
    at the price of loading the night, where staffing, lighting and
    transit service are thinnest.  ``night_tips_over_capacity`` flags
    a shift that solves the day by breaking the night.
    """
    daytime_trips = _nonnegative("daytime_trips", daytime_trips)
    daytime_temp_c = _finite("daytime_temp_c", daytime_temp_c)
    night_temp_c = _finite("night_temp_c", night_temp_c)
    discretionary_share = _share("discretionary_share", discretionary_share)
    max_shift_share = _share("max_shift_share", max_shift_share)
    heat_threshold_c = _finite("heat_threshold_c", heat_threshold_c)
    heat_scale_c = _positive("heat_scale_c", heat_scale_c)
    reference_cooling_c = _positive(
        "reference_cooling_c", reference_cooling_c)
    existing_night_trips = _nonnegative(
        "existing_night_trips", existing_night_trips)

    excess = max(0.0, daytime_temp_c - heat_threshold_c)
    heat_factor = 1.0 - math.exp(-excess / heat_scale_c)
    cooling = daytime_temp_c - night_temp_c
    cooling_factor = min(1.0, max(0.0, cooling / reference_cooling_c))
    shift_share_discretionary = max_shift_share * heat_factor \
        * cooling_factor
    shifted = daytime_trips * discretionary_share \
        * shift_share_discretionary
    remaining_day = daytime_trips - shifted
    new_night = existing_night_trips + shifted
    if excess == 0.0:
        band = "no_heat_shift"
    elif cooling_factor == 0.0:
        band = "night_too_hot_to_shift"
    elif shift_share_discretionary >= 0.3:
        band = "strong_shift"
    elif shift_share_discretionary >= 0.15:
        band = "moderate_shift"
    else:
        band = "weak_shift"
    result = {
        "daytime_trips": daytime_trips,
        "daytime_temp_c": daytime_temp_c,
        "night_temp_c": night_temp_c,
        "cooling_c": _round(cooling),
        "heat_factor": _round(heat_factor, 6),
        "cooling_factor": _round(cooling_factor, 6),
        "shift_share_of_discretionary": _round(
            shift_share_discretionary, 6),
        "shifted_trips": _round(shifted),
        "shifted_share_of_daytime": _round(
            shifted / daytime_trips, 6) if daytime_trips > 0 else 0.0,
        "remaining_daytime_trips": _round(remaining_day),
        "existing_night_trips": existing_night_trips,
        "new_night_trips": _round(new_night),
        "night_trip_growth_share": (
            _round(shifted / existing_night_trips, 6)
            if existing_night_trips > 0 else None),
        "band": band,
    }
    for label, capacity, before, after in (
            ("daytime", daytime_capacity_trips, daytime_trips,
             remaining_day),
            ("night", night_capacity_trips, existing_night_trips,
             new_night)):
        if capacity is not None:
            capacity = _positive(f"{label}_capacity_trips", capacity)
            result[f"{label}_capacity_trips"] = capacity
            result[f"{label}_vc_before"] = _round(before / capacity, 6)
            result[f"{label}_vc_after"] = _round(after / capacity, 6)
    if daytime_capacity_trips is not None \
            and night_capacity_trips is not None:
        result["night_tips_over_capacity"] = (
            existing_night_trips <= night_capacity_trips < new_night)
        result["day_relieved_below_capacity"] = (
            remaining_day <= daytime_capacity_trips < daytime_trips)
    return result


def redistribute_trips_to_night(hourly_trips, shifted_trips,
                                source_hours=(11, 12, 13, 14, 15, 16),
                                target_weights=None,
                                night_hours=(22, 23, 0, 1, 2, 3, 4, 5)):
    """Move ``shifted_trips`` out of hot hours into night hours.

    ``hourly_trips`` is 24 non-negative counts (index = hour of day).
    Trips leave ``source_hours`` in proportion to each hour's volume
    (the busiest hot hour gives up the most) and arrive in the target
    hours in proportion to ``target_weights`` (a mapping hour ->
    positive weight; default spreads over 20:00-01:00 with an evening
    peak).  Source and target hours must be disjoint.  Total trips are
    conserved exactly before rounding -- this is retiming, not
    suppression; pair it with :func:`night_time_heat_traffic_shift`
    for how many trips move.
    """
    if isinstance(hourly_trips, (str, bytes)) \
            or not hasattr(hourly_trips, "__iter__"):
        raise ValueError("hourly_trips must be a sequence of 24 numbers")
    hourly = [_nonnegative(f"hourly_trips[{i}]", v)
              for i, v in enumerate(hourly_trips)]
    if len(hourly) != 24:
        raise ValueError("hourly_trips must have exactly 24 entries")
    shifted_trips = _nonnegative("shifted_trips", shifted_trips)

    def _hours(name, values):
        hours = list(values)
        if not hours:
            raise ValueError(f"{name} must be non-empty")
        for hour in hours:
            if isinstance(hour, bool) or not isinstance(hour, int) \
                    or not 0 <= hour <= 23:
                raise ValueError(f"{name} entries must be hours 0-23")
        if len(set(hours)) != len(hours):
            raise ValueError(f"{name} must not repeat hours")
        return hours

    source_hours = _hours("source_hours", source_hours)
    night_hours = _hours("night_hours", night_hours)
    if target_weights is None:
        target_weights = {20: 3.0, 21: 4.0, 22: 3.0, 23: 2.0,
                          0: 1.0, 1: 0.5}
    if not isinstance(target_weights, dict) or not target_weights:
        raise ValueError("target_weights must be a non-empty mapping")
    weights = {}
    for hour, weight in target_weights.items():
        _hours("target_weights keys", [hour])
        weights[hour] = _positive(f"target_weights[{hour}]", weight)
    if set(source_hours) & set(weights):
        raise ValueError("source and target hours must be disjoint")

    source_total = sum(hourly[h] for h in source_hours)
    if shifted_trips > source_total:
        raise ValueError(
            "shifted_trips cannot exceed trips in source_hours")
    new_hourly = list(hourly)
    if source_total > 0:
        for hour in source_hours:
            new_hourly[hour] -= shifted_trips * hourly[hour] / source_total
    weight_total = sum(weights.values())
    for hour, weight in weights.items():
        new_hourly[hour] += shifted_trips * weight / weight_total

    total_before = sum(hourly)
    total_after = sum(new_hourly)
    peak_before = max(range(24), key=lambda h: hourly[h])
    peak_after = max(range(24), key=lambda h: new_hourly[h])
    night_before = sum(hourly[h] for h in night_hours)
    night_after = sum(new_hourly[h] for h in night_hours)
    return {
        "hourly_trips_before": [_round(v) for v in hourly],
        "hourly_trips_after": [_round(v) for v in new_hourly],
        "total_trips_before": _round(total_before),
        "total_trips_after": _round(total_after),
        "trips_conserved": abs(total_after - total_before) < 1e-6,
        "shifted_trips": shifted_trips,
        "source_hours": source_hours,
        "peak_hour_before": peak_before,
        "peak_hour_after": peak_after,
        "peak_trips_before": _round(hourly[peak_before]),
        "peak_trips_after": _round(new_hourly[peak_after]),
        "night_share_before": _round(
            night_before / total_before, 6) if total_before > 0 else 0.0,
        "night_share_after": _round(
            night_after / total_after, 6) if total_after > 0 else 0.0,
    }


# ------------------------------------------------------ AC fuel penalty

def ac_fuel_penalty(ambient_temp_c, speed_kmh=40.0,
                    baseline_fuel_l_per_100km=8.0,
                    ac_on_threshold_c=24.0, base_ac_power_kw=0.6,
                    ac_power_per_degree_kw=0.09, max_ac_power_kw=5.0,
                    solar_load_kw=0.0, engine_efficiency=0.30,
                    fuel_energy_mj_per_l=34.2, distance_km=None,
                    fuel_price_per_l=None, co2_kg_per_l=2.31):
    """Extra fuel burned by vehicle air-conditioning vs temperature.

    Compressor power screen: zero at/below ``ac_on_threshold_c``, else
    ``min(max_ac_power_kw, base + per_degree*(T-threshold) +
    solar_load_kw)``.  Extra fuel per hour is
    ``P*3.6/(efficiency*fuel_energy)`` litres; per 100 km it divides
    by speed, which is the whole story in congested Gulf traffic --
    the same compressor that costs ~11% at 100 km/h can cost a quarter
    of the fuel bill crawling at 40 km/h, and at a standstill the
    per-kilometre penalty is unbounded (use the per-hour figure;
    ``speed_kmh`` must still be > 0 here).  Defaults are placeholders
    for a mid-size petrol car; a large SUV, a weak engine efficiency
    or a heat-soaked cabin all push the penalty up.

    With ``distance_km`` the trip extra fuel, and with
    ``fuel_price_per_l`` its cost, are reported; CO2 uses the stated
    ``co2_kg_per_l`` factor.
    """
    ambient_temp_c = _finite("ambient_temp_c", ambient_temp_c)
    speed_kmh = _positive("speed_kmh", speed_kmh)
    baseline = _positive(
        "baseline_fuel_l_per_100km", baseline_fuel_l_per_100km)
    threshold = _finite("ac_on_threshold_c", ac_on_threshold_c)
    base_power = _nonnegative("base_ac_power_kw", base_ac_power_kw)
    per_degree = _nonnegative(
        "ac_power_per_degree_kw", ac_power_per_degree_kw)
    max_power = _positive("max_ac_power_kw", max_ac_power_kw)
    solar_load_kw = _nonnegative("solar_load_kw", solar_load_kw)
    engine_efficiency = _share("engine_efficiency", engine_efficiency)
    if engine_efficiency == 0.0:
        raise ValueError("engine_efficiency must be > 0")
    fuel_energy = _positive("fuel_energy_mj_per_l", fuel_energy_mj_per_l)
    co2_kg_per_l = _nonnegative("co2_kg_per_l", co2_kg_per_l)

    if ambient_temp_c <= threshold:
        power = 0.0
        capped = False
    else:
        uncapped = base_power + per_degree * (ambient_temp_c - threshold) \
            + solar_load_kw
        power = min(max_power, uncapped)
        capped = uncapped > max_power
    extra_l_per_h = power * 3.6 / (engine_efficiency * fuel_energy)
    extra_l_per_100km = extra_l_per_h / speed_kmh * 100.0
    penalty_share = extra_l_per_100km / baseline
    if penalty_share == 0.0:
        band = "ac_off"
    elif penalty_share < 0.05:
        band = "small"
    elif penalty_share < 0.15:
        band = "moderate"
    elif penalty_share < 0.30:
        band = "large"
    else:
        band = "very_large"
    result = {
        "ambient_temp_c": ambient_temp_c,
        "speed_kmh": speed_kmh,
        "ac_on": power > 0.0,
        "ac_power_kw": _round(power, 6),
        "ac_power_capped": capped,
        "extra_fuel_l_per_h": _round(extra_l_per_h, 6),
        "extra_fuel_l_per_100km": _round(extra_l_per_100km, 6),
        "baseline_fuel_l_per_100km": baseline,
        "total_fuel_l_per_100km": _round(baseline + extra_l_per_100km, 6),
        "penalty_share": _round(penalty_share, 6),
        "band": band,
    }
    if distance_km is not None:
        distance_km = _nonnegative("distance_km", distance_km)
        extra_fuel = extra_l_per_100km * distance_km / 100.0
        result["distance_km"] = distance_km
        result["trip_hours"] = _round(distance_km / speed_kmh, 6)
        result["extra_fuel_l"] = _round(extra_fuel, 6)
        result["extra_co2_kg"] = _round(extra_fuel * co2_kg_per_l, 6)
        if fuel_price_per_l is not None:
            fuel_price_per_l = _nonnegative(
                "fuel_price_per_l", fuel_price_per_l)
            result["extra_fuel_cost"] = _round(
                extra_fuel * fuel_price_per_l, 2)
    elif fuel_price_per_l is not None:
        raise ValueError("fuel_price_per_l needs distance_km")
    return result


def temperature_for_ac_penalty_share(
        target_penalty_share, speed_kmh=40.0,
        baseline_fuel_l_per_100km=8.0, ac_on_threshold_c=24.0,
        base_ac_power_kw=0.6, ac_power_per_degree_kw=0.09,
        max_ac_power_kw=5.0, solar_load_kw=0.0,
        engine_efficiency=0.30, fuel_energy_mj_per_l=34.2):
    """Ambient temperature at which the AC penalty hits a target share.

    Exact inverse of :func:`ac_fuel_penalty` on its linear stretch.
    Two honest edge cases: if the required compressor power is below
    the base+solar load, the penalty jumps straight past the target
    the moment the AC switches on (``reached_at_switch_on``); if it
    exceeds ``max_ac_power_kw`` the target is unreachable at any
    temperature under the stated cap (``feasible`` False) -- slow the
    traffic down in the assumptions and it becomes reachable again,
    which is the point of the exercise.
    """
    target = _nonnegative("target_penalty_share", target_penalty_share)
    speed_kmh = _positive("speed_kmh", speed_kmh)
    baseline = _positive(
        "baseline_fuel_l_per_100km", baseline_fuel_l_per_100km)
    threshold = _finite("ac_on_threshold_c", ac_on_threshold_c)
    base_power = _nonnegative("base_ac_power_kw", base_ac_power_kw)
    per_degree = _nonnegative(
        "ac_power_per_degree_kw", ac_power_per_degree_kw)
    max_power = _positive("max_ac_power_kw", max_ac_power_kw)
    solar_load_kw = _nonnegative("solar_load_kw", solar_load_kw)
    engine_efficiency = _share("engine_efficiency", engine_efficiency)
    if engine_efficiency == 0.0:
        raise ValueError("engine_efficiency must be > 0")
    fuel_energy = _positive("fuel_energy_mj_per_l", fuel_energy_mj_per_l)

    extra_l_per_100km = target * baseline
    extra_l_per_h = extra_l_per_100km * speed_kmh / 100.0
    required_power = extra_l_per_h * engine_efficiency * fuel_energy / 3.6
    switch_on_power = base_power + solar_load_kw
    result = {
        "target_penalty_share": target,
        "required_ac_power_kw": _round(required_power, 6),
        "max_ac_power_kw": max_power,
    }
    if target == 0.0:
        result.update({"temperature_c": threshold, "feasible": True,
                       "reached_at_switch_on": False})
    elif required_power > max_power:
        result.update({"temperature_c": None, "feasible": False,
                       "reached_at_switch_on": False})
    elif required_power <= switch_on_power:
        result.update({"temperature_c": threshold, "feasible": True,
                       "reached_at_switch_on": True})
    elif per_degree == 0.0:
        result.update({"temperature_c": None, "feasible": False,
                       "reached_at_switch_on": False})
    else:
        temp = threshold + (required_power - switch_on_power) / per_degree
        result.update({"temperature_c": _round(temp, 6),
                       "feasible": True, "reached_at_switch_on": False})
    return result


def fleet_ac_fuel_penalty(vehicles, distance_per_vehicle_km,
                          ambient_temp_c, speed_kmh=40.0,
                          fuel_price_per_l=None, **ac_kwargs):
    """Fleet-day AC fuel penalty: per-vehicle screen times the fleet.

    Thin aggregation of :func:`ac_fuel_penalty` (extra keyword
    arguments pass through) -- every vehicle is assumed to drive the
    same distance at the same speed and temperature, so this ranks
    scenarios (a hotter day, a slower network, a more efficient
    fleet) rather than forecasting a real fleet's fuel bill.
    """
    vehicles = _count("vehicles", vehicles, minimum=1)
    distance_per_vehicle_km = _nonnegative(
        "distance_per_vehicle_km", distance_per_vehicle_km)
    per_vehicle = ac_fuel_penalty(
        ambient_temp_c, speed_kmh=speed_kmh,
        distance_km=distance_per_vehicle_km,
        fuel_price_per_l=fuel_price_per_l, **ac_kwargs)
    result = {
        "vehicles": vehicles,
        "distance_per_vehicle_km": distance_per_vehicle_km,
        "ambient_temp_c": per_vehicle["ambient_temp_c"],
        "penalty_share": per_vehicle["penalty_share"],
        "extra_fuel_l_per_vehicle": per_vehicle["extra_fuel_l"],
        "extra_fuel_l_fleet": _round(
            per_vehicle["extra_fuel_l"] * vehicles, 3),
        "extra_co2_kg_fleet": _round(
            per_vehicle["extra_co2_kg"] * vehicles, 3),
    }
    if "extra_fuel_cost" in per_vehicle:
        result["extra_fuel_cost_per_vehicle"] = \
            per_vehicle["extra_fuel_cost"]
        result["extra_fuel_cost_fleet"] = _round(
            per_vehicle["extra_fuel_cost"] * vehicles, 2)
    return result


# -------------------------------------- pedestrian route choice: shade/distance

def _unshaded_weight(air_temp_c, comfort_threshold_c,
                     heat_sensitivity_per_c):
    return 1.0 + heat_sensitivity_per_c * max(
        0.0, air_temp_c - comfort_threshold_c)


def pedestrian_route_heat_cost(
        distance_m, shade_share, air_temp_c=42.0,
        comfort_threshold_c=30.0, heat_sensitivity_per_c=0.06,
        walking_speed_kmh=4.8, crossings=0, delay_per_crossing_min=0.5,
        extra_delay_min=0.0, solar_operative_gain_c=6.0,
        shade_cooling_c=8.0, exposure_threshold_c=35.0):
    """Generalised cost of one walking route under heat (screen).

    A shaded metre costs 1 equivalent metre; an unshaded metre costs
    ``w = 1 + sensitivity*max(0, T-comfort_threshold)`` (default
    ``w = 1.72`` at 42 C, ``1.0`` at/below 30 C -- on a mild day shade
    buys nothing in this screen and the shortest route wins, as it
    should).  Crossing and other delays convert to equivalent metres
    at walking speed, so a shaded route that forces two long signal
    waits in the sun can lose to a direct one.  Heat exposure is
    reported separately as degree-minutes of operative temperature
    above ``exposure_threshold_c`` (unshaded operative = air +
    ``solar_operative_gain_c``; shaded = that minus
    ``shade_cooling_c``), because equivalent metres rank routes while
    degree-minutes describe what the walker actually absorbs.
    """
    distance_m = _positive("distance_m", distance_m)
    shade_share = _share("shade_share", shade_share)
    air_temp_c = _finite("air_temp_c", air_temp_c)
    comfort_threshold_c = _finite(
        "comfort_threshold_c", comfort_threshold_c)
    heat_sensitivity_per_c = _nonnegative(
        "heat_sensitivity_per_c", heat_sensitivity_per_c)
    walking_speed_kmh = _positive("walking_speed_kmh", walking_speed_kmh)
    crossings = _count("crossings", crossings)
    delay_per_crossing_min = _nonnegative(
        "delay_per_crossing_min", delay_per_crossing_min)
    extra_delay_min = _nonnegative("extra_delay_min", extra_delay_min)
    solar_operative_gain_c = _nonnegative(
        "solar_operative_gain_c", solar_operative_gain_c)
    shade_cooling_c = _nonnegative("shade_cooling_c", shade_cooling_c)
    exposure_threshold_c = _finite(
        "exposure_threshold_c", exposure_threshold_c)

    weight = _unshaded_weight(air_temp_c, comfort_threshold_c,
                              heat_sensitivity_per_c)
    shaded_m = distance_m * shade_share
    unshaded_m = distance_m - shaded_m
    speed_m_min = walking_speed_kmh * 1000.0 / 60.0
    delay_min = crossings * delay_per_crossing_min + extra_delay_min
    generalised_m = shaded_m + weight * unshaded_m \
        + delay_min * speed_m_min
    walk_min = distance_m / speed_m_min
    unshaded_operative = air_temp_c + solar_operative_gain_c
    shaded_operative = unshaded_operative - shade_cooling_c
    exposure = (shaded_m / speed_m_min
                * max(0.0, shaded_operative - exposure_threshold_c)
                + unshaded_m / speed_m_min
                * max(0.0, unshaded_operative - exposure_threshold_c))
    return {
        "distance_m": distance_m,
        "shade_share": shade_share,
        "shaded_m": _round(shaded_m),
        "unshaded_m": _round(unshaded_m),
        "air_temp_c": air_temp_c,
        "unshaded_metre_weight": _round(weight, 6),
        "crossings": crossings,
        "delay_min": _round(delay_min, 6),
        "walk_time_min": _round(walk_min, 6),
        "total_time_min": _round(walk_min + delay_min, 6),
        "generalised_cost_m": _round(generalised_m, 6),
        "generalised_cost_per_m": _round(generalised_m / distance_m, 6),
        "unshaded_operative_temp_c": _round(unshaded_operative),
        "shaded_operative_temp_c": _round(shaded_operative),
        "heat_exposure_degree_min": _round(exposure, 6),
    }


def compare_pedestrian_routes(routes, air_temp_c=42.0,
                              logit_scale_m=300.0, **cost_kwargs):
    """Rank walking routes by heat-adjusted cost, with choice shares.

    ``routes`` is a non-empty sequence of mappings with unique
    ``name``, ``distance_m`` and ``shade_share`` (plus optional
    ``crossings`` / ``extra_delay_min``); remaining keyword arguments
    pass to :func:`pedestrian_route_heat_cost`.  Choice shares are a
    logit over generalised cost, ``P ~ exp(-cost/logit_scale_m)`` --
    the scale is the stated placeholder for how sharply walkers trade
    distance against shade, and small scales make the model nearly
    deterministic.  ``detour_worth_it`` is True when the recommended
    route is not the shortest: the longer shaded route genuinely pays
    under the stated temperature, which stops being true as the day
    cools -- rerun at the evening temperature before signing a route.
    """
    if isinstance(routes, (str, bytes)) \
            or not hasattr(routes, "__iter__"):
        raise ValueError("routes must be a sequence of mappings")
    routes = list(routes)
    if not routes:
        raise ValueError("routes must be non-empty")
    air_temp_c = _finite("air_temp_c", air_temp_c)
    logit_scale_m = _positive("logit_scale_m", logit_scale_m)
    scored = []
    seen = set()
    for i, route in enumerate(routes):
        if not isinstance(route, dict):
            raise ValueError(f"routes[{i}] must be a mapping")
        name = _name(route.get("name"), None)
        if name is None:
            raise ValueError(f"routes[{i}] needs a name")
        if name in seen:
            raise ValueError(f"duplicate route name: {name}")
        seen.add(name)
        kwargs = {k: v for k, v in route.items()
                  if k not in ("name", "distance_m", "shade_share")}
        overlap = set(kwargs) & set(cost_kwargs)
        if overlap:
            raise ValueError(
                f"route {name} repeats shared parameters: "
                f"{sorted(overlap)}")
        cost = pedestrian_route_heat_cost(
            route.get("distance_m"), route.get("shade_share"),
            air_temp_c=air_temp_c, **kwargs, **cost_kwargs)
        cost["name"] = name
        scored.append(cost)
    min_cost = min(r["generalised_cost_m"] for r in scored)
    weights = [math.exp(-(r["generalised_cost_m"] - min_cost)
                        / logit_scale_m) for r in scored]
    weight_total = sum(weights)
    for route, weight in zip(scored, weights):
        route["choice_probability"] = _round(weight / weight_total, 6)
    ranked = sorted(scored, key=lambda r: (r["generalised_cost_m"],
                                           r["name"]))
    for rank, route in enumerate(ranked, start=1):
        route["rank"] = rank
    shortest = min(scored, key=lambda r: (r["distance_m"], r["name"]))
    recommended = ranked[0]
    return {
        "air_temp_c": air_temp_c,
        "route_count": len(ranked),
        "recommended_route": recommended["name"],
        "shortest_route": shortest["name"],
        "detour_worth_it": recommended["name"] != shortest["name"],
        "extra_distance_m_vs_shortest": _round(
            recommended["distance_m"] - shortest["distance_m"]),
        "extra_distance_share_vs_shortest": _round(
            recommended["distance_m"] / shortest["distance_m"] - 1.0, 6),
        "shade_gain_vs_shortest": _round(
            recommended["shade_share"] - shortest["shade_share"], 6),
        "generalised_saving_m_vs_shortest": _round(
            shortest["generalised_cost_m"]
            - recommended["generalised_cost_m"], 6),
        "exposure_saving_degree_min_vs_shortest": _round(
            shortest["heat_exposure_degree_min"]
            - recommended["heat_exposure_degree_min"], 6),
        "ranked_routes": ranked,
    }


def shade_detour_breakeven(direct_distance_m, direct_shade_share,
                           alternative_shade_share, air_temp_c=42.0,
                           comfort_threshold_c=30.0,
                           heat_sensitivity_per_c=0.06,
                           direct_delay_equiv_m=0.0,
                           alternative_delay_equiv_m=0.0):
    """Longest shaded detour that still beats the direct route.

    Solves ``D_alt*(s_alt + w*(1-s_alt)) + delay_alt =
    D_direct*(s_direct + w*(1-s_direct)) + delay_direct`` for
    ``D_alt``.  ``max_detour_share`` is the headline: at 42 C with the
    defaults, a fully shaded alternative can be roughly 70% longer
    than a fully unshaded direct route and still break even; on a
    mild day (``w = 1``) the answer collapses to "no detour at all",
    which is the correct, if unglamorous, result.  If the alternative
    is no shadier than the direct route the break-even distance is at
    or below the direct distance -- there is no detour to justify.
    """
    direct_distance_m = _positive("direct_distance_m", direct_distance_m)
    direct_shade_share = _share(
        "direct_shade_share", direct_shade_share)
    alternative_shade_share = _share(
        "alternative_shade_share", alternative_shade_share)
    air_temp_c = _finite("air_temp_c", air_temp_c)
    comfort_threshold_c = _finite(
        "comfort_threshold_c", comfort_threshold_c)
    heat_sensitivity_per_c = _nonnegative(
        "heat_sensitivity_per_c", heat_sensitivity_per_c)
    direct_delay_equiv_m = _nonnegative(
        "direct_delay_equiv_m", direct_delay_equiv_m)
    alternative_delay_equiv_m = _nonnegative(
        "alternative_delay_equiv_m", alternative_delay_equiv_m)

    weight = _unshaded_weight(air_temp_c, comfort_threshold_c,
                              heat_sensitivity_per_c)
    direct_unit = direct_shade_share + weight * (1.0 - direct_shade_share)
    alt_unit = alternative_shade_share \
        + weight * (1.0 - alternative_shade_share)
    direct_cost = direct_distance_m * direct_unit + direct_delay_equiv_m
    max_alt_distance = (direct_cost - alternative_delay_equiv_m) / alt_unit
    return {
        "direct_distance_m": direct_distance_m,
        "direct_shade_share": direct_shade_share,
        "alternative_shade_share": alternative_shade_share,
        "air_temp_c": air_temp_c,
        "unshaded_metre_weight": _round(weight, 6),
        "direct_generalised_cost_m": _round(direct_cost, 6),
        "max_alternative_distance_m": _round(max_alt_distance, 6),
        "max_detour_m": _round(max_alt_distance - direct_distance_m, 6),
        "max_detour_share": _round(
            max_alt_distance / direct_distance_m - 1.0, 6),
        "detour_justified": max_alt_distance > direct_distance_m,
    }


def required_shade_share_for_detour(direct_distance_m,
                                    direct_shade_share,
                                    detour_distance_m, air_temp_c=42.0,
                                    comfort_threshold_c=30.0,
                                    heat_sensitivity_per_c=0.06):
    """Shade share a detour of a given length needs to break even.

    Inverse of :func:`shade_detour_breakeven` (no delay terms):
    ``s_alt = (w - cost_direct/D_detour)/(w-1)``.  ``feasible`` is
    False when the raw share exceeds 1 -- even a fully shaded detour
    of that length loses, so shorten the detour or shade the direct
    route instead.  At/below the comfort threshold ``w = 1`` and
    shade has no value in this screen: only a detour no longer than
    the direct route can break even, at any shade share.
    """
    direct_distance_m = _positive("direct_distance_m", direct_distance_m)
    direct_shade_share = _share(
        "direct_shade_share", direct_shade_share)
    detour_distance_m = _positive("detour_distance_m", detour_distance_m)
    air_temp_c = _finite("air_temp_c", air_temp_c)
    comfort_threshold_c = _finite(
        "comfort_threshold_c", comfort_threshold_c)
    heat_sensitivity_per_c = _nonnegative(
        "heat_sensitivity_per_c", heat_sensitivity_per_c)

    weight = _unshaded_weight(air_temp_c, comfort_threshold_c,
                              heat_sensitivity_per_c)
    direct_unit = direct_shade_share + weight * (1.0 - direct_shade_share)
    direct_cost = direct_distance_m * direct_unit
    if weight == 1.0:
        feasible = detour_distance_m <= direct_distance_m
        return {
            "direct_distance_m": direct_distance_m,
            "detour_distance_m": detour_distance_m,
            "air_temp_c": air_temp_c,
            "unshaded_metre_weight": 1.0,
            "required_shade_share": 0.0 if feasible else None,
            "required_shade_share_raw": None,
            "feasible": feasible,
            "note": "no heat penalty at this temperature; "
                    "shade cannot pay for extra distance",
        }
    raw = (weight - direct_cost / detour_distance_m) / (weight - 1.0)
    feasible = raw <= 1.0
    return {
        "direct_distance_m": direct_distance_m,
        "detour_distance_m": detour_distance_m,
        "air_temp_c": air_temp_c,
        "unshaded_metre_weight": _round(weight, 6),
        "required_shade_share": _round(max(0.0, raw), 6)
        if feasible else None,
        "required_shade_share_raw": _round(raw, 6),
        "feasible": feasible,
        "already_wins_unshaded": raw <= 0.0,
    }
