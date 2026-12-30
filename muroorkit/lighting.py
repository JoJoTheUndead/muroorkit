"""Street-lighting screening -- spacing and uniformity, solar
streetlights, glare, adaptive dimming, and pedestrian-crossing
lighting.

Preliminary / educational estimates, in the spirit of the rest of
MuroorKit: every coefficient below is a *stated assumption* to
calibrate with local data (luminaire photometric files and a
lighting calculation, measured illuminance grids, solar resource
and soiling records, battery datasheets, traffic and pedestrian
counts by hour, and driver-approach observations), not a lighting
design, not a substitute for the governing road-lighting standard,
not an electrical or structural design for poles, panels or
batteries, and not an official figure for any Saudi city, road or
operator.  The Saudi/Gulf context -- wide arterials, high night
temperatures and dust that derate panels and batteries, strong sun
that makes solar streetlights plausible on remote or new roads,
and crossings where a pedestrian must be seen against a bright,
fast road -- is the motivating setting, but no illuminance, solar,
cost or safety figure for a real place is asserted anywhere in
this module: such numbers are inputs, and the defaults are
round-number screening assumptions stated at each function.

Covered: a lumen-method spacing screen with a point-by-point
uniformity model along the road centreline; solar streetlight
sizing (panel watts-peak and battery watt-hours from night energy,
peak sun hours, derating and autonomy nights); a disability-glare
screen (Stiles-Holladay veiling luminance summed over sources,
with a threshold-increment proxy); adaptive-dimming energy, cost
and CO2 saving from an explicit hour-by-hour dimming profile, with
controls payback; a pedestrian-crossing screen (horizontal and
vertical illuminance against stated targets, pedestrian-vs-road
contrast, luminaire placement relative to the driver approach, and
stopping sight distance at the approach speed); and a combined
screen joining the pieces for one illustrative arterial.

Units are explicit in argument names.  Fractions (utilisation,
maintenance, derating, dimming levels, reflectances) are in
[0, 1]-style form, not percent; the few percent quantities say
``_pct`` in their name.  Money, where a price input is supplied,
is in Saudi riyals (SAR); default prices are screening assumptions
for comparing options, not market quotations or regulated tariffs.
Pure standard library.
"""
import math

__all__ = [
    "horizontal_illuminance_lux",
    "illuminance_uniformity_screen",
    "streetlight_spacing_screen",
    "solar_streetlight_sizing",
    "veiling_luminance_cd_m2",
    "glare_screen",
    "adaptive_dimming_saving",
    "pedestrian_crossing_lighting_screen",
    "lighting_screen",
]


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
    if allow_one:
        _require(number <= 1, f"{name} must be <= 1 (a fraction, not %)")
    else:
        _require(number < 1, f"{name} must be < 1 (a fraction, not %)")
    return number


def _optional_positive(name, value):
    return None if value is None else _positive(name, value)


def _optional_nonnegative(name, value):
    return None if value is None else _nonnegative(name, value)


def _ceil_div(numerator, denominator):
    """Ceiling of a ratio, tolerant of float dust at exact fits."""
    return int(math.ceil(numerator / denominator - 1e-9))


def _round_up_to(value, increment):
    return _ceil_div(value, increment) * increment


# ------------------------------------------------- point illuminance model
def horizontal_illuminance_lux(intensity_cd, mounting_height_m,
                               horizontal_distance_m):
    """Horizontal illuminance from one luminaire (screening model).

    Inverse-square with cosine incidence: with intensity ``I``
    (candela) toward the point, mounting height ``h`` and
    horizontal distance ``r`` from the point below the luminaire,
    ``E = I * h / (h^2 + r^2)^1.5`` lux.  This is exact geometry
    for a point source; what it leaves out is everything a real
    luminaire does -- its intensity distribution (a streetlight
    throws light along the road, not equally in all directions),
    tilt, dirt and ageing.  Use it to compare spacings and heights,
    not to certify a lux level.
    """
    intensity = _nonnegative("intensity_cd", intensity_cd)
    height = _positive("mounting_height_m", mounting_height_m)
    distance = _nonnegative("horizontal_distance_m",
                            horizontal_distance_m)
    return intensity * height / (height ** 2 + distance ** 2) ** 1.5


def illuminance_uniformity_screen(spacing_m, mounting_height_m,
                                  luminaire_lumens,
                                  lateral_offset_m=0.0,
                                  maintenance_factor=0.80,
                                  sample_count=21):
    """Uniformity along a line parallel to a row of luminaires.

    Stated model: each luminaire radiates its (maintained) lumens
    uniformly into the downward hemisphere, so its intensity in
    every downward direction is ``lumens * maintenance_factor /
    (2*pi)`` candela, and illuminance at a point is the sum of
    :func:`horizontal_illuminance_lux` over the luminaires at
    -3 to +4 spacings.  Points are sampled evenly over one spacing
    (``sample_count``, odd, so the midpoint between poles -- usually
    the darkest point -- is sampled exactly) at ``lateral_offset_m``
    from the pole line (half the road width puts the sample line on
    the road centreline for edge-mounted poles).  The average is
    the trapezoidal mean over the spacing.

    Reported uniformity is U0 = min/average and U1 = min/max on
    that sample line.  Bands are a stated screening convention of
    this module, not a lighting standard: U0 >= 0.40
    ``within_screen``, 0.25-0.40 ``marginal_check_dark_patches``,
    below 0.25 ``poor_dark_patches_likely``.  A real luminaire's
    distribution is shaped to flatten exactly this profile, so the
    model is pessimistic for a good optic and optimistic for a
    badly aimed one; its job is to show what spacing and height do
    to uniformity, which they do in the same direction in reality:
    wider spacing and lower poles make dark patches.
    """
    spacing = _positive("spacing_m", spacing_m)
    height = _positive("mounting_height_m", mounting_height_m)
    lumens = _positive("luminaire_lumens", luminaire_lumens)
    offset = _nonnegative("lateral_offset_m", lateral_offset_m)
    maintenance = _fraction("maintenance_factor", maintenance_factor)
    samples = _whole("sample_count", sample_count, minimum=3)
    _require(samples % 2 == 1,
             "sample_count must be odd so the midpoint is sampled")

    intensity = lumens * maintenance / (2.0 * math.pi)
    positions = [spacing * index / (samples - 1)
                 for index in range(samples)]
    values = []
    for position in positions:
        total = 0.0
        for pole_index in range(-3, 5):
            along = position - pole_index * spacing
            distance = math.hypot(along, offset)
            total += horizontal_illuminance_lux(
                intensity, height, distance)
        values.append(total)
    # Trapezoidal average over one spacing.
    average = (sum(values) - 0.5 * (values[0] + values[-1])) / (
        samples - 1)
    minimum = min(values)
    maximum = max(values)
    min_position = positions[values.index(minimum)]
    max_position = positions[values.index(maximum)]
    u0 = minimum / average if average > 0 else None
    u1 = minimum / maximum if maximum > 0 else None
    if u0 is None:
        band = "no_light"
    elif u0 >= 0.40:
        band = "within_screen"
    elif u0 >= 0.25:
        band = "marginal_check_dark_patches"
    else:
        band = "poor_dark_patches_likely"
    return {
        "spacing_m": spacing,
        "mounting_height_m": height,
        "spacing_to_height_ratio": spacing / height,
        "lateral_offset_m": offset,
        "assumed_intensity_cd": intensity,
        "average_lux_on_sample_line": average,
        "minimum_lux": minimum,
        "maximum_lux": maximum,
        "minimum_at_m_from_pole": min_position,
        "maximum_at_m_from_pole": max_position,
        "uniformity_u0_min_over_avg": u0,
        "uniformity_u1_min_over_max": u1,
        "uniformity_band": band,
        "sample_positions_m": positions,
        "sample_lux": values,
        "notes": ("Uniform-hemisphere point model, not a photometric "
                  "calculation; bands are this module's stated "
                  "screening convention, not a standard."),
    }


# ------------------------------------------------------------- spacing
def streetlight_spacing_screen(road_width_m, mounting_height_m,
                               luminaire_lumens, target_avg_lux,
                               proposed_spacing_m=None,
                               luminaires_per_spacing=1,
                               coefficient_of_utilization=0.40,
                               maintenance_factor=0.80,
                               road_length_km=None,
                               luminaire_watt=None,
                               burning_hours_per_night=11.0,
                               nights_per_year=365.0,
                               electricity_price_sar_per_kwh=None,
                               lateral_offset_m=None):
    """Lumen-method spacing for a target average illuminance.

    The lumen (utilisation-factor) method: average illuminance
    over one spacing bay is ``E = lumens * CU * MF * n / (S * W)``
    with ``n`` luminaires per spacing (1 for single-side or
    staggered counted per bay, 2 for opposite pairs), spacing
    ``S`` and road width ``W``.  Solved for spacing, that gives
    the widest spacing that still hits ``target_avg_lux`` *on
    average*.  ``coefficient_of_utilization`` (the share of lumens
    landing on the road, default 0.40) and ``maintenance_factor``
    (dirt and ageing, default 0.80) are stated assumptions -- in a
    real design both come from the luminaire's photometry, the
    geometry, and a cleaning regime, and dust makes the second one
    earn its keep.

    Average alone is how dark patches get built, so the screen
    also runs :func:`illuminance_uniformity_screen` at the
    proposed (or widest) spacing and transfers its min/average
    ratio onto the lumen-method average to estimate the darkest
    point.  The uniformity model is a single pole row sampled at
    ``lateral_offset_m`` (default half the road width, the
    centreline for edge poles), which is conservative for opposite
    pairs.  Spacing-to-height bands are a stated convention:
    S/H <= 3.5 ``within_screen``, 3.5-4.5 ``marginal``, above 4.5
    ``wide_check_uniformity``.  A width-to-height ratio above 1.5
    is flagged: one row of poles cannot light across a road much
    wider than it is tall, whatever the average says.

    With ``road_length_km`` the luminaire count is
    ``ceil(length/spacing) * n`` (end poles and junctions ignored,
    a screening count); with ``luminaire_watt`` it also reports
    power density and annual energy, reduced by nothing -- dimming
    is :func:`adaptive_dimming_saving`'s job.
    """
    width = _positive("road_width_m", road_width_m)
    height = _positive("mounting_height_m", mounting_height_m)
    lumens = _positive("luminaire_lumens", luminaire_lumens)
    target = _positive("target_avg_lux", target_avg_lux)
    proposed = _optional_positive("proposed_spacing_m",
                                  proposed_spacing_m)
    per_spacing = _whole("luminaires_per_spacing",
                         luminaires_per_spacing)
    utilization = _fraction("coefficient_of_utilization",
                            coefficient_of_utilization)
    maintenance = _fraction("maintenance_factor", maintenance_factor)
    length_km = _optional_positive("road_length_km", road_length_km)
    watt = _optional_positive("luminaire_watt", luminaire_watt)
    burning = _positive("burning_hours_per_night",
                        burning_hours_per_night)
    _require(burning <= 24, "burning_hours_per_night must be <= 24")
    nights = _positive("nights_per_year", nights_per_year)
    _require(nights <= 366, "nights_per_year must be <= 366")
    elec_price = _optional_nonnegative(
        "electricity_price_sar_per_kwh", electricity_price_sar_per_kwh)
    offset = (width / 2.0 if lateral_offset_m is None
              else _nonnegative("lateral_offset_m", lateral_offset_m))

    effective_lumens = lumens * utilization * maintenance * per_spacing
    max_spacing = effective_lumens / (target * width)
    spacing = proposed if proposed is not None else max_spacing
    avg_lux = effective_lumens / (spacing * width)
    uniformity = illuminance_uniformity_screen(
        spacing, height, lumens, lateral_offset_m=offset,
        maintenance_factor=maintenance)
    u0 = uniformity["uniformity_u0_min_over_avg"]
    spacing_height = spacing / height
    if spacing_height <= 3.5:
        spacing_band = "within_screen"
    elif spacing_height <= 4.5:
        spacing_band = "marginal"
    else:
        spacing_band = "wide_check_uniformity"
    flags = []
    if avg_lux < target:
        flags.append("average_below_target_at_proposed_spacing")
    if uniformity["uniformity_band"] != "within_screen":
        flags.append("uniformity_" + uniformity["uniformity_band"])
    if width / height > 1.5:
        flags.append("road_wide_relative_to_mounting_height")
    if spacing_band == "wide_check_uniformity":
        flags.append("spacing_wide_relative_to_mounting_height")

    result = {
        "road_width_m": width,
        "mounting_height_m": height,
        "luminaire_lumens": lumens,
        "target_avg_lux": target,
        "luminaires_per_spacing": per_spacing,
        "coefficient_of_utilization": utilization,
        "maintenance_factor": maintenance,
        "max_spacing_m_for_target_average": max_spacing,
        "spacing_m_assessed": spacing,
        "spacing_is_proposed": proposed is not None,
        "average_lux_at_spacing": avg_lux,
        "meets_target_average": avg_lux >= target,
        "spacing_to_height_ratio": spacing_height,
        "spacing_band": spacing_band,
        "width_to_height_ratio": width / height,
        "uniformity": uniformity,
        "estimated_minimum_lux": (avg_lux * u0 if u0 is not None
                                  else None),
        "flags": flags,
        "notes": ("Lumen-method average plus a point-model "
                  "uniformity ratio; CU and MF are stated "
                  "assumptions, not photometry."),
    }
    if watt is not None:
        result["luminaire_watt"] = watt
        result["efficacy_lm_per_w"] = lumens / watt
        result["power_density_w_per_m2"] = (
            per_spacing * watt / (spacing * width))
    if length_km is not None:
        count = _ceil_div(length_km * 1000.0, spacing) * per_spacing
        result["road_length_km"] = length_km
        result["luminaires_for_length"] = count
        result["luminaires_per_km"] = count / length_km
        if watt is not None:
            energy = count * watt / 1000.0 * burning * nights
            result["energy_kwh_per_year"] = energy
            result["energy_cost_sar_per_year"] = (
                energy * elec_price if elec_price is not None else None)
    return result


# -------------------------------------------------------- solar streetlight
def solar_streetlight_sizing(luminaire_watt, burning_hours_per_night,
                             peak_sun_hours,
                             average_power_fraction=1.0,
                             autonomy_nights=3.0,
                             panel_derate_factor=0.80,
                             system_efficiency=0.90,
                             max_depth_of_discharge=0.80,
                             battery_voltage_v=12.8,
                             proposed_panel_wp=None,
                             proposed_battery_wh=None):
    """Size a solar streetlight's panel and battery (screening).

    Night energy is ``watt * burning_hours * average_power_fraction``
    (the last term is where a dimming profile enters: a light at
    full power for half the night and half power for the rest has
    an average fraction of 0.75).  The panel must replace that
    energy in ``peak_sun_hours`` -- the caller's stated solar
    resource for the design month, not an annual average, because
    the light has to work in the worst month too -- after
    ``panel_derate_factor`` (default 0.80: cell temperature, dust
    and soiling, tilt and orientation, all stated) and
    ``system_efficiency`` (default 0.90: controller, battery
    round-trip and wiring).  So required panel size is
    ``night_Wh / (PSH * derate * efficiency)`` watts-peak.

    The battery must carry ``autonomy_nights`` nights with no sun
    starting from full, using at most ``max_depth_of_discharge``
    of its nameplate capacity (default 0.80, a lithium-style
    assumption; lead-acid designs often state 0.50, which roughly
    doubles the battery).  Nameplate watt-hours are
    ``night_Wh * autonomy / DoD``; amp-hours divide by the stated
    nominal ``battery_voltage_v``.  Recommendations are rounded up
    to the next 10 Wp / 10 Ah as a stated purchasing convention.

    If a proposed panel and/or battery is given, the screen checks
    it instead of just sizing: daily generation, surplus or
    deficit against the night load, usable capacity, the autonomy
    it actually buys, and the depth of discharge of one ordinary
    night.  What this does not model: charge-controller current
    limits, battery ageing and temperature capacity loss, panel
    shading, theft, and the pole's structure under a panel's wind
    load -- all real, none of them arithmetic.
    """
    watt = _positive("luminaire_watt", luminaire_watt)
    burning = _positive("burning_hours_per_night",
                        burning_hours_per_night)
    _require(burning <= 24, "burning_hours_per_night must be <= 24")
    sun_hours = _positive("peak_sun_hours", peak_sun_hours)
    _require(sun_hours <= 24, "peak_sun_hours must be <= 24")
    power_fraction = _fraction("average_power_fraction",
                               average_power_fraction)
    autonomy = _positive("autonomy_nights", autonomy_nights)
    derate = _fraction("panel_derate_factor", panel_derate_factor)
    efficiency = _fraction("system_efficiency", system_efficiency)
    depth = _fraction("max_depth_of_discharge", max_depth_of_discharge)
    voltage = _positive("battery_voltage_v", battery_voltage_v)
    panel = _optional_positive("proposed_panel_wp", proposed_panel_wp)
    battery = _optional_positive("proposed_battery_wh",
                                 proposed_battery_wh)

    night_wh = watt * burning * power_fraction
    required_panel = night_wh / (sun_hours * derate * efficiency)
    usable_needed = night_wh * autonomy
    nameplate_needed = usable_needed / depth
    result = {
        "luminaire_watt": watt,
        "burning_hours_per_night": burning,
        "average_power_fraction": power_fraction,
        "night_energy_wh": night_wh,
        "peak_sun_hours": sun_hours,
        "panel_derate_factor": derate,
        "system_efficiency": efficiency,
        "required_panel_wp": required_panel,
        "recommended_panel_wp_rounded_up_10": _round_up_to(
            required_panel, 10),
        "autonomy_nights_target": autonomy,
        "max_depth_of_discharge": depth,
        "usable_battery_wh_needed": usable_needed,
        "nameplate_battery_wh_needed": nameplate_needed,
        "battery_voltage_v": voltage,
        "nameplate_battery_ah_needed": nameplate_needed / voltage,
        "recommended_battery_ah_rounded_up_10": _round_up_to(
            nameplate_needed / voltage, 10),
        "notes": ("Design-month peak sun hours and the derate / "
                  "efficiency / DoD factors are stated assumptions; "
                  "battery ageing and shading are not modelled."),
    }
    if panel is not None:
        generation = panel * sun_hours * derate * efficiency
        result.update({
            "proposed_panel_wp": panel,
            "daily_generation_wh": generation,
            "daily_surplus_wh": generation - night_wh,
            "panel_meets_night_load": generation >= night_wh,
            "peak_sun_hours_needed_for_proposed_panel": (
                night_wh / (panel * derate * efficiency)),
        })
    if battery is not None:
        usable = battery * depth
        result.update({
            "proposed_battery_wh": battery,
            "proposed_battery_ah": battery / voltage,
            "usable_battery_wh": usable,
            "autonomy_nights_proposed": usable / night_wh,
            "battery_meets_autonomy_target": (
                usable / night_wh >= autonomy),
            "depth_of_discharge_one_night": night_wh / battery,
        })
    return result


# ------------------------------------------------------------------- glare
def veiling_luminance_cd_m2(intensity_cd, distance_m, angle_deg,
                            glare_constant=10.0):
    """Veiling luminance from one glare source (Stiles-Holladay).

    Disability glare adds a veil of light over the scene:
    ``Lv = k * E / theta^2`` cd/m2, where ``E`` is the illuminance
    at the eye in lux (here ``intensity / distance^2``, treating
    the eye as facing the source), ``theta`` is the angle in
    degrees between the line of sight and the source, and ``k``
    is a stated glare constant (default 10; it rises with observer
    age, which is the caller's assumption to state).  The relation
    is a screening fit, conventionally applied for theta between
    about 1 and 30 degrees; outside that range this function
    refuses rather than extrapolating a 1/theta^2 curve into
    nonsense.  Discomfort glare (the squint, not the lost
    contrast) is a different quantity and is not computed here.
    """
    intensity = _nonnegative("intensity_cd", intensity_cd)
    distance = _positive("distance_m", distance_m)
    angle = _finite("angle_deg", angle_deg)
    _require(1.0 <= angle <= 30.0,
             "angle_deg must be in [1, 30] for the stated "
             "Stiles-Holladay screen")
    constant = _positive("glare_constant", glare_constant)
    eye_lux = intensity / distance ** 2
    return constant * eye_lux / angle ** 2


def glare_screen(sources, adaptation_luminance_cd_m2,
                 glare_constant=10.0):
    """Disability-glare screen over several sources.

    ``sources`` is a non-empty list of dicts with ``intensity_cd``
    (toward the driver's eye -- the high-angle intensity a
    luminaire's photometry reports, not its total lumens),
    ``distance_m`` and ``angle_deg``.  Veiling luminances add, so
    a row of luminaires ahead of the driver is summed source by
    source.  The threshold increment proxy is the stated relation
    ``TI_pct = 65 * Lv / L^0.8`` with ``L`` the adaptation (road)
    luminance in cd/m2, conventionally applied for L between 0.05
    and 5; outside that range the value is still reported but
    flagged as outside its stated range.  Bands are this module's
    screening convention, not a standard: TI <= 10% ``low``, 10-20%
    ``moderate_check_shielding_and_aiming``, above 20%
    ``high_check_shielding_and_aiming``.  The usual fixes -- cutoff
    optics, lower tilt, shielding, moving the pole line -- act on
    the intensity toward the eye and the angle, which is why those
    are the inputs.
    """
    _require(isinstance(sources, (list, tuple)) and len(sources) > 0,
             "sources must be a non-empty list of dicts")
    adaptation = _positive("adaptation_luminance_cd_m2",
                           adaptation_luminance_cd_m2)
    constant = _positive("glare_constant", glare_constant)
    per_source = []
    for index, source in enumerate(sources):
        _require(isinstance(source, dict),
                 f"sources[{index}] must be a dict")
        _require(set(source) == {"intensity_cd", "distance_m",
                                 "angle_deg"},
                 f"sources[{index}] must have exactly intensity_cd, "
                 "distance_m and angle_deg")
        veiling = veiling_luminance_cd_m2(
            source["intensity_cd"], source["distance_m"],
            source["angle_deg"], glare_constant=constant)
        per_source.append({
            "intensity_cd": float(source["intensity_cd"]),
            "distance_m": float(source["distance_m"]),
            "angle_deg": float(source["angle_deg"]),
            "eye_illuminance_lux": (float(source["intensity_cd"])
                                    / float(source["distance_m"]) ** 2),
            "veiling_luminance_cd_m2": veiling,
        })
    total_veiling = sum(item["veiling_luminance_cd_m2"]
                        for item in per_source)
    threshold_increment = 65.0 * total_veiling / adaptation ** 0.8
    if threshold_increment <= 10.0:
        band = "low"
    elif threshold_increment <= 20.0:
        band = "moderate_check_shielding_and_aiming"
    else:
        band = "high_check_shielding_and_aiming"
    return {
        "source_count": len(per_source),
        "sources": per_source,
        "total_veiling_luminance_cd_m2": total_veiling,
        "adaptation_luminance_cd_m2": adaptation,
        "threshold_increment_pct": threshold_increment,
        "ti_formula_in_stated_range": 0.05 <= adaptation <= 5.0,
        "glare_band": band,
        "largest_source_share_of_veiling": (
            max(item["veiling_luminance_cd_m2"] for item in per_source)
            / total_veiling if total_veiling > 0 else None),
        "notes": ("Disability glare only; discomfort glare is not "
                  "computed. Bands are a stated screening "
                  "convention, not a standard."),
    }


# ---------------------------------------------------------- adaptive dimming
def _normalise_dimming_profile(profile):
    _require(isinstance(profile, (list, tuple)) and len(profile) > 0,
             "profile must be a non-empty list of "
             "(hours, power_fraction) pairs or dicts")
    normalised = []
    for index, entry in enumerate(profile):
        if isinstance(entry, dict):
            _require(set(entry) == {"hours", "power_fraction"},
                     f"profile[{index}] dict must have exactly hours "
                     "and power_fraction")
            hours_raw, fraction_raw = entry["hours"], entry[
                "power_fraction"]
        elif isinstance(entry, (list, tuple)) and len(entry) == 2:
            hours_raw, fraction_raw = entry
        else:
            raise ValueError(
                f"profile[{index}] must be a (hours, power_fraction) "
                "pair or a dict with those keys")
        hours = _positive(f"profile[{index}] hours", hours_raw)
        fraction = _fraction(f"profile[{index}] power_fraction",
                             fraction_raw, allow_zero=True)
        normalised.append({"hours": hours, "power_fraction": fraction})
    total_hours = sum(entry["hours"] for entry in normalised)
    _require(total_hours <= 24.0,
             "profile hours must sum to <= 24 per night")
    return normalised


def adaptive_dimming_saving(profile, luminaire_count=1,
                            luminaire_watt=100.0,
                            nights_per_year=365.0,
                            electricity_price_sar_per_kwh=None,
                            co2_kg_per_kwh=0.70,
                            controls_capex_sar_per_luminaire=None,
                            minimum_power_fraction_floor=0.30):
    """Energy saving from an adaptive-dimming profile (screening).

    ``profile`` is the night as explicit blocks -- a list of
    ``(hours, power_fraction)`` pairs (or dicts with those keys),
    e.g. ``[(5, 1.0), (5, 0.5), (2, 0.7)]`` for full power in the
    evening, half power in the small hours and 70% before dawn.
    The baseline is the same total hours at full power, so the
    saving is purely the dimming, not a shorter burning time
    smuggled in.  Power fraction is taken as electrical power, not
    light output (LED drivers are close enough for a screen; the
    caller's datasheet says otherwise if it does).

    Whether dimming to a given level is *allowed* -- the lighting
    class the road must hold at that hour's traffic, pedestrian
    presence, conflict areas that may not dim at all -- is a design
    and standards question this screen does not answer.  It does
    flag any block below ``minimum_power_fraction_floor`` (default
    0.30, a stated prompt to check, not a rule) and any block at
    zero, which is switching off, not dimming.  Money and CO2 use
    the caller's price and a stated ``co2_kg_per_kwh`` factor
    (default 0.70); controls payback divides the stated per-
    luminaire controls capex by the annual money saving and is
    ``None`` without both a price and a capex, or if the saving is
    not positive.
    """
    blocks = _normalise_dimming_profile(profile)
    count = _whole("luminaire_count", luminaire_count)
    watt = _positive("luminaire_watt", luminaire_watt)
    nights = _positive("nights_per_year", nights_per_year)
    _require(nights <= 366, "nights_per_year must be <= 366")
    elec_price = _optional_nonnegative(
        "electricity_price_sar_per_kwh", electricity_price_sar_per_kwh)
    co2_factor = _nonnegative("co2_kg_per_kwh", co2_kg_per_kwh)
    capex_each = _optional_nonnegative(
        "controls_capex_sar_per_luminaire",
        controls_capex_sar_per_luminaire)
    floor = _fraction("minimum_power_fraction_floor",
                      minimum_power_fraction_floor, allow_zero=True)

    total_hours = sum(block["hours"] for block in blocks)
    equivalent_full_hours = sum(block["hours"] * block["power_fraction"]
                                for block in blocks)
    average_fraction = equivalent_full_hours / total_hours
    baseline_kwh_night = count * watt / 1000.0 * total_hours
    dimmed_kwh_night = count * watt / 1000.0 * equivalent_full_hours
    saved_kwh_night = baseline_kwh_night - dimmed_kwh_night
    saved_kwh_year = saved_kwh_night * nights
    flags = []
    if any(block["power_fraction"] == 0 for block in blocks):
        flags.append("profile_switches_off_for_part_of_the_night")
    if any(0 < block["power_fraction"] < floor for block in blocks):
        flags.append("profile_dims_below_stated_floor_check_class")
    result = {
        "profile": blocks,
        "luminaire_count": count,
        "luminaire_watt": watt,
        "burning_hours_per_night": total_hours,
        "equivalent_full_power_hours_per_night": equivalent_full_hours,
        "average_power_fraction": average_fraction,
        "minimum_power_fraction_in_profile": min(
            block["power_fraction"] for block in blocks),
        "baseline_kwh_per_night": baseline_kwh_night,
        "dimmed_kwh_per_night": dimmed_kwh_night,
        "saved_kwh_per_night": saved_kwh_night,
        "saving_fraction": (saved_kwh_night / baseline_kwh_night
                            if baseline_kwh_night > 0 else None),
        "baseline_kwh_per_year": baseline_kwh_night * nights,
        "dimmed_kwh_per_year": dimmed_kwh_night * nights,
        "saved_kwh_per_year": saved_kwh_year,
        "co2_kg_saved_per_year": saved_kwh_year * co2_factor,
        "flags": flags,
        "notes": ("Baseline is the same hours at full power. "
                  "Whether a dimmed level holds the required "
                  "lighting class is a design question, not "
                  "answered here."),
    }
    if elec_price is not None:
        saving_sar = saved_kwh_year * elec_price
        result["electricity_price_sar_per_kwh"] = elec_price
        result["saved_sar_per_year"] = saving_sar
        if capex_each is not None:
            total_capex = capex_each * count
            result["controls_capex_sar_total"] = total_capex
            result["controls_simple_payback_years"] = (
                total_capex / saving_sar if saving_sar > 0 else None)
    return result


# ------------------------------------------------- pedestrian crossing light
_PLACEMENTS = ("approach_side", "far_side", "both", "none")


def pedestrian_crossing_lighting_screen(
        road_width_m, crossing_length_m, provided_avg_horizontal_lux,
        provided_vertical_lux, approach_speed_kmh,
        target_avg_horizontal_lux=30.0, target_vertical_lux=20.0,
        uniformity_u0=None, luminaire_placement="approach_side",
        traffic_directions=2, luminaire_lumens=None,
        coefficient_of_utilization=0.40, maintenance_factor=0.80,
        pedestrian_reflectance=0.20, road_reflectance=0.07,
        minimum_abs_contrast=0.50, detection_distance_m=None,
        reaction_time_sec=2.5, deceleration_m_per_sec2=3.4):
    """Lighting screen for one pedestrian crossing.

    A crossing is lit for the driver, not for the pedestrian's
    feet: what makes a person visible is vertical illuminance on
    the side facing approaching traffic, against the road behind
    them.  So alongside average horizontal lux against a stated
    target (default 30 lux) this screen checks provided vertical
    lux against its stated target (default 20 lux) -- both are
    screening assumptions to replace with the governing standard's
    values, not values asserted here -- and estimates contrast
    with a diffuse-reflection model, ``L = rho * E / pi``:
    pedestrian luminance from vertical lux and a stated clothing
    reflectance (default 0.20), road luminance from horizontal lux
    and a stated asphalt reflectance (default 0.07).  Contrast
    ``(L_ped - L_road) / L_road`` is positive when the pedestrian
    is brighter than the road (positive contrast, the usual aim)
    and negative when they are a dark silhouette; the check is on
    its magnitude against ``minimum_abs_contrast`` (default 0.50,
    stated), and the sign is reported because a silhouette that
    vanishes against a brighter background is a different failure
    from a dim pedestrian.

    Placement is checked, not just quantity: ``approach_side`` or
    ``both`` light the side of the pedestrian the driver sees;
    ``far_side`` alone back-lights them and ``none`` is no
    dedicated crossing light, and both fail the placement check
    however bright the crossing is.  With ``luminaire_lumens`` the
    lumen method over the crossing area (``road_width_m`` by
    ``crossing_length_m`` along the road) estimates a luminaire
    count, and the recommended count is at least one per traffic
    direction as a stated convention, because each approach needs
    its own lit face.  Stopping sight distance at the approach
    speed is ``v * reaction + v^2 / (2 * deceleration)`` with
    stated defaults (2.5 s, 3.4 m/s2); if ``detection_distance_m``
    -- how far away a driver can actually pick out a pedestrian
    here, from observation, not from this module -- is given, it
    must cover that distance.

    The verdict is ``meets_screen`` only when every check that was
    supplied passes, ``fails_screen`` when any fails, and
    ``incomplete_screen`` when nothing fails but uniformity or
    detection distance was not supplied.  It is a screen: signal
    or beacon provision, crossing siting, speeds actually driven,
    and the standard's own requirements all sit outside it.
    """
    width = _positive("road_width_m", road_width_m)
    length = _positive("crossing_length_m", crossing_length_m)
    horizontal = _nonnegative("provided_avg_horizontal_lux",
                              provided_avg_horizontal_lux)
    vertical = _nonnegative("provided_vertical_lux",
                            provided_vertical_lux)
    speed = _positive("approach_speed_kmh", approach_speed_kmh)
    target_horizontal = _positive("target_avg_horizontal_lux",
                                  target_avg_horizontal_lux)
    target_vertical = _positive("target_vertical_lux",
                                target_vertical_lux)
    uniformity = None
    if uniformity_u0 is not None:
        uniformity = _fraction("uniformity_u0", uniformity_u0,
                               allow_zero=True)
    _require(isinstance(luminaire_placement, str),
             "luminaire_placement must be a string")
    placement = luminaire_placement.strip().lower()
    _require(placement in _PLACEMENTS,
             "luminaire_placement must be one of "
             + ", ".join(_PLACEMENTS))
    directions = _whole("traffic_directions", traffic_directions)
    _require(directions <= 2, "traffic_directions must be 1 or 2")
    lumens = _optional_positive("luminaire_lumens", luminaire_lumens)
    utilization = _fraction("coefficient_of_utilization",
                            coefficient_of_utilization)
    maintenance = _fraction("maintenance_factor", maintenance_factor)
    ped_reflectance = _fraction("pedestrian_reflectance",
                                pedestrian_reflectance)
    road_reflectance_value = _fraction("road_reflectance",
                                       road_reflectance)
    min_contrast = _nonnegative("minimum_abs_contrast",
                                minimum_abs_contrast)
    detection = _optional_positive("detection_distance_m",
                                   detection_distance_m)
    reaction = _nonnegative("reaction_time_sec", reaction_time_sec)
    deceleration = _positive("deceleration_m_per_sec2",
                             deceleration_m_per_sec2)

    pedestrian_luminance = ped_reflectance * vertical / math.pi
    road_luminance = road_reflectance_value * horizontal / math.pi
    contrast = ((pedestrian_luminance - road_luminance) / road_luminance
                if road_luminance > 0 else None)
    speed_m_s = speed / 3.6
    reaction_distance = speed_m_s * reaction
    braking_distance = speed_m_s ** 2 / (2.0 * deceleration)
    stopping_distance = reaction_distance + braking_distance

    checks = {
        "horizontal_meets_target": horizontal >= target_horizontal,
        "vertical_meets_target": vertical >= target_vertical,
        "contrast_magnitude_meets_screen": (
            None if contrast is None
            else abs(contrast) >= min_contrast),
        "placement_lights_approach_face": placement in (
            "approach_side", "both"),
        "uniformity_within_screen": (
            None if uniformity is None else uniformity >= 0.40),
        "detection_covers_stopping_distance": (
            None if detection is None
            else detection >= stopping_distance),
    }
    if any(value is False for value in checks.values()):
        verdict = "fails_screen"
    elif any(value is None for value in checks.values()):
        verdict = "incomplete_screen"
    else:
        verdict = "meets_screen"

    result = {
        "road_width_m": width,
        "crossing_length_m": length,
        "crossing_area_m2": width * length,
        "provided_avg_horizontal_lux": horizontal,
        "target_avg_horizontal_lux": target_horizontal,
        "horizontal_to_target_ratio": horizontal / target_horizontal,
        "provided_vertical_lux": vertical,
        "target_vertical_lux": target_vertical,
        "vertical_to_target_ratio": vertical / target_vertical,
        "uniformity_u0": uniformity,
        "luminaire_placement": placement,
        "pedestrian_luminance_cd_m2": pedestrian_luminance,
        "road_luminance_cd_m2": road_luminance,
        "contrast_pedestrian_vs_road": contrast,
        "contrast_is_positive": (None if contrast is None
                                 else contrast > 0),
        "approach_speed_kmh": speed,
        "reaction_distance_m": reaction_distance,
        "braking_distance_m": braking_distance,
        "stopping_sight_distance_m": stopping_distance,
        "time_to_crossing_at_approach_speed_sec": (
            stopping_distance / speed_m_s),
        "detection_distance_m": detection,
        "checks": checks,
        "verdict": verdict,
        "notes": ("Targets, reflectances and the contrast floor are "
                  "stated screening assumptions, not a standard; "
                  "vertical lux on the approach face is the "
                  "quantity that makes a pedestrian visible."),
    }
    if lumens is not None:
        lumens_needed = (target_horizontal * width * length
                         / (utilization * maintenance))
        lumen_count = _ceil_div(lumens_needed, lumens)
        result.update({
            "luminaire_lumens": lumens,
            "lumens_needed_for_target_average": lumens_needed,
            "luminaires_by_lumen_method": lumen_count,
            "recommended_luminaires_minimum": max(lumen_count,
                                                 directions),
        })
    return result


# ------------------------------------------------------------ combined screen
def lighting_screen(road_length_km=2.0):
    """Join the screens for one illustrative arterial.

    Every default is an illustrative input, not a figure for any
    real Saudi road: spacing and uniformity for a 10.5 m road with
    10 m poles, a solar sizing for one 60 W luminaire under a
    stated dimming profile, glare from two luminaires ahead of a
    driver, adaptive dimming over the arterial's luminaire count,
    and a pedestrian crossing on the same road.  Sub-screens use
    their own stated default assumptions; call them directly to
    change those.
    """
    length_km = _positive("road_length_km", road_length_km)
    spacing = streetlight_spacing_screen(
        10.5, 10.0, 18000, 20.0, proposed_spacing_m=30.0,
        coefficient_of_utilization=0.45,
        road_length_km=length_km, luminaire_watt=120.0,
        electricity_price_sar_per_kwh=0.30)
    dimming = adaptive_dimming_saving(
        [(5, 1.0), (5, 0.5), (2, 0.7)],
        luminaire_count=spacing["luminaires_for_length"],
        luminaire_watt=120.0, electricity_price_sar_per_kwh=0.30,
        controls_capex_sar_per_luminaire=200.0)
    solar = solar_streetlight_sizing(
        60.0, 12.0, 5.0,
        average_power_fraction=dimming["average_power_fraction"],
        proposed_panel_wp=200.0, proposed_battery_wh=2500.0)
    glare = glare_screen(
        [{"intensity_cd": 5000, "distance_m": 50, "angle_deg": 10},
         {"intensity_cd": 5000, "distance_m": 80, "angle_deg": 15}],
        adaptation_luminance_cd_m2=1.0)
    crossing = pedestrian_crossing_lighting_screen(
        10.5, 6.0, 32.0, 22.0, 50.0, uniformity_u0=0.45,
        luminaire_placement="both", luminaire_lumens=18000,
        detection_distance_m=80.0)
    return {
        "road_length_km": length_km,
        "spacing": spacing,
        "solar_one_luminaire": solar,
        "glare": glare,
        "dimming": dimming,
        "crossing": crossing,
        "summary": {
            "spacing_m_assessed": spacing["spacing_m_assessed"],
            "average_lux_at_spacing": spacing[
                "average_lux_at_spacing"],
            "uniformity_u0": spacing["uniformity"][
                "uniformity_u0_min_over_avg"],
            "luminaires_for_length": spacing[
                "luminaires_for_length"],
            "solar_required_panel_wp": solar["required_panel_wp"],
            "solar_nameplate_battery_wh": solar[
                "nameplate_battery_wh_needed"],
            "glare_threshold_increment_pct": glare[
                "threshold_increment_pct"],
            "dimming_saving_fraction": dimming["saving_fraction"],
            "dimming_saved_kwh_per_year": dimming[
                "saved_kwh_per_year"],
            "crossing_verdict": crossing["verdict"],
        },
        "notes": ("Illustrative inputs throughout; sub-screens "
                  "carry their own stated assumptions."),
    }
