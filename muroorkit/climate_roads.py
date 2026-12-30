"""Climate stresses on roads and road users (Saudi/Gulf screening).

Preliminary, educational models only -- NOT pavement, drainage,
lighting/marking, or thermal-comfort design.  The Gulf combination of
intense sun, dust, rare but intense rain and flash flooding creates
failure modes that temperate-climate rules of thumb miss: asphalt hot
enough to rut under slow heavy axles, culverts and gutters overwhelmed
by a short storm on a normally dry catchment, road markings buried
under dust between cleanings, and bus passengers waiting in full sun.
This module screens those mechanisms with transparent formulas so
options can be ranked and the governing inputs identified; detailed
design still needs local climate records, materials testing, surveyed
drainage geometry, hydrology, and the governing standards.

Stated assumptions (calibrate every one locally):

* Pavement temperature is a steady surface energy-balance screen:
  absorbed solar ``(1 - albedo) * solar`` divided by a wind-dependent
  surface coefficient ``h = 25 + 8 * wind`` W/m2/K gives the surface
  excess over air temperature, decaying exponentially with depth
  (60 mm scale).  It ignores longwave exchange, thermal storage and
  time of day, so it ranks surfaces/conditions rather than predicting
  an embedded-sensor reading.
* Rutting risk multiplies a temperature factor (doubling per 10 degC
  above 60 degC pavement), a slow-speed loading-time factor and a
  weak (fourth-root) heavy-axle-pass factor.  It is a relative risk
  score, never a rut depth.
* Culvert capacity is Manning uniform flow in a circular barrel at a
  stated flow-depth ratio.  Inlet/outlet control, headwater, tailwater,
  debris dynamics and scour are NOT modelled -- a barrel that passes
  Manning can still flood at its inlet.  Blockage is a simple
  proportional derating.
* Gutter flow is the FHWA HEC-22 triangular-gutter equation (uniform
  cross slope, no curb depression or composite section).
* Marking retroreflectivity decays exponentially with cumulative dust
  deposition toward a floor share of its clean value.  Thresholds are
  user-supplied placeholders, not asserted Saudi/Gulf standards.
* Shade benefit converts solar load to a mean-radiant-temperature
  excess with a single stated coefficient and averages it with air
  temperature into an operative temperature.  Humidity, clothing,
  activity and acclimatisation are not modelled, so this is not a
  heat-health index (no WBGT/UTCI claim).
* Cool-pavement benefit is the same energy-balance screen run at two
  albedos, with an explicit ageing/soiling loss -- important where
  dust deposition quickly darkens a bright surface.  Reflected solar
  can raise pedestrian radiant load and glare; a cooler surface is
  not automatically a cooler street for people.

Pure standard library.
"""
import math

__all__ = [
    "GUTTER_KU_METRIC",
    "surface_heat_transfer_coefficient",
    "pavement_temperature",
    "rutting_risk",
    "rational_method_peak_flow",
    "circular_segment_geometry",
    "culvert_capacity",
    "gutter_flow",
    "gutter_spread_for_flow",
    "retroreflectivity_after_dust",
    "days_to_retroreflectivity_threshold",
    "retroreflectivity_after_cleaning",
    "marking_dust_assessment",
    "shade_benefit",
    "cool_pavement_screen",
    "required_albedo_for_temperature_reduction",
]

#: Metric constant in the HEC-22 triangular-gutter equation.
GUTTER_KU_METRIC = 0.376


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


def _count(name, value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1")
    return value


# ---------------------------------------------------- pavement temperature

def surface_heat_transfer_coefficient(wind_speed_m_s=2.0):
    """Surface coefficient ``h = 25 + 8 * wind`` W/m2/K (screening).

    The intercept bundles natural convection and linearised longwave
    exchange; the wind term is forced convection.  At the default
    2 m/s, ``h = 41`` W/m2/K, so 900 W/m2 on dark asphalt
    (albedo 0.12) gives a surface excess of about 19 degC -- the
    familiar Gulf result of a ~70 degC surface on a 50 degC afternoon.
    Calibrate against surface sensors for any real surface/wind regime.
    """
    wind_speed_m_s = _nonnegative("wind_speed_m_s", wind_speed_m_s)
    return 25.0 + 8.0 * wind_speed_m_s


def pavement_temperature(air_temp_c, solar_irradiance_w_m2=900.0,
                         albedo=0.12, wind_speed_m_s=2.0, depth_mm=20.0):
    """Pavement surface and at-depth temperature from air temp and sun.

    Screening energy balance: absorbed solar ``(1 - albedo) * solar``
    is shed through :func:`surface_heat_transfer_coefficient`, so the
    surface excess over air temperature is
    ``(1 - albedo) * solar / h``.  The excess decays exponentially
    with depth (60 mm scale), representing the near-surface gradient
    at peak heating; ``depth_mm=0`` returns the surface temperature.
    Night (solar 0) returns air temperature -- radiative cooling below
    air temperature is not modelled.  Defaults are a clear Gulf
    midday on aged dark asphalt; state your own solar/albedo/wind.
    """
    air_temp_c = _finite("air_temp_c", air_temp_c)
    solar_irradiance_w_m2 = _nonnegative(
        "solar_irradiance_w_m2", solar_irradiance_w_m2)
    albedo = _share("albedo", albedo)
    depth_mm = _nonnegative("depth_mm", depth_mm)
    h = surface_heat_transfer_coefficient(wind_speed_m_s)
    absorbed = (1.0 - albedo) * solar_irradiance_w_m2
    surface_excess = absorbed / h
    depth_excess = surface_excess * math.exp(-depth_mm / 60.0)
    return {
        "air_temp_c": air_temp_c,
        "absorbed_solar_w_m2": round(absorbed, 3),
        "heat_transfer_coefficient_w_m2_k": round(h, 3),
        "surface_excess_c": round(surface_excess, 3),
        "surface_temp_c": round(air_temp_c + surface_excess, 3),
        "temp_at_depth_c": round(air_temp_c + depth_excess, 3),
        "depth_mm": depth_mm,
    }


def rutting_risk(pavement_temp_c, binder_pg_high_c=70.0, speed_kmh=50.0,
                 heavy_axle_passes_per_day=1000.0,
                 reference_temp_c=60.0, doubling_interval_c=10.0):
    """Relative asphalt rutting risk at a stated pavement temperature.

    Multiplicative screen, normalised to 1.0 at 60 degC pavement,
    50 km/h and 1,000 heavy-axle passes/day:

    * temperature: ``2 ** ((T - reference) / doubling_interval)`` --
      binder stiffness falls steeply with temperature, so each extra
      10 degC doubles the screen's rutting rate;
    * speed: ``sqrt(50 / speed)`` capped at 3 -- slow or standing
      heavy axles (intersections, port gates, climbing lanes, bus
      stops) load hot asphalt far longer per pass;
    * loading: ``(passes / 1000) ** 0.25`` -- rutting accumulates
      sub-linearly with repetitions once densification is done, hence
      the weak fourth-root sensitivity.

    ``binder_pg_high_c`` (default PG 70, a hot-climate assumption, not
    a specification) gives ``pg_margin_c``: negative means the
    pavement is hotter than the binder grade.  Bands on the score:
    < 1 low, < 2 moderate, < 4 high, otherwise severe.  Feed it
    :func:`pavement_temperature`'s at-depth temperature.  This ranks
    where/when rutting governs; it does not predict rut depth, which
    needs mix/binder testing and layer structure.
    """
    pavement_temp_c = _finite("pavement_temp_c", pavement_temp_c)
    binder_pg_high_c = _finite("binder_pg_high_c", binder_pg_high_c)
    speed_kmh = _positive("speed_kmh", speed_kmh)
    heavy_axle_passes_per_day = _nonnegative(
        "heavy_axle_passes_per_day", heavy_axle_passes_per_day)
    reference_temp_c = _finite("reference_temp_c", reference_temp_c)
    doubling_interval_c = _positive(
        "doubling_interval_c", doubling_interval_c)
    temperature_factor = 2.0 ** (
        (pavement_temp_c - reference_temp_c) / doubling_interval_c)
    speed_factor = min(3.0, math.sqrt(50.0 / speed_kmh))
    loading_factor = (heavy_axle_passes_per_day / 1000.0) ** 0.25
    score = temperature_factor * speed_factor * loading_factor
    if score < 1.0:
        band = "low"
    elif score < 2.0:
        band = "moderate"
    elif score < 4.0:
        band = "high"
    else:
        band = "severe"
    return {
        "pavement_temp_c": pavement_temp_c,
        "pg_margin_c": round(binder_pg_high_c - pavement_temp_c, 3),
        "exceeds_binder_pg": pavement_temp_c > binder_pg_high_c,
        "temperature_factor": round(temperature_factor, 4),
        "speed_factor": round(speed_factor, 4),
        "loading_factor": round(loading_factor, 4),
        "rutting_risk_score": round(score, 4),
        "band": band,
    }


# ------------------------------------------------- flash flood / culverts

def rational_method_peak_flow(runoff_coefficient,
                              rainfall_intensity_mm_h,
                              catchment_area_ha):
    """Rational-method peak flow ``Q = C * i * A / 360`` m3/s.

    ``runoff_coefficient`` C is the share of rainfall becoming runoff
    (near 1 for sealed/rocky surfaces, lower for sand -- but desert
    catchments with crusted or rocky surfaces and intense short storms
    can run off far more than annual-average intuition suggests);
    ``rainfall_intensity_mm_h`` is the intensity for a storm duration
    equal to the catchment time of concentration, from local IDF data;
    ``catchment_area_ha`` is in hectares.  The 360 is pure unit
    conversion (1 mm/h over 1 ha = 1/360 m3/s).  Screening hydrology
    for small catchments only: no routing, storage, infiltration
    dynamics or hydrograph shape.
    """
    runoff_coefficient = _share("runoff_coefficient", runoff_coefficient)
    rainfall_intensity_mm_h = _nonnegative(
        "rainfall_intensity_mm_h", rainfall_intensity_mm_h)
    catchment_area_ha = _nonnegative("catchment_area_ha", catchment_area_ha)
    return (runoff_coefficient * rainfall_intensity_mm_h
            * catchment_area_ha / 360.0)


def circular_segment_geometry(diameter_m, flow_depth_ratio=1.0):
    """Flow area, wetted perimeter and hydraulic radius of a part-full
    circular barrel at ``flow_depth_ratio`` = depth/diameter in [0, 1].

    Exact circular-segment geometry: with central angle
    ``theta = 2 * acos(1 - 2 * ratio)``, area is
    ``D^2 / 8 * (theta - sin(theta))`` and wetted perimeter
    ``D * theta / 2``.  Full flow gives area ``pi D^2 / 4`` and
    hydraulic radius ``D / 4``; half-full gives half the area but the
    same hydraulic radius ``D / 4`` (hence half the full-flow Manning
    discharge).  Ratio 0 is a dry barrel (all zeros).
    """
    diameter_m = _positive("diameter_m", diameter_m)
    flow_depth_ratio = _share("flow_depth_ratio", flow_depth_ratio)
    if flow_depth_ratio == 0.0:
        return {"flow_depth_m": 0.0, "flow_area_m2": 0.0,
                "wetted_perimeter_m": 0.0, "hydraulic_radius_m": 0.0}
    theta = 2.0 * math.acos(1.0 - 2.0 * flow_depth_ratio)
    area = diameter_m ** 2 / 8.0 * (theta - math.sin(theta))
    perimeter = diameter_m * theta / 2.0
    return {
        "flow_depth_m": round(flow_depth_ratio * diameter_m, 4),
        "flow_area_m2": round(area, 4),
        "wetted_perimeter_m": round(perimeter, 4),
        "hydraulic_radius_m": round(area / perimeter, 4),
    }


def culvert_capacity(diameter_m, slope, manning_n=0.013,
                     flow_depth_ratio=1.0, barrels=1, blockage_share=0.0,
                     design_flow_m3_s=None):
    """Manning uniform-flow capacity of a circular culvert barrel(s).

    ``Q = (1/n) * A * R**(2/3) * sqrt(slope)`` per barrel, with A and
    R from :func:`circular_segment_geometry` at ``flow_depth_ratio``
    (default full).  Note Manning discharge peaks near 94% depth at
    about 8% above full-flow Q -- designing to that peak leaves no
    freeboard, so the default is full flow and part-full ratios are
    for checking a stated depth.  ``slope`` is m/m (barrel gradient,
    assumed equal to the energy slope: uniform flow), ``manning_n``
    roughness (0.013 smooth concrete screening default; corrugated
    metal and debris/sediment are far rougher), ``barrels`` identical
    parallel barrels, and ``blockage_share`` a proportional derating
    for sediment/debris -- in wadi crossings, partial blockage at the
    moment the flash flood arrives is the norm to screen for, not an
    edge case.  With ``design_flow_m3_s`` (e.g. from
    :func:`rational_method_peak_flow`) the result adds utilisation,
    margin and an ``adequate`` flag.  Inlet/outlet control and
    headwater are NOT checked: capacity here is necessary, not
    sufficient, for the crossing not to flood.
    """
    diameter_m = _positive("diameter_m", diameter_m)
    slope = _nonnegative("slope", slope)
    manning_n = _positive("manning_n", manning_n)
    barrels = _count("barrels", barrels)
    blockage_share = _share("blockage_share", blockage_share)
    geometry = circular_segment_geometry(diameter_m, flow_depth_ratio)
    area = geometry["flow_area_m2"]
    radius = geometry["hydraulic_radius_m"]
    per_barrel = (area * radius ** (2.0 / 3.0) * math.sqrt(slope)
                  / manning_n) if area > 0 else 0.0
    effective_area = area * (1.0 - blockage_share) * barrels
    capacity = per_barrel * barrels * (1.0 - blockage_share)
    result = {
        "diameter_m": diameter_m,
        "barrels": barrels,
        "flow_depth_m": geometry["flow_depth_m"],
        "flow_area_per_barrel_m2": area,
        "hydraulic_radius_m": radius,
        "capacity_m3_s": round(capacity, 6),
        "capacity_per_barrel_m3_s": round(
            per_barrel * (1.0 - blockage_share), 4),
        "velocity_m_s": round(capacity / effective_area, 4)
        if effective_area > 0 else 0.0,
    }
    if design_flow_m3_s is not None:
        design_flow_m3_s = _nonnegative(
            "design_flow_m3_s", design_flow_m3_s)
        result["design_flow_m3_s"] = design_flow_m3_s
        result["utilisation"] = (
            round(design_flow_m3_s / capacity, 6) if capacity > 0
            else (math.inf if design_flow_m3_s > 0 else 0.0))
        result["margin_m3_s"] = round(capacity - design_flow_m3_s, 4)
        result["adequate"] = capacity >= design_flow_m3_s
    return result


# --------------------------------------------------------- gutter drainage

def gutter_flow(cross_slope, longitudinal_slope, spread_m,
                manning_n=0.016, design_flow_m3_s=None):
    """Triangular-gutter flow at a stated spread (HEC-22, metric).

    ``Q = (0.376 / n) * Sx**(5/3) * SL**(1/2) * T**(8/3)`` where
    ``cross_slope`` Sx and ``longitudinal_slope`` SL are m/m and
    ``spread_m`` T is how far water spreads from the curb into the
    carriageway.  Depth at the curb is ``Sx * T`` and flow area
    ``0.5 * Sx * T^2``.  The design question is usually the inverse
    -- what spread a design flow needs
    (:func:`gutter_spread_for_flow`) and whether that spread stays
    out of the travelled lane / pedestrian crossing -- so pass
    ``design_flow_m3_s`` to also get utilisation against this spread.
    Uniform cross slope assumed: no curb depression, composite
    section, inlet interception or bypass is modelled.  Flat
    longitudinal grades pond: at SL = 0 capacity is zero at any
    spread, which is the screen's way of flagging a sag that needs
    inlets/flanking drainage, especially where a rare storm arrives
    on dust-sealed surfaces with near-total runoff.
    """
    cross_slope = _nonnegative("cross_slope", cross_slope)
    longitudinal_slope = _nonnegative(
        "longitudinal_slope", longitudinal_slope)
    spread_m = _nonnegative("spread_m", spread_m)
    manning_n = _positive("manning_n", manning_n)
    capacity = (GUTTER_KU_METRIC / manning_n
                * cross_slope ** (5.0 / 3.0)
                * math.sqrt(longitudinal_slope)
                * spread_m ** (8.0 / 3.0))
    area = 0.5 * cross_slope * spread_m ** 2
    result = {
        "spread_m": spread_m,
        "depth_at_curb_m": round(cross_slope * spread_m, 4),
        "flow_area_m2": round(area, 4),
        "capacity_m3_s": round(capacity, 6),
        "velocity_m_s": round(capacity / area, 4) if area > 0 else 0.0,
    }
    if design_flow_m3_s is not None:
        design_flow_m3_s = _nonnegative(
            "design_flow_m3_s", design_flow_m3_s)
        result["design_flow_m3_s"] = design_flow_m3_s
        result["utilisation"] = (
            round(design_flow_m3_s / capacity, 6) if capacity > 0
            else (math.inf if design_flow_m3_s > 0 else 0.0))
        result["adequate"] = capacity >= design_flow_m3_s
        if cross_slope > 0 and longitudinal_slope > 0:
            result["required_spread_m"] = round(gutter_spread_for_flow(
                design_flow_m3_s, cross_slope, longitudinal_slope,
                manning_n=manning_n), 4)
    return result


def gutter_spread_for_flow(flow_m3_s, cross_slope, longitudinal_slope,
                           manning_n=0.016):
    """Spread (m) a triangular gutter needs to carry ``flow_m3_s``.

    Exact inverse of :func:`gutter_flow`:
    ``T = [Q * n / (0.376 * Sx**(5/3) * sqrt(SL))] ** (3/8)``.
    Spread is very sensitive to cross slope (flattening Sx from 0.04
    to 0.02 widens spread by about 47% at the same flow) and weakly
    sensitive to longitudinal slope -- which is why flat, wide Gulf
    arterials flood across lanes in short intense storms even where
    the pipe network downstream is adequate.  Zero flow needs zero
    spread; either slope must be positive for any flow to drain.
    """
    flow_m3_s = _nonnegative("flow_m3_s", flow_m3_s)
    cross_slope = _positive("cross_slope", cross_slope)
    longitudinal_slope = _positive("longitudinal_slope", longitudinal_slope)
    manning_n = _positive("manning_n", manning_n)
    if flow_m3_s == 0:
        return 0.0
    return (flow_m3_s * manning_n
            / (GUTTER_KU_METRIC * cross_slope ** (5.0 / 3.0)
               * math.sqrt(longitudinal_slope))) ** (3.0 / 8.0)


# ------------------------------------------- dust on markings / retroreflectivity

def retroreflectivity_after_dust(initial_mcd_m2_lx, days,
                                 dust_deposition_g_m2_day=0.5,
                                 sensitivity_per_g_m2=0.015,
                                 floor_share=0.15):
    """Marking retroreflectivity after dust deposition, mcd/m2/lx.

    Model: cumulative dust ``D = deposition_rate * days`` (g/m2)
    drives retroreflectivity from its clean value toward a floor of
    ``floor_share`` of clean, exponentially:
    ``R = R_floor + (R0 - R_floor) * exp(-sensitivity * D)``.
    Defaults (0.5 g/m2/day, sensitivity 0.015 per g/m2) lose about
    20% of the recoverable retroreflectivity in a month -- a
    screening placeholder for a dusty roadside, not a measurement:
    deposition near unpaved shoulders, construction or shamal-season
    exposure can be far higher, and traffic/wind also remove dust.
    Bead loss and binder ageing are separate, slower mechanisms not
    included, so treat ``initial`` as the current clean-condition
    value of the marking as installed/aged.
    """
    initial_mcd_m2_lx = _positive("initial_mcd_m2_lx", initial_mcd_m2_lx)
    days = _nonnegative("days", days)
    dust_deposition_g_m2_day = _nonnegative(
        "dust_deposition_g_m2_day", dust_deposition_g_m2_day)
    sensitivity_per_g_m2 = _nonnegative(
        "sensitivity_per_g_m2", sensitivity_per_g_m2)
    floor_share = _share("floor_share", floor_share)
    floor = floor_share * initial_mcd_m2_lx
    cumulative_dust = dust_deposition_g_m2_day * days
    return floor + (initial_mcd_m2_lx - floor) * math.exp(
        -sensitivity_per_g_m2 * cumulative_dust)


def days_to_retroreflectivity_threshold(
        initial_mcd_m2_lx, threshold_mcd_m2_lx,
        dust_deposition_g_m2_day=0.5, sensitivity_per_g_m2=0.015,
        floor_share=0.15):
    """Days of dust deposition until retroreflectivity hits a threshold.

    Exact inverse of :func:`retroreflectivity_after_dust`.  Returns
    0.0 if the clean marking is already at/below the threshold, and
    ``math.inf`` if the threshold is at/below the dust floor or no
    dust accumulates (zero deposition/sensitivity) -- i.e. dust alone
    never takes it there, though ageing still might.  The threshold
    is user-supplied: this module asserts no retroreflectivity
    standard, so pass the value your authority/specification uses for
    the marking colour and road class.  The result is the maximum
    cleaning interval the dust screen supports.
    """
    initial_mcd_m2_lx = _positive("initial_mcd_m2_lx", initial_mcd_m2_lx)
    threshold_mcd_m2_lx = _nonnegative(
        "threshold_mcd_m2_lx", threshold_mcd_m2_lx)
    dust_deposition_g_m2_day = _nonnegative(
        "dust_deposition_g_m2_day", dust_deposition_g_m2_day)
    sensitivity_per_g_m2 = _nonnegative(
        "sensitivity_per_g_m2", sensitivity_per_g_m2)
    floor_share = _share("floor_share", floor_share)
    if threshold_mcd_m2_lx >= initial_mcd_m2_lx:
        return 0.0
    floor = floor_share * initial_mcd_m2_lx
    decay_rate = sensitivity_per_g_m2 * dust_deposition_g_m2_day
    if threshold_mcd_m2_lx <= floor or decay_rate == 0:
        return math.inf
    return (-math.log((threshold_mcd_m2_lx - floor)
                      / (initial_mcd_m2_lx - floor)) / decay_rate)


def retroreflectivity_after_cleaning(current_mcd_m2_lx,
                                     initial_mcd_m2_lx,
                                     cleaning_effectiveness=0.9):
    """Retroreflectivity after cleaning: recover a share of the loss.

    ``R_cleaned = R_current + effectiveness * (R_initial - R_current)``.
    Effectiveness 1 restores the clean value; 0 does nothing.  Real
    sweeping/washing rarely reaches 1 where dust is ground into the
    marking, and cannot recover bead loss -- which is why
    ``initial`` should be the marking's current clean-condition value,
    not its as-installed value years ago.
    """
    current_mcd_m2_lx = _nonnegative(
        "current_mcd_m2_lx", current_mcd_m2_lx)
    initial_mcd_m2_lx = _positive("initial_mcd_m2_lx", initial_mcd_m2_lx)
    cleaning_effectiveness = _share(
        "cleaning_effectiveness", cleaning_effectiveness)
    if current_mcd_m2_lx > initial_mcd_m2_lx:
        raise ValueError(
            "current_mcd_m2_lx cannot exceed initial_mcd_m2_lx")
    return current_mcd_m2_lx + cleaning_effectiveness * (
        initial_mcd_m2_lx - current_mcd_m2_lx)


def marking_dust_assessment(initial_mcd_m2_lx, days_since_cleaning,
                            threshold_mcd_m2_lx=100.0,
                            dust_deposition_g_m2_day=0.5,
                            sensitivity_per_g_m2=0.015,
                            floor_share=0.15,
                            cleaning_effectiveness=0.9):
    """Dust/marking summary: current value, status and cleaning clock.

    Combines :func:`retroreflectivity_after_dust`,
    :func:`days_to_retroreflectivity_threshold` and
    :func:`retroreflectivity_after_cleaning`.  ``threshold`` defaults
    to 100 mcd/m2/lx as an explicit placeholder -- pass your
    authority's value.  ``recommended_cleaning_interval_days`` is the
    dust-supported interval from clean to threshold (``inf`` if dust
    alone never reaches it); ``days_until_threshold`` counts down
    from today and is 0 once below threshold, when ``status`` is
    ``below_threshold`` and cleaning (or remarking, if cleaning no
    longer recovers enough) is due.
    """
    days_since_cleaning = _nonnegative(
        "days_since_cleaning", days_since_cleaning)
    current = retroreflectivity_after_dust(
        initial_mcd_m2_lx, days_since_cleaning,
        dust_deposition_g_m2_day=dust_deposition_g_m2_day,
        sensitivity_per_g_m2=sensitivity_per_g_m2,
        floor_share=floor_share)
    interval = days_to_retroreflectivity_threshold(
        initial_mcd_m2_lx, threshold_mcd_m2_lx,
        dust_deposition_g_m2_day=dust_deposition_g_m2_day,
        sensitivity_per_g_m2=sensitivity_per_g_m2,
        floor_share=floor_share)
    cleaned = retroreflectivity_after_cleaning(
        current, initial_mcd_m2_lx,
        cleaning_effectiveness=cleaning_effectiveness)
    if math.isinf(interval):
        days_until = math.inf
    else:
        days_until = max(0.0, interval - days_since_cleaning)
    return {
        "initial_mcd_m2_lx": float(initial_mcd_m2_lx),
        "current_mcd_m2_lx": round(current, 3),
        "retained_share": round(current / float(initial_mcd_m2_lx), 4),
        "cumulative_dust_g_m2": round(
            _nonnegative("dust_deposition_g_m2_day",
                         dust_deposition_g_m2_day)
            * days_since_cleaning, 3),
        "threshold_mcd_m2_lx": float(threshold_mcd_m2_lx),
        "status": "below_threshold"
        if current < float(threshold_mcd_m2_lx) else "above_threshold",
        "recommended_cleaning_interval_days": (
            round(interval, 3) if math.isfinite(interval) else math.inf),
        "days_until_threshold": (
            round(days_until, 3) if math.isfinite(days_until)
            else math.inf),
        "after_cleaning_mcd_m2_lx": round(cleaned, 3),
    }


# ------------------------------------------------------ shade at bus stops

def shade_benefit(air_temp_c, solar_irradiance_w_m2=900.0,
                  shade_coverage_share=1.0, shade_transmissivity=0.15,
                  waiting_minutes=10.0, passengers_per_day=100.0,
                  exposure_threshold_c=35.0,
                  mrt_solar_coefficient=0.025):
    """Thermal benefit of a shade structure at a bus stop (screen).

    Model: solar load adds a mean-radiant-temperature (MRT) excess of
    ``mrt_solar_coefficient * effective_solar`` (default 0.025 degC
    per W/m2, so 900 W/m2 in full sun adds 22.5 degC of MRT), and
    operative temperature is the average of air and MRT.  Shade cuts
    effective solar to
    ``solar * ((1 - coverage) + coverage * transmissivity)`` --
    coverage is the share of the waiting area/time actually shaded
    (a structure that shades the bench at noon but not at 16:00 has
    coverage well below 1 over the day), transmissivity the share of
    solar passing the shade material.  Exposure is degree-minutes of
    operative temperature above ``exposure_threshold_c`` (default
    35 degC placeholder) per waiting passenger, and avoided exposure
    scales it by ``passengers_per_day``.  Bands on operative
    temperature reduction: < 1 negligible, < 3 modest, < 6
    substantial, otherwise large.  Humidity, wind, clothing, activity
    and acclimatisation are excluded: this ranks shade designs and
    sites, it is not a heat-health (WBGT/UTCI) assessment, and air
    temperature itself is unchanged by shade in this screen.
    """
    air_temp_c = _finite("air_temp_c", air_temp_c)
    solar_irradiance_w_m2 = _nonnegative(
        "solar_irradiance_w_m2", solar_irradiance_w_m2)
    shade_coverage_share = _share(
        "shade_coverage_share", shade_coverage_share)
    shade_transmissivity = _share(
        "shade_transmissivity", shade_transmissivity)
    waiting_minutes = _nonnegative("waiting_minutes", waiting_minutes)
    passengers_per_day = _nonnegative(
        "passengers_per_day", passengers_per_day)
    exposure_threshold_c = _finite(
        "exposure_threshold_c", exposure_threshold_c)
    mrt_solar_coefficient = _nonnegative(
        "mrt_solar_coefficient", mrt_solar_coefficient)
    effective_solar = solar_irradiance_w_m2 * (
        (1.0 - shade_coverage_share)
        + shade_coverage_share * shade_transmissivity)
    unshaded_mrt = air_temp_c + mrt_solar_coefficient * solar_irradiance_w_m2
    shaded_mrt = air_temp_c + mrt_solar_coefficient * effective_solar
    unshaded_operative = 0.5 * (air_temp_c + unshaded_mrt)
    shaded_operative = 0.5 * (air_temp_c + shaded_mrt)
    reduction = unshaded_operative - shaded_operative
    if reduction < 1.0:
        band = "negligible"
    elif reduction < 3.0:
        band = "modest"
    elif reduction < 6.0:
        band = "substantial"
    else:
        band = "large"
    unshaded_exposure = (max(0.0, unshaded_operative
                             - exposure_threshold_c) * waiting_minutes)
    shaded_exposure = (max(0.0, shaded_operative - exposure_threshold_c)
                       * waiting_minutes)
    avoided_per_passenger = unshaded_exposure - shaded_exposure
    return {
        "air_temp_c": air_temp_c,
        "effective_solar_w_m2": round(effective_solar, 3),
        "unshaded_mrt_c": round(unshaded_mrt, 3),
        "shaded_mrt_c": round(shaded_mrt, 3),
        "unshaded_operative_temp_c": round(unshaded_operative, 3),
        "shaded_operative_temp_c": round(shaded_operative, 3),
        "operative_temp_reduction_c": round(reduction, 3),
        "band": band,
        "unshaded_exposure_degree_minutes": round(unshaded_exposure, 3),
        "shaded_exposure_degree_minutes": round(shaded_exposure, 3),
        "avoided_degree_minutes_per_passenger": round(
            avoided_per_passenger, 3),
        "avoided_passenger_degree_minutes_per_day": round(
            avoided_per_passenger * passengers_per_day, 3),
    }


# ---------------------------------------------------------- cool pavement

def cool_pavement_screen(air_temp_c, solar_irradiance_w_m2=900.0,
                         baseline_albedo=0.12, cool_albedo=0.35,
                         wind_speed_m_s=2.0, albedo_aging_loss=0.05,
                         area_m2=None):
    """Surface-temperature reduction from a higher-albedo pavement.

    Runs :func:`pavement_temperature` at the baseline and cool
    albedos; the reduction is exactly
    ``(cool_albedo - baseline_albedo) * solar / h``, so it scales
    with sun and vanishes at night or under cloud -- a midday peak
    benefit, not a daily average.  ``albedo_aging_loss`` (default
    0.05) is subtracted from the cool albedo for an aged/soiled
    scenario, because dust deposition and tyre wear darken bright
    surfaces quickly in Gulf conditions; design to the aged value,
    not the laboratory value.  With ``area_m2``, also reports the
    extra reflected solar power over the treated area.  Bands on the
    (new-surface) reduction: < 1 negligible, < 3 modest, < 6
    substantial, otherwise large.  Caution carried in the result:
    reflected solar raises radiant load and glare for pedestrians and
    drivers, so pair cool pavement with shade where people wait or
    walk, and check binder/aggregate durability and skid resistance
    separately -- none of that is in this screen.
    """
    baseline_albedo = _share("baseline_albedo", baseline_albedo)
    cool_albedo = _share("cool_albedo", cool_albedo)
    albedo_aging_loss = _share("albedo_aging_loss", albedo_aging_loss)
    aged_albedo = max(0.0, cool_albedo - albedo_aging_loss)
    baseline = pavement_temperature(
        air_temp_c, solar_irradiance_w_m2=solar_irradiance_w_m2,
        albedo=baseline_albedo, wind_speed_m_s=wind_speed_m_s,
        depth_mm=0.0)
    cool = pavement_temperature(
        air_temp_c, solar_irradiance_w_m2=solar_irradiance_w_m2,
        albedo=cool_albedo, wind_speed_m_s=wind_speed_m_s, depth_mm=0.0)
    aged = pavement_temperature(
        air_temp_c, solar_irradiance_w_m2=solar_irradiance_w_m2,
        albedo=aged_albedo, wind_speed_m_s=wind_speed_m_s, depth_mm=0.0)
    reduction = baseline["surface_temp_c"] - cool["surface_temp_c"]
    aged_reduction = baseline["surface_temp_c"] - aged["surface_temp_c"]
    if reduction < 1.0:
        band = "negligible"
    elif reduction < 3.0:
        band = "modest"
    elif reduction < 6.0:
        band = "substantial"
    else:
        band = "large"
    extra_reflected = ((cool_albedo - baseline_albedo)
                       * _nonnegative("solar_irradiance_w_m2",
                                      solar_irradiance_w_m2))
    result = {
        "baseline_albedo": baseline_albedo,
        "cool_albedo": cool_albedo,
        "aged_albedo": round(aged_albedo, 4),
        "baseline_surface_temp_c": baseline["surface_temp_c"],
        "cool_surface_temp_c": cool["surface_temp_c"],
        "aged_surface_temp_c": aged["surface_temp_c"],
        "temperature_reduction_c": round(reduction, 3),
        "aged_temperature_reduction_c": round(aged_reduction, 3),
        "band": band,
        "extra_reflected_solar_w_m2": round(extra_reflected, 3),
        "caution": "reflected solar can raise pedestrian radiant load "
                   "and glare; design to the aged albedo",
    }
    if area_m2 is not None:
        area_m2 = _nonnegative("area_m2", area_m2)
        result["extra_reflected_power_kw"] = round(
            extra_reflected * area_m2 / 1000.0, 3)
    return result


def required_albedo_for_temperature_reduction(
        target_reduction_c, solar_irradiance_w_m2=900.0,
        baseline_albedo=0.12, wind_speed_m_s=2.0):
    """Albedo needed for a target surface-temperature reduction.

    Inverse of :func:`cool_pavement_screen`:
    ``required = baseline + target * h / solar``.  ``feasible`` is
    False when the required albedo exceeds 1 (a perfect reflector
    still cannot deliver the target at that solar/wind) or when
    there is no sun to reflect (required albedo ``inf`` for any
    positive target).  A zero target needs only the baseline albedo.
    Compare the required value with *aged* achievable albedos, not
    new-material values, before promising the reduction.
    """
    target_reduction_c = _nonnegative(
        "target_reduction_c", target_reduction_c)
    solar_irradiance_w_m2 = _nonnegative(
        "solar_irradiance_w_m2", solar_irradiance_w_m2)
    baseline_albedo = _share("baseline_albedo", baseline_albedo)
    h = surface_heat_transfer_coefficient(wind_speed_m_s)
    if target_reduction_c == 0:
        required = baseline_albedo
    elif solar_irradiance_w_m2 == 0:
        required = math.inf
    else:
        required = baseline_albedo + target_reduction_c * h \
            / solar_irradiance_w_m2
    return {
        "target_reduction_c": target_reduction_c,
        "baseline_albedo": baseline_albedo,
        "required_albedo": (round(required, 4)
                            if math.isfinite(required) else math.inf),
        "feasible": required <= 1.0,
    }
