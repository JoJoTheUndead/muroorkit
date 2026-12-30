"""Traffic emissions & energy screening (Saudi/Gulf context).

Preliminary, educational models only -- NOT an emissions inventory, EIA
tool, or substitute for a calibrated model (e.g. COPERT/HBEFA/MOVES with a
local fleet).  Every factor below is a *typical* order-of-magnitude value
stated so it can be replaced with local data; results are rounded and
should be quoted as screening estimates, not precise predictions.

Assumptions / typical-factor sources (labelled, not calibrated):
  * Fuel combustion CO2: petrol 2.31 kg/L, diesel 2.68 kg/L -- typical
    IPCC/DEFRA-style tailpipe factors (tank-to-wheel; excludes upstream
    fuel production).
  * Speed-CO2 U-curve: shape follows the well-known qualitative pattern in
    COPERT/HBEFA-style curves (high g/km crawling, minimum around
    60-70 km/h, rising again at high speed).  Coefficients here are a
    transparent teaching fit for a typical petrol car, scaled by vehicle
    class; they are not COPERT coefficients.
  * Idling: ~0.9 L/h for a petrol car with air-conditioning on -- Gulf
    summer AC load makes idling materially worse than mild-climate
    textbook values (~0.6 L/h); override ``idle_l_per_h`` for winter /
    AC-off or measured data.
  * EV electricity: default grid factor 0.55 kg CO2/kWh is a typical
    gas-heavy-grid assumption (Saudi grid is gas/oil dominated); it is an
    assumption to override, not an official Saudi grid factor.  EV
    figures are upstream (well-to-wheel-ish for electricity) vs ICE
    tailpipe -- the boundary difference is stated in the result.
  * Dust/PM resuspension: surface factors are AP-42-style orders of
    magnitude for screening only (clean paved << sandy paved << unpaved);
    real PM10 depends on silt loading, moisture, vehicle weight and wind.
"""

import math

__all__ = [
    "FUEL_CO2_KG_PER_L",
    "VEHICLE_CO2_SCALE",
    "IDLE_L_PER_H",
    "SURFACE_PM10_G_PER_VEH_KM",
    "co2_per_km",
    "optimal_speed_kmh",
    "link_co2_kg_per_h",
    "idling_emissions",
    "ev_vs_ice",
    "bus_vs_car_per_passenger_km",
    "eco_driving_saving",
    "congestion_extra_fuel",
    "dust_pm_resuspension_screen",
]

# Typical tailpipe combustion factors, kg CO2 per litre burned.
FUEL_CO2_KG_PER_L = {"petrol": 2.31, "diesel": 2.68}

# Relative CO2/km vs a typical petrol car at the same speed (screening
# scale factors; preserves the U-curve shape/optimum across classes --
# a stated simplification).
VEHICLE_CO2_SCALE = {
    "motorcycle": 0.5,
    "hybrid_car": 0.65,
    "diesel_car": 0.95,
    "petrol_car": 1.0,
    "petrol_suv": 1.35,
    "diesel_truck": 4.5,
    "diesel_bus": 5.5,
}

# Fuel each vehicle class burns per hour of idling (AC on, Gulf heat).
IDLE_L_PER_H = {
    "motorcycle": 0.3,
    "hybrid_car": 0.4,   # engine cycles off; screening value
    "diesel_car": 0.7,
    "petrol_car": 0.9,
    "petrol_suv": 1.2,
    "diesel_truck": 2.5,
    "diesel_bus": 3.0,
}

# Fuel assumed for each vehicle class (for idling/congestion CO2).
_VEHICLE_FUEL = {
    "motorcycle": "petrol",
    "hybrid_car": "petrol",
    "diesel_car": "diesel",
    "petrol_car": "petrol",
    "petrol_suv": "petrol",
    "diesel_truck": "diesel",
    "diesel_bus": "diesel",
}

# PM10 resuspension screening factors at 50 km/h, g per vehicle-km.
SURFACE_PM10_G_PER_VEH_KM = {
    "paved_clean": 0.1,
    "paved_sandy": 1.0,   # sand/dust deposited on pavement (common Gulf case)
    "unpaved": 10.0,
}

# U-curve coefficients for a petrol car: g/km = A + B/v + C*v^2, v in km/h.
# Minimum where -B/v^2 + 2*C*v = 0  ->  v = (B/(2C))^(1/3) ~= 63 km/h.
_A, _B, _C = 90.0, 3000.0, 0.006


def _num(name, value, *, allow_zero=False):
    """Validate a finite, non-negative (or positive) real number."""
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


def _vehicle(name):
    if name not in VEHICLE_CO2_SCALE:
        raise ValueError(
            f"unknown vehicle {name!r}; choose from {sorted(VEHICLE_CO2_SCALE)}"
        )
    return name


def _fuel(name):
    if name not in FUEL_CO2_KG_PER_L:
        raise ValueError(
            f"unknown fuel {name!r}; choose from {sorted(FUEL_CO2_KG_PER_L)}"
        )
    return name


def co2_per_km(speed_kmh, vehicle="petrol_car"):
    """Tailpipe CO2 in g per vehicle-km at a steady average speed.

    U-curve ``scale * (90 + 3000/v + 0.006*v^2)``: crawling traffic and
    very fast driving both emit more per km than ~63 km/h cruising.
    Speed must be in (0, 200] km/h -- at a standstill use
    :func:`idling_emissions` instead (g/km is undefined at v=0).
    Average-speed model: it cannot see acceleration spikes, gradient,
    cold starts, or AC load beyond the typical-factor assumption.
    """
    v = _num("speed_kmh", speed_kmh)
    if v > 200:
        raise ValueError(f"speed_kmh must be <= 200, got {speed_kmh!r}")
    scale = VEHICLE_CO2_SCALE[_vehicle(vehicle)]
    return round(scale * (_A + _B / v + _C * v * v))


def optimal_speed_kmh():
    """Speed (km/h) minimising g/km in this U-curve, ~(B/2C)^(1/3) = 63.

    Same for every vehicle class because classes are scale factors --
    a stated simplification, not a claim about real fleets.  This is an
    emissions optimum only; safety/legal limits govern real speeds.
    """
    return round((_B / (2 * _C)) ** (1 / 3))


def link_co2_kg_per_h(volume_veh_h, length_km, speed_kmh,
                      vehicle="petrol_car"):
    """CO2 rate (kg/h) from a traffic stream on a link.

    ``volume * length * co2_per_km(speed) / 1000``.  Single vehicle
    class; run per class and sum for a mixed fleet.
    """
    vol = _num("volume_veh_h", volume_veh_h, allow_zero=True)
    length = _num("length_km", length_km, allow_zero=True)
    return round(vol * length * co2_per_km(speed_kmh, vehicle) / 1000.0, 1)


def idling_emissions(vehicles, avg_idle_s_per_vehicle,
                     vehicle="petrol_car", idle_l_per_h=None):
    """Fuel and CO2 burned idling at an intersection / queue.

    ``vehicles`` vehicles each idling ``avg_idle_s_per_vehicle`` seconds
    (e.g. mean signal delay spent stopped).  Default idle rate is the
    AC-on Gulf assumption in ``IDLE_L_PER_H``; pass ``idle_l_per_h`` to
    override.  Returns veh-hours idling, fuel (L) and CO2 (kg).
    """
    n = _num("vehicles", vehicles, allow_zero=True)
    idle_s = _num("avg_idle_s_per_vehicle", avg_idle_s_per_vehicle,
                  allow_zero=True)
    _vehicle(vehicle)
    rate = (IDLE_L_PER_H[vehicle] if idle_l_per_h is None
            else _num("idle_l_per_h", idle_l_per_h, allow_zero=True))
    veh_hours = n * idle_s / 3600.0
    fuel_l = veh_hours * rate
    co2_kg = fuel_l * FUEL_CO2_KG_PER_L[_VEHICLE_FUEL[vehicle]]
    return {
        "veh_hours_idling": round(veh_hours, 2),
        "fuel_l": round(fuel_l, 1),
        "co2_kg": round(co2_kg, 1),
        "idle_l_per_h_assumed": rate,
    }


def ev_vs_ice(distance_km, ice_l_per_100km=8.0, fuel="petrol",
              ev_kwh_per_100km=18.0, grid_kg_co2_per_kwh=0.55):
    """Compare an EV vs an ICE car over ``distance_km``.

    ICE: tailpipe CO2 from fuel burned.  EV: upstream CO2 from grid
    electricity (zero tailpipe).  The system boundaries differ -- stated
    here so the comparison is not misread.  ``breakeven_grid_kg_per_kwh``
    is the grid factor at which the EV stops saving CO2; a cleaner grid
    than that favours the EV.  Defaults (8 L/100km, 18 kWh/100km,
    0.55 kg/kWh gas-heavy grid) are typical assumptions to override.
    Battery/manufacturing emissions are excluded.
    """
    d = _num("distance_km", distance_km, allow_zero=True)
    ice_rate = _num("ice_l_per_100km", ice_l_per_100km)
    ev_rate = _num("ev_kwh_per_100km", ev_kwh_per_100km)
    grid = _num("grid_kg_co2_per_kwh", grid_kg_co2_per_kwh, allow_zero=True)
    _fuel(fuel)
    ice_fuel_l = d * ice_rate / 100.0
    ice_kg = ice_fuel_l * FUEL_CO2_KG_PER_L[fuel]
    ev_kwh = d * ev_rate / 100.0
    ev_kg = ev_kwh * grid
    saving_pct = (100.0 * (ice_kg - ev_kg) / ice_kg) if ice_kg > 0 else 0.0
    # Grid factor where ev_kg == ice_kg (independent of distance).
    breakeven = (ice_rate * FUEL_CO2_KG_PER_L[fuel]) / ev_rate
    return {
        "ice_fuel_l": round(ice_fuel_l, 1),
        "ice_co2_kg_tailpipe": round(ice_kg, 1),
        "ev_kwh": round(ev_kwh, 1),
        "ev_co2_kg_grid": round(ev_kg, 1),
        "saving_kg": round(ice_kg - ev_kg, 1),
        "saving_pct": round(saving_pct, 1),
        "breakeven_grid_kg_per_kwh": round(breakeven, 2),
        "note": "ICE tailpipe vs EV grid-upstream; manufacturing excluded",
    }


def bus_vs_car_per_passenger_km(car_occupancy=1.5, bus_occupancy=25,
                                car_speed_kmh=50, bus_speed_kmh=40):
    """CO2 per passenger-km: petrol car vs diesel bus at given occupancies.

    Occupancy is everything: a near-empty bus can emit more per
    passenger than a full car.  ``breakeven_bus_occupancy`` is the bus
    load at which bus and car tie, given the car occupancy/speeds.
    Defaults (car 1.5, bus 25) are typical assumptions, not Saudi counts.
    """
    car_occ = _num("car_occupancy", car_occupancy)
    bus_occ = _num("bus_occupancy", bus_occupancy)
    car_g = co2_per_km(car_speed_kmh, "petrol_car")
    bus_g = co2_per_km(bus_speed_kmh, "diesel_bus")
    car_pp = car_g / car_occ
    bus_pp = bus_g / bus_occ
    return {
        "car_g_per_passenger_km": round(car_pp, 1),
        "bus_g_per_passenger_km": round(bus_pp, 1),
        "bus_to_car_ratio": round(bus_pp / car_pp, 2),
        "breakeven_bus_occupancy": round(bus_g / car_pp, 1),
        "lower": "bus" if bus_pp < car_pp else "car" if car_pp < bus_pp
                 else "tie",
    }


def eco_driving_saving(distance_km, l_per_100km=8.0, saving_fraction=0.10,
                       fuel="petrol", fuel_price_sar_per_l=None):
    """Fuel/CO2 (and optionally SAR) saved by eco-driving over a distance.

    ``saving_fraction`` defaults to 0.10 -- typical eco-driving programmes
    report roughly 5-15% for smooth acceleration/anticipation, but the
    realised saving is behavioural and not guaranteed.  Fractions above
    0.5 are rejected as implausible for driving style alone.
    ``money_saved_sar`` is None unless a fuel price is supplied (no
    hard-coded Saudi pump price -- prices change by grade and date).
    """
    d = _num("distance_km", distance_km, allow_zero=True)
    rate = _num("l_per_100km", l_per_100km)
    frac = _num("saving_fraction", saving_fraction, allow_zero=True)
    if frac > 0.5:
        raise ValueError("saving_fraction must be <= 0.5 for eco-driving")
    _fuel(fuel)
    baseline_l = d * rate / 100.0
    saved_l = baseline_l * frac
    money = None
    if fuel_price_sar_per_l is not None:
        price = _num("fuel_price_sar_per_l", fuel_price_sar_per_l,
                     allow_zero=True)
        money = round(saved_l * price, 1)
    return {
        "baseline_fuel_l": round(baseline_l, 1),
        "fuel_saved_l": round(saved_l, 1),
        "co2_saved_kg": round(saved_l * FUEL_CO2_KG_PER_L[fuel], 1),
        "money_saved_sar": money,
    }


def congestion_extra_fuel(volume_veh_h, delay_min_per_vehicle, hours=1.0,
                          vehicle="petrol_car", idle_l_per_h=None,
                          stop_go_factor=1.4):
    """Extra fuel/CO2 from congestion delay (delay-based screen).

    Model: each delayed vehicle burns fuel at its idle rate (AC-on
    assumption) for the delay, multiplied by ``stop_go_factor`` (default
    1.4) to account for repeated acceleration out of the queue -- pure
    idling would use 1.0 (see :func:`idling_emissions`).  Delay should
    be *extra* time vs free flow, e.g. from a signal/queue model.
    """
    vol = _num("volume_veh_h", volume_veh_h, allow_zero=True)
    delay = _num("delay_min_per_vehicle", delay_min_per_vehicle,
                 allow_zero=True)
    hrs = _num("hours", hours, allow_zero=True)
    factor = _num("stop_go_factor", stop_go_factor)
    _vehicle(vehicle)
    rate = (IDLE_L_PER_H[vehicle] if idle_l_per_h is None
            else _num("idle_l_per_h", idle_l_per_h, allow_zero=True))
    vehicles = vol * hrs
    extra_l = vehicles * (delay / 60.0) * rate * factor
    return {
        "vehicles_delayed": round(vehicles),
        "veh_hours_delay": round(vehicles * delay / 60.0, 1),
        "extra_fuel_l": round(extra_l, 1),
        "extra_co2_kg": round(
            extra_l * FUEL_CO2_KG_PER_L[_VEHICLE_FUEL[vehicle]], 1),
        "extra_fuel_l_per_vehicle": round(
            (delay / 60.0) * rate * factor, 2),
    }


def dust_pm_resuspension_screen(vehicles_per_day, speed_kmh=50,
                                surface="paved_sandy"):
    """Screen PM10 resuspended by traffic, per km of road per day.

    ``kg/km/day = ADT * surface_factor * (v/50)^1.5 / 1000`` with
    AP-42-style order-of-magnitude surface factors (clean paved 0.1,
    sandy paved 1.0, unpaved 10 g/veh-km at 50 km/h).  Screening bands
    only -- not a PM10 concentration and not comparable to air-quality
    standards without dispersion modelling.  Sandy pavement is the
    common Gulf case after dust deposition; sweeping/watering/paving
    move a road toward the cleaner factor.
    """
    adt = _num("vehicles_per_day", vehicles_per_day, allow_zero=True)
    v = _num("speed_kmh", speed_kmh)
    if v > 200:
        raise ValueError(f"speed_kmh must be <= 200, got {speed_kmh!r}")
    if surface not in SURFACE_PM10_G_PER_VEH_KM:
        raise ValueError(
            f"unknown surface {surface!r}; "
            f"choose from {sorted(SURFACE_PM10_G_PER_VEH_KM)}"
        )
    g_per_vkm = SURFACE_PM10_G_PER_VEH_KM[surface] * (v / 50.0) ** 1.5
    kg_per_km_day = adt * g_per_vkm / 1000.0
    if kg_per_km_day < 0.5:
        band, advice = "low", "routine sweeping"
    elif kg_per_km_day < 5:
        band, advice = "moderate", "regular sweeping/watering; check silt"
    else:
        band, advice = ("high",
                        "pave or treat surface, water, and/or cut speed")
    return {
        "pm10_g_per_veh_km": round(g_per_vkm, 2),
        "pm10_kg_per_km_day": round(kg_per_km_day, 2),
        "band": band,
        "advice": advice,
        "note": "screening emission rate, not ambient concentration",
    }
