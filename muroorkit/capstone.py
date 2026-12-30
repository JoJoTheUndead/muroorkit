"""Integrated corridor capstone study (preliminary, pure stdlib).

One call that chains the existing MuroorKit screening modules into a
single corridor report, instead of quoting each in isolation:

  * ``uturn.compare`` / ``uturn.design_check`` -- signal vs roundabout
    vs median U-turn (MUT) delay, weaving/storage design screen;
  * ``mosque.friday_peak`` / ``parking_shortfall`` /
    ``ped_crossing_surge`` -- Friday prayer peak on the same corridor,
    plus a Friday stress test that adds mosque departures to the main
    flow and re-runs the junction comparison;
  * ``signals.total_delay`` -- HCM-style delay/LOS for the signalised
    main approach (normal peak and Friday-stress flow);
  * ``emissions.link_co2_kg_per_h`` / ``idling_emissions`` -- running
    CO2 on the link plus idling CO2 before/after the recommended
    junction form (the two are reported side by side, not silently
    summed into a single inventory figure);
  * ``economics.value_of_time_savings`` / ``benefit_cost_analysis`` /
    ``npv`` -- annual time-saving benefit (plus optional carbon value)
    appraised against capital + O&M cost: NPV, BCR, IRR, payback.

The result is one JSON-serialisable dict; :func:`capstone_sections`
flattens it for ``report.html_report`` and
:func:`corridor_study_html` / :func:`write_corridor_study_html`
render it through that module.

Preliminary educational screening only.  Every component model is a
rough, assumption-labelled estimate (see each module's docstring);
chaining them does not make the output more accurate than its parts.
In particular: delay before/after for the economics comes from
``uturn.compare`` (signal vs recommended form, same model both sides)
while the signal section reports the separate HCM-style approach
delay -- the two signal delays will differ, and both are shown.
Default inputs are illustrative, not a real corridor.
"""

import math

from . import economics, emissions, mosque, report, signals, uturn

__all__ = [
    "corridor_study",
    "corridor_sensitivity",
    "capstone_sections",
    "corridor_study_html",
    "write_corridor_study_html",
    "capstone_summary",
]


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


def _int(name, value, *, minimum=1):
    """Validate a whole number >= ``minimum`` (rejecting bool/floats)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    return value


def _share(name, value):
    """Validate a fraction in (0, 1]."""
    v = _num(name, value)
    if v > 1.0:
        raise ValueError(f"{name} must be <= 1, got {value!r}")
    return v


def corridor_study(
    name="Illustrative corridor",
    *,
    main_flow_veh_h=2400,
    left_flow_veh_h=400,
    lanes=3,
    speed_kmh=60,
    corridor_length_km=1.2,
    cycle_s=90,
    green_s=None,
    offset_m=None,
    truck_pct=0,
    mosque_capacity_worshippers=1000,
    mosque_parking_spaces=200,
    car_share=0.75,
    occupancy=2.2,
    capital_cost_sar=2_000_000,
    annual_om_cost_sar=20_000,
    years=20,
    discount_rate=economics.DEFAULT_DISCOUNT_RATE,
    hours_per_day=6.0,
    days_per_year=300,
    value_of_time_sar_per_veh_h=economics.DEFAULT_VALUE_OF_TIME_SAR_PER_VEH_H,
    carbon_price_sar_per_tonne=0.0,
    vehicle="petrol_car",
):
    """Run the integrated corridor study; return one report dict.

    ``green_s=None`` defaults to 45% of the cycle (the green ratio
    ``uturn.compare`` assumes, so the two signal views stay roughly
    comparable); ``offset_m=None`` defaults to
    ``uturn.recommended_offset(speed_kmh)``.  ``mosque_capacity_
    worshippers=0`` models a corridor with no mosque.  Carbon is only
    monetised when ``carbon_price_sar_per_tonne`` > 0 -- by default the
    CO2 saving is reported physically and kept out of the NPV.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty string")
    main_flow = _num("main_flow_veh_h", main_flow_veh_h, allow_zero=True)
    left_flow = _num("left_flow_veh_h", left_flow_veh_h, allow_zero=True)
    lanes = _int("lanes", lanes)
    speed = _num("speed_kmh", speed_kmh)
    if speed > 200:
        raise ValueError(f"speed_kmh must be <= 200, got {speed_kmh!r}")
    length_km = _num("corridor_length_km", corridor_length_km)
    cycle = _num("cycle_s", cycle_s)
    green = 0.45 * cycle if green_s is None else _num("green_s", green_s)
    if green >= cycle:
        raise ValueError(
            f"green_s must be < cycle_s, got green_s={green!r}, "
            f"cycle_s={cycle!r}")
    offset = (uturn.recommended_offset(speed) if offset_m is None
              else _num("offset_m", offset_m))
    truck = _num("truck_pct", truck_pct, allow_zero=True)
    if truck > 100:
        raise ValueError(f"truck_pct must be <= 100, got {truck_pct!r}")
    worshippers = _num("mosque_capacity_worshippers",
                       mosque_capacity_worshippers, allow_zero=True)
    parking_spaces = _num("mosque_parking_spaces", mosque_parking_spaces,
                          allow_zero=True)
    car_share = _share("car_share", car_share)
    occupancy = _num("occupancy", occupancy)
    capex = _num("capital_cost_sar", capital_cost_sar, allow_zero=True)
    om = _num("annual_om_cost_sar", annual_om_cost_sar, allow_zero=True)
    years = _int("years", years)
    rate = _num("discount_rate", discount_rate, allow_zero=True)
    if rate > 1.0:
        raise ValueError(f"discount_rate must be <= 1, got {discount_rate!r}")
    hours = _num("hours_per_day", hours_per_day)
    if hours > 24:
        raise ValueError(f"hours_per_day must be <= 24, got {hours_per_day!r}")
    days = _num("days_per_year", days_per_year)
    if days > 366:
        raise ValueError(f"days_per_year must be <= 366, got {days_per_year!r}")
    vot_rate = _num("value_of_time_sar_per_veh_h",
                    value_of_time_sar_per_veh_h, allow_zero=True)
    carbon_price = _num("carbon_price_sar_per_tonne",
                        carbon_price_sar_per_tonne, allow_zero=True)

    total_flow = main_flow + left_flow

    # --- junction form: U-turn compare + MUT design screen -----------
    comparison = uturn.compare(main_flow, left_flow,
                               cycle_s=cycle, lanes=lanes)
    recommended = comparison["recommended"]
    design = uturn.design_check(main_flow, left_flow, offset,
                                lanes=lanes, truck_pct=truck)
    delay_before = comparison["signal"]["delay_s"]
    delay_after = comparison[recommended]["delay_s"]

    # --- mosque Friday peak + Friday stress on the corridor ---------
    friday = mosque.friday_peak(worshippers, car_share=car_share,
                                occupancy=occupancy)
    parking = mosque.parking_shortfall(
        worshippers, parking_spaces, car_share=car_share,
        occupancy=occupancy)
    ped_surge = mosque.ped_crossing_surge(worshippers)
    # Upper-bound stress: every mosque departure joins the corridor
    # main flow within the same peak hour.  Stated, not hidden.
    friday_main_flow = main_flow + friday["departure_rate_veh_h"]
    friday_comparison = uturn.compare(friday_main_flow, left_flow,
                                      cycle_s=cycle, lanes=lanes)

    # --- signalised main approach (HCM-style, separate model) --------
    signal = signals.total_delay(cycle, green, main_flow, lanes=lanes)
    friday_signal = signals.total_delay(cycle, green, friday_main_flow,
                                        lanes=lanes)

    # --- emissions: running link CO2 + idling before/after -----------
    link_co2 = emissions.link_co2_kg_per_h(total_flow, length_km, speed,
                                           vehicle=vehicle)
    idle_before = emissions.idling_emissions(total_flow, delay_before,
                                             vehicle=vehicle)
    idle_after = emissions.idling_emissions(total_flow, delay_after,
                                            vehicle=vehicle)
    idle_saving_kg_per_h = round(idle_before["co2_kg"]
                                 - idle_after["co2_kg"], 1)
    annual_co2_saving_t = round(
        idle_saving_kg_per_h * hours * days / 1000.0, 2)

    # --- economics: time (+ optional carbon) benefit vs cost ---------
    vot = economics.value_of_time_savings(
        delay_before, delay_after, total_flow, hours_per_day=hours,
        days_per_year=days, value_of_time_sar_per_veh_h=vot_rate)
    carbon_value = round(annual_co2_saving_t * carbon_price, 2)
    annual_benefit = round(vot["value_sar_per_year"] + carbon_value, 2)
    appraisal = economics.benefit_cost_analysis(
        capex, annual_benefit, annual_om_cost_sar=om, years=years,
        discount_rate=rate)
    cashflows = [-capex] + [annual_benefit - om] * years
    # Cross-check the appraisal against the raw NPV of the same stream.
    npv_check = economics.npv(cashflows, rate)

    # --- flags + headline --------------------------------------------
    flags = []
    if parking["shortfall"] > 0:
        flags.append(
            f"Mosque Friday parking shortfall of {parking['shortfall']:g} "
            f"spaces spills onto the corridor")
    if friday_comparison["recommended"] != recommended:
        flags.append(
            f"Friday mosque peak flips the recommended junction form "
            f"to {friday_comparison['recommended']}")
    if signal["vc_ratio"] > 1.0:
        flags.append("Signalised main approach is oversaturated "
                     f"(v/c {signal['vc_ratio']}) in the normal peak")
    elif signal["vc_ratio"] > 0.9:
        flags.append("Signalised main approach is near capacity "
                     f"(v/c {signal['vc_ratio']}) in the normal peak")
    if friday_signal["vc_ratio"] > 1.0 and worshippers > 0:
        flags.append("Friday mosque departures oversaturate the "
                     f"signalised approach (v/c "
                     f"{friday_signal['vc_ratio']})")
    if not design["capacity_ok"]:
        flags.append("MUT weaving capacity is below demand in the "
                     "design screen")
    if not design["offset_ok"]:
        flags.append(f"U-turn offset {offset:g} m is below the "
                     "rule-of-thumb recommended offset")
    if ped_surge["los"] in ("D", "E", "F"):
        flags.append(f"Post-prayer pedestrian crossing surge is "
                     f"LOS {ped_surge['los']}")
    viable = appraisal["npv_sar"] > 0
    if not viable:
        flags.append("Appraisal NPV is not positive at the stated "
                     "costs/benefits -- delay saving alone does not "
                     "pay for the scheme")

    headline = (
        f"{recommended} recommended ({delay_after:g} vs {delay_before:g} "
        f"s/veh signal delay in uturn.compare); NPV "
        f"{appraisal['npv_sar']:,.0f} SAR over {years} years; mosque "
        f"Friday parking shortfall {parking['shortfall']:g} spaces.")

    return {
        "name": name,
        "preliminary": True,
        "inputs": {
            "main_flow_veh_h": main_flow,
            "left_flow_veh_h": left_flow,
            "total_flow_veh_h": total_flow,
            "lanes": lanes,
            "speed_kmh": speed,
            "corridor_length_km": length_km,
            "cycle_s": cycle,
            "green_s": green,
            "offset_m": offset,
            "truck_pct": truck,
            "mosque_capacity_worshippers": worshippers,
            "mosque_parking_spaces": parking_spaces,
            "car_share": car_share,
            "occupancy": occupancy,
            "capital_cost_sar": capex,
            "annual_om_cost_sar": om,
            "years": years,
            "discount_rate": rate,
            "hours_per_day": hours,
            "days_per_year": days,
            "value_of_time_sar_per_veh_h": vot_rate,
            "carbon_price_sar_per_tonne": carbon_price,
            "vehicle": vehicle,
        },
        "uturn": {
            "comparison": comparison,
            "design_check": design,
            "recommended": recommended,
            "delay_before_s_per_veh": delay_before,
            "delay_after_s_per_veh": delay_after,
            "delay_saved_s_per_veh": round(delay_before - delay_after, 1),
        },
        "mosque": {
            "friday_peak": friday,
            "parking": parking,
            "pedestrian_surge": ped_surge,
            "friday_main_flow_veh_h": friday_main_flow,
            "friday_comparison": friday_comparison,
            "friday_recommended": friday_comparison["recommended"],
        },
        "signal": {
            "main_approach": signal,
            "friday_main_approach": friday_signal,
            "pedestrian_green": signals.pedestrian_green(4 * lanes),
            "yellow_interval_s": signals.yellow_interval(speed),
            "all_red_interval_s": signals.all_red_interval(3.5 * lanes,
                                                           speed_kmh=speed),
        },
        "emissions": {
            "link_co2_kg_per_h": link_co2,
            "idling_before_per_peak_h": idle_before,
            "idling_after_per_peak_h": idle_after,
            "idling_co2_saving_kg_per_peak_h": idle_saving_kg_per_h,
            "annual_idling_co2_saving_tonnes": annual_co2_saving_t,
            "note": "running link CO2 and idling CO2 are reported side "
                    "by side; the annual saving annualises the idling "
                    "saving over the stated peak hours/days only",
        },
        "economics": {
            "value_of_time": vot,
            "carbon_value_sar_per_year": carbon_value,
            "annual_benefit_sar": annual_benefit,
            "annual_om_cost_sar": om,
            "capital_cost_sar": capex,
            "cashflows_sar": cashflows,
            "npv_sar": appraisal["npv_sar"],
            "npv_cross_check_sar": npv_check,
            "benefit_cost_ratio": appraisal["benefit_cost_ratio"],
            "irr": appraisal["irr"],
            "payback_years": appraisal["payback_years"],
            "discounted_payback_years":
                appraisal["discounted_payback_years"],
            "pv_benefits_sar": appraisal["pv_benefits_sar"],
            "pv_costs_sar": appraisal["pv_costs_sar"],
            "years": years,
            "discount_rate": rate,
            "viable": viable,
        },
        "recommendation": {
            "junction_form": recommended,
            "friday_junction_form": friday_comparison["recommended"],
            "delay_saved_s_per_veh": round(delay_before - delay_after, 1),
            "npv_sar": appraisal["npv_sar"],
            "viable": viable,
            "mosque_parking_shortfall_spaces": parking["shortfall"],
            "annual_idling_co2_saving_tonnes": annual_co2_saving_t,
            "headline": headline,
            "flags": flags,
        },
        "assumptions": [
            "Preliminary screening: each component module is a rough, "
            "assumption-labelled model; see its docstring.",
            "Delay before/after for economics/emissions is uturn.compare "
            "signal vs recommended form (same model both sides); the "
            "signal section is the separate HCM-style approach delay.",
            "Friday stress adds all mosque departures to the main flow "
            "in one peak hour (upper bound).",
            "Benefits annualise over the stated peak hours/day and "
            "days/year only, not 24 h x 365 d.",
            "Carbon is monetised only if carbon_price_sar_per_tonne > 0 "
            "(default 0: CO2 reported physically, excluded from NPV).",
            "Pedestrian green assumes a 4 m/lane crossing and all-red "
            "a 3.5 m/lane junction width (screening geometry).",
            "Crash, land, utility-relocation and construction-delay "
            "costs/benefits are excluded unless folded into the stated "
            "capital/O&M figures by the caller.",
        ],
    }


def corridor_sensitivity(main_flows, **kwargs):
    """Re-run :func:`corridor_study` across main-flow levels.

    Extra keyword arguments are passed through unchanged (they must
    not include ``main_flow_veh_h``).  Each row is the headline subset
    of one full study, so a row always matches a direct call.
    """
    if isinstance(main_flows, (str, bytes)) or not hasattr(main_flows,
                                                            "__iter__"):
        raise TypeError("main_flows must be a sequence of numbers")
    flows = list(main_flows)
    if not flows:
        raise ValueError("main_flows must not be empty")
    rows = []
    for flow in flows:
        study = corridor_study(main_flow_veh_h=flow, **kwargs)
        rows.append({
            "main_flow_veh_h": study["inputs"]["main_flow_veh_h"],
            "recommended": study["uturn"]["recommended"],
            "signal_delay_s": study["uturn"]["delay_before_s_per_veh"],
            "recommended_delay_s": study["uturn"]["delay_after_s_per_veh"],
            "delay_saved_s_per_veh":
                study["uturn"]["delay_saved_s_per_veh"],
            "signal_los": study["signal"]["main_approach"]["los"],
            "signal_vc_ratio": study["signal"]["main_approach"]["vc_ratio"],
            "npv_sar": study["economics"]["npv_sar"],
            "viable": study["economics"]["viable"],
        })
    return rows


def capstone_sections(study):
    """Flatten a :func:`corridor_study` dict into report sections.

    Returns ``[(heading, dict), ...]`` in the shape
    ``report.html_report`` expects; nested dicts/lists are rendered by
    that module as JSON.
    """
    if not isinstance(study, dict):
        raise TypeError("study must be a dict from corridor_study()")
    required = ("inputs", "uturn", "mosque", "signal", "emissions",
                "economics", "recommendation", "assumptions")
    missing = [key for key in required if key not in study]
    if missing:
        raise ValueError(f"study is missing sections {missing}; "
                         "pass the dict returned by corridor_study()")
    recommendation = dict(study["recommendation"])
    recommendation["flags"] = ("; ".join(recommendation["flags"])
                               if recommendation["flags"] else "none")
    return [
        ("Recommendation", recommendation),
        ("Inputs", study["inputs"]),
        ("U-turn / junction comparison", study["uturn"]),
        ("Mosque Friday peak", study["mosque"]),
        ("Signal delay", study["signal"]),
        ("Emissions", study["emissions"]),
        ("Economics (NPV appraisal)", study["economics"]),
        ("Assumptions", {f"assumption_{i + 1}": text
                         for i, text in enumerate(study["assumptions"])}),
    ]


def _resolve_study(study, kwargs):
    if study is not None and kwargs:
        raise ValueError("pass either a study dict or corridor_study "
                         "keyword arguments, not both")
    return corridor_study(**kwargs) if study is None else study


def corridor_study_html(study=None, *, title=None, **kwargs):
    """Render a corridor study as standalone HTML via ``report``.

    Pass a dict from :func:`corridor_study`, or keyword arguments to
    run one first.  The title defaults to the study name.
    """
    study = _resolve_study(study, kwargs)
    if title is None:
        title = f"{study.get('name', 'Corridor')} — corridor capstone study"
    return report.html_report(title, capstone_sections(study))


def write_corridor_study_html(path, study=None, *, title=None, **kwargs):
    """Write :func:`corridor_study_html` to ``path``; return ``path``."""
    study = _resolve_study(study, kwargs)
    if title is None:
        title = f"{study.get('name', 'Corridor')} — corridor capstone study"
    return report.write_report(path, title, capstone_sections(study))


def capstone_summary():
    """What this module combines (for indexes/demos)."""
    return {
        "module": "capstone",
        "combines": ["uturn.compare", "uturn.design_check",
                     "mosque.friday_peak", "mosque.parking_shortfall",
                     "mosque.ped_crossing_surge", "signals.total_delay",
                     "emissions.link_co2_kg_per_h",
                     "emissions.idling_emissions",
                     "economics.value_of_time_savings",
                     "economics.benefit_cost_analysis", "economics.npv",
                     "report.html_report"],
        "functions": list(__all__),
        "preliminary": True,
    }
