"""Land use, trip generation and access management screens (Saudi context).

Preliminary, educational models only -- NOT a traffic impact assessment
(TIA), NOT the ITE *Trip Generation Manual*, and NOT a substitute for
the rates / thresholds of the governing Saudi authority (municipality,
MOMRAH, Ministry of Transport and Logistic Services, or a royal
commission) or for local counts.  Everything here is a screening
calculation whose assumptions are stated as parameters so a reviewer
can replace each one with the governing local value:

* Trip rates are *ITE-style* in structure only: a rate per unit of land
  use (dwelling, room, student, 100 m2 of floor area, ...) for a stated
  period, split into entering / leaving shares, with pass-by and
  internal-capture reductions applied afterwards.  The numbers in
  ``DEFAULT_TRIP_RATES`` are round-number screening assumptions written
  for this module -- they are not ITE published rates and not Saudi
  regulatory rates.  Pass ``rate_override`` (or use
  :func:`gross_trip_generation` directly) with a locally counted or
  authority-supplied rate for anything beyond a first screen.
* Percentages named ``*_pct`` are 0-100; shares named ``*_share`` are
  0-1.  Pass-by trips still turn into and out of the driveway (they
  load the access and its queue storage) but are not new trips on the
  adjacent street.  Diverted-linked trips are new to the adjacent link
  but not new to the network.  Internal (mixed-use captured) trips use
  neither the external driveway nor the adjacent street.  The order of
  reductions in :func:`net_new_trips` is internal capture first, then
  pass-by / diverted shares of the remaining external trips.
* TIA screening thresholds (default: abbreviated study from 50 peak-hour
  trips, full TIA from 100, major from 500) are common-practice
  screening values in the spirit of ITE guidance, stated as parameters
  -- Saudi municipalities set their own triggers, which govern.
* Driveway spacing, corner clearance and sight-triangle defaults are
  access-management screening values (spacing grows with speed and
  functional class; corner clearance is a deceleration distance plus
  queue storage; the sight triangle uses AASHTO-style gap-acceptance
  times and a 4.4 m decision-point setback).  Direct driveway access
  to an expressway / freeway is treated as prohibited.
* Driveway queue storage uses an M/M/1 model (Poisson arrivals,
  exponential service / gap acceptance) for the percentile queue, plus
  a deterministic cumulative-curve check.  Platooned arrivals from an
  upstream signal, Friday prayer discharge, school dismissal and
  Ramadan evening peaks violate the Poisson assumption -- use the
  deterministic check with a counted peak-15-minute rate there.

Saudi context: high car ownership and, in many cities, limited walk /
transit share mean the external *vehicle* share of generated trips is
often near 1.0 (``local_adjustment_factor`` defaults to 1.0 -- lower it
only with evidence, e.g. a metro-served site in Riyadh).  Peaks that
can govern over the commuter peak are first-class periods here:
``friday_midday`` (mosque / retail), school arrival / dismissal and
evening retail.  Large villa compounds, malls on arterial frontages
with U-turn openings, and mosque / school sites on collector streets
are the typical cases where pass-by, internal capture, corner
clearance and throat storage decide whether an access works.

Pure standard library.
"""
import math

__all__ = [
    "DEFAULT_TRIP_RATES",
    "PERIODS",
    "TIA_LEVELS",
    "DRIVEWAY_SPACING_TABLE_M",
    "MIN_CORNER_CLEARANCE_M",
    "CONFLICT_POINTS_PER_DRIVEWAY",
    "GAP_TIME_S",
    "gross_trip_generation",
    "land_use_trips",
    "apply_pass_by",
    "internal_capture_pair",
    "net_new_trips",
    "mixed_use_reduction",
    "mixed_use_trips",
    "tia_screening",
    "recommended_driveway_spacing",
    "driveway_spacing_check",
    "max_driveways_on_frontage",
    "access_density",
    "driveway_conflict_points",
    "queue_storage_length",
    "vehicles_that_fit",
    "recommended_corner_clearance",
    "corner_clearance_check",
    "sight_triangle_area",
    "intersection_sight_triangle",
    "point_in_sight_triangle",
    "driveway_queue_storage",
    "deterministic_queue",
    "driveway_storage_check",
    "driveway_throat_depth",
    "development_trip_screen",
    "access_management_screen",
]

PERIODS = ("daily", "am_peak", "pm_peak", "friday_midday")

# Round-number ITE-*style* screening assumptions (see module docstring):
# vehicle trip ends per unit per period, entering share per period, and
# a default PM-peak pass-by percentage.  NOT ITE data, NOT Saudi rates.
# Units: dwellings / rooms / students / worshipper capacity as labelled,
# otherwise per 100 m2 of gross floor area (close to the ITE per
# 1,000 sq ft convention, which is why the magnitudes look familiar).
DEFAULT_TRIP_RATES = {
    "single_family_villa": {
        "unit": "dwelling",
        "rates": {"daily": 9.5, "am_peak": 0.75, "pm_peak": 1.0,
                  "friday_midday": 0.8},
        "in_share": {"daily": 0.5, "am_peak": 0.25, "pm_peak": 0.63,
                     "friday_midday": 0.55},
        "pass_by_pct": 0.0,
    },
    "apartment": {
        "unit": "dwelling",
        "rates": {"daily": 6.5, "am_peak": 0.55, "pm_peak": 0.65,
                  "friday_midday": 0.55},
        "in_share": {"daily": 0.5, "am_peak": 0.25, "pm_peak": 0.62,
                     "friday_midday": 0.55},
        "pass_by_pct": 0.0,
    },
    "office": {
        "unit": "100 m2 GFA",
        "rates": {"daily": 10.0, "am_peak": 1.4, "pm_peak": 1.3,
                  "friday_midday": 0.2},
        "in_share": {"daily": 0.5, "am_peak": 0.85, "pm_peak": 0.17,
                     "friday_midday": 0.5},
        "pass_by_pct": 0.0,
    },
    "retail_shopping": {
        "unit": "100 m2 GFA",
        "rates": {"daily": 37.0, "am_peak": 0.9, "pm_peak": 3.6,
                  "friday_midday": 3.0},
        "in_share": {"daily": 0.5, "am_peak": 0.6, "pm_peak": 0.48,
                     "friday_midday": 0.52},
        "pass_by_pct": 34.0,
    },
    "supermarket": {
        "unit": "100 m2 GFA",
        "rates": {"daily": 100.0, "am_peak": 3.0, "pm_peak": 9.0,
                  "friday_midday": 8.0},
        "in_share": {"daily": 0.5, "am_peak": 0.55, "pm_peak": 0.51,
                     "friday_midday": 0.52},
        "pass_by_pct": 36.0,
    },
    "restaurant": {
        "unit": "100 m2 GFA",
        "rates": {"daily": 90.0, "am_peak": 4.0, "pm_peak": 7.5,
                  "friday_midday": 8.0},
        "in_share": {"daily": 0.5, "am_peak": 0.55, "pm_peak": 0.52,
                     "friday_midday": 0.55},
        "pass_by_pct": 43.0,
    },
    "hotel": {
        "unit": "room",
        "rates": {"daily": 8.0, "am_peak": 0.6, "pm_peak": 0.7,
                  "friday_midday": 0.6},
        "in_share": {"daily": 0.5, "am_peak": 0.45, "pm_peak": 0.55,
                     "friday_midday": 0.5},
        "pass_by_pct": 0.0,
    },
    "school": {
        "unit": "student",
        "rates": {"daily": 1.9, "am_peak": 0.75, "pm_peak": 0.35,
                  "friday_midday": 0.05},
        "in_share": {"daily": 0.5, "am_peak": 0.55, "pm_peak": 0.45,
                     "friday_midday": 0.5},
        "pass_by_pct": 0.0,
    },
    "mosque": {
        # Per worshipper of capacity; Friday midday governs.  The
        # friday_midday rate folds car share / occupancy into one
        # screening number -- replace with a counted discharge rate.
        "unit": "worshipper capacity",
        "rates": {"daily": 0.6, "am_peak": 0.08, "pm_peak": 0.12,
                  "friday_midday": 0.35},
        "in_share": {"daily": 0.5, "am_peak": 0.6, "pm_peak": 0.6,
                     "friday_midday": 0.5},
        "pass_by_pct": 0.0,
    },
    "warehouse": {
        "unit": "100 m2 GFA",
        "rates": {"daily": 3.5, "am_peak": 0.4, "pm_peak": 0.45,
                  "friday_midday": 0.3},
        "in_share": {"daily": 0.5, "am_peak": 0.75, "pm_peak": 0.25,
                     "friday_midday": 0.5},
        "pass_by_pct": 0.0,
    },
    "clinic": {
        "unit": "100 m2 GFA",
        "rates": {"daily": 30.0, "am_peak": 2.5, "pm_peak": 3.0,
                  "friday_midday": 1.0},
        "in_share": {"daily": 0.5, "am_peak": 0.7, "pm_peak": 0.35,
                     "friday_midday": 0.55},
        "pass_by_pct": 0.0,
    },
    "petrol_station": {
        "unit": "fueling position",
        "rates": {"daily": 170.0, "am_peak": 12.0, "pm_peak": 14.0,
                  "friday_midday": 13.0},
        "in_share": {"daily": 0.5, "am_peak": 0.5, "pm_peak": 0.5,
                     "friday_midday": 0.5},
        "pass_by_pct": 56.0,
    },
}

TIA_LEVELS = ("none", "abbreviated", "full", "major")

# Screening intersections-to-study by TIA level (stated assumption).
_TIA_INTERSECTIONS = {"none": 0, "abbreviated": 2, "full": 5, "major": 10}

# Minimum driveway spacing (m) by design speed (km/h), linearly
# interpolated, clamped outside the table.  Screening values.
DRIVEWAY_SPACING_TABLE_M = {
    "arterial": {30: 45.0, 40: 60.0, 50: 75.0, 60: 90.0, 70: 110.0,
                 80: 130.0, 90: 150.0, 100: 175.0},
    "collector": {30: 35.0, 40: 45.0, 50: 55.0, 60: 70.0, 70: 85.0,
                  80: 100.0, 90: 120.0, 100: 140.0},
    "local": {30: 25.0, 40: 30.0, 50: 40.0, 60: 50.0, 70: 60.0,
              80: 75.0, 90: 90.0, 100: 105.0},
}

# Absolute minimum corner clearance (m) by functional class, before
# the deceleration + queue calculation is considered.
MIN_CORNER_CLEARANCE_M = {"arterial": 30.0, "collector": 25.0,
                          "local": 15.0}

# Conflict points per driveway by access type (stated screening count:
# full access behaves like a 3-leg intersection; right-in/right-out
# leaves one merging and one diverging point).
CONFLICT_POINTS_PER_DRIVEWAY = {
    "full": 9, "right_in_right_out": 2, "right_in": 1, "right_out": 1,
    "left_in_right_in_right_out": 5,
}

# AASHTO-style gap-acceptance times (s), passenger car, from stop.
GAP_TIME_S = {"left_turn": 7.5, "right_turn": 6.5, "crossing": 6.5}


# ---------------------------------------------------------------------------
# validation helpers
# ---------------------------------------------------------------------------
def _num(name, value, *, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got "
                        f"{type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if allow_zero:
        if value < 0:
            raise ValueError(f"{name} must be >= 0, got {value}")
    elif value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")
    return float(value)


def _int(name, value, *, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got "
                        f"{type(value).__name__}")
    if allow_zero:
        if value < 0:
            raise ValueError(f"{name} must be >= 0, got {value}")
    elif value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")
    return value


def _pct(name, value):
    v = _num(name, value, allow_zero=True)
    if v > 100.0:
        raise ValueError(f"{name} must be <= 100 (percent), got {value}")
    return v


def _share(name, value):
    v = _num(name, value, allow_zero=True)
    if v > 1.0:
        raise ValueError(f"{name} must be <= 1 (share), got {value}")
    return v


def _functional_class(functional_class):
    if not isinstance(functional_class, str):
        raise TypeError("functional_class must be a string")
    fc = functional_class.strip().lower().replace(" ", "_")
    if fc in ("expressway", "freeway", "motorway"):
        raise ValueError(
            "direct driveway access to an expressway/freeway is not "
            "permitted in this screen; use a frontage/service road")
    if fc not in DRIVEWAY_SPACING_TABLE_M:
        raise ValueError(
            f"unknown functional_class {functional_class!r}; expected "
            f"one of {sorted(DRIVEWAY_SPACING_TABLE_M)}")
    return fc


def _r(x, nd=2):
    return round(float(x), nd)


# ---------------------------------------------------------------------------
# trip generation
# ---------------------------------------------------------------------------
def gross_trip_generation(size, rate_per_unit, in_share=0.5,
                          local_adjustment_factor=1.0):
    """Gross vehicle trip ends: ``size * rate`` split entering/leaving.

    ``size`` is in whatever unit the rate is quoted per (dwellings,
    100 m2 GFA, rooms, ...).  ``local_adjustment_factor`` scales the
    rate for local conditions (e.g. < 1 only with evidence of walk /
    transit share; default 1.0 reflects car-dominant Saudi contexts).
    No reductions are applied here -- see :func:`net_new_trips`.
    """
    s = _num("size", size, allow_zero=True)
    rate = _num("rate_per_unit", rate_per_unit, allow_zero=True)
    share = _share("in_share", in_share)
    adj = _num("local_adjustment_factor", local_adjustment_factor)
    total = s * rate * adj
    entering = total * share
    return {"gross_trips": _r(total), "entering": _r(entering),
            "leaving": _r(total - entering), "in_share": share,
            "rate_per_unit": rate, "size": s}


def land_use_trips(land_use, size, period="pm_peak", rate_override=None,
                   in_share_override=None, local_adjustment_factor=1.0):
    """Gross trips for a named land use from ``DEFAULT_TRIP_RATES``.

    The default rate is a stated screening assumption (see module
    docstring); ``rate_override`` / ``in_share_override`` replace it
    with a counted or authority-supplied value.  Periods: ``daily``,
    ``am_peak``, ``pm_peak``, ``friday_midday`` -- in Saudi contexts
    Friday midday governs mosque / retail and the school peak is the
    AM arrival, neither of which the commuter PM peak captures.
    """
    if land_use not in DEFAULT_TRIP_RATES:
        raise ValueError(f"unknown land_use {land_use!r}; expected one "
                         f"of {sorted(DEFAULT_TRIP_RATES)}")
    if period not in PERIODS:
        raise ValueError(f"unknown period {period!r}; expected one of "
                         f"{PERIODS}")
    spec = DEFAULT_TRIP_RATES[land_use]
    rate = (spec["rates"][period] if rate_override is None
            else _num("rate_override", rate_override, allow_zero=True))
    share = (spec["in_share"][period] if in_share_override is None
             else _share("in_share_override", in_share_override))
    out = gross_trip_generation(size, rate, share,
                                local_adjustment_factor)
    out.update({"land_use": land_use, "unit": spec["unit"],
                "period": period,
                "default_pass_by_pct": spec["pass_by_pct"],
                "rate_is_screening_assumption": rate_override is None,
                "screening_only": True})
    return out


def apply_pass_by(gross_trips, pass_by_pct, cap_pct=None):
    """Split gross trips into primary vs pass-by trips.

    Pass-by trips were already travelling past the site: they load the
    driveway (``driveway_trips`` = gross) but add nothing to the
    adjacent street (``net_new_on_adjacent_street`` = primary only).
    ``cap_pct`` optionally caps the credited pass-by percentage, as
    many agencies do for large generators.
    """
    gross = _num("gross_trips", gross_trips, allow_zero=True)
    pct = _pct("pass_by_pct", pass_by_pct)
    applied = pct
    capped = False
    if cap_pct is not None:
        cap = _pct("cap_pct", cap_pct)
        if pct > cap:
            applied, capped = cap, True
    pass_by = gross * applied / 100.0
    primary = gross - pass_by
    return {"gross_trips": _r(gross), "pass_by_pct_applied": applied,
            "pass_by_trips": _r(pass_by), "primary_trips": _r(primary),
            "driveway_trips": _r(gross),
            "net_new_on_adjacent_street": _r(primary), "capped": capped}


def internal_capture_pair(trips_a, trips_b, capture_pct_a, capture_pct_b):
    """Balanced internal capture between two uses on one site.

    Each internal trip consumes one trip end at each use, so the
    balanced internal-trip count is the smaller of the two claimed
    ends, ``min(A*pA, B*pB)``; the larger claim is trimmed, never the
    smaller inflated.  External trips are what reach the street.
    """
    a = _num("trips_a", trips_a, allow_zero=True)
    b = _num("trips_b", trips_b, allow_zero=True)
    pa, pb = _pct("capture_pct_a", capture_pct_a), \
        _pct("capture_pct_b", capture_pct_b)
    claimed_a, claimed_b = a * pa / 100.0, b * pb / 100.0
    internal = min(claimed_a, claimed_b)
    limiting = ("a" if claimed_a < claimed_b
                else "b" if claimed_b < claimed_a else "balanced")
    return {"internal_trips": _r(internal),
            "external_a": _r(a - internal),
            "external_b": _r(b - internal),
            "external_total": _r(a + b - 2 * internal),
            "gross_total": _r(a + b), "limiting_use": limiting,
            "reduction_pct": _r(100.0 * 2 * internal / (a + b))
            if a + b else 0.0}


def net_new_trips(gross_trips, internal_capture_pct=0.0, pass_by_pct=0.0,
                  diverted_pct=0.0, pass_by_cap_pct=None):
    """Gross -> internal -> pass-by/diverted -> net new trips.

    Order (stated assumption): internal capture is removed first;
    pass-by and diverted-linked percentages then apply to the
    remaining external trips and must sum to <= 100.  Reporting keeps
    the three quantities a reviewer needs distinct: ``driveway_trips``
    (all external trips turn at the access), ``added_to_adjacent_link``
    (primary + diverted; pass-by already there) and
    ``net_new_to_network`` (primary only).
    """
    gross = _num("gross_trips", gross_trips, allow_zero=True)
    ic = _pct("internal_capture_pct", internal_capture_pct)
    pb = _pct("pass_by_pct", pass_by_pct)
    if pass_by_cap_pct is not None:
        pb = min(pb, _pct("pass_by_cap_pct", pass_by_cap_pct))
    div = _pct("diverted_pct", diverted_pct)
    if pb + div > 100.0:
        raise ValueError("pass_by_pct + diverted_pct must be <= 100, "
                         f"got {pb + div}")
    internal_ends = gross * ic / 100.0
    external = gross - internal_ends
    pass_by = external * pb / 100.0
    diverted = external * div / 100.0
    primary = external - pass_by - diverted
    return {"gross_trips": _r(gross),
            "internal_trip_ends": _r(internal_ends),
            "external_trips": _r(external),
            "pass_by_trips": _r(pass_by),
            "pass_by_pct_applied": pb,
            "diverted_trips": _r(diverted),
            "primary_trips": _r(primary),
            "driveway_trips": _r(external),
            "added_to_adjacent_link": _r(primary + diverted),
            "net_new_to_network": _r(primary),
            "total_reduction_pct": _r(100.0 * (gross - primary) / gross)
            if gross else 0.0,
            "screening_only": True}


# ---------------------------------------------------------------------------
# mixed use
# ---------------------------------------------------------------------------
def _parse_uses(uses, *, need_pass_by=False):
    if not isinstance(uses, (list, tuple)) or not uses:
        raise ValueError("uses must be a non-empty list of dicts")
    parsed = []
    for i, u in enumerate(uses):
        if not isinstance(u, dict):
            raise TypeError(f"uses[{i}] must be a dict")
        if "gross_trips" not in u:
            raise ValueError(f"uses[{i}] needs 'gross_trips'")
        parsed.append({
            "name": str(u.get("name", f"use_{i}")),
            "gross_trips": _num(f"uses[{i}]['gross_trips']",
                                u["gross_trips"], allow_zero=True),
            "internal_capture_pct": _pct(
                f"uses[{i}]['internal_capture_pct']",
                u.get("internal_capture_pct", 0.0)),
            "pass_by_pct": _pct(f"uses[{i}]['pass_by_pct']",
                                u.get("pass_by_pct", 0.0)),
        })
    return parsed


def mixed_use_reduction(uses):
    """Balanced internal-capture reduction for a mixed-use site.

    ``uses``: list of dicts with ``gross_trips`` and
    ``internal_capture_pct`` (the share of that use's trip ends claimed
    to stay on site).  Claims must balance: every internal trip has
    two ends on site, so if one use claims more ends than all others
    combined, total credited internal ends are trimmed to twice the
    others' claim and each use's credited ends are scaled down
    proportionally.  A single use therefore captures nothing -- there
    is no partner use -- however large its claimed percentage.
    """
    parsed = _parse_uses(uses)
    claims = [u["gross_trips"] * u["internal_capture_pct"] / 100.0
              for u in parsed]
    total_claimed = sum(claims)
    gross_total = sum(u["gross_trips"] for u in parsed)
    if total_claimed > 0:
        balanced_ends = min(total_claimed,
                            2.0 * (total_claimed - max(claims)))
        scale = balanced_ends / total_claimed
    else:
        balanced_ends, scale = 0.0, 0.0
    rows = []
    for u, claim in zip(parsed, claims):
        credited = claim * scale
        rows.append({"name": u["name"],
                     "gross_trips": _r(u["gross_trips"]),
                     "claimed_internal_ends": _r(claim),
                     "credited_internal_ends": _r(credited),
                     "external_trips": _r(u["gross_trips"] - credited)})
    external_total = gross_total - balanced_ends
    return {"uses": rows, "gross_total": _r(gross_total),
            "internal_trips": _r(balanced_ends / 2.0),
            "internal_trip_ends": _r(balanced_ends),
            "external_total": _r(external_total),
            "reduction_pct": _r(100.0 * balanced_ends / gross_total)
            if gross_total else 0.0,
            "claims_were_trimmed": scale < 1.0,
            "screening_only": True}


def mixed_use_trips(uses):
    """Mixed-use external / driveway / net-new trips with pass-by.

    Internal capture is balanced as in :func:`mixed_use_reduction`;
    each use's ``pass_by_pct`` then applies to its external trips.
    Driveway trips are all external trips; net new excludes pass-by.
    """
    parsed = _parse_uses(uses, need_pass_by=True)
    red = mixed_use_reduction(parsed)
    rows, pass_by_total = [], 0.0
    for u, row in zip(parsed, red["uses"]):
        external = row["external_trips"]
        pass_by = external * u["pass_by_pct"] / 100.0
        pass_by_total += pass_by
        rows.append({**row, "pass_by_trips": _r(pass_by),
                     "primary_trips": _r(external - pass_by)})
    external_total = red["external_total"]
    return {"uses": rows, "gross_total": red["gross_total"],
            "internal_trips": red["internal_trips"],
            "external_total": external_total,
            "driveway_trips": external_total,
            "pass_by_trips": _r(pass_by_total),
            "net_new_trips": _r(external_total - pass_by_total),
            "internal_reduction_pct": red["reduction_pct"],
            "total_reduction_pct": _r(
                100.0 * (red["gross_total"]
                         - (external_total - pass_by_total))
                / red["gross_total"]) if red["gross_total"] else 0.0,
            "screening_only": True}


# ---------------------------------------------------------------------------
# TIA screening
# ---------------------------------------------------------------------------
def tia_screening(peak_hour_trips, daily_trips=None,
                  abbreviated_peak=50.0, full_peak=100.0,
                  major_peak=500.0, abbreviated_daily=500.0,
                  full_daily=1000.0, major_daily=5000.0,
                  adjacent_vc_ratio=None, congested_vc=0.90,
                  sensitive_receptor=False):
    """Screen whether a traffic impact study is triggered, and its size.

    Default triggers (stated screening assumptions, replace with the
    governing municipality's): abbreviated study from 50 net peak-hour
    trips, full TIA from 100, major from 500; daily-trip triggers act
    in parallel and the higher level governs.  A congested adjacent
    street (``adjacent_vc_ratio >= congested_vc``) or a sensitive
    receptor (school / mosque / hospital frontage) escalates a
    trip-generating development one level, capped at ``major``.
    ``peak_hour_trips`` should be net trips added to the adjacent
    street (see :func:`net_new_trips`), not gross.
    """
    peak = _num("peak_hour_trips", peak_hour_trips, allow_zero=True)
    daily = (None if daily_trips is None
             else _num("daily_trips", daily_trips, allow_zero=True))
    peak_t = [_num(n, v) for n, v in
              (("abbreviated_peak", abbreviated_peak),
               ("full_peak", full_peak), ("major_peak", major_peak))]
    daily_t = [_num(n, v) for n, v in
               (("abbreviated_daily", abbreviated_daily),
                ("full_daily", full_daily), ("major_daily", major_daily))]
    for label, t in (("peak", peak_t), ("daily", daily_t)):
        if not t[0] < t[1] < t[2]:
            raise ValueError(f"{label} thresholds must be increasing, "
                             f"got {t}")
    vc = (None if adjacent_vc_ratio is None
          else _num("adjacent_vc_ratio", adjacent_vc_ratio,
                    allow_zero=True))
    cvc = _num("congested_vc", congested_vc)
    if not isinstance(sensitive_receptor, bool):
        raise TypeError("sensitive_receptor must be a bool")

    def level_for(value, thresholds):
        lvl = 0
        for i, t in enumerate(thresholds, start=1):
            if value >= t:
                lvl = i
        return lvl

    reasons = []
    lvl = level_for(peak, peak_t)
    if lvl:
        reasons.append(f"peak-hour trips {peak:g} >= "
                       f"{peak_t[lvl - 1]:g} threshold")
    if daily is not None:
        dlvl = level_for(daily, daily_t)
        if dlvl > lvl:
            lvl = dlvl
            reasons.append(f"daily trips {daily:g} >= "
                           f"{daily_t[dlvl - 1]:g} threshold")
    escalate = peak > 0 and ((vc is not None and vc >= cvc)
                             or sensitive_receptor)
    if escalate and lvl < 3:
        lvl += 1
        if vc is not None and vc >= cvc:
            reasons.append(f"adjacent v/c {vc:g} >= {cvc:g}: "
                           "escalated one level")
        if sensitive_receptor:
            reasons.append("sensitive receptor frontage: "
                           "escalated one level")
    level = TIA_LEVELS[lvl]
    return {"level": level, "study_required": lvl > 0,
            "peak_hour_trips": _r(peak),
            "daily_trips": None if daily is None else _r(daily),
            "intersections_to_study": _TIA_INTERSECTIONS[level],
            "reasons": reasons,
            "thresholds": {"peak": peak_t, "daily": daily_t},
            "screening_only": True}


# ---------------------------------------------------------------------------
# driveway spacing / access management
# ---------------------------------------------------------------------------
def recommended_driveway_spacing(speed_kmh, functional_class="arterial",
                                 spacing_table=None):
    """Minimum driveway spacing (m) by speed and functional class.

    Linear interpolation in ``DRIVEWAY_SPACING_TABLE_M`` (or a supplied
    ``{speed: spacing}`` table for the class), clamped at the ends.
    Expressway / freeway raises: no direct driveway access.
    """
    fc = _functional_class(functional_class)
    v = _num("speed_kmh", speed_kmh)
    table = DRIVEWAY_SPACING_TABLE_M[fc] if spacing_table is None \
        else spacing_table
    if not isinstance(table, dict) or not table:
        raise ValueError("spacing_table must be a non-empty dict")
    pts = sorted((_num("table speed", k), _num("table spacing", val))
                 for k, val in table.items())
    if v <= pts[0][0]:
        return _r(pts[0][1])
    if v >= pts[-1][0]:
        return _r(pts[-1][1])
    for (v0, s0), (v1, s1) in zip(pts, pts[1:]):
        if v0 <= v <= v1:
            return _r(s0 + (s1 - s0) * (v - v0) / (v1 - v0))
    raise AssertionError("unreachable")  # pragma: no cover


def driveway_spacing_check(actual_spacing_m, speed_kmh,
                           functional_class="arterial"):
    """Check an actual driveway spacing against the recommended minimum."""
    actual = _num("actual_spacing_m", actual_spacing_m, allow_zero=True)
    required = recommended_driveway_spacing(speed_kmh, functional_class)
    return {"actual_spacing_m": _r(actual), "required_spacing_m": required,
            "ok": actual >= required,
            "shortfall_m": _r(max(0.0, required - actual)),
            "ratio": _r(actual / required, 3) if required else 0.0}


def max_driveways_on_frontage(frontage_m, required_spacing_m,
                              corner_reserve_m=0.0):
    """Most driveways that fit a frontage at the required spacing.

    ``corner_reserve_m`` is total frontage reserved for corner
    clearance (both ends combined).  n driveways need (n-1) spacings,
    so a frontage exactly two spacings long fits three driveways --
    before corner clearance at the ends is considered, which is what
    the reserve is for.
    """
    frontage = _num("frontage_m", frontage_m, allow_zero=True)
    spacing = _num("required_spacing_m", required_spacing_m)
    reserve = _num("corner_reserve_m", corner_reserve_m, allow_zero=True)
    usable = frontage - reserve
    if frontage <= 0 or usable <= 0:
        return 0
    return int(math.floor(usable / spacing)) + 1


def access_density(driveways, segment_length_km):
    """Driveways per km with a screening rating.

    Ratings (stated assumption): <=10/km low, <=20 moderate, <=30
    high, above that very high -- arterial frontages in Saudi cities
    with a driveway every villa plot sit in the high bands, which is
    where service roads / shared accesses earn their keep.
    """
    n = _int("driveways", driveways, allow_zero=True)
    length = _num("segment_length_km", segment_length_km)
    density = n / length
    rating = ("low" if density <= 10 else "moderate" if density <= 20
              else "high" if density <= 30 else "very_high")
    return {"driveways": n, "segment_length_km": length,
            "driveways_per_km": _r(density), "rating": rating,
            "mean_spacing_m": _r(1000.0 / density) if density else None}


def driveway_conflict_points(driveways, access_type="full",
                             raised_median=False):
    """Total conflict points for a set of identical driveways.

    A raised median converts full access to right-in/right-out in this
    screen (left turns are removed; U-turn openings downstream are a
    separate design question -- see the uturn module).
    """
    n = _int("driveways", driveways, allow_zero=True)
    if access_type not in CONFLICT_POINTS_PER_DRIVEWAY:
        raise ValueError(f"unknown access_type {access_type!r}; "
                         f"expected one of "
                         f"{sorted(CONFLICT_POINTS_PER_DRIVEWAY)}")
    if not isinstance(raised_median, bool):
        raise TypeError("raised_median must be a bool")
    effective = ("right_in_right_out"
                 if raised_median and access_type == "full"
                 else access_type)
    per = CONFLICT_POINTS_PER_DRIVEWAY[effective]
    return {"driveways": n, "access_type": access_type,
            "effective_access_type": effective,
            "conflict_points_per_driveway": per,
            "total_conflict_points": n * per}


# ---------------------------------------------------------------------------
# queue storage primitives (used by corner clearance / throat depth)
# ---------------------------------------------------------------------------
def queue_storage_length(vehicles, veh_length_m=6.0, gap_m=1.0):
    """Length (m) to store a queue: n vehicle lengths + (n-1) gaps.

    Default 6.0 m vehicle reflects an SUV / pickup-heavy Saudi fleet;
    use ~7.5 m+ where trucks queue (warehouse / petrol station).
    Zero vehicles need zero length.
    """
    n = _int("vehicles", vehicles, allow_zero=True)
    length = _num("veh_length_m", veh_length_m)
    gap = _num("gap_m", gap_m, allow_zero=True)
    if n == 0:
        return 0.0
    return _r(n * length + (n - 1) * gap)


def vehicles_that_fit(storage_length_m, veh_length_m=6.0, gap_m=1.0):
    """Whole queued vehicles that fit a storage length (inverse of
    :func:`queue_storage_length`)."""
    storage = _num("storage_length_m", storage_length_m, allow_zero=True)
    length = _num("veh_length_m", veh_length_m)
    gap = _num("gap_m", gap_m, allow_zero=True)
    return int(math.floor((storage + gap) / (length + gap)))


# ---------------------------------------------------------------------------
# corner clearance
# ---------------------------------------------------------------------------
def recommended_corner_clearance(speed_kmh, functional_class="arterial",
                                 queue_vehicles=0, veh_length_m=6.0,
                                 gap_m=1.0, turning_speed_kmh=15.0,
                                 deceleration_m_s2=2.5):
    """Minimum distance (m) from an intersection to the first driveway.

    Required clearance is the larger of the class minimum and the
    functional-area length: deceleration distance from approach speed
    to turning speed at a comfortable rate, plus storage for the
    intersection queue that must not block (or be blocked by) the
    driveway.  ``queue_vehicles`` should be the design (e.g. 95th
    percentile) queue on the approach, not the average.
    """
    fc = _functional_class(functional_class)
    v = _num("speed_kmh", speed_kmh)
    vt = _num("turning_speed_kmh", turning_speed_kmh, allow_zero=True)
    a = _num("deceleration_m_s2", deceleration_m_s2)
    decel = max(0.0, ((v / 3.6) ** 2 - (vt / 3.6) ** 2) / (2.0 * a))
    queue_len = queue_storage_length(queue_vehicles, veh_length_m, gap_m)
    required = max(MIN_CORNER_CLEARANCE_M[fc], decel + queue_len)
    return {"required_clearance_m": _r(required),
            "class_minimum_m": MIN_CORNER_CLEARANCE_M[fc],
            "deceleration_distance_m": _r(decel),
            "queue_storage_m": queue_len,
            "functional_class": fc, "speed_kmh": v,
            "screening_only": True}


def corner_clearance_check(actual_clearance_m, speed_kmh,
                           functional_class="arterial", **kwargs):
    """Check an actual corner clearance against the recommendation."""
    actual = _num("actual_clearance_m", actual_clearance_m,
                  allow_zero=True)
    rec = recommended_corner_clearance(speed_kmh, functional_class,
                                       **kwargs)
    required = rec["required_clearance_m"]
    return {**rec, "actual_clearance_m": _r(actual),
            "ok": actual >= required,
            "shortfall_m": _r(max(0.0, required - actual))}


# ---------------------------------------------------------------------------
# sight triangle
# ---------------------------------------------------------------------------
def sight_triangle_area(leg_a_m, leg_b_m, included_angle_deg=90.0):
    """Area (m2) of a sight triangle: ``0.5 * a * b * sin(angle)``.

    The area that must stay clear of obstructions (walls, signs,
    parked cars, landscaping above driver eye height) at a driveway
    or unsignalised intersection.
    """
    a = _num("leg_a_m", leg_a_m, allow_zero=True)
    b = _num("leg_b_m", leg_b_m, allow_zero=True)
    angle = _num("included_angle_deg", included_angle_deg)
    if angle >= 180.0:
        raise ValueError("included_angle_deg must be < 180")
    return _r(0.5 * a * b * math.sin(math.radians(angle)))


def intersection_sight_triangle(major_road_speed_kmh, maneuver="left_turn",
                               gap_time_s=None, setback_m=4.4,
                               two_way=True):
    """Sight triangle legs and clear area at a driveway / intersection.

    Leg along the major road is the distance travelled in the
    gap-acceptance time, ``V/3.6 * t_gap`` (AASHTO-style defaults in
    ``GAP_TIME_S``; override ``gap_time_s`` for trucks, grades or
    older-driver allowances).  The other leg is the decision-point
    setback from the edge of the travelled way (default 4.4 m).
    ``clear_area_both_directions_m2`` doubles the one-direction
    triangle when traffic approaches from both sides.
    """
    v = _num("major_road_speed_kmh", major_road_speed_kmh)
    if maneuver not in GAP_TIME_S:
        raise ValueError(f"unknown maneuver {maneuver!r}; expected one "
                         f"of {sorted(GAP_TIME_S)}")
    t = GAP_TIME_S[maneuver] if gap_time_s is None \
        else _num("gap_time_s", gap_time_s)
    setback = _num("setback_m", setback_m)
    if not isinstance(two_way, bool):
        raise TypeError("two_way must be a bool")
    leg_major = v / 3.6 * t
    area_one = sight_triangle_area(leg_major, setback)
    return {"maneuver": maneuver, "gap_time_s": t,
            "leg_along_major_road_m": _r(leg_major),
            "leg_along_driveway_m": _r(setback),
            "clear_area_one_direction_m2": area_one,
            "clear_area_both_directions_m2":
                _r(area_one * 2) if two_way else area_one,
            "screening_only": True}


def point_in_sight_triangle(x_m, y_m, leg_a_m, leg_b_m):
    """True if a point lies inside the (right) sight triangle.

    Coordinates are measured from the corner along the two legs; the
    hypotenuse is ``x/leg_a + y/leg_b = 1``.  Points on the hypotenuse
    count as inside (obstructing).  Use to test a wall, sign or tree.
    """
    x = _num("x_m", x_m, allow_zero=True)
    y = _num("y_m", y_m, allow_zero=True)
    a = _num("leg_a_m", leg_a_m)
    b = _num("leg_b_m", leg_b_m)
    return x / a + y / b <= 1.0


# ---------------------------------------------------------------------------
# queue storage at driveways
# ---------------------------------------------------------------------------
def driveway_queue_storage(arrival_veh_h, service_veh_h=None,
                           service_headway_s=None, percentile=0.95,
                           veh_length_m=6.0, gap_m=1.0,
                           analysis_duration_min=60.0):
    """Design queue storage at a driveway exit (or gated entry).

    M/M/1 screen: Poisson arrivals, exponential service (gap
    acceptance into the street, or gate service).  Give the service
    rate directly or as a mean service headway (default 6 s/veh).
    ``design_vehicles`` is the smallest queue-in-system count N with
    P(queue <= N) >= percentile, i.e. ``1 - rho**(N+1) >= p``; it
    includes the vehicle at the stop bar / gate, and
    ``waiting_vehicles`` excludes it.  If arrivals meet or exceed
    service the queue is unstable: the result instead reports growth
    and the storage consumed over ``analysis_duration_min`` -- the
    Friday-discharge / school-dismissal case, where a percentile of a
    steady state that never arrives would be fiction.
    """
    lam = _num("arrival_veh_h", arrival_veh_h, allow_zero=True)
    if service_veh_h is not None and service_headway_s is not None:
        raise ValueError("give service_veh_h or service_headway_s, "
                         "not both")
    if service_veh_h is not None:
        mu = _num("service_veh_h", service_veh_h)
    else:
        headway = 6.0 if service_headway_s is None else \
            _num("service_headway_s", service_headway_s)
        mu = 3600.0 / headway
    p = _num("percentile", percentile)
    if p >= 1.0:
        raise ValueError("percentile must be < 1")
    duration_h = _num("analysis_duration_min",
                      analysis_duration_min) / 60.0
    rho = lam / mu
    base = {"arrival_veh_h": _r(lam), "service_veh_h": _r(mu),
            "utilization": _r(rho, 3), "percentile": p}
    if rho >= 1.0:
        growth = lam - mu
        end_queue = growth * duration_h
        design = int(math.ceil(end_queue))
        return {**base, "stable": False,
                "queue_growth_veh_h": _r(growth),
                "queue_at_end_veh": _r(end_queue),
                "design_vehicles": design,
                "storage_length_m": queue_storage_length(
                    design, veh_length_m, gap_m),
                "screening_only": True}
    if rho == 0:
        design = 0
    else:
        design = max(0, int(math.ceil(
            math.log(1.0 - p) / math.log(rho) - 1.0)))
    return {**base, "stable": True,
            "mean_queue_veh": _r(rho ** 2 / (1.0 - rho)),
            "mean_in_system_veh": _r(rho / (1.0 - rho)),
            "design_vehicles": design,
            "waiting_vehicles": max(0, design - 1),
            "storage_length_m": queue_storage_length(
                design, veh_length_m, gap_m),
            "screening_only": True}


def deterministic_queue(arrival_veh_h, departure_veh_h, duration_min,
                        initial_queue_veh=0.0):
    """Cumulative-curve queue over a peak period (no randomness).

    The right screen for a counted surge -- mosque Friday discharge,
    school dismissal, mall closing -- where arrivals exceed departure
    capacity for a known duration.  If departures exceed arrivals an
    initial queue clears part-way through; ``clearance_min`` is when.
    """
    lam = _num("arrival_veh_h", arrival_veh_h, allow_zero=True)
    mu = _num("departure_veh_h", departure_veh_h, allow_zero=True)
    dur = _num("duration_min", duration_min)
    q0 = _num("initial_queue_veh", initial_queue_veh, allow_zero=True)
    net = (lam - mu) * dur / 60.0
    end = max(0.0, q0 + net)
    max_q = max(q0, end)
    clearance = None
    if q0 > 0 and mu > lam:
        t_clear = q0 / (mu - lam) * 60.0
        clearance = _r(t_clear) if t_clear <= dur else None
    elif q0 == 0:
        clearance = 0.0
    return {"initial_queue_veh": _r(q0), "end_queue_veh": _r(end),
            "max_queue_veh": _r(max_q),
            "design_vehicles": int(math.ceil(max_q)),
            "clearance_min": clearance}


def driveway_storage_check(available_length_m, arrival_veh_h, **kwargs):
    """Does the available throat / storage hold the design queue?

    Extra keyword arguments pass to :func:`driveway_queue_storage`.
    ``spillback`` means the design queue exceeds the storage and will
    block the street (entry) or the internal aisle (exit).
    """
    available = _num("available_length_m", available_length_m,
                     allow_zero=True)
    veh_length = kwargs.get("veh_length_m", 6.0)
    gap = kwargs.get("gap_m", 1.0)
    q = driveway_queue_storage(arrival_veh_h, **kwargs)
    fits = vehicles_that_fit(available, veh_length, gap)
    required = q["storage_length_m"]
    return {**q, "available_length_m": _r(available),
            "vehicles_that_fit": fits,
            "spillback": required > available,
            "excess_vehicles": max(0, q["design_vehicles"] - fits),
            "shortfall_m": _r(max(0.0, required - available))}


def driveway_throat_depth(queue_vehicles, veh_length_m=6.0, gap_m=1.0,
                          footway_width_m=3.0, gate_setback_m=0.0):
    """Required driveway throat depth (m) from street to first conflict.

    Storage for the design queue (at least one vehicle, so an entering
    car clears the footway) plus the footway crossing width and any
    gate setback.  A throat shorter than this puts the queue across
    the footway or into the street -- the classic villa-compound and
    school-gate failure.
    """
    n = _int("queue_vehicles", queue_vehicles, allow_zero=True)
    footway = _num("footway_width_m", footway_width_m, allow_zero=True)
    gate = _num("gate_setback_m", gate_setback_m, allow_zero=True)
    storage = queue_storage_length(max(n, 1), veh_length_m, gap_m)
    return {"throat_depth_m": _r(storage + footway + gate),
            "queue_storage_m": storage, "footway_width_m": footway,
            "gate_setback_m": gate, "queue_vehicles": n}


# ---------------------------------------------------------------------------
# composite screens
# ---------------------------------------------------------------------------
def development_trip_screen(uses, daily_trips=None, **tia_kwargs):
    """Mixed-use trips plus TIA screening in one call.

    ``uses`` as in :func:`mixed_use_trips` (peak-period gross trips).
    The TIA screen is fed net new trips added to the adjacent street
    (external minus pass-by), not gross -- crediting internal capture
    and pass-by before the threshold test, as agencies commonly do,
    and reporting gross alongside so the credit is auditable.
    """
    trips = mixed_use_trips(uses)
    tia = tia_screening(trips["net_new_trips"], daily_trips=daily_trips,
                        **tia_kwargs)
    return {"trips": trips, "tia": tia, "screening_only": True}


def access_management_screen(frontage_m, driveways, speed_kmh,
                             functional_class="arterial",
                             corner_clearance_m=None, queue_vehicles=0,
                             access_type="full", raised_median=False):
    """Frontage-level access screen: spacing, density, corner, conflicts.

    Mean spacing is frontage per driveway.  ``issues`` lists every
    failed check in plain language; an empty list is a pass at
    screening level only.
    """
    frontage = _num("frontage_m", frontage_m)
    n = _int("driveways", driveways)
    fc = _functional_class(functional_class)
    required_spacing = recommended_driveway_spacing(speed_kmh, fc)
    mean_spacing = frontage / n
    density = access_density(n, frontage / 1000.0)
    conflicts = driveway_conflict_points(n, access_type, raised_median)
    max_fit = max_driveways_on_frontage(frontage, required_spacing)
    issues = []
    if mean_spacing < required_spacing:
        issues.append(
            f"mean driveway spacing {mean_spacing:.0f} m < required "
            f"{required_spacing:.0f} m for {fc} at {speed_kmh:g} km/h")
    corner = None
    if corner_clearance_m is not None:
        corner = corner_clearance_check(
            corner_clearance_m, speed_kmh, fc,
            queue_vehicles=queue_vehicles)
        if not corner["ok"]:
            issues.append(
                f"corner clearance {corner_clearance_m:g} m < required "
                f"{corner['required_clearance_m']:.0f} m")
    if density["rating"] in ("high", "very_high"):
        issues.append(f"access density {density['driveways_per_km']:g}"
                      f"/km is {density['rating']}")
    return {"frontage_m": _r(frontage), "driveways": n,
            "functional_class": fc, "speed_kmh": speed_kmh,
            "required_spacing_m": required_spacing,
            "mean_spacing_m": _r(mean_spacing),
            "max_driveways_at_required_spacing": max_fit,
            "access_density": density, "conflicts": conflicts,
            "corner_clearance": corner, "issues": issues,
            "ok": not issues, "screening_only": True}
