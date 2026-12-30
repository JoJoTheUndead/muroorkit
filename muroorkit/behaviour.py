"""Traveller / driver / pedestrian behaviour screening arithmetic.

Preliminary, educational screening only -- stated assumptions, not
calibrated Saudi/Gulf behaviour models, and not a substitute for
local revealed/stated-preference estimation, field gap studies, or
observed compliance counts.  In particular:

* Route and departure-time choice are multinomial logit (MNL):
  independent Gumbel errors, IIA (independence of irrelevant
  alternatives), homogeneous coefficients, and no learning, habit,
  taste heterogeneity, or capacity feedback unless the caller feeds
  congested times back in.  Default coefficients are illustrative
  orders of magnitude (per minute / per SAR), chosen so time and
  money trade off at roughly SAR 48/hour at the defaults
  (0.08 / 0.10 SAR per minute); they are *not* estimated values.
  Negative cost is allowed and means an incentive/payment.
* Information is a two-segment mixture: an effectively-informed
  share (``informed_share * compliance_share``) chooses on actual
  (or reported) times, everyone else on perceived times.  This
  screens herding/oversaturation when informed drivers all pile
  onto one route; it does not model information accuracy evolving,
  endogenous congestion response, or day-to-day dynamics.
* Departure-time utility penalises late arrival more than early
  arrival by default (schedule-delay form).  Times are clock
  minutes from midnight of a single day; overnight patterns need
  the caller to re-base them.
* Desired speed is Normal -- a convenient approximation that
  ignores platooning, vehicle limiters, skew, and truncation at
  zero (flagged when the negative tail is non-negligible).
  Enforcement shifts/shrinks that distribution by assumed amounts.
  The crash screen uses a power model (fatal ~ speed**4, serious
  injury ~ speed**2, applied to *mean* speed) purely as a
  relative-risk index; it predicts no crash counts.
* Gap acceptance assumes each behavioural segment has a Normal
  critical-gap distribution and accepts a gap iff it exceeds the
  driver's critical gap.  Segment parameters below are
  illustrative screening values, not measurements, and segments
  describe *behaviour in a manoeuvre*, not demographic groups --
  do not use them to profile people.  Minor-road capacity is the
  standard exponential-headway (HCM-style) formula, which assumes
  Poisson conflicting flow and no platooning or two-stage
  crossing.
* Pedestrian compliance is a logistic index with assumed
  coefficients (wait time is the dominant term; countdown, shade
  in heat, enforcement, and children present raise compliance).
  The intercept/coefficients are not fitted to any site; use the
  *differences* between interventions, not the absolute level,
  until calibrated with counts.
* Nudge effects are caller-supplied.  The screen only does
  reach/cap/cost arithmetic and attaches assumed uncertainty
  bands by evidence quality; a nudge that worked elsewhere may
  not transfer, effects decay, and the trial sample size is the
  usual two-proportion normal approximation (no clustering /
  design effect -- inflate it if randomising by site or day).

Pure standard library.
"""

import math
from statistics import NormalDist

__all__ = [
    "DRIVER_TYPE_GAP_ASSUMPTIONS",
    "route_choice_logit",
    "route_choice_with_information",
    "departure_time_choice",
    "peak_spreading_screen",
    "speed_choice_distribution",
    "speed_distribution_from_sample",
    "speed_enforcement_screen",
    "gap_acceptance_probability",
    "gap_acceptance_by_type",
    "minor_road_capacity_gap_acceptance",
    "critical_gap_raff",
    "pedestrian_signal_compliance",
    "pedestrian_compliance_screen",
    "nudge_effect_screen",
    "nudge_trial_sample_size",
]

_NORMAL = NormalDist()

# Illustrative screening parameters (seconds).  Calibrate locally;
# see module docstring.  follow_up_s is the discharge headway once
# a usable gap is being taken.
DRIVER_TYPE_GAP_ASSUMPTIONS = {
    "cautious": {"critical_gap_s": 6.5, "critical_gap_sd_s": 1.0,
                 "follow_up_s": 3.0},
    "typical": {"critical_gap_s": 5.0, "critical_gap_sd_s": 0.8,
                "follow_up_s": 2.5},
    "aggressive": {"critical_gap_s": 3.8, "critical_gap_sd_s": 0.6,
                   "follow_up_s": 2.0},
    "novice": {"critical_gap_s": 6.0, "critical_gap_sd_s": 1.1,
               "follow_up_s": 3.2},
    "heavy_vehicle": {"critical_gap_s": 7.5, "critical_gap_sd_s": 1.2,
                      "follow_up_s": 3.5},
}

_EVIDENCE_UNCERTAINTY = {"low": 0.75, "medium": 0.40, "high": 0.20}


# ------------------------------------------------------------------ helpers
def _finite(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _round(value, digits=6):
    result = round(float(value), digits)
    return 0.0 if result == 0 else result  # avoid -0.0


def _share(name, value):
    value = _finite(name, value)
    _require(0.0 <= value <= 1.0, f"{name} must be in [0, 1]")
    return value


def _positive(name, value, *, allow_zero=False):
    value = _finite(name, value)
    _require(value >= 0 if allow_zero else value > 0,
             f"{name} must be {'>= 0' if allow_zero else '> 0'}")
    return value


def _nonpositive_beta(name, value):
    value = _finite(name, value)
    _require(value <= 0,
             f"{name} must be <= 0 (more of a bad must not raise utility; "
             "check the sign convention)")
    return value


def _items(name, values):
    if isinstance(values, (str, bytes, dict)):
        raise TypeError(f"{name} must be a sequence")
    try:
        return list(values)
    except TypeError:
        raise TypeError(f"{name} must be a sequence") from None


def _softmax(utilities):
    top = max(utilities)
    weights = [math.exp(u - top) for u in utilities]
    total = sum(weights)
    return [w / total for w in weights], top + math.log(total)


def _entropy(shares):
    return -sum(p * math.log(p) for p in shares if p > 0)


def _sigmoid(u):
    if u >= 0:
        return 1.0 / (1.0 + math.exp(-u))
    e = math.exp(u)
    return e / (1.0 + e)


def _named_entries(name, entries, *, required=()):
    entries = _items(name, entries)
    _require(entries, f"{name} must not be empty")
    seen = set()
    parsed = []
    for i, entry in enumerate(entries):
        _require(isinstance(entry, dict), f"{name}[{i}] must be a dict")
        label = entry.get("name", f"{name[:-1]}_{i + 1}")
        _require(isinstance(label, str) and label.strip(),
                 f"{name}[{i}]['name'] must be a non-empty string")
        _require(label not in seen, f"duplicate name {label!r} in {name}")
        seen.add(label)
        for key in required:
            _require(key in entry, f"{name}[{i}] ({label}) needs {key!r}")
        parsed.append((label, entry))
    return parsed


# ------------------------------------------------------------- route choice
def _parse_routes(routes):
    parsed = []
    for label, r in _named_entries("routes", routes,
                                   required=("travel_time_min",)):
        parsed.append({
            "name": label,
            "travel_time_min": _positive(
                f"route {label} travel_time_min", r["travel_time_min"],
                allow_zero=True),
            "perceived_time_min": _positive(
                f"route {label} perceived_time_min",
                r.get("perceived_time_min", r["travel_time_min"]),
                allow_zero=True),
            "reported_time_min": (
                None if r.get("reported_time_min") is None else _positive(
                    f"route {label} reported_time_min",
                    r["reported_time_min"], allow_zero=True)),
            "cost_sar": _finite(f"route {label} cost_sar",
                                r.get("cost_sar", 0.0)),
            "distance_km": _positive(f"route {label} distance_km",
                                     r.get("distance_km", 0.0),
                                     allow_zero=True),
            "buffer_min": _positive(f"route {label} buffer_min",
                                    r.get("buffer_min", 0.0),
                                    allow_zero=True),
            "constant": _finite(f"route {label} constant",
                                r.get("constant", 0.0)),
            "capacity_veh_h": (
                None if r.get("capacity_veh_h") is None else _positive(
                    f"route {label} capacity_veh_h", r["capacity_veh_h"])),
        })
    return parsed


def _route_betas(beta_time, beta_cost, beta_distance, beta_buffer):
    return (_nonpositive_beta("beta_time", beta_time),
            _nonpositive_beta("beta_cost", beta_cost),
            _nonpositive_beta("beta_distance", beta_distance),
            _nonpositive_beta("beta_buffer", beta_buffer))


def _route_utilities(routes, betas, time_key):
    bt, bc, bd, bb = betas
    return [r["constant"] + bt * r[time_key] + bc * r["cost_sar"]
            + bd * r["distance_km"] + bb * r["buffer_min"]
            for r in routes]


def route_choice_logit(routes, *, total_trips=None, beta_time=-0.08,
                       beta_cost=-0.10, beta_distance=0.0,
                       beta_buffer=-0.03):
    """MNL route shares.

    Each route dict: ``name``, ``travel_time_min`` (required),
    ``cost_sar`` / ``distance_km`` / ``buffer_min`` (reliability
    buffer, e.g. p95-minus-mean time) / ``constant`` (alternative-
    specific constant) / ``capacity_veh_h`` (optional, for v/c).
    Betas are per minute / SAR / km / buffer-minute and must be
    <= 0.  ``logsum_sar`` is the logsum divided by |beta_cost| --
    a money-metric consumer-surplus index, meaningful only for
    *changes* between scenarios with the same betas.
    """
    parsed = _parse_routes(routes)
    betas = _route_betas(beta_time, beta_cost, beta_distance, beta_buffer)
    trips = (None if total_trips is None
             else _positive("total_trips", total_trips, allow_zero=True))
    utilities = _route_utilities(parsed, betas, "travel_time_min")
    shares, logsum = _softmax(utilities)
    rows = []
    for r, u, p in zip(parsed, utilities, shares):
        row = {"name": r["name"], "utility": _round(u), "share": _round(p),
               "travel_time_min": r["travel_time_min"],
               "cost_sar": r["cost_sar"]}
        if trips is not None:
            row["trips"] = _round(p * trips, 3)
            if r["capacity_veh_h"] is not None:
                row["vc_ratio"] = _round(p * trips / r["capacity_veh_h"])
        rows.append(row)
    best = max(range(len(parsed)), key=lambda i: shares[i])
    return {
        "routes": rows,
        "dominant_route": parsed[best]["name"],
        "dominant_share": _round(shares[best]),
        "expected_travel_time_min": _round(sum(
            p * r["travel_time_min"] for p, r in zip(shares, parsed))),
        "expected_cost_sar": _round(sum(
            p * r["cost_sar"] for p, r in zip(shares, parsed))),
        "expected_generalised_cost_sar": (
            None if betas[1] == 0 else _round(sum(
                p * (-u / abs(betas[1]))
                for p, u in zip(shares, utilities)))),
        "logsum": _round(logsum),
        "logsum_sar": (None if betas[1] == 0
                       else _round(logsum / abs(betas[1]))),
        "entropy": _round(_entropy(shares)),
        "effective_routes": _round(math.exp(_entropy(shares))),
        "value_of_time_sar_per_hour": (
            None if betas[1] == 0
            else _round(abs(betas[0]) / abs(betas[1]) * 60.0, 3)),
        "assumptions": "MNL/IIA, homogeneous betas; illustrative "
                       "defaults, calibrate locally.",
    }


def route_choice_with_information(routes, *, informed_share,
                                  compliance_share=1.0, total_trips=None,
                                  beta_time=-0.08, beta_cost=-0.10,
                                  beta_distance=0.0, beta_buffer=-0.03):
    """Route choice when some drivers get travel-time information.

    Uninformed drivers choose on ``perceived_time_min`` (default:
    actual time); effectively-informed drivers -- ``informed_share
    * compliance_share`` of the population -- choose on
    ``reported_time_min`` if given, else actual ``travel_time_min``.
    Expected times are always scored at *actual* times, so bad
    reports (reported != actual) can make information harmful,
    which the screen will show rather than hide.  With
    ``total_trips`` and per-route ``capacity_veh_h``, v/c and a
    herding flag (any route v/c > 1) are reported: information
    that sends everyone to the currently-fast route can
    oversaturate it, and this static screen does not iterate the
    resulting congestion back into the times.
    """
    parsed = _parse_routes(routes)
    betas = _route_betas(beta_time, beta_cost, beta_distance, beta_buffer)
    informed = _share("informed_share", informed_share)
    compliance = _share("compliance_share", compliance_share)
    effective = informed * compliance
    trips = (None if total_trips is None
             else _positive("total_trips", total_trips, allow_zero=True))

    uninformed_shares, _ = _softmax(
        _route_utilities(parsed, betas, "perceived_time_min"))
    informed_routes = [dict(r, _t=(r["reported_time_min"]
                                   if r["reported_time_min"] is not None
                                   else r["travel_time_min"]))
                       for r in parsed]
    informed_shares, _ = _softmax(
        _route_utilities(informed_routes, betas, "_t"))
    shares = [(1 - effective) * u + effective * i
              for u, i in zip(uninformed_shares, informed_shares)]

    def expected_actual(ps):
        return sum(p * r["travel_time_min"] for p, r in zip(ps, parsed))

    baseline_time = expected_actual(uninformed_shares)
    overall_time = expected_actual(shares)
    rows = []
    herding = False
    for r, p, pu, pi in zip(parsed, shares, uninformed_shares,
                            informed_shares):
        row = {"name": r["name"], "share": _round(p),
               "uninformed_share": _round(pu), "informed_share": _round(pi),
               "share_change_vs_no_info": _round(p - pu)}
        if trips is not None:
            row["trips"] = _round(p * trips, 3)
            if r["capacity_veh_h"] is not None:
                vc = p * trips / r["capacity_veh_h"]
                row["vc_ratio"] = _round(vc)
                herding = herding or vc > 1.0
        rows.append(row)
    saving = baseline_time - overall_time
    return {
        "routes": rows,
        "informed_share": informed,
        "compliance_share": compliance,
        "effective_informed_share": _round(effective),
        "expected_actual_time_min": _round(overall_time),
        "expected_actual_time_no_info_min": _round(baseline_time),
        "time_saving_min_per_trip": _round(saving),
        "total_time_saving_min": (None if trips is None
                                  else _round(saving * trips, 3)),
        "information_helps": saving > 1e-12,
        "herding_risk": herding if trips is not None else None,
        "assumptions": "Two-segment mixture on perceived vs "
                       "reported/actual times; static, no congestion "
                       "feedback. Illustrative betas.",
    }


# --------------------------------------------------------- departure choice
def _parse_slices(slices):
    parsed = []
    for label, s in _named_entries(
            "slices", slices,
            required=("departure_min", "travel_time_min")):
        dep = _finite(f"slice {label} departure_min", s["departure_min"])
        _require(0 <= dep < 1440,
                 f"slice {label} departure_min must be in [0, 1440)")
        parsed.append({
            "name": label, "departure_min": dep,
            "travel_time_min": _positive(
                f"slice {label} travel_time_min", s["travel_time_min"],
                allow_zero=True),
            "cost_sar": _finite(f"slice {label} cost_sar",
                                s.get("cost_sar", 0.0)),
            "constant": _finite(f"slice {label} constant",
                                s.get("constant", 0.0)),
        })
    return parsed


def _departure_core(parsed, preferred, betas, tolerance):
    bt, be, bl, bc = betas
    utilities, arrivals, early, late = [], [], [], []
    for s in parsed:
        arrival = s["departure_min"] + s["travel_time_min"]
        e = max(0.0, preferred - arrival)
        l = max(0.0, arrival - preferred)
        arrivals.append(arrival)
        early.append(e)
        late.append(l)
        utilities.append(s["constant"] + bt * s["travel_time_min"]
                         + be * e + bl * l + bc * s["cost_sar"])
    shares, logsum = _softmax(utilities)
    return utilities, shares, logsum, arrivals, early, late


def _departure_betas(beta_time, beta_early, beta_late, beta_cost):
    return (_nonpositive_beta("beta_time", beta_time),
            _nonpositive_beta("beta_early", beta_early),
            _nonpositive_beta("beta_late", beta_late),
            _nonpositive_beta("beta_cost", beta_cost))


def departure_time_choice(slices, *, preferred_arrival_min,
                          total_trips=None, on_time_tolerance_min=5.0,
                          beta_time=-0.06, beta_early=-0.03,
                          beta_late=-0.12, beta_cost=-0.10):
    """Schedule-delay MNL over departure slices.

    Slice dicts: ``name``, ``departure_min`` (clock minutes from
    midnight), ``travel_time_min``, optional ``cost_sar`` (negative
    = incentive) and ``constant``.  Utility penalises travel time,
    early arrival, and (by default 4x more) late arrival relative
    to ``preferred_arrival_min``.
    """
    parsed = _parse_slices(slices)
    preferred = _finite("preferred_arrival_min", preferred_arrival_min)
    _require(0 <= preferred <= 1440,
             "preferred_arrival_min must be in [0, 1440]")
    tolerance = _positive("on_time_tolerance_min", on_time_tolerance_min,
                          allow_zero=True)
    trips = (None if total_trips is None
             else _positive("total_trips", total_trips, allow_zero=True))
    betas = _departure_betas(beta_time, beta_early, beta_late, beta_cost)
    utilities, shares, logsum, arrivals, early, late = _departure_core(
        parsed, preferred, betas, tolerance)
    rows = []
    for s, u, p, arr, e, l in zip(parsed, utilities, shares, arrivals,
                                  early, late):
        row = {"name": s["name"], "departure_min": s["departure_min"],
               "arrival_min": _round(arr), "share": _round(p),
               "utility": _round(u), "early_min": _round(e),
               "late_min": _round(l),
               "arrives_next_day": arr >= 1440}
        if trips is not None:
            row["trips"] = _round(p * trips, 3)
        rows.append(row)
    peak = max(range(len(parsed)), key=lambda i: shares[i])
    return {
        "slices": rows,
        "peak_slice": parsed[peak]["name"],
        "peak_share": _round(shares[peak]),
        "expected_departure_min": _round(sum(
            p * s["departure_min"] for p, s in zip(shares, parsed))),
        "expected_arrival_min": _round(sum(
            p * a for p, a in zip(shares, arrivals))),
        "expected_travel_time_min": _round(sum(
            p * s["travel_time_min"] for p, s in zip(shares, parsed))),
        "expected_early_min": _round(sum(
            p * e for p, e in zip(shares, early))),
        "expected_late_min": _round(sum(
            p * l for p, l in zip(shares, late))),
        "share_early": _round(sum(p for p, e in zip(shares, early)
                                  if e > tolerance)),
        "share_on_time": _round(sum(
            p for p, e, l in zip(shares, early, late)
            if e <= tolerance and l <= tolerance)),
        "share_late": _round(sum(p for p, l in zip(shares, late)
                                 if l > tolerance)),
        "logsum": _round(logsum),
        "assumptions": "Schedule-delay MNL/IIA; late penalised more "
                       "than early by default. Illustrative betas.",
    }


def peak_spreading_screen(slices, *, preferred_arrival_min, peak_start_min,
                          peak_end_min, peak_charge_sar=0.0,
                          shoulder_discount_sar=0.0,
                          shoulder_window_min=60.0, total_trips=None,
                          beta_time=-0.06, beta_early=-0.03,
                          beta_late=-0.12, beta_cost=-0.10):
    """Peak charge / shoulder discount vs the no-charge baseline.

    The charge applies to slices departing in
    ``[peak_start_min, peak_end_min)``; the discount (a payment,
    subtracted from cost) applies to slices departing within
    ``shoulder_window_min`` either side of that window.  Revenue
    is charge x trips still choosing peak slices minus discount x
    shoulder trips; without ``total_trips`` revenue is per trip.
    Travel times are held fixed -- in reality spreading should
    also relieve peak travel time, which would strengthen the
    shift, so treat the shift as a lower-bound screen.
    """
    parsed = _parse_slices(slices)
    preferred = _finite("preferred_arrival_min", preferred_arrival_min)
    _require(0 <= preferred <= 1440,
             "preferred_arrival_min must be in [0, 1440]")
    start = _finite("peak_start_min", peak_start_min)
    end = _finite("peak_end_min", peak_end_min)
    _require(0 <= start < end <= 1440,
             "need 0 <= peak_start_min < peak_end_min <= 1440")
    charge = _positive("peak_charge_sar", peak_charge_sar, allow_zero=True)
    discount = _positive("shoulder_discount_sar", shoulder_discount_sar,
                         allow_zero=True)
    window = _positive("shoulder_window_min", shoulder_window_min,
                       allow_zero=True)
    trips = (None if total_trips is None
             else _positive("total_trips", total_trips, allow_zero=True))
    betas = _departure_betas(beta_time, beta_early, beta_late, beta_cost)

    def band(dep):
        if start <= dep < end:
            return "peak"
        if start - window <= dep < start or end <= dep < end + window:
            return "shoulder"
        return "off_peak"

    scenario = []
    for s in parsed:
        b = band(s["departure_min"])
        extra = charge if b == "peak" else -discount if b == "shoulder" \
            else 0.0
        scenario.append(dict(s, cost_sar=s["cost_sar"] + extra, _band=b))
    _, base_shares, _, base_arr, _, base_late = _departure_core(
        parsed, preferred, betas, 5.0)
    _, scen_shares, _, scen_arr, _, scen_late = _departure_core(
        scenario, preferred, betas, 5.0)

    def band_share(shares, wanted):
        return sum(p for p, s in zip(shares, scenario)
                   if s["_band"] == wanted)

    peak_before, peak_after = band_share(base_shares, "peak"), \
        band_share(scen_shares, "peak")
    shoulder_after = band_share(scen_shares, "shoulder")
    revenue_per_trip = charge * peak_after - discount * shoulder_after
    scale = trips if trips is not None else 1.0
    return {
        "slices": [{"name": s["name"], "band": s["_band"],
                    "baseline_share": _round(pb),
                    "scenario_share": _round(ps),
                    "share_change": _round(ps - pb)}
                   for s, pb, ps in zip(scenario, base_shares, scen_shares)],
        "peak_share_before": _round(peak_before),
        "peak_share_after": _round(peak_after),
        "shoulder_share_after": _round(shoulder_after),
        "peak_share_reduction": _round(peak_before - peak_after),
        "trips_shifted_out_of_peak": (
            None if trips is None
            else _round((peak_before - peak_after) * trips, 3)),
        "expected_arrival_change_min": _round(
            sum(p * a for p, a in zip(scen_shares, scen_arr))
            - sum(p * a for p, a in zip(base_shares, base_arr))),
        "expected_late_change_min": _round(
            sum(p * l for p, l in zip(scen_shares, scen_late))
            - sum(p * l for p, l in zip(base_shares, base_late))),
        "net_revenue_sar": _round(revenue_per_trip * scale, 3),
        "net_revenue_per_trip_sar": _round(revenue_per_trip),
        "assumptions": "Fixed travel times (shift is a lower-bound "
                       "screen); schedule-delay MNL, illustrative betas.",
    }


# ------------------------------------------------------------ speed choice
def speed_choice_distribution(*, speed_limit_kmh, mean_desired_kmh=None,
                              std_desired_kmh=10.0,
                              enforcement_intensity=0.0, camera=False,
                              max_enforcement_shift_kmh=12.0,
                              camera_shift_kmh=4.0):
    """Normal desired-speed distribution shifted by enforcement.

    Assumed enforcement response: mean falls by
    ``enforcement_intensity * max_enforcement_shift_kmh`` (plus
    ``camera_shift_kmh`` if a camera is present) and the standard
    deviation shrinks by up to 30% at full intensity.  These are
    screening assumptions, not measured elasticities.  Mean
    desired speed defaults to limit + 5 km/h.
    """
    limit = _positive("speed_limit_kmh", speed_limit_kmh)
    mean0 = (limit + 5.0 if mean_desired_kmh is None
             else _positive("mean_desired_kmh", mean_desired_kmh))
    sd0 = _positive("std_desired_kmh", std_desired_kmh)
    intensity = _share("enforcement_intensity", enforcement_intensity)
    _require(isinstance(camera, bool), "camera must be a bool")
    max_shift = _positive("max_enforcement_shift_kmh",
                          max_enforcement_shift_kmh, allow_zero=True)
    cam_shift = _positive("camera_shift_kmh", camera_shift_kmh,
                          allow_zero=True)
    mean = mean0 - intensity * max_shift - (cam_shift if camera else 0.0)
    _require(mean > 0, "enforcement shift drives mean speed to <= 0; "
                       "reduce the assumed shift")
    sd = sd0 * (1.0 - 0.30 * intensity)
    dist = NormalDist(mean, sd)
    z = (limit - mean) / sd
    exceed = 1.0 - dist.cdf(limit)
    # E[(X-L)+] for Normal: sd*phi(z) + (mean-L)*(1-Phi(z)).
    expected_excess = sd * math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi) \
        + (mean - limit) * exceed
    return {
        "speed_limit_kmh": limit,
        "mean_kmh": _round(mean, 3),
        "std_kmh": _round(sd, 3),
        "percentiles_kmh": {f"p{int(p)}": _round(dist.inv_cdf(p / 100), 3)
                            for p in (15, 50, 85, 95)},
        "share_compliant": _round(dist.cdf(limit)),
        "share_exceeding": _round(exceed),
        "share_exceeding_by_10": _round(1.0 - dist.cdf(limit + 10)),
        "share_exceeding_by_20": _round(1.0 - dist.cdf(limit + 20)),
        "expected_excess_kmh_per_vehicle": _round(expected_excess, 3),
        "mean_excess_among_speeders_kmh": (
            None if exceed <= 0 else _round(expected_excess / exceed, 3)),
        "negative_tail_share": _round(dist.cdf(0.0)),
        "normal_approx_warning": dist.cdf(0.0) > 0.001,
        "assumptions": "Normal desired speed; assumed enforcement "
                       "shift/shrinkage. Calibrate with spot speeds.",
    }


def _quantile_sorted(ordered, p):
    n = len(ordered)
    if n == 1:
        return ordered[0]
    pos = p * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def speed_distribution_from_sample(speeds, *, speed_limit_kmh):
    """Empirical speed distribution from observed spot speeds (km/h).

    Percentiles use linear interpolation (NumPy-default position).
    Platooned samples overstate the effective sample size; no
    confidence intervals are attached here.
    """
    limit = _positive("speed_limit_kmh", speed_limit_kmh)
    values = [_positive(f"speeds[{i}]", v, allow_zero=True)
              for i, v in enumerate(_items("speeds", speeds))]
    _require(values, "speeds must not be empty")
    ordered = sorted(values)
    n = len(values)
    mean = sum(values) / n
    sd = (math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
          if n > 1 else 0.0)
    exceeding = [v for v in values if v > limit]
    return {
        "n": n, "mean_kmh": _round(mean, 3), "std_kmh": _round(sd, 3),
        "min_kmh": ordered[0], "max_kmh": ordered[-1],
        "percentiles_kmh": {f"p{int(p)}": _round(
            _quantile_sorted(ordered, p / 100), 3)
            for p in (15, 50, 85, 95)},
        "share_compliant": _round(1 - len(exceeding) / n),
        "share_exceeding": _round(len(exceeding) / n),
        "share_exceeding_by_10": _round(
            sum(1 for v in values if v > limit + 10) / n),
        "share_exceeding_by_20": _round(
            sum(1 for v in values if v > limit + 20) / n),
        "mean_excess_among_speeders_kmh": (
            None if not exceeding else _round(
                sum(v - limit for v in exceeding) / len(exceeding), 3)),
        "assumptions": "Empirical sample; check representativeness "
                       "(time, lane, platooning) before use.",
    }


def speed_enforcement_screen(*, speed_limit_kmh, mean_desired_kmh=None,
                             std_desired_kmh=10.0,
                             enforcement_before=0.0, enforcement_after=0.0,
                             camera_before=False, camera_after=False,
                             **kwargs):
    """Before/after enforcement screen incl. power-model risk index.

    Relative fatal/serious-injury indices scale as
    (mean_after/mean_before)**4 / **2 (Nilsson-style power model,
    applied to mean speed).  Indices only -- no crash counts.
    """
    before = speed_choice_distribution(
        speed_limit_kmh=speed_limit_kmh, mean_desired_kmh=mean_desired_kmh,
        std_desired_kmh=std_desired_kmh,
        enforcement_intensity=enforcement_before, camera=camera_before,
        **kwargs)
    after = speed_choice_distribution(
        speed_limit_kmh=speed_limit_kmh, mean_desired_kmh=mean_desired_kmh,
        std_desired_kmh=std_desired_kmh,
        enforcement_intensity=enforcement_after, camera=camera_after,
        **kwargs)
    ratio = after["mean_kmh"] / before["mean_kmh"]
    return {
        "before": before, "after": after,
        "mean_speed_change_kmh": _round(
            after["mean_kmh"] - before["mean_kmh"], 3),
        "p85_change_kmh": _round(after["percentiles_kmh"]["p85"]
                                 - before["percentiles_kmh"]["p85"], 3),
        "share_exceeding_change": _round(
            after["share_exceeding"] - before["share_exceeding"]),
        "relative_fatal_risk_index": _round(ratio ** 4),
        "relative_serious_injury_risk_index": _round(ratio ** 2),
        "assumptions": "Power-model relative-risk index on mean "
                       "speed (fatal ^4, serious ^2); not crash "
                       "prediction. Assumed enforcement response.",
    }


# ----------------------------------------------------------- gap acceptance
def _gap_params(driver_type, critical_gap_s, critical_gap_sd_s, follow_up_s):
    if driver_type is not None:
        _require(driver_type in DRIVER_TYPE_GAP_ASSUMPTIONS,
                 f"unknown driver_type {driver_type!r}; choose from "
                 f"{sorted(DRIVER_TYPE_GAP_ASSUMPTIONS)} or pass "
                 "critical_gap_s explicitly with driver_type=None")
        base = DRIVER_TYPE_GAP_ASSUMPTIONS[driver_type]
    else:
        _require(critical_gap_s is not None,
                 "pass driver_type or critical_gap_s")
        base = {"critical_gap_s": None, "critical_gap_sd_s": 0.8,
                "follow_up_s": 2.5}
    tc = _positive("critical_gap_s",
                   base["critical_gap_s"] if critical_gap_s is None
                   else critical_gap_s)
    sd = _positive("critical_gap_sd_s",
                   base["critical_gap_sd_s"] if critical_gap_sd_s is None
                   else critical_gap_sd_s)
    tf = _positive("follow_up_s",
                   base["follow_up_s"] if follow_up_s is None
                   else follow_up_s)
    return tc, sd, tf


def gap_acceptance_probability(gap_s, driver_type="typical", *,
                               critical_gap_s=None, critical_gap_sd_s=None):
    """P(accept gap) = Phi((gap - critical_gap) / sd).

    At gap == critical gap the probability is 0.5 by construction.
    """
    gap = _positive("gap_s", gap_s, allow_zero=True)
    tc, sd, _ = _gap_params(driver_type, critical_gap_s,
                            critical_gap_sd_s, None)
    return _round(_NORMAL.cdf((gap - tc) / sd))


def _parse_mix(driver_mix):
    if driver_mix is None:
        return {"typical": 1.0}
    _require(isinstance(driver_mix, dict) and driver_mix,
             "driver_mix must be a non-empty dict of type -> share")
    mix = {}
    for label, share in driver_mix.items():
        _require(label in DRIVER_TYPE_GAP_ASSUMPTIONS,
                 f"unknown driver type {label!r} in driver_mix")
        mix[label] = _share(f"driver_mix[{label!r}]", share)
    total = sum(mix.values())
    _require(abs(total - 1.0) < 1e-9,
             f"driver_mix shares must sum to 1 (got {total})")
    return mix


def gap_acceptance_by_type(gap_s, *, driver_mix=None):
    """Acceptance probability per behavioural segment + mix average."""
    gap = _positive("gap_s", gap_s, allow_zero=True)
    mix = _parse_mix(driver_mix)
    rows, weighted = [], 0.0
    for label, share in mix.items():
        p = gap_acceptance_probability(gap, label)
        weighted += share * p
        rows.append({"driver_type": label, "mix_share": share,
                     "critical_gap_s":
                         DRIVER_TYPE_GAP_ASSUMPTIONS[label]["critical_gap_s"],
                     "accept_probability": p,
                     "accepted_per_100_gaps": _round(100 * p, 3)})
    return {
        "gap_s": gap, "by_type": rows,
        "mix_accept_probability": _round(weighted),
        "mix_reject_probability": _round(1 - weighted),
        "accepted_per_100_gaps": _round(100 * weighted, 3),
        "assumptions": "Illustrative segment critical gaps; "
                       "behavioural segments, not demographics. "
                       "Calibrate with field gap data.",
    }


def minor_road_capacity_gap_acceptance(*, conflicting_flow_veh_h,
                                       driver_mix=None, demand_veh_h=None):
    """HCM-style minor-movement capacity from gap acceptance.

    c = q * exp(-q*tc/3600) / (1 - exp(-q*tf/3600)), with q the
    conflicting flow; q -> 0 gives 3600/tf.  For a mix, tc/tf are
    mix-weighted (headline) and per-segment capacities are also
    reported -- a queue of mixed drivers is not exactly either,
    so read the range.  Assumes Poisson conflicting flow.
    """
    q = _positive("conflicting_flow_veh_h", conflicting_flow_veh_h,
                  allow_zero=True)
    mix = _parse_mix(driver_mix)
    demand = (None if demand_veh_h is None
              else _positive("demand_veh_h", demand_veh_h, allow_zero=True))

    def capacity(tc, tf):
        if q == 0:
            return 3600.0 / tf
        return q * math.exp(-q * tc / 3600.0) / (
            1.0 - math.exp(-q * tf / 3600.0))

    tc_w = sum(s * DRIVER_TYPE_GAP_ASSUMPTIONS[t]["critical_gap_s"]
               for t, s in mix.items())
    tf_w = sum(s * DRIVER_TYPE_GAP_ASSUMPTIONS[t]["follow_up_s"]
               for t, s in mix.items())
    cap = capacity(tc_w, tf_w)
    result = {
        "conflicting_flow_veh_h": q,
        "weighted_critical_gap_s": _round(tc_w, 3),
        "weighted_follow_up_s": _round(tf_w, 3),
        "capacity_veh_h": _round(cap, 3),
        "capacity_by_type_veh_h": {
            t: _round(capacity(
                DRIVER_TYPE_GAP_ASSUMPTIONS[t]["critical_gap_s"],
                DRIVER_TYPE_GAP_ASSUMPTIONS[t]["follow_up_s"]), 3)
            for t in mix},
        "assumptions": "Exponential-headway capacity, illustrative "
                       "segment gaps; no platooning/two-stage crossing.",
    }
    if demand is not None:
        result["demand_veh_h"] = demand
        result["vc_ratio"] = _round(demand / cap) if cap > 0 else None
        result["status"] = ("oversaturated" if demand > cap else
                            "near_capacity" if demand > 0.85 * cap
                            else "within_capacity")
    return result


def critical_gap_raff(accepted_gaps_s, rejected_gaps_s):
    """Raff's-method critical gap from observed accepted/rejected gaps.

    The estimate is where cumulative accepted gaps (from below)
    cross cumulative rejected gaps (from above).  Inconsistent
    observations (a driver rejecting a larger gap than another
    accepted) are normal -- heterogeneity -- and their overlap is
    reported rather than treated as error.
    """
    accepted = sorted(_positive(f"accepted_gaps_s[{i}]", v, allow_zero=True)
                      for i, v in enumerate(_items("accepted_gaps_s",
                                                   accepted_gaps_s)))
    rejected = sorted(_positive(f"rejected_gaps_s[{i}]", v, allow_zero=True)
                      for i, v in enumerate(_items("rejected_gaps_s",
                                                   rejected_gaps_s)))
    _require(accepted and rejected,
             "need at least one accepted and one rejected gap")

    def imbalance(t):
        return (sum(1 for g in accepted if g <= t)
                - sum(1 for g in rejected if g > t))

    lo, hi = 0.0, max(accepted[-1], rejected[-1]) + 1.0
    for _ in range(80):  # stepwise function: bisection to the crossing
        mid = 0.5 * (lo + hi)
        if imbalance(mid) < 0:
            lo = mid
        else:
            hi = mid
    estimate = 0.5 * (lo + hi)
    overlap_low = max(accepted[0], 0.0)
    return {
        "critical_gap_s": _round(estimate, 3),
        "n_accepted": len(accepted), "n_rejected": len(rejected),
        "min_accepted_s": accepted[0], "max_rejected_s": rejected[-1],
        "inconsistent_overlap_s": _round(
            max(0.0, rejected[-1] - overlap_low), 3),
        "share_accepted_below_estimate": _round(
            sum(1 for g in accepted if g <= estimate) / len(accepted)),
        "share_rejected_above_estimate": _round(
            sum(1 for g in rejected if g > estimate) / len(rejected)),
        "assumptions": "Raff crossing of cumulative curves; assumes "
                       "a common critical gap -- heterogeneity shows "
                       "up as overlap.",
    }


# ---------------------------------------------------- pedestrian compliance
def pedestrian_signal_compliance(*, wait_time_s, crossing_width_m=10.0,
                                 conflicting_flow_veh_h=600.0,
                                 enforcement_intensity=0.0, countdown=False,
                                 shaded=False, temp_c=25.0, group_size=1,
                                 children_present=False):
    """Logistic compliance index at a signalised crossing.

    Assumed logit contributions (not fitted): intercept 1.6,
    -0.025/s of wait, +0.03/m crossing width, +0.0004 per veh/h of
    conflicting flow (capped at +0.8), +1.2 x enforcement, +0.35
    countdown display, +0.25 shade when temp > 35 C else a heat
    penalty of -0.02/C above 35 C unshaded, +0.5 children present,
    -0.05 per extra group member (capped at -0.3).  Compare
    interventions with :func:`pedestrian_compliance_screen`;
    calibrate the level with counts before quoting it.
    """
    wait = _positive("wait_time_s", wait_time_s, allow_zero=True)
    width = _positive("crossing_width_m", crossing_width_m)
    flow = _positive("conflicting_flow_veh_h", conflicting_flow_veh_h,
                     allow_zero=True)
    enforcement = _share("enforcement_intensity", enforcement_intensity)
    temp = _finite("temp_c", temp_c)
    group = _finite("group_size", group_size)
    _require(group == int(group) and group >= 1,
             "group_size must be a whole number >= 1")
    for name, flag in (("countdown", countdown), ("shaded", shaded),
                       ("children_present", children_present)):
        _require(isinstance(flag, bool), f"{name} must be a bool")
    heat = max(0.0, temp - 35.0)
    contributions = {
        "intercept": 1.6,
        "wait": -0.025 * wait,
        "crossing_width": 0.03 * width,
        "conflicting_flow": min(0.8, 0.0004 * flow),
        "enforcement": 1.2 * enforcement,
        "countdown": 0.35 if countdown else 0.0,
        "shade_or_heat": (0.25 if shaded and heat > 0 else
                          -0.02 * heat if not shaded else 0.0),
        "children_present": 0.5 if children_present else 0.0,
        "group": -min(0.3, 0.05 * (int(group) - 1)),
    }
    logit = sum(contributions.values())
    p = _sigmoid(logit)
    return {
        "compliance_probability": _round(p),
        "violation_probability": _round(1 - p),
        "violations_per_100_pedestrians": _round(100 * (1 - p), 3),
        "logit": _round(logit),
        "contributions": {k: _round(v) for k, v in contributions.items()},
        "risk_band": ("high" if p < 0.5 else "moderate" if p < 0.75
                      else "low"),
        "assumptions": "Assumed logistic coefficients, not fitted; "
                       "use intervention differences, calibrate level.",
    }


def pedestrian_compliance_screen(baseline, interventions, *,
                                 pedestrians_per_day=None):
    """Rank crossing interventions against a baseline parameter set.

    ``baseline`` is a kwargs dict for
    :func:`pedestrian_signal_compliance`; each intervention is
    ``{"name": ..., "overrides": {...}, "cost_sar": optional}``.
    Cost-effectiveness is SAR per violation avoided per day (cost
    treated as one-off against one day -- annualise before
    comparing with other schemes).
    """
    _require(isinstance(baseline, dict), "baseline must be a dict")
    base = pedestrian_signal_compliance(**baseline)
    peds = (None if pedestrians_per_day is None else _positive(
        "pedestrians_per_day", pedestrians_per_day, allow_zero=True))
    rows = []
    for label, item in _named_entries("interventions", interventions,
                                      required=("overrides",)):
        _require(isinstance(item["overrides"], dict),
                 f"intervention {label} overrides must be a dict")
        result = pedestrian_signal_compliance(
            **{**baseline, **item["overrides"]})
        gain = result["compliance_probability"] \
            - base["compliance_probability"]
        avoided = None if peds is None else gain * peds
        cost = (None if item.get("cost_sar") is None else _positive(
            f"intervention {label} cost_sar", item["cost_sar"],
            allow_zero=True))
        rows.append({
            "name": label,
            "compliance_probability": result["compliance_probability"],
            "compliance_gain": _round(gain),
            "violations_avoided_per_day": (
                None if avoided is None else _round(avoided, 3)),
            "cost_sar": cost,
            "cost_per_violation_avoided_sar": (
                None if cost is None or not avoided or avoided <= 0
                else _round(cost / avoided, 3)),
        })
    rows.sort(key=lambda r: -r["compliance_gain"])
    return {
        "baseline_compliance_probability": base["compliance_probability"],
        "interventions_ranked_by_gain": rows,
        "best_intervention": rows[0]["name"] if rows else None,
        "assumptions": "Assumed compliance coefficients; one-off cost "
                       "vs one day of avoided violations.",
    }


# ------------------------------------------------------------------- nudges
def nudge_effect_screen(*, baseline_rate, nudges, population):
    """Screen behavioural nudges: reach, capped effect, cost, uncertainty.

    Each nudge dict: ``name``, exactly one of ``effect_pp``
    (percentage-point change among those reached) or
    ``relative_effect`` (fractional change in the rate among those
    reached), ``reach_share`` in [0, 1], optional ``cost_sar`` and
    ``evidence_quality`` in {"low", "medium", "high"} (default
    "low").  Overall rate = baseline + reach x effect, capped to
    [0, 1] with the cap flagged; uncertainty bands scale the
    effect by +/-75/40/20% by evidence quality (assumed).
    """
    baseline = _share("baseline_rate", baseline_rate)
    pop = _positive("population", population, allow_zero=True)
    rows = []
    for label, n in _named_entries("nudges", nudges):
        has_pp = n.get("effect_pp") is not None
        has_rel = n.get("relative_effect") is not None
        _require(has_pp != has_rel,
                 f"nudge {label} needs exactly one of effect_pp / "
                 "relative_effect")
        reach = _share(f"nudge {label} reach_share",
                       n.get("reach_share", 1.0))
        effect = (_finite(f"nudge {label} effect_pp", n["effect_pp"]) / 100.0
                  if has_pp else baseline * _finite(
                      f"nudge {label} relative_effect",
                      n["relative_effect"]))
        quality = n.get("evidence_quality", "low")
        _require(quality in _EVIDENCE_UNCERTAINTY,
                 f"nudge {label} evidence_quality must be one of "
                 f"{sorted(_EVIDENCE_UNCERTAINTY)}")
        cost = (None if n.get("cost_sar") is None else _positive(
            f"nudge {label} cost_sar", n["cost_sar"], allow_zero=True))

        def outcome(eff):
            raw = baseline + reach * eff
            capped = min(1.0, max(0.0, raw))
            return capped, pop * (capped - baseline), capped != raw

        new_rate, additional, capped = outcome(effect)
        band = _EVIDENCE_UNCERTAINTY[quality]
        _, additional_low, _ = outcome(effect * (1 - band))
        _, additional_high, _ = outcome(effect * (1 + band))
        rows.append({
            "name": label, "reach_share": reach,
            "effect_pp_among_reached": _round(effect * 100, 3),
            "new_rate": _round(new_rate),
            "rate_capped": capped,
            "additional_adopters": _round(additional, 3),
            "additional_adopters_low": _round(
                min(additional_low, additional_high), 3),
            "additional_adopters_high": _round(
                max(additional_low, additional_high), 3),
            "cost_sar": cost,
            "cost_per_additional_adopter_sar": (
                None if cost is None or additional <= 0
                else _round(cost / additional, 3)),
            "evidence_quality": quality,
        })
    ranked = sorted(
        rows, key=lambda r: (r["cost_per_additional_adopter_sar"] is None,
                             r["cost_per_additional_adopter_sar"] or 0.0))
    return {
        "baseline_rate": baseline, "population": pop,
        "nudges": rows,
        "ranked_by_cost_effectiveness": [r["name"] for r in ranked],
        "assumptions": "Caller-supplied effects; assumed uncertainty "
                       "bands by evidence quality; no decay/transfer "
                       "guarantee. Pilot before scaling.",
    }


def nudge_trial_sample_size(*, baseline_rate, effect_pp=None,
                            target_rate=None, power=0.80,
                            confidence=0.95):
    """Per-group n to detect a rate change (two-proportion, normal approx).

    Supply exactly one of ``effect_pp`` / ``target_rate``.  No
    clustering/design effect -- inflate if randomising by site/day.
    """
    baseline = _share("baseline_rate", baseline_rate)
    _require(0 < baseline < 1, "baseline_rate must be in (0, 1) here")
    _require((effect_pp is None) != (target_rate is None),
             "supply exactly one of effect_pp / target_rate")
    target = (_share("target_rate", target_rate) if target_rate is not None
              else baseline + _finite("effect_pp", effect_pp) / 100.0)
    _require(0 < target < 1, "target rate must be in (0, 1)")
    _require(abs(target - baseline) > 1e-12,
             "target rate must differ from baseline")
    power = _share("power", power)
    _require(0.5 < power < 1, "power must be in (0.5, 1)")
    confidence = _share("confidence", confidence)
    _require(0.5 < confidence < 1, "confidence must be in (0.5, 1)")
    z_alpha = _NORMAL.inv_cdf(0.5 + confidence / 2.0)
    z_beta = _NORMAL.inv_cdf(power)
    pooled = 0.5 * (baseline + target)
    numerator = (z_alpha * math.sqrt(2 * pooled * (1 - pooled))
                 + z_beta * math.sqrt(baseline * (1 - baseline)
                                      + target * (1 - target))) ** 2
    n = numerator / (target - baseline) ** 2
    return {
        "baseline_rate": baseline, "target_rate": _round(target),
        "effect_pp": _round((target - baseline) * 100, 3),
        "n_per_group": math.ceil(n),
        "n_total": 2 * math.ceil(n),
        "power": power, "confidence": confidence,
        "assumptions": "Two-proportion normal approximation, equal "
                       "groups, no clustering/design effect.",
    }
