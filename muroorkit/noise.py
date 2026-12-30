"""Traffic-noise screening -- Leq, barriers, horns, sensitive receptors.

Preliminary / educational estimates, in the spirit of the rest of
MuroorKit: every reference level, speed coefficient, ground factor,
surface adjustment, heavy-vehicle equivalence, barrier cap, horn
level and receptor screen below is a *stated assumption* to
calibrate with local measurement (sound-level surveys at the
receptor, classified counts and speed surveys on the road, horn
counts in the sensitive period), not a design standard and not an
official specification of any Saudi authority.  In particular the
mosque / school / hospital / residential / office screens in
:data:`RECEPTOR_NOISE_SCREEN` are placeholders chosen so the
arithmetic is transparent and replaceable -- the governing
requirement, where one exists, is an input to pass in
(``outdoor_screen_db`` / ``indoor_screen_db``), not a number
asserted here.  No road, mosque or school in any Saudi city is
described anywhere in this module; all such numbers are inputs.

Saudi context that motivates the screens: arterial and ring roads
passing mosques and schools whose sensitive periods (prayer,
lessons, examinations) are short and predictable, so an hourly Leq
that looks acceptable on a daily average can still land exactly on
the period that matters; horn use concentrated at congested
junctions and school / mosque gates at drop-off and prayer peaks,
which an Leq dilutes but occupants hear as individual events; and
noise barriers proposed along urban expressways, where a gap for an
access or a barrier that does not break the line of sight quietly
removes most of the benefit the height was bought for.

How this composes with neighbours: emissions and air quality are in
:mod:`muroorkit.emissions`, mosque Friday-peak parking and gate
operations in :mod:`muroorkit.mosque` / :mod:`muroorkit.mosque2`,
school travel in :mod:`muroorkit.school`, and vibration at fragile
fabric in :mod:`muroorkit.heritage`; here the question is the
acoustic one -- how loud, what would a barrier actually buy, how
much of it is horns, and does the receptor screen pass.

Units are explicit in argument names.  Levels are dB(A) unless a
name says otherwise, and decibels are never added arithmetically:
combined levels are energetic sums, ``10*log10(sum(10**(L/10)))``,
so two equal sources are +3.01 dB, not double.  Shares are
fractions in [0, 1], not percent.  Pure standard library.
"""
import math

__all__ = [
    "SURFACE_NOISE_ADJUSTMENT_DB",
    "GROUND_ATTENUATION_DB_PER_DECADE",
    "RECEPTOR_NOISE_SCREEN",
    "combine_noise_levels",
    "time_weighted_leq",
    "traffic_leq",
    "noise_setback_needed",
    "barrier_insertion_loss",
    "barrier_height_needed",
    "horn_noise",
    "horn_budget",
    "sensitive_receptor_screen",
    "sensitive_receptor_road_screen",
]

# Stated surface adjustments (dB) relative to dense asphalt.
# Placeholders for a local pass-by survey: porous surfacing is the
# usual quiet option, concrete joints and setts / cobbles the loud
# ones, and the adjustment fades as the surface ages and clogs --
# which is why it is an input-sized number here, not a promise.
SURFACE_NOISE_ADJUSTMENT_DB = {
    "porous_asphalt": -3.0,
    "dense_asphalt": 0.0,
    "concrete": 2.0,
    "sett_or_cobble": 4.0,
}

# Stated distance attenuation for a traffic line source, as the
# coefficient of log10(distance ratio): hard ground (paving, water,
# dense urban frontage) spreads cylindrically at 10 dB per decade
# of distance (3.01 dB per doubling); soft ground (grass, sand,
# planting) absorbs more, screened here at 15 dB per decade
# (4.52 dB per doubling).  Buildings, cuttings and reflections can
# move a real street well outside this range in either direction.
GROUND_ATTENUATION_DB_PER_DECADE = {
    "hard": 10.0,
    "mixed": 12.5,
    "soft": 15.0,
}

# Stated screening levels (dB(A)) by receptor type: an outdoor
# level at the facade / yard and an indoor level in the sensitive
# room, plus the period the screen is meant to protect.  These are
# placeholders for comparing options, NOT standards or limits: a
# real assessment uses the governing requirement, passed in via
# outdoor_screen_db / indoor_screen_db.
RECEPTOR_NOISE_SCREEN = {
    "mosque": {
        "outdoor_screen_db": 55.0,
        "indoor_screen_db": 40.0,
        "sensitive_period": "prayer_periods",
    },
    "school": {
        "outdoor_screen_db": 55.0,
        "indoor_screen_db": 35.0,
        "sensitive_period": "lesson_and_examination_hours",
    },
    "hospital": {
        "outdoor_screen_db": 55.0,
        "indoor_screen_db": 35.0,
        "sensitive_period": "day_and_night_rest",
    },
    "residential": {
        "outdoor_screen_db": 60.0,
        "indoor_screen_db": 40.0,
        "sensitive_period": "evening_and_night",
    },
    "office": {
        "outdoor_screen_db": 65.0,
        "indoor_screen_db": 45.0,
        "sensitive_period": "working_hours",
    },
}


# ---------------------------------------------------------------- helpers
def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(name, value):
    _require(isinstance(value, (int, float))
             and not isinstance(value, bool) and math.isfinite(value),
             f"{name} must be a finite number")
    return float(value)


def _positive(name, value):
    number = _finite(name, value)
    _require(number > 0, f"{name} must be > 0")
    return number


def _nonnegative(name, value):
    number = _finite(name, value)
    _require(number >= 0, f"{name} must be >= 0")
    return number


def _whole(name, value, minimum=0):
    number = _finite(name, value)
    _require(number == int(number) and number >= minimum,
             f"{name} must be a whole number >= {minimum}")
    return int(number)


def _share(name, value, allow_zero=True):
    number = _finite(name, value)
    _require(number >= 0 if allow_zero else number > 0,
             f"{name} must be {'>= 0' if allow_zero else '> 0'} "
             "(a fraction, not %)")
    _require(number <= 1, f"{name} must be <= 1 (a fraction, not %)")
    return number


def _ceil_to(value, digits):
    """Round a *needed* quantity up, so feeding it back still works."""
    factor = 10 ** digits
    return math.ceil(value * factor - 1e-9) / factor


def _floor_to(value, digits):
    """Round an *allowable* quantity down, so feeding it back works."""
    factor = 10 ** digits
    return math.floor(value * factor + 1e-9) / factor


def _energy(level_db):
    return 10.0 ** (level_db / 10.0)


def _combine(levels):
    """Energetic sum of the non-None levels, or None if there are none."""
    present = [level for level in levels if level is not None]
    if not present:
        return None
    return 10.0 * math.log10(sum(_energy(level) for level in present))


def _level_below_total(total_db, other_db):
    """Level that, combined with ``other_db``, gives ``total_db``.

    Returns None when the other source alone already reaches the
    total: no reduction of this source can then meet the target,
    and pretending otherwise is how mitigation gets oversold.
    """
    if other_db is None:
        return total_db
    remaining = _energy(total_db) - _energy(other_db)
    if remaining <= 0:
        return None
    return 10.0 * math.log10(remaining)


def _band(level_db):
    if level_db is None:
        return "no_source"
    if level_db < 55.0:
        return "low"
    if level_db < 65.0:
        return "moderate"
    if level_db < 75.0:
        return "high"
    return "very_high"


# ------------------------------------------------------------- level maths
def combine_noise_levels(levels_db):
    """Energetic (not arithmetic) sum of simultaneous noise levels.

    Decibels are logarithmic: two equal 60 dB sources combine to
    63.01 dB, a source 10 dB below another adds only 0.41 dB, and
    a source 20 dB below adds 0.04 dB -- which is why removing the
    quieter of two sources barely moves the total, and why the
    loudest source is almost always the one to treat.  ``None``
    entries are ignored (an absent source), so a caller can pass
    ``[traffic, horn_or_none, background_or_none]`` directly; an
    empty or all-``None`` list raises, because silence has no
    level and returning 0 dB for it would be a fabrication.
    """
    _require(isinstance(levels_db, (list, tuple)),
             "levels_db must be a list or tuple of levels")
    levels = [None if level is None
              else _finite("levels_db entry", level)
              for level in levels_db]
    combined = _combine(levels)
    _require(combined is not None,
             "levels_db must contain at least one level")
    present = [level for level in levels if level is not None]
    loudest = max(present)
    return {
        "levels_db": present,
        "sources": len(present),
        "combined_db": round(combined, 2),
        "loudest_db": loudest,
        "increase_over_loudest_db": round(combined - loudest, 2),
        "rating": _band(combined),
        "screening_only": True,
    }


def time_weighted_leq(levels_db, durations_min):
    """Leq over a period made of sub-periods at different levels.

    Energy-averages the levels weighted by duration: one loud hour
    dominates a quiet day exactly as much as its energy says it
    should, which is why a Friday prayer peak or a school drop-off
    hour must be screened as its own period and not dissolved into
    a 24-hour average.  Durations are minutes (any consistent unit
    works arithmetically, but the name states the expected one);
    they must match the levels in length and each be positive.
    Also reports the loudest sub-period's share of the total
    energy -- if one sub-period carries most of the energy, that
    sub-period is the problem, whatever the average says.
    """
    _require(isinstance(levels_db, (list, tuple))
             and isinstance(durations_min, (list, tuple)),
             "levels_db and durations_min must be lists or tuples")
    _require(len(levels_db) == len(durations_min) and levels_db,
             "levels_db and durations_min must be the same "
             "non-empty length")
    levels = [_finite("levels_db entry", level)
              for level in levels_db]
    durations = [_positive("durations_min entry", duration)
                 for duration in durations_min]
    total_min = sum(durations)
    energies = [duration * _energy(level)
                for level, duration in zip(levels, durations)]
    leq = 10.0 * math.log10(sum(energies) / total_min)
    loudest_index = max(range(len(levels)), key=lambda i: levels[i])
    return {
        "levels_db": levels,
        "durations_min": durations,
        "total_duration_min": round(total_min, 2),
        "leq_db": round(leq, 2),
        "loudest_level_db": levels[loudest_index],
        "loudest_period_index": loudest_index,
        "loudest_period_energy_share": round(
            energies[loudest_index] / sum(energies), 4),
        "rating": _band(leq),
        "screening_only": True,
    }


# ---------------------------------------------------------------- traffic
def _traffic_inputs(surface_type, ground_type, heavy_share,
                    gradient_percent, background_leq_db,
                    reference_leq_db, reference_volume_veh_per_h,
                    reference_speed_kmh, reference_distance_m,
                    speed_coefficient_db, heavy_equivalence,
                    gradient_db_per_percent,
                    barrier_insertion_loss_db):
    _require(isinstance(surface_type, str)
             and surface_type in SURFACE_NOISE_ADJUSTMENT_DB,
             f"surface_type must be one of "
             f"{tuple(SURFACE_NOISE_ADJUSTMENT_DB)}")
    _require(isinstance(ground_type, str)
             and ground_type in GROUND_ATTENUATION_DB_PER_DECADE,
             f"ground_type must be one of "
             f"{tuple(GROUND_ATTENUATION_DB_PER_DECADE)}")
    return {
        "heavy_share": _share("heavy_share", heavy_share),
        "gradient_percent": _finite("gradient_percent",
                                    gradient_percent),
        "background_leq_db": (
            None if background_leq_db is None
            else _finite("background_leq_db", background_leq_db)),
        "reference_leq_db": _finite("reference_leq_db",
                                    reference_leq_db),
        "reference_volume_veh_per_h": _positive(
            "reference_volume_veh_per_h", reference_volume_veh_per_h),
        "reference_speed_kmh": _positive("reference_speed_kmh",
                                         reference_speed_kmh),
        "reference_distance_m": _positive("reference_distance_m",
                                          reference_distance_m),
        "speed_coefficient_db": _positive("speed_coefficient_db",
                                          speed_coefficient_db),
        "heavy_equivalence": _positive("heavy_equivalence",
                                       heavy_equivalence),
        "gradient_db_per_percent": _nonnegative(
            "gradient_db_per_percent", gradient_db_per_percent),
        "barrier_insertion_loss_db": _nonnegative(
            "barrier_insertion_loss_db", barrier_insertion_loss_db),
    }


def _traffic_level(volume, speed, distance, surface_type, ground_type,
                   inputs):
    """Traffic Leq (before barrier/background) and its components."""
    volume_term = 10.0 * math.log10(
        volume / inputs["reference_volume_veh_per_h"])
    speed_term = inputs["speed_coefficient_db"] * math.log10(
        speed / inputs["reference_speed_kmh"])
    heavy_factor = ((1.0 - inputs["heavy_share"])
                    + inputs["heavy_share"]
                    * inputs["heavy_equivalence"])
    heavy_term = 10.0 * math.log10(heavy_factor)
    distance_term = -GROUND_ATTENUATION_DB_PER_DECADE[ground_type] \
        * math.log10(distance / inputs["reference_distance_m"])
    surface_term = SURFACE_NOISE_ADJUSTMENT_DB[surface_type]
    gradient_term = (inputs["gradient_db_per_percent"]
                     * max(0.0, inputs["gradient_percent"]))
    level = (inputs["reference_leq_db"] + volume_term + speed_term
             + heavy_term + distance_term + surface_term
             + gradient_term)
    return level, {
        "volume_term_db": volume_term,
        "speed_term_db": speed_term,
        "heavy_term_db": heavy_term,
        "distance_term_db": distance_term,
        "surface_term_db": surface_term,
        "gradient_term_db": gradient_term,
        "heavy_factor": heavy_factor,
    }


def traffic_leq(volume_veh_per_h, speed_kmh, distance_m,
                heavy_share=0.0, surface_type="dense_asphalt",
                ground_type="hard", gradient_percent=0.0,
                background_leq_db=None, barrier_insertion_loss_db=0.0,
                reference_leq_db=65.0,
                reference_volume_veh_per_h=1000.0,
                reference_speed_kmh=50.0, reference_distance_m=15.0,
                speed_coefficient_db=25.0, heavy_equivalence=10.0,
                gradient_db_per_percent=0.5, l10_offset_db=3.0):
    """Screen hourly traffic-noise Leq at a receptor.

    The stated model is a transparent correction chain on a
    reference level, not a propagation calculation: a reference
    Leq (default 65 dB(A) for 1,000 veh/h at 50 km/h, 15 m from the
    traffic line, no heavy vehicles, dense asphalt, hard ground,
    level road -- a placeholder to replace with a measured level
    on a comparable road) plus

    * volume: ``10*log10(Q / Q_ref)`` -- doubling traffic is
      +3.01 dB, halving it -3.01 dB, which is why traffic reduction
      alone is a weak noise lever;
    * speed: ``speed_coefficient_db * log10(v / v_ref)`` (default
      coefficient 25, so doubling speed is +7.53 dB and halving it
      -7.53 dB -- speed is the strong lever; below roughly
      30 km/h engine and acceleration noise flatten this in
      reality, which the screen does not model, so do not claim
      the full benefit of very low speeds without measuring);
    * heavy vehicles: traffic is converted to equivalent light
      vehicles, ``Q * ((1-h) + h * heavy_equivalence)`` (default
      equivalence 10, so 10 % heavy is a factor 1.9, +2.79 dB --
      a small heavy share on a night-time road is not small
      acoustically);
    * distance: line-source spreading over the stated ground
      (see :data:`GROUND_ATTENUATION_DB_PER_DECADE`);
      ``distance_m`` is from the nearest traffic line to the
      receptor facade, not from the road centreline;
    * surface and uphill gradient adjustments (stated values in
      :data:`SURFACE_NOISE_ADJUSTMENT_DB`; gradient counts uphill
      only, at ``gradient_db_per_percent`` per percent).

    ``barrier_insertion_loss_db`` (from
    :func:`barrier_insertion_loss`) is subtracted from the traffic
    level only, and ``background_leq_db`` -- everything that is not
    this road -- is then combined energetically, so a barrier
    cannot claim credit against noise it does not block.
    ``l10_approx_db`` adds a stated offset (default +3 dB) as a
    crude L10 proxy for steadier flows.  Zero volume is honest:
    the traffic level is ``None`` and the combined level is the
    background alone (or ``None`` with no background), never an
    invented quiet-road number.  Sensitivities for doubling
    volume, doubling distance and halving speed are always
    reported, because their relative size is usually the decision.
    """
    volume = _nonnegative("volume_veh_per_h", volume_veh_per_h)
    speed = _positive("speed_kmh", speed_kmh)
    distance = _positive("distance_m", distance_m)
    inputs = _traffic_inputs(
        surface_type, ground_type, heavy_share, gradient_percent,
        background_leq_db, reference_leq_db,
        reference_volume_veh_per_h, reference_speed_kmh,
        reference_distance_m, speed_coefficient_db, heavy_equivalence,
        gradient_db_per_percent, barrier_insertion_loss_db)
    l10_offset = _nonnegative("l10_offset_db", l10_offset_db)
    background = inputs["background_leq_db"]
    barrier_il = inputs["barrier_insertion_loss_db"]
    ground_coeff = GROUND_ATTENUATION_DB_PER_DECADE[ground_type]

    base = {
        "volume_veh_per_h": volume,
        "speed_kmh": speed,
        "distance_m": distance,
        "heavy_share": inputs["heavy_share"],
        "surface_type": surface_type,
        "ground_type": ground_type,
        "gradient_percent": inputs["gradient_percent"],
        "background_leq_db": background,
        "barrier_insertion_loss_db": barrier_il,
        "reference_leq_db": inputs["reference_leq_db"],
        "screening_only": True,
    }
    if volume == 0:
        return {**base,
                "equivalent_volume_veh_per_h": 0.0,
                "traffic_leq_db": None,
                "traffic_leq_after_barrier_db": None,
                "combined_leq_db": (round(background, 2)
                                    if background is not None
                                    else None),
                "l10_approx_db": None,
                "components_db": None,
                "leq_if_volume_doubled_db": None,
                "leq_if_distance_doubled_db": None,
                "leq_if_speed_halved_db": None,
                "rating": ("background_only"
                           if background is not None
                           else "no_traffic_no_background")}
    level, components = _traffic_level(
        volume, speed, distance, surface_type, ground_type, inputs)
    after_barrier = level - barrier_il
    combined = _combine([after_barrier, background])
    return {**base,
            "equivalent_volume_veh_per_h": round(
                volume * components["heavy_factor"], 2),
            "traffic_leq_db": round(level, 2),
            "traffic_leq_after_barrier_db": round(after_barrier, 2),
            "combined_leq_db": round(combined, 2),
            "l10_approx_db": round(after_barrier + l10_offset, 2),
            "components_db": {
                key: round(value, 2) + 0.0
                for key, value in components.items()
                if key != "heavy_factor"},
            "leq_if_volume_doubled_db": round(
                after_barrier + 10.0 * math.log10(2.0), 2),
            "leq_if_distance_doubled_db": round(
                after_barrier - ground_coeff * math.log10(2.0), 2),
            "leq_if_speed_halved_db": round(
                after_barrier
                - inputs["speed_coefficient_db"] * math.log10(2.0), 2),
            "rating": _band(combined)}


def noise_setback_needed(volume_veh_per_h, speed_kmh, target_leq_db,
                         current_distance_m=None,
                         max_available_setback_m=None,
                         heavy_share=0.0, surface_type="dense_asphalt",
                         ground_type="hard", gradient_percent=0.0,
                         background_leq_db=None,
                         barrier_insertion_loss_db=0.0,
                         reference_leq_db=65.0,
                         reference_volume_veh_per_h=1000.0,
                         reference_speed_kmh=50.0,
                         reference_distance_m=15.0,
                         speed_coefficient_db=25.0,
                         heavy_equivalence=10.0,
                         gradient_db_per_percent=0.5):
    """Inverse traffic-noise screen: setback, volume or speed that fits.

    Solves :func:`traffic_leq` three ways against a stated target
    for the *combined* level, because a receptor usually cannot
    move and the honest answer is which lever is left:

    * ``setback_needed_m`` -- distance from the traffic line at
      which the combined level just meets the target (rounded up
      to 0.1 m, so feeding it back into :func:`traffic_leq`
      passes).  Distance is a weak lever on hard ground
      (3.01 dB per doubling), so the setback for a busy arterial
      is often further than the plot -- that is the finding, not
      an error;
    * with ``current_distance_m``, ``max_volume_at_current_distance``
      (whole veh/h, rounded down) and
      ``max_speed_at_current_distance_kmh`` (rounded down to
      0.1 km/h) -- the traffic or speed the existing facade can
      accept.  A maximum speed in single figures means speed alone
      cannot fix it in practice, however clean the arithmetic;
    * with ``max_available_setback_m``, whether setback alone can
      solve it within the land available.

    If the background alone already reaches the target, no setback
    from *this* road can meet it: ``feasible`` is False and the
    setback is ``None``, rather than a distance through the next
    district.  All coefficients are the stated placeholders of
    :func:`traffic_leq`; calibrate with measurement before acting.
    """
    volume = _positive("volume_veh_per_h", volume_veh_per_h)
    speed = _positive("speed_kmh", speed_kmh)
    target = _finite("target_leq_db", target_leq_db)
    current = (None if current_distance_m is None
               else _positive("current_distance_m", current_distance_m))
    available = (None if max_available_setback_m is None
                 else _positive("max_available_setback_m",
                                max_available_setback_m))
    inputs = _traffic_inputs(
        surface_type, ground_type, heavy_share, gradient_percent,
        background_leq_db, reference_leq_db,
        reference_volume_veh_per_h, reference_speed_kmh,
        reference_distance_m, speed_coefficient_db, heavy_equivalence,
        gradient_db_per_percent, barrier_insertion_loss_db)
    background = inputs["background_leq_db"]
    barrier_il = inputs["barrier_insertion_loss_db"]
    ground_coeff = GROUND_ATTENUATION_DB_PER_DECADE[ground_type]

    required_traffic = _level_below_total(target, background)
    if current is None:
        traffic_current = combined_current = None
        max_volume = max_speed = None
    else:
        level_current, _ = _traffic_level(
            volume, speed, current, surface_type, ground_type, inputs)
        traffic_current = level_current - barrier_il
        combined_current = _combine([traffic_current, background])
        if required_traffic is None:
            max_volume = max_speed = None
        else:
            max_volume = math.floor(
                volume * 10.0 ** ((required_traffic - traffic_current)
                                  / 10.0) + 1e-9)
            max_speed = _floor_to(
                speed * 10.0 ** (
                    (required_traffic - traffic_current)
                    / inputs["speed_coefficient_db"]), 1)
    base = {
        "volume_veh_per_h": volume,
        "speed_kmh": speed,
        "target_leq_db": target,
        "background_leq_db": background,
        "barrier_insertion_loss_db": barrier_il,
        "ground_type": ground_type,
        "required_traffic_leq_db": (
            round(required_traffic, 2)
            if required_traffic is not None else None),
        "current_distance_m": current,
        "traffic_leq_at_current_distance_db": (
            round(traffic_current, 2)
            if traffic_current is not None else None),
        "combined_leq_at_current_distance_db": (
            round(combined_current, 2)
            if combined_current is not None else None),
        "max_volume_at_current_distance_veh_per_h": max_volume,
        "max_speed_at_current_distance_kmh": max_speed,
        "max_available_setback_m": available,
        "screening_only": True,
    }
    if required_traffic is None:
        return {**base,
                "feasible": False,
                "setback_needed_m": None,
                "additional_setback_needed_m": None,
                "setback_alone_suffices": False,
                "rating": "background_alone_reaches_target"}
    level_at_reference, _ = _traffic_level(
        volume, speed, inputs["reference_distance_m"], surface_type,
        ground_type, inputs)
    traffic_at_reference = level_at_reference - barrier_il
    setback_exact = inputs["reference_distance_m"] * 10.0 ** (
        (traffic_at_reference - required_traffic) / ground_coeff)
    setback_needed = _ceil_to(setback_exact, 1)
    setback_suffices = (None if available is None
                        else bool(setback_needed <= available + 1e-9))
    if current is not None and combined_current <= target + 1e-9:
        rating = "already_meets_target"
    elif setback_suffices is False:
        rating = "setback_not_available_change_speed_volume_or_barrier"
    elif available is not None:
        rating = "setback_alone_suffices"
    else:
        rating = "setback_calculated"
    return {**base,
            "feasible": True,
            "setback_needed_m": setback_needed,
            "additional_setback_needed_m": (
                None if current is None
                else round(max(0.0, setback_needed - current), 1)),
            "setback_alone_suffices": setback_suffices,
            "rating": rating}


# ---------------------------------------------------------------- barriers
def _barrier_geometry(source_height_m, receptor_height_m,
                      source_to_barrier_m, barrier_to_receptor_m,
                      frequency_hz, speed_of_sound_m_s,
                      max_insertion_loss_db, gap_share):
    return {
        "source_height_m": _nonnegative("source_height_m",
                                        source_height_m),
        "receptor_height_m": _nonnegative("receptor_height_m",
                                          receptor_height_m),
        "source_to_barrier_m": _positive("source_to_barrier_m",
                                         source_to_barrier_m),
        "barrier_to_receptor_m": _positive("barrier_to_receptor_m",
                                           barrier_to_receptor_m),
        "frequency_hz": _positive("frequency_hz", frequency_hz),
        "speed_of_sound_m_s": _positive("speed_of_sound_m_s",
                                        speed_of_sound_m_s),
        "max_insertion_loss_db": _positive("max_insertion_loss_db",
                                            max_insertion_loss_db),
        "gap_share": _share("gap_share", gap_share),
    }


def _barrier_il(height, geometry):
    """(effective IL, raw IL, path difference, Fresnel number, LOS)."""
    d1 = geometry["source_to_barrier_m"]
    d2 = geometry["barrier_to_receptor_m"]
    source_h = geometry["source_height_m"]
    receptor_h = geometry["receptor_height_m"]
    los_height = source_h + (receptor_h - source_h) * d1 / (d1 + d2)
    path_over = (math.hypot(d1, height - source_h)
                 + math.hypot(d2, height - receptor_h))
    direct = math.hypot(d1 + d2, receptor_h - source_h)
    path_difference = path_over - direct
    wavelength = (geometry["speed_of_sound_m_s"]
                  / geometry["frequency_hz"])
    fresnel = 2.0 * path_difference / wavelength
    if height <= los_height:
        raw = 0.0
    else:
        raw = min(geometry["max_insertion_loss_db"],
                  10.0 * math.log10(3.0 + 20.0 * fresnel))
    gap = geometry["gap_share"]
    effective = -10.0 * math.log10(
        (1.0 - gap) * 10.0 ** (-raw / 10.0) + gap)
    return effective, raw, path_difference, fresnel, los_height


def barrier_insertion_loss(barrier_height_m, source_to_barrier_m,
                           barrier_to_receptor_m,
                           source_height_m=0.5, receptor_height_m=1.5,
                           frequency_hz=500.0, speed_of_sound_m_s=343.0,
                           max_insertion_loss_db=15.0, gap_share=0.0,
                           level_without_barrier_db=None,
                           reflected_increase_db=0.0):
    """Screen a noise barrier's insertion loss from its geometry.

    The stated model is the classic thin-screen diffraction screen:
    the barrier forces sound over its top, lengthening the path by
    ``delta`` (source-to-top plus top-to-receptor, minus the direct
    path); the Fresnel number ``N = 2*delta/lambda`` at a stated
    representative frequency (default 500 Hz, where much traffic
    energy sits) gives a Maekawa-style insertion loss
    ``10*log10(3 + 20*N)``, capped at ``max_insertion_loss_db``
    (default 15 dB -- a single roadside barrier claiming more than
    that in a screen is claiming the flanking paths, ground
    reflections and finite length do not exist).

    Three honest failure modes are built in.  A barrier that does
    not break the line of sight from source (default 0.5 m, tyre /
    engine height) to receptor (default 1.5 m, ground-floor ear;
    raise it for upper floors, which is where barriers fail) is
    screened at 0 dB, however expensive it was.  ``gap_share`` --
    the fraction of the barrier line that is open (accesses,
    junctions, damaged panels, the ends of a too-short barrier) --
    leaks energy straight through: a 10 % gap caps the effective
    loss near 10 dB and a 1 % gap near 20 dB, whatever the height.
    And ``reflected_increase_db`` lets a reflective barrier's
    penalty on the opposite side of the road be stated rather
    than discovered by the neighbours.

    With ``level_without_barrier_db`` the screened level with the
    barrier is reported.  Insertion loss applies to the road
    behind the barrier only -- combine it with background and
    other sources energetically (see :func:`traffic_leq`), never
    subtract it from a total that includes them.
    """
    height = _nonnegative("barrier_height_m", barrier_height_m)
    geometry = _barrier_geometry(
        source_height_m, receptor_height_m, source_to_barrier_m,
        barrier_to_receptor_m, frequency_hz, speed_of_sound_m_s,
        max_insertion_loss_db, gap_share)
    level_without = (None if level_without_barrier_db is None
                     else _finite("level_without_barrier_db",
                                  level_without_barrier_db))
    reflected = _nonnegative("reflected_increase_db",
                             reflected_increase_db)
    effective, raw, delta, fresnel, los_height = _barrier_il(
        height, geometry)
    breaks_los = height > los_height
    if not breaks_los:
        rating = "does_not_break_line_of_sight"
    elif effective < 3.0:
        rating = "negligible"
    elif effective < 5.0:
        rating = "modest"
    elif effective < 10.0:
        rating = "useful"
    elif effective < 15.0:
        rating = "good"
    else:
        rating = "excellent_for_a_single_barrier"
    return {
        "barrier_height_m": height,
        "source_height_m": geometry["source_height_m"],
        "receptor_height_m": geometry["receptor_height_m"],
        "source_to_barrier_m": geometry["source_to_barrier_m"],
        "barrier_to_receptor_m": geometry["barrier_to_receptor_m"],
        "frequency_hz": geometry["frequency_hz"],
        "gap_share": geometry["gap_share"],
        "line_of_sight_height_at_barrier_m": round(los_height, 2),
        "height_above_line_of_sight_m": round(height - los_height, 2),
        "breaks_line_of_sight": bool(breaks_los),
        "path_difference_m": round(delta, 3),
        "fresnel_number": round(fresnel, 3),
        "raw_insertion_loss_db": round(raw, 2),
        "insertion_loss_db": round(effective, 2) + 0.0,
        "max_possible_with_this_gap_share_db": (
            None if geometry["gap_share"] == 0
            else round(-10.0 * math.log10(geometry["gap_share"]), 2)),
        "level_without_barrier_db": level_without,
        "level_with_barrier_db": (
            None if level_without is None
            else round(level_without - effective + reflected, 2)),
        "reflected_increase_db": reflected,
        "rating": rating,
        "screening_only": True,
    }


def barrier_height_needed(target_insertion_loss_db,
                          source_to_barrier_m, barrier_to_receptor_m,
                          source_height_m=0.5, receptor_height_m=1.5,
                          frequency_hz=500.0, speed_of_sound_m_s=343.0,
                          max_insertion_loss_db=15.0, gap_share=0.0,
                          max_barrier_height_m=6.0,
                          unit_cost_per_m_length_per_m_height=None,
                          barrier_length_m=None):
    """Inverse barrier screen: height a stated insertion loss requires.

    Bisection on :func:`barrier_insertion_loss` (insertion loss is
    monotonic in height), rounded up to 0.05 m so feeding the
    height back meets the target.  The screen says plainly when
    the target cannot be bought with height: if even
    ``max_barrier_height_m`` (default 6 m -- beyond that, structure,
    wind load, overshadowing and cost usually end the conversation)
    falls short, ``feasible`` is False and the maximum achievable
    loss is reported instead of a fantasy height.  The usual
    culprits are a high receptor (upper floors looking over the
    barrier), a barrier far from both source and receptor, and
    ``gap_share``: with a 10 % gap no height at all reaches much
    past 10 dB, and the money belongs in closing the gap first.
    A target at or below 0 dB needs no barrier and returns 0 m.
    With a unit cost and a length, the screened programme cost is
    reported -- height is bought by the square metre, so the last
    decibel is the expensive one.
    """
    target = _finite("target_insertion_loss_db",
                     target_insertion_loss_db)
    geometry = _barrier_geometry(
        source_height_m, receptor_height_m, source_to_barrier_m,
        barrier_to_receptor_m, frequency_hz, speed_of_sound_m_s,
        max_insertion_loss_db, gap_share)
    max_height = _positive("max_barrier_height_m", max_barrier_height_m)
    unit_cost = (None if unit_cost_per_m_length_per_m_height is None
                 else _nonnegative(
                     "unit_cost_per_m_length_per_m_height",
                     unit_cost_per_m_length_per_m_height))
    length = (None if barrier_length_m is None
              else _positive("barrier_length_m", barrier_length_m))
    _require(unit_cost is None or length is not None,
             "unit_cost_per_m_length_per_m_height needs "
             "barrier_length_m")

    max_achievable = _barrier_il(max_height, geometry)[0]
    base = {
        "target_insertion_loss_db": target,
        "source_to_barrier_m": geometry["source_to_barrier_m"],
        "barrier_to_receptor_m": geometry["barrier_to_receptor_m"],
        "receptor_height_m": geometry["receptor_height_m"],
        "gap_share": geometry["gap_share"],
        "max_barrier_height_m": max_height,
        "max_achievable_insertion_loss_db": round(max_achievable, 2),
        "barrier_length_m": length,
        "screening_only": True,
    }
    if target <= 0:
        return {**base,
                "feasible": True,
                "barrier_height_needed_m": 0.0,
                "achieved_insertion_loss_db": 0.0,
                "programme_cost": 0.0 if unit_cost is not None
                else None,
                "rating": "no_barrier_needed"}
    if max_achievable < target - 1e-9:
        return {**base,
                "feasible": False,
                "barrier_height_needed_m": None,
                "achieved_insertion_loss_db": None,
                "programme_cost": None,
                "rating": "target_not_reachable_with_height_alone"}
    low, high = 0.0, max_height
    for _ in range(80):
        mid = (low + high) / 2.0
        if _barrier_il(mid, geometry)[0] >= target:
            high = mid
        else:
            low = mid
    height_needed = min(_ceil_to(high, 2), max_height)
    # 0.05 m setting-out increments, without exceeding the maximum.
    height_needed = min(math.ceil(height_needed / 0.05 - 1e-9) * 0.05,
                        max_height)
    height_needed = round(height_needed, 2)
    achieved = _barrier_il(height_needed, geometry)[0]
    return {**base,
            "feasible": True,
            "barrier_height_needed_m": height_needed,
            "achieved_insertion_loss_db": round(achieved, 2),
            "programme_cost": (
                round(height_needed * length * unit_cost, 2)
                if unit_cost is not None else None),
            "rating": "height_calculated"}


# ------------------------------------------------------------------- horns
def _horn_inputs(horn_duration_s, horn_level_db_at_reference,
                 reference_distance_m):
    return {
        "horn_duration_s": _positive("horn_duration_s",
                                     horn_duration_s),
        "horn_level_db_at_reference": _finite(
            "horn_level_db_at_reference", horn_level_db_at_reference),
        "reference_distance_m": _positive("reference_distance_m",
                                          reference_distance_m),
    }


def _horn_lmax(distance, inputs):
    return (inputs["horn_level_db_at_reference"]
            - 20.0 * math.log10(
                distance / inputs["reference_distance_m"]))


def horn_noise(horns_per_hour, distance_m, horn_duration_s=1.0,
               horn_level_db_at_reference=105.0,
               reference_distance_m=10.0, period_min=60.0,
               traffic_leq_db=None, background_leq_db=None,
               event_threshold_db=70.0):
    """Screen horn noise at a receptor: events first, Leq second.

    A horn is a point source, so its maximum level falls at
    20*log10 of distance (6.02 dB per doubling -- twice the
    line-source rate in :func:`traffic_leq`, which is why moving
    the receptor back helps against horns faster than against
    traffic flow).  The stated reference is 105 dB(A) at 10 m for
    a car horn, a placeholder to replace with a measured pass-by;
    truck air horns sit well above it.

    Two numbers are reported because occupants hear both.  The
    event level ``horn_lmax_db`` is what one horn sounds like, and
    ``events_above_threshold`` counts how many per hour cross a
    stated threshold (default 70 dB(A)) -- in this single-distance
    screen either every horn crosses it or none does.  The energy
    level ``horn_leq_db`` spreads the horns over the period:
    ``Lmax + 10*log10(horn seconds / period seconds)``.  A horn a
    minute barely moves an hourly Leq while dominating what
    people in a prayer hall or classroom actually notice, and a
    screen that reported only the Leq would call that fine.  If
    the stated horns would fill the whole period (a saturated
    junction), the duty is capped at 1 and flagged: overlapping
    horns are then a continuous source, not events.

    With ``traffic_leq_db`` / ``background_leq_db`` the combined
    level and the increase the horns add over everything else are
    reported energetically.  Zero horns is honest: event level is
    still shown (what a horn *would* sound like) but the horn Leq
    is ``None`` and the combined level is the other sources alone.
    """
    horns = _nonnegative("horns_per_hour", horns_per_hour)
    distance = _positive("distance_m", distance_m)
    inputs = _horn_inputs(horn_duration_s, horn_level_db_at_reference,
                          reference_distance_m)
    period = _positive("period_min", period_min)
    traffic = (None if traffic_leq_db is None
               else _finite("traffic_leq_db", traffic_leq_db))
    background = (None if background_leq_db is None
                  else _finite("background_leq_db", background_leq_db))
    threshold = _finite("event_threshold_db", event_threshold_db)

    lmax = _horn_lmax(distance, inputs)
    period_s = period * 60.0
    horn_seconds = horns * inputs["horn_duration_s"] * period / 60.0
    duty_exact = horn_seconds / period_s
    duty = min(1.0, duty_exact)
    horn_leq = (None if horns == 0
                else lmax + 10.0 * math.log10(duty))
    without_horns = _combine([traffic, background])
    combined = _combine([horn_leq, traffic, background])
    if horns == 0:
        rating = "no_horns"
    elif horn_leq < 55.0:
        rating = "low_leq_but_events_may_still_intrude" \
            if lmax > threshold else "low"
    elif horn_leq < 65.0:
        rating = "moderate"
    elif horn_leq < 75.0:
        rating = "high"
    else:
        rating = "very_high"
    return {
        "horns_per_hour": horns,
        "distance_m": distance,
        "horn_duration_s": inputs["horn_duration_s"],
        "period_min": period,
        "horn_lmax_db": round(lmax, 2),
        "event_threshold_db": threshold,
        "lmax_margin_over_threshold_db": round(lmax - threshold, 2),
        "events_above_threshold_per_hour": (
            horns if lmax > threshold else 0.0),
        "horn_seconds_per_hour": round(
            horns * inputs["horn_duration_s"], 2),
        "horn_duty_share": round(duty, 4),
        "duty_saturated": bool(duty_exact > 1.0),
        "horn_leq_db": (round(horn_leq, 2)
                        if horn_leq is not None else None),
        "traffic_leq_db": traffic,
        "background_leq_db": background,
        "combined_leq_db": (round(combined, 2)
                            if combined is not None else None),
        "increase_over_without_horns_db": (
            round(combined - without_horns, 2)
            if combined is not None and without_horns is not None
            else None),
        "lmax_if_distance_doubled_db": round(
            lmax - 20.0 * math.log10(2.0), 2),
        "rating": rating,
        "screening_only": True,
    }


def horn_budget(target_leq_db, distance_m, horn_duration_s=1.0,
                horn_level_db_at_reference=105.0,
                reference_distance_m=10.0, other_leq_db=None,
                horns_per_hour=None):
    """Inverse horn screen: how many horns an Leq target allows.

    Solves :func:`horn_noise` for the horn rate whose Leq, combined
    energetically with everything else (``other_leq_db`` -- traffic
    plus background, already combined), just meets a stated
    target.  The allowance is a whole number of horns per hour,
    rounded down, so feeding it back into :func:`horn_noise`
    passes and one more horn does not (unless the allowance is so
    large that horns would be continuous, which is flagged: the
    target then does not constrain horns at all, and the event
    level, not the Leq, is the argument).  If the other sources
    alone already reach the target, the budget is zero and
    ``feasible`` is False -- silencing every horn still fails, and
    the screen says so instead of blaming drivers for a traffic
    problem.  With ``horns_per_hour`` stated, the longest average
    horn duration that rate can afford is also reported, which is
    the number behind a "short tap, not a lean" campaign.
    """
    target = _finite("target_leq_db", target_leq_db)
    distance = _positive("distance_m", distance_m)
    inputs = _horn_inputs(horn_duration_s, horn_level_db_at_reference,
                          reference_distance_m)
    other = (None if other_leq_db is None
             else _finite("other_leq_db", other_leq_db))
    stated_horns = (None if horns_per_hour is None
                    else _nonnegative("horns_per_hour", horns_per_hour))
    lmax = _horn_lmax(distance, inputs)
    required_horn_leq = _level_below_total(target, other)
    base = {
        "target_leq_db": target,
        "distance_m": distance,
        "horn_duration_s": inputs["horn_duration_s"],
        "horn_lmax_db": round(lmax, 2),
        "other_leq_db": other,
        "required_horn_leq_db": (
            round(required_horn_leq, 2)
            if required_horn_leq is not None else None),
        "screening_only": True,
    }
    if required_horn_leq is None:
        return {**base,
                "feasible": False,
                "max_horns_per_hour": 0,
                "continuous_horns_would_meet_target": False,
                "max_horn_duration_s_at_stated_rate": (
                    0.0 if stated_horns else None),
                "rating": "other_sources_alone_reach_target"}
    duty_needed = 10.0 ** ((required_horn_leq - lmax) / 10.0)
    continuous = duty_needed >= 1.0
    max_horns = math.floor(
        min(duty_needed, 1.0) * 3600.0
        / inputs["horn_duration_s"] + 1e-9)
    if stated_horns:
        max_duration = (min(duty_needed, 1.0) * 3600.0
                        / stated_horns)
    else:
        max_duration = None
    return {**base,
            "feasible": True,
            "max_horns_per_hour": max_horns,
            "continuous_horns_would_meet_target": bool(continuous),
            "max_horn_duration_s_at_stated_rate": (
                round(max_duration, 2)
                if max_duration is not None else None),
            "rating": ("target_does_not_constrain_horns"
                       if continuous else "horn_budget_calculated")}


# --------------------------------------------------------------- receptors
def _receptor(receptor_type, outdoor_screen_db, indoor_screen_db):
    _require(isinstance(receptor_type, str)
             and receptor_type in RECEPTOR_NOISE_SCREEN,
             f"receptor_type must be one of "
             f"{tuple(RECEPTOR_NOISE_SCREEN)}")
    preset = RECEPTOR_NOISE_SCREEN[receptor_type]
    outdoor = (preset["outdoor_screen_db"] if outdoor_screen_db is None
               else _finite("outdoor_screen_db", outdoor_screen_db))
    indoor = (preset["indoor_screen_db"] if indoor_screen_db is None
              else _finite("indoor_screen_db", indoor_screen_db))
    return preset, outdoor, indoor


def sensitive_receptor_screen(receptor_type, traffic_leq_db,
                              facade_insulation_db=20.0,
                              barrier_insertion_loss_db=0.0,
                              horn_leq_db=None, background_leq_db=None,
                              outdoor_screen_db=None,
                              indoor_screen_db=None,
                              exposure_hours=None, occupants=None):
    """Screen road noise at a mosque, school or other sensitive receptor.

    The traffic level (from :func:`traffic_leq`, before any barrier)
    is reduced by ``barrier_insertion_loss_db``, then combined
    energetically with the horn Leq (from :func:`horn_noise`) and
    the background -- the barrier is not credited against horns at
    the gate or noise from other streets.  The indoor level is the
    combined outdoor level minus a stated facade insulation
    (default 20 dB, a closed-window placeholder: an open window is
    nearer 10 dB, and in a prayer hall or classroom that relies on
    open windows for ventilation the facade number is the whole
    assessment -- state the condition the room is actually used
    in).  Both levels are banded against the stated screens in
    :data:`RECEPTOR_NOISE_SCREEN` for the sensitive period named
    there, overridable per call.

    Mitigation is sized three ways, because the levers belong to
    different owners: ``mitigation_needed_db`` is the overall
    reduction that meets both screens; ``facade_insulation_needed``
    is what the building alone would need; and
    ``additional_barrier_insertion_loss_needed_db`` is what a road
    barrier alone would need -- which is ``None``, with
    ``barrier_alone_can_fix`` False, when horns plus background
    already exceed the allowed level, however tall the barrier.
    With ``occupants`` and ``exposure_hours`` the screen reports
    person-hours spent above the outdoor screen in the sensitive
    period, the exposure number to set against mitigation cost.
    """
    preset, outdoor_screen, indoor_screen = _receptor(
        receptor_type, outdoor_screen_db, indoor_screen_db)
    traffic = _finite("traffic_leq_db", traffic_leq_db)
    facade = _nonnegative("facade_insulation_db", facade_insulation_db)
    barrier_il = _nonnegative("barrier_insertion_loss_db",
                              barrier_insertion_loss_db)
    horn = (None if horn_leq_db is None
            else _finite("horn_leq_db", horn_leq_db))
    background = (None if background_leq_db is None
                  else _finite("background_leq_db", background_leq_db))
    hours = (None if exposure_hours is None
             else _positive("exposure_hours", exposure_hours))
    _require(hours is None or hours <= 24.0,
             "exposure_hours must be <= 24")
    people = (None if occupants is None
              else _whole("occupants", occupants))

    traffic_after = traffic - barrier_il
    combined_outdoor = _combine([traffic_after, horn, background])
    indoor = combined_outdoor - facade
    outdoor_exceedance = max(0.0, combined_outdoor - outdoor_screen)
    indoor_exceedance = max(0.0, indoor - indoor_screen)
    mitigation_needed = max(outdoor_exceedance, indoor_exceedance)
    # Highest combined outdoor level that meets both screens.
    allowed_combined = min(outdoor_screen, indoor_screen + facade)
    other = _combine([horn, background])
    required_traffic = _level_below_total(allowed_combined, other)
    if required_traffic is None:
        additional_barrier = None
        barrier_can_fix = False
    else:
        additional_barrier = _ceil_to(
            max(0.0, traffic_after - required_traffic), 1)
        barrier_can_fix = True
    sources = {"traffic": traffic_after, "horns": horn,
               "background": background}
    dominant_source = max(
        (name for name, level in sources.items() if level is not None),
        key=lambda name: sources[name])
    if mitigation_needed <= 1e-9:
        rating = "meets_both_screens"
    elif outdoor_exceedance > 0 and indoor_exceedance > 0:
        rating = "exceeds_outdoor_and_indoor_screens"
    elif outdoor_exceedance > 0:
        rating = "exceeds_outdoor_screen_only"
    else:
        rating = "exceeds_indoor_screen_only"
    return {
        "receptor_type": receptor_type,
        "sensitive_period": preset["sensitive_period"],
        "traffic_leq_db": traffic,
        "barrier_insertion_loss_db": barrier_il,
        "traffic_leq_after_barrier_db": round(traffic_after, 2),
        "horn_leq_db": horn,
        "background_leq_db": background,
        "combined_outdoor_leq_db": round(combined_outdoor, 2),
        "facade_insulation_db": facade,
        "indoor_leq_db": round(indoor, 2),
        "outdoor_screen_db": outdoor_screen,
        "indoor_screen_db": indoor_screen,
        "outdoor_margin_db": round(
            outdoor_screen - combined_outdoor, 2),
        "indoor_margin_db": round(indoor_screen - indoor, 2),
        "outdoor_exceedance_db": round(outdoor_exceedance, 2),
        "indoor_exceedance_db": round(indoor_exceedance, 2),
        "mitigation_needed_db": round(mitigation_needed, 2),
        "facade_insulation_needed_db": _ceil_to(
            max(0.0, combined_outdoor - indoor_screen), 1),
        "additional_barrier_insertion_loss_needed_db":
            additional_barrier,
        "barrier_alone_can_fix": barrier_can_fix,
        "dominant_source": dominant_source,
        "exposure_hours": hours,
        "occupants": people,
        "person_hours_above_outdoor_screen": (
            None if hours is None or people is None
            else round(people * hours, 2)
            if outdoor_exceedance > 0 else 0.0),
        "rating": rating,
        "screening_only": True,
    }


def sensitive_receptor_road_screen(
        receptor_type, volume_veh_per_h, speed_kmh, distance_m,
        heavy_share=0.0, surface_type="dense_asphalt",
        ground_type="hard", gradient_percent=0.0,
        background_leq_db=None, facade_insulation_db=20.0,
        horns_per_hour=0.0, horn_duration_s=1.0, horn_distance_m=None,
        barrier_height_m=None, source_to_barrier_m=None,
        barrier_to_receptor_m=None, receptor_height_m=1.5,
        barrier_gap_share=0.0, barrier_insertion_loss_db=None,
        outdoor_screen_db=None, indoor_screen_db=None,
        exposure_hours=None, occupants=None):
    """Integrated mosque / school road-noise screen, end to end.

    Composes :func:`traffic_leq`, :func:`barrier_insertion_loss`
    (when a barrier height and its geometry are stated; or pass a
    ready-made ``barrier_insertion_loss_db``, but not both),
    :func:`horn_noise` and :func:`sensitive_receptor_screen` for
    one receptor in its sensitive period, and then sizes the
    mitigation: if the screens fail and barrier geometry is known,
    ``barrier_height_needed_m`` is the height that buys the
    additional insertion loss the receptor screen asked for (or
    ``None`` with a rating explaining why height cannot -- gaps,
    horns at the gate, a receptor looking over the top).  The
    sub-results are returned whole under ``traffic``, ``barrier``,
    ``horns`` and ``receptor`` so every stated assumption can be
    audited, with the headline levels and rating lifted to the top
    level.  Screen the sensitive period's own volume, speed and
    horn rate -- Friday prayer peak, school drop-off -- not the
    daily average: the average is precisely what hides the hour
    the building is for.
    """
    _require(not (barrier_height_m is not None
                  and barrier_insertion_loss_db is not None),
             "pass either barrier geometry or "
             "barrier_insertion_loss_db, not both")
    barrier = None
    if barrier_height_m is not None:
        _require(source_to_barrier_m is not None
                 and barrier_to_receptor_m is not None,
                 "barrier_height_m needs source_to_barrier_m and "
                 "barrier_to_receptor_m")
        barrier = barrier_insertion_loss(
            barrier_height_m, source_to_barrier_m,
            barrier_to_receptor_m, receptor_height_m=receptor_height_m,
            gap_share=barrier_gap_share)
        barrier_il = barrier["insertion_loss_db"]
    elif barrier_insertion_loss_db is not None:
        barrier_il = _nonnegative("barrier_insertion_loss_db",
                                  barrier_insertion_loss_db)
    else:
        barrier_il = 0.0

    traffic = traffic_leq(
        volume_veh_per_h, speed_kmh, distance_m,
        heavy_share=heavy_share, surface_type=surface_type,
        ground_type=ground_type, gradient_percent=gradient_percent,
        background_leq_db=None)
    _require(traffic["traffic_leq_db"] is not None,
             "volume_veh_per_h must be > 0 for a road screen; "
             "use sensitive_receptor_screen directly for a "
             "background-only receptor")
    horn_distance = (distance_m if horn_distance_m is None
                     else horn_distance_m)
    horns = horn_noise(horns_per_hour, horn_distance,
                       horn_duration_s=horn_duration_s)
    receptor = sensitive_receptor_screen(
        receptor_type, traffic["traffic_leq_db"],
        facade_insulation_db=facade_insulation_db,
        barrier_insertion_loss_db=barrier_il,
        horn_leq_db=horns["horn_leq_db"],
        background_leq_db=background_leq_db,
        outdoor_screen_db=outdoor_screen_db,
        indoor_screen_db=indoor_screen_db,
        exposure_hours=exposure_hours, occupants=occupants)

    height_needed = None
    height_rating = None
    additional = receptor[
        "additional_barrier_insertion_loss_needed_db"]
    if additional is None:
        height_rating = "barrier_alone_cannot_fix_horns_or_background"
    elif additional <= 0:
        height_needed = barrier_height_m
        height_rating = "no_additional_barrier_needed"
    elif barrier is not None:
        inverse = barrier_height_needed(
            barrier_il + additional, source_to_barrier_m,
            barrier_to_receptor_m,
            receptor_height_m=receptor_height_m,
            gap_share=barrier_gap_share)
        height_needed = inverse["barrier_height_needed_m"]
        height_rating = inverse["rating"]
    else:
        height_rating = "barrier_geometry_not_stated"
    return {
        "receptor_type": receptor_type,
        "sensitive_period": receptor["sensitive_period"],
        "traffic_leq_db": traffic["traffic_leq_db"],
        "barrier_insertion_loss_db": barrier_il,
        "horn_leq_db": horns["horn_leq_db"],
        "horn_lmax_db": horns["horn_lmax_db"],
        "combined_outdoor_leq_db": receptor["combined_outdoor_leq_db"],
        "indoor_leq_db": receptor["indoor_leq_db"],
        "outdoor_screen_db": receptor["outdoor_screen_db"],
        "indoor_screen_db": receptor["indoor_screen_db"],
        "mitigation_needed_db": receptor["mitigation_needed_db"],
        "additional_barrier_insertion_loss_needed_db": additional,
        "barrier_height_needed_m": height_needed,
        "barrier_height_rating": height_rating,
        "rating": receptor["rating"],
        "traffic": traffic,
        "barrier": barrier,
        "horns": horns,
        "receptor": receptor,
        "screening_only": True,
    }
