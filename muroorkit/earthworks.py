"""Earthworks screening -- cut/fill volumes, mass haul, shrinkage,
truck fleets and borrow-pit haul for road formation works.

Preliminary / educational estimates, in the spirit of the rest of
MuroorKit: every swell and shrinkage factor, efficiency, speed,
unit cost and rating threshold below is a *stated assumption* to
calibrate with site investigation (trial pits and laboratory
compaction tests for the actual material, surveyed cross-sections
at a stated interval, timed truck cycles on the actual haul road,
and quoted borrow-pit rates), not a design standard and not an
official specification of any Saudi authority.  No road, borrow
pit or material in any Saudi city is described anywhere in this
module; all such numbers are inputs.

Saudi context that motivates the screens: long desert highway and
ring-road formations where cut and fill rarely balance section by
section, so the mass-haul shape -- not just the totals -- decides
whether material is hauled forward, hauled back, wasted or
borrowed; sandy and gravelly materials whose loose (hauled) volume
is materially larger than the bank (in-situ) volume a survey
measures, so a fleet sized on bank cubic metres is undersized on
the day; compaction water that has to be hauled in arid areas; and
borrow pits whose cheapest excavation rate is often beaten by a
dearer pit half the haul distance away once haul is priced per
loose cubic metre-kilometre.

Three volume states are kept distinct throughout, because mixing
them is the classic earthworks error:

* **bank** -- in situ, as surveyed in cut or in the borrow pit;
* **loose** -- excavated and in the truck, ``bank * (1 + swell)``;
* **compacted** -- placed and compacted in fill,
  ``bank * (1 - shrinkage)`` (shrinkage may be negative for rock
  fill, which bulks even after compaction).

So the bank volume needed to build a compacted fill ``F`` is
``F / (1 - shrinkage)``, and a cut that looks equal to the fill on
paper is short by the shrinkage.  Units are explicit in argument
names.  Shares are fractions in [0, 1], not percent.  Pure
standard library.
"""
import math

__all__ = [
    "MATERIAL_EARTHWORKS_FACTORS",
    "cross_section_area",
    "average_end_area_volume",
    "convert_earthworks_volume",
    "earthworks_volumes",
    "earthworks_balance",
    "mass_haul",
    "earthworks_truck_fleet",
    "borrow_pit_plan",
    "compaction_production",
    "topsoil_strip",
]

# Stated swell / shrinkage placeholders by material, as fractions:
# loose = bank * (1 + swell_share); compacted = bank *
# (1 - shrinkage_share).  These are screening values to replace
# with laboratory compaction results for the actual material --
# moisture content at excavation and the specified compaction
# standard move both numbers, and rock fill can bulk (negative
# shrinkage) rather than shrink.
MATERIAL_EARTHWORKS_FACTORS = {
    "sand": {"swell_share": 0.12, "shrinkage_share": 0.05},
    "gravel": {"swell_share": 0.15, "shrinkage_share": 0.08},
    "common_earth": {"swell_share": 0.25, "shrinkage_share": 0.10},
    "clay": {"swell_share": 0.30, "shrinkage_share": 0.15},
    "topsoil": {"swell_share": 0.30, "shrinkage_share": 0.20},
    "rock": {"swell_share": 0.50, "shrinkage_share": -0.10},
}

_VOLUME_STATES = ("bank", "loose", "compacted")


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


def _factors(material_type, swell_share, shrinkage_share):
    """Resolve swell/shrinkage: explicit inputs beat the preset."""
    if material_type is None:
        preset = MATERIAL_EARTHWORKS_FACTORS["common_earth"]
        label = "common_earth (default)"
    else:
        _require(isinstance(material_type, str)
                 and material_type in MATERIAL_EARTHWORKS_FACTORS,
                 f"material_type must be one of "
                 f"{tuple(MATERIAL_EARTHWORKS_FACTORS)}")
        preset = MATERIAL_EARTHWORKS_FACTORS[material_type]
        label = material_type
    swell = (preset["swell_share"] if swell_share is None
              else _finite("swell_share", swell_share))
    _require(-0.5 < swell < 2.0,
             "swell_share must be in (-0.5, 2) (a fraction, not %)")
    shrinkage = (preset["shrinkage_share"] if shrinkage_share is None
                 else _finite("shrinkage_share", shrinkage_share))
    _require(-0.5 < shrinkage < 0.9,
             "shrinkage_share must be in (-0.5, 0.9) "
             "(a fraction, not %; negative = bulking fill)")
    return label, swell, shrinkage


def _state_factor(state, swell, shrinkage):
    return {"bank": 1.0, "loose": 1.0 + swell,
            "compacted": 1.0 - shrinkage}[state]


def _stations(stations):
    """Parse [(chainage, cut_area, fill_area), ...] or dicts."""
    _require(isinstance(stations, (list, tuple)) and len(stations) >= 2,
             "stations must be a list of at least two stations")
    parsed = []
    for entry in stations:
        if isinstance(entry, dict):
            _require("chainage_m" in entry,
                     "station dicts need chainage_m")
            chainage = _finite("chainage_m", entry["chainage_m"])
            cut = _nonnegative("cut_area_m2",
                               entry.get("cut_area_m2", 0.0))
            fill = _nonnegative("fill_area_m2",
                                entry.get("fill_area_m2", 0.0))
        elif isinstance(entry, (list, tuple)) and len(entry) in (2, 3):
            chainage = _finite("chainage_m", entry[0])
            cut = _nonnegative("cut_area_m2", entry[1])
            fill = (_nonnegative("fill_area_m2", entry[2])
                    if len(entry) == 3 else 0.0)
        else:
            raise ValueError(
                "each station must be (chainage_m, cut_area_m2, "
                "fill_area_m2) or a dict with those keys")
        parsed.append((chainage, cut, fill))
    for (prev, _, _), (here, _, _) in zip(parsed, parsed[1:]):
        _require(here > prev,
                 "station chainages must be strictly increasing")
    return parsed


# ------------------------------------------------------- sections / volumes
def cross_section_area(formation_width_m, depth_m,
                       side_slope_h_per_v=1.5):
    """Area of a trapezoidal cut or fill cross-section.

    Formation (bottom of cut / top of fill) width ``W``, depth or
    height ``d`` and side slopes of ``s`` horizontal to 1 vertical
    on both sides give a top width ``W + 2*s*d`` and area
    ``d * (W + s*d)``.  The slope term is why deep sections grow
    faster than depth: doubling the depth more than doubles the
    area, which is where retaining structures start to compete
    with battered slopes.  A zero formation width is a triangular
    ditch section; zero depth is honestly zero area.  This is a
    level-ground template -- ground crossfall, benching, berms and
    topsoil strip are separate inputs to a real quantity take-off.
    """
    width = _nonnegative("formation_width_m", formation_width_m)
    depth = _nonnegative("depth_m", depth_m)
    slope = _nonnegative("side_slope_h_per_v", side_slope_h_per_v)
    top_width = width + 2.0 * slope * depth
    area = depth * (width + slope * depth)
    return {
        "formation_width_m": width,
        "depth_m": depth,
        "side_slope_h_per_v": slope,
        "top_width_m": round(top_width, 2),
        "area_m2": round(area, 2),
        "area_if_depth_doubled_m2": round(
            2.0 * depth * (width + slope * 2.0 * depth), 2),
        "screening_only": True,
    }


def average_end_area_volume(area1_m2, area2_m2, distance_m,
                            mid_area_m2=None):
    """Volume between two cross-sections: average end area.

    ``V = L * (A1 + A2) / 2`` -- the standard road-earthworks
    approximation.  It assumes area varies linearly between
    sections, so it overstates a section that tapers to a point
    (a cone-like end) and understates one that bulges; shorter
    section intervals, not a cleverer formula, are the usual fix.
    With a surveyed mid-section area the prismoidal volume
    ``V = L/6 * (A1 + 4*A_mid + A2)`` is also reported, with the
    correction the average-end-area figure would need -- if that
    correction is large, the section interval is too coarse for
    the ground, whatever either formula says.
    """
    a1 = _nonnegative("area1_m2", area1_m2)
    a2 = _nonnegative("area2_m2", area2_m2)
    distance = _positive("distance_m", distance_m)
    volume = distance * (a1 + a2) / 2.0
    result = {
        "area1_m2": a1,
        "area2_m2": a2,
        "distance_m": distance,
        "method": "average_end_area",
        "volume_m3": round(volume, 2),
        "average_area_m2": round((a1 + a2) / 2.0, 2),
        "prismoidal_volume_m3": None,
        "prismoidal_correction_m3": None,
        "screening_only": True,
    }
    if mid_area_m2 is not None:
        mid = _nonnegative("mid_area_m2", mid_area_m2)
        prismoidal = distance * (a1 + 4.0 * mid + a2) / 6.0
        result["mid_area_m2"] = mid
        result["prismoidal_volume_m3"] = round(prismoidal, 2)
        result["prismoidal_correction_m3"] = round(
            prismoidal - volume, 2)
        result["prismoidal_correction_share"] = (
            round((prismoidal - volume) / volume, 4) if volume else None)
    return result


def convert_earthworks_volume(volume_m3, from_state, to_state,
                              material_type=None, swell_share=None,
                              shrinkage_share=None):
    """Convert a volume between bank, loose and compacted states.

    Factors relative to bank are 1, ``1 + swell`` and
    ``1 - shrinkage`` (stated presets in
    :data:`MATERIAL_EARTHWORKS_FACTORS`, default common earth:
    swell 0.25, shrinkage 0.10), so 1,000 bank m3 of common earth
    is 1,250 loose m3 in trucks and 900 compacted m3 in fill --
    and building 1,000 compacted m3 needs 1,111 bank m3 excavated
    and 1,389 loose m3 hauled.  Every conversion is reported in
    all three states, because the state a number is in is exactly
    what gets lost between a survey, a fleet plan and a payment
    certificate.  Explicit ``swell_share`` / ``shrinkage_share``
    override the material preset.
    """
    volume = _nonnegative("volume_m3", volume_m3)
    for name, state in (("from_state", from_state),
                        ("to_state", to_state)):
        _require(isinstance(state, str) and state in _VOLUME_STATES,
                 f"{name} must be one of {_VOLUME_STATES}")
    label, swell, shrinkage = _factors(material_type, swell_share,
                                       shrinkage_share)
    bank = volume / _state_factor(from_state, swell, shrinkage)
    states = {state: bank * _state_factor(state, swell, shrinkage)
              for state in _VOLUME_STATES}
    return {
        "material_type": label,
        "swell_share": swell,
        "shrinkage_share": shrinkage,
        "from_state": from_state,
        "to_state": to_state,
        "input_volume_m3": volume,
        "converted_volume_m3": round(states[to_state], 2),
        "bank_m3": round(states["bank"], 2),
        "loose_m3": round(states["loose"], 2),
        "compacted_m3": round(states["compacted"], 2),
        "loose_per_bank": round(1.0 + swell, 4),
        "bank_per_compacted": round(1.0 / (1.0 - shrinkage), 4),
        "loose_per_compacted": round(
            (1.0 + swell) / (1.0 - shrinkage), 4),
        "screening_only": True,
    }


def _segment_volumes(parsed, shrinkage):
    segments = []
    cumulative = 0.0
    for (ch1, cut1, fill1), (ch2, cut2, fill2) in zip(
            parsed, parsed[1:]):
        length = ch2 - ch1
        cut_vol = length * (cut1 + cut2) / 2.0
        fill_vol = length * (fill1 + fill2) / 2.0
        fill_bank = fill_vol / (1.0 - shrinkage)
        net = cut_vol - fill_bank
        cumulative += net
        segments.append({
            "from_chainage_m": ch1,
            "to_chainage_m": ch2,
            "length_m": round(length, 2),
            "cut_volume_bank_m3": round(cut_vol, 2),
            "fill_volume_compacted_m3": round(fill_vol, 2),
            "fill_bank_equivalent_m3": round(fill_bank, 2),
            "net_bank_m3": round(net, 2),
            "cumulative_net_bank_m3": round(cumulative, 2),
            "_cut_exact": cut_vol,
            "_fill_exact": fill_vol,
            "_net_exact": net,
            "_cumulative_exact": cumulative,
        })
    return segments


def earthworks_volumes(stations, material_type=None,
                       shrinkage_share=None):
    """Cut/fill volumes along a road from cross-section areas.

    ``stations`` is a list of ``(chainage_m, cut_area_m2,
    fill_area_m2)`` tuples (fill may be omitted) or dicts with
    those keys, chainages strictly increasing.  Each segment's cut
    (bank m3) and fill (compacted m3) come from the average-end-
    area method; fill is then converted to its bank equivalent at
    the stated shrinkage (default common earth, 0.10) before
    netting against cut, because a compacted cubic metre consumes
    more than a bank cubic metre.  The headline trap this exposes:
    cut and fill that look balanced as raw volumes are short by
    the shrinkage, and the shortfall is borrow that has to be
    found, hauled and paid for.

    Totals report raw cut and fill, the bank-equivalent fill, the
    net, and the borrow (net deficit) or waste (net surplus) the
    totals alone imply -- before unsuitable material, reuse limits
    (:func:`earthworks_balance`) and haul direction
    (:func:`mass_haul`) are considered.  ``balanced`` is screened
    at |net| within 1 % of the larger of cut and bank-equivalent
    fill, a stated tolerance, not a specification.
    """
    parsed = _stations(stations)
    label, swell, shrinkage = _factors(material_type, None,
                                       shrinkage_share)
    segments = _segment_volumes(parsed, shrinkage)
    total_cut = sum(s["_cut_exact"] for s in segments)
    total_fill = sum(s["_fill_exact"] for s in segments)
    fill_bank = total_fill / (1.0 - shrinkage)
    net = total_cut - fill_bank
    scale = max(total_cut, fill_bank)
    if scale == 0:
        rating = "no_earthworks"
    elif abs(net) <= 0.01 * scale:
        rating = "balanced_within_1_percent"
    elif net > 0:
        rating = "surplus_cut_waste_or_reuse_elsewhere"
    else:
        rating = "deficit_borrow_required"
    for segment in segments:
        for key in [k for k in segment if k.startswith("_")]:
            segment.pop(key)
    return {
        "material_type": label,
        "shrinkage_share": shrinkage,
        "stations": len(parsed),
        "length_m": round(parsed[-1][0] - parsed[0][0], 2),
        "segments": segments,
        "total_cut_bank_m3": round(total_cut, 2),
        "total_fill_compacted_m3": round(total_fill, 2),
        "total_fill_bank_equivalent_m3": round(fill_bank, 2),
        "net_bank_m3": round(net, 2),
        "borrow_bank_m3": round(max(0.0, -net), 2),
        "waste_bank_m3": round(max(0.0, net), 2),
        "cut_fill_ratio": (round(total_cut / fill_bank, 4)
                           if fill_bank else None),
        "rating": rating,
        "screening_only": True,
    }


def earthworks_balance(cut_bank_m3, fill_compacted_m3,
                       material_type=None, swell_share=None,
                       shrinkage_share=None,
                       unsuitable_share_of_cut=0.0,
                       reuse_share_of_suitable=1.0):
    """Can the cut build the fill?  Borrow and waste after losses.

    Raw totals flatter a scheme three ways, and each is stripped
    out here: shrinkage (compacted fill consumes
    ``1 / (1 - shrinkage)`` bank m3 per m3), unsuitable material
    in the cut (``unsuitable_share_of_cut`` -- topsoil, gypsiferous
    or saline horizons, oversize rock), and suitable material that
    still cannot be reused where it arises
    (``reuse_share_of_suitable`` -- wrong grading for the layer,
    programme mismatch, contamination).  What survives is compared
    with the fill's bank requirement to give borrow (bank,
    compacted-equivalent and loose-to-haul) and waste (everything
    excavated that does not end up in fill, including surplus
    suitable material).  ``self_sufficiency_share`` is the share
    of the compacted fill the reusable cut can build; below 1.0
    the remainder is a borrow-pit problem
    (:func:`borrow_pit_plan`), and the loose borrow volume is the
    fleet problem (:func:`earthworks_truck_fleet`).
    """
    cut = _nonnegative("cut_bank_m3", cut_bank_m3)
    fill = _nonnegative("fill_compacted_m3", fill_compacted_m3)
    unsuitable = _share("unsuitable_share_of_cut",
                        unsuitable_share_of_cut)
    reuse = _share("reuse_share_of_suitable", reuse_share_of_suitable)
    label, swell, shrinkage = _factors(material_type, swell_share,
                                       shrinkage_share)
    suitable = cut * (1.0 - unsuitable)
    reusable = suitable * reuse
    fill_bank_needed = fill / (1.0 - shrinkage)
    used = min(reusable, fill_bank_needed)
    borrow_bank = max(0.0, fill_bank_needed - reusable)
    waste_bank = cut - used
    yield_compacted = reusable * (1.0 - shrinkage)
    if fill == 0:
        rating = "no_fill_all_cut_is_waste_or_export"
        self_sufficiency = None
    elif borrow_bank == 0 and waste_bank <= 0.01 * max(cut, 1.0):
        rating = "balanced"
        self_sufficiency = 1.0
    elif borrow_bank > 0:
        rating = "borrow_required"
        self_sufficiency = min(1.0, yield_compacted / fill)
    else:
        rating = "surplus_waste"
        self_sufficiency = 1.0
    return {
        "material_type": label,
        "swell_share": swell,
        "shrinkage_share": shrinkage,
        "cut_bank_m3": cut,
        "fill_compacted_m3": fill,
        "unsuitable_share_of_cut": unsuitable,
        "reuse_share_of_suitable": reuse,
        "suitable_cut_bank_m3": round(suitable, 2),
        "reusable_cut_bank_m3": round(reusable, 2),
        "reusable_yield_compacted_m3": round(yield_compacted, 2),
        "fill_bank_requirement_m3": round(fill_bank_needed, 2),
        "borrow_bank_m3": round(borrow_bank, 2),
        "borrow_compacted_equivalent_m3": round(
            borrow_bank * (1.0 - shrinkage), 2),
        "borrow_loose_to_haul_m3": round(
            borrow_bank * (1.0 + swell), 2),
        "waste_bank_m3": round(waste_bank, 2),
        "waste_loose_to_haul_m3": round(waste_bank * (1.0 + swell), 2),
        "self_sufficiency_share": (
            round(self_sufficiency, 4)
            if self_sufficiency is not None else None),
        "rating": rating,
        "screening_only": True,
    }


# ---------------------------------------------------------------- mass haul
def mass_haul(stations, material_type=None, shrinkage_share=None,
              free_haul_distance_m=1000.0,
              overhaul_rate_per_m3_km=None):
    """Mass-haul (Brückner) ordinates, balance points and overhaul.

    The mass ordinate at a chainage is the cumulative net bank
    volume from the start: cut bank minus fill converted to bank
    equivalent at the stated shrinkage.  A rising ordinate is
    surplus cut accumulating (material to haul forward or waste);
    a falling ordinate is fill consuming it.  Where the ordinate
    returns to zero the earthworks balance up to that chainage --
    a balance point, interpolated linearly within the segment (a
    screening approximation: with linearly varying areas the true
    ordinate is parabolic, so balance points are indicative, not
    setting-out).  The final ordinate is the scheme's borrow
    (negative) or waste (positive) on totals alone.

    Haul effort is screened from the area between the mass curve
    and the zero line, the classical haul moment
    ``integral |ordinate| dx`` (m3·m), divided by the ordinate
    range (peak-to-trough) to give a screening average haul
    distance -- exact for a single triangular loop, indicative
    when several loops and a borrow/waste tail are mixed, and
    stated as such rather than dressed up as loop-by-loop
    balancing-line optimisation.  Haul beyond
    ``free_haul_distance_m`` (the distance included in the
    excavation rate, a contract input -- default 1,000 m is a
    placeholder) is overhaul: ``overhaul_m3_km`` is the volume
    range times the excess average distance, priced if
    ``overhaul_rate_per_m3_km`` is given.  A scheme can balance
    perfectly on totals and still carry heavy overhaul if the cut
    is kilometres from the fill; that is the number this function
    exists to surface before a grader is set to work.
    """
    parsed = _stations(stations)
    label, _swell, shrinkage = _factors(material_type, None,
                                        shrinkage_share)
    free_haul = _nonnegative("free_haul_distance_m",
                             free_haul_distance_m)
    rate = (None if overhaul_rate_per_m3_km is None
            else _nonnegative("overhaul_rate_per_m3_km",
                              overhaul_rate_per_m3_km))
    segments = _segment_volumes(parsed, shrinkage)
    ordinates = [{"chainage_m": parsed[0][0], "ordinate_bank_m3": 0.0}]
    for segment in segments:
        ordinates.append({
            "chainage_m": segment["to_chainage_m"],
            "ordinate_bank_m3": round(segment["_cumulative_exact"], 2),
        })

    balance_points = []
    haul_moment = 0.0
    signed_area = 0.0
    rising_length = falling_length = 0.0
    previous = 0.0
    for segment in segments:
        y1 = previous
        y2 = segment["_cumulative_exact"]
        previous = y2
        length = segment["to_chainage_m"] - segment["from_chainage_m"]
        signed_area += length * (y1 + y2) / 2.0
        if segment["_net_exact"] > 0:
            rising_length += length
        elif segment["_net_exact"] < 0:
            falling_length += length
        if y1 == 0.0 or y1 * y2 > 0:
            haul_moment += length * (abs(y1) + abs(y2)) / 2.0
        elif y2 == 0.0:
            haul_moment += length * abs(y1) / 2.0
        else:
            # Zero crossing inside the segment: two triangles.
            frac = abs(y1) / (abs(y1) + abs(y2))
            haul_moment += length * (
                frac * abs(y1) + (1.0 - frac) * abs(y2)) / 2.0
        if y1 != 0.0 and y2 == 0.0:
            balance_points.append(segment["to_chainage_m"])
        elif y1 * y2 < 0:
            frac = abs(y1) / (abs(y1) + abs(y2))
            balance_points.append(round(
                segment["from_chainage_m"] + frac * length, 2))

    values = [o["ordinate_bank_m3"] for o in ordinates]
    peak = max(ordinates, key=lambda o: o["ordinate_bank_m3"])
    trough = min(ordinates, key=lambda o: o["ordinate_bank_m3"])
    ordinate_range = peak["ordinate_bank_m3"] - trough["ordinate_bank_m3"]
    final = values[-1]
    average_haul = (haul_moment / ordinate_range
                    if ordinate_range > 0 else 0.0)
    excess = max(0.0, average_haul - free_haul)
    overhaul_m3_km = ordinate_range * excess / 1000.0
    if ordinate_range == 0:
        rating = "no_earthworks"
    elif final < -0.01 * ordinate_range:
        rating = "net_borrow"
    elif final > 0.01 * ordinate_range:
        rating = "net_waste"
    elif excess > 0:
        rating = "balanced_but_overhaul_beyond_free_haul"
    else:
        rating = "balanced_within_free_haul"
    for segment in segments:
        for key in [k for k in segment if k.startswith("_")]:
            segment.pop(key)
    return {
        "material_type": label,
        "shrinkage_share": shrinkage,
        "ordinates": ordinates,
        "segments": segments,
        "balance_points_m": balance_points,
        "final_ordinate_bank_m3": round(final, 2),
        "borrow_bank_m3": round(max(0.0, -final), 2),
        "waste_bank_m3": round(max(0.0, final), 2),
        "peak_ordinate_bank_m3": peak["ordinate_bank_m3"],
        "peak_chainage_m": peak["chainage_m"],
        "trough_ordinate_bank_m3": trough["ordinate_bank_m3"],
        "trough_chainage_m": trough["chainage_m"],
        "ordinate_range_bank_m3": round(ordinate_range, 2),
        "rising_length_m": round(rising_length, 2),
        "falling_length_m": round(falling_length, 2),
        "haul_moment_m3_m": round(haul_moment, 2),
        "signed_mass_area_m3_m": round(signed_area, 2),
        "average_haul_distance_m": round(average_haul, 2),
        "free_haul_distance_m": free_haul,
        "overhaul_distance_m": round(excess, 2),
        "overhaul_m3_km": round(overhaul_m3_km, 2),
        "overhaul_cost": (round(overhaul_m3_km * rate, 2)
                          if rate is not None else None),
        "rating": rating,
        "screening_only": True,
    }


# --------------------------------------------------------------- truck fleet
def earthworks_truck_fleet(volume_bank_m3, haul_distance_km,
                           truck_capacity_loose_m3, load_time_min,
                           loaded_speed_kmh=30.0,
                           empty_speed_kmh=40.0,
                           dump_and_spot_min=2.0,
                           material_type=None, swell_share=None,
                           efficiency_share=0.83,
                           working_hours_per_day=10.0,
                           available_days=None,
                           trucks_available=None,
                           excavator_production_bank_m3_per_h=None,
                           truck_cost_per_hour=None,
                           excavator_cost_per_hour=None):
    """Size an earthworks truck fleet from its cycle time.

    One cycle is load + loaded haul + dump/spot + empty return,
    at stated speeds for the actual haul road (a graded desert
    haul road and a public highway are different numbers; both
    are inputs).  The truck carries loose volume, so a load is
    ``capacity / (1 + swell)`` bank m3 -- sizing on bank volume
    directly undersizes the fleet by the swell, every day.
    ``efficiency_share`` (default 0.83, the classic 50-minute
    hour) discounts production for queuing, refuelling, minor
    delays and operator breaks; it is a stated placeholder to
    replace with timed cycles.

    The fleet is sized three ways, because they answer different
    questions: trucks to match the excavator
    (``ceil(cycle / load_time)``, the balance point below which
    the excavator waits and above which trucks queue), trucks to
    finish in ``available_days``, and -- with
    ``trucks_available`` -- how long the fleet on site actually
    takes, with system production capped by the excavator if its
    production is stated, so adding trucks past the balance point
    honestly stops helping.  Utilisations show which machine is
    the bottleneck.  Costs, when hourly rates are given, are
    fleet-plus-excavator over the duration, per bank m3 moved.
    """
    volume = _nonnegative("volume_bank_m3", volume_bank_m3)
    distance = _nonnegative("haul_distance_km", haul_distance_km)
    capacity = _positive("truck_capacity_loose_m3",
                         truck_capacity_loose_m3)
    load_time = _positive("load_time_min", load_time_min)
    loaded_speed = _positive("loaded_speed_kmh", loaded_speed_kmh)
    empty_speed = _positive("empty_speed_kmh", empty_speed_kmh)
    dump_time = _nonnegative("dump_and_spot_min", dump_and_spot_min)
    efficiency = _share("efficiency_share", efficiency_share,
                        allow_zero=False)
    hours_per_day = _positive("working_hours_per_day",
                              working_hours_per_day)
    _require(hours_per_day <= 24, "working_hours_per_day must be <= 24")
    days = (None if available_days is None
            else _positive("available_days", available_days))
    trucks_given = (None if trucks_available is None
                    else _whole("trucks_available", trucks_available,
                                minimum=1))
    excavator_prod = (
        None if excavator_production_bank_m3_per_h is None
        else _positive("excavator_production_bank_m3_per_h",
                       excavator_production_bank_m3_per_h))
    truck_cost = (None if truck_cost_per_hour is None
                  else _nonnegative("truck_cost_per_hour",
                                    truck_cost_per_hour))
    excavator_cost = (None if excavator_cost_per_hour is None
                      else _nonnegative("excavator_cost_per_hour",
                                        excavator_cost_per_hour))
    label, swell, _shrinkage = _factors(material_type, swell_share,
                                        None)

    loose_total = volume * (1.0 + swell)
    bank_per_load = capacity / (1.0 + swell)
    loaded_min = 60.0 * distance / loaded_speed
    return_min = 60.0 * distance / empty_speed
    cycle_min = load_time + loaded_min + dump_time + return_min
    loads = math.ceil(loose_total / capacity - 1e-9) if volume else 0
    per_truck_bank_h = bank_per_load * 60.0 / cycle_min * efficiency
    trucks_to_match = math.ceil(cycle_min / load_time - 1e-9)
    trucks_for_deadline = (
        None if days is None else max(1, math.ceil(
            volume / (per_truck_bank_h * hours_per_day * days) - 1e-9))
        if volume else 0)
    if trucks_given is not None:
        fleet, basis = trucks_given, "trucks_available"
    elif trucks_for_deadline:
        fleet, basis = trucks_for_deadline, "available_days"
    else:
        fleet, basis = trucks_to_match, "match_excavator_cycle"
    fleet_prod = fleet * per_truck_bank_h
    system_prod = (min(fleet_prod, excavator_prod)
                   if excavator_prod is not None else fleet_prod)
    duration_h = volume / system_prod if volume else 0.0
    total_cost = None
    if truck_cost is not None:
        total_cost = fleet * truck_cost * duration_h
        if excavator_cost is not None:
            total_cost += excavator_cost * duration_h
    if volume == 0:
        rating = "nothing_to_haul"
    elif excavator_prod is not None and fleet_prod < excavator_prod:
        rating = "truck_limited_excavator_waits"
    elif excavator_prod is not None and fleet_prod > excavator_prod:
        rating = "excavator_limited_trucks_queue"
    elif fleet < trucks_to_match:
        rating = "below_cycle_balance_point"
    elif fleet > trucks_to_match:
        rating = "above_cycle_balance_point_trucks_queue"
    else:
        rating = "balanced_fleet"
    return {
        "material_type": label,
        "swell_share": swell,
        "volume_bank_m3": volume,
        "volume_loose_m3": round(loose_total, 2),
        "haul_distance_km": distance,
        "truck_capacity_loose_m3": capacity,
        "bank_m3_per_load": round(bank_per_load, 2),
        "loads_required": loads,
        "cycle_components_min": {
            "load": round(load_time, 2),
            "loaded_haul": round(loaded_min, 2),
            "dump_and_spot": round(dump_time, 2),
            "empty_return": round(return_min, 2),
        },
        "cycle_time_min": round(cycle_min, 2),
        "efficiency_share": efficiency,
        "production_per_truck_bank_m3_per_h": round(per_truck_bank_h, 2),
        "production_per_truck_bank_m3_per_day": round(
            per_truck_bank_h * hours_per_day, 2),
        "trips_per_truck_per_day": round(
            hours_per_day * 60.0 * efficiency / cycle_min, 2),
        "trucks_to_match_excavator": trucks_to_match,
        "trucks_for_deadline": trucks_for_deadline,
        "fleet_size": fleet,
        "fleet_basis": basis,
        "fleet_production_bank_m3_per_h": round(fleet_prod, 2),
        "excavator_production_bank_m3_per_h": excavator_prod,
        "system_production_bank_m3_per_h": round(system_prod, 2),
        "excavator_utilisation_share": (
            round(min(1.0, fleet_prod / excavator_prod), 4)
            if excavator_prod is not None else None),
        "truck_utilisation_share": (
            round(system_prod / fleet_prod, 4) if fleet_prod else None),
        "duration_hours": round(duration_h, 2),
        "duration_days": round(duration_h / hours_per_day, 2),
        "working_hours_per_day": hours_per_day,
        "total_cost": (round(total_cost, 2)
                       if total_cost is not None else None),
        "cost_per_bank_m3": (
            round(total_cost / volume, 2)
            if total_cost is not None and volume else None),
        "rating": rating,
        "screening_only": True,
    }


# ---------------------------------------------------------------- borrow pits
def borrow_pit_plan(borrow_needed_compacted_m3, pits,
                    material_type=None, swell_share=None,
                    shrinkage_share=None,
                    truck_capacity_loose_m3=None):
    """Allocate a borrow requirement across pits by delivered cost.

    The requirement is stated in compacted fill m3 -- the deficit
    from :func:`earthworks_balance` / :func:`mass_haul` -- and
    converted to bank excavation at the stated shrinkage and to
    loose haul at the stated swell, so pits are compared on the
    cost of a compacted cubic metre in the embankment, not a bank
    cubic metre in the ground.  Each pit is a dict:

    ``name`` (unique), ``haul_distance_km``,
    ``available_bank_m3`` (``None`` = unlimited),
    ``excavation_cost_per_bank_m3``,
    ``royalty_per_bank_m3`` (default 0),
    ``haul_cost_per_loose_m3_km`` and ``fixed_cost`` (default 0 --
    mobilisation, access track, reinstatement bond).

    Delivered cost per bank m3 is excavation + royalty +
    haul rate x (1 + swell) x distance: haul is paid on loose
    volume, which is why a cheap pit far away loses to a dearer
    pit nearby once distance and swell are priced -- the ranking
    this function exists to make explicit.  Allocation is greedy
    cheapest-delivered-first up to each pit's availability, a
    screening allocation: fixed costs are totalled for pits
    actually used but do not influence the ranking, so where
    fixed costs are large relative to the volume taken from a
    pit, compare the reported totals for alternative allocations
    before committing.  Any shortfall against total availability
    is reported as unmet, never silently assumed away.
    """
    needed_compacted = _nonnegative("borrow_needed_compacted_m3",
                                    borrow_needed_compacted_m3)
    _require(isinstance(pits, (list, tuple)) and pits,
             "pits must be a non-empty list of pit dicts")
    truck_capacity = (None if truck_capacity_loose_m3 is None
                      else _positive("truck_capacity_loose_m3",
                                     truck_capacity_loose_m3))
    label, swell, shrinkage = _factors(material_type, swell_share,
                                       shrinkage_share)
    needed_bank = needed_compacted / (1.0 - shrinkage)

    assessed = []
    names = set()
    for pit in pits:
        _require(isinstance(pit, dict), "each pit must be a dict")
        name = pit.get("name")
        _require(isinstance(name, str) and name.strip(),
                 "each pit needs a non-empty name")
        _require(name not in names, f"duplicate pit name {name!r}")
        names.add(name)
        for key in ("haul_distance_km", "excavation_cost_per_bank_m3",
                    "haul_cost_per_loose_m3_km"):
            _require(key in pit, f"pit {name!r} needs {key}")
        distance = _nonnegative("haul_distance_km",
                                pit["haul_distance_km"])
        excavation = _nonnegative("excavation_cost_per_bank_m3",
                                  pit["excavation_cost_per_bank_m3"])
        royalty = _nonnegative("royalty_per_bank_m3",
                               pit.get("royalty_per_bank_m3", 0.0))
        haul_rate = _nonnegative("haul_cost_per_loose_m3_km",
                                 pit["haul_cost_per_loose_m3_km"])
        fixed = _nonnegative("fixed_cost", pit.get("fixed_cost", 0.0))
        available = pit.get("available_bank_m3")
        available = (None if available is None
                     else _nonnegative("available_bank_m3", available))
        haul_per_bank = haul_rate * (1.0 + swell) * distance
        delivered_bank = excavation + royalty + haul_per_bank
        assessed.append({
            "name": name,
            "haul_distance_km": distance,
            "available_bank_m3": available,
            "excavation_cost_per_bank_m3": excavation,
            "royalty_per_bank_m3": royalty,
            "haul_cost_per_loose_m3_km": haul_rate,
            "fixed_cost": fixed,
            "haul_cost_per_bank_m3": round(haul_per_bank, 2),
            "delivered_cost_per_bank_m3": round(delivered_bank, 2),
            "delivered_cost_per_compacted_m3": round(
                delivered_bank / (1.0 - shrinkage), 2),
            "_delivered_bank_exact": delivered_bank,
        })
    assessed.sort(key=lambda p: (p["_delivered_bank_exact"],
                                 p["haul_distance_km"], p["name"]))

    remaining = needed_bank
    total_cost = 0.0
    allocated_bank = 0.0
    weighted_distance = 0.0
    for pit in assessed:
        take = 0.0
        if remaining > 0:
            take = (remaining if pit["available_bank_m3"] is None
                    else min(remaining, pit["available_bank_m3"]))
        pit["allocated_bank_m3"] = round(take, 2)
        pit["allocated_compacted_m3"] = round(
            take * (1.0 - shrinkage), 2)
        pit["allocated_loose_m3"] = round(take * (1.0 + swell), 2)
        pit["remaining_available_bank_m3"] = (
            None if pit["available_bank_m3"] is None
            else round(pit["available_bank_m3"] - take, 2))
        pit["used"] = bool(take > 0)
        pit_cost = (take * pit["_delivered_bank_exact"]
                    + (pit["fixed_cost"] if take > 0 else 0.0))
        pit["allocated_cost"] = round(pit_cost, 2)
        pit["loads_required"] = (
            None if truck_capacity is None
            else (math.ceil(take * (1.0 + swell) / truck_capacity
                            - 1e-9) if take else 0))
        total_cost += pit_cost
        allocated_bank += take
        weighted_distance += take * pit["haul_distance_km"]
        remaining -= take
        pit.pop("_delivered_bank_exact")

    unmet_bank = max(0.0, needed_bank - allocated_bank)
    loose_hauled = allocated_bank * (1.0 + swell)
    if needed_compacted == 0:
        rating = "no_borrow_needed"
    elif unmet_bank > 1e-9:
        rating = "insufficient_borrow_available"
    elif sum(1 for p in assessed if p["used"]) == 1:
        rating = "single_pit_supplies_all"
    else:
        rating = "split_across_pits_cheapest_first"
    return {
        "material_type": label,
        "swell_share": swell,
        "shrinkage_share": shrinkage,
        "borrow_needed_compacted_m3": needed_compacted,
        "borrow_needed_bank_m3": round(needed_bank, 2),
        "borrow_needed_loose_m3": round(needed_bank * (1.0 + swell), 2),
        "pits_ranked_by_delivered_cost": assessed,
        "allocated_bank_m3": round(allocated_bank, 2),
        "allocated_compacted_m3": round(
            allocated_bank * (1.0 - shrinkage), 2),
        "unmet_bank_m3": round(unmet_bank, 2),
        "unmet_compacted_m3": round(unmet_bank * (1.0 - shrinkage), 2),
        "pits_used": sum(1 for p in assessed if p["used"]),
        "weighted_average_haul_distance_km": (
            round(weighted_distance / allocated_bank, 2)
            if allocated_bank else None),
        "loose_hauled_m3": round(loose_hauled, 2),
        "haul_loose_m3_km": round(sum(
            p["allocated_loose_m3"] * p["haul_distance_km"]
            for p in assessed), 2),
        "loads_required": (
            None if truck_capacity is None
            else sum(p["loads_required"] for p in assessed)),
        "total_cost": round(total_cost, 2),
        "cost_per_compacted_m3": (
            round(total_cost / (allocated_bank * (1.0 - shrinkage)), 2)
            if allocated_bank else None),
        "cheapest_pit": assessed[0]["name"],
        "rating": rating,
        "screening_only": True,
    }


# --------------------------------------------------- compaction and topsoil
def compaction_production(fill_compacted_m3, layer_thickness_m=0.25,
                          roller_width_m=2.1, roller_speed_kmh=4.0,
                          passes=6, efficiency_share=0.83,
                          fill_area_m2=None,
                          dry_density_t_per_m3=None,
                          moisture_increase_share=None):
    """Screen roller compaction production and conditioning water.

    Compacted production is ``width x speed x layer thickness x
    efficiency / passes``: the passes divisor is why doubling the
    specified passes halves output, and why a thinner layer --
    sometimes imposed by the material, not the roller -- costs
    programme twice over (more layers, same passes each).  All
    values are stated placeholders for the actual plant and
    specification; the required passes and layer thickness come
    from the compaction specification and trial section, not from
    this screen.  With ``fill_area_m2`` the number of layers over
    that footprint is reported.

    With a dry density and a moisture increase (fraction of dry
    mass, e.g. 0.03 to raise moisture by three percentage points)
    the conditioning water is sized: dry mass x moisture increase,
    in m3 of water.  In arid borrow areas that water is itself a
    hauled material with a fleet and a source, and it belongs in
    the earthworks plan next to the soil, not as an afterthought.
    """
    fill = _nonnegative("fill_compacted_m3", fill_compacted_m3)
    thickness = _positive("layer_thickness_m", layer_thickness_m)
    width = _positive("roller_width_m", roller_width_m)
    speed = _positive("roller_speed_kmh", roller_speed_kmh)
    pass_count = _whole("passes", passes, minimum=1)
    efficiency = _share("efficiency_share", efficiency_share,
                        allow_zero=False)
    area = (None if fill_area_m2 is None
            else _positive("fill_area_m2", fill_area_m2))
    density = (None if dry_density_t_per_m3 is None
               else _positive("dry_density_t_per_m3",
                              dry_density_t_per_m3))
    moisture = (None if moisture_increase_share is None
                else _share("moisture_increase_share",
                            moisture_increase_share))
    _require((density is None) == (moisture is None),
             "dry_density_t_per_m3 and moisture_increase_share "
             "must be given together")
    production = (width * speed * 1000.0 * thickness * efficiency
                  / pass_count)
    hours = fill / production if fill else 0.0
    water_m3 = (None if density is None
                else fill * density * moisture)
    return {
        "fill_compacted_m3": fill,
        "layer_thickness_m": thickness,
        "roller_width_m": width,
        "roller_speed_kmh": speed,
        "passes": pass_count,
        "efficiency_share": efficiency,
        "production_compacted_m3_per_h": round(production, 2),
        "roller_hours": round(hours, 2),
        "layers_over_fill_area": (
            None if area is None
            else math.ceil(fill / (area * thickness) - 1e-9)
            if fill else 0),
        "production_if_passes_doubled_m3_per_h": round(
            production / 2.0, 2),
        "dry_density_t_per_m3": density,
        "moisture_increase_share": moisture,
        "conditioning_water_m3": (round(water_m3, 2)
                                  if water_m3 is not None else None),
        "rating": ("nothing_to_compact" if fill == 0
                   else "production_screened"),
        "screening_only": True,
    }


def topsoil_strip(area_m2, strip_depth_m=0.20, material_type="topsoil",
                  swell_share=None, stockpile_height_m=None,
                  stockpile_shape_factor=0.6):
    """Topsoil strip volume and stockpile footprint.

    Stripped topsoil is bank volume ``area x depth`` that is
    almost never structural fill: it is stockpiled for respreading
    on slopes and verges, so it appears in the earthworks balance
    as unsuitable cut and in the site layout as a stockpile whose
    footprint -- loose volume divided by height and a stated shape
    factor (0.6 for a typical windrow/trapezoid heap, 1.0 would be
    a box) -- competes for the same corridor width as the haul
    road.  Depth is a survey input: strip too shallow and organic
    material contaminates the formation, too deep and borrow is
    wasted replacing it.
    """
    area = _nonnegative("area_m2", area_m2)
    depth = _positive("strip_depth_m", strip_depth_m)
    height = (None if stockpile_height_m is None
              else _positive("stockpile_height_m", stockpile_height_m))
    shape = _share("stockpile_shape_factor", stockpile_shape_factor,
                   allow_zero=False)
    label, swell, _shrinkage = _factors(material_type, swell_share,
                                        None)
    bank = area * depth
    loose = bank * (1.0 + swell)
    return {
        "material_type": label,
        "swell_share": swell,
        "area_m2": area,
        "strip_depth_m": depth,
        "strip_bank_m3": round(bank, 2),
        "strip_loose_m3": round(loose, 2),
        "stockpile_height_m": height,
        "stockpile_shape_factor": shape,
        "stockpile_footprint_m2": (
            round(loose / (height * shape), 2)
            if height is not None else None),
        "rating": ("nothing_to_strip" if area == 0
                   else "strip_and_stockpile"),
        "screening_only": True,
    }
