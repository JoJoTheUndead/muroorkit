"""Public-realm screening -- plazas, furniture, canopy, cafes, markets.

Preliminary / educational estimates, in the spirit of the rest of
MuroorKit: every density, spacing, clear width, survival rate and
flow rate below is a *stated assumption* to calibrate with local
survey data (crowd counts at the governing hour, furniture audits,
canopy surveys, footway measurements, market-day traffic counts),
not a design standard and not an official specification of any
Saudi authority.  In particular the default clear footway width,
emergency-lane width and furniture spacings are screening values
chosen so the arithmetic is transparent and replaceable -- the
governing municipal / civil-defence requirement, where one exists,
is an input to pass in, not a number asserted here.  No plaza,
street or market in any Saudi city is described anywhere in this
module; all such numbers are inputs.

Saudi context that motivates the screens: extreme summer heat makes
*shaded* capacity, not gross area, the binding number for a plaza or
market at midday, while evening use (after maghrib, Ramadan nights,
weekend markets) can fill the same space comfortably; cafe seating
competing with a footway that must stay passable for wheelchairs,
prams and two people walking abreast; street trees whose canopy
target is only met years after planting, if the trees survive and
the irrigation budget holds; and market / festival street closures
whose displaced traffic partly evaporates and partly reroutes, with
an emergency lane that is not negotiable whatever the stall count.

How this composes with neighbours: linear tree spacing for shade
along a route is :func:`muroorkit.urban_design.street_tree_spacing_for_shade`
and shade continuity is ``shade_coverage_score`` there; here canopy
is treated as *area cover against a target*.  Pedestrian level of
service on a footway is in :mod:`muroorkit.pedestrian`; here the
question is the prior one -- how much width is left for walking
once furniture and cafe tables are placed.  Superblock filtering
and traffic evaporation at area scale are in
:mod:`muroorkit.urban_design`; here evaporation appears only as the
small diversion test for one closed market street.

Units are explicit in argument names.  Shares are fractions in
[0, 1], not percent.  Counts of people, trees, stalls and items are
whole numbers (floors for capacity, ceilings for provision, with
float-noise guards so an exact fit is not rounded the wrong way).
Pure standard library.
"""
import math

__all__ = [
    "PLAZA_AREA_PER_PERSON_M2",
    "FURNITURE_TARGET_SPACING_M",
    "plaza_capacity",
    "plaza_area_needed",
    "street_furniture_spacing_plan",
    "audit_street_furniture_spacing",
    "furniture_footway_clearance",
    "tree_canopy_target_plan",
    "tree_canopy_years_to_target",
    "outdoor_cafe_seating_capacity",
    "footway_width_needed_for_cafe_seating",
    "market_street_closure_plan",
]

# Stated screening densities (m2 of usable area per person).  These
# are planning assumptions in the range commonly used for crowd
# screening, not safety limits: a crowd-safety assessment for a real
# event needs its own density, flow and egress analysis.
PLAZA_AREA_PER_PERSON_M2 = {
    "lingering": 2.5,           # sitting, strolling, family groups
    "standing_event": 1.0,       # audience standing, room to move
    "dense_crowd": 0.5,         # packed standing, little movement
    "market_circulation": 2.0,  # browsing with bags / prams
}

# Stated screening spacings (m between items along one side).
# Replace with the governing streetscape palette where one exists.
FURNITURE_TARGET_SPACING_M = {
    "bench": 100.0,
    "bin": 50.0,
    "lighting_column": 30.0,
    "bicycle_parking": 100.0,
    "drinking_fountain": 200.0,
    "shade_structure": 50.0,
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


def _ceil_exact(exact):
    """Ceiling that does not round an exact fit up on float noise."""
    return math.ceil(exact - 1e-9) if exact > 0 else 0


def _ceil_to(value, digits):
    """Round a *needed* quantity up, so feeding it back still works."""
    factor = 10 ** digits
    return math.ceil(value * factor - 1e-9) / factor


def _floor_exact(exact):
    """Floor that does not round an exact fit down on float noise."""
    return math.floor(exact + 1e-9) if exact > 0 else 0


def _plaza_density(use_type, area_per_person_m2):
    _require(isinstance(use_type, str)
             and use_type in PLAZA_AREA_PER_PERSON_M2,
             f"use_type must be one of "
             f"{tuple(PLAZA_AREA_PER_PERSON_M2)}")
    if area_per_person_m2 is None:
        return PLAZA_AREA_PER_PERSON_M2[use_type]
    return _positive("area_per_person_m2", area_per_person_m2)


# ------------------------------------------------------------ plaza capacity
def plaza_capacity(gross_area_m2, usable_share=0.75,
                   use_type="lingering", area_per_person_m2=None,
                   expected_people=None, shaded_area_m2=None,
                   egress_width_m=None,
                   egress_flow_people_per_m_min=40.0):
    """How many people a plaza holds, and how the expected crowd fits.

    Capacity is usable area over area per person.  ``usable_share``
    (default 0.75, stated assumption) strips out planting, water
    features, cafe enclosures, level changes and the dead corners no
    crowd occupies -- survey it, because gross area flatters every
    plaza.  ``use_type`` picks a stated density from
    :data:`PLAZA_AREA_PER_PERSON_M2` (lingering 2.5 m2/person,
    standing event 1.0, dense crowd 0.5, market circulation 2.0);
    ``area_per_person_m2`` overrides it with a surveyed or
    event-specific value.  The same plaza therefore has several
    honest capacities, one per use, and quoting one without its use
    type is how a space gets over-programmed.

    With ``expected_people`` the screen reports utilisation and the
    realised area per person, banded spacious (>= 2 m2/person),
    comfortable (>= 1), dense (>= 0.5) and very_dense below that --
    stated bands for comparing options, not a crowd-safety verdict.

    ``shaded_area_m2`` is the shaded part of the *usable* area at the
    hour that matters (a plaza shaded at 09:00 can be bare at
    15:00; in Saudi summer the governing hour is usually the hottest
    hour of intended use, and an evening event should be audited at
    its own hour, not midday).  It yields a shaded capacity and how
    much of the expected crowd would be left unshaded -- often the
    number that actually decides whether the event works.

    ``egress_width_m`` is the total clear width of exits;
    ``egress_flow_people_per_m_min`` (default 40, stated screening
    assumption) turns it into a simple clear-the-plaza time for the
    capacity crowd and for the expected crowd.  This is a sanity
    check on exit provision, not an evacuation design: it assumes
    everyone moves to the exits at once and the exits flow evenly.
    """
    gross = _positive("gross_area_m2", gross_area_m2)
    usable_share = _share("usable_share", usable_share,
                          allow_zero=False)
    density = _plaza_density(use_type, area_per_person_m2)
    expected = (None if expected_people is None else
                _nonnegative("expected_people", expected_people))
    shaded = (None if shaded_area_m2 is None else
              _nonnegative("shaded_area_m2", shaded_area_m2))
    egress_width = (None if egress_width_m is None else
                    _positive("egress_width_m", egress_width_m))
    flow = _positive("egress_flow_people_per_m_min",
                     egress_flow_people_per_m_min)
    _require(flow <= 200.0,
             "egress_flow_people_per_m_min must be <= 200")

    usable = gross * usable_share
    _require(shaded is None or shaded <= usable + 1e-9,
             "shaded_area_m2 cannot exceed the usable area "
             "(gross_area_m2 * usable_share)")
    capacity = _floor_exact(usable / density)
    if expected is None:
        utilisation = None
        area_per_person = None
        comfort = "expected_not_stated"
        headroom = None
    else:
        utilisation = expected / capacity if capacity else None
        area_per_person = usable / expected if expected else None
        comfort = ("empty" if expected == 0 else
                   "spacious" if area_per_person >= 2.0 else
                   "comfortable" if area_per_person >= 1.0 else
                   "dense" if area_per_person >= 0.5 else "very_dense")
        headroom = capacity - expected
    shaded_capacity = (None if shaded is None
                       else _floor_exact(shaded / density))
    egress_rate = (None if egress_width is None
                   else egress_width * flow)
    return {
        "gross_area_m2": gross,
        "usable_share": usable_share,
        "usable_area_m2": round(usable, 2),
        "unusable_area_m2": round(gross - usable, 2),
        "use_type": use_type,
        "area_per_person_m2": density,
        "capacity_people": capacity,
        "capacity_per_ha_gross": round(capacity / (gross / 10_000.0), 2),
        "expected_people": expected,
        "utilization": (round(utilisation, 4)
                        if utilisation is not None else None),
        "headroom_people": (round(headroom, 2)
                            if headroom is not None else None),
        "fits_expected": (None if expected is None
                          else bool(expected <= capacity)),
        "area_per_person_at_expected_m2": (
            round(area_per_person, 3)
            if area_per_person is not None else None),
        "comfort_band": comfort,
        "shaded_area_m2": shaded,
        "shaded_share_of_usable": (
            round(shaded / usable, 4) if shaded is not None else None),
        "shaded_capacity_people": shaded_capacity,
        "expected_people_unshaded": (
            None if shaded is None or expected is None
            else round(max(0.0, expected - shaded_capacity), 2)),
        "egress_width_m": egress_width,
        "egress_rate_people_per_min": (
            round(egress_rate, 2) if egress_rate is not None else None),
        "minutes_to_clear_capacity": (
            round(capacity / egress_rate, 3)
            if egress_rate else None),
        "minutes_to_clear_expected": (
            None if not egress_rate or expected is None
            else round(expected / egress_rate, 3)),
        "screening_only": True,
    }


def plaza_area_needed(people, usable_share=0.75, use_type="lingering",
                      area_per_person_m2=None,
                      shaded_share_of_people=0.0,
                      existing_gross_area_m2=None):
    """Inverse of :func:`plaza_capacity`: area to provide for a crowd.

    Usable area needed is ``people * area_per_person``; gross area
    grosses that up by ``usable_share``, so a more obstructed design
    (planting, enclosures, level changes) honestly needs a bigger
    site for the same crowd.  ``shaded_share_of_people`` is the share
    of the crowd that must be able to stand in shade at the governing
    hour (default 0 -- state it explicitly for a daytime summer use,
    where it is usually the binding requirement); the shaded area is
    part of the usable area, not additional to it.
    ``existing_gross_area_m2`` turns the answer into a shortfall or
    surplus against a real site.  Feeding ``gross_area_needed_m2``
    back into :func:`plaza_capacity` at the same density recovers at
    least ``people`` (the tests check this round trip).
    """
    crowd = _nonnegative("people", people)
    usable_share = _share("usable_share", usable_share,
                          allow_zero=False)
    density = _plaza_density(use_type, area_per_person_m2)
    shaded_share = _share("shaded_share_of_people",
                          shaded_share_of_people)
    existing = (None if existing_gross_area_m2 is None else
                _nonnegative("existing_gross_area_m2",
                             existing_gross_area_m2))

    usable_needed = crowd * density
    gross_needed = usable_needed / usable_share
    shaded_needed = crowd * shaded_share * density
    return {
        "people": crowd,
        "use_type": use_type,
        "area_per_person_m2": density,
        "usable_share": usable_share,
        "usable_area_needed_m2": _ceil_to(usable_needed, 2),
        "gross_area_needed_m2": _ceil_to(gross_needed, 2),
        "gross_area_needed_ha": round(gross_needed / 10_000.0, 4),
        "unusable_area_allowance_m2": round(
            gross_needed - usable_needed, 2),
        "shaded_share_of_people": shaded_share,
        "shaded_area_needed_m2": _ceil_to(shaded_needed, 2),
        "unshaded_usable_area_m2": round(usable_needed - shaded_needed,
                                         2),
        "existing_gross_area_m2": existing,
        "area_shortfall_m2": (None if existing is None else
                              round(max(0.0, gross_needed - existing),
                                    2)),
        "area_surplus_m2": (None if existing is None else
                            round(max(0.0, existing - gross_needed),
                                  2)),
        "existing_is_enough": (None if existing is None
                               else bool(existing >= gross_needed)),
        "screening_only": True,
    }


# ------------------------------------------------------- street furniture
def street_furniture_spacing_plan(street_length_m, item_type="bench",
                                  target_spacing_m=None,
                                  existing_items=0, sides=1,
                                  unit_cost=None):
    """How many items of street furniture a street needs, by spacing.

    ``item_type`` picks a stated screening spacing from
    :data:`FURNITURE_TARGET_SPACING_M` (bench 100 m, bin 50 m,
    lighting column 30 m, bicycle parking 100 m, drinking fountain
    200 m, shade structure 50 m); ``target_spacing_m`` overrides it.
    Items needed is one per spacing interval per side
    (``ceil(length / spacing) * sides``; end items are shared with
    the adjoining segment, so a network is not double-counted) --
    the same convention as tree spacing in
    :mod:`muroorkit.urban_design`.  ``sides`` is 1 or 2 footways
    (more for a median row as well).

    ``existing_items`` is the total already on the street, both
    sides; its implied spacing assumes they are split evenly between
    sides, which is exactly the assumption an audit
    (:func:`audit_street_furniture_spacing`) exists to check -- ten
    benches clustered at one end meet the count and fail the street.
    ``unit_cost`` (currency per item, installed) prices only the
    shortfall: the additional programme, not the whole street.
    """
    length = _positive("street_length_m", street_length_m)
    _require(isinstance(item_type, str)
             and item_type in FURNITURE_TARGET_SPACING_M,
             f"item_type must be one of "
             f"{tuple(FURNITURE_TARGET_SPACING_M)}")
    spacing = (FURNITURE_TARGET_SPACING_M[item_type]
               if target_spacing_m is None
               else _positive("target_spacing_m", target_spacing_m))
    existing = _whole("existing_items", existing_items)
    side_count = _whole("sides", sides, minimum=1)
    cost = (None if unit_cost is None
            else _nonnegative("unit_cost", unit_cost))

    per_side = _ceil_exact(length / spacing)
    needed = per_side * side_count
    shortfall = max(0, needed - existing)
    return {
        "street_length_m": length,
        "item_type": item_type,
        "target_spacing_m": spacing,
        "sides": side_count,
        "items_needed_per_side": per_side,
        "items_needed": needed,
        "achieved_spacing_m": round(length / per_side, 3),
        "items_per_km": round(needed / (length / 1000.0), 3),
        "existing_items": existing,
        "existing_implied_spacing_m": (
            round(length * side_count / existing, 3)
            if existing else None),
        "item_shortfall": shortfall,
        "item_surplus": max(0, existing - needed),
        "meets_target_count": bool(existing >= needed),
        "unit_cost": cost,
        "additional_cost": (None if cost is None
                            else round(shortfall * cost, 2)),
        "screening_only": True,
    }


def audit_street_furniture_spacing(route_length_m, item_positions_m,
                                   target_max_gap_m):
    """Audit surveyed furniture positions against a maximum gap.

    The count-based plan above cannot see clustering; this can.
    ``item_positions_m`` are distances along the route from one end
    (either side pooled, or audit each side separately -- pooling
    two sides hides a bare side, so separate audits are the honest
    default).  Gaps are measured from the route start to the first
    item, between consecutive items, and from the last item to the
    route end: a bench 5 m from the start does nothing for the last
    400 m.  Positions may be given in any order (they are sorted);
    duplicates and positions outside the route raise, since both
    mean the survey and the route length disagree.

    ``additional_items_needed`` splits every over-target gap into
    sub-gaps within target (``ceil(gap / target) - 1`` items per
    gap), and ``suggested_new_positions_m`` places them evenly in
    their gaps -- a starting layout to adjust for driveways, sight
    lines and shade, not a setting-out drawing.  An empty survey is
    one route-length gap, not an error.
    """
    length = _positive("route_length_m", route_length_m)
    target = _positive("target_max_gap_m", target_max_gap_m)
    _require(isinstance(item_positions_m, (list, tuple)),
             "item_positions_m must be a list or tuple of positions")
    positions = sorted(
        _nonnegative("item_positions_m entry", p)
        for p in item_positions_m)
    _require(all(p <= length for p in positions),
             "item_positions_m entries must be <= route_length_m")
    _require(len(set(positions)) == len(positions),
             "item_positions_m entries must not repeat")

    bounds = [0.0] + positions + [length]
    gaps = [bounds[i + 1] - bounds[i] for i in range(len(bounds) - 1)]
    over = [g for g in gaps if g > target + 1e-9]
    suggested = []
    for i, gap in enumerate(gaps):
        if gap > target + 1e-9:
            extra = _ceil_exact(gap / target) - 1
            for k in range(1, extra + 1):
                suggested.append(round(
                    bounds[i] + gap * k / (extra + 1), 2))
    longest = max(gaps)
    rating = ("meets_target" if not over else
              "minor_gaps" if longest <= 1.5 * target else
              "major_gaps")
    return {
        "route_length_m": length,
        "items_surveyed": len(positions),
        "target_max_gap_m": target,
        "gaps_m": [round(g, 2) for g in gaps],
        "longest_gap_m": round(longest, 2),
        "mean_gap_m": round(length / len(gaps), 2),
        "gaps_over_target": len(over),
        "length_in_over_target_gaps_m": round(sum(over), 2),
        "share_of_route_in_over_target_gaps": round(
            sum(over) / length, 4),
        "additional_items_needed": len(suggested),
        "suggested_new_positions_m": suggested,
        "rating": rating,
        "screening_only": True,
    }


def furniture_footway_clearance(footway_width_m, furniture_depth_m,
                                min_clear_width_m=1.8,
                                shy_from_building_m=0.3,
                                shy_from_kerb_m=0.3):
    """Clear walking width left once furniture sits on a footway.

    Effective clear width is the footway minus the furniture depth
    (bench, planter, sign, cafe barrier -- the deepest element at
    the pinch point, not the average) minus shy distances people
    keep from building faces and the kerb (defaults 0.3 m each,
    stated assumptions).  ``min_clear_width_m`` (default 1.8 m,
    stated screening value -- roughly two wheelchairs passing, or a
    wheelchair and a pram; replace with the governing accessibility
    requirement) is the test: below it the furniture, however
    well-spaced, is an obstruction, and the honest fixes are a
    build-out into a parking lane, a wider footway, or slimmer
    furniture, in that order of preference.

    ``max_furniture_depth_m`` inverts the test: the deepest item
    this footway can take while keeping the clear width.  A
    negative value means the footway fails the clear-width test
    even empty, which is a footway problem, not a furniture one.
    """
    footway = _positive("footway_width_m", footway_width_m)
    depth = _nonnegative("furniture_depth_m", furniture_depth_m)
    min_clear = _positive("min_clear_width_m", min_clear_width_m)
    shy_building = _nonnegative("shy_from_building_m",
                                shy_from_building_m)
    shy_kerb = _nonnegative("shy_from_kerb_m", shy_from_kerb_m)

    clear = footway - depth - shy_building - shy_kerb
    return {
        "footway_width_m": footway,
        "furniture_depth_m": depth,
        "shy_from_building_m": shy_building,
        "shy_from_kerb_m": shy_kerb,
        "effective_clear_width_m": round(clear, 3),
        "min_clear_width_m": min_clear,
        "meets_min_clear_width": bool(clear >= min_clear - 1e-9),
        "clear_width_shortfall_m": round(max(0.0, min_clear - clear), 3),
        "clear_width_surplus_m": round(max(0.0, clear - min_clear), 3),
        "furniture_encroachment_share": round(depth / footway, 4),
        "max_furniture_depth_m": round(
            footway - min_clear - shy_building - shy_kerb, 3),
        "footway_fails_even_empty": bool(
            footway - shy_building - shy_kerb < min_clear - 1e-9),
        "screening_only": True,
    }


# ------------------------------------------------------------ tree canopy
def tree_canopy_target_plan(site_area_m2, existing_canopy_m2=0.0,
                            target_canopy_share=0.30,
                            mature_canopy_per_tree_m2=50.0,
                            survival_share=0.85,
                            overlap_factor=0.9,
                            irrigation_litres_per_tree_day=None):
    """Trees to plant to reach an area canopy-cover target.

    Canopy cover is canopy area over site area (a district, a
    campus, a street corridor treated as an area).  Each planted
    tree is credited only ``mature_canopy_per_tree_m2 *
    survival_share * overlap_factor`` of *additional* cover:
    survival (default 0.85) because some trees die and are not
    replaced, overlap (default 0.9) because crowns overlap each
    other and buildings and the union is less than the sum -- both
    stated assumptions, and together the difference between a target
    met on paper and one met on the ground.  The mature canopy is
    the governing calibration: a species that reaches 50 m2 in a
    temperate catalogue may reach far less in a paved, irrigated
    Saudi street pit, and it reaches it years after planting (see
    :func:`tree_canopy_years_to_target`).

    ``trees_to_plant`` is the ceiling of the canopy shortfall over
    the effective canopy per tree, so the achieved cover meets the
    target; if the target is already met it is zero and the surplus
    canopy is reported instead.  Achieved cover is capped at the
    site area (canopy cannot exceed 100 % of the site in this
    accounting, however many trees are planted).

    Water is reported, not hidden: with
    ``irrigation_litres_per_tree_day`` the plan states the daily and
    annual irrigation for the new trees, because in Saudi conditions
    the water budget is usually the binding constraint on a canopy
    target and belongs in the same table as the tree count.
    """
    site = _positive("site_area_m2", site_area_m2)
    existing = _nonnegative("existing_canopy_m2", existing_canopy_m2)
    _require(existing <= site + 1e-9,
             "existing_canopy_m2 cannot exceed site_area_m2")
    target = _share("target_canopy_share", target_canopy_share)
    mature = _positive("mature_canopy_per_tree_m2",
                       mature_canopy_per_tree_m2)
    survival = _share("survival_share", survival_share,
                      allow_zero=False)
    overlap = _share("overlap_factor", overlap_factor,
                     allow_zero=False)
    irrigation = (None if irrigation_litres_per_tree_day is None else
                  _nonnegative("irrigation_litres_per_tree_day",
                               irrigation_litres_per_tree_day))

    target_canopy = site * target
    shortfall = max(0.0, target_canopy - existing)
    effective_per_tree = mature * survival * overlap
    trees = _ceil_exact(shortfall / effective_per_tree)
    achieved = min(site, existing + trees * effective_per_tree)
    daily_litres = (None if irrigation is None
                    else trees * irrigation)
    return {
        "site_area_m2": site,
        "site_area_ha": round(site / 10_000.0, 4),
        "existing_canopy_m2": existing,
        "existing_canopy_share": round(existing / site, 4),
        "target_canopy_share": target,
        "target_canopy_m2": round(target_canopy, 2),
        "canopy_shortfall_m2": round(shortfall, 2),
        "canopy_surplus_m2": round(max(0.0, existing - target_canopy),
                                   2),
        "already_meets_target": bool(existing >= target_canopy - 1e-9),
        "mature_canopy_per_tree_m2": mature,
        "effective_canopy_per_tree_m2": round(effective_per_tree, 3),
        "trees_to_plant": trees,
        "trees_per_ha_of_site": round(trees / (site / 10_000.0), 3),
        "achieved_canopy_m2": round(achieved, 2),
        "achieved_canopy_share": round(achieved / site, 4),
        "meets_target_after_planting": bool(
            achieved >= target_canopy - 1e-9),
        "irrigation_litres_per_tree_day": irrigation,
        "irrigation_litres_per_day": (
            round(daily_litres, 2) if daily_litres is not None
            else None),
        "irrigation_m3_per_year": (
            round(daily_litres * 365.0 / 1000.0, 2)
            if daily_litres is not None else None),
        "screening_only": True,
    }


def tree_canopy_years_to_target(site_area_m2, existing_canopy_m2,
                                target_canopy_share, trees_planted,
                                initial_canopy_per_tree_m2=2.0,
                                canopy_growth_m2_per_tree_year=4.0,
                                mature_canopy_per_tree_m2=50.0,
                                survival_share=0.85,
                                overlap_factor=0.9,
                                horizon_years=None):
    """Years until planted trees actually deliver the canopy target.

    A canopy target is a promise about a future year.  Each planted
    tree starts at ``initial_canopy_per_tree_m2``, grows linearly by
    ``canopy_growth_m2_per_tree_year`` (a stated, deliberately crude
    assumption -- real crown growth is sigmoid and species- and
    water-dependent), and stops at ``mature_canopy_per_tree_m2``;
    survival and overlap derate the planted cohort exactly as in
    :func:`tree_canopy_target_plan`, and existing canopy is held
    constant (no growth, no loss -- state a different baseline by
    adjusting ``existing_canopy_m2``).

    Three outcomes, reported honestly: already met (0 years); met in
    ``years_to_target`` whole years (the exact fractional year is
    also given); or never met by this planting, because even at
    maturity the cohort falls short -- ``feasible: False`` with the
    maximum achievable cover, which is the signal to plant more,
    plant bigger-canopy species, or lower the target, rather than
    wait longer.  ``horizon_years`` reports the cover at a chosen
    future year (a plan period, a mayoral term) on the same
    assumptions.
    """
    site = _positive("site_area_m2", site_area_m2)
    existing = _nonnegative("existing_canopy_m2", existing_canopy_m2)
    _require(existing <= site + 1e-9,
             "existing_canopy_m2 cannot exceed site_area_m2")
    target = _share("target_canopy_share", target_canopy_share)
    trees = _whole("trees_planted", trees_planted)
    initial = _nonnegative("initial_canopy_per_tree_m2",
                           initial_canopy_per_tree_m2)
    growth = _positive("canopy_growth_m2_per_tree_year",
                       canopy_growth_m2_per_tree_year)
    mature = _positive("mature_canopy_per_tree_m2",
                       mature_canopy_per_tree_m2)
    _require(initial <= mature,
             "initial_canopy_per_tree_m2 must be <= "
             "mature_canopy_per_tree_m2")
    survival = _share("survival_share", survival_share,
                      allow_zero=False)
    overlap = _share("overlap_factor", overlap_factor,
                     allow_zero=False)
    horizon = (None if horizon_years is None
               else _nonnegative("horizon_years", horizon_years))

    derate = survival * overlap
    target_canopy = site * target

    def canopy_at(years):
        per_tree = min(mature, initial + growth * years)
        return min(site, existing + trees * per_tree * derate)

    max_canopy = canopy_at(float("inf")) if trees else existing
    # canopy_at(inf) works because min(mature, inf) is mature, but
    # keep the zero-tree case free of inf arithmetic surprises.
    already = canopy_at(0.0) >= target_canopy - 1e-9
    feasible = max_canopy >= target_canopy - 1e-9
    if already:
        exact_years = 0.0
    elif not feasible:
        exact_years = None
    else:
        # Per-tree canopy needed, back through the derating.
        per_tree_needed = ((target_canopy - existing)
                           / (trees * derate))
        exact_years = max(0.0, (per_tree_needed - initial) / growth)
    return {
        "site_area_m2": site,
        "existing_canopy_m2": existing,
        "existing_canopy_share": round(existing / site, 4),
        "target_canopy_share": target,
        "target_canopy_m2": round(target_canopy, 2),
        "trees_planted": trees,
        "canopy_at_planting_m2": round(canopy_at(0.0), 2),
        "canopy_share_at_planting": round(canopy_at(0.0) / site, 4),
        "max_achievable_canopy_m2": round(max_canopy, 2),
        "max_achievable_canopy_share": round(max_canopy / site, 4),
        "already_meets_target": bool(already),
        "feasible": bool(feasible),
        "exact_years_to_target": (round(exact_years, 3)
                                  if exact_years is not None
                                  else None),
        "years_to_target": (None if exact_years is None
                            else _ceil_exact(exact_years)),
        "horizon_years": horizon,
        "canopy_at_horizon_m2": (None if horizon is None
                                 else round(canopy_at(horizon), 2)),
        "canopy_share_at_horizon": (
            None if horizon is None
            else round(canopy_at(horizon) / site, 4)),
        "meets_target_at_horizon": (
            None if horizon is None
            else bool(canopy_at(horizon) >= target_canopy - 1e-9)),
        "screening_only": True,
    }


# ------------------------------------------------------------ cafe seating
def outdoor_cafe_seating_capacity(footway_width_m, frontage_length_m,
                                  min_clear_width_m=1.8,
                                  depth_per_row_m=1.8,
                                  table_pitch_m=1.8,
                                  seats_per_table=2,
                                  peak_pedestrian_demand_per_min=None,
                                  pedestrian_flow_per_m_width_min=20.0):
    """Cafe seats that fit a footway without strangling the walking.

    The seating zone is what is left after the clear walking width:
    ``footway_width_m - min_clear_width_m`` (default clear 1.8 m,
    stated screening value; see :func:`furniture_footway_clearance`).
    Whole rows of tables fit in that depth at ``depth_per_row_m``
    each (default 1.8 m: table, chairs both sides and pull-out room,
    stated assumption -- a row of two-tops against the building with
    chairs one side only is shallower, and should be stated as
    such).  Tables per row is frontage over ``table_pitch_m``
    (default 1.8 m centre-to-centre, allowing chair width and
    passing between tables); seats are tables times
    ``seats_per_table``.  Part rows and part tables do not exist,
    so both are floored -- a footway 0.1 m too narrow for a row
    gets no row, and the shortfall to the next row is reported so
    the argument is about centimetres, not impressions.

    ``clear_width_remaining_m`` is what pedestrians actually get
    after the rows that fit are placed (at least the minimum, more
    when the seating depth does not divide evenly).  With
    ``peak_pedestrian_demand_per_min`` the remaining width is tested
    as a walking channel at ``pedestrian_flow_per_m_width_min``
    (default 20 people/min per metre of clear width, stated
    screening flow for comfortable two-way walking): a cafe can
    satisfy the clear-width rule and still choke a busy footway,
    and this is where that shows.  Licensing, enclosure, shade
    structures and servicing are outside the screen.
    """
    footway = _positive("footway_width_m", footway_width_m)
    frontage = _positive("frontage_length_m", frontage_length_m)
    min_clear = _positive("min_clear_width_m", min_clear_width_m)
    row_depth = _positive("depth_per_row_m", depth_per_row_m)
    pitch = _positive("table_pitch_m", table_pitch_m)
    seats_each = _whole("seats_per_table", seats_per_table, minimum=1)
    demand = (None if peak_pedestrian_demand_per_min is None else
              _nonnegative("peak_pedestrian_demand_per_min",
                           peak_pedestrian_demand_per_min))
    flow = _positive("pedestrian_flow_per_m_width_min",
                     pedestrian_flow_per_m_width_min)
    _require(flow <= 100.0,
             "pedestrian_flow_per_m_width_min must be <= 100")

    seating_depth = max(0.0, footway - min_clear)
    rows = _floor_exact(seating_depth / row_depth)
    tables_per_row = _floor_exact(frontage / pitch)
    tables = rows * tables_per_row
    seats = tables * seats_each
    clear_remaining = footway - rows * row_depth
    channel_capacity = clear_remaining * flow
    rating = ("no_room_for_seating" if rows == 0 or tables == 0 else
              "feasible" if demand is None
              or demand <= channel_capacity else
              "seating_chokes_footway")
    return {
        "footway_width_m": footway,
        "frontage_length_m": frontage,
        "min_clear_width_m": min_clear,
        "seating_depth_available_m": round(seating_depth, 3),
        "depth_per_row_m": row_depth,
        "rows_of_tables": rows,
        "tables_per_row": tables_per_row,
        "tables": tables,
        "seats_per_table": seats_each,
        "seats": seats,
        "seats_per_m_frontage": round(seats / frontage, 3),
        "clear_width_remaining_m": round(clear_remaining, 3),
        "meets_min_clear_width": bool(
            clear_remaining >= min_clear - 1e-9),
        "extra_footway_width_for_one_more_row_m": round(
            max(0.0, min_clear + (rows + 1) * row_depth - footway), 3),
        "peak_pedestrian_demand_per_min": demand,
        "pedestrian_channel_capacity_per_min": round(
            channel_capacity, 2),
        "pedestrian_channel_utilization": (
            None if demand is None or channel_capacity == 0
            else round(demand / channel_capacity, 4)),
        "rating": rating,
        "screening_only": True,
    }


def footway_width_needed_for_cafe_seating(desired_seats,
                                          frontage_length_m,
                                          min_clear_width_m=1.8,
                                          depth_per_row_m=1.8,
                                          table_pitch_m=1.8,
                                          seats_per_table=2,
                                          existing_footway_width_m=None):
    """Inverse cafe screen: footway width a seat count requires.

    Tables needed is seats over seats-per-table (ceiling); rows
    needed is tables over the tables that fit the frontage
    (ceiling, so the last row may be part-empty and the seats
    provided can exceed the desire -- reported, not hidden);
    footway width is the clear walking width plus the rows' depth.
    ``existing_footway_width_m`` turns it into a widening shortfall:
    the width to find from a build-out, a parking lane or a setback
    before the seats are honest.  A frontage too short for one table
    at the stated pitch raises rather than returning infinity --
    the pitch or the frontage assumption is wrong, and that is the
    finding.  Feeding the needed width back into
    :func:`outdoor_cafe_seating_capacity` recovers at least the
    desired seats (checked in the tests).
    """
    desired = _whole("desired_seats", desired_seats)
    frontage = _positive("frontage_length_m", frontage_length_m)
    min_clear = _positive("min_clear_width_m", min_clear_width_m)
    row_depth = _positive("depth_per_row_m", depth_per_row_m)
    pitch = _positive("table_pitch_m", table_pitch_m)
    seats_each = _whole("seats_per_table", seats_per_table, minimum=1)
    existing = (None if existing_footway_width_m is None else
                _positive("existing_footway_width_m",
                          existing_footway_width_m))

    tables_per_row = _floor_exact(frontage / pitch)
    _require(tables_per_row >= 1 or desired == 0,
             "frontage_length_m fits no table at table_pitch_m; "
             "check the pitch or the frontage")
    tables_needed = _ceil_exact(desired / seats_each)
    rows = (_ceil_exact(tables_needed / tables_per_row)
            if tables_needed else 0)
    seating_depth = rows * row_depth
    width_needed = min_clear + seating_depth
    seats_provided = rows * tables_per_row * seats_each
    return {
        "desired_seats": desired,
        "frontage_length_m": frontage,
        "tables_needed": tables_needed,
        "tables_per_row": tables_per_row,
        "rows_needed": rows,
        "seats_provided": seats_provided,
        "min_clear_width_m": min_clear,
        "seating_depth_needed_m": round(seating_depth, 3),
        "footway_width_needed_m": _ceil_to(width_needed, 3),
        "existing_footway_width_m": existing,
        "widening_shortfall_m": (None if existing is None else
                                 round(max(0.0,
                                           width_needed - existing),
                                       3)),
        "existing_is_enough": (None if existing is None
                               else bool(existing >= width_needed
                                         - 1e-9)),
        "screening_only": True,
    }


# ------------------------------------------------------- market closure
def market_street_closure_plan(street_length_m, street_width_m,
                               stall_depth_m=3.0,
                               stall_frontage_m=3.0,
                               min_aisle_width_m=4.0,
                               emergency_lane_width_m=3.5,
                               reserved_length_m=0.0,
                               area_per_visitor_m2=2.0,
                               closure_duration_h=None,
                               average_stay_min=60.0,
                               displaced_traffic_veh_per_h=None,
                               diversion_spare_capacity_veh_per_h=None,
                               evaporation_share=0.15):
    """Layout, visitor capacity and traffic test for a market closure.

    Geometry first, because it is not negotiable: an emergency lane
    of ``emergency_lane_width_m`` (default 3.5 m, stated screening
    assumption -- the governing civil-defence requirement is an
    input, and a market that only works by narrowing it does not
    work) stays clear along the full street.  The remaining width
    takes two rows of stalls (one each side, facing a central
    aisle), one row, or none, whichever leaves an aisle of at least
    ``min_aisle_width_m`` (default 4 m for two-way browsing with
    prams and wheelchairs passing).  Stalls are
    ``stall_frontage_m`` wide along the street; ``reserved_length_m``
    removes junctions, crossings and access points from the stall
    frontage (their area is accounted separately, so stall + aisle
    + emergency + reserved areas sum to the street area).

    Visitor capacity is aisle area over ``area_per_visitor_m2``
    (default 2 m2, browsing density as in :data:`PLAZA_AREA_PER_PERSON_M2`).
    With ``closure_duration_h`` and ``average_stay_min`` it becomes
    a steady-state visits capacity over the closure -- a throughput
    screen that assumes the market stays at capacity throughout,
    which flatters a market with a quiet first hour; state the
    profile assumption alongside any use of it.  Setup and teardown
    time, servicing, power, water and waste are outside the screen
    and belong in the event plan.

    Traffic: ``displaced_traffic_veh_per_h`` is the flow the closed
    street carried in the closure hours (count it in those hours --
    a Friday-morning market and a weekday-evening one displace
    different streets).  An ``evaporation_share`` (default 0.15,
    stated assumption: trips retimed, combined, walked or not made)
    never reaches the diversion; the rest is tested against
    ``diversion_spare_capacity_veh_per_h``.  ``break_even_evaporation_share``
    inverts the test -- the evaporation the diversion needs -- which
    is the decision-useful number when the assumed share is argued
    about.  Without traffic inputs the rating judges the layout
    only and says so.
    """
    length = _positive("street_length_m", street_length_m)
    width = _positive("street_width_m", street_width_m)
    stall_depth = _positive("stall_depth_m", stall_depth_m)
    stall_frontage = _positive("stall_frontage_m", stall_frontage_m)
    min_aisle = _positive("min_aisle_width_m", min_aisle_width_m)
    emergency = _nonnegative("emergency_lane_width_m",
                             emergency_lane_width_m)
    _require(emergency <= width,
             "emergency_lane_width_m cannot exceed street_width_m")
    reserved = _nonnegative("reserved_length_m", reserved_length_m)
    _require(reserved < length,
             "reserved_length_m must be < street_length_m")
    per_visitor = _positive("area_per_visitor_m2", area_per_visitor_m2)
    duration = (None if closure_duration_h is None else
                _positive("closure_duration_h", closure_duration_h))
    stay = _positive("average_stay_min", average_stay_min)
    displaced = (None if displaced_traffic_veh_per_h is None else
                 _nonnegative("displaced_traffic_veh_per_h",
                              displaced_traffic_veh_per_h))
    spare = (None if diversion_spare_capacity_veh_per_h is None else
             _nonnegative("diversion_spare_capacity_veh_per_h",
                          diversion_spare_capacity_veh_per_h))
    evaporation = _share("evaporation_share", evaporation_share)
    _require(spare is None or displaced is not None,
             "diversion_spare_capacity_veh_per_h needs "
             "displaced_traffic_veh_per_h to test against")

    usable_width = width - emergency
    if usable_width - 2 * stall_depth >= min_aisle - 1e-9:
        rows = 2
    elif usable_width - stall_depth >= min_aisle - 1e-9:
        rows = 1
    else:
        rows = 0
    aisle_width = usable_width - rows * stall_depth
    effective_length = length - reserved
    stalls_per_row = _floor_exact(effective_length / stall_frontage)
    stalls = rows * stalls_per_row
    stall_area = stalls * stall_depth * stall_frontage
    # Aisle runs the effective length; the reserved segment and the
    # emergency lane are accounted over their own footprints so the
    # four areas sum to the street area (stall pitch rounding leaves
    # a small unallocated remainder at the row ends, reported).
    aisle_area = effective_length * max(0.0, aisle_width)
    emergency_area = length * emergency
    reserved_area = reserved * max(0.0, usable_width)
    street_area = length * width
    unallocated = street_area - (stall_area + aisle_area
                                 + emergency_area + reserved_area)
    visitor_capacity = _floor_exact(aisle_area / per_visitor) \
        if aisle_width > 0 else 0
    visits = (None if duration is None else
              visitor_capacity * duration * 60.0 / stay)

    if displaced is None:
        evaporated = rerouted = fits = break_even = None
        traffic_rating = "traffic_not_stated"
    else:
        evaporated = displaced * evaporation
        rerouted = displaced - evaporated
        fits = None if spare is None else bool(rerouted <= spare)
        break_even = (None if spare is None else
                      0.0 if displaced == 0 else
                      max(0.0, 1.0 - spare / displaced))
        traffic_rating = ("diversion_capacity_not_stated"
                          if spare is None else
                          "diversion_absorbs" if fits else
                          "diversion_over_capacity")
    layout_ok = stalls > 0 and aisle_width >= min_aisle - 1e-9
    if not layout_ok:
        rating = "layout_not_viable"
    elif displaced is None or spare is None:
        rating = "layout_viable_traffic_unknown"
    elif fits:
        rating = "viable"
    else:
        rating = "layout_viable_diversion_over_capacity"
    return {
        "street_length_m": length,
        "street_width_m": width,
        "street_area_m2": round(street_area, 2),
        "emergency_lane_width_m": emergency,
        "usable_width_m": round(usable_width, 3),
        "stall_rows": rows,
        "stall_depth_m": stall_depth,
        "stall_frontage_m": stall_frontage,
        "aisle_width_m": round(aisle_width, 3),
        "min_aisle_width_m": min_aisle,
        "aisle_meets_minimum": bool(aisle_width >= min_aisle - 1e-9),
        "reserved_length_m": reserved,
        "effective_length_m": round(effective_length, 2),
        "stalls_per_row": stalls_per_row,
        "stalls": stalls,
        "stall_area_m2": round(stall_area, 2),
        "aisle_area_m2": round(aisle_area, 2),
        "emergency_lane_area_m2": round(emergency_area, 2),
        "reserved_area_m2": round(reserved_area, 2),
        "unallocated_area_m2": round(unallocated, 2),
        "area_per_visitor_m2": per_visitor,
        "visitor_capacity_people": visitor_capacity,
        "visitors_per_stall_at_capacity": (
            round(visitor_capacity / stalls, 3) if stalls else None),
        "closure_duration_h": duration,
        "average_stay_min": stay,
        "visitor_visits_capacity": (None if visits is None
                                    else round(visits, 2)),
        "displaced_traffic_veh_per_h": displaced,
        "evaporation_share": evaporation,
        "evaporated_veh_per_h": (round(evaporated, 2)
                                 if evaporated is not None else None),
        "rerouted_veh_per_h": (round(rerouted, 2)
                               if rerouted is not None else None),
        "diversion_spare_capacity_veh_per_h": spare,
        "diversion_utilization": (
            round(rerouted / spare, 4)
            if rerouted is not None and spare else None),
        "fits_diversion": fits,
        "break_even_evaporation_share": (
            round(break_even, 4) if break_even is not None else None),
        "traffic_rating": traffic_rating,
        "rating": rating,
        "screening_only": True,
    }
