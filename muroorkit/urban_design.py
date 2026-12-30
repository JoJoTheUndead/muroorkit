"""Urban-design / neighbourhood-form screening -- Saudi context.

Preliminary / educational estimates, in the spirit of the rest of
MuroorKit: every threshold, weight and coefficient below is a *stated
assumption* to calibrate with local survey data (pedestrian counts,
network GIS, shade audits at the hour that matters, majlis / centre
attendance counts, before-and-after traffic counts), not a design
standard and not an official specification of any Saudi authority.
No block size, intersection density, shade level or evaporation rate
for any Saudi city or district is asserted anywhere in this module;
all such numbers are inputs, and the defaults are screening values
chosen so the arithmetic is transparent and replaceable.

Saudi context that motivates the screens: large residential blocks
and superblocks bounded by arterials, compound and villa-plot walls
that make a short crow-flies distance a long walk, cul-de-sac
subdivisions with few through routes, extreme summer heat that makes
shade continuity (not just average shade) decide whether a walk is
viable at all, the majlis and neighbourhood centre (often paired with
a mosque and local retail) as the social anchor whose catchment is
walked in the evening and driven to at peak, and traffic-filtering /
superblock proposals whose displaced through traffic partly
evaporates (mode shift, retiming, changed destination) and partly
reroutes to boundary roads.  Heat exposure at a point and shaded
route choice live in :mod:`muroorkit.pedestrian` and
:mod:`muroorkit.micromobility`; here shade is treated as street
geometry (coverage, gaps, tree spacing) and catchments as network
geometry (walk-shed ratio), so the modules compose rather than repeat.

Units are explicit in argument names.  Shares are fractions in
[0, 1], not percent.  Scores are 0--100 screening indices built from
stated weights, useful for comparing options on the same assumptions,
not measurements of urban quality.  Pure standard library.
"""
import math

__all__ = [
    "block_permeability",
    "intersection_density",
    "walk_shed_ratio",
    "shade_coverage_score",
    "street_tree_spacing_for_shade",
    "neighbourhood_centre_catchment",
    "majlis_neighbourhood_catchment",
    "superblock_traffic_evaporation_screen",
]

_CENTRE_TYPES = ("majlis", "neighbourhood_centre", "mosque_majlis",
                 "community_centre")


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


def _temperature(name, value):
    number = _finite(name, value)
    _require(-20.0 <= number <= 60.0,
             f"{name} must be between -20 and 60 degC")
    return number


def _ceil_exact(exact):
    """Ceiling that does not round an exact fit up on float noise."""
    return math.ceil(exact - 1e-9) if exact > 0 else 0


# --------------------------------------------------------- block permeability
def block_permeability(block_length_m, block_width_m, access_points,
                       through_routes=0, walled_frontage_share=0.0,
                       target_opening_spacing_m=120.0,
                       target_through_routes=2):
    """Pedestrian permeability screen for one (rectangular) block.

    A block is permeable to walking when a pedestrian can get *into*
    and *through* it at frequent intervals instead of walking around
    a walled superblock.  Three stated components, weighted 50/30/20:

    * opening spacing (50 %): ``access_points`` are public pedestrian
      openings in the block perimeter (street junctions, mid-block
      links, ungated passages -- not private driveways).  The
      component is openings provided over openings needed for one
      opening every ``target_opening_spacing_m`` of perimeter
      (default 120 m, a stated screening value in the range of a
      fine-grained street grid), capped at 1.
    * through routes (30 %): ``through_routes`` are public routes
      crossing the block (not cul-de-sacs ending inside it), scored
      against ``target_through_routes`` (default 2, e.g. one each
      way), capped at 1.  A block can have many openings yet still
      force a full detour if none of them connect through.
    * unwalled frontage (20 %): ``1 - walled_frontage_share``, the
      share of perimeter that is not blank compound / villa wall or
      gated frontage.  Walls matter beyond the opening count: they
      remove passive surveillance, shade structures and any chance
      of a future opening.

    ``mean_opening_spacing_m`` is perimeter over openings and
    ``approx_max_walk_to_opening_m`` half of it -- the worst walk
    along the perimeter to reach an opening if openings were evenly
    spaced, which is exactly the assumption to check on a map: six
    openings clustered on one arterial frontage score the same here
    as six evenly spread, so treat the score as an upper bound until
    the distribution is verified.  Zero openings give ``None``
    spacings, not infinity.  The block is treated as a rectangle;
    for an irregular block, pass length/width that reproduce its
    perimeter and area approximately, or split it.
    """
    length = _positive("block_length_m", block_length_m)
    width = _positive("block_width_m", block_width_m)
    openings = _whole("access_points", access_points)
    through = _whole("through_routes", through_routes)
    walled = _share("walled_frontage_share", walled_frontage_share)
    target_spacing = _positive("target_opening_spacing_m",
                               target_opening_spacing_m)
    target_through = _whole("target_through_routes",
                            target_through_routes, minimum=1)

    perimeter = 2.0 * (length + width)
    area_m2 = length * width
    openings_needed = _ceil_exact(perimeter / target_spacing)
    opening_component = min(1.0, openings / openings_needed)
    through_component = min(1.0, through / target_through)
    frontage_component = 1.0 - walled
    score = 100.0 * (0.5 * opening_component
                     + 0.3 * through_component
                     + 0.2 * frontage_component)
    rating = ("permeable" if score >= 75 else
              "moderate" if score >= 50 else
              "low" if score >= 25 else "impermeable")
    mean_spacing = perimeter / openings if openings else None
    return {
        "block_length_m": length,
        "block_width_m": width,
        "perimeter_m": round(perimeter, 2),
        "area_ha": round(area_m2 / 10_000.0, 4),
        "access_points": openings,
        "access_points_per_km_perimeter": round(
            openings / (perimeter / 1000.0), 3),
        "mean_opening_spacing_m": (round(mean_spacing, 2)
                                   if mean_spacing is not None
                                   else None),
        "approx_max_walk_to_opening_m": (
            round(mean_spacing / 2.0, 2)
            if mean_spacing is not None else None),
        "target_opening_spacing_m": target_spacing,
        "openings_needed_for_target": openings_needed,
        "opening_shortfall": max(0, openings_needed - openings),
        "through_routes": through,
        "through_route_shortfall": max(0, target_through - through),
        "walled_frontage_share": walled,
        "walled_frontage_m": round(walled * perimeter, 2),
        "opening_component": round(opening_component, 4),
        "through_route_component": round(through_component, 4),
        "frontage_component": round(frontage_component, 4),
        "permeability_score": round(score, 1),
        "rating": rating,
        "screening_only": True,
    }


# ------------------------------------------------------- intersection density
def intersection_density(area_km2, three_way=0, four_way=0,
                         five_plus_way=0, dead_ends=0,
                         street_length_km=None, street_segments=None,
                         target_per_km2=100.0):
    """Intersection density and network-connectivity screen for an area.

    ``intersections_per_km2`` counts true junctions (three-way and
    above; dead ends are reported separately, never counted as
    intersections -- counting cul-de-sac heads as intersections is
    the classic way to make a disconnected subdivision look fine-
    grained).  The default target of 100/km2 is a stated screening
    value: it is the density of a square grid with ~100 m spacing,
    since grid spacing ``s`` metres gives roughly ``(1000/s)^2``
    junctions per km2.  ``implied_grid_spacing_m`` inverts that
    relation for the observed density, so a result can be read as
    "this district behaves like a 250 m grid" whatever its actual
    layout.  Replace the target with the governing plan's value.

    ``connected_node_ratio`` is intersections over all nodes
    (intersections + dead ends): 1.0 for a pure grid, falling as
    cul-de-sacs multiply.  ``link_node_ratio`` (street segments per
    intersection, if ``street_segments`` is counted from GIS) rises
    with route choice; a tree network sits near 1.  Street length
    density is reported when ``street_length_km`` is given.  Ratios
    with a zero denominator are ``None``, not invented.  The study
    area must be stated honestly: including a wadi, arterial reserve
    or undeveloped land in ``area_km2`` dilutes every density here,
    so use the developed / developable area and say so.
    """
    area = _positive("area_km2", area_km2)
    three = _whole("three_way", three_way)
    four = _whole("four_way", four_way)
    five = _whole("five_plus_way", five_plus_way)
    dead = _whole("dead_ends", dead_ends)
    target = _positive("target_per_km2", target_per_km2)
    street_km = (None if street_length_km is None else
                 _nonnegative("street_length_km", street_length_km))
    segments = (None if street_segments is None else
                _whole("street_segments", street_segments))

    total = three + four + five
    density = total / area
    ratio_to_target = density / target
    rating = ("meets_target" if ratio_to_target >= 1.0 else
              "near_target" if ratio_to_target >= 0.7 else
              "low" if ratio_to_target >= 0.4 else "very_low")
    nodes = total + dead
    return {
        "area_km2": area,
        "intersections": total,
        "three_way": three,
        "four_way": four,
        "five_plus_way": five,
        "dead_ends": dead,
        "intersections_per_km2": round(density, 3),
        "intersections_per_ha": round(density / 100.0, 4),
        "target_per_km2": target,
        "ratio_to_target": round(ratio_to_target, 4),
        "meets_target": bool(density >= target),
        "density_rating": rating,
        "implied_grid_spacing_m": (
            round(1000.0 / math.sqrt(density), 2) if density > 0
            else None),
        "connected_node_ratio": (round(total / nodes, 4)
                                 if nodes else None),
        "dead_end_share_of_nodes": (round(dead / nodes, 4)
                                    if nodes else None),
        "four_way_share": (round(four / total, 4) if total else None),
        "street_length_km": street_km,
        "street_km_per_km2": (round(street_km / area, 3)
                              if street_km is not None else None),
        "street_segments": segments,
        "link_node_ratio": (round(segments / total, 4)
                            if segments is not None and total
                            else None),
        "screening_only": True,
    }


# ------------------------------------------------------------ walk-shed ratio
def walk_shed_ratio(walk_radius_m, network_catchment_area_km2,
                    population_in_catchment=None,
                    population_in_circle=None,
                    destinations_in_catchment=None,
                    destinations_in_circle=None,
                    walk_speed_kmh=4.8, temp_c=None,
                    shaded_share=0.0,
                    heat_derate_per_c=0.012):
    """Walk-shed (pedshed) ratio: network catchment vs crow-flies circle.

    The ratio is the area actually reachable within ``walk_radius_m``
    of *network* distance (from GIS, a network buffer) divided by
    the area of the circle of that radius, ``pi r^2``.  A fine grid
    scores high (the network reaches most of the circle); superblocks,
    compound walls, cul-de-sacs, wadis and uncrossed arterials carve
    the circle away and the ratio falls -- it is the single number
    that exposes "800 m away on the map, 2 km on foot".  Rating bands
    (>= 0.75 high, >= 0.55 moderate, >= 0.35 low, below that
    very_low) are stated screening bands, not a standard.

    A ratio above 1 is reported as-is and flagged
    (``exceeds_circle``): it means the catchment polygon and the
    circle were not measured on the same basis (convex hull vs
    network buffer, different centre, radius measured along a
    diagonal), and silently capping it at 1 would hide the data
    problem.  ``equivalent_radius_m`` is the radius of a circle with
    the catchment's area -- the honest "effective radius" to quote.

    Population and destination capture ratios are computed when both
    the catchment and circle counts are given (giving one without
    the other raises: a capture ratio needs its denominator).  They
    need not equal the area ratio -- a centre on a dense edge can
    capture most people from half the circle.

    Heat: with ``temp_c``, an effective walk radius derates the
    nominal radius by ``heat_derate_per_c`` (default 0.012, stated
    assumption) per degree above 30 degC, scaled by the unshaded
    share of the walk, floored at 30 % of nominal.  This is a
    willingness-to-walk screen, not physiology (see
    :mod:`muroorkit.pedestrian` for WBGT); the geometric ratio itself
    is never heat-adjusted, so the two effects stay separable.
    Without ``temp_c`` the heat fields are ``None``.
    """
    radius = _positive("walk_radius_m", walk_radius_m)
    catchment = _nonnegative("network_catchment_area_km2",
                             network_catchment_area_km2)
    speed = _positive("walk_speed_kmh", walk_speed_kmh)
    _require(speed <= 10.0, "walk_speed_kmh must be <= 10")
    shaded = _share("shaded_share", shaded_share)
    derate = _nonnegative("heat_derate_per_c", heat_derate_per_c)
    _require(derate <= 0.1, "heat_derate_per_c must be <= 0.1")
    temp = None if temp_c is None else _temperature("temp_c", temp_c)

    def capture(name, inside, whole):
        _require((inside is None) == (whole is None),
                 f"{name}_in_catchment and {name}_in_circle must be "
                 "given together")
        if inside is None:
            return None, None, None
        inside = _nonnegative(f"{name}_in_catchment", inside)
        whole = _nonnegative(f"{name}_in_circle", whole)
        _require(inside <= whole,
                 f"{name}_in_catchment must be <= {name}_in_circle")
        return inside, whole, (inside / whole if whole else None)

    pop_in, pop_circle, pop_ratio = capture(
        "population", population_in_catchment, population_in_circle)
    dest_in, dest_circle, dest_ratio = capture(
        "destinations", destinations_in_catchment,
        destinations_in_circle)

    circle_km2 = math.pi * (radius / 1000.0) ** 2
    ratio = catchment / circle_km2
    rating = ("high" if ratio >= 0.75 else
              "moderate" if ratio >= 0.55 else
              "low" if ratio >= 0.35 else "very_low")
    if temp is None:
        heat_factor = None
        effective_radius = None
    else:
        heat_factor = max(0.3, 1.0 - derate * max(0.0, temp - 30.0)
                          * (1.0 - shaded))
        effective_radius = radius * heat_factor
    return {
        "walk_radius_m": radius,
        "circle_area_km2": round(circle_km2, 4),
        "network_catchment_area_km2": catchment,
        "walk_shed_ratio": round(ratio, 4),
        "exceeds_circle": bool(ratio > 1.0),
        "rating": rating,
        "equivalent_radius_m": round(
            1000.0 * math.sqrt(catchment / math.pi), 2),
        "lost_area_km2": round(circle_km2 - catchment, 4),
        "walk_time_min": round(radius / 1000.0 / speed * 60.0, 3),
        "population_in_catchment": pop_in,
        "population_in_circle": pop_circle,
        "population_capture_ratio": (round(pop_ratio, 4)
                                     if pop_ratio is not None
                                     else None),
        "destinations_in_catchment": dest_in,
        "destinations_in_circle": dest_circle,
        "destination_capture_ratio": (round(dest_ratio, 4)
                                      if dest_ratio is not None
                                      else None),
        "temp_c": temp,
        "shaded_share": shaded,
        "heat_factor": (round(heat_factor, 4)
                        if heat_factor is not None else None),
        "effective_walk_radius_m": (round(effective_radius, 2)
                                    if effective_radius is not None
                                    else None),
        "screening_only": True,
    }


# ------------------------------------------------------------- shade coverage
def shade_coverage_score(route_length_m, shaded_length_m, temp_c=42.0,
                         longest_unshaded_gap_m=None,
                         target_coverage_share=0.7,
                         gap_tolerance_m=100.0,
                         walk_speed_m_s=1.25,
                         shade_effectiveness=0.8):
    """Shade coverage and continuity score for a walking route.

    In Saudi summer the average shade share is not what stops a walk;
    the longest unshaded stretch is.  The score (0--100) therefore
    weights coverage 70 % and continuity 30 % (stated weights):

    * coverage component = ``shaded_length_m / route_length_m``,
      measured at the hour the route is used -- a street shaded at
      09:00 can be bare at 15:00, so audit the governing hour
      (school dismissal, mosque departure, evening majlis arrival)
      and state it alongside the result.
    * continuity component = 1 if the longest unshaded gap is within
      ``gap_tolerance_m`` (default 100 m, stated assumption -- about
      80 s of exposure at the default walk speed), else
      ``gap_tolerance_m / gap``.

    If the gap was not surveyed, pass ``None``: the score is then
    coverage-only, ``continuity_known`` is False, and the score is an
    upper bound -- two routes with equal coverage but gaps of 50 m
    and 500 m are not equal walks.  A stated gap must be consistent
    with the shaded length (no longer than the unshaded length, and
    positive if any of the route is unshaded); inconsistent inputs
    raise rather than being averaged away.

    Heat exposure is reported separately from the score so the two
    stay separable: unshaded minutes at ``walk_speed_m_s`` (default
    1.25 m/s = 4.5 km/h) times degrees above 30 degC gives
    degree-minutes of exposure; ``effective_exposure_degree_min``
    adds the residual exposure under shade, where shade removes
    ``shade_effectiveness`` (default 0.8, stated assumption -- shade
    removes direct sun, not hot air or reflected radiation from pale
    paving) of the excess.  ``additional_shaded_length_needed_m``
    is the extra shaded length to reach ``target_coverage_share``
    (default 0.7) -- usually trees or arcades on the longest gap
    first, which buys continuity as well as coverage.
    """
    route = _positive("route_length_m", route_length_m)
    shaded = _nonnegative("shaded_length_m", shaded_length_m)
    _require(shaded <= route,
             "shaded_length_m must be <= route_length_m")
    temp = _temperature("temp_c", temp_c)
    target = _share("target_coverage_share", target_coverage_share,
                    allow_zero=False)
    tolerance = _positive("gap_tolerance_m", gap_tolerance_m)
    speed = _positive("walk_speed_m_s", walk_speed_m_s)
    _require(speed <= 3.0, "walk_speed_m_s must be <= 3")
    effectiveness = _share("shade_effectiveness", shade_effectiveness)
    unshaded = route - shaded
    if longest_unshaded_gap_m is None:
        gap = None
        continuity = None
    else:
        gap = _nonnegative("longest_unshaded_gap_m",
                           longest_unshaded_gap_m)
        _require(gap <= unshaded + 1e-9,
                 "longest_unshaded_gap_m cannot exceed the unshaded "
                 "length (route_length_m - shaded_length_m)")
        _require(gap > 0 or unshaded == 0,
                 "longest_unshaded_gap_m must be > 0 when part of "
                 "the route is unshaded")
        continuity = 1.0 if gap <= tolerance else tolerance / gap

    coverage = shaded / route
    if continuity is None:
        score = 100.0 * coverage
    else:
        score = 100.0 * (0.7 * coverage + 0.3 * continuity)
    rating = ("high" if score >= 80 else
              "moderate" if score >= 60 else
              "low" if score >= 40 else "very_low")
    excess_c = max(0.0, temp - 30.0)
    unshaded_min = unshaded / speed / 60.0
    effective_unshaded_m = unshaded + shaded * (1.0 - effectiveness)
    return {
        "route_length_m": route,
        "shaded_length_m": shaded,
        "unshaded_length_m": round(unshaded, 2),
        "coverage_share": round(coverage, 4),
        "longest_unshaded_gap_m": gap,
        "continuity_known": gap is not None,
        "continuity_component": (round(continuity, 4)
                                 if continuity is not None else None),
        "shade_score": round(score, 1),
        "rating": rating,
        "target_coverage_share": target,
        "meets_target_coverage": bool(coverage >= target),
        "additional_shaded_length_needed_m": round(
            max(0.0, target * route - shaded), 2),
        "temp_c": temp,
        "walk_time_min": round(route / speed / 60.0, 3),
        "unshaded_walk_min": round(unshaded_min, 3),
        "unshaded_exposure_degree_min": round(
            unshaded_min * excess_c, 3),
        "effective_exposure_degree_min": round(
            effective_unshaded_m / speed / 60.0 * excess_c, 3),
        "screening_only": True,
    }


# --------------------------------------------------------- street tree spacing
def street_tree_spacing_for_shade(canopy_diameter_m,
                                  target_coverage_share=0.7,
                                  street_length_m=None,
                                  planting_rows=1,
                                  effective_canopy_factor=0.9,
                                  min_spacing_m=5.0,
                                  max_spacing_m=15.0,
                                  existing_trees=None):
    """Tree spacing along a street to shade a target share of its length.

    One-dimensional geometry, stated plainly: each tree shades
    ``canopy_diameter_m * effective_canopy_factor`` of street length
    along the footway.  The factor (default 0.9) derates the nominal
    mature canopy for immaturity, pruning, mortality gaps and the sun
    not being overhead at the hour that matters -- it is the single
    most important calibration here, because a spacing designed on a
    catalogue canopy diameter delivers its shade a decade late, if
    the trees survive.  Spacing for coverage ``c`` is then
    ``effective_canopy / c`` (touching canopies, spacing = canopy,
    give continuous shade; spacing twice the canopy shades half the
    length in alternating bands).

    Two practical bounds then apply.  ``max_spacing_m`` (default
    15 m) caps spacing even when a low coverage target would allow
    wider -- beyond it, gaps dominate, young-tree losses open long
    bare stretches, and the street reads as unplanted; the achieved
    coverage then exceeds the target.  ``min_spacing_m`` (default
    5 m) floors spacing for root volume, utilities and sight lines;
    if the target needs closer planting than that, the result is
    ``feasible: False`` with the achieved coverage reported -- the
    honest answer is then a bigger-canopy species, arcades, or shade
    structures on the gap, not trees planted to fail.

    ``trees_needed`` counts one tree per spacing interval per planting
    row (``ceil(length / spacing) * rows``; end trees are shared with
    the adjoining segment, so a whole street network is not
    double-counted).  ``planting_rows`` covers both footways and a
    median row where present.  Water is deliberately not modelled:
    in Saudi conditions the irrigation budget per tree, not the
    spacing arithmetic, is usually the binding constraint, and it
    belongs in the planting plan next to this count.
    """
    canopy = _positive("canopy_diameter_m", canopy_diameter_m)
    target = _share("target_coverage_share", target_coverage_share,
                    allow_zero=False)
    factor = _share("effective_canopy_factor", effective_canopy_factor,
                    allow_zero=False)
    min_spacing = _positive("min_spacing_m", min_spacing_m)
    max_spacing = _positive("max_spacing_m", max_spacing_m)
    _require(min_spacing <= max_spacing,
             "min_spacing_m must be <= max_spacing_m")
    rows = _whole("planting_rows", planting_rows, minimum=1)
    length = (None if street_length_m is None else
              _positive("street_length_m", street_length_m))
    existing = (None if existing_trees is None else
                _whole("existing_trees", existing_trees))
    _require(existing is None or length is not None,
             "existing_trees needs street_length_m to size the need")

    effective_canopy = canopy * factor
    raw_spacing = effective_canopy / target
    if raw_spacing > max_spacing:
        spacing, limiting = max_spacing, "max_spacing"
    elif raw_spacing < min_spacing:
        spacing, limiting = min_spacing, "min_spacing"
    else:
        spacing, limiting = raw_spacing, "none"
    achieved = min(1.0, effective_canopy / spacing)
    trees_needed = (None if length is None else
                    _ceil_exact(length / spacing) * rows)
    return {
        "canopy_diameter_m": canopy,
        "effective_canopy_m": round(effective_canopy, 3),
        "target_coverage_share": target,
        "spacing_for_target_m": round(raw_spacing, 3),
        "recommended_spacing_m": round(spacing, 3),
        "limiting_factor": limiting,
        "achieved_coverage_share": round(achieved, 4),
        "feasible": bool(achieved >= target - 1e-9),
        "canopy_gap_m": round(max(0.0, spacing - effective_canopy), 3),
        "canopy_overlap_m": round(
            max(0.0, effective_canopy - spacing), 3),
        "trees_per_km_per_row": round(1000.0 / spacing, 3),
        "street_length_m": length,
        "planting_rows": rows,
        "trees_needed": trees_needed,
        "existing_trees": existing,
        "tree_shortfall": (None if existing is None else
                           max(0, trees_needed - existing)),
        "tree_surplus": (None if existing is None else
                         max(0, existing - trees_needed)),
        "screening_only": True,
    }


# ------------------------------------------------- majlis / neighbourhood centre
def neighbourhood_centre_catchment(population_in_circle,
                                   catchment_radius_m=800.0,
                                   walk_shed_ratio=0.6,
                                   centre_type="neighbourhood_centre",
                                   household_size=5.0,
                                   peak_attendance_share=0.1,
                                   centre_capacity_people=None,
                                   walk_share=0.5,
                                   car_share=0.4,
                                   car_occupancy=2.5,
                                   parking_accumulation_share=0.9,
                                   walk_speed_kmh=4.8):
    """Catchment, peak attendance and access screen for a local centre.

    The centre is a majlis, neighbourhood centre, or combined
    mosque-majlis -- the social anchor of a Saudi neighbourhood,
    walked to on ordinary evenings and driven to when the whole
    catchment arrives at once (Friday, Ramadan evenings, a large
    gathering).  ``centre_type`` is a label only; no capacity or
    attendance standard is implied by it, and every rate below is an
    explicit input.

    ``population_in_circle`` is the population inside the crow-flies
    circle of ``catchment_radius_m`` (default 800 m, a stated
    screening radius -- about a 10-minute walk at the default speed
    before heat derating).  Only the ``walk_shed_ratio`` share of it
    is treated as effectively in the walking catchment (uniform
    density assumed; pass the ratio from :func:`walk_shed_ratio`, or
    its population capture ratio where density is uneven -- that is
    the better input and the reason both exist).  The remainder is
    not lost population, it is population for whom this centre is a
    drive, which is precisely what the access split then sizes.

    Peak attendance is effective catchment population times
    ``peak_attendance_share`` (default 0.1, a stated assumption to
    replace with counted attendance at a comparable centre -- it is
    the governing number and the easiest to get wrong by importing
    it).  Against ``centre_capacity_people`` the screen reports
    utilisation, shortfall and a rating (adequate below 85 % of
    capacity, tight to 100 %, over capacity above).  Arrivals split
    by ``walk_share`` / ``car_share`` (the remainder is other modes:
    drop-off, bus, cycling); car people over ``car_occupancy`` give
    vehicles, and ``parking_accumulation_share`` (default 0.9) of
    them are assumed present at once, since a majlis peak arrives
    together and leaves together.  Parking is reported as spaces to
    accommodate, not as a recommendation to build them: a centre
    that needs 180 spaces for its peak has a walking-catchment
    problem first and a parking problem second.
    """
    population = _nonnegative("population_in_circle",
                              population_in_circle)
    radius = _positive("catchment_radius_m", catchment_radius_m)
    ratio = _share("walk_shed_ratio", walk_shed_ratio)
    _require(isinstance(centre_type, str)
             and centre_type in _CENTRE_TYPES,
             f"centre_type must be one of {_CENTRE_TYPES}")
    household = _positive("household_size", household_size)
    attendance_share = _share("peak_attendance_share",
                              peak_attendance_share)
    capacity = (None if centre_capacity_people is None else
                _whole("centre_capacity_people",
                       centre_capacity_people, minimum=1))
    walk = _share("walk_share", walk_share)
    car = _share("car_share", car_share)
    _require(walk + car <= 1.0 + 1e-9,
             "walk_share + car_share must be <= 1")
    occupancy = _positive("car_occupancy", car_occupancy)
    accumulation = _share("parking_accumulation_share",
                          parking_accumulation_share)
    speed = _positive("walk_speed_kmh", walk_speed_kmh)
    _require(speed <= 10.0, "walk_speed_kmh must be <= 10")

    circle_km2 = math.pi * (radius / 1000.0) ** 2
    effective_population = population * ratio
    peak_attendance = effective_population * attendance_share
    seats_needed = _ceil_exact(peak_attendance)
    if capacity is None:
        utilisation = None
        shortfall = None
        rating = "capacity_not_stated"
    else:
        utilisation = peak_attendance / capacity
        shortfall = max(0, seats_needed - capacity)
        rating = ("adequate" if utilisation < 0.85 else
                  "tight" if utilisation <= 1.0 else "over_capacity")
    walk_arrivals = peak_attendance * walk
    car_people = peak_attendance * car
    other_people = peak_attendance - walk_arrivals - car_people
    vehicles = car_people / occupancy
    parking_spaces = _ceil_exact(vehicles * accumulation)
    return {
        "centre_type": centre_type,
        "catchment_radius_m": radius,
        "circle_area_km2": round(circle_km2, 4),
        "effective_catchment_area_km2": round(circle_km2 * ratio, 4),
        "population_in_circle": population,
        "population_density_per_km2": round(population / circle_km2, 2),
        "walk_shed_ratio": ratio,
        "effective_catchment_population": round(effective_population, 2),
        "population_outside_effective_catchment": round(
            population - effective_population, 2),
        "households_in_circle": round(population / household, 2),
        "effective_catchment_households": round(
            effective_population / household, 2),
        "walk_time_min": round(radius / 1000.0 / speed * 60.0, 3),
        "peak_attendance_share": attendance_share,
        "peak_attendance_people": round(peak_attendance, 2),
        "seats_needed": seats_needed,
        "centre_capacity_people": capacity,
        "capacity_utilization": (round(utilisation, 4)
                                 if utilisation is not None else None),
        "capacity_shortfall_people": shortfall,
        "capacity_rating": rating,
        "walk_arrivals_people": round(walk_arrivals, 2),
        "car_arrivals_people": round(car_people, 2),
        "other_arrivals_people": round(other_people, 2),
        "vehicles_at_peak": round(vehicles, 3),
        "parking_spaces_needed": parking_spaces,
        "screening_only": True,
    }


# A majlis is the same catchment arithmetic with a different label;
# the alias exists so call sites read as the place they are sizing.
majlis_neighbourhood_catchment = neighbourhood_centre_catchment


# ------------------------------------------- superblock traffic evaporation
def superblock_traffic_evaporation_screen(
        through_traffic_veh_per_day,
        local_traffic_veh_per_day=0.0,
        evaporation_share=0.2,
        evaporation_low_share=0.1,
        evaporation_high_share=0.3,
        boundary_spare_capacity_veh_per_day=None,
        through_trip_length_km=None,
        reroute_length_factor=1.15,
        tight_factor=1.15):
    """Traffic-evaporation screen for filtering a superblock interior.

    Closing or filtering the through routes of a superblock (modal
    filters, one-way plugs, a pedestrianised interior with access
    retained) displaces its through traffic.  The displaced traffic
    does not all reappear on the boundary roads: a share
    ``evaporation_share`` evaporates -- trips retimed, combined,
    switched to walking / cycling / transit, made to a nearer
    destination, or not made -- and the rest reroutes.  Evaporation
    is the most contested number in any such scheme, so it is an
    explicit input with a low/central/high scenario band (defaults
    0.1 / 0.2 / 0.3, stated screening assumptions in the range
    commonly reported for area-wide filtering schemes; replace with
    local before-and-after evidence where it exists, and never
    present the central case without the band).  Local access traffic
    (``local_traffic_veh_per_day``) is assumed retained in full --
    residents, deliveries and services still reach every address;
    if a proposal removes access rather than through movement, this
    is the wrong screen.

    The boundary test is deliberately conservative: *all* rerouted
    traffic is loaded onto the boundary roads and compared with
    their spare capacity (capacity minus baseline flow, in the same
    veh/day units -- convert a peak-hour spare capacity honestly
    rather than comparing a daily displacement with an hourly spare).
    ``break_even_evaporation_share`` inverts the test: the
    evaporation needed for rerouted traffic to fit the spare
    capacity exactly, and whether even the high scenario reaches it.
    That inversion is the decision-useful output -- "this filter
    needs 50 % evaporation to fit the boundary, and nothing in the
    band gets there" ends the argument earlier than any central
    estimate.  Ratings: absorbed (rerouted within spare), tight
    (within ``tight_factor`` of spare, default 1.15), over_capacity,
    or unknown_capacity when no spare capacity is stated.

    With ``through_trip_length_km``, vehicle-kilometres are balanced:
    evaporated trips remove their full length, rerouted trips travel
    ``reroute_length_factor`` (default 1.15) times as far around the
    boundary, so the net change is detour extra minus evaporated
    length and can be positive when evaporation is low -- filtering
    a superblock with little evaporation mostly moves vehicle-km to
    the boundary and lengthens them.  Emissions are not estimated
    from this; vehicle-km is the honest intermediate.
    """
    through = _nonnegative("through_traffic_veh_per_day",
                           through_traffic_veh_per_day)
    local = _nonnegative("local_traffic_veh_per_day",
                         local_traffic_veh_per_day)
    central = _share("evaporation_share", evaporation_share)
    low = _share("evaporation_low_share", evaporation_low_share)
    high = _share("evaporation_high_share", evaporation_high_share)
    _require(low <= central <= high,
             "evaporation shares must satisfy low <= central <= high")
    spare = (None if boundary_spare_capacity_veh_per_day is None else
             _nonnegative("boundary_spare_capacity_veh_per_day",
                          boundary_spare_capacity_veh_per_day))
    trip_length = (None if through_trip_length_km is None else
                   _positive("through_trip_length_km",
                             through_trip_length_km))
    reroute_factor = _finite("reroute_length_factor",
                             reroute_length_factor)
    _require(reroute_factor >= 1.0,
             "reroute_length_factor must be >= 1 (boundary route is "
             "not shorter than the through route)")
    tight = _finite("tight_factor", tight_factor)
    _require(tight >= 1.0, "tight_factor must be >= 1")

    def scenario(share):
        evaporated = through * share
        rerouted = through - evaporated
        return {
            "evaporation_share": share,
            "evaporated_veh_per_day": round(evaporated, 2),
            "rerouted_veh_per_day": round(rerouted, 2),
            "fits_boundary_spare": (None if spare is None
                                    else bool(rerouted <= spare)),
            "boundary_headroom_veh_per_day": (
                None if spare is None else round(spare - rerouted, 2)),
        }

    scenarios = {"low": scenario(low), "central": scenario(central),
                 "high": scenario(high)}
    evaporated = through * central
    rerouted = through - evaporated
    total_before = through + local
    if spare is None:
        rating = "unknown_capacity"
        break_even = None
    else:
        rating = ("absorbed" if rerouted <= spare else
                  "tight" if rerouted <= tight * spare
                  else "over_capacity")
        break_even = (0.0 if through == 0
                      else max(0.0, 1.0 - spare / through))
    if trip_length is None:
        veh_km = {"through_veh_km_before": None,
                  "rerouted_veh_km_after": None,
                  "evaporated_veh_km_removed": None,
                  "detour_extra_veh_km": None,
                  "net_veh_km_change": None}
    else:
        before = through * trip_length
        after = rerouted * trip_length * reroute_factor
        veh_km = {
            "through_veh_km_before": round(before, 2),
            "rerouted_veh_km_after": round(after, 2),
            "evaporated_veh_km_removed": round(
                evaporated * trip_length, 2),
            "detour_extra_veh_km": round(
                rerouted * trip_length * (reroute_factor - 1.0), 2),
            "net_veh_km_change": round(after - before, 2),
        }
    return {
        "through_traffic_veh_per_day": through,
        "local_traffic_veh_per_day": local,
        "internal_traffic_before_veh_per_day": round(total_before, 2),
        "internal_traffic_after_veh_per_day": round(local, 2),
        "internal_traffic_reduction_share": (
            round(through / total_before, 4) if total_before else 0.0),
        "evaporation_share": central,
        "evaporated_veh_per_day": round(evaporated, 2),
        "rerouted_veh_per_day": round(rerouted, 2),
        "scenarios": scenarios,
        "boundary_spare_capacity_veh_per_day": spare,
        "boundary_spare_utilization": (
            round(rerouted / spare, 4)
            if spare not in (None, 0) else None),
        "boundary_headroom_veh_per_day": (
            None if spare is None else round(spare - rerouted, 2)),
        "fits_boundary_spare": (None if spare is None
                                else bool(rerouted <= spare)),
        "break_even_evaporation_share": (
            round(break_even, 4) if break_even is not None else None),
        "break_even_within_high_scenario": (
            None if break_even is None else bool(break_even <= high)),
        "rating": rating,
        **veh_km,
        "screening_only": True,
    }
