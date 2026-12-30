"""Preliminary GIS helpers for transport screening (pure stdlib).

Educational / first-pass arithmetic only -- NOT surveying, cadastral,
navigation, or design-grade geodesy.  Everything here treats the Earth
as a sphere of mean radius ``EARTH_RADIUS_M`` (6,371,008.8 m) and works
in latitude/longitude degrees.  That is plenty for screening questions
("roughly how far is this gate from that interchange?", "which depot
is closest as the crow flies?", "how many count points fall in each
grid cell?") and wrong in ways that matter for setting out, land
parcels, or legal boundaries: a sphere ignores ellipsoidal flattening
(errors up to ~0.5% in distance), heights, map-projection distortion,
and datum shifts.  Use a real GIS / geodetic library (and the datum
your data is actually in) before quoting any result.

Conventions (stated once, used everywhere):

* Coordinates are ``(lat, lon)`` pairs in decimal degrees -- latitude
  first, unlike GeoJSON's ``[lon, lat]``.  Latitude must lie in
  [-90, 90], longitude in [-180, 180]; out-of-range input is rejected
  rather than silently wrapped, because a swapped lat/lon is the most
  common GIS bug and wrapping hides it.  (Outputs that compute a new
  longitude, e.g. :func:`destination_point`, are normalised to
  [-180, 180).)
* Bearings are initial (forward azimuth) degrees clockwise from true
  north, in [0, 360).  On a sphere the bearing changes along a long
  path; :func:`final_bearing_deg` gives the arrival bearing.
* Distances are great-circle (haversine) unless a docstring says
  otherwise.  Crow-flies distance is a lower bound on road distance,
  never a route length -- :func:`route_summary` reports both and
  their ratio (sinuosity) so the gap stays visible.
* Polygons are sequences of ``(lat, lon)`` vertices, implicitly closed
  (a repeated first vertex at the end is accepted and dropped).
  Point-in-polygon uses planar ray casting in lon/lat space, so it
  assumes the polygon does not cross the antimeridian (+/-180 lon)
  and is small enough that treating degrees as a plane is harmless
  for an inside/outside test.  Polygon *area*, by contrast, uses a
  spherical formula, so large polygons get a sane area.
* Buffers are circles of a stated radius.  :func:`buffer_area_approx`
  reports both the flat ``pi r^2`` area and the exact spherical-cap
  area; they agree to <0.01% for radii under ~50 km, which is why
  screening work can use the flat number -- and why it should not be
  extrapolated to continental buffers.
* Grid aggregation bins points into lat/lon cells.  A degree of
  longitude shrinks with ``cos(lat)``, so a "square" degree cell is
  not square on the ground except at the equator; cell areas and
  densities here account for that, and a metre-sized cell option
  converts using a stated reference latitude.

No third-party dependency: only :mod:`math` from the standard library.
"""

import math

__all__ = [
    "EARTH_RADIUS_M",
    "haversine_distance_m",
    "haversine_distance_km",
    "initial_bearing_deg",
    "final_bearing_deg",
    "destination_point",
    "midpoint",
    "cross_track_distance_m",
    "point_to_segment_distance_m",
    "buffer_area_approx",
    "buffer_polygon",
    "point_in_polygon",
    "polygon_area_m2",
    "polygon_perimeter_m",
    "polygon_centroid",
    "polyline_length_m",
    "road_length_from_polyline",
    "route_summary",
    "bounding_box",
    "grid_cell_id",
    "grid_aggregation",
    "nearest_facility",
    "k_nearest_facilities",
    "facilities_within_radius",
    "coverage_fraction",
]

#: IUGG mean Earth radius (m).  A stated spherical assumption, not a
#: geodetic datum.
EARTH_RADIUS_M = 6_371_008.8


# ---------------------------------------------------------------- validation
def _num(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


def _positive(name, value, *, allow_zero=False):
    value = _num(name, value)
    if value < 0 or (value == 0 and not allow_zero):
        bound = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{name} must be {bound}, got {value!r}")
    return value


def _lat(name, value):
    value = _num(name, value)
    if not -90.0 <= value <= 90.0:
        raise ValueError(
            f"{name} must be a latitude in [-90, 90], got {value!r} "
            "(check lat/lon order)")
    return value


def _lon(name, value):
    value = _num(name, value)
    if not -180.0 <= value <= 180.0:
        raise ValueError(
            f"{name} must be a longitude in [-180, 180], got {value!r} "
            "(check lat/lon order)")
    return value


def _point(name, point):
    if isinstance(point, (str, bytes)) or not hasattr(point, "__len__"):
        raise ValueError(f"{name} must be a (lat, lon) pair, got {point!r}")
    items = list(point)
    if len(items) != 2:
        raise ValueError(f"{name} must be a (lat, lon) pair, got {point!r}")
    return (_lat(f"{name} lat", items[0]), _lon(f"{name} lon", items[1]))


def _points(name, points, *, minimum):
    if isinstance(points, (str, bytes)) or not hasattr(points, "__iter__"):
        raise ValueError(f"{name} must be a sequence of (lat, lon) pairs")
    pts = [_point(f"{name}[{i}]", p) for i, p in enumerate(points)]
    if len(pts) < minimum:
        raise ValueError(
            f"{name} needs at least {minimum} point(s), got {len(pts)}")
    return pts


def _radius(earth_radius_m):
    return _positive("earth_radius_m", earth_radius_m)


def _normalise_lon(lon_deg):
    """Wrap a computed longitude into [-180, 180)."""
    return (lon_deg + 180.0) % 360.0 - 180.0


# ------------------------------------------------------------------ distance
def haversine_distance_m(lat1, lon1, lat2, lon2,
                         earth_radius_m=EARTH_RADIUS_M):
    """Great-circle distance (m) between two lat/lon points.

    Haversine form, numerically stable for the short distances typical
    of transport screening (unlike the spherical law of cosines).
    Identical points give exactly 0; antipodal points give ``pi * R``.
    """
    lat1, lon1 = _lat("lat1", lat1), _lon("lon1", lon1)
    lat2, lon2 = _lat("lat2", lat2), _lon("lon2", lon2)
    radius = _radius(earth_radius_m)
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = phi2 - phi1
    d_lambda = math.radians(lon2 - lon1)
    a = (math.sin(d_phi / 2.0) ** 2
         + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2)
    # Clamp: floating point can push `a` a hair outside [0, 1] near the
    # antipode, which would make asin/sqrt raise on valid input.
    a = min(1.0, max(0.0, a))
    return 2.0 * radius * math.asin(math.sqrt(a))


def haversine_distance_km(lat1, lon1, lat2, lon2,
                          earth_radius_m=EARTH_RADIUS_M):
    """Great-circle distance in kilometres; see :func:`haversine_distance_m`."""
    return haversine_distance_m(lat1, lon1, lat2, lon2,
                                earth_radius_m=earth_radius_m) / 1000.0


def initial_bearing_deg(lat1, lon1, lat2, lon2):
    """Initial bearing (deg clockwise from north, [0, 360)) from 1 to 2.

    Undefined for identical points (every direction is equally wrong),
    so that case raises instead of returning a plausible-looking 0.
    """
    lat1, lon1 = _lat("lat1", lat1), _lon("lon1", lon1)
    lat2, lon2 = _lat("lat2", lat2), _lon("lon2", lon2)
    if lat1 == lat2 and lon1 == lon2:
        raise ValueError("bearing is undefined for identical points")
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_lambda = math.radians(lon2 - lon1)
    y = math.sin(d_lambda) * math.cos(phi2)
    x = (math.cos(phi1) * math.sin(phi2)
         - math.sin(phi1) * math.cos(phi2) * math.cos(d_lambda))
    return math.degrees(math.atan2(y, x)) % 360.0


def final_bearing_deg(lat1, lon1, lat2, lon2):
    """Bearing (deg, [0, 360)) on arrival at point 2 travelling from 1.

    On a sphere this differs from the initial bearing except along a
    meridian or the equator; it is the reverse bearing from 2 to 1,
    rotated by 180 degrees.
    """
    return (initial_bearing_deg(lat2, lon2, lat1, lon1) + 180.0) % 360.0


def destination_point(lat, lon, bearing_deg, distance_m,
                      earth_radius_m=EARTH_RADIUS_M):
    """Point reached travelling ``distance_m`` along ``bearing_deg``.

    Inverse of :func:`haversine_distance_m` + :func:`initial_bearing_deg`
    on the sphere: feeding the result back into those recovers the
    inputs (up to floating point), which the tests assert.
    """
    lat, lon = _lat("lat", lat), _lon("lon", lon)
    bearing = _num("bearing_deg", bearing_deg) % 360.0
    distance = _positive("distance_m", distance_m, allow_zero=True)
    radius = _radius(earth_radius_m)
    delta = distance / radius
    theta = math.radians(bearing)
    phi1, lambda1 = math.radians(lat), math.radians(lon)
    sin_phi2 = (math.sin(phi1) * math.cos(delta)
                + math.cos(phi1) * math.sin(delta) * math.cos(theta))
    phi2 = math.asin(min(1.0, max(-1.0, sin_phi2)))
    lambda2 = lambda1 + math.atan2(
        math.sin(theta) * math.sin(delta) * math.cos(phi1),
        math.cos(delta) - math.sin(phi1) * math.sin(phi2))
    return {"lat": math.degrees(phi2),
            "lon": _normalise_lon(math.degrees(lambda2)),
            "bearing_deg": bearing, "distance_m": distance}


def midpoint(lat1, lon1, lat2, lon2):
    """Great-circle midpoint of two points, as ``{"lat", "lon"}``.

    Averaging lat/lon directly is only right for nearby points; this
    uses the spherical formula, so the midpoint of two points either
    side of the antimeridian lands near +/-180, not near 0.
    """
    lat1, lon1 = _lat("lat1", lat1), _lon("lon1", lon1)
    lat2, lon2 = _lat("lat2", lat2), _lon("lon2", lon2)
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_lambda = math.radians(lon2 - lon1)
    bx = math.cos(phi2) * math.cos(d_lambda)
    by = math.cos(phi2) * math.sin(d_lambda)
    phi_m = math.atan2(math.sin(phi1) + math.sin(phi2),
                       math.hypot(math.cos(phi1) + bx, by))
    lambda_m = math.radians(lon1) + math.atan2(
        by, math.cos(phi1) + bx)
    return {"lat": math.degrees(phi_m),
            "lon": _normalise_lon(math.degrees(lambda_m))}


def cross_track_distance_m(lat, lon, path_lat1, path_lon1,
                           path_lat2, path_lon2,
                           earth_radius_m=EARTH_RADIUS_M):
    """Signed perpendicular distance (m) from a point to a great-circle path.

    Sign convention: positive when the point lies to the *right* of the
    direction of travel from path point 1 to path point 2 (e.g. east of
    a northbound path).  This is distance to the infinite great circle,
    not to the segment -- use :func:`point_to_segment_distance_m` when
    the nearest point might be an endpoint.
    """
    radius = _radius(earth_radius_m)
    d13 = haversine_distance_m(path_lat1, path_lon1, lat, lon,
                               earth_radius_m=radius)
    if d13 == 0.0:
        return 0.0
    theta13 = math.radians(
        initial_bearing_deg(path_lat1, path_lon1, lat, lon))
    theta12 = math.radians(
        initial_bearing_deg(path_lat1, path_lon1, path_lat2, path_lon2))
    return math.asin(min(1.0, max(-1.0,
                                  math.sin(d13 / radius)
                                  * math.sin(theta13 - theta12)))) * radius


def point_to_segment_distance_m(lat, lon, seg_lat1, seg_lon1,
                                seg_lat2, seg_lon2,
                                earth_radius_m=EARTH_RADIUS_M):
    """Distance (m) from a point to a straight lat/lon segment.

    Computed in a local equirectangular projection centred on the
    query point (x scaled by ``cos(lat)``), which is accurate for the
    short segments typical of a road centreline and degrades gracefully
    for long ones -- split long segments before trusting this.  Returns
    the distance, where along the segment the closest point falls
    (``fraction_along_segment`` in [0, 1], clamped to the endpoints),
    and that closest point.
    """
    lat, lon = _lat("lat", lat), _lon("lon", lon)
    a = (_lat("seg_lat1", seg_lat1), _lon("seg_lon1", seg_lon1))
    b = (_lat("seg_lat2", seg_lat2), _lon("seg_lon2", seg_lon2))
    radius = _radius(earth_radius_m)
    cos_lat = math.cos(math.radians(lat))

    def project(p):
        return (radius * cos_lat * math.radians(_normalise_lon(p[1] - lon)),
                radius * math.radians(p[0] - lat))

    ax, ay = project(a)
    bx, by = project(b)
    dx, dy = bx - ax, by - ay
    length_sq = dx * dx + dy * dy
    if length_sq == 0.0:
        fraction = 0.0
    else:
        fraction = min(1.0, max(0.0, -(ax * dx + ay * dy) / length_sq))
    cx, cy = ax + fraction * dx, ay + fraction * dy
    closest_lat = lat + math.degrees(cy / radius)
    closest_lon = lon
    if abs(cos_lat) > 1e-12:
        closest_lon = _normalise_lon(
            lon + math.degrees(cx / (radius * cos_lat)))
    return {"distance_m": math.hypot(cx, cy),
            "fraction_along_segment": fraction,
            "closest_lat": min(90.0, max(-90.0, closest_lat)),
            "closest_lon": closest_lon}


# -------------------------------------------------------------------- buffer
def buffer_area_approx(radius_m, earth_radius_m=EARTH_RADIUS_M):
    """Area of a circular buffer of ``radius_m`` around a point.

    Reports the flat ``pi r^2`` approximation alongside the exact
    spherical-cap area ``2 pi R^2 (1 - cos(r/R))`` and their relative
    difference, so the size of the approximation is explicit rather
    than assumed.  For a 500 m walk catchment the difference is below
    one part in a million; it only matters for very large radii.
    """
    radius_m = _positive("radius_m", radius_m, allow_zero=True)
    earth = _radius(earth_radius_m)
    if radius_m > math.pi * earth:
        raise ValueError(
            "radius_m exceeds half the Earth's circumference; "
            "a buffer that large covers the whole sphere")
    planar = math.pi * radius_m ** 2
    # 2 pi R^2 (1 - cos(r/R)) rewritten with sin^2: the cos form loses
    # most of its significant digits to cancellation for small buffers.
    spherical = 4.0 * math.pi * earth ** 2 * math.sin(
        radius_m / (2.0 * earth)) ** 2
    rel = (abs(planar - spherical) / spherical) if spherical else 0.0
    return {"radius_m": radius_m,
            "planar_area_m2": planar,
            "spherical_cap_area_m2": spherical,
            "area_km2": spherical / 1e6,
            "planar_relative_error": rel,
            "circumference_m": 2.0 * math.pi * radius_m}


def buffer_polygon(lat, lon, radius_m, n_vertices=32,
                   earth_radius_m=EARTH_RADIUS_M):
    """Approximate a circular buffer as a polygon of ``(lat, lon)`` vertices.

    Vertices are placed by :func:`destination_point` at evenly spaced
    bearings, so every vertex is (to floating point) exactly
    ``radius_m`` from the centre; the straight edges between them cut
    slightly inside the true circle, more so with fewer vertices.
    """
    lat, lon = _lat("lat", lat), _lon("lon", lon)
    radius_m = _positive("radius_m", radius_m, allow_zero=True)
    if isinstance(n_vertices, bool) or not isinstance(n_vertices, int):
        raise ValueError(f"n_vertices must be an int, got {n_vertices!r}")
    if n_vertices < 3:
        raise ValueError(f"n_vertices must be >= 3, got {n_vertices}")
    vertices = []
    for i in range(n_vertices):
        dest = destination_point(lat, lon, 360.0 * i / n_vertices,
                                 radius_m, earth_radius_m=earth_radius_m)
        vertices.append((dest["lat"], dest["lon"]))
    return vertices


# ------------------------------------------------------------------- polygon
def _polygon(name, polygon):
    pts = _points(name, polygon, minimum=3)
    if pts[0] == pts[-1] and len(pts) > 3:
        pts = pts[:-1]
    if len(set(pts)) < 3:
        raise ValueError(f"{name} needs at least 3 distinct vertices")
    return pts


def _on_segment_deg(lat, lon, a, b, tol=1e-9):
    """True if (lat, lon) lies on segment a-b in lon/lat plane."""
    cross = ((lon - a[1]) * (b[0] - a[0])
             - (lat - a[0]) * (b[1] - a[1]))
    scale = max(1.0, abs(b[0] - a[0]), abs(b[1] - a[1]))
    if abs(cross) > tol * scale:
        return False
    return (min(a[0], b[0]) - tol <= lat <= max(a[0], b[0]) + tol
            and min(a[1], b[1]) - tol <= lon <= max(a[1], b[1]) + tol)


def point_in_polygon(lat, lon, polygon, include_boundary=True):
    """True if the point is inside ``polygon`` (ray casting, lon/lat plane).

    Assumes the polygon does not cross the antimeridian; a polygon
    spanning +/-180 longitude would need its longitudes unwrapped
    first.  Points exactly on an edge or vertex count as inside when
    ``include_boundary`` is true (the usual catchment convention) and
    outside when it is false.
    """
    lat, lon = _lat("lat", lat), _lon("lon", lon)
    pts = _polygon("polygon", polygon)
    inside = False
    n = len(pts)
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        if _on_segment_deg(lat, lon, a, b):
            return bool(include_boundary)
        # Ray cast towards +lon: count edges straddling the point's lat.
        if (a[0] > lat) != (b[0] > lat):
            lon_at_lat = a[1] + (lat - a[0]) * (b[1] - a[1]) / (b[0] - a[0])
            if lon < lon_at_lat:
                inside = not inside
    return inside


def polygon_area_m2(polygon, earth_radius_m=EARTH_RADIUS_M):
    """Spherical polygon area (m^2), Chamberlain-Duquette formula.

    Works for polygons of any size that do not cross the antimeridian
    and do not enclose a pole; orientation (clockwise vs anticlockwise)
    does not matter.  A self-intersecting (bow-tie) polygon returns the
    net signed-lobe area, which is rarely what the caller wants --
    validate the ring first if that is a possibility.
    """
    pts = _polygon("polygon", polygon)
    radius = _radius(earth_radius_m)
    total = 0.0
    n = len(pts)
    for i in range(n):
        lat1, lon1 = pts[i]
        lat2, lon2 = pts[(i + 1) % n]
        total += math.radians(lon2 - lon1) * (
            2.0 + math.sin(math.radians(lat1))
            + math.sin(math.radians(lat2)))
    return abs(total) * radius ** 2 / 2.0


def polygon_perimeter_m(polygon, earth_radius_m=EARTH_RADIUS_M):
    """Perimeter (m): sum of great-circle edge lengths, closing the ring."""
    pts = _polygon("polygon", polygon)
    radius = _radius(earth_radius_m)
    n = len(pts)
    return sum(
        haversine_distance_m(pts[i][0], pts[i][1],
                             pts[(i + 1) % n][0], pts[(i + 1) % n][1],
                             earth_radius_m=radius)
        for i in range(n))


def polygon_centroid(polygon):
    """Planar (lon/lat shoelace) centroid as ``{"lat", "lon"}``.

    Fine for neighbourhood-scale polygons; for large or antimeridian-
    crossing polygons use a proper spherical centroid.  A degenerate
    (zero-area, e.g. collinear) ring falls back to the vertex average
    rather than dividing by zero.
    """
    pts = _polygon("polygon", polygon)
    cross_sum = lat_sum = lon_sum = 0.0
    n = len(pts)
    for i in range(n):
        lat1, lon1 = pts[i]
        lat2, lon2 = pts[(i + 1) % n]
        cross = lon1 * lat2 - lon2 * lat1
        cross_sum += cross
        lon_sum += (lon1 + lon2) * cross
        lat_sum += (lat1 + lat2) * cross
    if abs(cross_sum) < 1e-15:
        return {"lat": sum(p[0] for p in pts) / n,
                "lon": sum(p[1] for p in pts) / n}
    return {"lat": lat_sum / (3.0 * cross_sum),
            "lon": lon_sum / (3.0 * cross_sum)}


# ------------------------------------------------------------------ polyline
def polyline_length_m(points, earth_radius_m=EARTH_RADIUS_M):
    """Total great-circle length (m) of a polyline through ``points``.

    One point gives 0.0; consecutive duplicate points contribute 0.
    This measures the polyline as given -- a road centreline digitised
    with sparse vertices cuts corners and understates true length.
    """
    pts = _points("points", points, minimum=1)
    radius = _radius(earth_radius_m)
    return sum(
        haversine_distance_m(pts[i][0], pts[i][1],
                             pts[i + 1][0], pts[i + 1][1],
                             earth_radius_m=radius)
        for i in range(len(pts) - 1))


def road_length_from_polyline(points, earth_radius_m=EARTH_RADIUS_M):
    """Road length from a centreline polyline, with per-segment detail.

    Returns the total length (m and km), each segment length, the
    longest segment (a digitising-quality flag: one very long segment
    usually means a missing vertex, not a straight road), and the
    vertex count.
    """
    pts = _points("points", points, minimum=2)
    radius = _radius(earth_radius_m)
    segments = [
        haversine_distance_m(pts[i][0], pts[i][1],
                             pts[i + 1][0], pts[i + 1][1],
                             earth_radius_m=radius)
        for i in range(len(pts) - 1)]
    total = sum(segments)
    return {"length_m": total,
            "length_km": total / 1000.0,
            "segment_lengths_m": segments,
            "n_vertices": len(pts),
            "n_segments": len(segments),
            "longest_segment_m": max(segments) if segments else 0.0,
            "mean_segment_m": total / len(segments) if segments else 0.0}


def route_summary(points, earth_radius_m=EARTH_RADIUS_M):
    """Polyline length vs crow-flies distance between its endpoints.

    ``sinuosity`` = polyline length / straight-line distance (>= 1 for
    any real route, exactly 1 only for a great-circle path); it is a
    quick circuity screen, not a network circuity measure.  A closed
    loop (start == end) has undefined sinuosity and reports ``None``
    rather than dividing by zero.
    """
    pts = _points("points", points, minimum=2)
    radius = _radius(earth_radius_m)
    road = road_length_from_polyline(pts, earth_radius_m=radius)
    straight = haversine_distance_m(pts[0][0], pts[0][1],
                                    pts[-1][0], pts[-1][1],
                                    earth_radius_m=radius)
    return {"length_m": road["length_m"],
            "length_km": road["length_km"],
            "straight_line_m": straight,
            "sinuosity": (road["length_m"] / straight) if straight else None,
            "n_vertices": len(pts),
            "start": pts[0], "end": pts[-1]}


def bounding_box(points, padding_m=0.0, earth_radius_m=EARTH_RADIUS_M):
    """Lat/lon bounding box of ``points``, optionally padded by metres.

    Padding converts metres to degrees at the box's mid-latitude, so
    the longitude pad widens towards the poles.  The box does not wrap
    the antimeridian: points either side of +/-180 produce a near-
    global box, flagged by ``possible_antimeridian_span`` when the
    longitude span exceeds 180 degrees.
    """
    pts = _points("points", points, minimum=1)
    padding = _positive("padding_m", padding_m, allow_zero=True)
    radius = _radius(earth_radius_m)
    min_lat = min(p[0] for p in pts)
    max_lat = max(p[0] for p in pts)
    min_lon = min(p[1] for p in pts)
    max_lon = max(p[1] for p in pts)
    if padding:
        lat_pad = math.degrees(padding / radius)
        mid_lat = (min_lat + max_lat) / 2.0
        cos_mid = max(0.01, abs(math.cos(math.radians(mid_lat))))
        lon_pad = lat_pad / cos_mid
        min_lat = max(-90.0, min_lat - lat_pad)
        max_lat = min(90.0, max_lat + lat_pad)
        min_lon = max(-180.0, min_lon - lon_pad)
        max_lon = min(180.0, max_lon + lon_pad)
    return {"min_lat": min_lat, "max_lat": max_lat,
            "min_lon": min_lon, "max_lon": max_lon,
            "lat_span_deg": max_lat - min_lat,
            "lon_span_deg": max_lon - min_lon,
            "centre_lat": (min_lat + max_lat) / 2.0,
            "centre_lon": (min_lon + max_lon) / 2.0,
            "possible_antimeridian_span": (max_lon - min_lon) > 180.0}


# ---------------------------------------------------------------------- grid
def _grid_cell_degrees(cell_size_deg, cell_size_m, reference_lat,
                       earth_radius_m):
    """Resolve the mutually exclusive cell-size options to (lat_deg, lon_deg)."""
    if (cell_size_deg is None) == (cell_size_m is None):
        raise ValueError(
            "give exactly one of cell_size_deg and cell_size_m")
    if cell_size_deg is not None:
        size = _positive("cell_size_deg", cell_size_deg)
        if size > 180.0:
            raise ValueError("cell_size_deg must be <= 180")
        return size, size
    size_m = _positive("cell_size_m", cell_size_m)
    radius = _radius(earth_radius_m)
    lat_deg = math.degrees(size_m / radius)
    if reference_lat is None:
        raise ValueError(
            "cell_size_m needs reference_lat (longitude degrees shrink "
            "with cos(lat), so a metre cell is latitude-dependent)")
    ref = _lat("reference_lat", reference_lat)
    cos_ref = abs(math.cos(math.radians(ref)))
    if cos_ref < 0.01:
        raise ValueError(
            "reference_lat too close to a pole for a metre-sized grid")
    return lat_deg, lat_deg / cos_ref


def grid_cell_id(lat, lon, cell_size_deg=None, cell_size_m=None,
                 reference_lat=None, earth_radius_m=EARTH_RADIUS_M):
    """Grid cell ``(row, col)`` containing a point.

    Rows count north from the equator, columns east from the prime
    meridian, both by ``floor(coord / cell_size)`` -- so a point exactly
    on a boundary belongs to the cell north/east of it, consistently.
    Give exactly one of ``cell_size_deg`` / ``cell_size_m`` (the latter
    also needs ``reference_lat``).
    """
    lat, lon = _lat("lat", lat), _lon("lon", lon)
    lat_deg, lon_deg = _grid_cell_degrees(
        cell_size_deg, cell_size_m, reference_lat, earth_radius_m)
    return (math.floor(lat / lat_deg), math.floor(lon / lon_deg))


def grid_aggregation(points, cell_size_deg=None, cell_size_m=None,
                     reference_lat=None, weights=None,
                     earth_radius_m=EARTH_RADIUS_M):
    """Aggregate points (optionally weighted) into a lat/lon grid.

    Typical use: binning count sites, crashes, or trip ends into cells
    for a heat map.  ``weights`` (e.g. vehicles/day per site) must match
    ``points`` in length and be non-negative; unweighted, each point
    weighs 1.  When ``cell_size_m`` is given without ``reference_lat``,
    the mean latitude of the points is used and reported, so the
    conversion is never hidden.  Cells are returned busiest-first
    (weight, then count, then cell id for determinism), each with its
    bounds, point centroid, approximate ground area, and density.
    """
    pts = _points("points", points, minimum=1)
    radius = _radius(earth_radius_m)
    if weights is None:
        wts = [1.0] * len(pts)
    else:
        if isinstance(weights, (str, bytes)) \
                or not hasattr(weights, "__iter__"):
            raise ValueError("weights must be a sequence of numbers")
        wts = [_positive(f"weights[{i}]", w, allow_zero=True)
               for i, w in enumerate(weights)]
        if len(wts) != len(pts):
            raise ValueError(
                f"weights length {len(wts)} != points length {len(pts)}")
    ref_used = reference_lat
    if cell_size_m is not None and reference_lat is None:
        ref_used = sum(p[0] for p in pts) / len(pts)
    lat_deg, lon_deg = _grid_cell_degrees(
        cell_size_deg, cell_size_m, ref_used, radius)

    cells = {}
    for (lat, lon), weight in zip(pts, wts):
        key = (math.floor(lat / lat_deg), math.floor(lon / lon_deg))
        cell = cells.setdefault(key, {"count": 0, "weight": 0.0,
                                      "lat_sum": 0.0, "lon_sum": 0.0})
        cell["count"] += 1
        cell["weight"] += weight
        cell["lat_sum"] += lat
        cell["lon_sum"] += lon

    results = []
    for (row, col), cell in cells.items():
        centroid_lat = cell["lat_sum"] / cell["count"]
        centroid_lon = cell["lon_sum"] / cell["count"]
        height_m = math.radians(lat_deg) * radius
        width_m = (math.radians(lon_deg) * radius
                   * abs(math.cos(math.radians(centroid_lat))))
        area_km2 = height_m * width_m / 1e6
        results.append({
            "cell": (row, col),
            "count": cell["count"],
            "weight": cell["weight"],
            "centroid_lat": centroid_lat,
            "centroid_lon": centroid_lon,
            "min_lat": row * lat_deg, "max_lat": (row + 1) * lat_deg,
            "min_lon": col * lon_deg, "max_lon": (col + 1) * lon_deg,
            "cell_area_km2_approx": area_km2,
            "weight_density_per_km2": (
                cell["weight"] / area_km2 if area_km2 else None),
        })
    results.sort(key=lambda c: (-c["weight"], -c["count"], c["cell"]))
    return {"cells": results,
            "n_points": len(pts),
            "n_cells": len(results),
            "total_weight": sum(wts),
            "cell_lat_deg": lat_deg,
            "cell_lon_deg": lon_deg,
            "reference_lat_used": ref_used}


# ----------------------------------------------------------------- facilities
def _facility(index, facility):
    """Normalise a facility: dict or (lat, lon) / (name, lat, lon) tuple."""
    if isinstance(facility, dict):
        lat = facility.get("lat", facility.get("latitude"))
        lon = facility.get("lon", facility.get("longitude"))
        if lat is None or lon is None:
            raise ValueError(
                f"facilities[{index}] dict needs lat/lon keys, "
                f"got keys {sorted(facility)}")
        name = facility.get("name", facility.get("id", index))
        return {"name": name,
                "lat": _lat(f"facilities[{index}] lat", lat),
                "lon": _lon(f"facilities[{index}] lon", lon),
                "index": index}
    if isinstance(facility, (str, bytes)) \
            or not hasattr(facility, "__len__"):
        raise ValueError(
            f"facilities[{index}] must be a dict or tuple, got {facility!r}")
    items = list(facility)
    if len(items) == 2:
        name, lat, lon = index, items[0], items[1]
    elif len(items) == 3:
        name, lat, lon = items
    else:
        raise ValueError(
            f"facilities[{index}] tuple must be (lat, lon) or "
            f"(name, lat, lon), got {facility!r}")
    return {"name": name,
            "lat": _lat(f"facilities[{index}] lat", lat),
            "lon": _lon(f"facilities[{index}] lon", lon),
            "index": index}


def _facilities(facilities):
    if isinstance(facilities, (str, bytes)) \
            or not hasattr(facilities, "__iter__"):
        raise ValueError("facilities must be a sequence")
    facs = [_facility(i, f) for i, f in enumerate(facilities)]
    if not facs:
        raise ValueError("facilities must not be empty")
    return facs


def _ranked(lat, lon, facilities, earth_radius_m):
    radius = _radius(earth_radius_m)
    ranked = []
    for fac in _facilities(facilities):
        distance = haversine_distance_m(lat, lon, fac["lat"], fac["lon"],
                                        earth_radius_m=radius)
        bearing = (initial_bearing_deg(lat, lon, fac["lat"], fac["lon"])
                   if distance > 0 else None)
        ranked.append({**fac, "distance_m": distance,
                       "distance_km": distance / 1000.0,
                       "bearing_deg": bearing})
    # Stable sort: exact ties keep the caller's original order, so the
    # "nearest" of two equidistant facilities is deterministic.
    ranked.sort(key=lambda f: f["distance_m"])
    for rank, fac in enumerate(ranked, start=1):
        fac["rank"] = rank
    return ranked


def nearest_facility(lat, lon, facilities, earth_radius_m=EARTH_RADIUS_M):
    """Closest facility to a point, crow-flies.

    ``facilities`` items may be dicts (``name``/``id`` plus ``lat``/``lon``
    or ``latitude``/``longitude``), ``(lat, lon)`` tuples, or
    ``(name, lat, lon)`` tuples.  Returns the facility with its
    distance and bearing; ``bearing_deg`` is ``None`` when the point
    coincides with the facility.  Crow-flies nearest is not always
    road-network nearest (a wadi or motorway in between sees to that)
    -- treat this as a screen, then route the shortlist properly.
    """
    lat, lon = _lat("lat", lat), _lon("lon", lon)
    return _ranked(lat, lon, facilities, earth_radius_m)[0]


def k_nearest_facilities(lat, lon, facilities, k=3,
                         earth_radius_m=EARTH_RADIUS_M):
    """The ``k`` closest facilities, nearest first (all of them if k > n)."""
    lat, lon = _lat("lat", lat), _lon("lon", lon)
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be a positive int, got {k!r}")
    return _ranked(lat, lon, facilities, earth_radius_m)[:k]


def facilities_within_radius(lat, lon, facilities, radius_m,
                             earth_radius_m=EARTH_RADIUS_M):
    """All facilities within ``radius_m`` of a point, nearest first.

    The boundary is inclusive: a facility exactly ``radius_m`` away
    counts as within, matching the buffer convention.
    """
    lat, lon = _lat("lat", lat), _lon("lon", lon)
    radius_m = _positive("radius_m", radius_m, allow_zero=True)
    return [f for f in _ranked(lat, lon, facilities, earth_radius_m)
            if f["distance_m"] <= radius_m]


def coverage_fraction(demand_points, facilities, radius_m,
                      weights=None, earth_radius_m=EARTH_RADIUS_M):
    """Share of demand points within ``radius_m`` of any facility.

    The classic catchment screen: what fraction of (optionally
    weighted, e.g. population) demand sits inside a walk/drive buffer
    of at least one facility.  Buffers are crow-flies circles, so this
    overstates true network coverage -- read it as an upper bound.
    Returns counts, weighted share, and the uncovered demand indices
    so the gaps can be mapped, not just averaged away.
    """
    pts = _points("demand_points", demand_points, minimum=1)
    facs = _facilities(facilities)
    radius_m = _positive("radius_m", radius_m, allow_zero=True)
    radius = _radius(earth_radius_m)
    if weights is None:
        wts = [1.0] * len(pts)
    else:
        if isinstance(weights, (str, bytes)) \
                or not hasattr(weights, "__iter__"):
            raise ValueError("weights must be a sequence of numbers")
        wts = [_positive(f"weights[{i}]", w, allow_zero=True)
               for i, w in enumerate(weights)]
        if len(wts) != len(pts):
            raise ValueError(
                f"weights length {len(wts)} != demand_points "
                f"length {len(pts)}")
    uncovered = []
    covered_weight = 0.0
    for i, ((lat, lon), weight) in enumerate(zip(pts, wts)):
        nearest = min(
            haversine_distance_m(lat, lon, f["lat"], f["lon"],
                                 earth_radius_m=radius) for f in facs)
        if nearest <= radius_m:
            covered_weight += weight
        else:
            uncovered.append(i)
    total_weight = sum(wts)
    return {"radius_m": radius_m,
            "n_demand_points": len(pts),
            "n_covered": len(pts) - len(uncovered),
            "covered_fraction": (len(pts) - len(uncovered)) / len(pts),
            "covered_weight": covered_weight,
            "total_weight": total_weight,
            "covered_weight_fraction": (
                covered_weight / total_weight if total_weight else None),
            "uncovered_indices": uncovered}
