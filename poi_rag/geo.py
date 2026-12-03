"""Place-level spatial predicates, evaluated before any vector is read."""
import math

EARTH_RADIUS_M = 6371000


def distance_m(a, b):
    if b.get("lat") is None or b.get("lon") is None:
        return None
    lat1, lat2 = math.radians(a["lat"]), math.radians(b["lat"])
    value = math.sin((lat2-lat1)/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin(math.radians(b["lon"]-a["lon"])/2)**2
    return 2*EARTH_RADIUS_M*math.asin(math.sqrt(min(1, max(0, value))))


def ranges(filters):
    result = list(filters.get("geo_constraints") or [])
    if filters.get("center") is not None:
        result.insert(0, {key: filters[key] for key in ("center", "radius_m", "min_radius_m", "min_inclusive") if key in filters})
    for item in result:
        numbers = [item["center"]["lat"], item["center"]["lon"], item["radius_m"], item.get("min_radius_m", 0)]
        if not all(isinstance(n, (int, float)) and math.isfinite(n) for n in numbers):
            raise ValueError("Spatial coordinates and distances must be finite numbers")
        if not 0 <= item.get("min_radius_m", 0) <= item["radius_m"]:
            raise ValueError("min_radius_m must be between zero and radius_m")
    return result


def within(point, constraint):
    d = distance_m(constraint["center"], point)
    minimum = constraint.get("min_radius_m", 0)
    return d is not None and d <= constraint["radius_m"] and (d >= minimum if constraint.get("min_inclusive", True) else d > minimum)


def bounding_box(center, radius_m):
    angle = min(math.pi, radius_m/EARTH_RADIUS_M)
    lat = math.radians(center["lat"])
    low, high = max(-math.pi/2, lat-angle), min(math.pi/2, lat+angle)
    if low <= -math.pi/2 or high >= math.pi/2:
        longitude_ranges = [(-180, 180)]
    else:
        delta = math.degrees(math.asin(min(1, math.sin(angle)/math.cos(lat))))
        left, right = center["lon"]-delta, center["lon"]+delta
        longitude_ranges = [(left+360, 180), (-180, right)] if left < -180 else [(left, 180), (-180, right-360)] if right > 180 else [(left, right)]
    # Keep the coarse box conservative at floating-point boundaries; exact
    # inclusion/exclusion is decided by the subsequent Haversine predicate.
    epsilon = 1e-9
    return max(-90, math.degrees(low)-epsilon), min(90, math.degrees(high)+epsilon), [(max(-180,a-epsilon),min(180,b+epsilon)) for a,b in longitude_ranges]


def category_values(values):
    result = set(values)
    if result.intersection({"coffee", "cafe"}):
        result.update({"coffee", "cafe"})
    return sorted(result)
