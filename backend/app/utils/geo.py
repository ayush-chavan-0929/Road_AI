from __future__ import annotations

import math


EARTH_RADIUS_METERS = 6_371_000.0


def validate_coordinates(latitude: float, longitude: float) -> None:
    if not (-90.0 <= latitude <= 90.0):
        raise ValueError(f"Latitude must be between -90 and 90, got {latitude}")
    if not (-180.0 <= longitude <= 180.0):
        raise ValueError(f"Longitude must be between -180 and 180, got {longitude}")


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two WGS84 coordinates in meters."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return EARTH_RADIUS_METERS * c


def bbox_area_ratio(bbox: list[int], width: int, height: int) -> float:
    if width <= 0 or height <= 0 or len(bbox) != 4:
        return 0.0
    x1, y1, x2, y2 = bbox
    w = max(0, x2 - x1)
    h = max(0, y2 - y1)
    return min(1.0, (w * h) / float(width * height))


def circle_polygon_geojson(
    center_lat: float, center_lon: float, radius_meters: float, num_points: int = 20
) -> dict:
    """Approximate a circle as a closed GeoJSON Polygon (lon, lat order)."""
    coords = []
    lat_rad = math.radians(center_lat)
    meters_per_deg_lat = 111_320.0
    meters_per_deg_lon = max(1e-6, 111_320.0 * math.cos(lat_rad))

    for i in range(num_points + 1):
        angle = 2.0 * math.pi * (i % num_points) / num_points
        d_lat = (radius_meters * math.sin(angle)) / meters_per_deg_lat
        d_lon = (radius_meters * math.cos(angle)) / meters_per_deg_lon
        coords.append([round(center_lon + d_lon, 6), round(center_lat + d_lat, 6)])

    return {"type": "Polygon", "coordinates": [coords]}
