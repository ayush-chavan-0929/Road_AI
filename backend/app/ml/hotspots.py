from __future__ import annotations

from collections import Counter
from typing import Iterable

from app.utils.geo import circle_polygon_geojson, haversine_meters


SEVERITY_RANK = {"none": 0, "low": 1, "medium": 2, "high": 3}


def cluster_hotspots(
    reports: Iterable[dict],
    radius_meters: float = 250.0,
    min_reports: int = 2,
) -> list[dict]:
    """
    Pure-Python DBSCAN-style density clustering using Haversine distance.
    Excludes rejected/resolved reports from active hotspot clusters.
    Each input dict requires: report_id, latitude, longitude, dominant_hazard_type,
    overall_severity, priority_score, status.
    """
    active = [
        r for r in reports
        if r.get("status") not in ("rejected", "resolved")
    ]
    n = len(active)
    if n < min_reports:
        return []

    # Precompute neighbor lists within eps = radius_meters
    neighbors: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        lat_i, lon_i = active[i]["latitude"], active[i]["longitude"]
        for j in range(i, n):
            dist = haversine_meters(lat_i, lon_i, active[j]["latitude"], active[j]["longitude"])
            if dist <= radius_meters:
                neighbors[i].append(j)
                if i != j:
                    neighbors[j].append(i)

    visited = [False] * n
    assigned = [-1] * n
    clusters: list[list[int]] = []

    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        if len(neighbors[i]) < min_reports:
            continue

        cluster_id = len(clusters)
        cluster_indices: list[int] = []
        queue = list(neighbors[i])
        assigned[i] = cluster_id
        cluster_indices.append(i)

        while queue:
            idx = queue.pop(0)
            if not visited[idx]:
                visited[idx] = True
                if len(neighbors[idx]) >= min_reports:
                    for nb in neighbors[idx]:
                        if nb not in queue and assigned[nb] == -1:
                            queue.append(nb)
            if assigned[idx] == -1:
                assigned[idx] = cluster_id
                cluster_indices.append(idx)

        clusters.append(cluster_indices)

    results = []
    for c_idx, idxs in enumerate(clusters):
        members = [active[k] for k in idxs]
        c_lat = sum(m["latitude"] for m in members) / len(members)
        c_lon = sum(m["longitude"] for m in members) / len(members)

        # Effective cluster radius encompasses all member points (+ buffer)
        max_dist = max(
            haversine_meters(c_lat, c_lon, m["latitude"], m["longitude"])
            for m in members
        )
        eff_radius = round(max(80.0, max_dist + 45.0), 1)

        hazard_counts = Counter(
            m["dominant_hazard_type"] or "damaged_surface" for m in members
        )
        dominant = hazard_counts.most_common(1)[0][0]
        max_sev = max(
            (m.get("overall_severity") or "low" for m in members),
            key=lambda s: SEVERITY_RANK.get(s, 0),
        )
        avg_priority = sum(float(m.get("priority_score") or 0.0) for m in members) / len(members)
        # Boost slightly for cluster density
        density_boost = min(15.0, (len(members) - 1) * 3.5)
        hotspot_priority = round(min(100.0, avg_priority + density_boost), 1)

        report_ids = sorted(int(m["report_id"]) for m in members)
        cluster_key = f"hs_{round(c_lat, 4)}_{round(c_lon, 4)}_{len(report_ids)}"

        results.append({
            "cluster_key": cluster_key,
            "center_lat": round(c_lat, 6),
            "center_lon": round(c_lon, 6),
            "radius_meters": eff_radius,
            "geometry": circle_polygon_geojson(c_lat, c_lon, eff_radius),
            "hazard_count": len(members),
            "report_ids": report_ids,
            "dominant_hazard_type": dominant,
            "max_severity": max_sev,
            "priority_score": hotspot_priority,
        })

    results.sort(key=lambda h: (-h["priority_score"], -h["hazard_count"]))
    return results
