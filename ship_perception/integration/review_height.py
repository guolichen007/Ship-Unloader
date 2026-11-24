"""Derive display reference heights from current, selected-vessel Raw returns."""

import numpy as np
from scipy.spatial import cKDTree

from ship_perception.perception.interior_rim_search import metric_bins
from ship_perception.perception.opening_interior_support import signed_clearance


def _mode_samples(points, indexes, polygon, config):
    # Equal-area voting prevents a dense vertical slice from dominating the height reference.
    step = config["geometry"]["coarse_voxel_m"]
    keys = metric_bins(points[:, :2] - polygon.min(0), step)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    order = np.lexsort((indexes, points[:, 2], inverse))
    groups = inverse[order]
    cuts = np.r_[0, np.flatnonzero(groups[1:] != groups[:-1]) + 1, len(groups)]
    return order[(cuts[:-1] + cuts[1:] - 1) // 2]


def _height_modes(xyz, ids, polygon, config):
    if len(ids) < 3:
        return []
    # Keep distinct vertical populations within each XY tile before balancing.
    points = xyz[ids]
    tile = metric_bins(points[:, :2] - polygon.min(0), config["geometry"]["coarse_voxel_m"])
    vertical = metric_bins(points[:, 2] - points[:, 2].min(), config["roi"]["opening_drop_m"])
    _, first = np.unique(np.column_stack((tile, vertical)), axis=0, return_index=True)
    ids = ids[first]
    # Select disjoint height populations. A tie uses sorted Raw order, not a preference
    # for the highest return. Populations are considered separately for a plane fit.
    width = config["roi"]["opening_drop_m"]
    active = np.argsort(xyz[ids, 2], kind="stable")
    modes = []
    while len(active) >= 3 and len(modes) < 4:
        z = xyz[ids[active], 2]
        end = np.searchsorted(z, z + width, side="right")
        first = int(np.argmax(end - np.arange(len(z))))
        last = end[first]
        if last - first < 3:
            break
        population = ids[active[first:last]]
        chosen = _mode_samples(xyz[population], population, polygon, config)
        if len(chosen) >= 3:
            modes.append(np.sort(population[chosen]))
        active = np.r_[active[:first], active[last:]]
    return modes


def _fit_plane(xyz, ids, polygon, config, radius):
    if len(ids) < config["geometry"]["normal_min_points"]:
        return None
    points = xyz[ids]
    xy0 = polygon.mean(axis=0)
    design = np.column_stack((points[:, :2] - xy0, np.ones(len(points))))
    coefficients, _, rank, _ = np.linalg.lstsq(design, points[:, 2], rcond=None)
    if rank != 3 or np.linalg.norm(coefficients[:2]) > np.tan(
        np.deg2rad(config["boundary"]["profile_deck_slope_max_deg"])
    ):
        return None
    residual = abs(design @ coefficients - points[:, 2])
    p90 = float(np.quantile(residual, 0.9))
    if p90 > config["boundary"]["profile_max_residual_m"]:
        return None
    if len(np.unique(abs(signed_clearance(points[:, :2], polygon)).argmin(1))) < 2:
        return None
    distance, _ = cKDTree(points[:, :2]).query(polygon)
    if distance.max() > radius:
        return None
    z = (polygon - xy0) @ coefficients[:2] + coefficients[2]
    return z, distance, dict(origin_xy=xy0.tolist(), coefficients=coefficients.tolist(),
                             residual_p90_m=p90, support_count=len(ids))


def reference_heights(xyz, spatial, vessel_ids, polygon, neighbors, selected_z, strict, config):
    """Return an auditable reference or refuse to invent a height without Raw."""
    radius = config["roi"]["support_search_m"]
    available = spatial.query_indexes((*(polygon.min(0) - radius), *(polygon.max(0) + radius)))
    points = spatial.xyz[available]
    distances = signed_clearance(points[:, :2], polygon)
    near = (distances >= -radius).all(1)
    outside = distances.min(1) < 0
    for other in neighbors:
        near &= signed_clearance(points[:, :2], other).min(1) < 0
    vis_ids = vessel_ids[available[near]]
    outside_ids = vessel_ids[available[near & outside]]
    native_rows = strict.get("corner_heights", [])
    native_details = [dict(xy=xy, status=row.get("z_status"), source=row.get("z_source"),
                           z_m=row.get("z_m"), uncertainty_m=row.get("z_uncertainty_m"))
                      for xy, row in zip(strict.get("boundary_xy", []), native_rows)]
    native_z = [row["z_m"] for row in native_details if row["z_m"] is not None]
    tolerance = 2 * config["roi"]["opening_drop_m"]
    native_spread = float(np.ptp(native_z)) if len(native_z) >= 2 else None
    native_conflict = native_spread is not None and native_spread > tolerance

    # Source points from the existing rim estimator are usable only if still
    # present in this vessel and in the neighborhood of the selected XY.
    source_rows = [row for row in native_rows if row.get("z_status") in ("Z_MEASURED", "Z_ESTIMATED")
                   and row.get("z_source") in ("DIRECT_RIM_TOP", "LOCAL_RIM_PLANE", "SAME_SIDE_RIM_PLANE")]
    source_ids = np.asarray(sorted({i for row in source_rows for i in row.get("source_point_indexes", [])}),
                            dtype=np.int64)
    rim_ids = np.intersect1d(source_ids, vis_ids)
    rim_distance = abs(signed_clearance(xyz[rim_ids, :2], polygon)).min(1)
    rim_ids = rim_ids[rim_distance <= config["boundary"]["side_probe_m"]]
    rim_modes = _height_modes(xyz, rim_ids, polygon, config)
    structural_modes = _height_modes(xyz, outside_ids, polygon, config)
    summary = dict(native_z=native_details, native_z_spread_m=native_spread,
                   z_mode_conflict=native_conflict,
                   conflict_reasons=["NATIVE_HEIGHT_SPREAD"] if native_conflict else [],
                   rim_modes=[], structural_modes=[])

    def alternatives(modes, key):
        records = [dict(median_m=float(np.median(xyz[mode, 2])), area_samples=len(mode))
                   for mode in modes]
        summary[key] = records
        if records and any(r["area_samples"] >= max(3, records[0]["area_samples"] / 3)
                           and abs(r["median_m"] - records[0]["median_m"]) > tolerance
                           for r in records[1:]):
            summary["z_mode_conflict"] = True
            summary["conflict_reasons"].append(key.upper())
            return True
        return False

    rim_conflict = alternatives(rim_modes, "rim_modes")
    structural_conflict = alternatives(structural_modes, "structural_modes")
    # Rim evidence is preferred when independently coherent. An incompatible
    # legacy corner can never seed a reference plane.
    choice = None
    for modes, conflicted, source in (
        (rim_modes, native_conflict or rim_conflict, "RIM_PLANE_REVIEW_ESTIMATE"),
        (structural_modes, structural_conflict, "LOCAL_STRUCTURAL_REFERENCE"),
    ):
        if modes and not conflicted:
            model = _fit_plane(xyz, modes[0], polygon, config, radius)
            if model is not None:
                choice = (source, modes[0], *model)
                break

    if choice is None:
        visible = _height_modes(xyz, vis_ids, polygon, config)
        alternatives(visible, "visible_modes")
        mode = visible[0] if visible else np.empty(0, dtype=np.int64)
        if len(mode) < 3:
            summary["z_status"] = "NO_SUPPORTED_REFERENCE_HEIGHT"
            summary["diagnostic_codes"] = ["Z_MODE_CONFLICT"] if summary["z_mode_conflict"] else []
            return None, summary
        height_order = np.lexsort((mode, xyz[mode, 2]))
        anchor = int(mode[height_order[(len(mode) - 1) // 2]])
        value = float(xyz[anchor, 2])
        spread = float(np.max(abs(xyz[mode, 2] - value)))
        distance, _ = cKDTree(xyz[mode, :2]).query(polygon)
        choice = ("VISIBLE_RAW_REFERENCE_ONLY", mode, np.full(4, value), distance,
                  dict(anchor_raw_id=anchor, residual_p90_m=spread, support_count=len(mode)))

    source, ids, z, distance, model = choice
    summary.update(z_status="DISPLAY_REFERENCE_AVAILABLE", selected_model=model,
                   diagnostic_codes=["Z_MODE_CONFLICT"] if summary["z_mode_conflict"] else [])
    native_by_xy = {tuple(xy): row for xy, row in zip(strict.get("boundary_xy", []), native_rows)}
    rows = []
    z = z.copy()
    for i, xy in enumerate(polygon):
        own = native_by_xy.get(tuple(xy), {})
        original = selected_z[i]
        ids_here = ids
        role = source
        uncertainty = model["residual_p90_m"] + distance[i] * np.tan(
            np.deg2rad(config["boundary"]["profile_deck_slope_max_deg"])
        )
        if source == "RIM_PLANE_REVIEW_ESTIMATE" and np.isfinite(original) and (
            own.get("z_m") == original and abs(original - z[i]) <= tolerance
        ):
            current = np.intersect1d(own.get("source_point_indexes", []), rim_ids).astype(np.int64)
            if len(current):
                z[i] = original
                ids_here = current
                role = "DIRECT_SAME_GEOMETRY"
                uncertainty = max(uncertainty, own.get("z_uncertainty_m") or 0.0)
        rows.append(dict(xy=xy.tolist(), z_m=float(z[i]), z_role=role,
                         z_source=own.get("z_source") if role == "DIRECT_SAME_GEOMETRY" else source,
                         z_quality="DISPLAY_REFERENCE", uncertainty_m=float(uncertainty),
                         uncertainty_semantic="DISPLAY_GEOMETRY_HEURISTIC",
                         extrapolation_distance_m=float(distance[i]), raw_ids=ids_here.tolist()))
    summary["corners"] = rows
    return z, summary
