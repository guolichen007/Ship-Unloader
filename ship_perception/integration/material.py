"""Segment original returns in a known opening, without material labels at runtime."""

from dataclasses import dataclass

import numpy as np

from ship_perception.perception.interior_rim_search import interior_partition, metric_bins
from ship_perception.perception.measurement import RawSpatialIndex
from ship_perception.perception.opening_interior_support import signed_clearance
from ship_perception.perception.recovery_normals import row_digest
from .review_geometry import polygon_sha256


@dataclass(frozen=True)
class MaterialProfile:
    rim_margin_m: float = 0.30
    voxel_m: float = 0.05
    min_interior_coverage: float = 0.55

    def __post_init__(self):
        values = (self.rim_margin_m, self.voxel_m, self.min_interior_coverage)
        if not np.isfinite(values).all() or min(values) <= 0 or self.min_interior_coverage > 1:
            raise ValueError("INVALID_MATERIAL_PROFILE")


@dataclass(frozen=True)
class MaterialSegment:
    candidate_indexes: np.ndarray
    output_indexes: np.ndarray
    audit: dict


def _canonical_computation_outline(outline):
    """Choose one existing vertex and edge independently of the wire ordering."""
    start = int(np.lexsort((outline[:, 1], outline[:, 0]))[0])
    ordered = np.roll(outline, -start, axis=0)
    # Start along the longer incident side. Coordinates break equal-length ties.
    def edge_key(point):
        edge = point - ordered[0]
        return float(edge @ edge), float(point[0]), float(point[1])

    if edge_key(ordered[3]) > edge_key(ordered[1]):
        ordered = ordered[[0, 3, 2, 1]]
    return ordered


def _layered_columns(points, config):
    """Find separated height layers with independent Raw support in the same XY cells."""
    step = config["geometry"]["coarse_voxel_m"]
    cells = metric_bins(points[:, :2], step)
    order = np.lexsort((points[:, 2], cells[:, 1], cells[:, 0]))
    ordered = cells[order]
    boundaries = np.flatnonzero(np.any(ordered[1:] != ordered[:-1], axis=1)) + 1
    height_gaps = np.diff(points[order, 2])
    gaps = np.flatnonzero(height_gaps > max(step, config["roi"]["opening_drop_m"])) + 1
    column = np.searchsorted(boundaries, gaps, side="right")
    starts = np.r_[0, boundaries]
    ends = np.r_[boundaries, len(points)]
    minimum = config["boundary"]["profile_min_points"]
    supported = (gaps - starts[column] >= minimum) & (ends[column] - gaps >= minimum)
    return len(np.unique(column[supported]))


def _surface_evidence(points, trusted, polygon, config, profile):
    """Assess the surface by occupied area and reject planar or layered impostors."""
    if not trusted.any():
        return "SURFACE_UNOBSERVED", {}
    cfg = config["geometry"]
    step = cfg["coarse_voxel_m"]
    # Opening-local XY yields equal area votes regardless of acquisition density.
    cells = metric_bins(points[trusted, :2], step)
    keys, first = np.unique(cells, axis=0, return_index=True)
    centers = (keys + 0.5) * step
    inner_centers = signed_clearance(centers, polygon).min(1) >= profile.rim_margin_m
    lower = (polygon.min(0) + profile.rim_margin_m) / step - 0.5
    upper = (polygon.max(0) - profile.rim_margin_m) / step - 0.5
    inner_shape = np.maximum(1, np.floor(upper) - np.ceil(lower) + 1)
    interior_area_cells = int(np.prod(inner_shape))
    coverage = min(1.0, int(inner_centers.sum()) / interior_area_cells)
    samples = points[trusted][first][inner_centers]
    audit = dict(interior_coverage=coverage, occupied_inner_cells=len(samples))
    if coverage < profile.min_interior_coverage or len(samples) < config["roi"]["min_opening_cells"]:
        return "SURFACE_COVERAGE_INSUFFICIENT", audit
    centered = samples - np.median(samples, axis=0)
    design = np.column_stack((centered[:, :2], np.ones(len(centered))))
    fit, _, _, _ = np.linalg.lstsq(design, centered[:, 2], rcond=None)
    residual = abs(centered[:, 2] - design @ fit) / np.hypot(1, np.linalg.norm(fit[:2]))
    relief = float(np.quantile(residual, 0.9))
    audit["surface_plane_residual_p90_m"] = relief
    if relief <= 2 * cfg["plane_inlier_m"]:
        return "PLANAR_SURFACE_MATERIAL_UNRESOLVED", audit
    return "CARGO_SURFACE_CANDIDATE", audit


def segment_material(xyz, vessel_indexes, polygons, config, profile, *, review=False):
    """Return evidence per opening in input order. Indexes address finite-frame rows."""
    vessel_indexes = np.unique(vessel_indexes)
    if not len(vessel_indexes) or vessel_indexes[0] < 0 or vessel_indexes[-1] >= len(xyz):
        raise ValueError("INVALID_VESSEL_OWNERSHIP")
    spatial = RawSpatialIndex(xyz[vessel_indexes])
    ownership = np.zeros(len(vessel_indexes), dtype=np.uint32)
    regions = []
    for wire_polygon in polygons:
        polygon = _canonical_computation_outline(wire_polygon)
        indexes = spatial.query_indexes((*polygon.min(0), *polygon.max(0)))
        clearance = signed_clearance(spatial.xyz[indexes, :2], polygon).min(1)
        inside = indexes[clearance >= 0]
        guarded = indexes[clearance >= profile.rim_margin_m]
        ownership[inside] += 1
        regions.append((wire_polygon, polygon, inside, guarded))

    for wire_polygon, polygon, inside, guarded in regions:
        ids = vessel_indexes[guarded[ownership[guarded] == 1]]
        audit = dict(
            vessel_points=len(vessel_indexes),
            polygon_sha256=polygon_sha256(wire_polygon),
            computation_polygon_sha256=polygon_sha256(polygon),
            crop_count=len(inside),
            rim_excluded_count=len(inside) - len(guarded),
            overlap_excluded_count=len(guarded) - len(ids),
            unique_interior_count=len(ids),
            interior_index_sha256=row_digest(ids),
        )
        candidate = output = ids[:0]
        status = "SURFACE_UNOBSERVED"
        if len(ids):
            # Rotate computations to the opening; retain the original XYZ for output.
            first_edge = polygon[1] - polygon[0]
            first_edge /= np.linalg.norm(first_edge)
            axes = np.array([first_edge, [-first_edge[1], first_edge[0]]])
            local_polygon = (polygon - polygon[0]) @ axes.T
            points = xyz[ids].astype(float)
            points[:, :2] = (points[:, :2] - polygon[0]) @ axes.T
            layered = _layered_columns(points, config)
            audit["layered_columns"] = layered
            trusted, support = interior_partition(
                points, np.ones(len(ids), dtype=bool), ids, local_polygon, config
            )
            candidate = ids[trusted]
            audit["connected_cells"] = support.get("connected_cells", 0)
            status, evidence = _surface_evidence(points, trusted, local_polygon, config, profile)
            audit.update(evidence)
            if layered >= config["roi"]["min_opening_cells"]:
                status = "MULTIPLE_SURFACES_MATERIAL_UNRESOLVED"
            if status == "CARGO_SURFACE_CANDIDATE" and (~trusted).any():
                other_points = points[~trusted]
                other_ids = ids[~trusted]
                alternate, alternate_support = interior_partition(
                    other_points, np.ones(len(other_ids), dtype=bool), other_ids,
                    local_polygon, config,
                )
                audit["alternate_connected_cells"] = alternate_support.get("connected_cells", 0)
                if alternate.any():
                    status = "MULTIPLE_SURFACES_MATERIAL_UNRESOLVED"
            if status == "CARGO_SURFACE_CANDIDATE":
                voxels = metric_bins(points[trusted] - points[trusted].min(0), profile.voxel_m)
                _, first = np.unique(voxels, axis=0, return_index=True)
                output = np.sort(candidate[first])
        export_state = "MATERIAL_SURFACE_CANDIDATE" if len(output) else "NO_VISIBLE_RETURNS"
        if review and len(inside) and not len(ids):
            export_state = "ALL_RETURNS_IN_RIM_GUARD" if not len(guarded) else "ALL_INTERIOR_RETURNS_SHARED"
        if review and not len(output) and len(ids):
            export_state = "INTERIOR_SURFACE_CANDIDATE" if len(candidate) else "INTERIOR_ROI_UNVERIFIED"
            if not len(candidate):
                candidate = ids
            voxels = metric_bins(xyz[candidate] - xyz[candidate].min(0), profile.voxel_m)
            _, first = np.unique(voxels, axis=0, return_index=True)
            output = np.sort(candidate[first])
        audit.update(
            status=status,
            surface_state=export_state,
            material_certified=False,
            empty_hold_state="EMPTY_HOLD_UNDETERMINED" if not len(output) else None,
            candidate_count=len(candidate),
            outside_connected_surface_count=len(ids) - len(candidate),
            output_count=len(output),
            candidate_index_sha256=row_digest(candidate),
            output_index_sha256=row_digest(output),
        )
        yield MaterialSegment(candidate, output, audit)
