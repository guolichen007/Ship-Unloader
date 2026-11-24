"""Read the same immutable geometry selected by the operator review export."""

from dataclasses import dataclass
import hashlib

import numpy as np


GEOMETRY_CONTRACT = "ship_perception.selected_review_geometry.1"


@dataclass(frozen=True)
class ReviewGeometry:
    corners: np.ndarray
    source: str
    state: str


def selected_geometry_for_review(cell):
    """Apply the same adoption rule as review_layer_output.write_review_layers."""
    native = cell.get("geometry")
    if native is None:
        raise ValueError("REVIEW_GEOMETRY_UNAVAILABLE")
    layer = cell.get("review_geometry", {})
    adopted = layer.get("adopted_for_review", False)
    selected = layer if adopted else native
    try:
        boundary = np.asarray(selected["boundary_xy"], dtype=float)
        corners = np.array(selected["corners_xyz"], dtype=float)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("INVALID_SELECTED_REVIEW_GEOMETRY") from error
    if (boundary.shape != (4, 2) or corners.shape != (4, 3)
            or not np.isfinite(boundary).all() or np.isinf(corners[:, 2]).any()
            or not np.array_equal(corners[:, :2], boundary)):
        raise ValueError("INVALID_SELECTED_REVIEW_GEOMETRY")

    edges = np.roll(boundary, -1, axis=0) - boundary
    next_edges = np.roll(edges, -1, axis=0)
    turns = edges[:, 0] * next_edges[:, 1] - edges[:, 1] * next_edges[:, 0]
    tolerance = 64 * np.finfo(float).eps * np.max(np.sum(edges ** 2, axis=1))
    if not (np.all(turns > tolerance) or np.all(turns < -tolerance)):
        raise ValueError("SELECTED_REVIEW_GEOMETRY_NOT_CONVEX")
    corners.setflags(write=False)
    return ReviewGeometry(corners, "ADOPTED_REVIEW" if adopted else "NATIVE_RETAINED",
                          layer.get("state", "RETAINED_BASELINE"))


def polygon_sha256(polygon):
    """Digest the ordered float64 XY bytes shared by the wire and the crop."""
    return hashlib.sha256(np.asarray(polygon, dtype="<f8", order="C").tobytes()).hexdigest()
