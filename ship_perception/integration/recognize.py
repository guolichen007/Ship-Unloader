"""Adapt the frozen full review pipeline to a fixed-PCD cabin handoff."""

from dataclasses import dataclass, replace
from pathlib import Path
import stat

import numpy as np

from ship_perception.io.pcd_source import read_pcd
from ship_perception.perception.berth import load_berth_reference
from ship_perception.perception.pipeline_v2 import run_perception
from ship_perception.r1_static.run import resolve_config

from .material import MaterialProfile, segment_material


class RecognitionFailure(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Cabin:
    corners: np.ndarray
    material_xyz: np.ndarray


def _signature(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _load_current(goal, root, max_pcd_bytes, max_points, audit):
    requested = Path(goal.map_pcd_path)
    if not requested.is_absolute() or requested.suffix.lower() != ".pcd":
        raise RecognitionFailure(1, "MAP_PATH_MUST_BE_ABSOLUTE_PCD")
    try:
        path = requested.resolve(strict=True)
        if root not in path.parents:
            raise RecognitionFailure(1, "MAP_PATH_OUTSIDE_CONFIGURED_ROOT")
        if path.suffix.lower() != ".pcd" or not stat.S_ISREG(path.stat().st_mode):
            raise RecognitionFailure(1, "MAP_PATH_MUST_BE_REGULAR_PCD")
        before = _signature(path)
        if not 0 < before[2] <= max_pcd_bytes:
            raise RecognitionFailure(2, "MAP_FILE_SIZE_OUTSIDE_LIMIT")
        frame = read_pcd(path, frame_id=goal.map_header.frame_id, max_points=max_points)
        if requested.resolve(strict=True) != path or _signature(path) != before:
            raise RecognitionFailure(2, "MAP_FILE_CHANGED_DURING_READ")
    except RecognitionFailure:
        raise
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, OverflowError) as error:
        raise RecognitionFailure(2, "MAP_PCD_UNREADABLE ({})".format(type(error).__name__)) from error
    audit.update(input_wire_sha256=frame.provenance["wire_sha256"],
                 input_semantic_sha256=frame.sha256, input_bytes=before[2],
                 finite_point_count=len(frame.xyz), source_point_count=frame.source_point_count)
    stamp = goal.map_header.stamp
    return replace(frame, stamp_sec=stamp.sec, stamp_nanosec=stamp.nanosec, copy_arrays=False)


def physical_corners(xyz, bow, outward, angle_deg):
    """Keep matched XYZ, ordering by physical bow/stern and waterside/quayside."""
    xy = xyz[:, :2]
    local = xy - xy.mean(axis=0)
    head = np.argsort(local @ bow, kind="stable")[2:]
    stern = np.argsort(local @ bow, kind="stable")[:2]
    waterside = local @ outward
    head = head[np.argsort(-waterside[head], kind="stable")]
    stern = stern[np.argsort(-waterside[stern], kind="stable")]
    order = np.array([head[0], stern[0], stern[1], head[1]])
    if not (np.all(np.diff(order) % 4 == 1) or np.all(np.diff(order) % 4 == 3)):
        raise ValueError("CORNER_ORDER_AMBIGUOUS")
    ordered = xyz[order]
    edges = np.roll(ordered[:, :2], -1, axis=0) - ordered[:, :2]
    lengths = np.linalg.norm(edges, axis=1)
    axes = np.array([-bow, -outward, bow, outward])
    if np.any(lengths <= 0) or np.any(
        np.einsum("ij,ij->i", edges, axes) < lengths * np.cos(np.deg2rad(angle_deg))
    ):
        raise ValueError("OPENING_AXES_DO_NOT_MATCH_BOW_AND_QUAY")
    return ordered


class CabinRecognizer:
    def __init__(self, map_root, berth_reference, bow_direction, profile=MaterialProfile(),
                 material_validation_id="", max_pcd_bytes=1024 ** 3,
                 save_material_indexes=False):
        self.map_root = Path(map_root).resolve(strict=True)
        if not self.map_root.is_dir() or max_pcd_bytes <= 0:
            raise ValueError("INVALID_MAP_ROOT_OR_FILE_LIMIT")
        self.max_pcd_bytes = max_pcd_bytes
        self.config, self.config_sha = resolve_config()
        self.berth_path = Path(berth_reference)
        self.bow = np.array(bow_direction, dtype=float)
        if self.bow.shape != (2,) or not np.isfinite(self.bow).all() or not self.bow.any():
            raise ValueError("INVALID_BOW_DIRECTION")
        self.bow /= np.max(np.abs(self.bow))
        self.bow /= np.hypot(*self.bow)
        self.profile = profile
        self.material_validation_id = material_validation_id.strip()
        self.save_material_indexes = save_material_indexes

    def __call__(self, goal, progress, audit):
        header = goal.map_header
        ids = (goal.recognition_task_id, goal.scan_task_id, goal.map_id, goal.ship_name)
        if (not all(value.strip() for value in ids) or not header.frame_id.strip()
                or not 0 <= header.stamp.nanosec < 10 ** 9):
            raise RecognitionFailure(1, "INVALID_TASK_IDS_SHIP_NAME_OR_MAP_HEADER")
        reference_supplied = bool(goal.has_reference or goal.reference_pcd_path
                                  or goal.reference_frame_id or goal.reference_cabin_count
                                  or goal.reference_cabins)
        reference_message = "History reference unused; current PCD only." if reference_supplied else "No history reference."
        audit["history_reference"] = "IGNORED" if reference_supplied else "ABSENT"
        audit["physical_config_sha256"] = self.config_sha
        audit["material_profile"] = vars(self.profile)
        audit["material_validation_id"] = self.material_validation_id
        progress("loading", 0, reference_message)
        frame = _load_current(goal, self.map_root, self.max_pcd_bytes,
                              self.config["geometry"]["max_input_points"], audit)
        try:
            reference = load_berth_reference(self.berth_path, header.frame_id)
            if not reference.get("enabled"):
                raise ValueError("BERTH_REFERENCE_DISABLED")
            outward = np.asarray(reference["normal"])
            tangent = np.asarray(reference["tangent"])
            angle = self.config["boundary"]["merge_angle_deg"]
            alignment = float(self.bow @ tangent)
            if abs(alignment) < np.cos(np.deg2rad(angle)):
                raise ValueError("BOW_DIRECTION_NOT_ALIGNED_WITH_BERTH")
            bow = tangent * np.sign(alignment)
        except (OSError, ValueError, TypeError, KeyError) as error:
            audit["berth_error"] = str(error) if isinstance(error, ValueError) else type(error).__name__
            raise RecognitionFailure(3, "SURVEYED_BERTH_AND_BOW_UNAVAILABLE") from error
        audit["berth_reference_sha256"] = reference["reference_sha256"]
        audit["bow_map_xy"] = bow.tolist()
        audit["outward_map_xy"] = outward.tolist()

        progress("openings", 0, "Running full automatic cabin recognition.")
        payload = run_perception(frame, berth_reference=reference, mode="review-first",
                                 opening_topology_v2=True, local_rim_review=True)
        geometry = payload["geometry_only"]
        selection = payload["berth_selection"]
        health = payload["pipeline_health"]
        vessel_id = selection["active_vessel_id"]
        audit.update(runtime_source_sha256=payload["runtime_source_sha256"],
                     producer_git_sha=payload["producer_git_sha"],
                     recognition_config_sha256=payload["config_hash"],
                     vessel_id=vessel_id, selection_status=selection["status"],
                     precision_state=health["precision_state"],
                     recognition_failures=[row["stage"] for row in health["isolated_failures"]])
        if vessel_id is None:
            raise RecognitionFailure(3, "TARGET_VESSEL_UNRESOLVED")
        cells = [cell for cell in geometry["selected_opening_cells"] if cell["vessel_id"] == vessel_id]
        if not cells:
            raise RecognitionFailure(4, "NO_CABIN_OPENINGS")

        progress("materials", len(cells), "Segmenting current vessel returns by cabin.")
        return self._handoff(frame, payload, cells, bow, outward, angle, audit)

    def _handoff(self, frame, payload, cells, bow, outward, angle, audit):
        rows = audit["cabins"] = []
        recorded_indexes = audit.setdefault("_material_indexes", {}) if self.save_material_indexes else None
        strict_by_id = {
            hatch["opening_identity"]: hatch
            for hatch in payload["geometry_only"].get("hatches", [])
        }
        polygons, geometry_rows = [], []
        for cell in cells:
            row = dict(cell_id=cell["cell_id"], identity_state=cell["identity_state"],
                       geometry_state=cell["strict_rectangle_state"])
            rows.append(row)
            if cell["geometry"] is None:
                continue
            corners = np.asarray(cell["geometry"]["corners_xyz"], dtype=float)
            boundary = np.asarray(cell["geometry"]["boundary_xy"], dtype=float)
            if (corners.shape != (4, 3) or boundary.shape != (4, 2)
                    or not np.isfinite(boundary).all()
                    or not np.array_equal(corners[:, :2], boundary)):
                row["geometry_error"] = "INVALID_NATIVE_GEOMETRY"
                continue
            try:
                corners = physical_corners(corners, bow, outward, angle)
            except ValueError as error:
                row["geometry_error"] = str(error)
                # Keep this native polygon as an exclusion region (even when its
                # physical labelling is ambiguous); ambiguity blocks ROS output.
                polygons.append(boundary)
                geometry_rows.append((row, None))
                continue
            row["corner_z_valid"] = np.isfinite(corners[:, 2]).tolist()
            row["boundary_map_xy"] = corners[:, :2].tolist()
            strict = strict_by_id.get(cell.get("primary_region_id"))
            if strict:
                heights_by_xy = {
                    tuple(xy): height["z_status"]
                    for xy, height in zip(strict["boundary_xy"], strict["corner_heights"])
                }
                row["corner_z_status"] = [heights_by_xy[tuple(xy)] for xy in corners[:, :2]]
            polygons.append(corners[:, :2])
            geometry_rows.append((row, corners))
        vessel_indexes = payload["_ownership_indexes"][audit["vessel_id"]]
        segments = segment_material(frame.xyz, vessel_indexes, polygons, self.config, self.profile)
        handoff = []
        for index, ((row, corners), segment) in enumerate(zip(geometry_rows, segments), 1):
            row["material"] = segment.audit
            if recorded_indexes is not None:
                key = "cell_{}".format(index)
                row["material_index_key"] = key
                recorded_indexes[key + "_candidate"] = segment.candidate_indexes
                recorded_indexes[key + "_output"] = segment.output_indexes
            if corners is not None and segment.audit["status"] == "CARGO_SURFACE_CANDIDATE":
                handoff.append((corners, segment.output_indexes, row))

        health = payload["pipeline_health"]
        if health["precision_state"] != "COMPLETED" or any(
            row["stage"] != "UNSELECTED_VESSEL_RAW_IR" for row in health["isolated_failures"]
        ):
            raise RecognitionFailure(4, "RECOGNITION_INCOMPLETE")
        if any(row["geometry_state"] != "FEASIBLE" or row.get("geometry_error") for row in rows):
            raise RecognitionFailure(4, "CABIN_GEOMETRY_UNRESOLVED")
        if any(not all(row.get("corner_z_valid", [False])) for row in rows):
            raise RecognitionFailure(5, "CABIN_CORNER_Z_UNAVAILABLE")
        if len(handoff) != len(cells):
            raise RecognitionFailure(6, "CABIN_MATERIAL_UNRESOLVED")
        if not self.material_validation_id:
            raise RecognitionFailure(6, "MATERIAL_SITE_VALIDATION_REQUIRED")

        # A larger projection is closer to the bow; beam position breaks ties.
        handoff.sort(key=lambda entry: (-float(entry[0][:, :2].mean(0) @ bow),
                                       -float(entry[0][:, :2].mean(0) @ outward)))
        cabins = []
        for cabin_id, (corners, indexes, row) in enumerate(handoff, 1):
            row["cabin_id"] = cabin_id
            cabins.append(Cabin(corners, frame.xyz[indexes]))
        return cabins
