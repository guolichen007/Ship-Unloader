"""Adapt the frozen full review pipeline to a fixed-PCD cabin handoff."""

from dataclasses import dataclass, replace
import hashlib
from itertools import combinations
import json
from pathlib import Path
import stat
from time import perf_counter

import numpy as np

from ship_perception.io.pcd_source import read_pcd
from ship_perception.perception.berth import load_berth_reference
from ship_perception.perception.pipeline_v2 import run_perception
from ship_perception.perception.measurement import RawSpatialIndex
from ship_perception.perception.opening_interior_support import signed_clearance
from ship_perception.perception.runtime_metrics import peak_rss_bytes
from ship_perception.r1_static.run import resolve_config

from .material import MaterialProfile, segment_material
from .review_geometry import (
    GEOMETRY_CONTRACT, MAX_ALLOWED_SAME_VESSEL_OVERLAP_FRACTION, overlap_fraction_of_smaller,
    polygon_sha256, selected_geometry_for_review,
)
from .review_height import reference_heights


class RecognitionFailure(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Cabin:
    corners: np.ndarray
    material_xyz: np.ndarray


def _positive_overlap(first, second):
    for polygon in (first, second):
        edges = np.roll(polygon, -1, axis=0) - polygon
        axes = np.column_stack((-edges[:, 1], edges[:, 0]))
        a = (first - first[0]) @ axes.T
        b = (second - first[0]) @ axes.T
        if np.any(np.minimum(a.max(0), b.max(0)) <= np.maximum(a.min(0), b.min(0))):
            return False
    return True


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
        started = perf_counter()
        try:
            frame = _load_current(goal, self.map_root, self.max_pcd_bytes,
                                  self.config["geometry"]["max_input_points"], audit)
        finally:
            audit["pcd_load_seconds"] = perf_counter() - started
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
        audit["berth_reference_provenance"] = reference.get("provenance")
        audit["bow_map_xy"] = bow.tolist()
        audit["outward_map_xy"] = outward.tolist()

        progress("openings", 0, "Running full automatic cabin recognition.")
        started = perf_counter()
        payload = run_perception(frame, berth_reference=reference, mode="review-first",
                                 opening_topology_v2=True, local_rim_review=True)
        audit["pipeline_seconds"] = perf_counter() - started
        if payload["input"]["frame_id"] != frame.frame_id:
            raise RecognitionFailure(3, "PIPELINE_FRAME_MISMATCH")
        geometry = payload["geometry_only"]
        selection = payload["berth_selection"]
        health = payload["pipeline_health"]
        vessel_id = selection["active_vessel_id"]
        audit.update(runtime_source_sha256=payload["runtime_source_sha256"],
                     producer_git_sha=payload["producer_git_sha"],
                     recognition_config_sha256=payload["config_hash"],
                     vessel_id=vessel_id, selection_status=selection["status"],
                     vessel_selection_measurements=selection.get("measurements", []),
                     precision_state=health["precision_state"],
                     recognition_failures=health["isolated_failures"])
        if vessel_id is None:
            raise RecognitionFailure(3, "TARGET_VESSEL_UNRESOLVED")
        cells = [cell for cell in geometry["selected_opening_cells"] if cell["vessel_id"] == vessel_id]
        if not cells:
            raise RecognitionFailure(4, "NO_CABIN_OPENINGS")

        progress("materials", len(cells), "Segmenting current vessel returns by cabin.")
        try:
            return self._handoff(frame, payload, cells, bow, outward, angle, audit)
        finally:
            audit["process_peak_rss_bytes"] = peak_rss_bytes()

    def _handoff(self, frame, payload, cells, bow, outward, angle, audit):
        rows = audit["cabins"] = []
        recorded_indexes = audit.setdefault("_material_indexes", {}) if self.save_material_indexes else None
        audit.update(geometry_contract=GEOMETRY_CONTRACT, steel_certified=False,
                     material_certified=False, control_eligible=False, human_review="PENDING")
        config_snapshot = dict(geometry_contract=GEOMETRY_CONTRACT, z_contract="raw_display_reference.1",
                               material_profile=vars(self.profile), physical_config_sha256=self.config_sha,
                               berth_reference_sha256=audit.get("berth_reference_sha256"),
                               bow=bow.tolist(), outward=outward.tolist(),
                               physical_order_tolerance_deg=angle,
                               same_vessel_overlap_fraction_limit=MAX_ALLOWED_SAME_VESSEL_OVERLAP_FRACTION)
        audit["handoff_config_sha256"] = hashlib.sha256(
            json.dumps(config_snapshot, sort_keys=True).encode("utf-8")).hexdigest()
        strict_by_id = {
            hatch["opening_identity"]: hatch
            for hatch in payload["geometry_only"].get("hatches", [])
        }
        polygons, selected_rows = [], []
        seen = set()
        for cell in cells:
            row = dict(cell_id=cell["cell_id"], identity_state=cell["identity_state"],
                       geometry_state=cell["strict_rectangle_state"], control_eligible=False,
                       steel_certified=False,
                       separator_family_ids=cell.get("adjacent_separator_family_ids", []))
            rows.append(row)
            try:
                if cell["cell_id"] in seen or cell["vessel_id"] != audit["vessel_id"]:
                    raise ValueError("INVALID_CABIN_OWNERSHIP_OR_IDENTITY")
                seen.add(cell["cell_id"])
                selection = selected_geometry_for_review(cell)
                row.update(geometry_source=selection.source, review_state=selection.state,
                           selected_geometry_xy=selection.corners[:, :2].tolist())
                corners = physical_corners(selection.corners, bow, outward, angle)
            except ValueError as error:
                row["geometry_error"] = str(error)
                continue
            polygon = corners[:, :2]
            row.update(boundary_map_xy=polygon.tolist(), polygon_sha256=polygon_sha256(polygon),
                       source_corner_z=[float(z) if np.isfinite(z) else None for z in corners[:, 2]])
            polygons.append(polygon)
            selected_rows.append((row, corners, strict_by_id.get(cell.get("primary_region_id"), {})))

        health = payload["pipeline_health"]
        if any(
            row["stage"] not in ("UNSELECTED_VESSEL_RAW_IR", "CONSTRAINED_REVIEW_RECTANGLE")
            and row.get("code") != "PRECISION_DEFERRED_FOR_REVIEW_OUTPUT"
            for row in health["isolated_failures"]
        ):
            raise RecognitionFailure(4, "RECOGNITION_INCOMPLETE")
        if not polygons or any(row.get("geometry_error") for row in rows):
            raise RecognitionFailure(4, "CABIN_GEOMETRY_UNRESOLVED")

        audit["same_vessel_geometry_relations"] = []
        conflicts = []
        for (first_row, first, _), (second_row, second, _) in combinations(selected_rows, 2):
            first_xy, second_xy = first[:, :2], second[:, :2]
            fraction = overlap_fraction_of_smaller(first_xy, second_xy)
            if np.array_equal(first_xy, second_xy):
                state = "DUPLICATE_CABIN_OUTLINE"
            elif fraction >= MAX_ALLOWED_SAME_VESSEL_OVERLAP_FRACTION:
                state = "AMBIGUOUS_CABIN_OVERLAP"
            else:
                state = "LIMITED_OVERLAP_EXCLUDED" if fraction else "NO_POSITIVE_AREA_OVERLAP"
            pair = [first_row["cell_id"], second_row["cell_id"]]
            audit["same_vessel_geometry_relations"].append(dict(
                cell_ids=pair, state=state, fraction_of_smaller=fraction,
                shared_separator_family_ids=sorted(
                    set(first_row["separator_family_ids"]).intersection(second_row["separator_family_ids"])),
            ))
            if state in ("DUPLICATE_CABIN_OUTLINE", "AMBIGUOUS_CABIN_OVERLAP"):
                conflicts.append("{} [{} / {}]".format(state, *pair))
        if conflicts:
            raise RecognitionFailure(9, "; ".join(conflicts))

        owned = payload["_ownership_indexes"]
        vessel = audit["vessel_id"]
        vessel_indexes = np.unique(owned.get(vessel, []))
        if (not len(vessel_indexes) or vessel_indexes.dtype.kind not in "iu"
                or vessel_indexes[0] < 0 or vessel_indexes[-1] >= len(frame.xyz)):
            raise RecognitionFailure(3, "INVALID_TARGET_VESSEL_OWNERSHIP")
        for foreign_id, indexes in owned.items():
            if foreign_id == vessel:
                continue
            shared_ids = np.intersect1d(vessel_indexes, indexes)
            if not len(shared_ids):
                continue
            shared = frame.xyz[shared_ids.astype(np.intp), :2]
            if any((signed_clearance(shared, polygon).min(1) >= 0).any() for polygon in polygons):
                raise RecognitionFailure(3, "CROSS_VESSEL_RAW_OWNERSHIP")
        for other in payload["geometry_only"]["selected_opening_cells"]:
            if other["vessel_id"] != vessel and other.get("geometry") is not None:
                try:
                    foreign = selected_geometry_for_review(other).corners[:, :2]
                except ValueError as error:
                    raise RecognitionFailure(3, "INVALID_FOREIGN_VESSEL_GEOMETRY") from error
                if any(_positive_overlap(polygon, foreign) for polygon in polygons):
                    raise RecognitionFailure(3, "CROSS_VESSEL_OPENING_OVERLAP")

        started = perf_counter()
        spatial = RawSpatialIndex(frame.xyz[vessel_indexes])
        for index, (row, corners, strict) in enumerate(selected_rows):
            z, evidence = reference_heights(frame.xyz, spatial, vessel_indexes, polygons[index],
                                            polygons[:index] + polygons[index + 1:],
                                            corners[:, 2], strict, self.config)
            row["height"] = evidence
            row["height"]["selected_xy_binding_sha256"] = row["polygon_sha256"]
            if z is not None:
                corners[:, 2] = z
        audit["reference_height_seconds"] = perf_counter() - started

        started = perf_counter()
        segments = segment_material(frame.xyz, vessel_indexes, polygons, self.config, self.profile, review=True)
        handoff = []
        for index, ((row, corners, _), segment) in enumerate(zip(selected_rows, segments), 1):
            row["material"] = segment.audit
            if recorded_indexes is not None:
                key = "cell_{}".format(index)
                row["material_index_key"] = key
                recorded_indexes[key + "_candidate"] = segment.candidate_indexes
                recorded_indexes[key + "_output"] = segment.output_indexes
            handoff.append((corners, segment.output_indexes, row))
        audit["material_seconds"] = perf_counter() - started
        if any(row["height"]["z_status"] != "DISPLAY_REFERENCE_AVAILABLE"
               or not np.isfinite(corners).all() for corners, _, row in handoff):
            raise RecognitionFailure(5, "CABIN_REFERENCE_HEIGHT_UNOBSERVED")

        handoff.sort(key=lambda entry: (-float(entry[0][:, :2].mean(0) @ bow),
                                       -float(entry[0][:, :2].mean(0) @ outward)))
        cabins = []
        for cabin_id, (corners, indexes, row) in enumerate(handoff, 1):
            row["cabin_id"] = cabin_id
            row["ordered_corners_xyz"] = corners.tolist()
            cabins.append(Cabin(corners, frame.xyz[indexes]))
        audit.update(review_state="READY_FOR_HUMAN_REVIEW",
                     z_estimated_count=sum(
                         corner["z_role"] != "DIRECT_SAME_GEOMETRY" or corner["z_source"] != "DIRECT_RIM_TOP"
                         for row in rows for corner in row["height"]["corners"]),
                     material_unverified_count=len(rows))
        return cabins
