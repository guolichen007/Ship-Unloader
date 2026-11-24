from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ship_perception.integration import recognize
from ship_perception.integration.material import MaterialProfile, segment_material
from ship_perception.integration.recognize import CabinRecognizer, RecognitionFailure, physical_corners
from ship_perception.r1_static.run import resolve_config


POLYGON = np.array([[0., 0.], [8., 0.], [8., 6.], [0., 6.]])


def cargo():
    x, y = np.meshgrid(np.arange(0.04, 8, 0.08), np.arange(0.04, 6, 0.08))
    z = 4.5 - 0.18 * (x - 4) ** 2 - 0.12 * (y - 3) ** 2
    return np.column_stack((x.ravel(), y.ravel(), z.ravel()))


@pytest.mark.parametrize("angle", [0, 90, 180, 270, 37])
@pytest.mark.parametrize("mirrored", [False, True])
def test_physical_corners_follow_bow_and_quay(angle, mirrored):
    a = np.deg2rad(angle)
    rotation = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    transform = rotation @ np.diag([1., -1. if mirrored else 1.])
    xyz = np.column_stack((POLYGON @ transform.T + [5000, -3000], [10, 20, 30, 40]))
    bow = -transform[:, 0]
    outward = -transform[:, 1]
    for ordering in (xyz, np.roll(xyz[::-1], 2, axis=0)):
        np.testing.assert_array_equal(physical_corners(ordering, bow, outward, 10), xyz)
    with pytest.raises(ValueError):
        physical_corners(xyz, (bow + outward) / np.sqrt(2), outward, 10)


def test_material_is_original_current_vessel_surface_excluding_walls_and_overlap():
    points = cargo()
    other_owned = points + [8, 0, -9]
    wall = np.array([[x, y, z] for x in (.02, 7.98)
                     for y in np.linspace(0.02, 5.98, 81)
                     for z in np.linspace(-2, 3, 20)])
    foreign = points + [0, 0, 15]
    xyz = np.vstack((points, other_owned, wall, foreign))
    config, _ = resolve_config()
    profile = MaterialProfile(voxel_m=0.16)
    segments = list(segment_material(
        xyz, np.arange(len(xyz) - len(foreign)),
        [POLYGON, POLYGON + [7.5, 0]], config, profile,
    ))
    assert all(segment.audit["status"] == "CARGO_SURFACE_CANDIDATE" for segment in segments)
    first, second = segments
    assert first.audit["rim_excluded_count"] > 0
    assert first.audit["overlap_excluded_count"] > 0
    assert all(0 <= i < len(points) for i in first.output_indexes)
    assert all(len(points) <= i < 2 * len(points) for i in second.output_indexes)
    assert not np.intersect1d(first.output_indexes, second.output_indexes).size
    assert xyz[first.output_indexes, 2].max() > 4
    assert xyz[second.output_indexes, 2].max() < 0
    assert 0 < len(first.output_indexes) < len(first.candidate_indexes)


def test_material_evidence_distinguishes_planar_floor_occlusion_and_mixed_layers():
    points = cargo()
    config, _ = resolve_config()
    profile = MaterialProfile()

    def check(xyz, expected):
        result, = segment_material(xyz, np.arange(len(xyz)), [POLYGON], config, profile)
        assert result.audit["status"] == expected
        assert not len(result.output_indexes)

    floor = points.copy()
    floor[:, 2] = -5
    check(floor, "PLANAR_SURFACE_MATERIAL_UNRESOLVED")
    check(points[points[:, 0] < 2], "SURFACE_COVERAGE_INSUFFICIENT")
    check(points + [10, 0, 0], "SURFACE_UNOBSERVED")
    check(np.vstack((points, points - [0, 0, 12])), "MULTIPLE_SURFACES_MATERIAL_UNRESOLVED")


def write_pcd(path, points):
    header = ("VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\n"
              "WIDTH {}\nHEIGHT 1\nPOINTS {}\nDATA binary\n").format(len(points), len(points))
    path.write_bytes(header.encode("ascii") + points.astype("<f4").tobytes())


def test_fixed_pcd_adapter_keeps_native_xy_z_and_explains_failure(tmp_path, monkeypatch):
    points = cargo()
    path = tmp_path / "fixed.pcd"
    write_pcd(path, points)
    berth = tmp_path / "berth.json"
    berth.write_text('{"enabled":true,"frame_id":"map","quay_line":[[0,10],[8,10]],'
                     '"quay_normal_direction":[0,-1]}')
    goal = SimpleNamespace(recognition_task_id="r1", scan_task_id="s1", map_id="m1", ship_name="ship",
                           map_pcd_path=str(path), has_reference=True, reference_pcd_path="/missing",
                           reference_frame_id="old_map", reference_cabin_count=2, reference_cabins=[],
                           map_header=SimpleNamespace(frame_id="map", stamp=SimpleNamespace(sec=23, nanosec=456)))
    corners = np.column_stack((POLYGON, [2., 2.1, 2.2, 2.3])).tolist()

    def pipeline(frame, **options):
        np.testing.assert_array_equal(frame.xyz, points.astype("<f4"))
        assert frame.stamp == "23.000000456"
        assert options["mode"] == "review-first" and options["local_rim_review"]
        return {
            "_ownership_indexes": {"v1": np.arange(len(points))},
            "berth_selection": {"active_vessel_id": "v1", "status": "ACTIVE_BERTH_VESSEL"},
            "pipeline_health": {"precision_state": "COMPLETED", "isolated_failures": []},
            "runtime_source_sha256": "runtime", "producer_git_sha": "git", "config_hash": "config",
            "geometry_only": {"selected_opening_cells": [
                {"vessel_id": "v1", "cell_id": "cell", "strict_rectangle_state": "FEASIBLE",
                 "identity_state": "SUPPORTED",
                 "geometry": {"corners_xyz": corners, "boundary_xy": POLYGON.tolist()},
                 "review_geometry": {"adopted_for_review": True, "corners_xyz": []}},
            ]},
        }

    monkeypatch.setattr(recognize, "run_perception", pipeline)
    run = CabinRecognizer(tmp_path, berth, [-1., 0.], material_validation_id="synthetic fixture",
                          save_material_indexes=True)
    stages, audit = [], {}
    cabin, = run(goal, lambda stage, *_: stages.append(stage), audit)
    assert stages == ["loading", "openings", "materials"]
    assert audit["history_reference"] == "IGNORED"
    assert len(audit["input_wire_sha256"]) == 64
    assert audit["cabins"][0]["cabin_id"] == 1
    np.testing.assert_array_equal(cabin.corners, corners)
    assert len(cabin.material_xyz) > 0
    np.testing.assert_array_equal(
        cabin.material_xyz, points.astype("<f4")[audit["_material_indexes"]["cell_1_output"]]
    )

    run.material_validation_id = ""
    with pytest.raises(RecognitionFailure, match="SITE_VALIDATION"):
        run(goal, lambda *_: None, {})
    corners[0][2] = None
    audit = {}
    with pytest.raises(RecognitionFailure, match="CORNER_Z") as failure:
        run(goal, lambda *_: None, audit)
    assert failure.value.code == 5
    assert audit["cabins"][0]["corner_z_valid"] == [False, True, True, True]
    assert audit["cabins"][0]["material"]["output_count"] > 0

    goal.map_pcd_path = str(Path(tmp_path.name) / path.name)
    with pytest.raises(RecognitionFailure, match="ABSOLUTE_PCD"):
        run(goal, lambda *_: None, {})

    goal.map_pcd_path = str(path)
    subroot = tmp_path / "maps"
    subroot.mkdir()
    outside = CabinRecognizer(subroot, berth, [-1., 0.])
    with pytest.raises(RecognitionFailure, match="OUTSIDE_CONFIGURED_ROOT") as failure:
        outside(goal, lambda *_: None, {})
    assert failure.value.code == 1

    real_read = recognize.read_pcd

    def concurrent_write(*args, **options):
        frame = real_read(*args, **options)
        with path.open("ab") as stream:
            stream.write(b"modified")
        return frame

    monkeypatch.setattr(recognize, "read_pcd", concurrent_write)
    with pytest.raises(RecognitionFailure, match="CHANGED_DURING_READ"):
        run(goal, lambda *_: None, {})
