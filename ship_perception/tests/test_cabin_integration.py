from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ship_perception.integration import recognize
from ship_perception.integration.material import MaterialProfile, segment_material
from ship_perception.integration.recognize import CabinRecognizer, RecognitionFailure, physical_corners
from ship_perception.integration.review_geometry import polygon_sha256, selected_geometry_for_review
from ship_perception.integration.review_height import reference_heights
from ship_perception.perception.measurement import RawSpatialIndex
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


def test_material_is_invariant_for_all_eight_legal_outline_orders():
    rng = np.random.default_rng(184)
    points = cargo()
    points = points[rng.random(len(points)) > .1]
    points[:, :2] += rng.uniform(-.012, .012, (len(points), 2))
    ids = np.arange(len(points))
    config, _ = resolve_config()
    profile = MaterialProfile(voxel_m=.16)
    expected, = segment_material(points, ids, [POLYGON], config, profile, review=True)
    wire_hashes = set()
    for winding in (POLYGON, POLYGON[::-1]):
        for start in range(4):
            wire = np.roll(winding, start, axis=0)
            result, = segment_material(points, ids, [wire], config, profile, review=True)
            np.testing.assert_array_equal(result.candidate_indexes, expected.candidate_indexes)
            np.testing.assert_array_equal(result.output_indexes, expected.output_indexes)
            assert result.audit["polygon_sha256"] == polygon_sha256(wire)
            wire_hashes.add(result.audit["polygon_sha256"])
            assert result.audit == {**expected.audit, "polygon_sha256": polygon_sha256(wire)}
    assert len(wire_hashes) == 8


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

    for xyz, state in ((floor, "INTERIOR_SURFACE_CANDIDATE"),
                       (np.vstack((points, points - [0, 0, 12])), "INTERIOR_SURFACE_CANDIDATE"),
                       (points[50::600], "INTERIOR_ROI_UNVERIFIED"),
                       (points + [10, 0, 0], "NO_VISIBLE_RETURNS")):
        result, = segment_material(xyz, np.arange(len(xyz)), [POLYGON], config, profile, review=True)
        assert result.audit["surface_state"] == state
        assert not result.audit["material_certified"]
        assert bool(len(result.output_indexes)) == (state != "NO_VISIBLE_RETURNS")


def test_review_polygon_hard_rejects_crossed_adopted_geometry():
    native = dict(boundary_xy=POLYGON.tolist(), corners_xyz=np.c_[POLYGON, np.zeros(4)].tolist())
    crossed = POLYGON[[0, 2, 1, 3]]
    layer = dict(adopted_for_review=True, boundary_xy=crossed.tolist(),
                 corners_xyz=[[x, y, None] for x, y in crossed])
    with pytest.raises(ValueError, match="NOT_CONVEX"):
        selected_geometry_for_review(dict(geometry=native, review_geometry=layer))


@pytest.mark.parametrize("shift,state", [
    (0, "DUPLICATE_CABIN_OUTLINE"),
    (2, "AMBIGUOUS_CABIN_OVERLAP"),
    (8, "NO_POSITIVE_AREA_OVERLAP"),
    (8 - 1e-13, "NO_POSITIVE_AREA_OVERLAP"),
    (7, "LIMITED_OVERLAP_EXCLUDED"),
])
def test_review_handoff_guards_same_vessel_overlap(tmp_path, shift, state):
    x, y = np.meshgrid(np.arange(-2., 18., .2), np.arange(-2., 8., .2))
    points = np.c_[x.ravel(), y.ravel(), np.full(x.size, -5.)]
    cells = []
    for identity, outline in zip(("c0", "c1"), (POLYGON, POLYGON + [shift, 0])):
        cells.append(dict(vessel_id="v1", cell_id=identity, identity_state="SUPPORTED",
                          strict_rectangle_state="FEASIBLE", adjacent_separator_family_ids=["sep"],
                          geometry=dict(boundary_xy=outline.tolist(),
                                        corners_xyz=[[x, y, None] for x, y in outline])))
    payload = {"_ownership_indexes": {"v1": np.arange(len(points))},
               "geometry_only": {"selected_opening_cells": cells},
               "pipeline_health": {"isolated_failures": []}}
    run = CabinRecognizer(tmp_path, tmp_path / "berth", [-1., 0.], save_material_indexes=True)
    audit = {"vessel_id": "v1"}
    args = (SimpleNamespace(xyz=points), payload, cells, np.array([-1., 0.]),
            np.array([0., -1.]), 5., audit)
    if shift <= 2:
        with pytest.raises(RecognitionFailure, match=state + r" \[c0 / c1\]") as error:
            run._handoff(*args)
        assert error.value.code == 9
        assert all("material" not in row for row in audit["cabins"])
    else:
        assert len(run._handoff(*args)) == 2
        first, second = audit["_material_indexes"]["cell_1_output"], audit["_material_indexes"]["cell_2_output"]
        assert not np.intersect1d(first, second).size
    relation, = audit["same_vessel_geometry_relations"]
    assert relation["state"] == state
    assert relation["shared_separator_family_ids"] == ["sep"]


@pytest.mark.parametrize("point,expected", [
    ((-1., 2., -5.), "NO_VISIBLE_RETURNS"),
    ((.1, 2., -5.), "ALL_RETURNS_IN_RIM_GUARD"),
    ((7.5, 2., -5.), "ALL_INTERIOR_RETURNS_SHARED"),
])
def test_empty_candidate_explains_exclusions(point, expected):
    config, _ = resolve_config()
    first, _ = segment_material(np.array([point]), np.array([0]), [POLYGON, POLYGON + [7., 0.]],
                                config, MaterialProfile(), review=True)
    assert first.audit["surface_state"] == expected
    assert first.audit["empty_hold_state"] == "EMPTY_HOLD_UNDETERMINED"
    assert not first.output_indexes.size


def test_legacy_outlier_cannot_seed_a_flat_display_height():
    x, y = np.meshgrid(np.arange(-2., 10., 0.2), np.arange(-2., 8., 0.2))
    xyz = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, -9.5)))
    config, _ = resolve_config()
    strict = dict(boundary_xy=POLYGON.tolist(), corner_heights=[
        dict(z_m=value, z_status="Z_MEASURED", z_source="DIRECT_RIM_TOP", source_point_indexes=[i])
        for i, value in enumerate([None, 0.3411, -9.3197, -9.8156])
    ])
    ids = np.arange(len(xyz))
    height, audit = reference_heights(xyz, RawSpatialIndex(xyz), ids, POLYGON, [],
                                      np.array([np.nan, 0.3411, -9.3197, -9.8156]), strict, config)
    assert audit["z_mode_conflict"] and audit["native_z_spread_m"] == pytest.approx(10.1567)
    assert "NATIVE_HEIGHT_SPREAD" in audit["conflict_reasons"]
    np.testing.assert_allclose(height, -9.5)
    assert all(c["z_role"] == "LOCAL_STRUCTURAL_REFERENCE" and c["raw_ids"]
               for c in audit["corners"])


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
    selected = POLYGON + [0.75, 0.]
    adopted = {
        "adopted_for_review": True, "boundary_xy": selected.tolist(),
        "corners_xyz": [[x, y, None] for x, y in selected],
    }

    def pipeline(frame, **options):
        np.testing.assert_array_equal(frame.xyz, points.astype("<f4"))
        assert frame.stamp == "23.000000456"
        assert options["mode"] == "review-first" and options["local_rim_review"]
        return {
            "input": {"frame_id": "map"},
            "_ownership_indexes": {"v1": np.arange(len(points))},
            "berth_selection": {"active_vessel_id": "v1", "status": "ACTIVE_BERTH_VESSEL"},
            "pipeline_health": {"precision_state": "COMPLETED", "isolated_failures": []},
            "runtime_source_sha256": "runtime", "producer_git_sha": "git", "config_hash": "config",
            "geometry_only": {"selected_opening_cells": [
                {"vessel_id": "v1", "cell_id": "cell", "strict_rectangle_state": "INFEASIBLE",
                 "identity_state": "SUPPORTED",
                 "geometry": {"corners_xyz": corners, "boundary_xy": POLYGON.tolist()},
                 "review_geometry": adopted},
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
    np.testing.assert_array_equal(cabin.corners[:, :2], selected)
    assert np.isfinite(cabin.corners).all()
    assert all(point[2] is None for point in adopted["corners_xyz"])
    assert audit["control_eligible"] is False
    assert audit["review_state"] == "READY_FOR_HUMAN_REVIEW"
    assert audit["cabins"][0]["height"]["corners"][0]["z_quality"] == "DISPLAY_REFERENCE"
    assert audit["cabins"][0]["material"]["polygon_sha256"] == audit["cabins"][0]["polygon_sha256"]
    assert len(cabin.material_xyz) > 0
    np.testing.assert_array_equal(
        cabin.material_xyz, points.astype("<f4")[audit["_material_indexes"]["cell_1_output"]]
    )

    run.material_validation_id = ""
    assert len(run(goal, lambda *_: None, {})) == 1
    adopted["boundary_xy"] = (POLYGON + 40).tolist()
    adopted["corners_xyz"] = [[x, y, None] for x, y in adopted["boundary_xy"]]
    audit = {}
    with pytest.raises(RecognitionFailure, match="REFERENCE_HEIGHT_UNOBSERVED") as failure:
        run(goal, lambda *_: None, audit)
    assert failure.value.code == 5
    assert audit["cabins"][0]["height"]["z_status"] == "NO_SUPPORTED_REFERENCE_HEIGHT"
    assert audit["cabins"][0]["material"]["surface_state"] == "NO_VISIBLE_RETURNS"

    original = pipeline
    def shared_ownership(frame, **options):
        payload = original(frame, **options)
        payload["_ownership_indexes"]["v2"] = np.arange(len(points))
        return payload

    adopted["boundary_xy"] = selected.tolist()
    adopted["corners_xyz"] = [[x, y, None] for x, y in selected]
    monkeypatch.setattr(recognize, "run_perception", shared_ownership)
    with pytest.raises(RecognitionFailure, match="CROSS_VESSEL_RAW_OWNERSHIP"):
        run(goal, lambda *_: None, {})
    monkeypatch.setattr(recognize, "run_perception", pipeline)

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
