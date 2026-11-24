"""Wire test. Requires actual rclpy and the shared, generated crane_msgs package."""

from multiprocessing import get_context
from queue import Empty
from time import monotonic

import numpy as np
import pytest


def _sample():
    xyz = (np.arange(300000, dtype=np.float32).reshape(-1, 3) - 50000) / 100
    corners = np.array([[0., 0., 2.], [4., 0., 2.], [4., 3., 2.], [0., 3., 2.]])
    return xyz, corners


def _serve_fixture(audit_dir, started, release, stopping, seen):
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.parameter import Parameter
    from ship_perception.integration.action_server import CabinActionNode
    from ship_perception.integration.recognize import Cabin, RecognitionFailure

    xyz, corners = _sample()

    def synthetic_recognition(goal, progress, audit):
        seen.put(goal.recognition_task_id)
        if goal.recognition_task_id == "large":
            progress("openings", 0, "Synthetic test fixture.")
            started.set()
            if not release.wait(15):
                raise RuntimeError("FIFO test did not release its first task")
            return [Cabin(corners, xyz)] * 19
        raise RecognitionFailure(5, "CABIN_CORNER_Z_UNAVAILABLE")

    rclpy.init(args=[])
    executor = SingleThreadedExecutor()
    server = None
    try:
        server = CabinActionNode(
            synthetic_recognition,
            parameter_overrides=[Parameter("audit_directory", value=audit_dir),
                                 Parameter("review_contract", value="READY_FOR_HUMAN_REVIEW")],
        )
        executor.add_node(server)
        while not stopping.is_set():
            executor.spin_once(timeout_sec=0.1)
    finally:
        executor.shutdown()
        if server is not None:
            server.close()
        rclpy.try_shutdown()


def test_real_ros_action_fifo_failure_and_large_xyz(tmp_path):
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("crane_msgs.action")
    pytest.importorskip("sensor_msgs_py.point_cloud2")
    from action_msgs.msg import GoalStatus
    from crane_msgs.action import RecognizeCabins
    from rclpy.action import ActionClient
    from rclpy.executors import SingleThreadedExecutor
    from sensor_msgs_py.point_cloud2 import read_points_numpy
    from ship_perception.integration.action_server import ACTION_NAME, pointcloud2
    from std_msgs.msg import Header

    context = get_context("spawn")
    started, release, stopping = context.Event(), context.Event(), context.Event()
    seen = context.Queue()
    server = context.Process(target=_serve_fixture, args=(str(tmp_path), started, release, stopping, seen))
    server.start()

    xyz, corners = _sample()
    rclpy.init(args=[])
    executor = SingleThreadedExecutor()
    client_node = None
    try:
        client_node = rclpy.create_node("cabin_test_client")
        executor.add_node(client_node)
        client = ActionClient(client_node, RecognizeCabins, ACTION_NAME)

        def finish(future):
            executor.spin_until_future_complete(future, timeout_sec=40)
            assert future.done()
            assert future.exception() is None
            return future.result()

        assert client.wait_for_server(timeout_sec=10)
        header = Header(frame_id="test_map")
        header.stamp.sec = 56
        header.stamp.nanosec = 123
        feedback = []

        def send(task):
            return finish(client.send_goal_async(
                RecognizeCabins.Goal(
                    recognition_task_id=task, scan_task_id="scan", map_id="same_map",
                    map_header=header, map_pcd_path="/data/same.pcd", ship_name="ship",
                ),
                feedback_callback=lambda message: feedback.append(
                    (bytes(message.goal_id.uuid), message.feedback.stage)
                ),
            ))

        first = send("large")
        assert first.accepted
        first_result = first.get_result_async()
        deadline = monotonic() + 10
        while not started.is_set() and monotonic() < deadline:
            executor.spin_once(timeout_sec=0.1)
        assert started.is_set()
        second = send("missing_z")
        assert second.accepted
        assert not send("large").accepted
        result2 = second.get_result_async()
        deadline = monotonic() + 3
        second_id = bytes(second.goal_id.uuid)
        while (second_id, "queued") not in feedback and monotonic() < deadline:
            executor.spin_once(timeout_sec=0.1)
        assert (second_id, "queued") in feedback
        assert seen.get(timeout=5) == "large"
        with pytest.raises(Empty):
            seen.get_nowait()
        release.set()
        first_reply, second_reply = finish(first_result), finish(result2)
        assert seen.get(timeout=5) == "missing_z"
        assert first_reply.status == GoalStatus.STATUS_SUCCEEDED
        result = first_reply.result
        assert result.success and result.cabin_count == len(result.cabins) == 19
        assert "REVIEW_REQUIRED READY_FOR_HUMAN_REVIEW" in result.message
        assert result.recognition_task_id == "large" and result.header == header
        for index, cabin in enumerate(result.cabins, 1):
            assert cabin.cabin_id == index
            assert [(p.x, p.y, p.z) for p in cabin.corners] == [tuple(values) for values in corners]
            cloud = cabin.material_cloud
            assert cloud.header == header
            assert cloud.width == 100000 and cloud.height == 1
            assert cloud.point_step == 12 and cloud.row_step == len(cloud.data) == 1200000
            np.testing.assert_array_equal(read_points_numpy(cloud), xyz)
        assert second_reply.status == GoalStatus.STATUS_ABORTED
        failure = second_reply.result
        assert not failure.success and failure.error_code == 5 and not failure.cabins
        assert failure.cabin_count == 0 and failure.header == header
        assert (failure.recognition_task_id, failure.scan_task_id, failure.map_id) == (
            "missing_z", "scan", "same_map",
        )
        assert len(list(tmp_path.glob("*.json"))) == 2

        empty = pointcloud2(header, np.empty((0, 3)))
        assert (empty.width, empty.height, empty.point_step, empty.row_step) == (0, 1, 12, 0)
        assert [(f.name, f.offset, f.datatype, f.count) for f in empty.fields] == [
            ("x", 0, 7, 1), ("y", 4, 7, 1), ("z", 8, 7, 1),
        ]
        assert not empty.data and empty.is_dense and not empty.is_bigendian
        with pytest.raises(ValueError):
            pointcloud2(header, np.array([[0., 0., 1e60]]))
        with pytest.raises(ValueError, match="XYZ_PRECISION_LOSS"):
            pointcloud2(header, np.array([[1000000.03, 0., 0.]]))
    finally:
        release.set()
        stopping.set()
        executor.shutdown()
        if client_node is not None:
            client_node.destroy_node()
        rclpy.try_shutdown()
        server.join(timeout=10)
        if server.is_alive():
            server.terminate()
            server.join(timeout=5)
        seen.close()
    assert server.exitcode == 0
