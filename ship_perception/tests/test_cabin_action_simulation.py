"""Portable simulated backend. The separate Humble test verifies DDS transport."""

import importlib.util
import json
import sys
from time import monotonic, sleep
from types import ModuleType, SimpleNamespace

import numpy as np

from ship_perception.integration.recognize import Cabin, RecognitionFailure


class Message(SimpleNamespace):
    FLOAT32 = 7


class SimulatedNode:
    def __init__(self, name, *, parameter_overrides):
        self.parameters = parameter_overrides

    def declare_parameter(self, key, default):
        return SimpleNamespace(value=self.parameters.get(key, default))

    def create_timer(self, interval, tick, *, clock):
        return SimpleNamespace(cancel=lambda: None)

    def get_logger(self):
        return SimpleNamespace(warning=lambda message: None, error=lambda message: None)

    def destroy_node(self):
        pass


class SimulatedReviewConsumer:
    def __init__(self, active):
        self.active = active
        self.current = None
        self.history = []
        self.control_eligible = False

    def receive(self, result, audit):
        identity = (result.recognition_task_id, result.scan_task_id, result.map_id)
        if (result.success and identity == self.active
                and audit["wire_success"] and audit["control_eligible"] is False
                and identity == (audit["recognition_task_id"], audit["scan_task_id"], audit["map_id"])):
            self.current = identity

    def confirm_cmd202(self, identity):
        if self.current == self.active == identity:
            self.history.append(self.current)
            self.current = None


def load_simulated_node(monkeypatch):
    action = SimpleNamespace(Goal=Message, Result=Message, Feedback=Message)
    symbols = {
        "rclpy": {},
        "rclpy.action": dict(ActionServer=lambda *args, **kwargs: SimpleNamespace(destroy=lambda: None),
                             GoalResponse=SimpleNamespace(ACCEPT=True, REJECT=False),
                             CancelResponse=SimpleNamespace(REJECT=False)),
        "rclpy.clock": dict(Clock=lambda **kwargs: None, ClockType=SimpleNamespace(STEADY_TIME=1)),
        "rclpy.executors": dict(ExternalShutdownException=Exception, SingleThreadedExecutor=object),
        "rclpy.node": dict(Node=SimulatedNode),
        "crane_msgs.action": dict(RecognizeCabins=action),
        "crane_msgs.msg": dict(CabinOpening=Message, CabinReference=Message),
        "geometry_msgs.msg": dict(Point=Message),
        "sensor_msgs.msg": dict(PointCloud2=Message, PointField=Message),
    }
    for name, values in symbols.items():
        module = ModuleType(name)
        vars(module).update(values)
        monkeypatch.setitem(sys.modules, name, module)
    qualified = "ship_perception.integration._simulated_action_server"
    path = importlib.util.find_spec("ship_perception.integration.action_server").origin
    spec = importlib.util.spec_from_file_location(qualified, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, qualified, module)
    spec.loader.exec_module(module)
    # Generated ROS field introspection is separately exercised by the Humble test.
    monkeypatch.setattr(module, "validate_message_contract", lambda: None)
    return module.CabinActionNode


def test_simulated_backend_fifo_22mb_xyz_and_explicit_abort(monkeypatch, tmp_path):
    node_type = load_simulated_node(monkeypatch)
    xyz = np.arange(300000, dtype=np.float32).reshape(-1, 3) / 1000
    corners = np.array([[0., 0., 1.], [4., 0., 2.], [4., 2., 3.], [0., 2., 4.]])
    started, received = [], []

    def identify(goal, progress, audit):
        started.append(goal.recognition_task_id)
        if goal.recognition_task_id == "missing-z":
            raise RecognitionFailure(5, "CABIN_CORNER_Z_UNAVAILABLE")
        progress("materials", 19, "Synthetic surface.")
        return [Cabin(corners, xyz)] * 19

    server = node_type(identify, parameter_overrides={"audit_directory": str(tmp_path),
                                                      "review_contract": "READY_FOR_HUMAN_REVIEW"})

    class Handle:
        def __init__(self, task):
            self.request = Message(recognition_task_id=task, scan_task_id="scan", map_id="same-pcd",
                                   ship_name="fixture",
                                   map_header=Message(frame_id="map", stamp=Message(sec=1, nanosec=2)))
            self.aborted = False

        def execute(self):
            received.append((self, server._finish_goal(self)))

        def publish_feedback(self, feedback):
            assert feedback.progress_valid is False

        def succeed(self):
            assert not self.aborted

        def abort(self):
            self.aborted = True

    try:
        first, second = Handle("load"), Handle("missing-z")
        assert server._admit(first.request)
        server._enqueue(first)
        assert not server._admit(first.request)
        assert server._admit(second.request)
        server._enqueue(second)
        deadline = monotonic() + 5
        while len(received) < 2 and monotonic() < deadline:
            server._tick()
            sleep(0.005)

        assert started == ["load", "missing-z"]
        assert len(received) == 2
        (_, success), (failed, failure) = received
        assert success.success and success.cabin_count == len(success.cabins) == 19
        assert success.header == first.request.map_header
        assert sum(len(c.material_cloud.data) for c in success.cabins) == 22_800_000
        for index, cabin in enumerate(success.cabins, 1):
            assert cabin.cabin_id == index
            assert [(p.x, p.y, p.z) for p in cabin.corners] == [tuple(values) for values in corners]
            cloud = cabin.material_cloud
            assert (cloud.header, cloud.width, cloud.height, cloud.point_step, cloud.row_step) == (
                success.header, 100000, 1, 12, 1200000,
            )
            assert [(f.name, f.offset, f.datatype, f.count) for f in cloud.fields] == [
                ("x", 0, 7, 1), ("y", 4, 7, 1), ("z", 8, 7, 1),
            ]
            np.testing.assert_array_equal(np.frombuffer(cloud.data, dtype="<f4").reshape(-1, 3), xyz)
        assert failed.aborted and not failure.success and failure.error_code == 5
        assert failure.cabin_count == 0 and failure.cabins == []
        assert (failure.recognition_task_id, failure.scan_task_id, failure.map_id) == (
            "missing-z", "scan", "same-pcd",
        )
        assert len(list(tmp_path.glob("*.json"))) == 2
        assert "REVIEW_REQUIRED READY_FOR_HUMAN_REVIEW" in success.message
        audit_id = success.message.split("audit_id=")[1]
        audit = json.loads((tmp_path / (audit_id + ".json")).read_text(encoding="utf-8"))
        assert audit["audit_id"] == audit_id
        assert (audit["recognition_task_id"], audit["scan_task_id"], audit["map_id"]) == (
            success.recognition_task_id, success.scan_task_id, success.map_id,
        )
        # Simulate a verified Backend's explicit confirmation flow and stale-result guard.
        active = ("load", "scan", "same-pcd")
        backend = SimulatedReviewConsumer(active)
        backend.receive(success, {**audit, "map_id": "wrong-map"})
        assert backend.current is None
        backend.receive(success, audit)
        assert backend.current == active and not backend.control_eligible and not backend.history
        backend.confirm_cmd202(("stale", *active[1:]))
        assert not backend.history
        backend.confirm_cmd202(active)
        assert backend.history == [active] and not backend.control_eligible
        backend.active = ("selected-again", *active[1:])
        backend.receive(success, audit)
        assert backend.current is None and backend.history == [active]

        server.review_contract = ""
        unconfirmed = Handle("unconfirmed")
        server._enqueue(unconfirmed)
        deadline = monotonic() + 5
        while len(received) < 3 and monotonic() < deadline:
            server._tick()
            sleep(0.005)
        handle, blocked = received[-1]
        assert handle is unconfirmed and handle.aborted and blocked.error_code == 7
    finally:
        server.close()
