"""ROS 2 transport for the CraneBackend cabin recognition contract."""

from array import array
from collections import deque
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from time import monotonic
from uuid import uuid4

from ship_perception.tools.cli_environment import configure_numerical_environment

configure_numerical_environment()

import numpy as np
import rclpy
from crane_msgs.action import RecognizeCabins
from crane_msgs.msg import CabinOpening, CabinReference
from geometry_msgs.msg import Point
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2, PointField

from .material import MaterialProfile
from .recognize import CabinRecognizer, RecognitionFailure


ACTION_NAME = "/ship_recognition/recognize_cabins"


def validate_message_contract():
    """Fail startup on interface drift in the installed shared crane_msgs package."""
    expected = (
        (RecognizeCabins.Goal, dict(
            recognition_task_id="string", scan_task_id="string", map_id="string",
            map_header="std_msgs/Header", map_pcd_path="string", ship_name="string",
            has_reference="boolean", reference_pcd_path="string", reference_frame_id="string",
            reference_cabin_count="uint32", reference_cabins="sequence<crane_msgs/CabinReference>",
        )),
        (RecognizeCabins.Result, dict(
            success="boolean", error_code="uint16", message="string", recognition_task_id="string",
            scan_task_id="string", map_id="string", header="std_msgs/Header", cabin_count="uint32",
            cabins="sequence<crane_msgs/CabinOpening>",
        )),
        (RecognizeCabins.Feedback, dict(
            stage="string", progress_valid="boolean", progress="float", detected_cabin_count="uint32",
            elapsed_seconds="double", message="string",
        )),
        (CabinOpening, dict(cabin_id="uint32", corners="geometry_msgs/Point[4]",
                            material_cloud="sensor_msgs/PointCloud2")),
        (CabinReference, dict(cabin_id="uint32", corners="geometry_msgs/Point[4]")),
    )
    aliases = {"bool": "boolean", "float32": "float", "float64": "double"}
    for message_type, fields in expected:
        actual = {
            name: aliases.get(kind, kind.replace("/msg/", "/"))
            for name, kind in message_type.get_fields_and_field_types().items()
        }
        if list(actual.items()) != list(fields.items()):
            raise RuntimeError("CRANE_MSGS_CONTRACT_MISMATCH: {}".format(message_type.__name__))


def pointcloud2(header, xyz):
    with np.errstate(over="ignore", invalid="ignore"):
        points = np.asarray(xyz, dtype="<f4", order="C")
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("MATERIAL_XYZ_MUST_BE_FINITE_FLOAT32")
    if points.nbytes > 0xFFFFFFFF:
        raise ValueError("POINTCLOUD2_ROW_TOO_LARGE")
    return PointCloud2(
        header=header, height=1, width=len(points),
        fields=[PointField(name=name, offset=offset, datatype=PointField.FLOAT32, count=1)
                for offset, name in zip((0, 4, 8), "xyz")],
        is_bigendian=False, point_step=12, row_step=points.nbytes,
        data=array("B", points.tobytes()), is_dense=True,
    )


def _result(goal, code, message, cabins=()):
    return RecognizeCabins.Result(
        success=code == 0, error_code=code, message=message,
        recognition_task_id=goal.recognition_task_id, scan_task_id=goal.scan_task_id, map_id=goal.map_id,
        header=goal.map_header, cabin_count=len(cabins), cabins=list(cabins),
    )


@dataclass
class _Job:
    handle: object
    accepted_at: float
    feedback: tuple = ("queued", 0, "Waiting for earlier recognition tasks.")
    next_feedback: float = 0.0
    completed: object = None
    finishing: bool = False

    def report(self, stage, count, message):
        self.feedback = (stage, count, message)


class CabinActionNode(Node):
    """Use one worker; the single-threaded ROS executor owns goal state."""

    def __init__(self, recognizer=None, *, parameter_overrides=None):
        super().__init__("ship_cabin_recognition", parameter_overrides=parameter_overrides)
        validate_message_contract()

        def param(name, default):
            return self.declare_parameter(name, default).value

        self.audit_dir = Path(param("audit_directory", ""))
        if not self.audit_dir.is_absolute():
            raise ValueError("AUDIT_DIRECTORY_MUST_BE_ABSOLUTE")
        self.audit_dir.mkdir(parents=True, exist_ok=True)
        self.max_pending = param("max_pending_goals", 32)
        if self.max_pending < 1:
            raise ValueError("MAX_PENDING_GOALS_MUST_BE_POSITIVE")

        if recognizer is None:
            map_root = param("map_root", "")
            berth = param("berth_reference", "")
            if not Path(map_root).is_absolute() or not Path(berth).is_absolute():
                raise ValueError("MAP_ROOT_AND_BERTH_REFERENCE_MUST_BE_ABSOLUTE")
            recognizer = CabinRecognizer(
                map_root, berth, param("bow_direction", [0.0, 0.0]),
                MaterialProfile(param("rim_margin_m", 0.30), param("material_voxel_m", 0.05),
                                param("min_interior_coverage", 0.55)),
                param("material_validation_id", ""), param("max_pcd_bytes", 1024 ** 3),
                param("save_material_indexes", False),
            )
        self.recognizer = recognizer
        self.jobs = deque()
        self.active = None
        self.live_ids = set()
        self.recent_ids = {}
        self.action = ActionServer(
            self, RecognizeCabins, ACTION_NAME, execute_callback=self._finish_goal,
            goal_callback=self._admit, handle_accepted_callback=self._enqueue,
            cancel_callback=lambda handle: CancelResponse.REJECT, result_timeout=60,
        )
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cabin-recognition")
        self.timer = self.create_timer(0.1, self._tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def _admit(self, goal):
        key = goal.recognition_task_id
        if len(self.jobs) + (self.active is not None) >= self.max_pending:
            self.get_logger().warning("RECOGNITION_QUEUE_FULL")
            return GoalResponse.REJECT
        if key and (key in self.live_ids or key in self.recent_ids):
            self.get_logger().warning("DUPLICATE_RECOGNITION_TASK_ID")
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _enqueue(self, handle):
        key = handle.request.recognition_task_id
        if key:
            self.live_ids.add(key)
        self.jobs.append(_Job(handle, monotonic()))

    def _tick(self):
        now = monotonic()
        if self.active is None and self.jobs:
            self.active = self.jobs.popleft()
            self.active.report("loading", 0, "Starting fixed PCD recognition.")
            self.active.completed = self.worker.submit(self._process, self.active)
        if self.active and self.active.completed.done():
            # Defer Action execute until a result exists. Feedback is valid for
            # an accepted handle and the worker never calls into the executor.
            if not self.active.finishing:
                self.active.finishing = True
                self.active.handle.execute()
            return
        if self.active:
            self._feedback(self.active, now)
        for job in self.jobs:
            self._feedback(job, now)

    def _feedback(self, job, now):
        if now < job.next_feedback:
            return
        stage, count, message = job.feedback
        job.handle.publish_feedback(RecognizeCabins.Feedback(
            stage=stage, progress_valid=False, progress=0.0, detected_cabin_count=count,
            elapsed_seconds=now - job.accepted_at, message=message,
        ))
        job.next_feedback = now + 1

    def _finish_goal(self, handle):
        job = self.active
        try:
            result = job.completed.result()
        except Exception as error:
            self.get_logger().error("RECOGNITION_WORKER_FAILED: {}".format(type(error).__name__))
            result = _result(handle.request, 255, "RECOGNITION_WORKER_FAILED")
        key = handle.request.recognition_task_id
        if key:
            self.live_ids.remove(key)
            self.recent_ids[key] = None
            if len(self.recent_ids) > 4096:
                del self.recent_ids[next(iter(self.recent_ids))]
        self.active = None
        if result.success:
            handle.succeed()
        else:
            handle.abort()
        return result

    def _process(self, job):
        goal = job.handle.request
        audit_id = uuid4().hex
        audit = dict(
            recognition_task_id=goal.recognition_task_id, scan_task_id=goal.scan_task_id,
            map_id=goal.map_id, frame_id=goal.map_header.frame_id,
            stamp=[goal.map_header.stamp.sec, goal.map_header.stamp.nanosec],
        )
        code, message, cabins = 0, "Cabin and material review results ready.", []
        try:
            recognized = self.recognizer(goal, job.report, audit)
            job.report("packaging", len(recognized), "Encoding cabin corners and material XYZ.")
            cabins = [
                CabinOpening(cabin_id=index, corners=[Point(x=float(x), y=float(y), z=float(z))
                                                     for x, y, z in cabin.corners],
                             material_cloud=pointcloud2(goal.map_header, cabin.material_xyz))
                for index, cabin in enumerate(recognized, 1)
            ]
        except RecognitionFailure as error:
            code, message = error.code, str(error)
        except Exception as error:
            code, message = 255, "INTEGRATION_EXCEPTION ({})".format(type(error).__name__)
        if audit.get("history_reference") == "IGNORED":
            message += " History reference unused; current PCD only."
        audit.update(error_code=code, message=message, cabin_count=len(cabins),
                     elapsed_seconds=monotonic() - job.accepted_at)
        temporary = self.audit_dir / (audit_id + ".tmp")
        index_temp = self.audit_dir / (audit_id + ".npz.tmp")
        try:
            indexes = audit.pop("_material_indexes", {})
            if indexes:
                index_archive = self.audit_dir / (audit_id + ".npz")
                with index_temp.open("xb") as stream:
                    np.savez_compressed(stream, **indexes)
                    stream.flush()
                    os.fsync(stream.fileno())
                index_temp.replace(index_archive)
                audit["material_index_archive"] = index_archive.name
                audit["material_index_space"] = "FINITE_FRAME_ROW_ZERO_BASED"
            with temporary.open("x", encoding="utf-8") as stream:
                json.dump(audit, stream, allow_nan=False, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(self.audit_dir / (audit_id + ".json"))
        except (OSError, ValueError) as error:
            self.get_logger().error("RECOGNITION_AUDIT_FAILED: {}".format(type(error).__name__))
            return _result(goal, 255, message + " AUDIT_WRITE_FAILED.")
        finally:
            for scratch in (index_temp, temporary):
                try:
                    scratch.unlink(missing_ok=True)
                except OSError:
                    self.get_logger().warning("RECOGNITION_TEMP_CLEANUP_FAILED")
        return _result(goal, code, message + " audit_id=" + audit_id, cabins if code == 0 else ())

    def close(self):
        self.timer.cancel()
        self.worker.shutdown(wait=True)
        self.action.destroy()
        self.destroy_node()


def main():
    rclpy.init()
    executor = SingleThreadedExecutor()
    node = None
    try:
        node = CabinActionNode()
        executor.add_node(node)
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        if node is not None:
            node.close()
        rclpy.try_shutdown()
