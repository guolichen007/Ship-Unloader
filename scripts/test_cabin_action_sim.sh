#!/usr/bin/env bash
# Generate a test-only crane_msgs overlay and exercise real ROS 2 Humble transport.
set -eo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source /opt/ros/humble/setup.bash
python3 -c 'from jsonschema import Draft202012Validator; import numpy, scipy, pytest'
work=$(mktemp -d "${TMPDIR:-/tmp}/ship-cabin-ros.XXXXXXXX")
server_pid=
cleanup() {
  if [[ -n "$server_pid" ]]; then
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  fi
  rm -rf -- "$work"
}
trap cleanup EXIT
export ROS_LOCALHOST_ONLY=1
export PYTHONDONTWRITEBYTECODE=1
export GIT_OPTIONAL_LOCKS=0
export OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$work/matplotlib"

messages="$work/messages"
package="$messages/src/crane_msgs"
mkdir -p "$package/action" "$package/msg"
cat >"$package/package.xml" <<'XML'
<?xml version="1.0"?>
<package format="3">
  <name>crane_msgs</name>
  <version>0.0.0</version>
  <description>Test-only cabin recognition simulation interface.</description>
  <maintainer email="maintainers@ship-unloader.local">Ship-Unloader maintainers</maintainer>
  <license>Proprietary</license>
  <buildtool_depend>ament_cmake</buildtool_depend>
  <build_depend>rosidl_default_generators</build_depend>
  <exec_depend>rosidl_default_runtime</exec_depend>
  <depend>action_msgs</depend>
  <depend>geometry_msgs</depend>
  <depend>sensor_msgs</depend>
  <depend>std_msgs</depend>
  <member_of_group>rosidl_interface_packages</member_of_group>
</package>
XML
cat >"$package/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.8)
project(crane_msgs)
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(action_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/CabinOpening.msg" "msg/CabinReference.msg" "action/RecognizeCabins.action"
  DEPENDENCIES action_msgs geometry_msgs sensor_msgs std_msgs)
ament_export_dependencies(rosidl_default_runtime)
ament_package()
CMAKE
cat >"$package/action/RecognizeCabins.action" <<'ACTION'
string recognition_task_id
string scan_task_id
string map_id
std_msgs/Header map_header
string map_pcd_path
string ship_name
bool has_reference
string reference_pcd_path
string reference_frame_id
uint32 reference_cabin_count
CabinReference[] reference_cabins
---
bool success
uint16 error_code
string message
string recognition_task_id
string scan_task_id
string map_id
std_msgs/Header header
uint32 cabin_count
CabinOpening[] cabins
---
string stage
bool progress_valid
float32 progress
uint32 detected_cabin_count
float64 elapsed_seconds
string message
ACTION
cat >"$package/msg/CabinOpening.msg" <<'MSG'
uint32 cabin_id
geometry_msgs/Point[4] corners
sensor_msgs/PointCloud2 material_cloud
MSG
cat >"$package/msg/CabinReference.msg" <<'MSG'
uint32 cabin_id
geometry_msgs/Point[4] corners
MSG

cd "$messages"
colcon build --base-paths src --packages-select crane_msgs
source "$messages/install/setup.bash"

server="$work/server"
mkdir -p "$server" "$work/maps"
cd "$server"
colcon build --base-paths "$repo/ship_perception" --packages-select ship_perception \
  --cmake-args -DM0_WITH_PCL=OFF -DBUILD_TESTING=OFF -DPython3_EXECUTABLE="$(command -v python3)"

# Launch the installed production server in an overlay. The client shell only
# sources the independently built message workspace above.
(
  source "$server/install/setup.bash"
  exec "$server/install/ship_perception/lib/ship_perception/ship_cabin_recognition" \
    --ros-args -p "map_root:=$work/maps" -p "audit_directory:=$work/audit" \
    -p "berth_reference:=$repo/ship_perception/config/site/berth_reference.yaml" \
    -p 'bow_direction:=[-1.0, 0.0]'
) >"$work/server.log" 2>&1 &
server_pid=$!

if ! timeout 35s ros2 action send_goal /ship_recognition/recognize_cabins crane_msgs/action/RecognizeCabins \
  "{recognition_task_id: sim-1, scan_task_id: sim-scan, map_id: sim-map, map_header: {frame_id: map}, map_pcd_path: '${work}/maps/missing.pcd', ship_name: sim-ship}" \
  >"$work/client.log" 2>&1; then
  cat "$work/server.log" "$work/client.log"
  exit 1
fi
cat "$work/client.log"
grep -Fq 'Goal finished with status: ABORTED' "$work/client.log"
grep -Fq 'MAP_PCD_UNREADABLE' "$work/client.log"
grep -Eq "recognition_task_id(: +|=')sim-1" "$work/client.log"
kill "$server_pid"
wait "$server_pid" || true
server_pid=

source "$server/install/setup.bash"
mkdir "$work/tests"
cp "$repo"/ship_perception/tests/test_cabin_{integration,action_ros,action_simulation}.py "$work/tests/"
cd "$work"
python3 -m pytest -p no:cacheprovider -q --junitxml="$work/cabin-action.xml" tests
python3 - "$work/cabin-action.xml" <<'PY'
import sys
import xml.etree.ElementTree as ET

probe = "test_real_ros_action_fifo_failure_and_large_xyz"
rows = [case for case in ET.parse(sys.argv[1]).iter("testcase") if case.get("name") == probe]
if len(rows) != 1 or any(rows[0].find(tag) is not None for tag in ("skipped", "failure", "error")):
    raise SystemExit("CABIN_ACTION_DDS_22_8_MB=NOT_EXECUTED_OR_FAILED")
print("CABIN_ACTION_DDS_22_8_MB=PASS")
PY
