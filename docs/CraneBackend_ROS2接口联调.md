# CraneBackend ROS 2 接口联调 · R1.2-HF1

识别接入基线为 Ubuntu 22.04 / ROS 2 Humble。本地验证使用独立 Client、正式安装入口、11 景真实 PCD 和生成的测试消息。真实黄石 Backend、共享消息版本和现场配置待联合验收。Action 成功只交付人工复核候选，`CONTROL_ELIGIBLE=false`。

## 快速接入

在 `integration/cabin-action-r1-2-hf1` 的干净源码目录执行 `git rev-parse HEAD`，与交接单的 SHA 核对。以下命令使用双方约定的真实 `crane_msgs` 安装目录。

```bash
sudo apt-get update
sudo apt-get install -y build-essential git libeigen3-dev python3-colcon-common-extensions \
  python3-venv python3-pip ros-humble-ament-cmake-python \
  ros-humble-ament-cmake-pytest ros-humble-sensor-msgs-py
python3 -m venv --system-site-packages .local/ros2-venv
source /opt/ros/humble/setup.bash
source /path/to/shared_crane_msgs/install/setup.bash
source .local/ros2-venv/bin/activate
python -m pip install -r requirements-ros.txt
ros2 pkg prefix crane_msgs
colcon build --base-paths ship_perception --packages-select ship_perception \
  --cmake-args -DM0_WITH_PCL=OFF -DPython3_EXECUTABLE="$(command -v python3)"
source install/setup.bash
ros2 pkg prefix ship_perception
ros2 run ship_perception ship_cabin_recognition --ros-args \
  -p map_root:=/data/mapper/snapshots \
  -p berth_reference:=/data/site/surveyed_berth.yaml \
  -p 'bow_direction:=[-1.0, 0.0]' \
  -p audit_directory:=/data/ship_recognition/audit
```

地址、处理目录和 `bow_direction` 均为占位值。双方确认隔离环境可安全承接待审结果后，追加 `-p review_contract:=READY_FOR_HUMAN_REVIEW`。回滚时先停止当前节点，打开干净终端并 source 原安装空间再启动。撤销成功回传时省略 `review_contract` 并重启。

## Action 和字段

服务名 `/ship_recognition/recognize_cabins`，类型 `crane_msgs/action/RecognizeCabins`。识别与 Backend 在同一主机使用独立工作空间，并共同冻结实际消息提交。启动时校验以下字段名称、类型及顺序。

```text
# RecognizeCabins.action Goal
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
# Result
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
# Feedback
string stage
bool progress_valid
float32 progress
uint32 detected_cabin_count
float64 elapsed_seconds
string message
```

```text
# CabinOpening.msg
uint32 cabin_id
geometry_msgs/Point[4] corners
sensor_msgs/PointCloud2 material_cloud

# CabinReference.msg
uint32 cabin_id
geometry_msgs/Point[4] corners
```

Goal 提供非空的三个 ID、`ship_name`、真实 Header 及本次已落盘的绝对 PCD 路径，支持 ASCII、binary、binary_compressed。PCD 位于 `map_root` 内，在排队和读取期间保持不变。历史参考使用 false、空字符串、0 和空数组表示缺失。当前服务收到历史数据时仍独立识别本轮 PCD，并在结果和审计记录降级。业务 `map_id` 是不透明标识，PCD 内容独立计算 SHA256。

## 角点与逐舱物料

`cabins` 包含本轮目标船的全部可交付复核舱。 `cabin_id` 从 1 按艏至艉分配，生命周期限于当前任务。`corners[0..3]` 依次为艏水、艉水、艉岸、艏岸。角点和物料点使用 `map_header.frame_id` 的原坐标，单位米。角点 Z 是有 Raw 来源的显示参考，二维框宜用 BEV 或独立叠加。审计的 `uncertainty_m` 是显示几何估计，原生识别输出的缺测 Z 保持 `null`。

物料点保留原始 XYZ。服务发送小端 XYZ FLOAT32，三个 `count=1`，偏移 0/4/8，`height=1`、`point_step=12`、`row_step=12*width`、`len(data)=row_step*height`，云 Header 复制 Goal。现有接口也允许 16 字节对齐布局，Backend 可按字段和步长解析。坐标转 Float32 的任一分量舍入误差超过 0.01 m 会中止回传。点数随输入及采样而变化。最终实测数据量见交接回执，跨进程压力测试使用 22.8 MB。

以下 Python 示例适用于 HF1 当前发送的紧凑或 16 字节对齐单行 XYZ。依赖 `ros-humble-sensor-msgs-py` 和 NumPy。

```python
import numpy as np
from sensor_msgs.msg import PointField
from sensor_msgs_py.point_cloud2 import read_points_numpy

def review_xyz(cloud, expected_header):
    fields = [(f.name, f.offset, f.datatype, f.count) for f in cloud.fields]
    expected = [(name, offset, PointField.FLOAT32, 1)
                for name, offset in zip(("x", "y", "z"), (0, 4, 8))]
    if (cloud.header != expected_header or cloud.height != 1
            or cloud.is_bigendian or fields != expected or cloud.point_step not in (12, 16)
            or cloud.row_step != cloud.width * cloud.point_step
            or len(cloud.data) != cloud.row_step):
        raise ValueError("INVALID_REVIEW_CLOUD")
    if cloud.width == 0:
        return np.empty((0, 3), dtype=np.float32)
    xyz = read_points_numpy(cloud, field_names=("x", "y", "z"))
    if not np.isfinite(xyz).all():
        raise ValueError("NONFINITE_REVIEW_CLOUD")
    return xyz
```

云仅为待审物料候选。同船完全重复框或覆盖较小框面积至少一半的交叠中止整轮并审计双方舱 ID。有限交叠点保持未分配。合法空云区分 `NO_VISIBLE_RETURNS`、`ALL_RETURNS_IN_RIM_GUARD` 和 `ALL_INTERIOR_RETURNS_SHARED`，统一为 `EMPTY_HOLD_UNDETERMINED`。计算内部采用同一组选中 XY 的规范化起点与绕向，wire 的物理角点顺序保持原合同。审计中的 `polygon_sha256` 绑定 wire 顺序，`computation_polygon_sha256` 标识内部计算多边形。

## 状态、队列与审计

`SUCCEEDED && success && error_code == 0` 为 `READY_FOR_HUMAN_REVIEW`。Backend 保留原样的算法 `success`，并校验三 ID、Header、`cabin_count == len(cabins)` 和审计绑定。已接收 Goal 的硬错误通过 `ABORTED` 返回原三 ID 和 Header，舱数为 0。队满或重复 ID 被拒绝，Backend 需自行收敛该拒绝终态。失败或拒绝均不更新历史。

| 码 | 含义 |
| --- | --- |
| 0 | 待人工复核候选可交付 |
| 1 | 任务标识、Header 或路径不合规 |
| 2 | PCD 不可读、大小超限或读取期间变化 |
| 3 | Frame、泊位、艏艉、目标船或跨船归属冲突 |
| 4 | 无可用舱口、几何非法或识别失败 |
| 5 | 当前 Raw 无法提供显示参考高度 |
| 7 | 复核合同尚未显式启用 |
| 8 | 传输角点非法或 Float32 舍入超限 |
| 9 | 同船重复框或严重交叠 |
| 255 | 服务端处理或审计失败 |

Feedback 阶段为 `queued`、`loading`、`openings`、`materials`、`packaging`。服务约每秒发送反馈。 `progress_valid=false` 时忽略百分比，`detected_cabin_count` 是当时已检出数量，`elapsed_seconds` 从入队起计。任务 FIFO 串行，容量包含正在运行的任务。服务拒绝取消，进程内缓存最近 4096 个终态 ID。`result_timeout=60` 秒为终态回执保留期。重启清空内存队列，Backend 负责恢复或用新识别任务 ID 重提。长任务等待保留识别核心内部预算。

使用受限的同机只读目录交接版本化 JSON 审计。匹配三 ID、Header、`audit_id`、`input_wire_sha256`、`producer_git_sha`、`runtime_source_sha256` 和配置哈希。旧 `source_sha256` 文本字段沿用 Git SHA。JSON 含每舱 Z 来源、点云候选身份、状态和性能，NPZ 含候选及输出行号，指向过滤非有限 XYZ 后的零起点有限帧数组。NPZ 和客户 PCD 由识别侧私有保管。Backend 账户只读获准的质量元数据，留存与清理期限由现场双方约定。字符串消息不作为唯一控制隔离，缺失或不匹配的审计不得触发自动确认。

## 现场参数

| 参数 | 类型 | 默认 |
| --- | --- | --- |
| `map_root` | string，绝对目录 | 空，必须配置 |
| `berth_reference` | string，绝对 YAML 路径 | 空，必须配置 |
| `bow_direction` | double[2]，map XY 船头方向 | [0.0, 0.0]，必须配置 |
| `audit_directory` | string，绝对目录 | 空，必须配置 |
| `review_contract` | string | 空 |
| `save_material_indexes` | bool | true |
| `max_pending_goals` | integer | 32 |
| `max_pcd_bytes` | integer | 1 GiB |
| `rim_margin_m` | double | 0.30 |
| `material_voxel_m` | double | 0.05 |
| `min_interior_coverage` | double | 0.55 |
| `material_validation_id` | string，审计编号 | 空 |

复制[禁用的泊位模板](../ship_perception/config/site/berth_reference.yaml)到受控配置目录。确认 `frame_id`、实测两点 `quay_line`、与岸线垂直并指向水侧的 `quay_normal_direction`、`working_longitudinal_range` 或 `working_polygon`、测量来源 `provenance` 后，由现场负责人启用。确认 Mapper 是否保留固定物理 frame。若每轮重置，需要可信坐标变换；同名 frame 不代表坐标一致。变更泊位或艏艉方向前排空队列，再用经确认的新配置启动。测试夹具只用于隔离验证。

## Backend 责任与联合验收

流程为固定 PCD 落盘及 169.2/ACK → `cmd204` → Goal → Mapper CLEAR 保留磁盘 PCD → `cmd104` 终态 → `cmd105/106/107/201` 同任务视图 → `cmd202` 人工确认后写历史。 `cmd203` 重选或新一轮扫描隔离旧回执，旧任务可归档。人工修改几何时标明 `cmd105/106` 仍是原快照，几何和物料显示保留版本。数据库提交后的 169.3 失败保留已提交历史。控制资格走独立安全流程。

双方核对 `ROS_DISTRO`、`ROS_DOMAIN_ID`、RMW 和 `ROS_LOCALHOST_ONLY`。分别在两个工作空间完成以下检查。

```bash
ros2 pkg prefix crane_msgs
ros2 interface show crane_msgs/action/RecognizeCabins
ros2 interface show crane_msgs/msg/CabinOpening
ros2 interface show crane_msgs/msg/CabinReference
ros2 action list -t
ros2 action info /ship_recognition/recognize_cabins

# 替换 Header、路径及现场名称。每次使用全新的识别任务 ID。
ros2 action send_goal --feedback /ship_recognition/recognize_cabins \
  crane_msgs/action/RecognizeCabins \
  '{recognition_task_id: review-smoke-001, scan_task_id: scan-001, map_id: snapshot-001,
    map_header: {frame_id: map, stamp: {sec: 0, nanosec: 0}},
    map_pcd_path: /data/mapper/snapshots/test.pcd, ship_name: review-test,
    has_reference: false, reference_pcd_path: "", reference_frame_id: "",
    reference_cabin_count: 0, reference_cabins: []}'
```

使用本机真实测试 PCD 和快照时间替换示例。默认关闭时，合格候选返回码 7。确认真实 Backend 的待审和控制隔离后，在隔离环境启用复核合同并验收成功、失败、拒绝、重选、历史写入及迟到回执。真实 Backend UAT 当前为 `BLOCKED`，需共享消息提交、实际 Client 与隔离 Backend/数据库、Mapper 路径及现场配置。

`bash scripts/test_cabin_action_sim.sh` 用临时测试消息 overlay 检查安装入口和 DDS，并要求 22.8 MB 跨进程测试实际执行。该 overlay 只用于本地或 CI 测试。
