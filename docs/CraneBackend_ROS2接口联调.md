# CraneBackend 船舱识别与物料接口

适用环境为 Ubuntu 22.04 和 ROS 2 Humble。服务端使用 `/ship_recognition/recognize_cabins` 和 `crane_msgs/action/RecognizeCabins`。当前交付包含服务端、分割和协议测试。目标现场的消息版本、客户端和物料质量仍待联调验收。

## 安装和启动

从黄石工作空间取得与 CraneBackend 相同提交的 `crane_msgs`，包含生成 Action 和消息所需的依赖。将其构建在识别工作空间或 source 它的安装环境。服务启动时校验 Goal、Result、Feedback、CabinOpening 和 CabinReference 的字段、类型及顺序。两边还需核对包提交和 ROS 域、RMW、通信配置。

```bash
source /opt/ros/humble/setup.bash
source /path/to/shared_crane_msgs/install/setup.bash
colcon build --base-paths ship_perception --packages-select ship_perception \
  --cmake-args -DM0_WITH_PCL=OFF
source install/setup.bash
ros2 run ship_perception ship_cabin_recognition --ros-args \
  -p map_root:=/data/mapper/snapshots \
  -p berth_reference:=/data/site/surveyed_berth.yaml \
  -p 'bow_direction:=[-1.0, 0.0]' \
  -p audit_directory:=/data/ship_recognition/audit
```

`bow_direction` 示例只演示参数格式，应使用当前作业时地图坐标系中的真实船头方向。它用于确定艏艉顺序，反向靠泊前须同步更新部署配置。泊位配置按 `ship_perception/config/site/berth_reference.yaml` 提供实测码头线、水侧法向、frame 和作业范围。现有泊位定位负责选船，目标无法唯一确定时返回失败。Backend 应确认本轮选择的船对应泊位内的目标，并确保点云数值已经处于 `map_header.frame_id` 坐标系。

Goal 指定已落盘的只读 PCD，支持 ASCII、binary 和 binary_compressed。文件必须位于 `map_root` 中并在入队至读取结束期间保持不变。默认文件上限为 1 GiB，可通过 `max_pcd_bytes` 配置，点数上限沿用识别配置。Goal 依接收顺序串行执行，无外层执行超时，现有识别精修预算继续生效。服务器约每秒反馈排队或识别阶段。队列容量 `max_pending_goals` 默认为 32，含正在运行的任务。服务器拒绝队满和重复的任务 ID，进程内保留最近 4096 个终态任务 ID。同一 PCD 使用新 ID 可以重跑。客户端主动取消会被拒绝，服务器重启后内存队列由 Backend 按其任务规则处理。历史参考当前降级为本轮 PCD 独立识别，并在反馈、结果和审计中记录。

## 逐舱分割与发布条件

从识别结果的当前船体索引读取原始有限点，按原生开口多边形分配。护栏内缩排除围板边带，投影同时落在多个舱的点保持未分配。复用现有局部三维法向和连通表面方法，再检查舱内覆盖、非平面起伏和独立高度层。候选经过三维体素选取后仍返回原始 XYZ。分割对舱沿以上的材料表面保留同样的资格，稀疏遮挡、平整舱底或多层解释无法区分时返回未决。现阶段无法从这些观测独立确认空舱，空舱不会用来吞掉分割失败。

`rim_margin_m` 默认 0.30 m，`material_voxel_m` 默认 0.05 m，`min_interior_coverage` 默认 0.55。这些是物料候选分割参数。应以现场标注的货料、舱壁、舱底及背景样本评估并冻结，且通过配置版本记录适用范围。部署可在验证通过后设置 `material_validation_id`，填写该配置对应的现场验收记录编号。缺省时仍执行分割并写审计，Action 返回失败。

每次执行在私有 `audit_directory` 写 JSON，结果消息返回 `audit_id`。审计记录输入哈希、识别与分割配置、候选点数和索引摘要、角点高度状态及失败原因。设置 `save_material_indexes:=true` 可额外保存逐舱候选和下采样后的索引 NPZ，索引从零开始，引用 PCD 解码后滤掉非有限 XYZ 的帧数组。与原 PCD 一起按客户数据保管。候选索引可用于现场核查，分割的几何检测本身无法辨识所有平坦货料和非平面结构。

## 结果语义

成功时发送所有完整舱口，`cabin_id` 从 1 开始按船头至船尾编号。四角保持原生 XY 和同位置的高度，顺序为艏侧水侧、艉侧水侧、艉侧岸侧、艏侧岸侧。每个物料云是小端紧凑 XYZ FLOAT32，偏移 0/4/8，`point_step=12`。结果及云共用 Goal 的 frame 和时间戳。成功代表完整的人工复核交接，钢边精度及设备控制资格按独立验收处理。

已接收任务失败时 Action 进入 ABORTED，返回原三个 ID 和地图 Header，`cabin_count=0`、`cabins=[]`。现行消息没有逐舱质量字段，任何一舱缺 Z、几何或物料未决都使整轮失败，逐舱原因留在审计中。

| 诊断码 | 含义 |
| --- | --- |
| 0 | 完整人工复核交接 |
| 1 | 任务标识、Header 或输入路径不合规 |
| 2 | 本轮 PCD 无法读取、大小超限或读取期间变化 |
| 3 | 泊位、船头方向或目标船无法确认 |
| 4 | 无舱口，或识别与原生几何未完成 |
| 5 | 至少一个舱口角点缺有效 Z |
| 6 | 至少一舱物料未决，或现场分割验证编号为空 |
| 255 | 服务端处理或审计失败 |

## 联调验证

在 source 同一版本的真实消息包后，从安装环境运行 `python -m pytest ship_perception/tests/test_cabin_action_ros.py -q`。测试使用生成的消息和实际 ROS Action Client，检查队列、重复 ID、失败回传及 19 舱 × 10 万点的传输和标准解码。缺少 ROS 或共享消息包时该测试跳过。分割及适配测试可离线运行 `python -m pytest ship_perception/tests/test_cabin_integration.py -q`。

只有文档协议时，在 Humble 的构建环境中激活安装了 `requirements-ros.txt` 和 `pytest` 的 Python 环境，再运行 `bash scripts/test_cabin_action_sim.sh`。脚本在临时工作空间生成模拟 `crane_msgs`，编译并启动安装入口，由另一进程验证失败回执，再执行大消息测试。普通 Python 环境可运行 `python -m pytest ship_perception/tests/test_cabin_action_simulation.py -q`。该测试模拟后端回调并逐点读回 22.8 MB 的 XYZ 数据。

目标主机需从两个独立工作空间启动识别服务与实际 CraneBackend，用固定 PCD 核对接收的 ID、frame、物理角点顺序、逐舱点云和失败状态。以真实标注核查物料纯度与召回，覆盖空舱、平货面、高货面、岸边污染、相邻舱及遮挡，并在目标 RMW 记录 22.8 MB 级结果的传输和峰值内存。
