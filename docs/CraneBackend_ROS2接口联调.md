# CraneBackend 船舱复核交接 R1.2

适用环境为 Ubuntu 22.04 和 ROS 2 Humble。服务端使用 `/ship_recognition/recognize_cabins` 和 `crane_msgs/action/RecognizeCabins`。R1.1 交付冻结识别产生的人工复核候选。现场消息版本、客户端确认流程及设备控制隔离需要独立验收。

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

双方验证 Backend 的待审流程及控制隔离后，部署时显式添加 `-p review_contract:=READY_FOR_HUMAN_REVIEW`。默认服务仍可生成完整待审审计，候选不会以 Action 成功结果发送。仅凭消息文本识别待审状态不能作为设备控制安全闸。

Goal 指定已落盘的只读 PCD，支持 ASCII、binary 和 binary_compressed。文件必须位于 `map_root` 中并在入队至读取结束期间保持不变。默认文件上限为 1 GiB，可通过 `max_pcd_bytes` 配置，点数上限沿用识别配置。Goal 依接收顺序串行执行，无外层执行超时，现有识别精修预算继续生效。服务器约每秒反馈排队或识别阶段。队列容量 `max_pending_goals` 默认为 32，含正在运行的任务。服务器拒绝队满和重复的任务 ID，进程内保留最近 4096 个终态任务 ID。同一 PCD 使用新 ID 可以重跑。客户端主动取消会被拒绝，服务器重启后内存队列由 Backend 按其任务规则处理。历史参考当前降级为本轮 PCD 独立识别，并在反馈、结果和审计中记录。

## 选框、显示 Z 与逐舱物料

选框与 `review_hatches_compact.json` 同源。采用复核层的舱使用该层 XY，其余保留原生 XY。同一选定多边形用于物理顺序、编号、裁剪和审计，按有序 Float64 XY 字节计算摘要。冻结输出中的 Z 缺测保持 `null`。

参考 Z 使用当前船 Raw 支持。优先复用同位置、同围板角色且经同一平面复核的一致高度，逐步降级为围板参考平面、局部结构参考平面或近舱可见 Raw 显示基准。有冲突时记录冲突原因及原始角点证据。Raw 显示基准取自经空间分格支持的真实高度样本，随每角写入来源、Raw 索引、残差或不确定度及外推距离。缺乏可用 Raw 参考时整轮失败。

同船完全重复框或交叠面积达到较小框面积一半时，整轮返回诊断码 9，并保存两个舱 ID、交叠比例及共用分隔证据。相邻共享边和数值噪声级相交可正常交付。有限面积交叠仍排除共属点。

物料点来自 PCD 解码并过滤非有限 XYZ 后的当前船零起点行号。护栏内缩排除围板边带，投影同时落在多个舱的点保持未分配。优先交付几何分割候选，其余使用 `INTERIOR_SURFACE_CANDIDATE` 或 `INTERIOR_ROI_UNVERIFIED` 保留可复核点。协议允许零点云，审计区分无可见回波 `NO_VISIBLE_RETURNS`、全部位于边带 `ALL_RETURNS_IN_RIM_GUARD`、全部与邻舱共有 `ALL_INTERIOR_RETURNS_SHARED`。三种状态均标记 `EMPTY_HOLD_UNDETERMINED`。体素采样保留原始 XYZ。默认护栏 0.30 m、体素 0.05 m、连通面覆盖阈值 0.55。既有 `material_validation_id` 可作为审计记录编号。

每次执行在私有 `audit_directory` 写版本化 JSON，默认额外写逐舱候选和下采样索引的 NPZ。索引从零开始，引用 PCD 解码后滤掉非有限 XYZ 的帧数组。Backend 可按 `recognition_task_id`、`scan_task_id`、`map_id`、Header 和 `audit_id` 绑定只读审计。审计记录原始 Wire SHA、配置、物料来源、角点身份、性能及控制资格，和原 PCD 一起按客户数据保管。

## 结果语义

成功时返回 `REVIEW_REQUIRED READY_FOR_HUMAN_REVIEW`、输入/源码/配置摘要、估计 Z 数、未认证物料舱数及审计 ID。四角顺序为艏侧水侧、艉侧水侧、艉侧岸侧、艏侧岸侧，舱编号从艏到艉。物料云为小端紧凑 XYZ FLOAT32，偏移 0/4/8，`point_step=12`。结果及云共用 Goal 的 frame 和时间戳。地图坐标转 Float32 时，每坐标分量舍入误差超过 0.01 m 会中止当前回传。

Backend 收到成功结果后应只更新当前任务的待人工复核视图。操作员在物料和角点视图应看见显示参考 Z 和物料候选身份。参考 Z 的 `uncertainty_m` 是显示几何启发式，二维复核使用 BEV 或独立叠加，物料 XYZ 保持原位。人工 `cmd202` 可更新已确认复核和历史。任何后续设备控制资格由独立流程判定，审计始终为 `control_eligible=false`。

`producer_git_sha` 标识生产提交，`runtime_source_sha256` 标识冻结运行源码摘要。旧 `source_sha256` 字段沿用 Git SHA 值以兼容已有客户端。审计同时记录业务 `map_id` 与独立的 PCD 内容摘要 `input_sha256`。

已接收任务遇到硬错误时进入 ABORTED，返回原三个 ID 和地图 Header，`cabin_count=0`、`cabins=[]`。逐舱质量身份由绑定审计提供。

| 诊断码 | 含义 |
| --- | --- |
| 0 | 完整人工复核交接 |
| 1 | 任务标识、Header 或输入路径不合规 |
| 2 | 本轮 PCD 无法读取、大小超限或读取期间变化 |
| 3 | Frame、泊位、船头方向、目标船或跨船归属冲突 |
| 4 | 缺少可用二维舱口、几何非法或识别硬错误 |
| 5 | 当前 Raw 无法提供显示参考高度 |
| 7 | Backend 复核合同未显式确认 |
| 8 | 传输角点非法或 Float32 舍入超限 |
| 9 | 同船完全重复框或严重交叠 |
| 255 | 服务端处理或审计失败 |

## 联调验证

在 source 同一版本的真实消息包后，从安装环境运行 `python -m pytest ship_perception/tests/test_cabin_action_ros.py -q`。测试使用生成的消息和实际 ROS Action Client，检查队列、重复 ID、失败回传及 19 舱 × 10 万点的传输和标准解码。缺少 ROS 或共享消息包时该测试跳过。分割及适配测试可离线运行 `python -m pytest ship_perception/tests/test_cabin_integration.py -q`。

只有文档协议时，在 Humble 的构建环境中激活安装了 `requirements-ros.txt` 和 `pytest` 的 Python 环境，再运行 `bash scripts/test_cabin_action_sim.sh`。脚本在临时工作空间生成模拟 `crane_msgs`，编译并启动安装入口，由另一进程验证失败回执，再执行大消息测试。普通 Python 环境可运行 `python -m pytest ship_perception/tests/test_cabin_action_simulation.py -q`。该测试模拟后端回调并逐点读回 22.8 MB 的 XYZ 数据。

目标主机需从两个独立工作空间启动识别服务与实际 CraneBackend，用固定 PCD 核对接收的 ID、frame、物理角点顺序、逐舱点云和失败状态。以真实标注核查物料纯度与召回，覆盖空舱、平货面、高货面、岸边污染、相邻舱及遮挡，并在目标 RMW 记录 22.8 MB 级结果的传输和峰值内存。

隔离联调可关闭服务并切回原安装工作空间的 `setup.bash`，再按原参数启动。撤销成功回传时，省略 `review_contract` 参数并重新启动。重启清空进程内队列和去重记录，由 Backend 按业务任务恢复，保留旧审计以供排查。
