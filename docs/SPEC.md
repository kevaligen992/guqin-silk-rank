# 数据契约与接口规范 (`guqin_silk_rank`)

## 1. 核心数据契约

### 1.1 面板与蚕丝弦候选项 (`SoundboardCandidate`)

| 字段名 | 类型 | 约束与说明 |
| --- | --- | --- |
| `instrument_id` | `str` | 古琴编号；非填充记录必填且非空 |
| `bench_id` | `str` | 斫琴坊琴床标识；非填充记录必填 |
| `craft_version` | `str` | 工艺代次编号（如 `tang_v2026_04`） |
| `string_slot` | `int` | 弦位编号，有效范围 `1..7`；其余值按空弦位掩码隔离 |
| `candidate_gauge_id` | `str` | 候选丝弦规格标识；为空时按空弦位掩码隔离 |
| `lacquer_epoch_ms` | `int` | 上漆定音测量毫秒时间戳 |
| `panel_thickness_mm` | `float \| null` | 桐木面板厚度（mm），支持哨兵与空值隔离 |
| `arch_camber_mm` | `float \| null` | 面板拱度（mm） |
| `cavity_volume_cc` | `float \| null` | 共鸣箱有效容积（cc） |
| `silk_strands` | `float \| null` | 蚕丝股数 |
| `twist_turns_per_m` | `float \| null` | 每米捻度（圈/米） |
| `silk_tension_n` | `float \| null` | 实测定音张力（N） |
| `humidity_rh_pct` | `float \| null` | 测量环境相对湿度（%） |
| `overtone_q_factor` | `float \| null` | 泛音品质因数 |
| `sustain_sec` | `float \| null` | 余韵衰减时长（秒） |
| `pickup_accel_g` | `float` | 测振拾音器瞬时加速度（g），默认 `0.0` |
| `wood_grade` | `str` | 面板木质等级，默认 `standard_paulownia`；珍稀等级含 `century_cedar`、`heritage_paulownia`、`ancient_fir` |
| `wood_age_years` | `int` | 材龄（年），须为非负整数 |
| `panel_crack_flag` | `bool` | 面板开裂巡检标志，默认 `false` |
| `is_padding` | `bool` | 批次对齐填充槽位标志，默认 `false` |
| `target_relevance` | `float` | 历史试音参考评分，用于微批监督梯度步进 |

### 1.2 上漆定音时间窗 (`LacquerWindowSpec`)

- 窗口遵循左闭右开语义 `[start_ms, end_ms)`。
- 满足 `start_ms <= lacquer_epoch_ms < end_ms` 的记录进入活性集合。
- 小于 `start_ms` 标记为 `window_too_early`；大于等于 `end_ms` 标记为 `window_expired`。

### 1.3 配置文件规范

- `config/string_gauges.json`：定义基准工艺代次与 1..7 弦位标准湖州生丝规格（股数、捻度、标称张力、弦径与上胶比例）。
- `config/cavity_bounds.json`：定义桐木面板厚度、弧度、腔体容积、张力、湿度、泛音品质因数标准上限与老杉珍稀上限，以及拾音器加速度尖峰阈值与降权系数。

## 2. HTTP 接口契约

所有响应均使用 `application/json; charset=utf-8`。

| 方法与路径 | 状态码 | 说明 |
| --- | --- | --- |
| `GET /healthz` | `200` | 返回 `status`、`service` 与 SQLite `journal_mode` |
| `GET /routes` | `200` | 返回完整路由目录 |
| `POST /guqin/strings/rank` | `200` / `400` / `409` | 接收 `batch_id`、`craft_version`、`micro_batch_size`、可选 `window` 与 `candidates` 数组，原子落盘折叠摘要、修订号、对账报告与精排列表 |
| `GET /guqin/store` | `200` | 返回已登记工艺规则、最近批次幂等回执与各工艺最新检查点 |
| `GET /guqin/leaderboard` | `200` | 可选 `craft_version`、`limit` 查询参数；返回撤回感知的精排榜单（仅含存活事件的得分行） |
| `POST /guqin/shards/retract` | `200` / `400` | 接收 `bench_id`、`craft_version`、`reason`，整批撤回故障琴床并对合批做局部过滤，随后确定性重建权重与榜单，返回 `retracted_batch_ids`、`partially_filtered_batch_ids`、`rebuilt_revision` 与 `replayed_event_count` |
| `POST /guqin/rules` | `201` / `400` | 接收 `craft_version`、`description` 及可选 `bounds_version`、`active`，登记或更新工艺版本 |

错误码语义：
- `400 Bad Request`：JSON 解析失败、缺少必填字段、字段类型错误、混合工艺代次或无效窗口参数。
- `409 Conflict`：同一 `batch_id` 携带不同内容摘要重放、乐观锁修订号冲突、工艺代次不匹配，或对已撤回 `batch_id` 重新提交（撤回后须使用新 `batch_id` 上报修正数据）。

### 2.1 撤回与并发正确性契约

1. **原子性**：批次提交的回执、可重放事件、权重检查点、榜单行在同一事务内写入；版本冲突时零行落库，回执与生效权重始终对得上。
2. **撤回等价性**：撤回某琴床后，该工艺的权重与榜单必须与"从未收到该琴床任何记录"的同序重放结果完全一致；合批仅剔除故障琴床记录，其余琴床记录与后续合格批次不受影响。
3. **修正期可用性**：撤回重建期间正常琴床批次继续接收；基于隐式头部修订号的提交在重建推进后自动按新基线有界重试成功。
4. **持久化**：所有已确认数据写入 SQLite WAL，进程重启后事件、检查点、回执与榜单不丢失，可继续撤回与重放。
5. **恢复成本**：撤回重放的耗时与峰值内存以同规模全量重跑为上限（重放只保留当前权重与单批数据）。

## 3. CLI 命令规范

- `python3 -m guqin_silk_rank demo`：运行包含填充槽、开裂琴坯与百年老杉样本的端到端演示，并输出五态批不变对拍结果 JSON。
- `python3 -m guqin_silk_rank bench --instruments N --batch-size B`：按双尺度探针运行性能与内存测试，输出 `throughput_cps`、`p95_ms`、`peak_kb` 及 `linear_scaling_ratio`。
- `python3 -m guqin_silk_rank fault-replay`：依次演练 `1e9 + delta` 大偏移分片归约、工艺换版清零拦截、幂等重放与摘要冲突、乐观锁冲突、版本冲突零孤儿回执，以及故障琴床整批撤回/合批局部过滤后的"从未收到"等价重建（含榜单净化、后续合格数据保留与撤回批次重提交拦截）。
- `python3 -m guqin_silk_rank serve --host H --port P --db PATH`：启动多线程标准库 HTTP 服务。

## 4. 二期契约预留

后续演进将在 `POST /guqin/strings/rank` 响应中向后兼容地新增可选字段 `chord_balance_summary`（七弦联合张力均衡评估）与 `seasonal_calibration_tag`（温湿季节档案标识），并保留现有字段语义不变。
