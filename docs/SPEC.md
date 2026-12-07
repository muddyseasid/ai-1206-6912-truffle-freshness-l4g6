# truffle_fresh_recall 规格与数据契约文档

## 1. 核心数据契约与字段定义

### 1.1 请求解析输出（`ParsedTruffleIntent`）
| 字段 | 类型 | 单位/取值域 | 缺省兜底 | 说明 |
|---|---|---|---|---|
| `raw_query` | `str` | UTF-8 文本 | 必填 | 主厨原始输入字符串 |
| `normalized_query` | `str` | NFKC 规范化 | `""` | 剔除零宽字符并统一全半角后的规范查询串 |
| `token_spans` | `tuple[TruffleTokenSpan, ...]` | `[char_start, char_end)` | `()` | 原文字符与 UTF-8 字节区间精确映射 |
| `species_code` | `str` | `tuber_magnatum` / `tuber_melanosporum` / `tuber_uncinatum` / `tuber_aestivum` / `tuber_indicum` / `any` | `any` | 规范松露菌种编码 |
| `origin_regions` | `tuple[str, ...]` | `piedmont_alba` / `perigord` / `umbria` / `burgundy` / `yunnan_chuxiong` 等 | `()` | 目标产区集合 |
| `requested_grams` | `int` | `> 0` 整数克 | `250` | 换算统一后的采购克重（支持 `kg`/`oz`/`lb`/`g`） |
| `grade_tier` | `str` | `Extra` / `First` / `Second` / `Pieces` | `First` | 目标分级 |
| `max_temp_c` | `float` | `(-2.0, 10.0]` ℃ | `4.0` | 允许最高冷链温度阈值 |
| `order_utc` | `str` | ISO-8601 UTC | 系统当前 UTC | 采挖/下单基准时刻 |

### 1.2 多路召回融合公式（`forage_multi_hit`）
- **通道 1（产地与风土词项 BM25）**：
  $$\text{BM25}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{f(t, d) \cdot (k_1 + 1)}{f(t, d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}, \quad k_1 = 1.5,\; b = 0.75$$
- **通道 2（8 维鲜度香气余弦相似度）**：
  $$\text{Cos}(v_q, v_d) = \frac{v_q \cdot v_d}{\max(\|v_q\|_2 \cdot \|v_d\|_2, \varepsilon)}, \quad \varepsilon = 10^{-12}$$
- **通道 3（主厨复购协同信号）**：基于历史主厨-产区/采挖人共现强度做平滑得分归一化。
- **多路融合（RRF，默认 $k_{\text{rrf}} = 60$）**：
  $$\text{RRF}(d) = \sum_{c \in \{\text{bm25}, \text{aroma}, \text{cf}\}} \frac{w_c}{k_{\text{rrf}} + \text{rank}_c(d)}$$
  仅按通道内有效排名融合，任一通道原始分整体乘以任意正数常数不改变最终排序。

### 1.3 合规门禁优先级与半开区间约定（`closed_season_gate`）
- 休季时间窗严格采用左闭右开半开区间：$[\text{ban\_start\_utc}, \text{ban\_end\_utc})$，即 `ban_start <= ts < ban_end` 判定为处于休季内。
- **双时点判定**：同一休季窗分别对**下单/复核时刻** `check_utc` 与**实际采挖时刻** `harvest_utc` 校验。任一命中即禁售——开季后下单不得放行休季期采挖的批次；`RuleConflictDetail.evidence.triggers` 记录命中时点（`ORDER_TIME` / `HARVEST_TIME`）。
- 规则仲裁固定优先级：
  1. `CLOSED_SEASON_BAN`（优先级 `100`）：产区与菌种在下单或采挖时刻落入生效休季区间；
  2. `SHELF_LIFE_EXPIRED`（优先级 `90`）：自 `harvest_utc` 起算的持有小时数超过现行物种保质上限 `max_shelf_life_hours`（半开边界：`elapsed <= limit` 仍合规）；命中即宣告该批**原放行结论失效**（`GateVerdict.expired_record_voided=True`），不得再分货；
  3. `COLD_CHAIN_OVER_TEMP`（优先级 `80`）：冷链实测温度严格大于 `max_cold_temp_c`（默认 `4.0℃`）；
  4. `SENSOR_TELEMETRY_MISSING`（优先级 `60`）：冷链探头缺失或温度为非有限数值（`NaN`/`Inf`/`None`）；
  5. `PASS_DIRECT_FORAGE`（优先级 `0`）：合规直采放行。
- 判定缓存键包含 `harvest_utc`、`recorded_harvest_utc` 与 `prior_release`，迟到更正采挖时间必然触发重算，不复用旧结论。

### 1.3.1 保质规则与迟到更正
- 保质上限来源优先级：策略 `payload.shelf_life_rules`（显式规则）> `payload.shelf_life_hours`（按物种覆盖）> 协调器物种默认表；同一物种多条规则取最严格者（`min(max_shelf_life_hours, rule_id)`）。
- 采挖时间更正：批次可携带 `recorded_harvest_utc`（原记录）与 `harvest_utc`（更正后）。排序器以更正后的时间重算鲜度，`RankingBatchResult.corrected_harvest_lot_ids` 列出被重算批次；重试时以新时间重算鲜度得分，旧缓存键失效。

### 1.3.2 合规货临近到期的排序策略
- 分货排序为**鲜度与香气联合得分**：$S_{\text{alloc}} = \frac{w_f \cdot F + w_a \cdot A}{w_f + w_a}$（默认 `freshness_weight=0.6`、`aroma_weight=0.4`）。
  - 鲜度 $F = \min\left(e^{-h/48},\ \frac{\text{shelf\_life} - h}{\text{shelf\_life}}\right)$（触及或超过保质上限时 $F=0$）。
  - 香气贴合 $A = (\cos(\text{menu\_aroma}, \text{lot\_aroma}) + 1)/2$（无菜单向量时退化为掩码均值）。
- **临近到期处理**：剩余保质小时数 $\le$ `near_expiry_hours`（默认 24h）的合规批归入 `NEAR_EXPIRY` 带（$\le 0$ 为 `CRITICAL_NEAR_EXPIRY`）。仅当该批香气贴合度不低于全池最优减去 `aroma_tolerance`（默认 0.15）时才**前置**，否则留在原带按联合得分排序。带内先比 `S_{\text{alloc}}`、再比 IPS 效用、最后以 `lot_id` 确定性打破平局。
  - 目的：既不因一味挑新货而错过主厨要的风味，也不因一味挑香气贴合而拖到过期。ISO 排序结论随单输出（`ordering_policy="FRESHNESS_AROMA_JOINT"`、`near_expiry_policy="PROMOTE_NEAR_EXPIRY_THEN_JOINT"`）。

### 1.4 IPS 去偏与数值稳定打分（`aroma_ips_ranker`）
- 逆倾向权重：$w_{\text{ips}}(p) = \frac{1}{\max(p_{\text{propensity}}, p_{\min})}$，上限截断为 `cap_weight`（默认 `10.0`），避免极小倾向引发方差爆炸。
- 极端 Logit 稳定校准：
  $$\text{LogSumExp}(x) = m + \log \sum_i \exp(x_i - m), \quad m = \max_i x_i$$
  $$\text{Softmax}_i(x) = \frac{\exp(x_i - m)}{\sum_j \exp(x_j - m)}$$
  相对高精度 `Decimal` 参考值最大绝对误差严格满足 `< 1e-6`。
- 批不变性：单条打分（`batch=1`）与多条混合填充拼批（`batch>=2`）对同一候选输出差异 `< 1e-9`。

### 1.5 最大余额法配额守恒（`lot_quota_divider`）
- 全过程使用 `decimal.Decimal` 计算各合格批次理论配额 $q_i = Q_{\text{eff}} \cdot \frac{s_i}{\sum_j s_j}$，受单批库存上限 $c_i$ 约束。
- 对超上限批次锁定 $a_i = c_i$ 后，将剩余配额按最大余额法（整数下取整 + 小数余数降序逐单位分配，同余数按 `(-priority_rank, lot_id)` 确定性打破平局）分配至未达上限的批次。
- 不变量断言：$\sum_i a_i = \min(Q_{\text{req}}, \sum_i c_i)$，且 $0 \le a_i \le c_i$。

## 2. 退化样本与错误码表
| 状态/错误码 | 触发条件 | 处理语义 |
|---|---|---|
| `CLOSED_SEASON_BAN` | 下单/复核时刻或采挖时刻任一落入产区休季 `[start, end)` | 直接拦截禁售并写入台账，禁止进入可配额批池 |
| `SHELF_LIFE_EXPIRED` | 自采挖起算持有小时数超过物种保质上限 | 拦截禁售并宣告原放行失效（`VOID_PRIOR_RELEASE`），不得再分货 |
| `COLD_CHAIN_OVER_TEMP` | 冷链实测温度 `> 4.0℃`（或策略设定上限） | 判定冷链超温变质禁售并拦截 |
| `SENSOR_TELEMETRY_MISSING` | 冷链温度字段缺失、空值或非有限数 | 拦截并提示补传冷链探头记录 |
| `STALE_POLICY_VERSION` | 策略提交的 `expected_version != active_version` | SQLite 事务回滚，HTTP 返回 `409 Conflict` |
| `EMPTY_PREDICTIONS` | 离线评测某查询推荐结果为空列表 | 指标安全返回 `0.0`，计入空预测桶 |
| `EMPTY_RELEVANT_SET` | 离线评测某查询真实正样本集合为空 | 跳过除零风险，返回 `0.0` 并标记状态码 |
| `ALL_NEGATIVE_BUCKET` | 候选池全部为负样本或无正例命中 | 区分无正例情况，避免虚高指标误导 |
| `NO_BANNED_LOTS` | 离线评测样本集不含需拦截的休季/超温批次 | 拦截率标为 `0.0` 并附带 `NO_BANNED_LOTS` 状态码 |
