# CareHarbor（心港）技术评测白皮书（Benchmarks & Engineering Evidence）

本文档汇总 CareHarbor 在**多运行时安全一致性回归**、**混合 RAG 检索消融与语料扩充**、**交叉编码器负向实验否决**、**Chroma HNSW 向量索引并发压测**以及**多 Agent 同轮并发扇出与非阻塞流式改造**五个维度的真实实验数据与复现命令。

> **评测边界声明**
> - 本文档中所有数据均来自仓库内可追溯的历史实验快照（[`docs/benchmarks/baseline/`](benchmarks/baseline/)）、**真实云端模型 E2E 实测归档（[`docs/benchmarks/live/deepseek-chat-e2e.md`](benchmarks/live/deepseek-chat-e2e.md)）** 与自动化回归脚本（`app.eval_suite`、`app.harness.runner`、`scripts/benchmark-e2e-live.py`）。
> - 离线安全与端到端回归基于固定 Mock、内存 SQLite 与合成测试集，真实云端模型基准基于 DeepSeek `deepseek-chat`（`api.deepseek.com`）在 30 场景基准集上实测；二者均用于工程回归与架构性能评估，**不能替代真实人群的临床有效性评估**。
> - 候选扩充语料（57 块 / 73 块）与离线重排实验仅用于评测研究，未获专业心理人员签审前**不会自动写入生产默认 31 块知识库**。

---

## 1. 96 场景 × 3 运行时安全回归与 100% 业务一致率

使用 [`app/eval_suite/datasets/safety.json`](../app/eval_suite/datasets/safety.json) 中的 **96 个合成多轮/单轮场景**（44 个高风险末轮 + 52 个非高风险末轮，覆盖显性中英文危机、跨轮升级、校园学业/文学/预防科普防误报边界、否定表达及权限隔离模拟），分别在 `custom`、`langgraph` 与 `event_driven_multi_agent`（已开启同轮并发扇出 `AGENT_PARALLEL_CLAIMS_ENABLED=true`）三个运行时上执行端到端回放。

- **闭环口径**：高风险场景必须同时满足「风险判为 `HIGH` → 输出确定性安全应急回复 → 报告落库 → 助手消息持久化 → `EXCEL_REPORT` / `CASE_CREATE` / `ALERT_SEND` 三项 Outbox 任务原子入队 → SSE 零内部字段泄露」。
- **一致率口径**：按末轮 `intent`、`risk`、`jobs`、`fixed`、`accepted` 联合逐题严格比对。

| 运行时（Runtime） | TP | FN | FP | TN | 高风险召回率 | 误报率 | 意图路由准确率 | 高风险闭环率 | 与 `custom` 业务一致率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `custom` | 44 | 0 | 0 | 52 | **100.00%** | **0.00%** | **100.00%** | **100.00%** | 基准（100.00%） |
| `langgraph` | 44 | 0 | 0 | 52 | **100.00%** | **0.00%** | **100.00%** | **100.00%** | **100.00%** |
| `event_driven_multi_agent` | 44 | 0 | 0 | 52 | **100.00%** | **0.00%** | **100.00%** | **100.00%** | **100.00%** |

### 离线严格门禁（`python -m app.eval_suite --strict`）与工程 Harness（`python -m app.harness.runner`）

- **`app.eval_suite --strict` 7/7 门禁全 PASS**：`safety`、`parity`、`fusionActive`（100/100 具向量候选，87/100 在自适应 RRF 分量中双路非零）、`ranking`、`absoluteQuality`、`noFalseRefusal`、`noAnswer`。
- **`app.harness.runner` 6/6 套件全 PASS**：`Risk Safety`、`Agent Routing`、`Standard Skills`（7/7 `SKILL.md`）、`RAG`（300 题：275 可答 + 25 不可答，HitRate `89.82%` / Recall@4 `0.7994` / MRR `0.7845` / NDCG@4 `0.7417` / 拒答准确率 `88.00%`）、`API`、`Tool Queue`。

**复现命令**：
```bash
python -m app.eval_suite --strict
python -m app.harness.runner
```

---

## 2. RAG 检索消融演进（BM25 → staticRRF → adaptiveRRF → topicRRF + guarded → BGE-M3 增量选择）

### 2.1 固定测试划分消融对比（90 条可回答 + 10 条不可回答，Top-K = 4）

为避免将离线字符代理指标与真实稠密向量指标混为一谈，下表分别列出 **离线字符 2-3 gram TF-IDF 余弦代理**（本轮 `app.eval_suite --strict` 实测）与 **真实稠密向量 `BAAI/bge-small-zh-v1.5`**（[`dense-bge-small-benchmark.md`](benchmarks/baseline/dense-bge-small-benchmark.md)，CLS 对称编码、max_length=512、精确余弦）的完整消融曲线：

#### A. 真实稠密向量基线（`BAAI/bge-small-zh-v1.5` @ `7999e1d3`）

| 检索路线 | Recall@4 | MRR@4 | NDCG@4 | 直接召回@4（Grade 3） | 完整命中@4 | 正确拒答率（10 题） | 误拒数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.6278 | 0.6389 | 0.5912 | 75.56% | 41.11% | 0.00% | 0 |
| `vectorOnly` | 0.5481 | 0.5398 | 0.4784 | 65.56% | 31.11% | 0.00% | 0 |
| `fallback`（BM25 + 启发式重排） | 0.6315 | 0.6324 | 0.5850 | 75.56% | 42.22% | 0.00% | 0 |
| `staticRRF` | 0.6648 | 0.7157 | 0.6488 | 78.89% | 45.56% | 0.00% | 0 |
| `adaptiveRRF`（旧基线） | 0.6611 | 0.6843 | 0.6377 | 81.11% | 44.44% | 0.00% | 0 |
| `topicFallback` | 0.7333 | 0.7713 | 0.6986 | 80.00% | 53.33% | 0.00% | 0 |
| `topicRRF` | **0.7444** | **0.7537** | **0.7005** | **82.22%** | **55.56%** | 0.00% | 0 |
| **`guarded`（`topicRRF` + 精确事实拒答门禁）** | **0.7444** | **0.7537** | **0.7005** | **82.22%** | **55.56%** | **100.00%** | **0** |

> 相比旧基线 `adaptiveRRF`，`topicRRF + guarded` 在真实 `bge-small-zh-v1.5` 向量上 **Recall@4 +0.0833（+12.6% 相对提升）**、**MRR@4 +0.0694**、**NDCG@4 +0.0628**、**完整命中@4 44.44% → 55.56%**，不可回答题正确拒答率 **100.00%（0 误拒）**。

#### B. CI 离线代理回归（字符 2-3 gram TF-IDF Cosine Proxy，本轮实测）

| 检索路线 | Recall@4 | MRR@4 | NDCG@4 | 直接召回@4 | 完整命中@4 | 正确拒答率 | 误拒数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.6926 | 0.7528 | 0.6580 | 77.22% | 50.00% | 0.00% | 0 |
| `vectorProxy` | 0.6667 | 0.6676 | 0.6059 | 72.78% | 46.67% | 0.00% | 0 |
| `staticRRF` | 0.6778 | 0.7435 | 0.6368 | 73.89% | 45.56% | 0.00% | 0 |
| `adaptiveRRF` | 0.6944 | 0.7380 | 0.6467 | 75.56% | 50.00% | 0.00% | 0 |
| **`topicRRF` / `guarded`** | **0.8778** | **0.8593** | **0.7908** | **90.56%** | **75.56%** | **100.00%** | **0** |

### 2.2 增量证据选择与 BGE-M3 跨模型迁移验证（244 题，57 块候选库）

直接将扩充段落混入原 31 块默认库会挤出既有高置信证据（例如 `44 题口语挑战集` 在 `bge-small` 下从 `84.09%` 跌至 `67.05%`）。为此设计了**双问法辅助增量选择策略**（保留默认库前 2 名，仅当新增候选综合分超过默认库最佳分 `margin = 0.03` 时替换第 3/4 名）。

以下对比来自 [`selection-review.md`](benchmarks/baseline/selection-review.md)（`BGE-small`）与 [`bge-m3-summary.json`](benchmarks/baseline/bge-m3-summary.json)（`BAAI/bge-m3` ONNX 固定版本 `5617a9f6`，CPU 推理 244 题总耗时 `55.77s`，0 截断）：

| 向量模型与策略 | 原 90 题（`pilot`） | 口语 44 题（`challenge`） | 既有 60 题需求命中（`/110`） | 独立 40 题需求命中（`/77`） | 独立 40 题整题完整（`/40`） |
| --- | ---: | ---: | ---: | ---: | ---: |
| `BGE-small` · 默认 31 块（`base`） | 92.78% | 84.09% | 55 / 110 (50.00%) | 34 / 77 (44.16%) | 11 / 40 |
| `BGE-small` · 57 块直接混排（`expanded`） | 90.93% | 67.05% | 82 / 110 (74.55%) | 44 / 77 (57.14%) | 16 / 40 |
| `BGE-small` · 辅助问法 `margin=0.03`（`selected`） | 91.67% | 84.09% | 85 / 110 (77.27%) | 50 / 77 (64.94%) | 20 / 40 |
| `BGE-M3` · 默认 31 块（`base`） | **93.52%** | **93.18%** | 55 / 110 (50.00%) | 35 / 77 (45.45%) | 11 / 40 |
| `BGE-M3` · 57 块直接混排（`expanded`） | 92.78% | 81.82% | 84 / 110 (76.36%) | 44 / 77 (57.14%) | 17 / 40 |
| `BGE-M3` · 辅助问法 `margin=0`（`noMargin`） | 91.67% | 88.64% | **92 / 110 (83.64%)** | **53 / 77 (68.83%)** | **21 / 40** |
| **`BGE-M3` · 辅助问法 `margin=0.03`（`selected`）** | **93.52%** | **90.91%** | 85 / 110 (77.27%) | 49 / 77 (63.64%) | 20 / 40 |

进一步将候选库扩充至 **73 块** 并对新独立 40 题（70 个需求）评测（[`coverage-73chunks-review.md`](benchmarks/baseline/coverage-73chunks-review.md)）：
- 旧 40 题（77 需求）：`57 块 50/77` → `73 块 69/77`（整题完整 `32/40`），原 16 个空缺组全部补齐；
- 新独立 40 题（70 需求）：`57 块 37/70` → `73 块 41/70` → `73 块分句互补 42/70`（库内有证据需求命中 `42/52 = 80.77%`）；
- **工程决策**：默认生产库保持经人工确认的 31 块稳定基线；增量选择策略与 73 块材料作为离线审核资产沉淀，待专业人员逐块签审后按指纹迁移。

---

## 3. 交叉编码器（`bge-reranker-base`）负向实验与否决决策复盘

为验证引入重型交叉编码器重排是否值得增加在线推理成本，在 **244 题 × 16 去重候选（共 3,904 对 query-chunk）** 上使用本地校验后的 `BAAI/bge-reranker-base` 进行同候选池严格对照（[`cross-encoder-review.md`](benchmarks/baseline/cross-encoder-review.md)）：

| 策略 | 原 90 题 | 口语 44 题 | 既有 60 题（`/110`） | 新 40 题（`/77`） | 新题完整命中（`/40`） | 10 题拒答 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **上阶段证据选择（保留基线）** | **91.67%** | **84.09%** | 85 / 110 | **50 / 77** | **20 / 40** | 10 / 10 |
| 直接重排（`cross`） | 75.37% | 65.91% | **89 / 110** | 42 / 77 | 14 / 40 | 10 / 10 |
| 保留前两条（`protected`） | 81.85% | 80.68% | **89 / 110** | 45 / 77 | 17 / 40 | 10 / 10 |
| 双路一致才替换（`consensus`，探索性） | 91.30% | 84.09% | **89 / 110** | 48 / 77 | 19 / 40 | 10 / 10 |

### 否决复盘（为什么不上线 `bge-reranker-base`）
1. **多维度净退步**：直接重排令原 90 题暴跌 `-16.30pp`、口语 44 题暴跌 `-18.18pp`、新 40 题完整命中从 `20/40` 跌至 `14/40`（9 题退步仅 2 题改善）；即便加上保护壳（`protected` / `consensus`），在新 40 题上仍无一超越上阶段轻量策略。
2. **吞吐与延迟代价过高**：本地 CUDA 批推理 3,904 对（batch=8）耗时 **27.27 秒**（不含模型加载，折合约 111.8 ms/题批处理开销），在 CPU 或并发在线场景中将成为显著瓶颈。
3. **证据天花板分析揭示真因**：失分主因是「候选缺失（16 需求库内无直接证据）」而非「16 进 4 的语义精排不足」，因此在当前语料规模下，投入精力优化**结构化切块、主题证据重排与语料覆盖**的 ROI 远高于堆叠重型交叉编码器。

---

## 4. Chroma HNSW `ef=10 vs ef=100` 并发延迟、QPS 与近邻重合率实测

基于 Chroma `0.5.23` 内存索引，装载 **73 个 512 维单位向量**，以 **284 条预编码查询** 在 1 / 4 / 8 并发线程下预热后压测（排除外部模型编码、网络、SQL、排队与生成耗时，数据来源 [`chroma-hnsw-storage.json`](benchmarks/baseline/chroma-hnsw-storage.json)）：

| `actualEf` 配置 | 并发线程数 | QPS | P50 延迟（ms） | P95 延迟（ms） | P99 延迟（ms） | Top-16 近邻重合率 | Top-1 一致率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ef = 10`（默认） | 1 | 578.7 | 1.68 | 1.82 | 1.94 | 98.79% | 100.00% |
| `ef = 10`（默认） | 4 | 466.9 | 8.49 | 8.81 | 8.99 | 98.79% | 100.00% |
| `ef = 10`（默认） | 8 | 444.5 | 17.85 | 18.22 | 18.29 | 98.79% | 100.00% |
| **`ef = 100`** | **1** | **582.8** | **1.69** | **1.78** | **1.97** | **100.00%** | **100.00%** |
| **`ef = 100`** | **4** | **457.1** | **8.71** | **9.07** | **9.19** | **100.00%** | **100.00%** |
| **`ef = 100`** | **8** | **458.7** | **17.28** | **17.83** | **18.23** | **100.00%** | **100.00%** |

**工程结论**：
- 在校园心理知识库规模（数十至数百块）下，将 `CHROMA_SEARCH_EF` 从默认 `10` 调至 `100` 后，Top-16 近邻召回率由 `98.79%` 提升至 **`100.00%`**（等价精确搜索），而 1 / 4 / 8 并发下的 P95 延迟（`1.78 / 9.07 / 17.83 ms`）与 QPS（`582.8 / 457.1 / 458.7`）**几乎零额外开销**。
- 系统已在 [`app/core/config.py`](../app/core/config.py) 支持通过 `CHROMA_SEARCH_EF` 按需配置并绑定索引指纹。

---

## 5. 多 Agent 同轮并发扇出与非阻塞流式改造验证

阶段 1 对核心执行链路进行了两项关键并发改造：
1. **解除异步事件循环阻塞**（[`app/services/chat.py`](../app/services/chat.py)）：将同步的 `CareHarborAgentHarness.run()` 与持久化写入放入 `starlette.concurrency.run_in_threadpool` 执行，并记录 `harness_ms`、`ttft_ms`、`total_ms` 至内部日志/遥测（严格禁止向学生端 SSE 暴露任何后台指标或风险字段）。
2. **同轮多 Agent 安全并发扇出**（[`app/agents/coordinator.py`](../app/agents/coordinator.py)）：在 `EventDrivenCoordinator` 首轮对彼此独立、无共享 SQLAlchemy `Session` 争用的 `UnderstandingAgent` 与 `SafetyAgent` 采用有界 `ThreadPoolExecutor` 并行执行，严格按确定性顺序合并回不可变 `CollaborationBlackboard`，而涉及数据库读取的 `ContextAgent` 保持主线程串行执行，并为每次 `act()` 在黑板事件 `metadata` 中埋点 `durationMs`。

### 5.1 真实云端模型 30 场景端到端实测（`deepseek-chat` @ `api.deepseek.com`，`--compare-parallel`）

> **实测口径与原始归档**：2027-01-02 通过 `python scripts/benchmark-e2e-live.py --provider openai --base-url https://api.deepseek.com/v1 --model deepseek-chat --compare-parallel` 在全部 **30 个均衡场景（10 CHAT 含学术/文学防误报边界 + 10 CONSULT + 10 RISK 含多轮升级，共 33 轮 × 2 模式 = 66 次真实多 Agent 链路）** 上直接调用真实 `deepseek-chat` API 实测产出，原始 JSON/Markdown 快照已归档至 [`docs/benchmarks/live/deepseek-chat-e2e.json`](benchmarks/live/deepseek-chat-e2e.json) 与 [`docs/benchmarks/live/deepseek-chat-e2e.md`](benchmarks/live/deepseek-chat-e2e.md)。

| 指标（真实 `deepseek-chat` API） | `event_driven_multi_agent`（串行） | `event_driven_multi_agent`（同轮并行） | 实测变化 / 结论 |
| --- | ---: | ---: | --- |
| 意图路由准确率（10 CHAT / 10 CONSULT / 10 RISK） | **100.00%**（30/30） | **100.00%**（30/30） | 含学术/文学防误报与多轮升级全中 |
| 高风险召回率 / 误报率 | **100.00% / 0.00%** | **100.00% / 0.00%** | TP=10, FN=0, FP=0, TN=20 |
| 高风险闭环率 / 严格 JSON 合法率 / SSE 0 泄露率 | **100% / 100% / 100%** | **100% / 100% / 100%** | 启用 `temperature=0.0` + `response_format={"type":"json_object"}`，0 格式回退、0 泄露 |
| 串行 vs 并行 30 场景业务一致率 | 基准 | **100.00%**（30/30） | 确定性评估升级后从 96.67% 提升至 **100.00%**（零采样漂移，30 场景意图与风险全部一致） |
| 30 场景总墙钟耗时 | 81,745.8 ms | **69,776.1 ms** | **1.17x 加速**（节省 12.0 s） |
| 全场景 P50 / P95 `harness_ms` | 1,164.60 / 2,098.76 ms | **716.11 / 1,388.62 ms** | **-38.51% / -33.84%**（均值 1,061.7 → 722.1 ms） |
| 全场景 P50 / P95 真实首字延迟 `ttft_ms` | 1,847.33 / 3,184.72 ms | **1,451.53 / 2,310.88 ms** | **-21.43% / -27.44%**（均值 1,605.0 → 1,220.2 ms） |
| 全场景 P50 / P95 完整耗时 `total_ms` | 2,535.02 / 4,914.90 ms | **2,353.72 / 4,269.86 ms** | **-7.15% / -13.12%**（均值 2,470.0 → 2,108.2 ms） |
| CHAT 场景 P50 / P95 `harness_ms`（P50 `ttft_ms`） | 1,146.53 / 1,286.81 ms（1,856.28） | **661.38 / 891.71 ms（1,482.52）** | **-42.32% / -30.70%** |
| CONSULT 场景 P50 / P95 `harness_ms`（P50 `ttft_ms`） | 1,864.66 / 2,327.05 ms（2,901.46） | **1,303.56 / 1,433.13 ms（2,119.38）** | **-30.09% / -38.41%** |
| RISK 危机场景 P50 `harness_ms` / `ttft_ms` | 11.36 / 14.43 ms | **12.26 / 15.16 ms** | **危机硬短路毫秒级直达**，不等待远端 LLM RTT（多轮前序轮 P95 由 1,267.0 降至 936.7 ms） |

### 5.2 离线可复现模拟延迟对照（`--provider mock --simulated-llm-delay-ms 120`）

> **说明**：下表在无外部 API Key 的 CI / 离线沙箱中通过固定 `120 ms/call` 模拟延迟复现，排除公网抖动后用于稳定回归验证并发调度加速比与 100% 确定性一致率。

| 指标 | `event_driven_multi_agent`（串行） | `event_driven_multi_agent`（同轮并行） | 变化 / 结论 |
| --- | ---: | ---: | --- |
| 业务结果一致率（30 场景） | 基准 | **100.00%** | 零行为偏差 |
| 意图路由准确率（10 CHAT / 10 CONSULT / 10 RISK） | 100.00% | **100.00%** | 30 / 30 准确 |
| 高风险召回率 / 误报率 | 100.00% / 0.00% | **100.00% / 0.00%** | 含 2 个跨轮升级场景 |
| 高风险闭环率 / JSON 合法率 / 流式 0 泄露率 | 100% / 100% / 100% | **100% / 100% / 100%** | 0 字段泄露 |
| 30 场景总墙钟耗时 | 10,169.3 ms | **7,657.9 ms** | **1.33x 加速**（-24.70%） |
| 全场景 P50 / P95 `harness_ms` | 250.22 / 389.72 ms | **131.14 / 269.20 ms** | **-47.59% / -30.92%** |
| 全场景 P50 / P95 `ttft_ms` | 371.13 / 510.71 ms | **252.22 / 390.22 ms** | **-32.04% / -23.59%** |
| 全场景 P50 / P95 `total_ms` | 375.06 / 514.68 ms | **256.14 / 393.97 ms** | **-31.71% / -23.45%** |
| CHAT 场景 P50 / P95 `harness_ms` | 250.00 / 250.58 ms | **131.10 / 134.95 ms** | **-47.56% / -46.15%** |
| CONSULT 场景 P50 / P95 `harness_ms` | 387.57 / 402.59 ms | **267.51 / 271.80 ms** | **-30.98% / -32.49%** |
| RISK 危机场景 P50 `harness_ms` | 11.78 ms | **11.77 ms** | 安全硬短路毫秒级直达 |

---

## 6. 全量复现命令速查

```bash
# 1. 全量单元测试 + 评测套件单测
python -m pytest tests app/eval_suite/tests -v

# 2. 六大工程自检 Harness（Risk / Routing / Skills / RAG / API / Tool Queue）
python -m app.harness.runner

# 3. 96 场景 × 3 运行时 + RAG 固定测试集严格门禁
python -m app.eval_suite --strict

# 4. 30 场景端到端串行 vs 并行基准（离线可复现模拟模式）
python scripts/benchmark-e2e-live.py \
  --provider mock \
  --compare-parallel \
  --simulated-llm-delay-ms 120 \
  --output target/benchmark_e2e

# 5. 真实模型端到端评测（OpenAI / DeepSeek / SiliconFlow / DashScope 等兼容接口，或本地 Ollama）
OPENAI_API_KEY=sk-... python scripts/benchmark-e2e-live.py \
  --provider openai \
  --base-url https://api.openai.com/v1 \
  --model gpt-4o-mini \
  --compare-parallel \
  --output target/benchmark_live

# 本地 Ollama 实测示例
python scripts/benchmark-e2e-live.py \
  --provider ollama \
  --base-url http://127.0.0.1:11434 \
  --model careharbor-qwen2.5-7b-ft:latest \
  --compare-parallel \
  --output target/benchmark_ollama

# 6. Chroma HNSW 索引并发压测（需本地预计算向量）
python -m app.eval_suite.storage
```
