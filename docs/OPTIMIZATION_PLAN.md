# CareHarbor（心港）全阶段工程优化实施计划（Remote Agents 执行任务书）

> **执行边界**：
> - 本项目已统一更名为 **CareHarbor（心港）**，全仓禁止出现旧项目名。
> - 按用户明确要求，执行 **全部工程与展示优化阶段（阶段 1–4）**，**不需要编写或生成个人简历文件**。
> - 严禁将真实 API Key、`.env`、`.db`、`.xlsx`、`target/` 或大模型权重文件提交到 Git。
> - 所有改动完成后必须确保 `pytest tests`、`pytest app/eval_suite/tests`、`python -m app.harness.runner`、`python -m app.eval_suite --strict`、`python -m compileall app tests` **全部 100% 绿灯通过**，并按逻辑分阶段或清晰提交后推送至远程仓库 `main` 分支。

---

## 阶段 1：P0 工程止血、异步非阻塞改造与多 Agent 同轮并发

### 1.1 修复 `app/harness/runner.py` 自检隔离问题
- 在 `configure_environment()` 中显式设置 `os.environ["KNOWLEDGE_CONFIDENCE_ENABLED"] = "false"`，防止宿主机 `.env` 开启概率校准后因语料指纹变动导致离线 Mock Harness 误报 `0.000`；清理重复的 `ALERT_EMAIL_DELIVERY_MODE` 赋值。
- 保证 `python -m app.harness.runner` 全部 6 项套件（Risk Safety / Agent Routing / Standard Skills / RAG / API / Tool Queue）稳定 `PASS`。

### 1.2 增强 `app/services/ai.py` 客户端健壮性与调用遥测
- 对 `openai_base_url` 和 `ollama_base_url` 统一执行 `.rstrip("/")` 归一化，避免双斜杠拼接。
- 在 `_openai_stream` 中兼容末尾 usage-only chunk 或空 `choices` 列表（`choices = data.get("choices") or []`），防止 `IndexError`。
- 为 `_openai()` 增加可配置的有限指数退避重试（默认 `ai_max_retries=2`，针对 HTTP `429 / 500 / 502 / 503 / 504` 与网络超时/传输错误，测试可控退避间隔避免拖慢单测）。
- 记录单次模型调用的 `latency_ms`、provider/model 与可选 `usage`（若服务端未返回则记录估算字符/token 数），保持既有 `AiClient.complete` / `AiClient.stream` 接口 100% 向后兼容。

### 1.3 解除 `app/services/chat.py` 异步事件循环阻塞
- 在 `ChatService.stream_chat()` 中将同步的 `self.agent_harness.run(user, request)` 放入 `starlette.concurrency.run_in_threadpool` 执行，避免同步 LLM / Embedding / DB / Chroma IO 阻塞 FastAPI/Uvicorn 事件循环。
- 记录 `harness_ms`、`ttft_ms`、`total_ms` 至日志/内部遥测（**绝对禁止**通过 SSE 向学生端浏览器泄露任何后台风险指标、分数或标签）。

### 1.4 `app/agents/coordinator.py` 同轮多 Agent 安全并发扇出 + 耗时埋点
- 在 `app/core/config.py` 新增配置：
  - `agent_parallel_claims_enabled: bool = True`
  - `demo_quick_login: bool = False`
  - `ai_max_retries: int = 2`
- 在 `EventDrivenCoordinator.run()` 中：
  - 为每次 Agent `act()` 记录 `durationMs` 到事件 `metadata`；
  - 当同一轮有多个可并行认领的候选任务（例如首轮 `UnderstandingAgent` + `SafetyAgent` 且彼此不冲突，注意共享 SQLAlchemy `Session` 不可跨线程直接并发操作 DB，若涉及 DB 读取的 `ContextAgent` 须串行或隔离执行）且 `agent_parallel_claims_enabled=True` 时，采用有界 `ThreadPoolExecutor` 并行执行纯推理/独立任务，然后严格按确定性顺序把 `AgentTurnResult` 合并回不可变 `CollaborationBlackboard`，保证行为与 `custom` / `langgraph` Runtime **100% 一致**。

---

## 阶段 2：管理员端全链路可观测性面板 + 风险个案真闭环

### 2.1 补齐管理后台写接口与演示探针（`app/api/routes.py` & `app/schemas/dtos.py`）
全部管理端点必须使用 `Depends(require_admin)` 鉴权，并补充对应单元测试：
1. `POST /api/admin/cases/{case_id}/ack`：接收 `CaseAckRequest(note: str = "")`，调用 `ToolOrchestrationService.acknowledge_case(case_id, admin.username, req.note)`，返回更新后的 `RiskCaseResponse`（找不到个案返回 404）。
2. `POST /api/admin/cases/{case_id}/notes`：接收 `CaseNoteCreateRequest(note: str = Field(min_length=1, max_length=2000))`，调用 `ToolOrchestrationService.add_case_note(case_id, admin.username, req.note)`，返回 `CaseNoteResponse`。
3. `POST /api/admin/dead-letters/{dlq_id}/retry`：查出死信记录关联的 `ToolJob`（或同报告新建待执行任务），将其重置为 `PENDING`、`attempts=0`、`run_after=utcnow()`、`last_error=""` 重新入队，并写入 `ToolAuditRecord` 审计日志，返回最新 `ToolJobResponse`。
4. `GET /api/admin/excel/download`：验证 `settings.excel_path` 存在后通过 `FileResponse` 安全提供 `.xlsx` 风险台账下载（不存在则返回 404）。
5. `GET /config`（静态探针，返回 `{"status": "ok", "app": "CareHarbor", "version": "0.1.0"}`）与 `GET /api/demo/info`（仅当 `DEMO_QUICK_LOGIN=true` 且非 `production` 环境时返回演示账号，默认关闭；生产环境强制禁用）。

### 2.2 升级管理员端 UI（`app/static/admin.html`, `admin.js`, `styles.css`）
在保持现有干净视觉语言（无额外前端构建工具依赖，纯原生 HTML/CSS/JS）的前提下，改造为 **4 个清晰可切换标签页**：
1. **个案闭环与报告（Cases & Reports）**：
   - 每个风险个案支持：展示/刷新历史跟进记录（`GET /api/admin/cases/{id}/notes`）、一键点击 **「确认接手」**（`POST /ack`）、表单输入并提交 **新增跟进记录**（`POST /notes`）；
   - 工具栏提供 **「下载 Excel 台账」**（通过 `fetch` 带 Bearer Token 下载 Blob，避免裸链接鉴权失败）；
   - 保留点击心理报告查看只读会话档案功能。
2. **Agent 协作与 Trace 回放（Agent Traces）**：
   - 顶部展示 `/api/agent/status` 中的活跃编排框架、5 个 Agent 角色卡片与 7 个标准 Skills 清单；
   - 列表展示 `/api/admin/agent-traces`，点击任意记录展开详情抽屉/面板：
     - **PII 脱敏前后对比**（`originalInput` vs `sanitizedInput`）；
     - **Agent 步进/黑板事件时间线**（展示 actor、action/type、耗时 `durationMs`、artifact、是否触发 `SAFETY_OVERRIDE`）；
     - **RAG 召回证据列表**（文档来源、分块文本、得分）；
     - **心理评估 JSON**（意图、风险等级、情绪标签、分数、置信度、摘要）。
3. **工具治理与队列运维（Tool Outbox & Audit）**：
   - 分区展示 `/api/admin/tool-jobs`（依赖链、重试进度、状态）、`/api/admin/tool-audits`（策略 `AUTHORIZED` / `BLOCKED` 原因）、`/api/admin/dead-letters`（每条死信附带 **「重试入队」** 按钮）。
4. **RAG 知识库与检索状态（Knowledge Base）**：
   - 保留文件上传入库、重建向量索引、备份快照；
   - 将 `/api/admin/knowledge/status` 完整指标（检索链路说明、DB 分块数、向量分块数、Embedding Provider/Model/Endpoint、向量健康状态、是否强制要求向量）以结构化卡片呈现。

### 2.3 登录页演示入口合入（`app/static/index.html`, `app.js`）
- 读取 `/api/demo/info`：仅当 `enabled === true` 时显示 **「一键体验学生端」** 和 **「一键体验管理员端」** 按钮，实现主仓与在线演示仓 100% 同源。

---

## 阶段 3：端到端基准评测脚本与评测白皮书沉淀

### 3.1 新增 `scripts/benchmark-e2e-live.py`
- 编写面向真实模型与离线 Mock 双模式的端到端基准评测脚本（支持 `--provider mock|openai|ollama`、`--compare-parallel`、`--output`）：
  - 构造 **30 条代表性端到端场景**（10 条 `CHAT` + 10 条 `CONSULT` + 10 条 `RISK`，含多轮升级与高危误触边界句）；
  - 测量并输出 Markdown + JSON 报告：
    1. 意图路由准确率、高风险召回率、误报率、JSON 解析合法率、流式防泄露 0 泄露率；
    2. `event_driven_multi_agent` **串行 vs 同轮并行扇出** 的延迟对比（P50 / P95 `harness_ms`、`ttft_ms`、`total_ms`）；
    3. 当环境配置了真实 `OPENAI_API_KEY`（或 `--compare-ollama` 且 Ollama 可达）时运行真实端到端测试；在无外部 Key 的离线沙箱中亦可通过 `--provider mock --simulated-llm-delay-ms 120` 可复现地验证并行扇出加速与全链路指标。
- 在云端执行离线验证模式产出可复现基准样例，并在文档中清楚标注离线模拟与真实 API 模式的边界。

### 3.2 新增 `docs/BENCHMARKS.md`
- 基于仓库内已保留的真实历史实验快照 `docs/benchmarks/baseline/`（`dense-bge-small-benchmark.md`、`selection-review.md`、`cross-encoder-review.md`、`coverage-73chunks-review.md`、`chroma-hnsw-storage.json`、`bge-m3-summary.json`）与本轮最新 `app.eval_suite --strict` / `benchmark-e2e-live.py` 结果，整理成一份结构清晰、实事求是、附带完整复现命令的技术评测白皮书，涵盖：
  1. 96 场景 × 3 Runtime（`custom` / `langgraph` / `event_driven_multi_agent`）100% 业务一致率与安全回归；
  2. RAG 检索消融演进（`BM25` → `staticRRF` → `adaptiveRRF` → `topicRRF + guarded` → `BGE-M3` 增量选择）；
  3. 交叉编码器（`bge-reranker-base`）上线评审负向实验与否决决策复盘；
  4. Chroma HNSW `ef=10 vs ef=100` 并发延迟、QPS 与近邻重合率实测表；
  5. 多 Agent 同轮并发扇出与非阻塞流式改造验证。

---

## 阶段 4：高质量开源展示、CI 强化与容器/创空间一键部署就绪

### 4.1 强化 `.github/workflows/test.yml`
- CI 增加 `pytest app/eval_suite/tests -q` 与 `python -m app.harness.runner`，确保每次提交同时通过：
  - `pytest tests`（原 52 项 + 新增全部单测）
  - `pytest app/eval_suite/tests`（12 个评测套件测试文件）
  - `python -m app.harness.runner`（6/6 全部 PASS）
  - `python -m app.eval_suite --strict`（7/7 门禁全 PASS）

### 4.2 统一在线演示部署文件（`run_studio.py` + `Dockerfile`）
- 在仓库根目录补充 `run_studio.py`（支持 7860 端口一键单容器启动、SQLite 零外部依赖、自动随机密钥、无 Key 时优雅降级 Mock/BM25），同时保持原有 `docker-compose.yml`（MySQL + Redis + FastAPI 全栈生产形态）完整可用。

### 4.3 重写顶层 `README.md`
- 打造高信息密度开源项目首页：
  - 顶部技术栈与 CI 徽章；
  - 清晰的 **Mermaid 全链路系统架构图**（双端隔离门户 → Harness 幂等与脱敏 → 多 Agent 黑板/LangGraph 编排 → 混合 RAG 与拒答门禁 → Outbox + MCP 工具治理）；
  - 核心实测评测摘要表（直链 `docs/BENCHMARKS.md`）；
  - 30 秒 Docker / 本地启动指南、环境变量说明与安全合规边界声明。

---

## 最终验收清单（完成前必须逐项验证）

1. `python -m pytest tests app/eval_suite/tests -v` — 全部通过（0 failed）
2. `python -m app.harness.runner` — 6/6 全部 PASS
3. `python -m app.eval_suite --strict` — 7/7 门禁全部 PASS
4. `python -m compileall app tests` — 零语法错误
5. 全仓检查无旧名残留、无真实 API Key / `.env` / 大权重文件进入 `git status`
6. 提交并 `git push` 到 `origin main`，在最终回复中总结所有改动、测试数据与验证命令
