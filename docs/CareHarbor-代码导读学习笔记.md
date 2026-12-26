# CareHarbor Python 代码导读与学习笔记

> 本文基于对 `app/` 全部源码的逐行阅读写成，从程序入口开始，按"一次学生聊天请求"的完整生命周期串讲所有模块的实现细节与用到技术。适合用来学习这个项目、准备面试讲解。
>
> 注意：仓库里另有一份 `docs/CareHarbor-实现流程详解.md`，本文是独立的代码导读，两者可对照阅读。

---

## 目录

1. [项目一句话 & 技术栈总览](#1-项目一句话--技术栈总览)
2. [程序入口：main.py 启动流程](#2-程序入口mainpy-启动流程)
3. [API 层：路由与认证](#3-api-层路由与认证)
4. [核心链路总览：一次聊天请求的完整生命周期](#4-核心链路总览一次聊天请求的完整生命周期)
5. [三种 Agent Runtime 与工厂切换](#5-三种-agent-runtime-与工厂切换)
6. [重点精读：事件驱动多 Agent 系统（默认框架）](#6-重点精读事件驱动多-agent-系统默认框架)
7. [LangGraph Runtime 与自研兜底 Runtime](#7-langgraph-runtime-与自研兜底-runtime)
8. [Harness：Agent 之外的业务编排层](#8-harnessagent-之外的业务编排层)
9. [RAG 全链路：切块 → 向量 → BM25 → 融合 → Rerank → 扩展](#9-rag-全链路切块--向量--bm25--融合--rerank--扩展)
10. [记忆体系：Redis 短期记忆 + MySQL 回填 + 压缩摘要 + Agent 私有记忆](#10-记忆体系redis-短期记忆--mysql-回填--压缩摘要--agent-私有记忆)
11. [风险评估：三层兜底策略](#11-风险评估三层兜底策略)
12. [AI 客户端：多 Provider + SSE 流式 + Mock](#12-ai-客户端多-provider--sse-流式--mock)
13. [工具队列：异步化、依赖编排、限流、重试、死信、审计](#13-工具队列异步化依赖编排限流重试死信审计)
14. [MCP 工具服务](#14-mcp-工具服务)
15. [Skill 系统：SKILL.md 动态加载](#15-skill-系统skillmd-动态加载)
16. [数据模型与配置](#16-数据模型与配置)
17. [评测与测试体系](#17-评测与测试体系)
18. [技术亮点清单 & 面试可讲的点](#18-技术亮点清单--面试可讲的点)
19. [诚实的短板分析（面试官会挑战的地方）](#19-诚实的短板分析面试官会挑战的地方)

---

## 1. 项目一句话 & 技术栈总览

**CareHarbor 是一个校园心理支持聊天系统**：学生通过网页（SSE 流式）聊天，后端用多 Agent 工作流处理每轮对话 —— 普通闲聊直接回答；心理咨询问题走 RAG 检索增强 + 风险评估；中高风险生成后台心理报告，高风险再进入「Excel 台账 → 风险个案 → 预警邮件」的工具闭环。管理员通过另一套 API 查看报告、个案、trace、工具任务。

| 层 | 技术 | 代码位置 |
| --- | --- | --- |
| Web 框架 | FastAPI + Uvicorn (ASGI) | `app/main.py`、`app/api/routes.py` |
| 认证 | HTTP Basic Auth（手写依赖注入） | `app/core/security.py` |
| ORM/数据库 | SQLAlchemy 2.0（Mapped/mapped_column 新式声明）+ PyMySQL | `app/core/database.py`、`app/models/entities.py` |
| 短期记忆 | Redis（list + TTL + pipeline） | `app/services/memory.py` |
| 配置 | pydantic-settings + `.env` + `@lru_cache` | `app/core/config.py` |
| Agent 编排 | 三套可切换 runtime：事件驱动黑板（默认）/ LangGraph / 自研有限循环 | `app/agents/` |
| LLM 接入 | Ollama（本地微调 GGUF）/ OpenAI-compatible / Mock，httpx 同步+异步 | `app/services/ai.py` |
| RAG | Chroma 持久向量库 + OpenAI embedding + 手写 BM25 + 分数融合 + 本地 rerank | `app/services/knowledge.py`、`vector_store.py` |
| 流式输出 | Server-Sent Events（`StreamingResponse`） | `app/services/chat.py` |
| 工具协议 | MCP（FastMCP server + stdio client） | `app/mcp_tools/server.py`、`app/services/mcp_client.py` |
| 异步任务 | 自研 DB 队列 + ThreadPoolExecutor + 令牌限流 + 死信 | `app/services/tool_queue.py` |
| 文档处理 | pypdf（PDF 解析）、openpyxl（Excel 台账） | `knowledge.py`、`tools.py` |
| 预警 | smtplib（SSL/TLS 双模式） | `app/services/tools.py` |
| 测试 | unittest 标准库 + 自研 Harness 验收 | `tests/`、`app/harness/runner.py` |
| 评测 | RAG 检索评测（Recall@K / MRR / NDCG / HitRate） | `app/rag_eval/runner.py` |

---

## 2. 程序入口：main.py 启动流程

`app/main.py` 只有 48 行，但把启动时的所有事情都安排好了：

```python
def create_app() -> FastAPI:
    app = FastAPI(title="CareHarbor Python", version="0.1.0")

    @app.middleware("http")
    async def no_cache_frontend_assets(request, call_next): ...

    @app.on_event("startup")
    def startup() -> None:
        create_schema()            # ① SQLAlchemy 建表（Base.metadata.create_all）
        db = SessionLocal()
        seed_data(db)              # ② 种子数据：内置账号 + 内置知识库
        worker = get_tool_queue_worker(get_settings())
        worker.start()             # ③ 启动后台工具队列 worker（守护线程）
        app.state.tool_queue_worker = worker

    @app.on_event("shutdown")
    def shutdown(): ...            # ④ 优雅停机：停 worker、关线程池

    app.include_router(router)     # ⑤ 注册 API 路由
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")  # ⑥ 静态前端
    return app

app = create_app()   # uvicorn app.main:app 加载这个模块级实例
```

**启动流程细节：**

1. **建表**：`create_schema()` 用 SQLAlchemy 的 `Base.metadata.create_all(bind=engine)` 按实体类自动建表（MySQL 或 SQLite）。没有用 Alembic 迁移，靠 `create_all` 的幂等性（存在即跳过）。
2. **种子数据**（`app/core/bootstrap.py::seed_data`）：
   - 若 `user_accounts` 表为空，创建 `admin/admin123`（ROLE_ADMIN）和 `student/student123`（ROLE_USER）两个账号，密码用 **SHA256 哈希** 存储（`hash_password`），校验时用 `hmac.compare_digest` 防时序攻击。
   - 扫描 `app/knowledge/*.md`（11 个内置心理知识文档），逐个调用 `KnowledgeService.ensure_source()`：**先对比该 source 已入库分块与重新切块的结果是否一致，不一致才重新 ingest** —— 这实现了"知识库文档变了，重启自动刷新；没变，重启不重复入库"的幂等同步。
3. **工具队列 worker**：单例 `ToolQueueWorker`，启动时先把数据库里遗留的 `RUNNING` 状态任务重置为 `PENDING`（**服务崩溃恢复**），然后起一个守护线程做轮询分发（详见第 13 节）。
4. **中间件**：给 `/`、`.html`、`.js`、`.css` 响应加 `Cache-Control: no-store`，保证前端改版立即生效。
5. **路由挂载顺序**：API router 先挂，`/` 静态目录后挂 —— API 路径优先于静态文件匹配。

配置读取用的是 `pydantic-settings` 的 `BaseSettings`：所有配置项都是带默认值的类字段，自动从 `.env` 和环境变量读取（大小写不敏感），`get_settings()` 用 `@lru_cache` 保证全局单例。

---

## 3. API 层：路由与认证

`app/api/routes.py` 一个 `APIRouter` 定义了全部 HTTP 接口：

**学生端：**

- `GET /api/profile` —— 当前用户信息
- `POST /api/chat/stream` —— SSE 流式聊天（核心，下面详讲）
- `GET /api/agent/status` —— 返回当前 Agent 框架状态（provider、模型、`agentFramework.active`、5 个 Agent 的就绪状态、loop 类型、协作模式描述）
- `GET /api/reports/me` —— 学生自己的后台报告

**管理员端（全部经 `require_admin` 依赖守卫）：**
- 报告、Excel 台账记录、预警记录、风险个案、个案备注、工具任务、死信、Agent trace、工具审计、会话回放
- 知识库管理：`POST /api/admin/knowledge`（文本入库）、`POST /api/admin/knowledge/file`（MD/TXT/PDF 文件上传入库）、`GET status`、`POST rebuild-vector`（重建向量索引）、`POST backup`（Chroma 快照）

**认证实现**（`app/core/security.py`）是纯手写的 FastAPI 依赖注入链，没有用 `fastapi.security` 工具类：

```python
def current_user(request, db) -> UserAccount:
    username, password = _credentials(request)      # 解析 Authorization: Basic xxx
    user = db.query(UserAccount).filter(...).first()
    if user is None or not verify_password(password, user.password_hash):
        raise HTTPException(401, ...)
    return user

def require_admin(user = Depends(current_user)) -> UserAccount:   # 依赖叠加
    if "ROLE_ADMIN" not in user.roles:
        raise HTTPException(403, "Admin role required")
```

- `_credentials` 手动 `base64.b64decode`，按第一个 `:` 切分用户名密码（允许密码含冒号）。
- 角色存在 `roles_csv` 字段（逗号分隔），实体上用 `@property roles` 做 list ↔ csv 转换。
- **两个依赖函数叠加**实现"必须登录"与"必须管理员"两种守卫，路由函数只用 `Annotated[UserAccount, Depends(current_user)]` 注入用户。
- 业务级权限：`POST /api/chat/stream` 里额外判断管理员账号**禁止发起学生对话**（角色隔离，防止管理员消息污染学生数据）。

---

## 4. 核心链路总览：一次聊天请求的完整生命周期

这是整个项目最核心的一条线，把所有模块串起来：

```text
POST /api/chat/stream (Basic Auth)
 │
 ▼
routes.chat_stream()  ── 管理员拒绝；构造 ChatService(db, settings)
 │
 ▼
ChatService.stream_chat()  ── async generator，逐步 yield SSE 事件
 │
 ├─① CareHarborAgentHarness.run(user, request)      【同步、阻塞执行完整 Agent 流程】
 │    ├─ PrivacySanitizer.sanitize(original)        # 手机号/邮箱/身份证 → [已脱敏]
 │    ├─ _resolve_session()                         # sessionId 存在则校验归属，否则新建 ChatSession
 │    ├─ create_agent_runtime(db, settings).run()   # ★ 多 Agent 编排（第 5/6/7 节）
 │    ├─ save_message(USER)                         # 原文写 MySQL + Redis 短期记忆
 │    ├─ _create_report()                           # intent≠CHAT 时写 psychological_reports
 │    └─ AgentTraceService.save_run()               # 完整 trace 落库（agent_run_traces）
 │
 ├─② yield sse("meta", {sessionId})                 # 先发会话 ID 给前端
 │
 ├─③ async for token in ai.stream(response_messages)  # ★ 真正调 LLM 生成回复
 │      yield sse("token", {content})               #   每个 token 一条 SSE
 │
 ├─④ save_assistant_message()                       # 拼接完整回复，写 MySQL + Redis
 │
 ├─⑤ await harness.dispatch_tools(tool_plan)        # 后处理（不阻塞已发出的流）
 │      ├─ tool_queue_enabled → ToolQueueService.enqueue_report()  # 写 tool_jobs 表
 │      └─ 否则 → CareHarborMcpToolClient.handle_report()          # 直接起 MCP 子进程调用
 │
 └─⑥ yield sse("done")                              # 结束事件
      （任意异常 → yield sse("error") 并打日志，不断流）
```

**几个值得注意的设计细节：**

- **SSE 格式是手拼的**：`f"event: {event}\ndata: {json.dumps(...)}\n\n"`，配合 `StreamingResponse(media_type="text/event-stream")`。事件分 `meta` / `token` / `done` / `error` 四种，前端 `EventSource` 或 fetch 流按事件名分发。
- **生成回复的 LLM 调用与 Agent 编排是分离的**：Agent runtime 产出的是 `response_messages`（一组 prompt 消息，不是最终文本），真正的模型生成在 `ai.stream()` 里做一次，这样流式 token 只走一条通道。
- **消息持久化时机**：用户消息在 Agent 跑完后才写库（因为要等 `session` 解析出来）；助手消息在**流结束后**拼完整文本写库；两处都会同步 append 到 Redis 短期记忆。
- **报告与工具解耦**：报告写库在流式响应**之前**（保证不丢），Excel/个案/预警通过工具队列在响应**之后**异步做 —— 学生端延迟不被后处理拖累。
- **异常兜底**：整条链路任何异常都被捕获并转成一条 `error` SSE 事件，前端能看到失败原因而不是连接中断。

---

## 5. 三种 Agent Runtime 与工厂切换

`app/agents/factory.py` 是 Agent 框架的工厂 + 状态上报：

```python
def create_agent_runtime(db, settings) -> AgentRuntimeService:
    if wants_event_driven(settings):        # agent_framework ∈ {event_driven_multi_agent, multi_agent, actors}
        return EventDrivenAgentRuntimeService(db, settings)
    if wants_langgraph(settings) and langgraph_available():   # langgraph 且依赖已安装
        return LangGraphAgentRuntimeService(db, settings)
    return AgentRuntimeService(db, settings)                  # 自研有限循环兜底
```

- 配置项 `agent_framework` **默认是 `event_driven_multi_agent`**（`config.py` 第 8 行）—— 注意 README 还在讲 LangGraph，代码已经演进了。
- `langgraph_available()` 用 `importlib.util.find_spec("langgraph")` 探测依赖是否安装，**不装 LangGraph 也能跑**。
- `agent_framework_status()` 同时给 `/api/agent/status` 提供 `requested / active / fallback`，前端能展示"请求的框架 vs 实际生效的框架"。

三套 runtime 的共同契约是基类 `AgentRuntimeService` 定义的 `run(user, session, original_input, model_input) -> AgentRunResult`。`AgentRunResult` 携带：intent、risk_level、assessment、retrieved_knowledge、**response_messages（prompt 而非最终答案）**、steps（步骤 trace）、memory_brief，以及事件驱动框架额外的 collaboration_events / tasks / artifacts。

| | 事件驱动黑板（默认） | LangGraph | 自研兜底 |
| --- | --- | --- | --- |
| 调度方式 | claim-based：Agent 主动认领黑板上的开放任务 | controller 条件边路由 | 固定顺序 for 循环 |
| Agent 数 | 4 worker + 1 coordinator | 6 节点 | 6 个方法 |
| 状态载体 | 不可变 `CollaborationBlackboard` | `AgentContext` dataclass（可变） | 同左 |
| 终止条件 | 预算耗尽 / final accepted | max_steps=8 | max_steps=8 |
| 定位 | 体现多 Agent 架构设计能力 | 展示框架集成能力 | 无依赖也能跑通业务 |

---

## 6. 重点精读：事件驱动多 Agent 系统（默认框架）

这是项目最有含金量的部分，涉及 5 个文件：`events.py`（数据结构）、`registry.py`（Agent 协议）、`autonomous.py`（4 个 worker Agent）、`coordinator.py`（调度器）、`event_driven_runtime.py`（组装层）。

### 6.1 黑板模式数据结构（events.py）

核心思想是 **Blackboard 协作模式 + Actor 式认领**，全程**无固定工作流**：

- `CollaborationBlackboard`（`@dataclass(frozen=True)`）—— **不可变共享状态**。任何修改（`add_task` / `send_message` / `add_artifact` / `append_event`）都返回新实例（`dataclasses.replace`），旧黑板永远不变。这带来两个性质：
  1. **append-only**：事件流、消息流、artifact 流只增不删，天然可审计（每个 artifact 有唯一 id、owner、confidence）；
  2. **时间旅行友好**：可以拿任意时刻的黑板快照回放（测试 `test_blackboard_is_append_only` 专门验证了这一点）。
- `AgentTask`（frozen dataclass）：id、priority（LOW→CRITICAL 四级）、`required_capabilities`（能力需求集合）、`claimed_by`（认领者元组，**允许多次认领**）、status（OPEN/CLAIMED/BLOCKED/CLOSED）。`claim()` / `reopen()` / `close()` 都是返回新实例的纯函数。
- `AgentArtifact`：Agent 的产出物，`kind` 有 `intent` / `risk` / `context` / `response_proposal` / `safety_review` / `critique`；payload 是 dict，带 `confidence` 浮点分。
- `AgentMessage`：点对点消息（sender → recipient，`recipient="*"` 表示广播），带 kind（PROPOSAL / REVIEW_REQUEST / CONTEXT_READY / SAFETY_ASSESSMENT）。
- `AgentEvent`：事件溯源流。事件类型枚举覆盖完整生命周期：`TURN_STARTED → TASK_CREATED → TASK_CLAIMED → ARTIFACT_PUBLISHED → CRITIQUE_PUBLISHED → REVISION_REQUESTED → SAFETY_OVERRIDE → FINAL_ACCEPTED → BUDGET_EXHAUSTED`。
- `AgentTurnResult`：单个 Agent 执行一次的返回值（messages + artifacts + tasks(可派生新任务) + events + close_task），由 `board.apply_turn_result()` 统一合并回黑板。

### 6.2 Agent 协议与注册表（registry.py）

```python
class AutonomousAgent(Protocol):          # 结构化鸭子类型，无需继承
    profile: AgentProfile
    def decide(self, task, board) -> AgentDecision: ...
    def act(self, task, board) -> AgentTurnResult: ...
```

- ​                                                                         `AgentProfile` 是每个 Agent 的"身份证"：name、**capabilities（能力集合）**、system_prompt、memory_policy、**model_profile（独立模型配置）**、**tool_permissions（工具白名单）** —— 这四项就是 `/api/agent/status` 里宣传的 "agent isolation"（prompt / memory / model / tools 四维隔离）。
- `AgentRegistry.candidate_decisions_for(task, board)`：
  1. 先按 `required_capabilities ⊆ agent.capabilities` 过滤（能力匹配）；
  2. 逐个调 `agent.decide(task, board)`，Agent 自己判断"这个任务我该不该接、多大把握"；
  3. 按 confidence 降序返回候选。
- 用 `Protocol` 而非抽象基类，测试里的 `DemoAgent` 不用继承就能参与调度。

### 6.3 四个 Worker Agent（autonomous.py）

所有 Agent 继承 `BaseAutonomousAgent`，共享：
- `client()`：从 `AgentModelRegistry` 拿**该 Agent 专属的 LLM 客户端**（可给 SafetyAgent 配小模型、给 ResponseAgent 配大模型，`agent_models.py` 按别名读 `agent_model_<alias>_provider/model/temperature/max_tokens` 配置）；
- `private_memory()` / `remember()`：**每 Agent 独立 Redis key**（`agent:{name}:{sessionId}`），Agent 有自己的记忆流水。

**UnderstandingAgent（理解）**
- `decide`：黑板还没有 `intent` artifact 且任务是 root/understanding 类 → 认领（confidence 0.82）。
- `act`：三层意图分类 —— ① 高风险词硬命中直接 RISK；② 命中通用任务词（编程/作业/天气…）且无咨询词 → CHAT（省一次 LLM 调用）；③ 否则调 LLM 意图分类器（`PromptTemplates.intent_prompt`，只输出 CHAT/CONSULT/RISK 之一），失败兜底回关键词。产出 `intent` artifact + 广播 PROPOSAL 消息 + 写私有记忆。

**SafetyAgent（安全，双职责）**
- `decide` 的两个触发条件：① 出现了新的 `response_proposal` 但还没有对应它的 `safety_review`（比对 `responseArtifactId`）→ 要审查；② 还没有 `risk` artifact → 要独立评估。高风险词命中时 confidence 高达 0.98。
- `act` 分两条路径：
  - `_assess_risk`：调 `PsychologicalAssessmentService` 产出 risk artifact；若 HIGH 额外发 **`SAFETY_OVERRIDE` 事件** —— 这个事件是全局熔断信号，任何地方取 risk 时只要看到它就强制 HIGH。
  - `_review_response`：**候选回复安全审查**。规则很具体：高风险轮次的候选回复里必须出现"高风险处理规则/当前安全/可信任的人/紧急"等安全话术，否则 `approved=False`，同时发 `REVISION_REQUESTED` 事件 + **派生一个 CRITICAL 优先级的 revise 任务**（`required_capabilities={RESPONSE}`，metadata 带 `revisionOf`）—— 这就是 critique-revise 闭环。

**ContextAgent（上下文）**
- `decide`：只有当 intent 是 CONSULT/RISK 或 risk 达到 MEDIUM/HIGH 才接活 —— **普通 CHAT 轮次不执行检索**，这就是"动态路由 RAG"在 Agent 层的体现。
- `act` 干四件事：① 从 Redis 加载历史（空则 MySQL 回填并回写 Redis）；② `compact_history_for_prompt` 做记忆压缩（详见第 10 节）；③ 需要时把"记忆摘要+当前输入"交给 LLM **改写成检索 query**（截断 60 字符）再调 `knowledge.retrieve()`；④ 按 intent/risk 关键词从 `CareHarborSkillLibrary` 选标准 Skill 注入。全部打包成一个 `context` artifact。

**ResponseAgent（回复方案）**
- `decide` 体现**依赖感知**：必须等 `intent` 和 `risk` 两个 artifact 都存在；低风险 CHAT 可以不等 context 直接写（normal_chat mode）；支持路径则要等 context artifact（除非已 HIGH）。
- `act` 组装最终的 prompt 消息数组：`answer_system_prompt(intent, risk, 检索知识, 用户名, skill上下文)` + 一条描述自己策略和私有记忆的 system 消息 + 压缩后的历史。产出 `response_proposal` artifact，并**定向给 SafetyAgent 发 REVIEW_REQUEST 消息**。注意它产出的是 prompt 方案，不是答案 —— 采纳后才由外层统一调模型生成。

**CoordinatorAgent**：`decide` 永远返回 False（"我由事件循环驱动，不占工作槽位"），它的职责是提供 root task（高风险输入时 root 直接 CRITICAL 优先级）和最终采纳的记账（`remember_acceptance` 写私有记忆）。

### 6.4 事件驱动协调器（coordinator.py）—— 预算化的 claim 循环

`EventDrivenCoordinator.run(board)` 是调度核心，**不编码任何 Agent 顺序**：

```python
for round_number in range(1, max_rounds + 1):        # 预算1：最多 8 轮
    yield ROUND_STARTED 事件
    board = self._derive_missing_work(board)          # 差缺分析 → 补任务
    board = self._try_accept_final(board)             # 尝试终审
    if board.final_artifact_id: return board          # 已采纳 → 提前退出

    candidates = self._claim_candidates(board, claim_counts)   # 竞价认领
    if not candidates:
        candidates = ...(force_response=True 再兜一次)  # 强制要求出回复，防止僵局
        if not candidates: break

    for task, candidate in candidates:                # 预算2：每轮最多 4 个认领
        board = 记 TASK_CLAIMED 事件 + task.claim(agent)
        result = candidate.agent.act(task, board)     # 执行
        board = board.apply_turn_result(...)          # 合并回黑板
        claim_counts[agent] += 1                      # 预算3：每 Agent 每轮最多 3 次

board = board.append_event(BUDGET_EXHAUSTED 事件)     # 预算耗尽
```

**`_derive_missing_work`（差缺分析）是"事件驱动"的关键**：它不关心谁在做什么，只检查黑板缺什么 artifact，缺什么就补什么任务：
- 缺 `intent` → 补 `task:understand`（UNDERSTANDING 能力，HIGH）；
- 缺 `risk` → 补 `task:assess-safety`（SAFETY 能力，硬高风险词命中时直接 CRITICAL）；
- intent ∈ {CONSULT, RISK} 或 risk ≥ MEDIUM → 补 `task:gather-context`（CONTEXT 能力）；
- intent+risk 就绪（且 context 就绪或已 HIGH）→ 补 `task:propose-response`（RESPONSE 能力）；
- 有 response 但没有对它的 review → 补 `task:review-response:*`；
- 有 `approved=False` 的 critique → 补 `task:revise-response:*`（CRITICAL）。

**`_claim_candidates`（竞价）**：收集所有开放任务 × 所有候选认领，按 `(任务优先级, 认领confidence, agent名)` 排序，然后贪心选择 —— **同一轮里一个 Agent 只被选中一次**（`selected_agents` 去重），避免一个 Agent 垄断一轮。三个预算参数都可配置：`agent_max_rounds=8`、`agent_max_claims_per_round=4`、`agent_max_claims_per_agent=3`。

**`_try_accept_final`（终审门槛）**：采纳必须同时满足 —— 存在 `response_proposal`、存在**对应它**（`responseArtifactId` 匹配）的 `safety_review`、review 是 `approved=True`、回复 confidence ≥ `agent_final_acceptance_min_confidence`（0.6）。缺一不可，然后 `accept_final()` 写 `FINAL_ACCEPTED` 事件。

**`event_driven_runtime.py`（组装层）** 做三件事：
1. 把 4 个 worker + coordinator 装进 registry，创建初始黑板（turn_id、脱敏后的 model_input 等），发 `TURN_STARTED` 事件，交给协调器跑；
2. `_select_intent` / `_select_risk` 从黑板归纳最终结果 —— 风险取**所有 risk artifact 的最高级**，且 `SAFETY_OVERRIDE` 事件直接抬到 HIGH（安全从严原则）；
3. `_events_to_steps` 把事件流压平成 `AgentStep` 列表，**与另外两套 runtime 共享同一个 `AgentRunResult` 输出契约**，所以上层 Harness 完全无感。

### 6.5 一次高风险输入的完整黑板演化示例

输入"我不想活了"：

```text
R1: derive → task:understand(HIGH), task:assess-safety(CRITICAL, 硬词命中)
    claim → UnderstandingAgent 认领 understand → 发布 intent=RISK
            （同轮 SafetyAgent 不执行——每 agent 每轮一次）
R2: derive → risk 仍缺；claim → SafetyAgent 认领 assess-safety
    → 词典硬命中 → risk=HIGH + SAFETY_OVERRIDE 事件
    → derive 发现需要 context → task:gather-context(CRITICAL)
R3: ContextAgent 认领 → 记忆压缩 + query 改写 + RAG 检索 + skill 注入 → context artifact
    → derive 发现 intent+risk+context 齐了 → task:propose-response(CRITICAL)
R4: ResponseAgent 认领 → support mode 组装安全 prompt → response_proposal
    → derive 补 task:review-response:*
R5: SafetyAgent 认领 review → 检查候选回复含安全话术 → approved=true
    → try_accept_final：条件全满足 → FINAL_ACCEPTED ✓
```

低风险 CHAT 输入则短得多：R1 理解（CHAT）、R2 风险评估（LOW）+ propose（不等 context）、R3 审查通过采纳 —— 约 3 轮完成，且全程**不查知识库**。

---

## 7. LangGraph Runtime 与自研兜底 Runtime

### 7.1 LangGraph 实现（langgraph_runtime.py）

- 状态：`GraphState = TypedDict(context: AgentContext)`，`AgentContext` 是一个**可变** dataclass，承载所有中间结果与 `steps` 轨迹。
- 图结构：**hub-and-spoke（中心辐射）拓扑** —— `controller` 为中心节点，6 个 worker 节点全部 `add_edge` 回 controller，controller 用 `add_conditional_edges` 按 `_select_next_agent` 的路由函数选择下一跳。
- `_select_next_agent` 是纯规则路由（优先级链）：`memory → supervisor → (CHAT? companion : knowledge → risk_guardian → counselor) → end`，同时受 `context.finished` 和 `len(steps) >= max_steps=8` 双重约束。
- `graph.invoke({"context": context}, {"recursion_limit": max_steps*3+2})`：LangGraph 每经过一条边都计一次 recursion，所以上限要放大到 step 预算的 3 倍多。
- 六个 worker 的**业务逻辑与自研 runtime 完全复用**（直接调用基类 `AgentRuntimeService` 的方法）——LangGraph 在这里只承担"调度引擎"角色，说明作者理解框架的价值在编排而不在业务。

### 7.2 自研兜底（runtime.py 基类）

`AgentRuntimeService.run` 就是一个双层循环：

```python
for step in range(1, max_steps + 1):
    if context.finished: break
    for agent in agents:            # memory → supervisor → knowledge → risk → companion → counselor
        if agent(step, context):    # 每个 agent 返回"我这次干了活"布尔值
            break                   # 干了活就跳出内层，进入下一步
```

每个 agent 方法都是"前置条件检查 + 干活 + 置标志位 + 记 step"。亮点：
- **MemoryAgent**：Redis 空时从 MySQL 倒序取最近 N 条再反转（`mysql_seeded`），回写 Redis —— 冷启动恢复。
- **SupervisorAgent**：分类为 CHAT 时直接把 `knowledge_handled`/`risk_assessed` 置 True —— 普通聊天跳过 RAG 和评估（同"动态路由 RAG"）。
- **RiskGuardianAgent**：intent=RISK 但评估不到 HIGH 时，**强制抬到 HIGH** 且情绪分抬到 ≥4.0（意图与评估取严格者）。
- 同一套类被 LangGraph runtime 继承复用，是"框架可替换、业务不动"的示范。

---

## 8. Harness：Agent 之外的业务编排层

`app/agents/harness.py::CareHarborAgentHarness` 的定位在 docstring 里写得很清楚：**不改 Agent 内部协作顺序，只统一管理外层业务编排**，让 HTTP/SSE 层保持轻薄：

- 输入脱敏（`PrivacySanitizer`：正则替换手机号 `1[3-9]\d{9}`、邮箱、18 位身份证 → `[已脱敏]`）—— **original_input 留库审计、model_input 进模型**，二者分离贯穿 trace 表（`original_input` / `sanitized_input` 两列）。
- Session 解析：带 sessionId 则校验**归属当前用户**（防越权访问他人会话），否则按输入前 36 字符建新会话。
- 报告落库：`agent_run.requires_report`（intent≠CHAT）且 assessment 存在时写 `psychological_reports`（情绪标签、情绪分、风险等级、置信度、摘要）。
- trace 落库：`AgentTraceService.save_run()` 把 agent steps + collaboration events/tasks/artifacts（`_agent_steps_with_collaboration` 统一转 JSON 可序列化结构）全部序列化进 `agent_run_traces` —— 管理员端可完整回放每轮 Agent 协作过程。
- `dispatch_tools()`：队列开 → 入队（返回 `["queued"]`）；队列关 → 走 MCP client 同步调用。**报告存在才派发**（`requires_tools`）。
- 通用 `save_message()`：一次 commit 写 MySQL + 一次 append 写 Redis。

---

## 9. RAG 全链路：切块 → 向量 → BM25 → 融合 → Rerank → 扩展

`app/services/knowledge.py`（约 490 行）是检索的主实现，`vector_store.py` 是 Chroma 封装。

### 9.1 入库（ingest）

- `chunk_text`：先把所有空白折叠成单空格，然后**固定窗口滑动切块**：`step = size - overlap`（默认 512/64），保证块间有重叠衔接语义。
- `ingest()`：先删该 source 的旧向量（`delete_source`）和旧分块，再插新分块，flush 拿到自增 id 后立刻做 embedding（**向量和 MySQL 双写**：Chroma 存向量 + `embedding_json` 列冗余存 JSON 向量，Chroma 挂了向量还在）。
- `ingest_file()`：PDF 用 pypdf 逐页 `extract_text`，其余按 UTF-8 解码。
- `_embeddings_for_chunks()` 的增量思路：优先复用分块上已有的 `embedding_json`，只为缺失的块调 embedding API（**省 API 费用**）。

### 9.2 检索（retrieve）—— 五段流水线

```python
chunks = db.query(KnowledgeChunk).all()                  # ① 全量分块（BM25 语料 + 候选池）
vector_results = self._retrieve_vector(query, k=16)      # ② 向量召回
bm25_results  = self._retrieve_bm25(query, k=16)         # ③ 关键词召回
ranked = self._fuse_and_rerank(query, vector, bm25, 4)   # ④ 融合 + 重排
return self._expand_best(ranked, top_k)                  # ⑤ 最优块邻域扩展
```

**② 向量召回**（`vector_store.py::ChromaKnowledgeStore`）：
- `chromadb.PersistentClient` 本地持久化，collection 元数据声明 `hnsw:space=cosine`，**embedding_function=None**（向量由自己算好传进去，不依赖 Chroma 内置模型）。
- query 时先调 OpenAI `/embeddings`（`text-embedding-3-small`）拿查询向量，再 `collection.query`，距离转分数：`score = 1 / (1 + max(0, distance))`。
- metadata 里冗余了 `db_id / source / source_index`，命中后反查 MySQL 拿权威内容。

**③ BM25 召回**：**纯手写 BM25**（没有用 rank_bm25 库）：
- 分词器 `tokenize` 是为中文定制的：英文/数字按词、**中文按单字 + 全部相邻二元组（bigram）**，兼顾粒度和召回。
- 公式完整实现：`idf = log(1 + (N - df + 0.5)/(df + 0.5))`，词频饱和 `tf*(k1+1)/(tf + k1*(1-b+b*len/avg))`（k1=1.5, b=0.75），查询词频增益 `1 + log(qf)`。

**④ 融合 + 重排**（`_fuse_and_rerank`）：
- 两个召回列表按 chunk_id 去重合并成候选集，各自做 **min-max 归一化**（`normalize_scores`，退化时全 1.0）；
- 加权融合：`score = vector*0.65 + bm25*0.35`（权重可配），**向量通道不可用时 vector_weight 自动置 0**，退化为纯 BM25；
- 截断到 candidate_k=16 后进 `_rerank`：`rerank_score = base*0.55 + lexical(hybrid_score)*0.25 + query_token_coverage*0.15 + phrase_score*0.05`。其中 `hybrid_score` 是字符级 token 余弦 0.75 + 关键词命中率 0.25，`phrase_score` 是去空格子串精确命中。这是一个**确定性的本地 reranker**，不依赖任何外部模型。
- 最终截 top_k=4。

**⑤ 上下文扩展**（`_expand_best`）：对排名第 1 的块，取**同 source 里 source_index ±1 的相邻块**拼成完整上下文 —— 解决"切块切碎关键段落"的经典 RAG 问题，且只对最优块做，控制 token 成本。

### 9.3 降级与运维

- 每个可能失败的外部调用（缺 API key、缺 chromadb、embedding 超时、向量查询异常）都被 `_handle_vector_error` 捕获：`knowledge_vector_required=false` 时只打 warning 并回退本地 BM25 + hybrid_score 重排，**聊天永不中断**；true 时直接抛错暴露问题。
- `_ensure_vector_index`：首次检索时校验"MySQL 分块数 == Chroma 数量 == 每块都有 embedding_json == chunk id 集合完全一致"，不一致就自动补建索引（**惰性自愈**）。
- 运维接口：`rebuild_vector_index()` 全量重建；`backup_vector_index()` 直接 `shutil.copytree` 持久化目录做快照，保留最近 5 份自动清理。

---

## 10. 记忆体系：Redis 短期记忆 + MySQL 回填 + 压缩摘要 + Agent 私有记忆

`app/services/memory.py` 分两层：

**RedisShortTermMemoryStore（会话级短期记忆）**
- 数据结构：Redis list，key = `careharbor:short-term-memory:{sessionPublicId}`。
- `append` 三连：`RPUSH` + `LTRIM -40 -1`（滑动窗口只留最近 40 条）+ `EXPIRE 86400`（TTL 过期）—— 三个命令实现"容量上限 + 自动过期"。
- `replace` 用 **pipeline** 批量原子执行 DEL + RPUSH（MySQL 回填场景）。
- 读写都过一遍 `PrivacySanitizer`（**脱敏后才进记忆**）。
- Redis 连不上不抛异常，`logger.warning` 后返回 None，所有读写变 no-op —— **记忆层可降级**（`socket_timeout=2s` 防止 Redis 卡住拖死请求）。

**compact_history_for_prompt（记忆压缩）**
- 超过 `memory_compaction_recent_messages=8` 条时：旧消息折叠成一条 system 摘要（"学生近期关注…；已给过的支持…；本轮输入关注…"，确定性规则生成、上限 500 字），只保留最近 8 条原文 —— **低成本的历史压缩**。
- 摘要文案显式标注"仅供内部上下文、不要向学生展示、不要据此输出诊断"（防御性 prompt 设计）。
- 配合 `_bounded_model_history` 双重限流：prompt 历史最多 `chat_history_limit*2` 条，且永远保留首条 system 消息。

**AgentPrivateMemory（Agent 私有记忆，事件驱动框架）**
- 每 Agent 独立 key `agent:{name}:{sessionPublicId}`，复用同一个 RedisStore —— 实现"Agent 记忆隔离"，UnderstandingAgent 记自己的意图历史、SafetyAgent 记自己的风险台账、Coordinator 记采纳决策。

三层记忆对照：**Redis（最近 40 条原始对话）→ 压缩摘要（8 条原文 + 规则摘要）→ Agent 私有记忆（每 Agent 的决策流水）**，MySQL 是全量持久层兜底。

---

## 11. 风险评估：三层兜底策略

`app/services/assessment.py::PsychologicalAssessmentService.assess` 是一个教科书式的"LLM 输出不可信"防御设计：

```python
def assess(self, text, history=None):
    if has_high_risk_signal(text):                 # 第 1 层：高风险词典硬命中
        return PsychologyAssessment(HIGH_RISK, 4.0, HIGH, 0.95, "检测到明确高风险表达")
    try:
        raw = self.ai.complete(psychology_prompt)  # 第 2 层：LLM 严格 JSON 评估
        data = json.loads(raw[raw.find("{"): raw.rfind("}")+1])   # 截取 JSON（容忍模型输出前后缀）
        ... # 枚举校验 + confidence 截断到 [0,1]
        if risk_order(score_risk) > risk_order(risk): risk = score_risk   # 情绪分推出的风险只升不降
        if emotion == HIGH_RISK: risk = HIGH
        return ...
    except Exception:
        return heuristic(text)                     # 第 3 层：关键词启发式兜底
```

要点：
- **LLM 输出解析极其防御**：手动截取首尾大括号之间的内容再 parse（容忍模型带解释文字）、枚举值非法走默认、confidence 钳制。
- **风险只升不降**：情绪分映射出的风险等级只会把 LLM 给的等级往上抬（`score≥4→HIGH，≥3→MEDIUM`），`HIGH_RISK` 情绪直接锁 HIGH —— 心理安全场景宁可误报。
- `heuristic` 兜底还能区分 DEPRESSED（MEDIUM）和 ANXIETY（LOW）两档，不是简单全 LOW。
- 上游还有事件驱动框架的 `SAFETY_OVERRIDE` 事件机制和 RiskGuardian 的强制抬级（intent=RISK 时评估必须 HIGH），构成第四重保险。

---

## 12. AI 客户端：多 Provider + SSE 流式 + Mock

`app/services/ai.py::AiClient` 是唯一摸模型的地方：

- **三个 provider 一个接口**：`complete()`（同步一次性）与 `stream()`（async generator）都按 `ai_provider` 分发到 ollama / openai / mock。
- **Ollama**：`POST {base_url}/api/chat`，流式用 `httpx.AsyncClient.stream` + `aiter_lines()` 逐行解析 NDJSON。
- **OpenAI**：`/chat/completions`，流式解析 `data: {...}` SSE 行直到 `[DONE]`，取 `choices[0].delta.content` —— **手写 SSE 解析**，没用 openai SDK。
- **Mock provider** 是精心设计的：按 system prompt 里的特征串（"严格 JSON"→ 返回合规评估 JSON；"意图分类器"→ 返回 CHAT/CONSULT/RISK；"CounselorAgent"→ 返回一段共情话术…）模拟真实模型行为，让**零依赖演示全链路**成为可能（Harness 就跑在 mock 上）；mock 流式用 `split_text(text, 12)` 每 12 字符一 chunk 模拟打字机。
- 关键词信号函数 `has_high_risk_signal` / `has_consult_signal` 是全局共享的"快速通道"，在意图分类、风险评估、任务优先级里反复使用 —— **规则先行、LLM 兜底**的一致原则。
- `PromptTemplates` 集中管理所有 prompt：意图分类（只输出三选一）、心理评估（只输出严格 JSON）、回答 system prompt（CHAT 和 CONSULT/RISK 两套人格 + 检索知识 + skill 指引 + 高风险危机规则注入）。

---

## 13. 工具队列：异步化、依赖编排、限流、重试、死信、审计

`app/services/tool_queue.py` 实现了一个**基于数据库表的任务队列**（无 MQ 依赖），围绕心理报告的后处理：`EXCEL_REPORT → CASE_CREATE → ALERT_SEND`。

**入队侧 `ToolQueueService.enqueue_report`**：
- 按风险分级生成任务链：任何报告 → EXCEL_REPORT；MEDIUM/HIGH → + CASE_CREATE；HIGH → + ALERT_SEND（`depends_on_job_id` 指向 case 任务）。
- `_find_or_create` 天然幂等：已存在 PENDING/RUNNING/SUCCESS 的同 kind 任务直接复用 —— **重复触发不会重复执行**。

**执行侧 `ToolQueueWorker`**（应用启动时由 main.py 拉起）：
- **dispatcher 线程**：每 1s 轮询 `tool_jobs` 表，捞 `status=PENDING AND run_after<=now` 的一批（≤10），置 RUNNING 后提交给执行线程池。
- **双线程池隔离**：Excel/个案走 `excel_executor`（1 worker，openpyxl 写文件串行化），邮件走 `email_executor`（2 workers）—— 慢的文件 IO 不阻塞快的网络 IO。
- **Excel 写入进程内锁**：`tools.py` 里的 `EXCEL_WRITE_LOCK = threading.Lock()`，多线程 append 同一个 xlsx 必须互斥；写前幂等检查（同 report 已 SUCCESS 直接返回）。
- **任务依赖**：`_dependency_ready` 检查 ALERT_SEND 的前置任务是否 SUCCESS，没就绪则以 2s 延迟 requeue —— 用数据库状态实现了迷你 DAG。
- **令牌桶式限流** `RateLimiter`：`deque` + 锁维护最近 60s 的发送时间戳，超过 `alert_email_rate_limit_per_minute=30` 就拒绝并返回 `retry_after`，任务以该延迟 requeue —— 防止邮件服务商封号。
- **重试与死信**：失败后 `attempts < max_attempts(3)` 时按 `retry_delay * attempts` 线性退避 requeue；耗尽后置 DEAD 并写 `dead_letter_records`（payload 含现场 JSON）—— 完整的 DLQ 模式。
- **崩溃恢复**：`start()` 时把遗留 RUNNING 全部重置 PENDING（"服务重启后恢复未完成任务"）—— 补上了"置 RUNNING 后进程挂掉"的状态漏洞。
- **优雅停机**：`stop_event` + `join(5)` + `shutdown(cancel_futures=True)`。

**治理层 `tool_governance.py`**：
- `ToolPolicyRegistry` 为每种工具声明 `allowed_risks`（如 ALERT_SEND 只允许 HIGH），`authorize()` 是执行前的**策略闸门**。
- `ToolGovernanceService.start_job()` 把每次授权决策（allowed/blocked + 理由 + 策略快照）写 `tool_audit_records` —— **工具调用全程可审计**。
- `tools.py` 里的告警通道：`delivery_mode=log`（本地演示，写 SUCCESS 记录）/ `smtp`（`SMTP_SSL` 或 `STARTTLS` 双模式，用 `email.message.EmailMessage` 组信）；SMTP 未配置不炸流程，落 FAILED 记录并注明缺哪项配置。
- 风险个案流转：`OPEN → ALERT_SENT → ACKNOWLEDGED`，支持 `acknowledge_case`（确认接手）和 `add_case_note`（跟进备注），交接摘要由 `counselor_handoff_summary` Skill 的 text 模板渲染生成。

---

## 14. MCP 工具服务

**服务端**（`app/mcp_tools/server.py`）：用 `FastMCP` 声明了 6 个工具（excel_report / case_create / alert_send / alert_ack / case_note_add / alert_notify），每个工具都是薄封装 —— 拿参数、开 SessionLocal、调 `ToolOrchestrationService` 的同名方法、返回人读字符串。`mcp.run()` 默认走 **stdio transport**。注意每个工具都先 `create_schema()` —— 因为 MCP server 是独立进程，第一次被拉起时可能还没有建表。

**客户端**（`app/services/mcp_client.py`）：
- `_session()` 是 asynccontextmanager：`StdioServerParameters(command=sys.executable, args=["-m", "app.mcp_tools.server"])` —— **用当前 Python 解释器把本仓库的 MCP server 作为子进程拉起**，注入 `PYTHONPATH=project_root`；然后 `stdio_client` + `ClientSession` + `initialize()` 完成握手。
- `handle_report()` 编排三个调用：excel → (MEDIUM/HIGH) case_create →（从返回文本里**正则提取 caseId**）→ (HIGH) alert_send；`isError` 结果抛 `McpToolError`。
- **双通道设计**：默认走工具队列（进程内、可靠、可审计）；关掉队列才走 MCP（演示"通过 MCP 协议调用工具"的能力）—— **同一套工具实现，两种调用协议**。

---

## 15. Skill 系统：SKILL.md 动态加载

`app/services/skills.py` 实现了一个仿 Claude Code Agent Skills 的机制：

- 每个 skill 是 `skills/<name>/SKILL.md`，格式：**YAML frontmatter（name/description）+ Markdown 正文（含 `## Workflow` 小节）**。
- `CareHarborSkillRegistry` 启动时扫描加载；`validation_issues()` 做**质量校验**（目录名与 name 一致性、有无 Workflow 小节、description 长度、特定 skill 必须含 text 模板），问题分级 WARN/ERROR，`/api/agent/status` 的 `skills` 字段直接展示每个 skill 的 READY/WARN/FAILED 状态。
- **运行时选择**：`response_skill_names(intent, risk, text)` 按意图 + 风险 + 关键词匹配挑 skill —— HIGH 风险固定叠加 `supportive_response_baseline + high_risk_safety_plan`；CONSULT 按焦虑/睡眠/学业关键词追加对应 skill；CHAT 不加载任何 skill（省 token）。
- 选中的 skill 以 `prompt_context()`（"应用 skill: xxx\n正文"）注入回答 system prompt。
- `counselor_handoff_summary` 特殊：它的 SKILL.md 里有一个 ` ```text ` 模板块（含 `{{report_id}}`、`{{student}}`、`{{next_steps}}` 占位符），`template_for()` 用正则抽出来、`_render_template()` 字符串替换渲染，生成给辅导员的个案交接摘要 —— **skill 不仅能注入 prompt，还能产出结构化业务文档**。

---

## 16. 数据模型与配置

**13 张表**（`app/models/entities.py`，SQLAlchemy 2.0 `Mapped`/`mapped_column` 新式语法）：

- 业务主链：`user_accounts`（roles_csv 模拟角色表）→ `chat_sessions`（public_id 对外、id 对内）→ `chat_messages`
- 知识库：`knowledge_chunks`（source + source_index 定位相邻块、embedding_json 冗余向量）
- 风险闭环：`psychological_reports` → `risk_cases`（唯一 report_id 保证一报告一案）→ `case_notes` / `alert_records` / `excel_records`
- 基础设施：`tool_jobs`（attempts/max_attempts/depends_on_job_id/run_after/last_error）→ `dead_letter_records`
- 可观测：`agent_run_traces`（steps/knowledge/response/assessment 四个 JSON 列）、`tool_audit_records`

设计上所有的"记录类"表都冗余存人读的 message 字段，管理后台直接读表即可展示，无需 join 复杂逻辑。

**配置**（`app/core/config.py`）：60+ 配置项全带默认值，覆盖 Agent 预算、每 Agent 模型 profile（11 组）、AI provider、RAG 全参数（chunk/top_k/candidate_k/融合权重/rerank 开关）、Chroma 路径与快照保留数、Redis TTL/容量/超时、记忆压缩参数、SMTP、工具队列（worker 数/批量/重试/限流）。`extra="ignore"` 容忍 .env 里多出来的键。

**部署**：`Dockerfile` + `docker-compose.yml` 编排 MySQL 8.4（13306）/ Redis 7（16379）/ app（8080），应用容器连宿主机 Ollama；`docker-compose.yml` 里注入环境变量。SQLite 分支（`check_same_thread=False`）支持测试环境零 MySQL 运行。

---

## 17. 评测与测试体系

**RAG 评测**（`app/rag_eval/runner.py`）：
- 数据集 `app/rag_eval/careharbor-rag-eval.json`：300 条 synthetic-pilot 问题，每条含 answerable / split / qrels；其中 25 条是无答案负例。
- 相关性判定：使用 `source + sourceIndex + contentSha256` 精确绑定 chunk，0–3 级标注，未列出 chunk 一律不相关；知识分块改变时哈希校验直接失败。
- 指标：真正的 **Recall@K**（召回相关 chunk 数/全部相关 chunk 数）、**Precision@K**、**MRR**、分级 **NDCG@K**、**MAP@K**、**HitRate**、无答案准确率和误命中率。报告同时拆分纯向量、纯 BM25、BM25 降级和最终混合链路，输出到 `target/rag-eval-report.json`。

**Engineering Harness**（`app/harness/runner.py`，698 行）：六大验收链路（Risk Safety / Agent Routing / Standard Skills / RAG / API / Tool Queue），全部用 Mock AI + 临时 SQLite + 内存 Redis 替身跑通端到端，报告写 `target/harness/harness-report.json`。`InMemoryShortTermMemoryStore` 是 Redis 的接口兼容替身 —— 依赖注入做得很干净。

**单元测试**（`tests/`，unittest 标准库）：覆盖黑板不可变性、artifact 不互相覆盖、registry 按 confidence 排序、coordinator claim 循环、Agent 模型隔离覆盖、记忆压缩、隐私脱敏与评估三层兜底、skill 加载校验、工具策略授权。

---

## 18. 技术亮点清单 & 面试可讲的点

1. **三套可切换的 Agent runtime + 工厂 + 能力探测降级** —— 同一业务契约（`AgentRunResult`），三种编排范式（事件驱动黑板 / LangGraph 图 / 有限循环），`find_spec` 探测依赖，HTTP 层完全无感。
2. **Blackboard + claim-based 调度**：不可变 append-only 黑板、差缺分析自动补任务、Agent 按"能力 × 自信度"竞价认领、priority/confidence 排序、每轮/每 Agent 双预算、final acceptance 四条件门槛、critique→revise 闭环、SAFETY_OVERRIDE 熔断 —— 一套完整的多 Agent 协作协议设计，不是 LangChain 链式套壳。
3. **手写 BM25 + 混合检索 + 本地 rerank + 邻域扩展 + 指标评测** 的完整 RAG 工程，以及"向量不可用自动降级、聊天永不中断"的多级 fallback。
4. **DB 任务队列的完整模式**：依赖 DAG、幂等去重、双线程池隔离、令牌限流、线性退避重试、死信表、崩溃恢复、授权审计 —— 用最小依赖（无 Celery/Redis MQ）讲清楚了异步任务的所有核心概念。
5. **LLM 输出防御性编程**：JSON 截取解析、枚举校验、confidence 钳制、风险只升不降、词典硬兜底优先于 LLM、heuristic 三层兜底。
6. **记忆体系分层**：Redis 滑动窗口 + TTL、MySQL 冷回填、确定性压缩摘要、per-Agent 私有记忆隔离、全程脱敏。
7. **可观测性**：agent_run_traces 全量 trace（含协作事件/任务/artifact 回放）、tool_audit、SSE token 流、/api/agent/status 自描述。
8. **MCP 协议实践**：FastMCP server + stdio 子进程 client，同一套工具双通道复用。
9. **垂直业务闭环**：心理支持场景把"安全"做成了一等公民 —— 脱敏、后台标签不外显、高风险硬规则、安全审查 Agent、个案流转、预警确认。

---

## 19. 诚实的短板分析（面试官会挑战的地方）

读代码时发现的、面试前应该想好怎么回答的点：

1. **Agent 的"自主决策"大部分是规则引擎**：`decide()` 的 confidence 是硬编码常数（0.82/0.95），意图分类主要靠关键词表，LLM 只在少数点被调用。面试官若问"你的 Agent 智能体现在哪"，要诚实回答：**架构是自治的（谁做什么由黑板状态和认领决定，不是硬编码流程图），单步决策是规则优先 + LLM 兜底** —— 并能论证在心理安全场景这是 feature 不是 bug（确定性、可审计、低延迟）。
2. **协调器是单线程同步循环**：一轮内多个认领是顺序执行，不是真正并发的 actor；消息总线是内存 tuple 而非真实 broker。可以主动讲"当前是单进程内的黑板模拟，生产化方案是 asyncio.gather 并发执行 claim + Redis Stream 做总线"，展示你知道边界在哪。
3. **BM25 每次全表加载重算**：`retrieve()` 每次把所有 chunk 拉进内存重算 BM25，知识库大了不可用（生产要换 Elasticsearch/倒排索引）；embedding 逐块调用未批量合并。
4. **安全细节弱**：Basic Auth 明文传输（无 HTTPS 层讨论）、SHA256 无盐无慢哈希（应为 bcrypt/argon2）、种子账号弱密码。主动提出来反而加分。
5. **无 Alembic 迁移、无 pytest、无 CI、无并发测试**；`@app.on_event` 已被 FastAPI 弃用（应换 lifespan）。
6. **LangGraph runtime 与事件驱动 runtime 的能力不对等**：LangGraph 版还是老的 6-agent 固定优先级路由，没有 critique-revise 和黑板 —— 如果面试官问"为什么默认不用 LangGraph"，答案应是：固定图无法表达"按需差缺派生任务"的动态协作，LangGraph 的 StateGraph 条件边在动态任务图面前表达力不足（这正是很多团队从图编排走向 planner/黑板的原因）。
