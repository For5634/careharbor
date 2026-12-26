# CareHarbor 实现流程详解

_面向接手项目、调试项目、二次开发项目的人：从启动到一次聊天请求，再到 Agent、RAG、报告、工具队列和前端后台，把 CareHarbor Python 的实现链路完整串起来。_

---

## 阅读路线

这份文档不是 README 的替代品，而是“把代码讲懂”的实现说明。建议按下面顺序读：

1. 先读 [项目一句话](#项目一句话)，知道它到底解决什么问题
2. 再读 [整体架构](#整体架构)，建立系统地图
3. 然后读 [启动流程](#启动流程)，理解 Docker、MySQL、Redis、Ollama 怎么拼在一起
4. 重点读 [一次学生聊天请求的全链路](#一次学生聊天请求的全链路)，这是项目最核心的业务路径
5. 最后读 [隐藏 bug 和修复记录](#隐藏-bug-和修复记录)、[二次开发入口](#二次开发入口)

> **核心心法：**这个项目不是“一个简单聊天框”。它是一个 `FastAPI + 多 Agent + RAG + 风险报告 + 后台闭环` 的校园心理支持系统。学生端只看到温和回复，后台会沉淀报告、风险个案、Excel 台账和告警记录。
>
> **架构同步说明**：当前主分支已完成多轮生产级加固——认证升级为 **HMAC-SHA256 Bearer 令牌 + `scrypt` 盐值慢哈希 + 登录 `429` 限流**（生产环境强制禁用 Basic Auth）；流式接口改为 **`managed_chat_stream` 独立会话 + 线程池非阻塞卸载 + 同轮非 DB Agent 并发扇出**；表结构新增 **Alembic 版本化迁移**（`alembic upgrade head`）；容器升级为 **多阶段非 root 构建** 且 MySQL/Redis 仅绑定宿主机回环地址。

---

## 项目一句话

CareHarbor Python 是一个校园心理支持聊天系统：

- 学生通过网页聊天（支持 SSE 流式输出与主动停止生成）
- 后端用 HMAC Bearer 令牌 + RBAC 严格隔离学生和管理员（开发环境可兼容 Basic Auth，生产强制禁用）
- 聊天请求经线程池非阻塞进入多 Agent 工作流（默认 `event_driven_multi_agent`，首轮有界并行扇出）
- 普通问题走陪伴/通用问答
- 心理咨询问题走混合 RAG（Chroma + 进程级 BM25 缓存 + 主题重排 + 拒答门禁）、风险评估、支持性回复
- 中高风险问题生成后台心理报告（学生端不可见）
- 高风险问题进入 Outbox 事务队列：Excel 台账（防公式注入 + 文件锁）、个案闭环、限流告警
- 管理员后台 4 标签页查看报告、个案跟进、Trace 时间线回放、工具队列/死信重试与知识库状态

系统的核心不是“模型回答一句话”，而是“把一次学生表达拆成可追踪、可审计、可闭环的心理支持流程”。

---

## 整体架构

项目大致分成五层：

| 层级 | 主要目录/文件 | 职责 |
| --- | --- | --- |
| 前端层 | `app/static/*.html`, `app/static/*.js`, `app/static/styles.css` | 登录页、学生聊天页（SSE+停止生成）、管理员 4 标签页可观测后台 |
| API 层 | `app/main.py`, `app/api/routes.py`, `app/core/security.py` | FastAPI lifespan、纯 ASGI 安全/限体中间件、Bearer/RBAC 认证与限流、静态文件托管 |
| 编排层 | `app/services/chat.py`, `app/agents/harness.py`, `app/agents/*runtime.py` | 独立 Session SSE 流式输出、幂等事务编排、多 Agent 并发调度 |
| 能力层 | `app/services/ai.py`, `knowledge.py`, `assessment.py`, `memory.py`, `skills.py` | 连接池 LLM 调用、混合 RAG、风险评估、Redis 池化短期记忆、标准 Skill |
| 持久化/闭环层 | `app/models/entities.py`, `alembic/`, `tool_queue.py`, `tools.py`, `report.py` | MySQL/SQLite 表与 Alembic 迁移、Redis 记忆、Outbox 工具队列、Excel、个案、告警、MCP 审计 |

```mermaid
flowchart TB
    browser_student["Browser student page"] --> fastapi["FastAPI app"]
    browser_admin["Browser admin page"] --> fastapi

    subgraph api_layer ["API layer"]
        fastapi --> routes["app.api.routes"]
        routes --> auth["Basic Auth"]
        routes --> chat_api["POST /api/chat/stream"]
        routes --> admin_api["Admin APIs"]
    end

    subgraph orchestration ["Agent orchestration"]
        chat_api --> chat_service["ChatService"]
        chat_service --> harness["CareHarborAgentHarness"]
        harness --> runtime_factory["Runtime factory"]
        runtime_factory --> langgraph_runtime["LangGraph runtime"]
        runtime_factory --> custom_runtime["Custom runtime fallback"]
        runtime_factory --> event_runtime["Event-driven runtime"]
    end

    subgraph services ["Domain services"]
        runtime_factory --> ai_client["AiClient"]
        runtime_factory --> memory_store["Redis memory"]
        runtime_factory --> knowledge_service["KnowledgeService RAG"]
        runtime_factory --> assessment_service["Risk assessment"]
        runtime_factory --> skill_library["Standard skills"]
    end

    subgraph persistence ["Persistence and closure"]
        harness --> mysql["MySQL tables"]
        memory_store --> redis["Redis"]
        knowledge_service --> chroma["Optional Chroma"]
        harness --> tool_queue["Tool queue"]
        tool_queue --> excel["Excel ledger"]
        tool_queue --> risk_case["Risk case"]
        tool_queue --> alert["Alert log or SMTP"]
    end

    ai_client --> ollama["Ollama model"]
    ai_client --> openai["OpenAI compatible API"]
```

### 为什么要分这么多层

如果只做聊天，`FastAPI -> 模型 -> 返回` 就够了。但 CareHarbor 要同时满足这些目标：

- 学生端不能暴露后台风险标签
- 管理员端要看到报告和会话档案
- 风险消息要能异步写 Excel、建个案、发告警
- RAG 知识库要能维护、评估、备份
- 模型可以从 mock 切到 Ollama 或 OpenAI-compatible
- Agent runtime 可以从自研循环切到 LangGraph 或事件驱动多 Agent

所以项目把“HTTP 输出”和“业务编排”拆开，把“模型能力”和“闭环工具”拆开，把“学生体验”和“后台审计”拆开。

---

## 启动流程

当前推荐启动方式是 Docker Compose 跑应用依赖，再由宿主机 Ollama 提供模型。

### 当前本机配置

你当前 `.env` 是：

```env
AGENT_FRAMEWORK=langgraph
AI_PROVIDER=ollama
OLLAMA_BASE_URL=http://host.docker.internal:11434
OLLAMA_MODEL=careharbor-qwen25-7b-ft
FINETUNED_MODEL_NAME=careharbor-qwen25-7b-ft
FINETUNED_MODEL_DIR=models
FINETUNED_MODEL_FILE=careharbor-qwen2.5-7b-ft-q4_k_m.gguf
KNOWLEDGE_VECTOR_ENABLED=false
KNOWLEDGE_VECTOR_REQUIRED=false
ALERT_EMAIL_DELIVERY_MODE=log
```

这些值的含义：

| 配置 | 当前值 | 作用 |
| --- | --- | --- |
| `AGENT_FRAMEWORK` | `langgraph` | 使用 LangGraph 版本的有界 Agent loop |
| `AI_PROVIDER` | `ollama` | 模型请求走 Ollama |
| `OLLAMA_BASE_URL` | `http://host.docker.internal:11434` | 容器内访问宿主机 Ollama |
| `OLLAMA_MODEL` | `careharbor-qwen25-7b-ft` | Ollama 中实际创建的模型名 |
| `FINETUNED_MODEL_DIR` | `models` | 告诉状态接口 GGUF 位于项目 `models` 根目录 |
| `KNOWLEDGE_VECTOR_ENABLED` | `false` | 关闭 Chroma/OpenAI embedding，RAG 使用本地 BM25 路径 |
| `ALERT_EMAIL_DELIVERY_MODE` | `log` | 告警只记录日志/数据库，不真的发 SMTP 邮件 |

### Docker Compose 做了什么

`docker-compose.yml` 启动三个服务：

| 服务 | 镜像/构建 | 宿主机端口 | 容器内用途 |
| --- | --- | --- | --- |
| `mysql` | `mysql:8.0` | `13306 -> 3306` | 保存用户、会话、消息、报告、个案、工具任务 |
| `redis` | `redis:7.2-alpine` | `16379 -> 6379` | 保存短期会话记忆 |
| `app` | 本项目 `Dockerfile` | `8080 -> 8080` | FastAPI 应用和静态前端 |

`app` 容器额外挂载：

```yaml
volumes:
  - ./data:/app/data
  - ./models:/app/models:ro
```

这表示：

- `data/` 用于保存 Excel 台账、Chroma 数据等运行产物
- `models/` 只读挂进容器，让 `/api/agent/status` 能看到 GGUF 文件状态

### 宿主机 Ollama 做了什么

你的 GGUF 文件是：

```text
E:\Document\careharbor-py\models\careharbor-qwen2.5-7b-ft-q4_k_m.gguf
```

为了让 Ollama 能加载它，我们创建了：

```text
models/Modelfile.local
```

关键内容：

```text
FROM ./careharbor-qwen2.5-7b-ft-q4_k_m.gguf
```

然后用 Ollama 创建模型：

```powershell
& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" create careharbor-qwen25-7b-ft -f Modelfile.local
```

为什么模型名不是 `careharbor-qwen2.5-7b-ft`：

- 当前 Ollama 对模型名里的点号比较严格
- `qwen2.5` 这种带点号的名字会报 `invalid model name`
- 所以改成合法模型名 `careharbor-qwen25-7b-ft`

### 启动时序

```mermaid
sequenceDiagram
    participant user as User terminal
    participant ollama as Host Ollama
    participant compose as Docker Compose
    participant mysql as MySQL container
    participant redis as Redis container
    participant app as FastAPI app

    user->>ollama: create careharbor-qwen25-7b-ft
    ollama-->>user: model available
    user->>compose: docker compose up -d --build
    compose->>mysql: start mysql
    compose->>redis: start redis
    mysql-->>compose: healthy
    redis-->>compose: healthy
    compose->>app: start app container
    app->>mysql: create_schema and seed_data
    app->>redis: initialize memory client
    app-->>user: http://127.0.0.1:8080 ready
```

### FastAPI 启动入口

入口文件是 `app/main.py`。

关键流程：

1. 创建 `FastAPI(title="CareHarbor Python", version="0.1.0", lifespan=lifespan)`（生产环境自动关闭 `/docs`、`/redoc`、`/openapi.json`）
2. 注册两层纯 ASGI 中间件：`KnowledgeBodyLimit`（知识库 6 MiB / 其余写接口 256 KiB，超限直接返回 `413` JSON）与 `SecurityAndCacheHeadersMiddleware`（CSP、防点击劫持、防 MIME 嗅探、`/api/*` 与前端资产 `no-store`）
3. `lifespan` startup 阶段执行：
   - 生产推荐先运行 `alembic upgrade head` 执行版本化迁移；应用启动时亦调用 `create_schema()` 保障零配置本地初始化
   - `seed_data(db)`（生产环境强口令 / TLS SMTP / 禁用 Basic Auth 门禁 + 种子账号与内置知识库幂等入库）
   - `get_tool_queue_worker(settings).start()`（崩溃恢复 + 启动 Outbox 后台分发线程）
4. `lifespan` shutdown 阶段优雅停机：释放本进程持有的 `RUNNING` 任务租约，并关闭异步/同步 HTTP 与 Redis 连接池
5. 挂载 API 路由 `app.include_router(router)` 与静态前端 `app.mount("/", StaticFiles(...))`

---

## 目录结构

项目主要目录如下：

```text
careharbor-py/
|-- app/
|   |-- agents/          # 多 Agent runtime、LangGraph runtime、事件驱动 runtime
|   |-- api/             # FastAPI 路由
|   |-- core/            # 配置、数据库、安全、启动初始化
|   |-- harness/         # 工程自检 harness
|   |-- knowledge/       # 内置校园心理支持知识库 Markdown
|   |-- mcp_tools/       # MCP 工具服务
|   |-- models/          # SQLAlchemy ORM 实体
|   |-- rag_eval/        # RAG 评估脚本和数据集
|   |-- schemas/         # Pydantic DTO
|   |-- services/        # AI、RAG、记忆、报告、工具、trace 等业务服务
|   `-- static/          # 原生 HTML/CSS/JS 前端
|-- models/              # 本地 GGUF 和 Ollama Modelfile
|-- scripts/             # 开发、Ollama、打包脚本
|-- skills/              # 标准心理支持 Skill
|-- tests/               # unittest 回归测试
|-- Dockerfile
|-- docker-compose.yml
|-- requirements.txt
`-- README.md
```

其中最重要的是 `app/services/` 和 `app/agents/`：

| 文件 | 一句话解释 |
| --- | --- |
| `app/services/chat.py` | HTTP SSE 流式聊天服务 |
| `app/agents/harness.py` | 单轮聊天的业务总管：会话、落库、报告、trace、工具计划 |
| `app/agents/runtime.py` | 自研有界 Agent loop |
| `app/agents/langgraph_runtime.py` | LangGraph 版本的 Agent loop |
| `app/agents/event_driven_runtime.py` | 事件驱动/黑板式多 Agent runtime |
| `app/services/ai.py` | Ollama/OpenAI/mock 模型统一客户端 |
| `app/services/knowledge.py` | 知识库入库、检索、BM25、rerank |
| `app/services/memory.py` | Redis 短期记忆和 MySQL 回填 |
| `app/services/assessment.py` | 心理风险评估 |
| `app/services/tools.py` | Excel、个案、告警等工具实现 |
| `app/services/tool_queue.py` | 异步工具队列 worker |
| `app/services/report.py` | 管理员后台查询聚合 |

---

## 配置系统

配置集中在 `app/core/config.py` 的 `Settings` 类里。

它使用 `pydantic-settings`，读取 `.env`：

```python
model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")
```

### 配置分类

| 分类 | 代表配置 | 作用 |
| --- | --- | --- |
| Agent runtime | `AGENT_FRAMEWORK`, `AGENT_MAX_ROUNDS`, `AGENT_MAX_CLAIMS_PER_ROUND` | 选择 LangGraph、自研 loop、事件驱动 runtime |
| AI 模型 | `AI_PROVIDER`, `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OPENAI_API_KEY` | 切换 mock/Ollama/OpenAI-compatible |
| 数据库 | `DATABASE_URL` | MySQL 或 SQLite 连接 |
| Redis | `REDIS_URL`, `REDIS_MEMORY_TTL_SECONDS` | 短期记忆缓存 |
| RAG | `KNOWLEDGE_VECTOR_ENABLED`, `KNOWLEDGE_TOP_K`, `CHROMA_PERSIST_DIR` | 知识库召回与向量库 |
| 工具队列 | `TOOL_QUEUE_ENABLED`, `TOOL_QUEUE_MAX_ATTEMPTS` | 异步工具任务 |
| 邮件告警 | `ALERT_EMAIL_DELIVERY_MODE`, `SMTP_HOST`, `ALERT_EMAIL_TO` | 高风险邮件/日志告警 |
| 模型资产 | `FINETUNED_MODEL_DIR`, `FINETUNED_MODEL_FILE` | 状态接口检查 GGUF 文件 |

### Docker 和本地配置的差别

`.env.example` 里默认：

```env
AI_PROVIDER=mock
DATABASE_URL=mysql+pymysql://careharbor:careharbor@127.0.0.1:3306/careharbor?charset=utf8mb4
REDIS_URL=redis://127.0.0.1:6379/0
```

但 Docker Compose 里 app 容器会覆盖：

```yaml
DATABASE_URL: mysql+pymysql://careharbor:careharbor@mysql:3306/careharbor?charset=utf8mb4
REDIS_URL: redis://redis:6379/0
```

原因：

- 宿主机访问 MySQL 用 `127.0.0.1:13306`
- app 容器访问 MySQL 服务名用 `mysql:3306`
- 宿主机访问 Redis 用 `127.0.0.1:16379`
- app 容器访问 Redis 服务名用 `redis:6379`

### 哪些配置你必须填

当前本地演示必须有：

| 配置 | 是否必须 | 说明 |
| --- | --- | --- |
| `AI_PROVIDER=ollama` | 是 | 你要用本地 GGUF 模型 |
| `OLLAMA_BASE_URL=http://host.docker.internal:11434` | 是 | Docker 容器访问宿主机 Ollama |
| `OLLAMA_MODEL=careharbor-qwen25-7b-ft` | 是 | 你已经创建好的 Ollama 模型名 |
| `KNOWLEDGE_VECTOR_ENABLED=false` | 建议 | 没有 OpenAI embedding key 时关闭向量检索 |
| `ALERT_EMAIL_DELIVERY_MODE=log` | 建议 | 不配置 SMTP 也能演示高风险闭环 |

当前不需要填：

| 配置 | 为什么不需要 |
| --- | --- |
| `OPENAI_API_KEY` | 你当前用 Ollama，不用 OpenAI |
| `SMTP_HOST`/`SMTP_PASSWORD` | 当前告警模式是 `log`，不会发真实邮件 |
| `OPENAI_EMBEDDING_MODEL` | 你关闭了向量检索，RAG 使用本地 BM25 |

---

## 认证和角色

认证逻辑在 `app/core/security.py`。

项目使用 Basic Auth，不是 JWT，也不是 session cookie。

### 默认账号

默认账号在 `app/core/bootstrap.py` 的 `seed_data()` 里创建：

| 用户名 | 密码 | 角色 | 入口 |
| --- | --- | --- | --- |
| `student` | `student123` | `ROLE_USER` | 学生端 |
| `admin` | `admin123` | `ROLE_ADMIN`, `ROLE_USER` | 管理员端 |

### 认证流程

```mermaid
sequenceDiagram
    participant browser as Browser
    participant frontend as Static JS
    participant api as FastAPI routes
    participant security as Security helper
    participant mysql as MySQL

    browser->>frontend: Submit username and password
    frontend->>frontend: Base64 encode username:password
    frontend->>api: GET /api/profile with Authorization
    api->>security: current_user
    security->>mysql: Find UserAccount by username
    mysql-->>security: password_hash and roles
    security-->>api: UserAccount
    api-->>frontend: profile JSON
    frontend-->>browser: Redirect by role
```

### 角色限制

关键限制在 `app/api/routes.py`：

```python
if "ROLE_ADMIN" in user.roles:
    raise HTTPException(403, "...")
```

管理员账号不能调用学生聊天接口，只能看后台记录。

管理员接口通过：

```python
Depends(require_admin)
```

保护，例如：

- `/api/admin/reports`
- `/api/admin/cases`
- `/api/admin/knowledge/status`
- `/api/admin/conversations/{session_id}`

---

## 前端实现

前端是原生 HTML/CSS/JS，没有 React/Vue。

### 页面分工

| 文件 | 页面 | 作用 |
| --- | --- | --- |
| `app/static/index.html` | 登录页 | 输入账号密码，跳转学生端或管理员端 |
| `app/static/app.js` | 登录逻辑 | Basic Auth token 存入 `sessionStorage` |
| `app/static/student.html` | 学生页 | 聊天界面、快捷问题、会话状态 |
| `app/static/student.js` | 学生聊天逻辑 | 调用 `/api/chat/stream` 并解析 SSE |
| `app/static/admin.html` | 管理员页 | 指标、报告、个案、知识库 |
| `app/static/admin.js` | 后台逻辑 | 拉取 reports/cases/alerts/knowledge 等接口 |
| `app/static/styles.css` | 样式 | 所有页面样式 |

### 学生端发送消息

`student.js` 的核心函数是 `sendMessage(event)`。

它做这些事：

1. 阻止表单默认提交
2. 读取 textarea 内容
3. 添加用户消息气泡
4. 添加一个空的 assistant 气泡
5. `fetch("/api/chat/stream", { method: "POST", ... })`
6. 读取 `response.body.getReader()`
7. 用 `TextDecoder` 把字节流变成文本
8. 用 `parseSse()` 解析 SSE 块
9. 遇到 `token` 事件就追加到 assistant 气泡
10. 遇到 `meta` 事件就保存 `sessionId`
11. 遇到 `error` 事件就展示错误

```mermaid
flowchart TB
    submit([Submit form]) --> read_text["Read textarea"]
    read_text --> add_user["Render user bubble"]
    add_user --> add_assistant["Render empty assistant bubble"]
    add_assistant --> fetch_stream["POST /api/chat/stream"]
    fetch_stream --> read_chunk["Read stream chunk"]
    read_chunk --> parse_sse["Parse SSE blocks"]
    parse_sse --> event_type{"Event type"}
    event_type -->|meta| save_session["Save sessionId"]
    event_type -->|token| append_token["Append token text"]
    event_type -->|error| show_error["Show backend error"]
    event_type -->|done| mark_done["Set DONE badge"]
    append_token --> read_chunk
```

### 管理员后台

`admin.js` 的核心函数：

| 函数 | 调用接口 | 作用 |
| --- | --- | --- |
| `loadAdminDashboard()` | `/api/admin/reports`, `/api/admin/cases`, `/api/admin/excel-records`, `/api/admin/alerts` | 加载指标和列表 |
| `loadKnowledgeStatus()` | `/api/admin/knowledge/status` | 查看知识库和向量状态 |
| `loadConversation(sessionId)` | `/api/admin/conversations/{session_id}` | 查看某条报告对应的完整会话 |
| `uploadKnowledgeFile()` | `/api/admin/knowledge/file` | 上传 PDF/Markdown/txt 入库 |
| `runKnowledgeAction("rebuild")` | `/api/admin/knowledge/rebuild-vector` | 重建向量索引 |
| `runKnowledgeAction("backup")` | `/api/admin/knowledge/backup` | 备份 Chroma |

> **注意：**源码里部分前端中文文案存在历史编码痕迹，所以页面可能显示乱码。这和核心接口逻辑无关，但后续可以单独做一次“前端文案 UTF-8 修复”。

---

## 一次学生聊天请求的全链路

这部分是整个项目最重要的实现流程。

### 总览

当学生发一句话，比如：

```text
我最近压力很大，晚上总是睡不着。
```

系统不是直接把这句话丢给模型，而是经过：

1. 前端发 SSE 请求
2. FastAPI 认证用户
3. `ChatService` 创建流式响应
4. `CareHarborAgentHarness` 处理单轮业务
5. Runtime 执行多 Agent
6. 生成 prompt 消息列表
7. `AiClient` 调 Ollama 流式生成
8. token 通过 SSE 回前端
9. assistant 消息落 MySQL + Redis
10. 如果是咨询/风险，报告落库
11. 如果有报告，工具队列异步处理 Excel/个案/告警

```mermaid
sequenceDiagram
    participant browser as Student browser
    participant api as FastAPI route
    participant chat as ChatService
    participant harness as AgentHarness
    participant runtime as Agent runtime
    participant ai as AiClient
    participant ollama as Ollama
    participant mysql as MySQL
    participant redis as Redis
    participant queue as Tool queue

    browser->>api: POST /api/chat/stream
    api->>api: Basic Auth current_user
    api->>chat: stream_chat(user, request)
    chat->>harness: run(user, request)
    harness->>mysql: Resolve or create ChatSession
    harness->>runtime: run original and sanitized input
    runtime->>redis: Load recent memory
    runtime->>mysql: Fallback load chat history
    runtime->>runtime: Route intent and risk path
    runtime-->>harness: response_messages and metadata
    harness->>mysql: Save user message, report, trace
    harness-->>chat: outcome
    chat-->>browser: SSE meta
    chat->>ai: stream(response_messages)
    ai->>ollama: /api/chat stream
    ollama-->>ai: token stream
    ai-->>chat: token stream
    chat-->>browser: SSE token events
    chat->>mysql: Save assistant message
    chat->>redis: Append assistant memory
    chat->>queue: Enqueue report tools when needed
    chat-->>browser: SSE done
```

### API 路由

入口在 `app/api/routes.py`：

```python
@router.post("/api/chat/stream")
async def chat_stream(request, user, db):
    if "ROLE_ADMIN" in user.roles:
        raise HTTPException(403, ...)
    service = ChatService(db, get_settings())
    return StreamingResponse(service.stream_chat(user, request), media_type="text/event-stream")
```

这里做了三件事：

1. 校验身份
2. 拒绝管理员发起学生聊天
3. 返回 `StreamingResponse`

### ChatService

文件：`app/services/chat.py`

它负责 HTTP 层面的流式输出。

当前修复后的核心逻辑：

1. 调 `self.agent_harness.run(user, request)` 先完成业务编排
2. 先发 `meta` 事件给前端，里面有 `sessionId`
3. 调 `self.ai.stream(outcome.response_messages)` 拿模型 token
4. 每个 token 转成 SSE：
   - `event: token`
   - `data: {...}`
5. 模型输出完后，保存 assistant 消息
6. 分发工具计划
7. 发 `done`
8. 如果中途异常，捕获并发 `error`

为什么要先 `harness.run()`，再开始 token 流：

- 因为 token 流之前必须先决定这轮到底是什么意图
- 必须先构造最终 prompt
- 必须先决定是否生成报告和工具计划

### SSE 事件格式

`sse(event, data)` 返回：

```text
event: token
data: {"sessionId":"...","content":"你好","type":"token"}
```

学生端会识别四类事件：

| 事件 | 作用 |
| --- | --- |
| `meta` | 建立/返回 `sessionId` |
| `token` | 追加模型输出文本 |
| `error` | 显示后端处理错误 |
| `done` | 标记本轮完成 |

### 为什么之前会显示 network error

之前 Docker 镜像没有复制 `skills/` 目录，导致后端在 `CounselorAgent` 中调用：

```python
CareHarborSkillLibrary.response_skill_context(...)
```

然后找不到：

```text
supportive_response_baseline
```

异常发生在 SSE 流中途，浏览器只看到连接断开，所以显示：

```text
发送失败：network error
```

现在已修复：

- `Dockerfile` 增加 `COPY skills ./skills`
- `ChatService.stream_chat` 增加异常转 `event: error`

---

## AgentHarness：单轮业务总管

文件：`app/agents/harness.py`

`CareHarborAgentHarness` 是项目最关键的“业务编排外壳”。

它不直接生成回复，而是负责一轮聊天前后的业务动作：

| 动作 | 对应方法 |
| --- | --- |
| 输入脱敏 | `PrivacySanitizer.sanitize()` |
| 解析或创建会话 | `_resolve_session()` |
| 调用 Agent runtime | `create_agent_runtime(...).run(...)` |
| 保存用户消息 | `save_message(..., MessageRole.USER, ...)` |
| 创建心理报告 | `_create_report()` |
| 保存 Agent trace | `AgentTraceService.save_run()` |
| 生成工具计划 | `AgentToolPlan(...)` |
| 保存 assistant 消息 | `save_assistant_message()` |
| 分发工具 | `dispatch_tools()` |

### Harness 的输入输出

输入：

```python
user: UserAccount
request: ChatRequest
```

输出：

```python
AgentHarnessOutcome(
    session,
    original_input,
    model_input,
    intent,
    risk_level,
    assessment,
    response_messages,
    agent_steps,
    retrieved_knowledge,
    report_id,
    tool_plan,
    trace_id,
)
```

### 为什么 Harness 先调 runtime 再保存用户消息

代码顺序是：

```python
agent_run = create_agent_runtime(...).run(...)
self.save_message(user, session, MessageRole.USER, original_input)
```

这意味着本轮 runtime 读取的是“本轮之前的历史”，然后再保存当前输入。

好处：

- memory 不会把当前输入重复塞进历史
- 当前输入通过 `model_input` 明确传给 Agent
- 保存顺序更容易审计：Agent run 完成后统一落库 trace/report/message

### 什么情况下创建报告

`AgentRunResult.requires_report` 的逻辑：

```python
return self.intent != IntentType.CHAT
```

也就是说：

| intent | 是否创建心理报告 |
| --- | --- |
| `CHAT` | 否 |
| `CONSULT` | 是 |
| `RISK` | 是 |

这就是项目很重要的边界：普通编程/学习/闲聊问题不沉淀心理报告；咨询和风险才进入后台闭环。

---

## Runtime 选择机制

文件：`app/agents/factory.py`

创建 runtime 的逻辑：

```python
if wants_event_driven(settings):
    return EventDrivenAgentRuntimeService(...)
if wants_langgraph(settings) and langgraph_available():
    return LangGraphAgentRuntimeService(...)
return AgentRuntimeService(...)
```

### 三种 runtime

| Runtime | 文件 | 触发配置 | 特点 |
| --- | --- | --- | --- |
| `LangGraphAgentRuntimeService` | `app/agents/langgraph_runtime.py` | `AGENT_FRAMEWORK=langgraph` | 当前默认，使用 LangGraph 控制节点流转 |
| `AgentRuntimeService` | `app/agents/runtime.py` | fallback/custom | 自研有界循环，不依赖 LangGraph |
| `EventDrivenAgentRuntimeService` | `app/agents/event_driven_runtime.py` | `AGENT_FRAMEWORK=event_driven_multi_agent` | 黑板式任务认领、多 Agent 自主协作 |

当前本机：

```env
AGENT_FRAMEWORK=langgraph
```

所以实际使用的是 LangGraph runtime。

### LangGraph runtime 怎么流转

文件：`app/agents/langgraph_runtime.py`

它创建一个 `StateGraph`：

```text
controller
  -> memory
  -> controller
  -> supervisor
  -> controller
  -> knowledge
  -> controller
  -> risk_guardian
  -> controller
  -> companion / counselor
  -> END
```

```mermaid
flowchart TB
    controller{"controller selects next"}
    memory["MemoryAgent"]
    supervisor["SupervisorAgent"]
    knowledge["KnowledgeAgent"]
    risk["RiskGuardianAgent"]
    companion["CompanionAgent"]
    counselor["CounselorAgent"]
    done([END])

    controller -->|memory not loaded| memory
    memory --> controller
    controller -->|intent not routed| supervisor
    supervisor --> controller
    controller -->|CHAT| companion
    companion --> done
    controller -->|CONSULT or RISK needs knowledge| knowledge
    knowledge --> controller
    controller -->|risk not assessed| risk
    risk --> controller
    controller -->|support response needed| counselor
    counselor --> done
    controller -->|finished or max steps| done
```

### AgentContext 是什么

`AgentContext` 在 `app/agents/runtime.py`。

它是一轮 Agent run 的共享状态，字段包括：

| 字段 | 作用 |
| --- | --- |
| `user` | 当前用户 |
| `session` | 当前会话 |
| `original_input` | 学生原始输入 |
| `model_input` | 脱敏后的模型输入 |
| `memory_loaded` | MemoryAgent 是否执行过 |
| `intent_routed` | SupervisorAgent 是否执行过 |
| `knowledge_handled` | KnowledgeAgent 是否执行过 |
| `risk_assessed` | RiskGuardianAgent 是否执行过 |
| `response_planned` | 是否已构造最终 prompt |
| `finished` | 是否结束 |
| `memory_brief` | 历史摘要 |
| `intent` | `CHAT`/`CONSULT`/`RISK` |
| `risk_level` | `LOW`/`MEDIUM`/`HIGH` |
| `assessment` | 心理评估结果 |
| `retrieved_knowledge` | RAG 召回结果 |
| `response_messages` | 最终交给 LLM 的消息列表 |
| `steps` | Agent 执行轨迹 |

### 最大步数

`AgentRuntimeService.max_steps = 8`。

作用：

- 防止 Agent 死循环
- 防止 LangGraph 无限递归
- 防止风险场景因为复杂分支一直跑

LangGraph 里额外设置：

```python
graph_limit = self.max_steps * 3 + 2
```

这是 LangGraph 自身递归限制，比业务 step 稍宽。

---

## 六个核心 Agent

当前 LangGraph runtime 使用的核心 Agent 逻辑来自 `app/agents/runtime.py`。

### MemoryAgent

方法：

```python
memory_agent(step, context)
```

职责：

1. 从 Redis 读取当前 `session.public_id` 的短期记忆
2. 如果 Redis 没有，就从 MySQL 的 `chat_messages` 回填
3. 调 `compact_history_for_prompt()` 压缩历史
4. 构造 `context.model_history`
5. 生成 `context.memory_brief`

执行后设置：

```python
context.memory_loaded = True
```

### SupervisorAgent

方法：

```python
supervisor_agent(step, context)
```

职责：

1. 判断当前输入是 `CHAT`、`CONSULT` 还是 `RISK`
2. 如果是 `CHAT`，跳过知识库和风险评估
3. 如果是 `CONSULT` 或 `RISK`，后续进入 RAG 和风险评估

意图分类优先级：

1. 高风险硬词命中 -> `RISK`
2. 普通任务关键词且没有咨询信号 -> `CHAT`
3. 调 LLM 分类 prompt
4. LLM 失败时 fallback：咨询词 -> `CONSULT`，否则 `CHAT`

### KnowledgeAgent

方法：

```python
knowledge_agent(step, context)
```

职责：

1. 对咨询/风险输入改写检索 query
2. 调 `KnowledgeService.retrieve(query, top_k)`
3. 将结果写入 `context.retrieved_knowledge`

普通 `CHAT` 不走知识库。

### RiskGuardianAgent

方法：

```python
risk_guardian_agent(step, context)
```

职责：

1. 调 `PsychologicalAssessmentService.assess()`
2. 得到 emotion、emotion_score、risk、confidence、summary
3. 如果 Supervisor 已判为 `RISK`，但评估不是 `HIGH`，强制升为 `HIGH`

这是项目的安全兜底：硬规则认为是风险，模型不能把它降级。

### CompanionAgent

方法：

```python
companion_agent(step, context)
```

职责：

- 专门处理 `CHAT`
- 构造普通陪伴/通用问答 prompt
- 不输出风险等级
- 不生成心理报告
- 结束本轮 run

### CounselorAgent

方法：

```python
counselor_agent(step, context)
```

职责：

1. 专门处理 `CONSULT` 和 `RISK`
2. 汇总 RAG 知识片段
3. 选择标准 Skill
4. 构造心理支持 prompt
5. 高风险时加入安全优先规则
6. 结束本轮 run

它是之前 `network error` 的触发点，因为它需要读取：

```python
CareHarborSkillLibrary.response_skill_context(...)
```

所以 Docker 镜像必须包含 `skills/`。

### Agent 分流表

| 输入类型 | Agent 路径 | 是否 RAG | 是否风险评估 | 是否报告 | 回复 Agent |
| --- | --- | --- | --- | --- | --- |
| 普通聊天/编程/学习 | Memory -> Supervisor -> Companion | 否 | 否 | 否 | CompanionAgent |
| 压力/焦虑/失眠/低落 | Memory -> Supervisor -> Knowledge -> Risk -> Counselor | 是 | 是 | 是 | CounselorAgent |
| 自伤/自杀/伤人等高风险 | Memory -> Supervisor -> Knowledge -> Risk -> Counselor | 是 | 是，且硬兜底 HIGH | 是 | CounselorAgent |

---

## AI 模型调用

文件：`app/services/ai.py`

`AiClient` 对外只暴露两个核心方法：

```python
complete(messages) -> str
stream(messages) -> async iterator[str]
```

根据配置选择 provider：

| `AI_PROVIDER` | 调用路径 | 作用 |
| --- | --- | --- |
| `ollama` | `POST {OLLAMA_BASE_URL}/api/chat` | 调本地 Ollama |
| `openai` | `POST {OPENAI_BASE_URL}/chat/completions` | 调 OpenAI-compatible API |
| 其他/mock | `_mock()` | 本地模拟回复 |

### Ollama 流式请求

`_ollama_stream()` 构造 payload：

```python
payload = {
    "model": settings.ollama_model,
    "messages": [m.model_dump() for m in messages],
    "stream": True,
    "options": {
        "temperature": settings.ai_temperature,
        "num_predict": settings.ai_max_tokens,
    },
}
```

然后读取 Ollama 返回的每一行 JSON：

```python
token = data.get("message", {}).get("content", "")
```

最后把 token yield 给 `ChatService`。

### PromptTemplates

`PromptTemplates` 定义三类 prompt：

| 方法 | 用途 |
| --- | --- |
| `intent_prompt()` | 要求模型只输出 `CHAT`/`CONSULT`/`RISK` |
| `psychology_prompt()` | 要求模型输出 JSON 风险评估 |
| `answer_system_prompt()` | 构造最终回答系统 prompt |

最终学生回复不是裸模型输出，而是由这些信息共同组成：

- 学生显示名
- intent
- risk
- RAG 知识
- skill 约束
- memory brief
- 当前 Agent 策略
- 历史上下文

---

## 记忆系统

文件：`app/services/memory.py`

记忆分两层：

| 层 | 存储 | 作用 |
| --- | --- | --- |
| 长期/完整记录 | MySQL `chat_messages` | 审计、后台查看、Redis 回填 |
| 短期记忆 | Redis list | 快速给 prompt 提供上下文 |

### Redis key

普通会话记忆 key：

```text
careharbor:short-term-memory:{session_public_id}
```

事件驱动 Agent 私有记忆会再包装一层：

```text
agent:{agent_name}:{session_public_id}
```

### 写入规则

每次保存消息时：

```python
self.db.add(ChatMessage(...))
self.db.commit()
self.memory.append(session.public_id, role.value, content)
```

Redis 写入后：

```python
rpush
ltrim
expire
```

所以 Redis 只保存最近 N 条，且有 TTL。

### Redis 失效怎么办

MemoryAgent 会先读 Redis。

如果 Redis 没有：

1. 查 MySQL 最近消息
2. 转成 `AiMessage`
3. 写回 Redis
4. 继续当前 run

这叫 MySQL seed Redis。

### 记忆压缩

`compact_history_for_prompt()` 做两件事：

1. 把历史消息脱敏
2. 如果历史太长，只保留最近几条，并加一条系统摘要

目的：

- 控制 prompt 长度
- 不把后台标签暴露给学生
- 让模型知道最近上下文

---

## RAG 知识库

核心文件：

- `app/services/knowledge.py`
- `app/services/vector_store.py`
- `app/knowledge/*.md`
- `app/rag_eval/runner.py`

### 启动时如何入库

`app/core/bootstrap.py`：

```python
for file in sorted((root / "knowledge").glob("*.md")):
    service.ensure_source(file.name, file.read_text(encoding="utf-8"))
```

这会把内置 Markdown 知识库写入 MySQL `knowledge_chunks` 表。

### 切块逻辑

`chunk_text(content, size, overlap)`：

1. 把空白压成单空格
2. 按 `knowledge_chunk_size` 切块
3. 每块之间保留 `knowledge_chunk_overlap`

默认：

```env
KNOWLEDGE_CHUNK_SIZE=512
KNOWLEDGE_CHUNK_OVERLAP=64
```

代码默认值在 `Settings` 里。

### 当前 RAG 路径

你的 `.env`：

```env
KNOWLEDGE_VECTOR_ENABLED=false
```

所以当前不会使用 Chroma 和 OpenAI embeddings。

实际路径是：

```text
local BM25 + hybrid_score reranker
```

也就是说，即使没有 `OPENAI_API_KEY`，系统仍能本地检索内置知识库。

### 完整检索流程

```mermaid
flowchart TB
    query([Student support query]) --> vector_enabled{"Vector available?"}
    vector_enabled -->|Yes| vector_search["Chroma vector search"]
    vector_enabled -->|No| no_vector["Skip vector path"]
    query --> bm25_search["BM25 keyword search"]

    vector_search --> fuse["Fuse candidates"]
    no_vector --> fuse
    bm25_search --> fuse
    fuse --> normalize["Normalize scores"]
    normalize --> rerank["Local rerank"]
    rerank --> expand["Expand best chunk with neighbors"]
    expand --> prompt_context([Knowledge context for CounselorAgent])
```

### BM25 做了什么

`bm25_scores()`：

- 对 query 分词
- 对每个 chunk 分词
- 计算文档频次 `doc_freqs`
- 用 BM25 公式算分
- 只保留分数大于 0 的 chunk

分词函数 `tokenize()` 同时支持：

- 英文单词
- 数字/下划线
- 单个中文字符
- 中文 bigram

这样中文短句也能有一定召回能力。

### rerank 做了什么

`rerank_score()` 综合：

| 分量 | 权重 | 含义 |
| --- | ---: | --- |
| `base_score` | 0.55 | BM25/向量融合后的基础分 |
| `hybrid_score` | 0.25 | token cosine + keyword |
| `query_token_coverage` | 0.15 | query token 覆盖率 |
| `phrase_score` | 0.05 | 原句/关键词短语命中 |

### 为什么扩展邻居 chunk

`_expand_best()` 会对排名第一的 chunk 调 `_expand()`：

- 找到同一 source
- 取 `source_index - 1`、当前、`source_index + 1`
- 拼成更完整上下文

这样模型不只看到一个孤立片段，而能看到前后文。

### 知识库管理接口

| 接口 | 权限 | 作用 |
| --- | --- | --- |
| `GET /api/admin/knowledge/status` | admin | 查看 DB chunk、向量状态 |
| `POST /api/admin/knowledge` | admin | 直接写入文本知识 |
| `POST /api/admin/knowledge/file` | admin | 上传 PDF/Markdown/txt |
| `POST /api/admin/knowledge/rebuild-vector` | admin | 重建 Chroma 索引 |
| `POST /api/admin/knowledge/backup` | admin | 备份 Chroma |

---

## 风险评估

文件：`app/services/assessment.py`

核心类：

```python
PsychologicalAssessmentService
```

输出结构：

```python
PsychologyAssessment(
    emotion,
    emotion_score,
    risk,
    confidence,
    summary,
)
```

### 风险评估优先级

评估顺序：

1. 先用高风险词典硬判断
2. 若命中高风险，直接返回 `HIGH`
3. 否则调用 LLM 让模型输出 JSON
4. 解析 JSON
5. 用 emotion_score 再兜底校正 risk
6. 如果模型调用或解析失败，走 heuristic

```mermaid
flowchart TB
    input([Sanitized input]) --> hard_check{"High-risk keyword?"}
    hard_check -->|Yes| high_result["Return HIGH risk"]
    hard_check -->|No| llm_json["Ask LLM for JSON"]
    llm_json --> parse{"JSON parsed?"}
    parse -->|Yes| score_check["Score and emotion correction"]
    parse -->|No| heuristic["Heuristic fallback"]
    score_check --> result([PsychologyAssessment])
    heuristic --> result
    high_result --> result
```

### 为什么要硬词典

心理安全场景不能完全依赖模型判断。

如果输入明确包含自伤、自杀、伤人等高风险信号，系统直接升为 `HIGH`，即使模型 JSON 判断低风险，也会被 `RiskGuardianAgent` 拉回高风险。

### 风险等级影响后续流程

| risk | 后续动作 |
| --- | --- |
| `LOW` | 咨询报告 + Excel 任务 |
| `MEDIUM` | 咨询报告 + Excel 任务 + 个案任务 |
| `HIGH` | 咨询报告 + Excel 任务 + 个案任务 + 告警任务 |

---

## 标准 Skill 系统

目录：

```text
skills/*/SKILL.md
```

当前标准 skill：

| Skill | 场景 |
| --- | --- |
| `supportive_response_baseline` | 所有心理支持回复的基本共情、边界和表达规则 |
| `high_risk_safety_plan` | 高风险时优先短期安全计划 |
| `anxiety_grounding_support` | 焦虑、惊恐、崩溃场景 |
| `sleep_routine_support` | 失眠、睡眠节律问题 |
| `academic_stress_planning` | 考试、作业、论文、成绩压力 |
| `referral_resource_guidance` | 校内心理中心、辅导员、可信支持人、紧急资源转介 |
| `counselor_handoff_summary` | 给辅导员/管理员看的个案交接摘要模板 |

### Skill 如何加载

`app/services/skills.py`：

```python
CareHarborSkillRegistry(root).list_skills()
```

它要求每个 `SKILL.md` 有 YAML frontmatter：

```yaml
---
name: supportive_response_baseline
description: ...
---
```

然后读取 body。

### Skill 如何选

`response_skill_names(intent, risk, text)`：

| 条件 | 选择 |
| --- | --- |
| `intent == CHAT` | 不选 skill |
| `risk == HIGH` | `supportive_response_baseline`, `high_risk_safety_plan` |
| 其他咨询 | baseline + referral |
| 文本含焦虑/惊恐 | 加 `anxiety_grounding_support` |
| 文本含失眠/睡眠 | 加 `sleep_routine_support` |
| 文本含考试/作业/论文 | 加 `academic_stress_planning` |

### Skill 最终进哪里

进入 `CounselorAgent` 的 system prompt：

```python
PromptTemplates.answer_system_prompt(
    intent,
    risk,
    knowledge_context,
    display_name,
    skill_context,
)
```

所以模型最终看到：

- 通用心理支持规则
- RAG 知识
- 当前风险等级相关安全规则
- skill 里的具体行为要求

---

## 数据库模型

ORM 定义在 `app/models/entities.py`。

### 核心 ER 图

```mermaid
erDiagram
    USER_ACCOUNT ||--o{ CHAT_SESSION : "owns"
    CHAT_SESSION ||--o{ CHAT_MESSAGE : "contains"
    USER_ACCOUNT ||--o{ CHAT_MESSAGE : "writes"
    CHAT_SESSION ||--o{ PSYCHOLOGICAL_REPORT : "produces"
    USER_ACCOUNT ||--o{ PSYCHOLOGICAL_REPORT : "has"
    PSYCHOLOGICAL_REPORT ||--o| RISK_CASE : "creates"
    RISK_CASE ||--o{ CASE_NOTE : "has"
    PSYCHOLOGICAL_REPORT ||--o{ ALERT_RECORD : "logs"
    PSYCHOLOGICAL_REPORT ||--o{ EXCEL_RECORD : "writes"
    PSYCHOLOGICAL_REPORT ||--o{ TOOL_JOB : "queues"
    TOOL_JOB ||--o{ DEAD_LETTER_RECORD : "may create"
    CHAT_SESSION ||--o{ AGENT_RUN_TRACE : "traces"
    TOOL_JOB ||--o{ TOOL_AUDIT_RECORD : "audits"

    USER_ACCOUNT {
        int id PK
        string username
        string display_name
        string password_hash
        string roles_csv
        datetime created_at
    }

    CHAT_SESSION {
        int id PK
        string public_id
        string title
        int user_id FK
        datetime created_at
        datetime updated_at
    }

    CHAT_MESSAGE {
        int id PK
        int user_id FK
        int session_id FK
        string role
        text content
        datetime created_at
    }

    KNOWLEDGE_CHUNK {
        int id PK
        string source
        int source_index
        text content
        text embedding_json
        datetime created_at
    }

    PSYCHOLOGICAL_REPORT {
        int id PK
        int user_id FK
        int session_id FK
        text content
        string intent
        string emotion
        float emotion_score
        string risk_level
        float confidence
        text summary
        datetime created_at
    }

    RISK_CASE {
        int id PK
        int report_id
        string risk_level
        string status
        string owner
        text summary
        text handoff_summary
        string acknowledged_by
        datetime acknowledged_at
    }

    TOOL_JOB {
        int id PK
        int report_id
        string kind
        string status
        int attempts
        int max_attempts
        int depends_on_job_id
        datetime run_after
        text last_error
    }
```

### 表的业务意义

| 表 | 意义 |
| --- | --- |
| `user_accounts` | 登录账号和角色 |
| `chat_sessions` | 一段聊天会话 |
| `chat_messages` | 用户和 assistant 的完整消息 |
| `knowledge_chunks` | 知识库切片 |
| `psychological_reports` | 咨询/风险消息生成的后台报告 |
| `risk_cases` | 中高风险个案闭环 |
| `case_notes` | 个案跟进备注 |
| `alert_records` | 邮件/日志告警结果 |
| `excel_records` | Excel 台账写入记录 |
| `tool_jobs` | 异步工具任务 |
| `dead_letter_records` | 多次失败后进入死信 |
| `agent_run_traces` | Agent 每轮执行轨迹 |
| `tool_audit_records` | 工具治理审计记录 |

---

## 报告和后台闭环

### 什么时候生成报告

只要 intent 不是 `CHAT`，Harness 就调用 `_create_report()`。

报告字段来自 Agent run：

| 字段 | 来源 |
| --- | --- |
| `content` | 学生原始输入 |
| `intent` | Supervisor/Runtime 判断 |
| `emotion` | 风险评估 |
| `emotion_score` | 风险评估 |
| `risk_level` | 风险评估 |
| `confidence` | 风险评估 |
| `summary` | 风险评估摘要 |

### 工具计划

Harness 返回：

```python
AgentToolPlan(report_id=report.id, risk_level=risk_level)
```

`ChatService` 在模型回复完成后调用：

```python
await self.agent_harness.dispatch_tools(outcome.tool_plan)
```

这样学生端不会等 Excel/邮件执行完成才看到回复。

### 工具队列怎么排任务

`ToolQueueService.enqueue_report(report_id, risk_level)`：

| risk | 任务 |
| --- | --- |
| `LOW` | `EXCEL_REPORT` |
| `MEDIUM` | `EXCEL_REPORT`, `CASE_CREATE` |
| `HIGH` | `EXCEL_REPORT`, `CASE_CREATE`, `ALERT_SEND` |

其中 `ALERT_SEND` 依赖 `CASE_CREATE`。

```mermaid
flowchart TB
    report([Psychological report]) --> risk{"Risk level"}
    risk -->|LOW| excel_low["EXCEL_REPORT"]
    risk -->|MEDIUM| excel_medium["EXCEL_REPORT"]
    risk -->|MEDIUM| case_medium["CASE_CREATE"]
    risk -->|HIGH| excel_high["EXCEL_REPORT"]
    risk -->|HIGH| case_high["CASE_CREATE"]
    case_high --> alert_high["ALERT_SEND"]

    excel_low --> done_low([Done])
    excel_medium --> done_medium([Done])
    case_medium --> done_medium
    excel_high --> done_high([Done])
    alert_high --> done_high
```

### ToolQueueWorker 怎么跑

`app/main.py` startup 启动：

```python
worker = get_tool_queue_worker(get_settings())
worker.start()
```

Worker 内部：

1. 启动后台 dispatcher 线程
2. 定时查询 `PENDING` 且 `run_after <= now` 的 jobs
3. 将 job 改成 `RUNNING`
4. 按 job 类型提交到线程池：
   - Excel/Case -> `excel_executor`
   - Alert -> `email_executor`
5. 执行成功 -> `SUCCESS`
6. 执行失败：
   - 未达最大次数 -> 重新 `PENDING`，延后重试
   - 达到最大次数 -> `DEAD`，写 `dead_letter_records`

### 工具实现

文件：`app/services/tools.py`

| 方法 | 作用 |
| --- | --- |
| `write_excel(report)` | 将报告写入 `data/careharbor-risk-ledger.xlsx` |
| `create_case(report)` | 创建或复用 `risk_cases` |
| `send_case_alert(case)` | 发送/记录告警，并更新个案状态 |
| `acknowledge_case(case_id, actor, note)` | 标记个案已接手 |
| `add_case_note(case_id, actor, note)` | 添加个案备注 |
| `notify(report, case)` | 根据 `ALERT_EMAIL_DELIVERY_MODE` 决定 log 或 SMTP |

### 为什么当前不用 SMTP 也能跑

当前：

```env
ALERT_EMAIL_DELIVERY_MODE=log
```

所以高风险告警不会真的发邮件，而是写 `alert_records`，消息大意是：

```text
高风险预警已记录，deliveryMode=log
```

如果要发真实邮件，要改：

```env
ALERT_EMAIL_DELIVERY_MODE=smtp
SMTP_HOST=...
SMTP_USERNAME=...
SMTP_PASSWORD=...
ALERT_EMAIL_FROM=...
ALERT_EMAIL_TO=...
```

---

## MCP 工具服务

文件：`app/mcp_tools/server.py`

项目提供 MCP 工具：

| MCP 工具 | 对应业务 |
| --- | --- |
| `careharbor_excel_report` | 写 Excel 台账 |
| `careharbor_case_create` | 创建风险个案 |
| `careharbor_alert_send` | 发送/记录个案告警 |
| `careharbor_alert_ack` | 确认个案接手 |
| `careharbor_case_note_add` | 添加个案备注 |
| `careharbor_alert_notify` | 对报告直接发送/记录告警 |

默认情况下：

```env
TOOL_QUEUE_ENABLED=true
```

所以后端高风险闭环走内置异步队列，而不是每次通过 MCP stdio 调工具。

如果关闭队列：

```env
TOOL_QUEUE_ENABLED=false
```

`CareHarborMcpToolClient` 会通过：

```python
python -m app.mcp_tools.server
```

启动 MCP server 并调用工具。

---

## Trace 和审计

Trace 保存逻辑在 `app/services/trace.py`。

每轮 Agent run 后，Harness 会调用：

```python
AgentTraceService(self.db).save_run(...)
```

写入 `agent_run_traces`。

记录内容包括：

| 字段 | 内容 |
| --- | --- |
| `intent` | 本轮意图 |
| `risk_level` | 本轮风险 |
| `original_input` | 原始输入 |
| `sanitized_input` | 脱敏输入 |
| `memory_brief` | 记忆摘要 |
| `agent_steps_json` | Agent 步骤 |
| `retrieved_knowledge_json` | RAG 结果 |
| `response_messages_json` | 最终 prompt 消息 |
| `assessment_json` | 风险评估结果 |

这对调试非常重要：

- 学生说了什么
- 脱敏后是什么
- Agent 怎么分类
- 检索到了哪些知识
- 风险评估是什么
- 最后喂给模型的 prompt 是什么

---

## 管理员后台 API

核心接口在 `app/api/routes.py`。

| 接口 | 用途 |
| --- | --- |
| `GET /api/admin/reports` | 最近 100 条心理报告 |
| `GET /api/admin/excel-records` | Excel 写入记录 |
| `GET /api/admin/alerts` | 告警记录 |
| `GET /api/admin/cases` | 风险个案 |
| `GET /api/admin/cases/{case_id}/notes` | 个案备注 |
| `GET /api/admin/tool-jobs` | 工具队列任务 |
| `GET /api/admin/dead-letters` | 死信记录 |
| `GET /api/admin/agent-traces` | Agent 执行轨迹 |
| `GET /api/admin/tool-audits` | 工具审计 |
| `GET /api/admin/conversations/{session_id}` | 会话完整消息 |

这些接口都依赖：

```python
Depends(require_admin)
```

### ReportService

文件：`app/services/report.py`

它负责把 ORM 对象转换成 Pydantic DTO。

例如：

- `PsychologicalReport` -> `ReportResponse`
- `RiskCase` -> `RiskCaseResponse`
- `ToolJob` -> `ToolJobResponse`
- `ChatMessage` -> `ConversationMessageResponse`

### 已修复的隐藏 bug

之前 `agent_run_traces()`、`tool_audits()`、`conversation()` 在 `ReportService` 里的缩进错了，导致：

- `/api/admin/agent-traces` 可能报错
- `/api/admin/tool-audits` 可能报错
- `/api/admin/conversations/{session_id}` 可能报错

现在已修复为 `ReportService` 的实例方法。

---

## 事件驱动多 Agent runtime

虽然当前 `.env` 使用：

```env
AGENT_FRAMEWORK=langgraph
```

项目还实现了一个更高级的事件驱动 runtime：

```text
app/agents/event_driven_runtime.py
app/agents/events.py
app/agents/coordinator.py
app/agents/autonomous.py
app/agents/registry.py
```

### 核心思想

LangGraph runtime 是“控制器按状态选择下一个 Agent”。

事件驱动 runtime 是“Coordinator 维护任务板，Agent 自己判断要不要认领任务”。

### 黑板结构

`CollaborationBlackboard` 包含：

| 字段 | 作用 |
| --- | --- |
| `tasks` | 当前任务板 |
| `messages` | Agent 间消息 |
| `artifacts` | Agent 产物，如 intent/risk/context/response |
| `events` | 事件流 |
| `final_artifact_id` | 最终被采纳的回复方案 |

### Agent 角色

| Agent | 能力 | 产物 |
| --- | --- | --- |
| `UnderstandingAgent` | 理解输入 | `intent` artifact |
| `SafetyAgent` | 风险评估/安全审查 | `risk`, `safety_review`, `critique` |
| `ContextAgent` | 记忆 + RAG + skill | `context` |
| `ResponseAgent` | 回复方案 | `response_proposal` |
| `CoordinatorAgent` | 任务板、预算、最终采纳 | `FINAL_ACCEPTED` event |

### 事件驱动流程

```mermaid
flowchart TB
    start([Turn started]) --> root_task["Coordinator creates root task"]
    root_task --> derive["Derive missing work"]
    derive --> open_tasks["Open tasks"]
    open_tasks --> claim{"Agents claim tasks"}
    claim --> understand["UnderstandingAgent publishes intent"]
    claim --> safety["SafetyAgent publishes risk"]
    claim --> context["ContextAgent publishes context"]
    understand --> derive
    safety --> derive
    context --> derive
    derive --> response["ResponseAgent publishes response proposal"]
    response --> review["SafetyAgent reviews response"]
    review --> approved{"Approved?"}
    approved -->|No| revise["Create revision task"]
    revise --> response
    approved -->|Yes| accept["Coordinator accepts final"]
    accept --> done([Return AgentRunResult])
```

### 为什么保留这个 runtime

它更接近“自治多 Agent”：

- Agent 可以独立决定是否认领任务
- SafetyAgent 可以审查 ResponseAgent 的候选回复
- Coordinator 不硬编码固定顺序，而是维护预算和采纳规则
- 每个 Agent 可以有私有记忆、独立模型配置、工具权限

但当前默认 `langgraph` 更稳定、路径更清楚，适合本地演示和调试。

---

## RAG 评估和工程 Harness

### RAG 评估

文件：`app/rag_eval/runner.py`

运行：

```bash
python -m app.rag_eval.runner
```

它会：

1. 启动 schema
2. seed 内置知识库
3. 读取 `app/rag_eval/careharbor-rag-eval.json`
4. 对每个 question 只调用一次 embedding，同时评估纯向量、纯 BM25、BM25 降级和最终混合链路
5. 通过精确 chunk qrels 计算：
   - `Recall@K`
   - `Precision@K`
   - `MRR`
   - `NDCG@K`
   - `MAP@K`
   - `HitRate`
   - `No-answer Accuracy / False-positive Rate`
6. 写入 `target/rag-eval-report.json`

### 工程 Harness

文件：`app/harness/runner.py`

运行：

```bash
python -m app.harness.runner
```

它会用：

- SQLite 临时库
- mock AI
- 内存版短期记忆
- 本地知识库

测试这些链路：

| Harness | 覆盖内容 |
| --- | --- |
| Risk Safety Harness | 高风险识别、报告、工具入队、学生端不暴露后台标签 |
| Agent Routing Harness | CHAT/CONSULT/RISK 路由和 Agent 步骤 |
| Standard Skills Harness | `skills/*/SKILL.md` 加载和选择 |
| RAG Harness | RAG 召回指标 |
| API Harness | 健康检查、认证、SSE、知识库接口 |
| Tool Queue Harness | Excel、个案、告警、重试、死信 |

---

## 测试体系

当前 `tests/` 使用 Python 标准库 `unittest`。

| 测试文件 | 作用 |
| --- | --- |
| `test_event_driven_multi_agent.py` | 事件驱动多 Agent 的任务/产物/采纳逻辑 |
| `test_memory_compaction.py` | 记忆压缩 |
| `test_privacy_and_assessment.py` | 脱敏和风险评估 |
| `test_skills.py` | Skill registry 加载与校验 |
| `test_tool_governance.py` | 工具权限策略 |

运行：

```bash
python -m unittest discover -s tests
```

你当前机器上的普通 `python` 命令曾经被系统拒绝访问，所以实际本地运行时可能需要：

- 用 Docker 容器执行
- 或指定已安装 Python 路径
- 或先修复本机 Python 环境

---

## 当前隐藏 bug 和修复记录

### 已修复：Docker 镜像漏拷 `skills/`

现象：

```text
发送失败：network error
```

后端日志：

```text
SkillLoadError: required standard skill not found: supportive_response_baseline
```

原因：

- `Dockerfile` 只复制了 `app/`
- 没复制 `skills/`
- `CounselorAgent` 需要读取标准 skill

修复：

```dockerfile
COPY skills ./skills
```

### 已修复：SSE 异常会变成浏览器 network error

原因：

- `ChatService.stream_chat()` 原来没有最外层异常捕获
- 生成器中途异常会让 HTTP 流断掉
- 浏览器只能显示 network error

修复：

- 捕获异常
- 记录日志
- 返回 `event: error`

### 已修复：ReportService 方法缩进错误

原因：

- `agent_run_traces`
- `tool_audits`
- `conversation`

这几个方法没有正确缩进在 `ReportService` 类里。

影响：

- 管理员 trace 接口可能失败
- 工具审计接口可能失败
- 会话档案接口可能失败

修复：

- 将它们恢复为 `ReportService` 实例方法

### 仍建议后续修复：源码中文字符串编码

现象：

- 源码里部分中文字符串显示为乱码
- 前端页面文案可能出现乱码

影响：

- 不一定影响核心逻辑
- 但影响界面体验、日志可读性、后续维护

建议：

1. 全项目统一 UTF-8
2. 重写 `app/static/*.html` 和 `*.js` 中的中文文案
3. 重写 `app/services/ai.py` 里的中文 prompt 常量
4. 重写 `skills` 和 `knowledge` 中必要文案时注意保留语义
5. 加一个小脚本扫描疑似 mojibake 字符串

### 仍建议后续改进：工具治理未接入 worker

`app/services/tool_governance.py` 定义了工具策略：

- 哪些风险等级允许执行哪个工具
- 记录 `ToolAuditRecord`

但 `ToolQueueWorker._execute()` 当前没有调用：

```python
ToolGovernanceService.require_allowed(...)
```

影响：

- 测试覆盖了 policy registry
- 但实际 worker 执行路径还没有强制记录审计

建议：

- 在 `_run_job()` 或 `_execute()` 前后接入 `ToolGovernanceService`
- 每个 job 创建 `ToolAuditRecord`
- BLOCKED 的工具不要执行

---

## 如何继续开发

### 想改聊天回复风格

优先看：

```text
app/services/ai.py
skills/*/SKILL.md
app/agents/runtime.py
```

改法：

- 普通问题风格：改 `PromptTemplates.answer_system_prompt()` 的 `CHAT` 分支
- 心理支持风格：改 `CONSULT/RISK` 分支
- 高风险处理：改 `high_risk_safety_plan/SKILL.md`
- 咨询通用语气：改 `supportive_response_baseline/SKILL.md`

### 想改路由判断

看：

```text
app/agents/runtime.py
app/services/ai.py
app/services/assessment.py
```

关键函数：

- `_classify()`
- `has_high_risk_signal()`
- `has_consult_signal()`
- `PsychologicalAssessmentService.assess()`

### 想改知识库

看：

```text
app/knowledge/*.md
app/services/knowledge.py
app/rag_eval/careharbor-rag-eval.json
```

方式：

- 直接改内置 Markdown，重启后 `seed_data()` 会同步
- 后台上传文件，走 `/api/admin/knowledge/file`
- 修改切块参数，改 `.env`

### 想接 OpenAI embeddings 和 Chroma

配置：

```env
OPENAI_API_KEY=...
KNOWLEDGE_VECTOR_ENABLED=true
KNOWLEDGE_VECTOR_REQUIRED=false
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
CHROMA_PERSIST_DIR=data/chroma
```

然后后台调用：

```text
POST /api/admin/knowledge/rebuild-vector
```

如果没有 key，保持：

```env
KNOWLEDGE_VECTOR_ENABLED=false
```

即可使用本地 BM25。

### 想接真实邮件

配置：

```env
ALERT_EMAIL_DELIVERY_MODE=smtp
SMTP_HOST=smtp.example.com
SMTP_PORT=587
SMTP_USERNAME=your-account@example.com
SMTP_PASSWORD=your-password
SMTP_USE_TLS=true
ALERT_EMAIL_FROM=your-account@example.com
ALERT_EMAIL_TO=counselor@example.com,admin@example.com
```

注意：

- 邮件只对高风险 `ALERT_SEND` 有意义
- 中风险只建个案，不发高风险告警
- 本地演示建议继续用 `log`

### 想让管理员能确认个案

后端工具里已有：

- `acknowledge_case()`
- `add_case_note()`
- MCP 工具 `careharbor_alert_ack`
- MCP 工具 `careharbor_case_note_add`

但 HTTP API 和前端按钮还没完整暴露。

建议新增：

```text
POST /api/admin/cases/{case_id}/ack
POST /api/admin/cases/{case_id}/notes
```

然后在 `admin.js` 里加按钮。

---

## 日常运维命令

### 查看服务

```powershell
cd E:\Document\careharbor-py
docker compose ps
```

### 启动

```powershell
cd E:\Document\careharbor-py
docker compose up -d
```

### 重建 app

```powershell
cd E:\Document\careharbor-py
docker compose up -d --build app
```

### 停止

```powershell
cd E:\Document\careharbor-py
docker compose down
```

### 看 app 日志

```powershell
cd E:\Document\careharbor-py
docker compose logs --tail=200 app
```

### 检查健康状态

PowerShell：

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8080/actuator/health
```

预期：

```json
{"status":"UP"}
```

### 检查模型状态

```powershell
$pair = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes('student:student123'))
Invoke-RestMethod -Uri http://127.0.0.1:8080/api/agent/status -Headers @{Authorization="Basic $pair"}
```

关键字段应类似：

```json
{
  "provider": "ollama",
  "model": "careharbor-qwen25-7b-ft",
  "realModelEnabled": true
}
```

---

## 你应该怎么在脑子里理解它

最简单的心智模型：

```text
前端只是聊天壳子
API 只是门口和流式管道
Harness 是一轮业务总管
Runtime 是多 Agent 决策机
AI Client 是模型适配器
KnowledgeService 是知识库检索器
Assessment 是安全判断器
MySQL 是事实账本
Redis 是短期记忆
ToolQueue 是后台闭环执行器
Admin 是审计和干预入口
```

更口语一点：

1. 学生说一句话
2. 系统先判断这是不是普通问题、咨询问题、还是风险问题
3. 普通问题直接陪聊/回答
4. 咨询问题会查校园心理知识库，做风险评估，再给支持性回复
5. 风险问题会强制安全优先，后台生成报告
6. 报告不会给学生看，但管理员后台可见
7. 高风险会进入台账、个案和告警
8. 所有关键过程都有 trace，方便事后审计和调试

---

## 文件索引

| 你想看什么 | 从哪里开始 |
| --- | --- |
| FastAPI 启动 | `app/main.py` |
| API 路由 | `app/api/routes.py` |
| Basic Auth | `app/core/security.py` |
| 配置 | `app/core/config.py` |
| 数据库连接 | `app/core/database.py` |
| 默认账号和知识库 seed | `app/core/bootstrap.py` |
| ORM 表 | `app/models/entities.py` |
| SSE 聊天 | `app/services/chat.py` |
| 单轮业务编排 | `app/agents/harness.py` |
| Runtime 选择 | `app/agents/factory.py` |
| 自研 Agent loop | `app/agents/runtime.py` |
| LangGraph loop | `app/agents/langgraph_runtime.py` |
| 事件驱动 Agent | `app/agents/event_driven_runtime.py` |
| 模型调用 | `app/services/ai.py` |
| 风险评估 | `app/services/assessment.py` |
| 短期记忆 | `app/services/memory.py` |
| RAG 检索 | `app/services/knowledge.py` |
| Chroma 向量 | `app/services/vector_store.py` |
| Skill 加载 | `app/services/skills.py` |
| 报告查询 | `app/services/report.py` |
| 工具实现 | `app/services/tools.py` |
| 工具队列 | `app/services/tool_queue.py` |
| MCP server | `app/mcp_tools/server.py` |
| 学生前端 | `app/static/student.html`, `app/static/student.js` |
| 管理后台 | `app/static/admin.html`, `app/static/admin.js` |
| Docker 启动 | `Dockerfile`, `docker-compose.yml` |

---

## 最后一张总图

```mermaid
flowchart TB
    student([Student message]) --> auth["Basic Auth"]
    auth --> sse["SSE chat route"]
    sse --> harness["Agent harness"]
    harness --> memory["Load memory"]
    memory --> classify{"Intent"}
    classify -->|CHAT| companion["Companion response prompt"]
    classify -->|CONSULT| rag["RAG retrieval"]
    classify -->|RISK| rag
    rag --> assess["Risk assessment"]
    assess --> counselor["Counselor response prompt"]
    companion --> model["Ollama stream"]
    counselor --> model
    model --> frontend["Token stream to frontend"]
    frontend --> save_reply["Save assistant message"]
    save_reply --> report_decision{"Report needed?"}
    report_decision -->|No| end_chat([End])
    report_decision -->|Yes| report["Save psychological report"]
    report --> trace["Save agent trace"]
    trace --> queue["Enqueue tools"]
    queue --> excel["Excel ledger"]
    queue --> case_check{"Medium or high?"}
    case_check -->|Yes| case["Risk case"]
    case_check -->|No| end_report([End])
    case --> alert_check{"High?"}
    alert_check -->|Yes| alert["Alert record or SMTP"]
    alert_check -->|No| end_case([End])
    alert --> admin["Admin dashboard"]
    excel --> admin
    case --> admin
```

读懂这张图，你就读懂了 CareHarbor 的主线。
