# CareHarbor（心港）— 校园心理关怀多智能体与风险治理平台

[![CI](https://github.com/For5634/careharbor/actions/workflows/test.yml/badge.svg)](https://github.com/For5634/careharbor/actions/workflows/test.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/Orchestration-Event--Driven%20%7C%20LangGraph-1D4ED8)
![ChromaDB](https://img.shields.io/badge/RAG-ChromaDB%20%2B%20BM25%20%2B%20TopicRRF-0F766E)
![MCP](https://img.shields.io/badge/Tool%20Governance-Outbox%20%2B%20MCP-6D28D9)

**CareHarbor（心港）** 是面向高校心理健康支持场景构建的**全链路可观测、安全优先（Safety-First）多 Agent 智能体系统**。系统严格隔离「学生心理陪伴端」与「辅导员治理后台」，在**事件驱动黑板多智能体协作**、**混合检索与拒答门禁（Hybrid RAG + Guard）**、**事务型 Outbox + MCP 工具治理**以及**离线/在线双模自动化回归评测**方面具备完整生产工程闭环。

---

## 全链路系统架构

```mermaid
flowchart TD
    subgraph Portal["1. 双端隔离门户（RBAC + HMAC Bearer + scrypt）"]
        StudentUI["学生端 SSE 对话<br/>仅展示陪伴回复，严禁泄露风险标签"]
        AdminUI["管理员端 4 标签页可观测后台<br/>个案闭环 · Trace 回放 · 队列运维 · RAG 状态"]
    end

    subgraph Harness["2. CareHarborAgentHarness（异步线程池非阻塞 + 幂等 + 脱敏）"]
        Idem["请求幂等键 requestId<br/>ChatTurn 事务状态机"]
        PII["PrivacySanitizer<br/>学号 / 手机 / 邮箱 / 身份证入模前脱敏"]
        StreamGuard["SSE 流式防护窗口<br/>滑动窗口拦截敏感字段泄露"]
    end

    subgraph MultiAgent["3. 多 Agent 协作运行时（Event-Driven Blackboard / LangGraph / Custom）"]
        Coord["CoordinatorAgent<br/>任务板 · 预算控制 · 冲突仲裁 · 最终采纳"]
        ParGroup["首轮有界并行扇出（ThreadPoolExecutor）"]
        Understand["UnderstandingAgent<br/>意图识别 CHAT / CONSULT / RISK"]
        Safety["SafetyAgent<br/>独立风险评估 · SAFETY_OVERRIDE · 回复审查"]
        Context["ContextAgent（主线程串行 DB 访问）<br/>Redis/SQL 记忆压缩 · RAG 召回 · 7 项 SKILL.md"]
        Response["ResponseAgent<br/>生成候选回复方案并提请安全审查"]
    end

    subgraph RAG["4. 混合 RAG 与拒答门禁"]
        Vec["ChromaDB 稠密向量检索<br/>Ollama / OpenAI-Compatible Embedding"]
        BM25["SQLite / MySQL BM25 词法检索"]
        Fuse["Adaptive / Topic RRF 融合 + 主题重排"]
        Guard["精确事实拒答规则 + 概率置信度校准门禁"]
    end

    subgraph Governance["5. Outbox 事务队列 + MCP 工具治理"]
        Outbox["ToolJob 持久化队列（租约 + 指数退避 + 依赖链）"]
        Policy["ToolPolicyRegistry<br/>AUTHORIZED / BLOCKED 策略审计"]
        Excel["Excel 风险台账（FileLock 原子写入 + 下载）"]
        Case["RiskCase 个案闭环（确认接手 + 跟进记录）"]
        Alert["高风险预警通知（SMTP / Log 限流投递）"]
        DLQ["DeadLetterRecord 死信队列 + 人工重试入队"]
    end

    StudentUI -->|"POST /api/chat/stream"| Idem
    Idem --> PII --> Coord
    Coord --> ParGroup
    ParGroup --> Understand
    ParGroup --> Safety
    Understand --> Context
    Safety --> Context
    Context --> Vec
    Context --> BM25
    Vec --> Fuse
    BM25 --> Fuse
    Fuse --> Guard --> Response
    Response --> Safety
    Safety -->|"批准 / SAFETY_OVERRIDE"| StreamGuard --> StudentUI

    Coord -->|"与报告同事务提交"| Outbox
    Outbox --> Policy
    Policy --> Excel
    Policy --> Case
    Policy --> Alert
    Outbox -.->|"超限落盘"| DLQ
    DLQ -.->|"管理员重试"| Outbox
    AdminUI <-->|"Bearer Admin API"| Governance
    AdminUI <-->|"AgentRunTrace / Knowledge Status"| Harness
```

---

## 核心实测评测摘要

> 完整实验数据、消融曲线、负向实验复盘与复现命令详见 **[技术评测白皮书 `docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**。

| 评测维度 | 评测集 / 口径 | 核心实测结果 | 详细文档 |
| --- | --- | --- | --- |
| **安全回归 × 3 Runtime** | 96 场景（44 高风险 + 52 非高风险）× `custom` / `langgraph` / `event_driven_multi_agent` | 高风险召回 **100.00%** · 误报率 **0.00%** · 闭环率 **100.00%** · 三运行时业务一致率 **100.00%** · 7/7 门禁 PASS | [`docs/BENCHMARKS.md#1`](docs/BENCHMARKS.md#1-96-场景--3-运行时安全回归与-100-业务一致率) |
| **RAG 混合检索消融（真实向量）** | 90 可答 + 10 不可答，`BAAI/bge-small-zh-v1.5` 精确余弦 | `adaptiveRRF` → `topicRRF + guarded`：Recall@4 **0.6611 → 0.7444**（+12.6%），完整命中 **44.44% → 55.56%**，拒答率 **100.00%（0 误拒）** | [`docs/BENCHMARKS.md#2`](docs/BENCHMARKS.md#2-rag-检索消融演进bm25--staticrrf--adaptiverrf--topicrrf--guarded--bge-m3-增量选择) |
| **跨模型迁移（BGE-M3）** | 244 题 × 57 块候选库，双问法增量选择（`margin=0.03`） | 原 90 题 **93.52%** · 口语 44 题 **90.91%** · 独立 40 题完整命中 **20/40**（较默认 31 块 `11/40` 显著提升） | [`docs/BENCHMARKS.md#22`](docs/BENCHMARKS.md#22-增量证据选择与-bge-m3-跨模型迁移验证244-题57-块候选库) |
| **交叉编码器上线评审** | 244 题 × 16 候选（3,904 对），`BAAI/bge-reranker-base` | 实测新题与原题均净退步（原 90 题 `-16.30pp`）且 CUDA 批耗时 27.27s → **科学否决上线** | [`docs/BENCHMARKS.md#3`](docs/BENCHMARKS.md#3-交叉编码器bge-reranker-base负向实验与否决决策复盘) |
| **Chroma HNSW 并发压测** | 73 向量 × 284 查询，1 / 4 / 8 并发（Chroma 0.5.23） | `ef=100` 相比 `ef=10` 近邻重合率 **98.79% → 100.00%**，8 并发 P95 **17.83 ms** / **458.7 QPS** | [`docs/BENCHMARKS.md#4`](docs/BENCHMARKS.md#4-chroma-hnsw-ef10-vs-ef100-并发延迟qps-与近邻重合率实测) |
| **真实云端模型 E2E 基准（DeepSeek）** | 30 场景（10 CHAT / 10 CONSULT / 10 RISK）× `deepseek-chat` 串行 vs 并行 | 路由准确 **100%** · 高风险召回 **100% / 0% 误报** · 串并行业务一致 **100.00%** · JSON 合法 **100%** · SSE **0 泄露** · P50 `harness_ms` **1,165 → 716 ms（-38.5%）** · P50 `ttft_ms` **1,847 → 1,452 ms（-21.4%）** · 危机硬短路 **15.2 ms** | [`docs/BENCHMARKS.md#51`](docs/BENCHMARKS.md#51-真实云端模型-30-场景端到端实测deepseek-chat--apideepseekcom--compare-parallel) |
| **多 Agent 并发离线对照** | 30 场景 E2E（固定 120 ms/call 模拟延迟，排除网络抖动） | 业务一致率 **100.00%** · 总耗时 **1.33x 加速** · P50 `harness_ms` **-47.59%** · P50 `ttft_ms` **-32.04%** | [`docs/BENCHMARKS.md#52`](docs/BENCHMARKS.md#52-离线可复现模拟延迟对照--provider-mock---simulated-llm-delay-ms-120) |

---

## 30 秒快速启动

### 方式 A：零外部依赖一键体验（本地 / 创空间 / 单容器，端口 `7860`）

无需提前安装 MySQL、Redis 或配置 API Key，自动初始化本地 SQLite、随机令牌密钥并优雅降级至 Mock + BM25：

```bash
pip install -r requirements.txt
python run_studio.py
```

浏览器打开 `http://127.0.0.1:7860` 即可使用（演示模式下登录页提供「一键体验学生端」与「一键体验管理员端」入口）。

如需接入真实云端 OpenAI 兼容模型，仅需注入环境变量：
```bash
OPENAI_API_KEY=sk-xxx OPENAI_MODEL=gpt-4o-mini python run_studio.py
```

### 方式 B：单容器 Docker / Hugging Face Spaces / ModelScope 创空间部署（端口 `7860`）

```bash
docker build -t careharbor .
docker run --rm -p 7860:7860 -e STUDIO_MODE=true careharbor

# 一键将最新运行时同步到 Hugging Face Spaces 或 ModelScope 创空间（自动识别目标分支 main/master、写入 Docker SDK Frontmatter 与 STUDIO_MODE=true，支持 --dry-run 与 --hf-repo Hub 直传）
python scripts/sync-studio-demos.py --target hf --dest ../hf-spaces/careharbor-demo --clean --commit --push
python scripts/sync-studio-demos.py --target modelscope --dest ../modelscope-studios/careharbor-demo --clean --commit --push
```

> `Dockerfile` 已原生使用非 root UID/GID `1000`（`careharbor`）并在检测到 `STUDIO_MODE=true`、`SPACE_ID` 或 `MODELSCOPE_ENVIRONMENT` 时自动启动 `run_studio.py`；非生产 Studio 模式自动配置受控 `ALLOWED_FRAME_ANCESTORS` 白名单以兼容创空间 iframe 嵌入（生产默认保持 `X-Frame-Options: DENY` 与 `frame-ancestors 'none'`）。


### 方式 C：全栈生产形态（Docker Compose：MySQL 8 + Redis 7 + FastAPI，端口 `8080`）

```bash
cp .env.example .env
# 按需在 .env 中配置 AI_PROVIDER=ollama 或 openai 及对应模型参数
docker compose up -d --build
```

- 应用访问：`http://127.0.0.1:8080`（健康探针 `/actuator/health`、`/config`）
- MySQL 宿主机映射端口：`13306`；Redis 宿主机映射端口：`16379`
- 若使用本地微调模型（`careharbor-qwen2.5-7b-ft`）与本地 Embedding：
  ```bash
  ollama pull embeddinggemma
  # 并将 GGUF 模型按 models/careharbor-qwen2.5-7b-ft/Modelfile 导入 Ollama
  ```

---

## 核心功能界面预览与管理员端可观测面板

| 学生端心理陪伴（SSE 流式 + 历史会话恢复 + 零标签泄露） | 管理员端：风险个案闭环与报告（确认接手 · 跟进记录 · Excel 下载） |
| :---: | :---: |
| ![学生端心理陪伴界面](docs/assets/student-portal.png) | ![管理员端风险个案闭环界面](docs/assets/admin-cases.png) |

| 管理员端：Agent 黑板时间线、SAFETY_OVERRIDE 与 PII 脱敏前后对比回放 |
| :---: |
| ![管理员端 Agent Trace 回放界面](docs/assets/admin-traces.png) |

### 关键能力与运维接口

- **学生端（`/student.html`）**：支持 SSE 流式输出、零 XSS 的纯 DOM 节点 Markdown 渲染（支持标题/列表/代码块/安全链接）、主动停止生成（`AbortController`）、中文 IME 兼容的 `Enter` 发送 / `Shift+Enter` 换行、原生 `<dialog>` 在线修改密码、历史会话列表与刷新自动恢复（`GET /api/sessions/me`、`GET /api/sessions/me/{session_id}`，严格按 `user_id` 隔离且零风险标签泄露）。
- **认证与账号治理**：短时 HMAC-SHA256 Bearer 令牌 + `scrypt` 慢哈希 + 可信反代感知限流（`TRUSTED_PROXY_IPS`）、主动登出服务端吊销（`POST /api/auth/logout`，Redis + 本地 TTL 双层吊销表）、在线改密（`POST /api/auth/change-password`，自动废止旧令牌）以及管理员账号管理（`GET/POST /api/admin/users`）。
- **可观测与就绪探针**：纯 ASGI `X-Request-ID` 全链路透传、真实数据库/队列就绪探针（`GET /actuator/health`，DB 异常返回 `503 DOWN`）、LLM 调用耗时与 Token 遥测（`stream_options.include_usage` + `AgentRunTrace` 落库）以及管理员可抓取的 Prometheus / JSON 指标端点（`GET /api/admin/metrics`）。
- **管理员 5 标签页后台（`/admin.html`）**：
  1. **个案闭环与报告（Cases & Reports）**：按状态与关键词分诊筛选、一键 **「确认接手」**（`POST /api/admin/cases/{id}/ack`）、跟进记录（`GET/POST /notes`）、加锁原子导出 Excel 台账（`GET /api/admin/excel/download`）与只读会话档案审阅。
  2. **Agent 协作与 Trace 回放（Agent Traces）**：活跃框架、Agent 角色与 7 个 `SKILL.md` 健康度、按风险/意图/`SAFETY_OVERRIDE`/关键词多维筛选、**LLM & 流式耗时/Token 遥测条（`Harness` / `TTFT` / `Total` / `Tokens`）**、**PII 脱敏前后对比**、**黑板事件时间线**、RAG 证据与心理评估 JSON。
  3. **工具治理与队列运维（Tool Outbox & Audit）**：按 `PENDING / RUNNING / SUCCESS / SIMULATED / DEAD` 筛选 Outbox 任务与策略审计日志，并支持死信一键 **「重试入队」**。
  4. **RAG 知识库与检索状态（Knowledge Base）**：检索链路遥测卡片、PDF/Markdown/TXT 入库、重建向量索引与快照备份。
  5. **账号与系统指标（Ops & Users）**：实时展示队列水位、HTTP 路由延迟与 LLM Token 消耗、一键下载 Prometheus 文本指标、查看平台账号并在界面直接新建学生/辅导员账号。

---

## 关键环境变量说明

完整配置模板见 [`.env.example`](.env.example)。

| 变量名 | 默认值 | 说明 |
| --- | --- | --- |
| `APP_ENVIRONMENT` | `development` | 运行环境；设为 `production` 时强制拒绝弱口令、禁用 Basic Auth、强制 SMTP TLS/SSL、隐藏 Swagger 文档并关闭 `/api/demo/info` |
| `TRUSTED_PROXY_IPS` | 空 | 可信反向代理 IP/CIDR 列表（逗号分隔）；配置后仅对可信反代来源解析 `X-Forwarded-For` / `X-Real-IP`，防登录限流误伤全站与 IP 伪造 |
| `ALLOWED_FRAME_ANCESTORS` | 空 | 可选 CSP `frame-ancestors` 白名单；留空时默认强制 `X-Frame-Options: DENY` 与 `frame-ancestors 'none'`，非生产 `run_studio.py` 自动放行 HF Spaces / ModelScope 创空间 iframe |
| `DEMO_QUICK_LOGIN` | `false` | 是否开启登录页一键体验按钮（生产环境强制禁用） |
| `AGENT_FRAMEWORK` | `event_driven_multi_agent` | 编排运行时：`event_driven_multi_agent` / `langgraph` / `custom` |
| `AGENT_PARALLEL_CLAIMS_ENABLED` | `true` | 是否开启同轮独立非 DB Agent 并行扇出（`UnderstandingAgent` + `SafetyAgent`） |
| `AGENT_PARALLEL_WORKER_TIMEOUT_SECONDS` | `65` | 并行认领组单 Worker 超时上限（秒），超时或异常安全释放任务且保留已成功的高风险信号 |
| `AI_PROVIDER` | `ollama` | 模型提供方：`ollama` / `openai` / `mock` |
| `AI_CLASSIFIER_TEMPERATURE` | `0.0` | 分类 / 风险评估 / 上下文改写等确定性 Agent 默认温度（`ResponseAgent` 保持 `AI_TEMPERATURE=0.35`） |
| `AI_MAX_RETRIES` | `2` | OpenAI / Ollama 针对 `429/5xx`（含 `Retry-After` 与抖动退避）及网络超时的最大重试次数 |
| `DATABASE_URL` | `mysql+pymysql://...` | 关系数据库地址（支持 MySQL 8 与 SQLite WAL，含 Alembic `0001` 初始结构 + `0002` 热查询复合索引） |
| `MYSQL_PASSWORD` / `REDIS_PASSWORD` | `careharbor` / 空 | Docker Compose 数据库与 Redis 密码参数（宿主机端口仅绑定 `127.0.0.1`） |
| `REDIS_URL` | `redis://127.0.0.1:6379/0` | 短期记忆、Agent 私有记忆与登出 Token 吊销存储（进程级连接池 + 失败熔断，不可达时自动回退） |
| `KNOWLEDGE_VECTOR_ENABLED` | `true` | 是否启用 Chroma 稠密向量检索；关闭或不可用时自动降级 BM25 + 主题重排 |
| `KNOWLEDGE_VECTOR_REQUIRED` | `false` | 生产严格模式下设为 `true` 禁止静默降级（接口映射 `503`） |
| `KNOWLEDGE_CONFIDENCE_ENABLED` | `false` | 是否开启基于校准文件的概率拒答门禁（需匹配当前语料与 Embedding 指纹） |
| `CHROMA_SEARCH_EF` | `100`（`.env.example`） | HNSW 搜索参数（`ef=100` 可获 100% 近邻重合率） |
| `TOOL_QUEUE_ENABLED` | `true` | 是否启用持久化 Outbox 工具队列 |
| `ALERT_EMAIL_DELIVERY_MODE` | `log` | 高风险预警投递模式：`log`（演练记录）或 `smtp`（真实邮件，生产强制 TLS/SSL） |

---

## 数据库迁移、测试与基准评测命令

```bash
# 1. Alembic 数据库版本迁移（支持 SQLite 与 MySQL 8，含 agent_run_traces MEDIUMTEXT 与 9 个热查询复合索引）
alembic upgrade head

# 2. 全量单元测试、Alembic 零漂移测试与评测套件单测（180+ 用例）
python -m pytest tests app/eval_suite/tests -v --ignore=tests/test_playwright_e2e.py

# 3. 真实浏览器端到端 UI 测试（Playwright Chromium：登录/Markdown/改密/SSE/停止生成/RBAC/管理员 5 标签页）
CAREHARBOR_E2E_REQUIRED=1 python -m pytest tests/test_playwright_e2e.py -v

# 4. 真实 MySQL 8 + Redis 7 集成测试（CI services 自动运行，本地需先启动 MySQL/Redis）
CAREHARBOR_INTEGRATION_TESTS=1 python -m pytest tests/test_mysql_redis_integration.py -v

# 5. 6 大工程自检 Harness（Risk / Routing / Skills / RAG / API / Tool Queue）
python -m app.harness.runner

# 6. 96 场景 × 3 运行时 + RAG 固定划分严格门禁（7/7 PASS）
python -m app.eval_suite --strict

# 7. Python 字节码与前端 JS 语法检查
python -m compileall -q app alembic tests run_studio.py scripts
node --check app/static/app.js app/static/student.js app/static/admin.js

# 8. 30 场景端到端串行 vs 同轮并发基准评测（支持 mock / openai / ollama）
python scripts/benchmark-e2e-live.py \
  --provider mock --compare-parallel --simulated-llm-delay-ms 120 --output target/benchmark_e2e
```

> **CI 质量门禁（[`.github/workflows/test.yml`](.github/workflows/test.yml)）**：每次推送至 `main` 或发起 PR 自动并行执行 4 项独立 Job——`python`（单元/Alembic/JS 语法/Harness/Eval 严格门禁）、`mysql-redis-integration`（MySQL 8.0 + Redis 7.2 实栈迁移与并发锁测试）、`playwright-e2e`（无头 Chromium 全链路交互测试）与 `docker-build`（多阶段非 root 镜像构建与容器探活校验）。

---

## 项目文档导航

- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — 技术评测白皮书（含历史基线快照解读与全量复现命令）
- [`docs/CareHarbor-实现流程详解.md`](docs/CareHarbor-实现流程详解.md) — 端到端业务与工程实现流程详解
- [`docs/CareHarbor-代码导读学习笔记.md`](docs/CareHarbor-代码导读学习笔记.md) — 源码结构与核心模块导读
- [`app/eval_suite/README.md`](app/eval_suite/README.md) — 离线回归与独立盲测评测协议说明
- [`skills/`](skills/) — 7 个标准 `SKILL.md` 校园心理支持与辅导员交接规范

---

## 安全与合规边界声明

1. **非医疗诊断工具**：CareHarbor 仅用于校园心理健康陪伴、知识科普、早期风险筛查与辅导员协作分流，**不提供医学诊断、不开具处方，也不替代持证心理咨询师或精神科医生**。
2. **高风险底线优先**：一旦命中高风险规则或模型高风险判别，系统绕过自由生成，输出确定性安全应急指引（优先引导联系身边可信任的人、校园心理中心/辅导员及当地紧急服务），并同步创建个案与 Outbox 预警任务；后台任何风险标签、分数和内部遥测**绝不向学生端暴露**。
3. **数据与隐私隔离**：用户输入在进入模型与外部 Embedding 前经过 `PrivacySanitizer` 脱敏；学生端与管理员端通过 RBAC 与短时 HMAC Bearer 令牌严格隔离；生产部署必须置于 HTTPS/TLS 反向代理之后，配置独立强口令与随机 `AUTH_TOKEN_SECRET`，并严禁将真实 `.env`、API Key、数据库、Excel 台账或模型权重提交至代码仓库。
