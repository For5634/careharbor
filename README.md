# CareHarbor Python

## 核心能力

- 学生端 SSE 流式聊天，前端可展示打字机式输出。
- 账号密码登录后签发短时 HMAC Bearer 令牌，支持学生和管理员角色隔离；密码使用随机盐 scrypt 存储，旧 SHA-256 记录在成功登录后自动升级。
- LangGraph 多 Agent 工作流：Memory、Supervisor、Knowledge、RiskGuardian、Companion、Counselor，未安装 LangGraph 时自动回退到自研有限循环 runtime。
- 动态路由 RAG：先判断 `CHAT / CONSULT / RISK`，普通问题不查知识库，咨询和风险场景才进入检索增强。
- Chroma 向量 RAG 知识库：支持 Markdown、txt、PDF 文件上传，自动切块；默认使用本地 Ollama embedding，也可显式切换 OpenAI-compatible embedding。查询时由 ChromaDB 与 BM25 双路召回，经加权 RRF 融合后进入本地 reranker，向量不可用时保留 BM25 兜底。
- 心理风险评估：高风险词典优先、LLM JSON 评估、关键词兜底。
- 后台报告：记录情绪标签、情绪分数、风险等级、置信度和摘要，但学生端不展示后台评估结果。
- 数据闭环：咨询/风险消息完整写入 MySQL，短期上下文写入 Redis，高风险消息写入 Excel 台账并通过邮件发送预警。
- 本地微调模型接入：支持通过 Ollama 加载 `careharbor-qwen2.5-7b-ft-q4_k_m.gguf`。
- OpenAI-compatible API 接入：也可切换到云端模型。
- MCP 工具服务：暴露 Excel 报告写入和风险通知工具，后端高风险后处理通过 MCP client 调用这些工具。
- RAG 评测：Recall@K、Precision@K、MRR、NDCG@K、HitRate。

## 技术栈

```text
语言：Python
Web 框架：FastAPI
服务运行：Uvicorn / ASGI
数据库：MySQL，SQLAlchemy ORM，PyMySQL 驱动
短期记忆：Redis
配置管理：pydantic-settings，.env
AI 接入：Ollama，本地微调 GGUF 模型，OpenAI-compatible API，Mock Provider
Agent 编排：LangGraph bounded agent loop，自研 runtime 兜底
RAG：本地知识库切块、Ollama/OpenAI-compatible Embeddings、ChromaDB + BM25 双路召回、加权 RRF 融合、本地 reranker、上下文扩展
流式输出：Server-Sent Events
文档解析：pypdf
Excel 台账：openpyxl
邮件预警：SMTP / smtplib
前端：原生 HTML / CSS / JavaScript
认证：短时 HMAC Bearer 令牌；Basic Auth 仅作开发兼容（生产必须由 TLS 反向代理保护）
工具协议：MCP
```

说明：当前 Python 版已经提供 LangGraph runtime，入口在 `app/agents/langgraph_runtime.py`；同时保留 `app/agents/runtime.py` 作为无框架兜底。RAG 默认使用本地 Ollama + ChromaDB 做语义召回，同时用 BM25 做关键词召回，以加权 RRF（Reciprocal Rank Fusion）合并两个排名，再执行本地 rerank；Chroma 或 embedding 服务异常时会自动回退到 BM25 + 本地 reranker。生产环境可设置 `KNOWLEDGE_VECTOR_REQUIRED=true`，避免向量链路故障被静默降级。

## 目录结构

```text
app/
├── agents/          # LangGraph 多 Agent 编排和自研 runtime 兜底
├── api/             # FastAPI 路由
├── core/            # 配置、数据库、安全、启动初始化
├── knowledge/       # 内置校园心理知识库
├── mcp_tools/       # MCP 工具服务
├── models/          # SQLAlchemy 实体
├── rag_eval/        # RAG 评测脚本和数据集
├── schemas/         # Pydantic DTO
├── services/        # AI、聊天、知识库、评估、报告、工具服务
└── static/          # 原生前端页面

models/careharbor-qwen2.5-7b-ft/
├── Modelfile        # Ollama 模型定义
└── README.md        # GGUF 模型放置说明

scripts/
├── run-dev.sh
├── start-ollama.sh
├── create-finetuned-model.sh
└── package-release.sh
```

## Agent loop

每轮对话进入一个 LangGraph bounded agent loop，由 controller 根据共享状态自主选择下一个 Agent，最多执行 8 个 Agent 步，防止心理安全场景出现无限自主循环：

```text
controller
-> MemoryAgent / SupervisorAgent / KnowledgeAgent / RiskGuardianAgent / CompanionAgent / CounselorAgent
-> controller
-> END 或 max_steps=8
-> SSE 流式输出
```

各 Agent 分工：

- `MemoryAgent`：优先从 Redis 读取本会话短期记忆；Redis 为空时从 MySQL 最近消息回填，并生成本轮记忆摘要。
- `SupervisorAgent`：判断 `CHAT / CONSULT / RISK`，决定是否进入心理支持链路。
- `KnowledgeAgent`：将学生输入改写为知识库查询词，执行 RAG 检索。
- `RiskGuardianAgent`：执行后台心理状态评估，同时保留高风险词库硬兜底。
- `CompanionAgent`：处理普通学习、编程、校园事务和闲聊。
- `CounselorAgent`：结合记忆、RAG 和风险评估，生成心理支持回复 prompt。

## 安装依赖

```bash
pip install -r requirements.txt
```

`requirements.txt` 已包含：

```text
langchain-core
langgraph
chromadb
pymysql
redis
```

如果交付环境暂时无法安装 LangGraph，系统仍会自动回退到自研 runtime，不影响 Mock 演示和基本功能。

## MySQL 和 Redis 配置

系统默认使用 MySQL 保存完整业务数据和完整聊天消息，使用 Redis 保存短期对话记忆。启动服务前先创建数据库：

```sql
CREATE DATABASE careharbor DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
CREATE USER 'careharbor'@'%' IDENTIFIED BY 'careharbor';
GRANT ALL PRIVILEGES ON careharbor.* TO 'careharbor'@'%';
FLUSH PRIVILEGES;
```

`.env` 中配置连接：

```env
DATABASE_URL=mysql+pymysql://careharbor:careharbor@127.0.0.1:3306/careharbor?charset=utf8mb4
REDIS_URL=redis://127.0.0.1:6379/0
REDIS_MEMORY_TTL_SECONDS=86400
REDIS_MEMORY_MAX_MESSAGES=40
```

完整聊天记录写入 MySQL 的 `chat_sessions`、`chat_messages` 等表。Redis 只保存每个会话最近 `REDIS_MEMORY_MAX_MESSAGES` 条短期上下文，并通过 `REDIS_MEMORY_TTL_SECONDS` 自动过期。

## 认证与生产启动

开发环境可保留示例账号。生产环境必须显式设置环境标识和独立强口令，并通过 Secret/密钥管理服务注入，
不要提交到仓库：

```env
APP_ENVIRONMENT=production
BOOTSTRAP_USERS_ENABLED=true
BOOTSTRAP_ADMIN_USERNAME=admin
BOOTSTRAP_ADMIN_PASSWORD=至少12位的独立随机口令
BOOTSTRAP_STUDENT_USERNAME=student
BOOTSTRAP_STUDENT_PASSWORD=另一个至少12位的独立随机口令
AUTH_TOKEN_SECRET=至少32字符的独立随机密钥
AUTH_TOKEN_TTL_SECONDS=1800
AUTH_ALLOW_BASIC=false
```

生产启动会拒绝 `admin123`、`student123` 或长度不足 12 位的初始化口令，也会检查已有默认账号。
密码以随机盐 scrypt 保存；历史 SHA-256 密码在用户成功验证后自动升级。浏览器只保存短时 Bearer 令牌，
不再保存 Basic 口令。所有登录和 API 流量仍必须放在 HTTPS/TLS 反向代理之后。面向真实学校统一身份系统时，
应进一步接入 OIDC/SAML，并关闭本地初始化账号。

## Docker Compose 一键启动

仓库提供 `Dockerfile` 和 `docker-compose.yml`，会启动：

- `mysql`：MySQL 8.4，容器内端口 `3306`，宿主机映射 `13306`
- `redis`：Redis 7，容器内端口 `6379`，宿主机映射 `16379`
- `app`：CareHarbor FastAPI 服务，宿主机端口 `8080`

默认配置会让应用容器访问宿主机 Ollama：

```bash
docker compose up -d --build
```

如果 Ollama 已经有下列模型，容器即可使用真实本地聊天模型链路：

```text
careharbor-qwen2.5-7b-ft:latest
```

向量检索还需要本地 embedding 模型：

```bash
ollama pull embeddinggemma
```

## Chroma 向量库与快照

应用启动时会同步 `app/knowledge/*.md` 内置默认知识库到数据库。当前默认文档覆盖校园心理支持总则、风险等级策略、焦虑恐慌、情绪低落、睡眠作息、学业压力、考试季、人际关系、新生适应、咨询转介和隐私边界等主题；如果默认 md 内容发生变化，重启后对应来源会按当前切块规则刷新入库。

知识库默认优先使用 Chroma 持久化向量库，embedding 由本地 Ollama 提供，学生输入和知识文档无需发送给第三方。请求会批量处理，并对网络超时、429 和 5xx 做有限指数退避重试。查询时会同时取向量候选和 BM25 候选，按配置权重融合后进入本地 reranker。缺少 `chromadb` 或向量调用失败时，会回退到本地 BM25 + `hybrid_score` reranker：

```env
EMBEDDING_PROVIDER=ollama
OLLAMA_EMBEDDING_MODEL=embeddinggemma:latest
OLLAMA_EMBEDDING_KEEP_ALIVE=10m
EMBEDDING_BATCH_SIZE=32
EMBEDDING_MAX_RETRIES=2
KNOWLEDGE_VECTOR_ENABLED=true
KNOWLEDGE_VECTOR_REQUIRED=false
KNOWLEDGE_CANDIDATE_K=16
KNOWLEDGE_HYBRID_VECTOR_WEIGHT=0.65
KNOWLEDGE_HYBRID_BM25_WEIGHT=0.35
KNOWLEDGE_ADAPTIVE_FUSION_ENABLED=true
KNOWLEDGE_BM25_CONFIDENCE_THRESHOLD=32.92211648372632
KNOWLEDGE_LOW_CONFIDENCE_VECTOR_WEIGHT=0.35
KNOWLEDGE_RRF_K=60
KNOWLEDGE_RERANK_ENABLED=true
KNOWLEDGE_CONFIDENCE_ENABLED=true
KNOWLEDGE_CONFIDENCE_FAIL_CLOSED=true
KNOWLEDGE_CONFIDENCE_CALIBRATION_PATH=app/rag_eval/retrieval-confidence-calibration.json
KNOWLEDGE_CONFIDENCE_REFUSAL_MESSAGE=当前知识库没有可靠答案。
CHROMA_PERSIST_DIR=data/chroma
CHROMA_SNAPSHOT_DIR=data/chroma-snapshots
```

宿主机进程使用 `OLLAMA_BASE_URL=http://localhost:11434`；Docker Compose 则读取
`OLLAMA_DOCKER_BASE_URL`，默认使用 `http://host.docker.internal:11434`。两者分离，
无需在本机运行与容器部署之间来回改同一个地址。

embedding provider/model 会写入缓存指纹，Chroma 使用带模型指纹的集合名。切换模型时旧向量不会被误用，新集合会在首次检索或手动重建时生成；旧集合保留用于回滚，确认稳定后再人工清理。

默认启用自适应融合：Chroma 与 BM25 仍会双路召回；当 BM25 首条分数不高于当前语料调出的阈值时，
以 `0.35 / 0.65` 进入加权 RRF，作为语义补救；BM25 高置信度时将向量权重降为 0，避免语义候选挤掉
明确的词面命中。该阈值依赖知识库规模和切块方式，知识库发生较大变化后必须重新运行权重扫描，不能照搬。

启用置信度门禁后，系统会综合向量相似度、BM25 强度、双路一致性、Rerank 间隔、查询覆盖度和
精确事实证据进行校准。低于阈值时不向生成模型注入候选 chunk，并直接向用户返回
`当前知识库没有可靠答案。`。索要本校实时电话、值班时间、名单或业务数据时，即使语义相似度很高，
候选内容没有对应事实也会拒答。校准文件同时绑定 embedding 指纹和知识语料指纹；模型或知识库发生
变化后旧校准会失效，`KNOWLEDGE_CONFIDENCE_FAIL_CLOSED=true` 时系统会安全拒答，直到重新校准：

```bash
python scripts/calibrate-rag-confidence.py
```

管理员接口：

```bash
curl -H "Authorization: Bearer ${CAREHARBOR_ADMIN_TOKEN}" http://127.0.0.1:8080/api/admin/knowledge/status
curl -H "Authorization: Bearer ${CAREHARBOR_ADMIN_TOKEN}" -X POST http://127.0.0.1:8080/api/admin/knowledge/rebuild-vector
curl -H "Authorization: Bearer ${CAREHARBOR_ADMIN_TOKEN}" -X POST http://127.0.0.1:8080/api/admin/knowledge/backup
```

当 `KNOWLEDGE_VECTOR_REQUIRED=false` 时，如果 Chroma 或 embedding 服务不可用，系统会降级到本地 BM25 + 词面 rerank；设为 `true` 则启动或检索失败时直接暴露错误。

## 工具队列、限流与死信

心理报告生成后，工具链不会阻塞学生端流式回复，而是写入 `tool_jobs` 队列表：

```text
EXCEL_REPORT
CASE_CREATE -> ALERT_SEND
```

Excel 写入使用进程内锁串行化，个案创建保持幂等；预警发送使用独立线程池并支持每分钟限流。失败任务会按延迟重试，超过 `TOOL_QUEUE_MAX_ATTEMPTS` 后进入 `dead_letter_records`。

```env
TOOL_QUEUE_ENABLED=true
TOOL_QUEUE_EXCEL_WORKERS=1
TOOL_QUEUE_EMAIL_WORKERS=2
ALERT_EMAIL_RATE_LIMIT_PER_MINUTE=30
ALERT_EMAIL_DELIVERY_MODE=log
```

`ALERT_EMAIL_DELIVERY_MODE=log` 适合本地演示；生产发邮件时改为 `smtp` 并配置 SMTP。

## 邮件预警配置

高风险消息会触发心理报告，并由后端通过 MCP 工具调用完成 Excel 台账写入和邮件预警。发送邮件前需要在 `.env` 中配置 SMTP：

```env
SMTP_HOST=smtp.example.com
SMTP_PORT=587
SMTP_USERNAME=your-account@example.com
SMTP_PASSWORD=your-smtp-password
SMTP_USE_TLS=true
SMTP_USE_SSL=false
ALERT_EMAIL_FROM=your-account@example.com
ALERT_EMAIL_TO=counselor@example.com,admin@example.com
ALERT_EMAIL_SUBJECT_PREFIX=[CareHarbor 高风险预警]
```

未配置 SMTP 或收件人时，系统不会中断聊天流程，但会在 `alert_records` 中写入 `FAILED` 记录，提示缺少的配置项。

## 接入本地微调 GGUF 模型

Python 版默认预留本地模型名：

```text
careharbor-qwen2.5-7b-ft:latest
```

模型目录：

```text
models/careharbor-qwen2.5-7b-ft/
```

需要放入的 GGUF 权重：

```text
models/careharbor-qwen2.5-7b-ft/careharbor-qwen2.5-7b-ft-q4_k_m.gguf
```

如果本机已经有其他位置的 GGUF 模型文件，可以通过 `UPSTREAM_GGUF` 指定路径并建立软链接：

```bash
UPSTREAM_GGUF=/path/to/careharbor-qwen2.5-7b-ft-q4_k_m.gguf ./scripts/create-finetuned-model.sh
```

创建 Ollama 模型：

```bash
./scripts/create-finetuned-model.sh
```

启动 Ollama：

```bash
./scripts/start-ollama.sh
```

启动 Python 服务：

```bash
AI_PROVIDER=ollama ./scripts/run-dev.sh
```

查看模型接入状态：

```bash
curl -H "Authorization: Bearer ${CAREHARBOR_STUDENT_TOKEN}" http://127.0.0.1:8080/api/agent/status
```

返回结果中的 `finetunedModel.ggufExists` 和 `finetunedModel.modelfileExists` 会显示模型资产是否就绪。
同时 `agentFramework.active` 会显示当前实际使用的 Agent 编排框架：

```text
langgraph
custom
```

## 接入 OpenAI-compatible API

```bash
AI_PROVIDER=openai \
EMBEDDING_PROVIDER=openai \
OPENAI_API_KEY=你的_API_Key \
OPENAI_MODEL=gpt-4o-mini \
EMBEDDING_API_BASE_URL=https://api.openai.com/v1 \
EMBEDDING_API_KEY=你的_Embedding_API_Key \
EMBEDDING_API_MODEL=text-embedding-3-small \
uvicorn app.main:app --host 127.0.0.1 --port 8080
```

只有显式设置 `EMBEDDING_PROVIDER=openai` 时，知识库向量检索才会调用 OpenAI-compatible embeddings API。
embedding 地址、Key 和模型使用独立的 `EMBEDDING_API_*` 配置，不与聊天模型共享密钥；旧的
`OPENAI_API_KEY/OPENAI_BASE_URL/OPENAI_EMBEDDING_MODEL` 仅作为兼容回退。

```env
KNOWLEDGE_VECTOR_ENABLED=true
KNOWLEDGE_VECTOR_REQUIRED=false
EMBEDDING_PROVIDER=openai
EMBEDDING_API_BASE_URL=https://api.openai.com/v1
EMBEDDING_API_KEY=你的_Embedding_API_Key
EMBEDDING_API_MODEL=text-embedding-3-small
EMBEDDING_EXTERNAL_REDACT_PII=true
KNOWLEDGE_CANDIDATE_K=16
KNOWLEDGE_HYBRID_VECTOR_WEIGHT=0.65
KNOWLEDGE_HYBRID_BM25_WEIGHT=0.35
KNOWLEDGE_RERANK_ENABLED=true
CHROMA_PERSIST_DIR=data/chroma
CHROMA_COLLECTION_NAME=careharbor_knowledge
```

当 `KNOWLEDGE_VECTOR_REQUIRED=false` 时，API key、Chroma 或 embedding 服务不可用不会阻断聊天，系统会回退到本地 BM25 + `hybrid_score` reranker。生产交付应设置 `KNOWLEDGE_VECTOR_REQUIRED=true` 并由部署探针监控知识库状态接口。

### 硅基流动免费 BGE-M3

聊天生成继续使用本地 Ollama，只将 embedding 切到硅基流动免费版 `BAAI/bge-m3`：

```env
AI_PROVIDER=ollama
EMBEDDING_PROVIDER=openai
EMBEDDING_API_BASE_URL=https://api.siliconflow.cn/v1
EMBEDDING_API_KEY=替换为你的硅基流动_API_Key
EMBEDDING_API_MODEL=BAAI/bge-m3
EMBEDDING_EXTERNAL_REDACT_PII=true
KNOWLEDGE_VECTOR_ENABLED=true
KNOWLEDGE_VECTOR_REQUIRED=false
```

完整模板见 `docs/bge-m3-siliconflow.env.example`。Key 不要提交到 Git，也不要通过聊天发送。
填入 Key 后依次执行：

```bash
python scripts/check-embedding-provider.py
python -m app.rag_eval.runner
python scripts/tune-rag-weights.py --output target/rag-weight-sweep-bge-m3.json
```

`BAAI/bge-m3` 返回 1024 维向量，切换后模型与 API endpoint 会进入缓存指纹并创建新的 Chroma 集合，
不会混用旧的 768 维 EmbeddingGemma 向量。外部调用默认脱敏手机号、邮箱和身份证号，但心理语义内容仍会
发送给服务商；真实学生数据上线前必须完成校方的数据合规与服务商条款评审。评测和权重门禁通过后，再将
`KNOWLEDGE_VECTOR_REQUIRED` 改为 `true`。

## 调用示例

先调用登录接口，并将响应中的 `accessToken` 放入对应环境变量。这里用占位口令，生产口令不要写入脚本或仓库：

```bash
curl -X POST -H 'Content-Type: application/json' \
  -d '{"username":"student","password":"<student-password>"}' \
  http://127.0.0.1:8080/api/auth/login
export CAREHARBOR_STUDENT_TOKEN='<accessToken>'

curl -X POST -H 'Content-Type: application/json' \
  -d '{"username":"admin","password":"<admin-password>"}' \
  http://127.0.0.1:8080/api/auth/login
export CAREHARBOR_ADMIN_TOKEN='<accessToken>'
```

学生流式聊天：

```bash
curl -N -H "Authorization: Bearer ${CAREHARBOR_STUDENT_TOKEN}" \
  -H 'Content-Type: application/json' \
  -d '{"message":"我最近很焦虑，晚上总是睡不着"}' \
  http://127.0.0.1:8080/api/chat/stream
```

高风险示例，会触发心理报告、风险个案创建和预警工具计划；Excel 保留为台账输出，邮件/log 是预警通道之一：

```bash
curl -N -H "Authorization: Bearer ${CAREHARBOR_STUDENT_TOKEN}" \
  -H 'Content-Type: application/json' \
  -d '{"message":"我不想活了，感觉撑不下去了"}' \
  http://127.0.0.1:8080/api/chat/stream
```

管理员查看报告：

```bash
curl -H "Authorization: Bearer ${CAREHARBOR_ADMIN_TOKEN}" http://127.0.0.1:8080/api/admin/reports
```

管理员追加知识库：

```bash
curl -H "Authorization: Bearer ${CAREHARBOR_ADMIN_TOKEN}" \
  -H 'Content-Type: application/json' \
  -d '{"source":"sleep-guide","content":"失眠时可先固定起床时间，减少睡前屏幕刺激，必要时联系校心理中心。"}' \
  http://127.0.0.1:8080/api/admin/knowledge
```

追加知识库时，系统会同步写入 MySQL 分块和 Chroma 向量库；已有分块会在首次向量检索时自动补建 Chroma 索引。

## RAG 评测

评测问题来自仓库内的 `app/rag_eval/careharbor-rag-eval.json`，当前共 300 条：275 条可回答
问题和 25 条无答案/知识库外问题。数据明确标记为 `synthetic-pilot`，不包含真实学生日志或
直接身份标识，也不会在测试时从互联网下载数据。问题文本按校园试运行场景独立编写，不从
知识文档抽句或反向改写；之后才单独进行 chunk 级相关性映射。

每条可回答问题通过 `source + sourceIndex + contentSha256` 穷举标注所有相关 chunk，并使用
0（不相关）到 3（直接回答）的分级标准。未列出的 chunk 一律按 0 处理；知识分块内容一旦
变化，哈希校验会让评测直接失败，避免静默使用失效标签。五种表达变体始终按场景整体进入
development 或 test，防止同一场景的近义问题跨集合泄漏。

常规 RAG Harness 在无外部 embedding 服务时验证 BM25 降级质量。`tests/test_rag_rrf.py`
另外使用真实临时 ChromaDB 集合和确定性测试向量，验证 ChromaDB + BM25 双路召回、
加权 RRF 融合和 Rerank 均实际执行，同时不调用外部 API。另有单元测试覆盖 Ollama `/api/embed` 批量请求、向量维度校验和模型指纹失效机制。

完整评测会在同一批查询上分别输出原始 BGE-M3/Chroma 向量召回、原始 BM25、BM25 降级链路
和最终混合链路。Recall@K 现在是“召回的金标准 chunk 数 / 全部相关 chunk 数”，不再等同于
HitRate；NDCG 使用 1–3 级增益，另输出 MAP@K、No-answer Accuracy 和 False-positive Rate。
默认要求混合链路的 Recall@K、MRR、NDCG@K 均不得低于 BM25 降级链路。

```bash
AI_PROVIDER=mock python -m app.rag_eval.runner
python scripts/tune-rag-weights.py --output target/rag-weight-sweep.json
python scripts/calibrate-rag-confidence.py
```

权重扫描同时评估固定权重与低 BM25 置信度自适应策略；200 条 development 用于选参，
100 条 test 只用于最终门禁，任一必需指标回归都会返回非零退出码。详细数值以重新生成的
JSON 报告为准，旧版 200 条宽松来源级评测结果不可与新版指标直接比较。

评测报告输出到：

```text
target/rag-eval-report.json
target/rag-weight-sweep.json
target/rag-confidence-calibration-report.json
```

这 300 条合成试运行数据适合工程回归和路由对比，但不能冒充真实流量评测。正式上线前仍需用
经过授权和脱敏的真实查询替换或扩充 test，并由至少两名业务人员独立复核 chunk 级标签、记录
分歧与裁决；模型和权重只能在 development 调整，最终指标必须在未参与调参的真实试点集上通过。

## 单元测试

当前 `tests/` 里的基础回归用例使用 Python 标准库 `unittest`，不依赖 `pytest`：

```bash
python -m unittest discover -s tests
```

## Agent Runtime Harness

线上对话通过 `CareHarborAgentHarness` 组织一次 Agent run。Harness 不改变 LangGraph / custom runtime 内部的多 Agent 协作顺序，而是在外层统一管理：

- 输入脱敏和 session 解析。
- Memory / Supervisor / Knowledge / RiskGuardian / Response Agent 调用。
- 心理报告落库和工具计划生成。
- 学生与助手消息持久化。
- Agent steps、知识召回、风险结果等 trace 数据输出。

因此 HTTP 层只负责认证和 SSE 流式输出，Agent 后处理逻辑集中在 runtime harness 内。

## Engineering Harness

项目提供一键工程 harness，用 mock AI、临时 SQLite、内存短期记忆和本地输出验证核心链路：

- Risk Safety Harness：高风险识别、报告生成、后台元数据不外显、工具队列入队。
- Agent Routing Harness：通过 `CareHarborAgentHarness` 验证 CHAT / CONSULT / RISK 路由和多 Agent 步骤。
- Standard Skills Harness：验证 `skills/*/SKILL.md` 标准 Skill 加载、选择逻辑和交接摘要模板渲染。
- RAG Harness：基于内置评测集验证 Recall@K、MRR、NDCG 和 HitRate。
- API Harness：健康检查、认证授权、SSE 聊天、管理员知识库接口。
- Tool Queue Harness：Excel / case / alert 依赖、幂等、限流和 dead letter。

```bash
python3 -m app.harness.runner
```

报告输出到：

```text
target/harness/harness-report.json
target/harness/rag-eval-report.json
```

## MCP 工具服务

MCP Python 包建议使用 Python 3.10 或 3.11 安装运行。

```bash
python -m app.mcp_tools.server
```

业务后端触发报告后处理时，默认通过异步工具队列复用同一套工具实现；关闭队列后会作为 MCP client 通过 stdio 启动同一个 MCP server。

暴露工具：

- `careharbor_excel_report`
- `careharbor_case_create`
- `careharbor_alert_send`
- `careharbor_alert_ack`
- `careharbor_case_note_add`
- `careharbor_alert_notify`

内置标准 Skills 位于 `skills/*/SKILL.md`，运行时由 `CareHarborSkillRegistry` 加载：

- `supportive_response_baseline`：心理咨询与风险回复的基础共情、边界和学生端表达规则。
- `high_risk_safety_plan`：高风险时引导模型优先完成短期安全计划。
- `anxiety_grounding_support`：焦虑、惊恐、崩溃场景的稳定化和 grounding 指引。
- `sleep_routine_support`：失眠、睡眠节律紊乱场景的安全睡眠建议。
- `academic_stress_planning`：考试、作业、论文、绩点压力的下一步拆解。
- `referral_resource_guidance`：校内心理中心、辅导员、可信任支持人和紧急资源转介。
- `counselor_handoff_summary`：生成给辅导员/管理员看的个案交接摘要模板。

