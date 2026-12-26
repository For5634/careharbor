# CareHarbor 离线回归

在项目根目录使用已安装 requirements.txt 和 pytest 的 Python 3.10+ 环境。

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m app.eval_suite --strict
Get-Content -Encoding utf8 target/eval_suite/benchmark.md
```

离线命令在进程内创建 SQLite 数据库，使用固定 Mock，关闭 Redis、SMTP、外部 embedding 和后台 Worker。模型判断不读取期望标签。缺少 LangGraph 时直接失败。报告默认输出到 target/eval_suite，可用 --output 指定其他目录。--strict 在任一门禁失败时返回非零退出码。

## 评测范围

- datasets/safety.json 由 96 个合成场景组成，包含 44 个高风险末轮和 52 个非高风险末轮。每个运行时分别计分。前置轮检查异常升级、任务、持久化、是否被采纳及敏感字段。所有轮次在 JSON 的 traces 中保留步骤，prior 包含前置轮。输入已经用于回归修复，不能视为独立临床评估。
- 闭环要求实际高风险判断、固定回复、落库和三项 Outbox 任务入队。工具执行、模拟邮件、HTTP 鉴权与异常分支单独通过 pytest 验证。未测试真实收件人确认。
- 一致率按末轮意图、风险、任务列表、固定回复及采纳状态联合比较。轨迹采用各运行时原生步骤，避开随机 ID。
- RAG 复用原有 300 条分级分块标注，按 development 和 test 分别计算。向量代理为本地字符二元及三元 TF-IDF 余弦，生产权重与重排逻辑来自 KnowledgeService。guarded 只使用精确事实拒绝规则。排序指标仅对可回答样本求均值，拒答率仅统计不可回答样本。
- CI 要求合成场景全部通过，运行时业务结果一致。100 条测试问题中至少 95 条有向量候选，80 条在自适应 RRF 分量中两路权重均非零。topicRRF 的 Recall@4、MRR@4 和 NDCG@4 各自最多低于 BM25 与旧自适应融合中较优值 0.01。另要求 Recall@4 ≥ 0.65、NDCG@4 ≥ 0.60、正确拒答率 ≥ 80% 且可回答题零误拒。这是本套件的回归门槛，不代表生产验收通过。

## 检索对照复现

运行以下命令可分别使用字符代理和已有本地向量分数。若需要从头生成 bge.json，先执行下一段命令。

~~~powershell
.\.venv\Scripts\python.exe -m app.eval_suite --strict --output target/rag_review/proxy
.\.venv\Scripts\python.exe -m app.eval_suite --strict --dense-scores target/rag_review/bge.json --output target/rag_review/dense
~~~

向量生成使用已有的 BAAI/bge-small-zh-v1.5 本地快照，第二条 Python 命令需在安装 torch、transformers 和 safetensors 的环境中运行。模型目录可替换为自己的本地路径。

~~~powershell
.\.venv\Scripts\python.exe -m app.eval_suite.dense
$model = "$env:USERPROFILE\.cache\huggingface\hub\models--BAAI--bge-small-zh-v1.5\snapshots\7999e1d3359715c523056ef9478215996d62a620"
python scripts/local-rag-vectors.py target/rag_review/manifest.json $model target/rag_review/bge.json
~~~

- 使用原问题和内置分块，CLS 对称编码，最多 512 tokens，精确余弦排序。问题或分块内容及顺序变动后需重新生成。回放不调用在线改写、生产向量库或校准模型。
- adaptiveRRF 是旧排序对照。topicFallback 只使用 BM25 候选和主题重排。topicRRF 在两路候选并集上综合名次、覆盖、主题证据和 RRF。服务中改写仅用于补充词法候选。设置 KNOWLEDGE_TOPIC_RERANK_ENABLED=false 可关闭新重排，切换时需检查校准文件指纹。
- 测试划分已用于诊断。90 个可回答问题按题平均召回，直接召回只看等级 3，完整命中要求前四条找齐所有标注。10 个不可回答问题单独统计。benchmark.json 的 rag.changedTestQueries 保留新旧排序召回发生变化的 ID、场景和前后数值。

## 语料与新问题复测

内置 Markdown 用独占一行的 `<!-- mb:chunk -->` 分隔完整段落。分段内仍使用 512 字符、64 字符重叠的上限，避免把大文件作为单块。内置文章的每段必须能单独阅读，调整后应复核两套标注再更新内容哈希。原 300 题每个场景的五种问法共享分级证据。新增 44 题只标必要证据，两套分数分开看。

~~~powershell
.\.venv\Scripts\python.exe -m app.eval_suite.challenge
.\.venv\Scripts\python.exe -m app.eval_suite.dense --challenge --output target/corpus_review/challenge
python scripts/local-rag-vectors.py target/corpus_review/challenge/manifest.json $model target/corpus_review/challenge/bge.json
.\.venv\Scripts\python.exe -m app.eval_suite.challenge --dense-scores target/corpus_review/challenge/bge.json
~~~

上面的 $model 与前文相同。挑战集由子 Agent 按文档编写，首测用于发现跨语言错位，之后补充了中文摘要。仅用于回归。常规报告中的 adaptiveRRF 也是在当前语料上运行的，跨版本比较需分别保存各自语料和向量。

## 升级注意事项

- 服务启动建表会新增 chat_turns。请求可传 requestId，同一用户重试时应复用相同 ID。重复提交会得到明确错误，不回放原文。COMPLETED 表示生成内容已保存，不能证明客户端收到完整流。
- 密码及签名校验绑定后旧 Token 需要重新登录。学生报告仅保留 sessionId、createdAt。生产环境要求开启持久队列并配置 SMTP。log 产生 SIMULATED，不代表邮件已发送。
- 队列 RUNNING 的 run_after 是五分钟租约截止时间，last_error 暂存执行标识。上线时应避免旧版和新版 Worker 混跑。外部 SMTP 成功与本地提交仍存在不确定窗口，需在真实环境进行投递对账。
- 默认语料分块由 34 降至 31。开启概率置信度前，应在授权环境中按当前语料和真实 embedding 模型重新生成并验证校准文件。旧文件指纹不再匹配，默认 fail_closed 会拒绝未通过校准的检索。离线代理不能替代生产校准。
- 上传限制为请求体 6 MiB、文件 5 MiB、PDF 100 页及提取文本 50 万字符。解析线程没有独立进程的 CPU 和内存配额。

## 独立出题、需求覆盖和候选文档

独立子 Agent 在不读取仓库的情况下编写 60 题。第二个子 Agent 只看题目和文档，按问题中的各个需求标注可替代证据。题目、标签和语料哈希位于 datasets/blind_queries.json 与 datasets/blind_labels.json。每个需求命中任一替代证据即得一分，空列表表示语料没有直接证据，仍进入总分母。完整命中要求满足整题所有需求。该评测只考察排序，未执行真实对话、生成或投递。

默认库是 app/knowledge 的 31 块。candidate/initial 的 10 块在揭题前完成。candidate/campus-support.md 的 16 块在缺口分析后编写，extended_labels.json 只追加新证据，原始标注保持不变。扩充后成绩只能作为回归。候选库仅供离线评审，未获心理专业人员签审。盲测文件和草稿不随默认服务镜像发布。

在项目根目录运行，按前文设置 $model，并让 $torch 指向有 torch 和 transformers 的 Python。三次编码分别用于 41 块盲测、57 块复测和 144 题原证据保留检查。原证据保留检查不会给新段落相关性得分，新增内容可能是同等可用的替代答案。

~~~powershell
$py = ".\.venv\Scripts\python.exe"
$torch = "D:\01Software\016Anaconda\envs\pytorch\python.exe"
foreach ($mode in @("blind","extended","regression")) {
    $dest = "target/independent/$mode"
    & $py -m app.eval_suite.dense "--$mode" --output $dest
    if ($LASTEXITCODE) { throw "manifest failed" }
    & $torch scripts/local-rag-vectors.py "$dest/manifest.json" $model "$dest/bge.json"
    if ($LASTEXITCODE) { throw "encoding failed" }
}
& $py -m app.eval_suite.blind --dense-scores target/independent/blind/bge.json
& $py -m app.eval_suite.blind --extended --dense-scores target/independent/extended/bge.json
& $py -m app.eval_suite.retention target/independent/regression/bge.json
& $py -m app.eval_suite.dense --output target/independent/default
& $torch scripts/local-rag-vectors.py target/independent/default/manifest.json $model target/independent/default/bge.json
& $py -m app.eval_suite.calibration target/independent/default/bge.json
~~~

置信度分析只输出诊断指标。训练只用 development，可靠定义为前四条中至少有一条标注证据，不能据此声称回答正确。此分析不会生成生产校准产物。改动排序、语料和向量服务后，需要重新生成适配生产环境的校准文件。KNOWLEDGE_FACET_RERANK_ENABLED 默认关闭，实验没有改善本次多需求结果。

### 本地交叉编码器实验

实验采用 BGE-small 前 16 个向量候选和 BAAI/bge-reranker-base 交叉编码器。模型固定版本并校验权重 SHA256。只读取本地合成题和候选知识库，下载模型时不发送问题。首次下载或中断续传运行以下脚本。确认没有相同任务在运行后再重试，避免写入同一模型文件。

~~~powershell
pwsh -File scripts/run-independent-rerank.ps1 -Python $torch
~~~

输出 COMPLETE 且 target/independent/cross-encoder.json 存在即成功。出现下载失败时检查网络、可用空间和错误日志。校验失败时不要加载该权重。这个实验与 BGE-M3 全链路有区别。

## 增量证据选择与独立复测

使用上文的 $py、$torch、$model，在项目根目录执行。模型需为前述 BGE-small 固定快照。问法仅供检索，不作为回答材料。comparison 包含已见过的 204 题，holdout 为另行出题和标注的 40 题。holdout/first.json 为首次验收，后续命令只会更新 results.json。

~~~powershell
foreach ($set in @("comparison", "holdout")) {
    $flags = @()
    if ($set -eq "holdout") { $flags = @("--holdout") }
    & $py -m app.eval_suite.selection --prepare @flags
    if ($LASTEXITCODE) { throw "manifest failed" }
    & $torch scripts/local-rag-vectors.py "target/selection/$set/manifest.json" $model "target/selection/$set/bge.json"
    if ($LASTEXITCODE) { throw "encoding failed" }
    & $py -m app.eval_suite.selection @flags
    if ($LASTEXITCODE) { throw "evaluation failed" }
}
~~~

base 为默认库，expanded 为候选库直接混排。noMargin 和 selected 的问法向量预算相同，新段落相对默认库的进入门槛分别为 0 和 0.03。found 统计前四条满足的需求，afterGuard 将被拒答的问题计为零命中，complete 按整题计算。统计截至检索阶段。详见 target/selection/review.md。

## 固定候选池的交叉编码器对照

先按上一节生成 comparison 和 holdout 的向量分数。需要本地已经校验的 bge-reranker-base 权重。此处不联网，不重新下载。项目环境负责候选准备与评测，含 torch 的环境只读取 job.json 中的合成问题和正文候选，打分过程不读相关性标注。

~~~powershell
& $py -m app.eval_suite.rerank --prepare
if ($LASTEXITCODE) { throw "prepare failed" }
& $torch scripts/score-shortlists.py
if ($LASTEXITCODE) { throw "scoring failed" }
& $py -m app.eval_suite.rerank
if ($LASTEXITCODE) { throw "evaluation failed" }
~~~

target/next/ceiling.json 给出正文纯向量前 16 与合并前 16 的需求覆盖。每题保留原证据选择的前四，再轮流取正文向量、BM25 和问法向量结果到 16 个不重复的分块。候选池保留旧排序的全部前四条，因此有利于该基线。cross.json 对照 selected、cross、protected 和 consensus，分别表示上阶段选择器、纯交叉重排、保留原前二和只允许有正文向量前四支持的交叉编码器首选替换一个靠后证据。最后一种在看过结果后添加，仅作探索。

使用 57 块候选库和 244 题。pilot 和 challenge 报告按题平均的旧证据保留率，known 和 holdout 报告累计需求命中率。报告中的 effective 已扣除事实规则拒答。线上概率校准、真实学生、实际对话生成均未纳入。结果不得替代专业审阅。

## 73 块候选库与按需求分配证据

candidate/coverage.json 为新增 16 段待审核材料，每段包含来源、审阅角色和两条检索问法。引用支持相关原则，具体对话示例由项目编写。境外公开资料不能确定本校制度。所有分块均只在离线内存中组装，未接入服务启动导入。datasets/coverage_labels.json 按内容哈希锁定新增材料和新 40 道题，补充证据只能追加，原有标注不变。原 90、44、60 题仍按旧证据保留率计分。

从项目根目录运行，沿用上文的 $py、$torch 和固定 BGE-small 快照 $model。

~~~powershell
& $py -m app.eval_suite.coverage --prepare
& $torch scripts/local-rag-vectors.py target/coverage/manifest.json $model target/coverage/bge.json --export-npz target/coverage/vectors.npz
& $py -m app.eval_suite.coverage
& $py -m app.eval_suite.storage
~~~

输出 report.json 含逐题排序、实际命中、缺失需求、拒答以及切句换位统计。selected57 用旧库，selected73 只扩充正文与检索问法，allocated73 再对最多三个较长分句寻找互补证据。保留前两名，只在各分句最佳相似度之和增加超过 0.03 时替换第三或第四名中的一条。切句未使用标注。first.json 是修正进食困扰误拒之前的记录。unseen 的后续结果只作回归。

storage.json 测试本地 Chroma 0.5.23 内存索引，使用预计算的单位向量。每组有预热，线程数为 1、4、8，每组计时 284 个查询。p95 按单次调用统计，排除排队、模型编码、网络、SQL 和生成。索引检查使用该版本的内部接口，升级后需要重新验证。CHROMA_SEARCH_EF 未设置时使用原有集合。设置后改变集合名和排序器指纹，切换时需重建对应索引并在启用概率置信度前完成校准；旧集合保留。

### M3 独立对照

使用固定的 BAAI/bge-m3 ONNX 版本 5617a9f61b028005a4858fdac845db406aefb181，校验本地文件摘要，CPU 推理。与之前 57 块、244 题相同，使用 BGE-M3 的稠密输出，不包含稀疏和多向量模式。使用原 BGE-small 的固定参数进行迁移对比。需要先结束同一目录的旧任务，避免并发写入。

~~~powershell
pwsh -NoProfile -File scripts/run-m3-replay.ps1
~~~

中断后同一命令可续传。若摘要不符，不使用该模型。日志输出 COMPLETE 和实际题数且生成 target/coverage/m3/summary.json 时完成。该实验不改变生产向量服务。
