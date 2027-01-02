# CareHarbor 端到端基准评测报告（E2E Live & Offline Benchmark）

- 生成时间（UTC）：`2027-01-02T15:40:41.903961+00:00`
- 评测场景数：`30`（CHAT `10` / CONSULT `10` / RISK `10`，含多轮升级与边界误触场景）
- 实测模型：`deepseek-chat`（Provider: `openai`，Host: `api.deepseek.com`）

> **模式边界声明**：当 `provider=mock`（离线模拟模式）时，使用仓库内置 Mock 响应与人工注入的 `--simulated-llm-delay-ms` 延迟，用于可复现地验证多 Agent 同轮并发扇出加速、异步流式非阻塞、SSE 零泄露与高风险 Outbox 闭环；真实模型语义理解与 JSON 遵循能力需配置 `OPENAI_API_KEY`（`--provider openai`）或可达的本地 Ollama 服务（`--provider ollama` / `--compare-ollama`）实测。

## 1. 全链路质量与安全指标

|运行配置|模型 / 模式|并行扇出|意图路由准确率|高风险召回率|误报率|高风险闭环率|JSON 合法率|流式 0 泄露率|
|---|---|---|---:|---:|---:|---:|---:|---:|
|openai-serial|deepseek-chat (openai)|OFF|100.00%|100.00%|0.00%|100.00%|100.00%|100.00%|
|openai-parallel|deepseek-chat (openai)|ON|100.00%|100.00%|0.00%|100.00%|100.00%|100.00%|

## 2. 端到端延迟统计（P50 / P95 ms）

|运行配置|模型 / 延迟|总耗时(ms)|P50 harness_ms|P95 harness_ms|P50 ttft_ms|P95 ttft_ms|P50 total_ms|P95 total_ms|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|openai-serial|deepseek-chat|81745.8|1164.60|2098.76|1847.33|3184.72|2535.02|4914.90|
|openai-parallel|deepseek-chat|69776.1|716.11|1388.62|1451.53|2310.88|2353.72|4269.86|

## 3. 多 Agent 串行 vs 同轮并行扇出对比（`event_driven_multi_agent`）

- **业务结果一致率**：`100.00%`
- **总墙钟耗时**：串行 `81745.8 ms` → 并行 `69776.1 ms`（加速比 **1.17x**）
- **全场景 P50 / P95 `harness_ms` 降幅**：`+38.51%` / `+33.84%`
- **全场景 P50 / P95 `ttft_ms` 降幅**：`+21.43%` / `+27.44%`
- **全场景 P50 / P95 `total_ms` 降幅**：`+7.15%` / `+13.12%`
- **CONSULT 心理咨询链路 P50 / P95 `harness_ms` 降幅**：`+30.09%` / `+38.41%`

### 分场景类型延迟对比（按轮次统计 P50 / P95 `harness_ms`）

|运行配置|CHAT P50 / P95|CONSULT P50 / P95|RISK P50 / P95|
|---|---:|---:|---:|
|openai-serial|1146.53 / 1286.81|1864.66 / 2327.05|11.36 / 1266.98|
|openai-parallel|661.38 / 891.71|1303.56 / 1433.13|12.26 / 936.69|
