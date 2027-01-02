---
title: CareHarbor 心港
emoji: ⚓
colorFrom: blue
colorTo: teal
sdk: docker
app_port: 7860
pinned: false
short_description: 校园心理关怀多智能体与风险治理平台（Hybrid RAG · Outbox · MCP）
---

# CareHarbor（心港）— 校园心理关怀多智能体与风险治理平台

本 Space 由主仓库 [`For5634/careharbor`](https://github.com/For5634/careharbor) 通过 `run_studio.py` 单容器模式构建运行，默认开启零外部依赖演练模式（SQLite + Mock LLM + BM25 混合检索回退 + Outbox 工具队列），登录页内置 **一键体验学生端** 与 **一键体验管理员端** 快捷入口。

## 体验路线建议

1. **学生端（`/student.html`）**：体验日常闲聊、心理焦虑咨询与高风险危机安全兜底（SSE 流式输出、历史会话自动恢复、严格零后台风险标签泄露）。
2. **管理员端（`/admin.html`）**：切换 4 个治理面板查看个案闭环（确认接手、跟进记录、Excel 台账下载）、Agent 黑板事件时间线（`PARALLEL` / `SAFETY_OVERRIDE` / PII 脱敏前后对比）、Outbox/死信重试队列与 RAG 检索状态。
3. **接入真实大模型**：在 Space Settings -> Variables & Secrets 中配置 `OPENAI_API_KEY`（及可选 `OPENAI_BASE_URL`、`OPENAI_MODEL`），重启 Space 即可自动切换至真实云端模型。

| 学生端心理陪伴 | 管理员端个案闭环 | 管理员端 Trace 回放 |
| :---: | :---: | :---: |
| ![学生端](docs/assets/student-portal.png) | ![管理员个案](docs/assets/admin-cases.png) | ![管理员回放](docs/assets/admin-traces.png) |

> **安全边界声明**：本演示系统仅用于校园心理关怀交互、早期风险筛查与辅导员协作流程演练，不构成医疗诊断或专业治疗建议。
