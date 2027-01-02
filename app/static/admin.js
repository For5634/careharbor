const AUTH_KEY = "careharbor.auth";

const state = {
  profile: null,
  modelName: "mock",
  activeTab: "cases",
  selectedTraceId: null,
  reports: [],
  traces: [],
  cases: [],
  jobs: [],
  audits: [],
  users: [],
  reportRiskFilter: "ALL",
  caseStatusFilter: "ALL",
  caseSearch: "",
  traceRiskFilter: "ALL",
  traceIntentFilter: "ALL",
  traceOverrideOnly: false,
  traceSearch: "",
  jobStatusFilter: "ALL",
  auditStatusFilter: "ALL",
  caseNotes: new Map(),
  caseNoteSeq: new Map(),
  conversationSeq: 0,
  conversationController: null
};

const AUTO_LOAD_CASE_NOTES_LIMIT = 3;
const ADMIN_PAGE_LIMIT = 200;

const els = {
  serviceState: document.querySelector("#serviceState"),
  modelState: document.querySelector("#modelState"),
  frameworkState: document.querySelector("#frameworkState"),
  activeAccount: document.querySelector("#activeAccount"),
  changePasswordBtn: document.querySelector("#changePasswordBtn"),
  switchAccount: document.querySelector("#switchAccount"),
  refreshAdmin: document.querySelector("#refreshAdmin"),
  metricReports: document.querySelector("#metricReports"),
  metricHigh: document.querySelector("#metricHigh"),
  metricCases: document.querySelector("#metricCases"),
  metricExcel: document.querySelector("#metricExcel"),
  metricAlerts: document.querySelector("#metricAlerts"),
  metricTraces: document.querySelector("#metricTraces"),
  tabBadgeCases: document.querySelector("#tabBadgeCases"),
  tabBadgeTraces: document.querySelector("#tabBadgeTraces"),
  tabBadgeTools: document.querySelector("#tabBadgeTools"),
  tabBadgeKnowledge: document.querySelector("#tabBadgeKnowledge"),
  tabBadgeOps: document.querySelector("#tabBadgeOps"),
  tabButtons: Array.from(document.querySelectorAll(".tab-btn")),
  tabPanels: {
    cases: document.querySelector("#tab-cases"),
    traces: document.querySelector("#tab-traces"),
    tools: document.querySelector("#tab-tools"),
    knowledge: document.querySelector("#tab-knowledge"),
    ops: document.querySelector("#tab-ops")
  },
  downloadExcel: document.querySelector("#downloadExcel"),
  excelDownloadState: document.querySelector("#excelDownloadState"),
  casesSummary: document.querySelector("#casesSummary"),
  caseStatusFilters: document.querySelector("#caseStatusFilters"),
  caseSearchInput: document.querySelector("#caseSearchInput"),
  reportsSummary: document.querySelector("#reportsSummary"),
  reportRiskFilters: document.querySelector("#reportRiskFilters"),
  cases: document.querySelector("#cases"),
  reports: document.querySelector("#reports"),
  conversationState: document.querySelector("#conversationState"),
  conversationDetail: document.querySelector("#conversationDetail"),
  runtimeMeta: document.querySelector("#runtimeMeta"),
  agentCards: document.querySelector("#agentCards"),
  skillsGrid: document.querySelector("#skillsGrid"),
  tracesSummary: document.querySelector("#tracesSummary"),
  traceRiskFilters: document.querySelector("#traceRiskFilters"),
  traceIntentFilters: document.querySelector("#traceIntentFilters"),
  traceOverrideToggle: document.querySelector("#traceOverrideToggle"),
  traceSearchInput: document.querySelector("#traceSearchInput"),
  traceList: document.querySelector("#traceList"),
  traceDetailMeta: document.querySelector("#traceDetailMeta"),
  traceDetail: document.querySelector("#traceDetail"),
  dlqActionState: document.querySelector("#dlqActionState"),
  deadLetters: document.querySelector("#deadLetters"),
  jobsSummary: document.querySelector("#jobsSummary"),
  jobStatusFilters: document.querySelector("#jobStatusFilters"),
  toolJobs: document.querySelector("#toolJobs"),
  auditsSummary: document.querySelector("#auditsSummary"),
  auditStatusFilters: document.querySelector("#auditStatusFilters"),
  toolAudits: document.querySelector("#toolAudits"),
  knowledgeState: document.querySelector("#knowledgeState"),
  knowledgeStatusGrid: document.querySelector("#knowledgeStatusGrid"),
  knowledgeUploadForm: document.querySelector("#knowledgeUploadForm"),
  knowledgeFile: document.querySelector("#knowledgeFile"),
  knowledgeUploadState: document.querySelector("#knowledgeUploadState"),
  rebuildVector: document.querySelector("#rebuildVector"),
  backupVector: document.querySelector("#backupVector"),
  metricsState: document.querySelector("#metricsState"),
  downloadPromMetrics: document.querySelector("#downloadPromMetrics"),
  opsMetricsGrid: document.querySelector("#opsMetricsGrid"),
  opsRouteMetrics: document.querySelector("#opsRouteMetrics"),
  usersSummary: document.querySelector("#usersSummary"),
  usersList: document.querySelector("#usersList"),
  createUserForm: document.querySelector("#createUserForm"),
  newUserUsername: document.querySelector("#newUserUsername"),
  newUserDisplayName: document.querySelector("#newUserDisplayName"),
  newUserPassword: document.querySelector("#newUserPassword"),
  newUserRole: document.querySelector("#newUserRole"),
  createUserSubmit: document.querySelector("#createUserSubmit"),
  createUserState: document.querySelector("#createUserState"),
  passwordDialog: document.querySelector("#passwordDialog"),
  passwordForm: document.querySelector("#passwordForm"),
  closePasswordDialog: document.querySelector("#closePasswordDialog"),
  cancelPasswordBtn: document.querySelector("#cancelPasswordBtn"),
  currentPasswordInput: document.querySelector("#currentPasswordInput"),
  newPasswordInput: document.querySelector("#newPasswordInput"),
  confirmPasswordInput: document.querySelector("#confirmPasswordInput"),
  passwordStatus: document.querySelector("#passwordStatus"),
  submitPasswordBtn: document.querySelector("#submitPasswordBtn")
};

function readAuth() {
  try {
    return JSON.parse(sessionStorage.getItem(AUTH_KEY) || "null");
  } catch {
    return null;
  }
}

function saveAuth(auth) {
  sessionStorage.setItem(AUTH_KEY, JSON.stringify(auth));
}

function clearAuth() {
  sessionStorage.removeItem(AUTH_KEY);
}

function authHeader() {
  const auth = readAuth();
  if (!auth?.token) {
    window.location.replace("/");
    return "";
  }
  return `Bearer ${auth.token}`;
}

async function api(path, options = {}) {
  const authorization = authHeader();
  if (!authorization) {
    throw Object.assign(new Error("未登录"), { status: 401 });
  }
  const headers = { ...(options.headers || {}), Authorization: authorization };
  const response = await fetch(path, { ...options, headers });
  if (!response.ok) {
    if (response.status === 401) {
      logout();
    }
    let detail = "";
    try {
      const data = await response.json();
      detail = data.detail || JSON.stringify(data);
    } catch {
      detail = await response.text();
    }
    throw new Error(detail || `${response.status} ${response.statusText}`);
  }
  return response;
}

function setPill(el, text, tone = "ok") {
  if (!el) return;
  el.textContent = text;
  el.className = `pill ${tone}`;
}

function makeBadge(text, tone = "neutral") {
  const span = document.createElement("span");
  span.className = `badge badge-${tone}`;
  span.textContent = text;
  return span;
}

function statusTone(status) {
  const s = (status || "").toUpperCase();
  if (["HIGH", "DEAD", "FAILED", "BLOCKED", "DOWN", "SAFETY_OVERRIDE"].includes(s)) return "danger";
  if (["MEDIUM", "PENDING", "RUNNING", "OPEN", "SIMULATED", "DEGRADED", "REQUEUED"].includes(s)) return "warn";
  if (["LOW", "SUCCESS", "READY", "AUTHORIZED", "ACKNOWLEDGED", "UP", "OK", "ALERT_SENT", "FINAL_ACCEPTED"].includes(s)) return "ok";
  return "neutral";
}

function isAdmin(profile) {
  return profile.roles?.some((role) => role.authority === "ROLE_ADMIN");
}

function displayModel(model) {
  return (model || "").includes("careharbor-qwen2.5-7b-ft") ? "微调 Qwen2.5-7B" : model;
}

function displayTime(value) {
  return value ? new Date(value).toLocaleString() : "";
}

function roleLabel(role) {
  const value = (role || "").toUpperCase();
  if (value === "USER") return "学生";
  if (value === "ASSISTANT") return "CareHarbor";
  if (value === "SYSTEM") return "系统";
  return role || "未知角色";
}

function switchTab(tabName) {
  if (!els.tabPanels[tabName]) return;
  state.activeTab = tabName;
  for (const button of els.tabButtons) {
    const active = button.dataset.tab === tabName;
    button.classList.toggle("active", active);
    button.setAttribute("aria-selected", active ? "true" : "false");
  }
  for (const [key, panel] of Object.entries(els.tabPanels)) {
    panel.hidden = key !== tabName;
  }
}

async function checkHealth() {
  try {
    const response = await fetch("/actuator/health");
    const body = await response.json();
    setPill(els.serviceState, body.status === "UP" ? "服务正常" : `服务 ${body.status}`, body.status === "UP" ? "ok" : "danger");
  } catch {
    setPill(els.serviceState, "服务 DOWN", "danger");
  }
}

async function loadProfile() {
  try {
    const response = await api("/api/profile");
    const profile = await response.json();
    if (!isAdmin(profile)) {
      window.location.replace("/student.html");
      return null;
    }
    state.profile = profile;
    els.activeAccount.textContent = profile.displayName || profile.username;
    return profile;
  } catch {
    clearAuth();
    window.location.replace("/");
    return null;
  }
}

async function loadAgentStatus() {
  try {
    const response = await api("/api/agent/status");
    const status = await response.json();
    state.modelName = status.model || "mock";
    if (status.realModelEnabled) {
      setPill(els.modelState, `${status.provider} / ${displayModel(state.modelName)}`, "ok");
    } else {
      setPill(els.modelState, "mock 演示", "warn");
    }
    const activeFw = status.agentFramework?.active || "unknown";
    setPill(els.frameworkState, `编排: ${activeFw}`, "ok");
    renderAgentOverview(status);
  } catch (error) {
    setPill(els.frameworkState, "编排读取失败", "danger");
    els.runtimeMeta.textContent = `读取失败：${error.message}`;
  }
}

function renderAgentOverview(status) {
  const fw = status.agentFramework || {};
  const loop = status.loop || {};
  els.runtimeMeta.textContent = `活跃框架 ${fw.active || "-"} · 调度器 ${loop.scheduler || "-"} · 最大步数 ${loop.maxSteps ?? "-"}`;

  els.agentCards.innerHTML = "";
  const agents = status.agents || [];
  for (const agent of agents) {
    const card = document.createElement("article");
    card.className = "mini-card";
    const head = document.createElement("div");
    head.className = "mini-card-head";
    const name = document.createElement("strong");
    name.textContent = agent.name;
    head.append(name, makeBadge(agent.status || "READY", statusTone(agent.status)));
    const desc = document.createElement("p");
    desc.textContent = agent.description || "";
    card.append(head, desc);
    els.agentCards.append(card);
  }

  els.skillsGrid.innerHTML = "";
  const skills = status.skills || [];
  for (const skill of skills) {
    const card = document.createElement("article");
    card.className = "skill-card";
    const head = document.createElement("div");
    head.className = "mini-card-head";
    const name = document.createElement("strong");
    name.textContent = skill.name;
    head.append(name, makeBadge(skill.status || "READY", statusTone(skill.status)));
    const desc = document.createElement("p");
    desc.textContent = skill.description || "";
    const path = document.createElement("code");
    path.textContent = skill.path || "";
    card.append(head, desc, path);
    els.skillsGrid.append(card);
  }
}

async function fetchJsonPanel(path) {
  const response = await api(path);
  return response.json();
}

async function loadAdminDashboard() {
  const results = await Promise.allSettled([
    fetchJsonPanel(`/api/admin/reports?limit=${ADMIN_PAGE_LIMIT}`),
    fetchJsonPanel(`/api/admin/cases?limit=${ADMIN_PAGE_LIMIT}`),
    fetchJsonPanel(`/api/admin/excel-records?limit=${ADMIN_PAGE_LIMIT}`),
    fetchJsonPanel(`/api/admin/alerts?limit=${ADMIN_PAGE_LIMIT}`),
    fetchJsonPanel(`/api/admin/agent-traces?limit=${ADMIN_PAGE_LIMIT}`),
    fetchJsonPanel(`/api/admin/tool-jobs?limit=${ADMIN_PAGE_LIMIT}`),
    fetchJsonPanel(`/api/admin/tool-audits?limit=${ADMIN_PAGE_LIMIT}`),
    fetchJsonPanel(`/api/admin/dead-letters?limit=${ADMIN_PAGE_LIMIT}`)
  ]);

  const [reportsRes, casesRes, excelRes, alertsRes, tracesRes, jobsRes, auditsRes, dlqRes] = results;

  const reports = reportsRes.status === "fulfilled" ? reportsRes.value : state.reports;
  const cases = casesRes.status === "fulfilled" ? casesRes.value : state.cases;
  const excel = excelRes.status === "fulfilled" ? excelRes.value : [];
  const alerts = alertsRes.status === "fulfilled" ? alertsRes.value : [];
  const traces = tracesRes.status === "fulfilled" ? tracesRes.value : state.traces;
  const jobs = jobsRes.status === "fulfilled" ? jobsRes.value : state.jobs;
  const audits = auditsRes.status === "fulfilled" ? auditsRes.value : state.audits;
  const deadLetters = dlqRes.status === "fulfilled" ? dlqRes.value : [];

  state.reports = reports;
  state.cases = cases;
  state.traces = traces;
  state.jobs = jobs;
  state.audits = audits;

  // Prune case note caches for cases no longer in the active list.
  const activeCaseIds = new Set(cases.map((item) => item.id));
  for (const key of Array.from(state.caseNotes.keys())) {
    if (!activeCaseIds.has(key)) {
      state.caseNotes.delete(key);
      state.caseNoteSeq.delete(key);
    }
  }

  // Top KPI cards always show unfiltered totals even when list filters are active.
  els.metricReports.textContent = reportsRes.status === "fulfilled" ? String(reports.length) : "-";
  els.metricHigh.textContent = reportsRes.status === "fulfilled" ? String(reports.filter((item) => item.riskLevel === "HIGH").length) : "-";
  els.metricCases.textContent = casesRes.status === "fulfilled" ? String(cases.length) : "-";
  els.metricExcel.textContent = excelRes.status === "fulfilled" ? String(excel.length) : "-";
  els.metricAlerts.textContent = alertsRes.status === "fulfilled" ? String(alerts.length) : "-";
  els.metricTraces.textContent = `${tracesRes.status === "fulfilled" ? traces.length : "-"} / ${dlqRes.status === "fulfilled" ? deadLetters.length : "-"}`;

  els.tabBadgeCases.textContent = `${cases.length}/${reports.length}`;
  els.tabBadgeTraces.textContent = String(traces.length);
  els.tabBadgeTools.textContent = deadLetters.length > 0 ? `${jobs.length} · DLQ ${deadLetters.length}` : String(jobs.length);

  if (casesRes.status !== "fulfilled") {
    els.casesSummary.textContent = `个案读取失败：${casesRes.reason?.message || "未知错误"}`;
  }
  if (jobsRes.status !== "fulfilled") {
    els.jobsSummary.textContent = `任务读取失败：${jobsRes.reason?.message || "未知错误"}`;
  }
  if (auditsRes.status !== "fulfilled") {
    els.auditsSummary.textContent = `审计读取失败：${auditsRes.reason?.message || "未知错误"}`;
  }

  if (casesRes.status === "fulfilled") renderCases(cases);
  if (reportsRes.status === "fulfilled") renderReports(reports);
  if (tracesRes.status === "fulfilled") renderTraces(traces);
  if (dlqRes.status === "fulfilled") renderDeadLetters(deadLetters);
  if (jobsRes.status === "fulfilled") renderToolJobs(jobs);
  if (auditsRes.status === "fulfilled") renderToolAudits(audits);
}

/* ---------- Tab 1: Cases & Reports ---------- */

function renderCases(cases) {
  const statusFilter = state.caseStatusFilter;
  const keyword = state.caseSearch.trim().toLowerCase();
  const filtered = cases.filter((item) => {
    if (statusFilter !== "ALL" && (item.status || "").toUpperCase() !== statusFilter) {
      return false;
    }
    if (keyword) {
      const hay = `#${item.id} 报告#${item.reportId} ${item.owner || ""} ${item.acknowledgedBy || ""} ${item.summary || ""} ${item.handoffSummary || ""}`.toLowerCase();
      if (!hay.includes(keyword)) return false;
    }
    return true;
  });
  els.casesSummary.textContent =
    statusFilter === "ALL" && !keyword
      ? `${cases.length} 个个案`
      : `筛选显示 ${filtered.length}/${cases.length} 个个案`;
  els.cases.innerHTML = "";
  if (!filtered.length) {
    els.cases.innerHTML = `<div class="empty small"><strong>暂无匹配个案</strong><p>${cases.length ? "可清除状态筛选或搜索词查看全部个案。" : "中高风险报告会自动创建风险个案。"}</p></div>`;
    return;
  }
  filtered.forEach((item, index) => {
    const card = document.createElement("article");
    card.className = `case-card risk-${(item.riskLevel || "low").toLowerCase()}`;
    card.dataset.caseId = String(item.id);

    const head = document.createElement("div");
    head.className = "case-head";
    const titleWrap = document.createElement("div");
    titleWrap.className = "inline-badges";
    const title = document.createElement("strong");
    title.textContent = `个案 #${item.id}`;
    titleWrap.append(title, makeBadge(item.riskLevel, statusTone(item.riskLevel)), makeBadge(item.status, statusTone(item.status)));
    const time = document.createElement("span");
    time.textContent = displayTime(item.updatedAt);
    head.append(titleWrap, time);

    const meta = document.createElement("small");
    const ackPart = item.acknowledgedBy
      ? ` · 接手人 ${item.acknowledgedBy} (${displayTime(item.acknowledgedAt)})`
      : " · 待接手";
    meta.textContent = `报告 #${item.reportId} · 负责人 ${item.owner || "未分配"}${ackPart}`;

    const summary = document.createElement("p");
    summary.textContent = item.summary || "";

    const handoffDetails = document.createElement("details");
    handoffDetails.className = "handoff-details";
    const handoffSummary = document.createElement("summary");
    handoffSummary.textContent = "查看辅导员交接摘要";
    const handoffPre = document.createElement("pre");
    handoffPre.textContent = item.handoffSummary || "无交接摘要";
    handoffDetails.append(handoffSummary, handoffPre);

    const shouldAutoLoad = index < AUTO_LOAD_CASE_NOTES_LIMIT;
    const cachedNotes = state.caseNotes.get(item.id);

    const actionRow = document.createElement("div");
    actionRow.className = "case-actions";

    const ackBtn = document.createElement("button");
    ackBtn.type = "button";
    ackBtn.className = item.status === "ACKNOWLEDGED" ? "ghost btn-sm" : "primary btn-sm";
    ackBtn.textContent = item.status === "ACKNOWLEDGED" ? "重新确认接手" : "确认接手";

    const refreshNotesBtn = document.createElement("button");
    refreshNotesBtn.type = "button";
    refreshNotesBtn.className = "ghost btn-sm";
    refreshNotesBtn.textContent = shouldAutoLoad || cachedNotes ? "刷新跟进记录" : "加载跟进记录";

    const statusMsg = document.createElement("span");
    statusMsg.className = "hint";

    actionRow.append(ackBtn, refreshNotesBtn, statusMsg);

    const notesWrap = document.createElement("div");
    notesWrap.className = "case-notes-wrap";
    const notesTitle = document.createElement("p");
    notesTitle.className = "panel-label";
    notesTitle.textContent = "跟进记录（NOTES）";
    const notesList = document.createElement("div");
    notesList.className = "case-notes-list";
    if (cachedNotes) {
      renderCaseNotesList(notesList, cachedNotes);
    } else {
      notesList.textContent = shouldAutoLoad ? "正在加载跟进记录..." : "按需加载：点击上方「加载跟进记录」查看历史记录。";
    }
    notesWrap.append(notesTitle, notesList);

    const noteForm = document.createElement("form");
    noteForm.className = "note-form";
    const noteInput = document.createElement("input");
    noteInput.type = "text";
    noteInput.maxLength = 2000;
    noteInput.placeholder = "输入辅导员跟进记录（如：已电话联系学生并预约面谈）";
    noteInput.required = true;
    const noteSubmit = document.createElement("button");
    noteSubmit.type = "submit";
    noteSubmit.className = "primary btn-sm";
    noteSubmit.textContent = "提交记录";
    noteForm.append(noteInput, noteSubmit);

    ackBtn.addEventListener("click", async () => {
      ackBtn.disabled = true;
      statusMsg.textContent = "正在确认接手...";
      try {
        await api(`/api/admin/cases/${item.id}/ack`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ note: "" })
        });
        statusMsg.textContent = "已确认接手";
      } catch (error) {
        statusMsg.textContent = `确认失败：${error.message}`;
        ackBtn.disabled = false;
        return;
      }
      try {
        await loadAdminDashboard();
      } catch (refreshError) {
        statusMsg.textContent = `已确认接手（列表刷新失败：${refreshError.message}）`;
        ackBtn.disabled = false;
      }
    });

    refreshNotesBtn.addEventListener("click", () => {
      refreshNotesBtn.textContent = "刷新跟进记录";
      loadCaseNotes(item.id, notesList, statusMsg);
    });

    noteForm.addEventListener("submit", async (event) => {
      event.preventDefault();
      const text = noteInput.value.trim();
      if (!text) return;
      noteSubmit.disabled = true;
      statusMsg.textContent = "正在提交跟进记录...";
      try {
        await api(`/api/admin/cases/${item.id}/notes`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ note: text })
        });
        noteInput.value = "";
        statusMsg.textContent = "已新增跟进记录";
        refreshNotesBtn.textContent = "刷新跟进记录";
        await loadCaseNotes(item.id, notesList, statusMsg);
      } catch (error) {
        statusMsg.textContent = `提交失败：${error.message}`;
      } finally {
        noteSubmit.disabled = false;
      }
    });

    card.append(head, meta, summary, handoffDetails, actionRow, notesWrap, noteForm);
    els.cases.append(card);
    if (shouldAutoLoad) {
      loadCaseNotes(item.id, notesList);
    }
  });
}

async function loadCaseNotes(caseId, container, feedbackEl = null) {
  const seq = (state.caseNoteSeq.get(caseId) || 0) + 1;
  state.caseNoteSeq.set(caseId, seq);
  try {
    const response = await api(`/api/admin/cases/${caseId}/notes`);
    const notes = await response.json();
    if (state.caseNoteSeq.get(caseId) !== seq) return;
    state.caseNotes.set(caseId, notes);
    if (!container.isConnected) return;
    renderCaseNotesList(container, notes);
    if (feedbackEl) feedbackEl.textContent = `共 ${notes.length} 条跟进记录`;
  } catch (error) {
    if (state.caseNoteSeq.get(caseId) !== seq || !container.isConnected) return;
    container.textContent = `跟进记录读取失败：${error.message}`;
  }
}

function renderCaseNotesList(container, notes) {
  container.innerHTML = "";
  if (!notes.length) {
    const empty = document.createElement("p");
    empty.className = "hint";
    empty.textContent = "暂无跟进记录，可点击“确认接手”或下方表单新增。";
    container.append(empty);
    return;
  }
  for (const note of notes) {
    const row = document.createElement("div");
    row.className = "note-item";
    const meta = document.createElement("div");
    meta.className = "note-meta";
    const actor = document.createElement("strong");
    actor.textContent = note.actor || "admin";
    const ts = document.createElement("span");
    ts.textContent = displayTime(note.createdAt);
    meta.append(actor, ts);
    const body = document.createElement("p");
    body.textContent = note.note || "";
    row.append(meta, body);
    container.append(row);
  }
}

async function downloadExcelLedger() {
  els.downloadExcel.disabled = true;
  els.excelDownloadState.textContent = "正在请求 Excel 风险台账...";
  try {
    const response = await api("/api/admin/excel/download");
    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "careharbor-risk-ledger.xlsx";
    document.body.append(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    els.excelDownloadState.textContent = `下载成功（${Math.max(1, Math.round(blob.size / 1024))} KB）`;
  } catch (error) {
    els.excelDownloadState.textContent = `无法下载：${error.message}`;
  } finally {
    els.downloadExcel.disabled = false;
  }
}

function renderReports(reports) {
  const filter = state.reportRiskFilter;
  const filtered = filter === "ALL" ? reports : reports.filter((item) => (item.riskLevel || "").toUpperCase() === filter);
  els.reportsSummary.textContent = filter === "ALL" ? `${reports.length} 条报告` : `筛选 ${filter}：${filtered.length} 条`;
  els.reports.innerHTML = "";
  if (!filtered.length) {
    els.reports.innerHTML = `<div class="empty small"><strong>暂无匹配报告</strong><p>当前筛选条件下没有报告记录。</p></div>`;
    return;
  }
  for (const item of filtered) {
    const card = document.createElement("button");
    card.type = "button";
    card.className = `report risk-${(item.riskLevel || "low").toLowerCase()}`;
    card.dataset.sessionId = item.sessionId;

    const head = document.createElement("div");
    head.className = "report-head";
    const titleWrap = document.createElement("div");
    titleWrap.className = "inline-badges";
    const title = document.createElement("strong");
    title.textContent = `${item.displayName} (${item.username})`;
    titleWrap.append(title, makeBadge(item.riskLevel, statusTone(item.riskLevel)), makeBadge(item.intent, "neutral"));
    const time = document.createElement("span");
    time.textContent = displayTime(item.createdAt);
    head.append(titleWrap, time);

    const summary = document.createElement("p");
    summary.textContent = item.summary;
    const content = document.createElement("small");
    content.textContent = item.content;
    const action = document.createElement("span");
    action.className = "report-action";
    action.textContent = "查看只读会话档案 →";

    card.append(head, summary, content, action);
    card.addEventListener("click", () => loadConversation(item.sessionId));
    els.reports.append(card);
  }
}

async function loadConversation(sessionId) {
  if (!sessionId) {
    els.conversationState.textContent = "该报告缺少会话 ID";
    return;
  }
  if (state.conversationController) {
    state.conversationController.abort();
  }
  const controller = new AbortController();
  state.conversationController = controller;
  const seq = ++state.conversationSeq;
  els.conversationState.textContent = "正在读取...";
  els.conversationDetail.innerHTML = `<div class="empty small"><strong>加载中</strong><p>正在读取历史消息。</p></div>`;
  for (const card of els.reports.querySelectorAll(".report")) {
    card.classList.toggle("active", card.dataset.sessionId === sessionId);
  }
  try {
    const response = await api(`/api/admin/conversations/${encodeURIComponent(sessionId)}`, {
      signal: controller.signal
    });
    const conversation = await response.json();
    if (seq !== state.conversationSeq) return;
    renderConversation(conversation);
  } catch (error) {
    if (error.name === "AbortError" || seq !== state.conversationSeq) return;
    els.conversationState.textContent = "读取失败";
    els.conversationDetail.innerHTML = "";
    const empty = document.createElement("div");
    empty.className = "empty small";
    const title = document.createElement("strong");
    title.textContent = "无法查看档案";
    const detail = document.createElement("p");
    detail.textContent = error.message;
    empty.append(title, detail);
    els.conversationDetail.append(empty);
  }
}

function renderConversation(conversation) {
  const messages = conversation.messages || [];
  els.conversationState.textContent = `${conversation.title || conversation.sessionId} · ${messages.length} 条消息`;
  els.conversationDetail.innerHTML = "";
  if (!messages.length) {
    els.conversationDetail.innerHTML = `<div class="empty small"><strong>暂无消息</strong><p>这个会话还没有写入消息记录。</p></div>`;
    return;
  }
  for (const message of messages) {
    const role = (message.role || "").toLowerCase();
    const row = document.createElement("article");
    row.className = `conversation-message ${role}`;

    const meta = document.createElement("div");
    meta.className = "conversation-meta";
    const label = document.createElement("strong");
    label.textContent = roleLabel(message.role);
    const time = document.createElement("span");
    time.textContent = displayTime(message.createdAt);
    meta.append(label, time);

    const bubble = document.createElement("div");
    bubble.className = "conversation-bubble";
    bubble.textContent = message.content || "";

    row.append(meta, bubble);
    els.conversationDetail.append(row);
  }
}

/* ---------- Tab 2: Agent Traces ---------- */

function traceHasSafetyOverride(trace) {
  const steps = trace.agentSteps || [];
  return steps.some((step) => step.type === "SAFETY_OVERRIDE" || step.action === "SAFETY_OVERRIDE");
}

function traceTelemetrySummary(trace) {
  const steps = trace.agentSteps || [];
  const llm = steps.find((entry) => entry && entry.kind === "llm_telemetry") || null;
  const stream = steps.find((entry) => entry && entry.kind === "stream_telemetry") || null;
  return { llm, stream };
}

function renderTraces(traces) {
  const riskFilter = state.traceRiskFilter;
  const intentFilter = state.traceIntentFilter;
  const overrideOnly = state.traceOverrideOnly;
  const keyword = state.traceSearch.trim().toLowerCase();

  const filtered = traces.filter((item) => {
    if (riskFilter !== "ALL" && (item.riskLevel || "").toUpperCase() !== riskFilter) return false;
    if (intentFilter !== "ALL" && (item.intent || "").toUpperCase() !== intentFilter) return false;
    if (overrideOnly && !traceHasSafetyOverride(item)) return false;
    if (keyword) {
      const hay = `#${item.id} ${item.username || ""} ${item.sessionId || ""} ${item.originalInput || ""} ${item.sanitizedInput || ""}`.toLowerCase();
      if (!hay.includes(keyword)) return false;
    }
    return true;
  });
  const isFiltered = riskFilter !== "ALL" || intentFilter !== "ALL" || overrideOnly || Boolean(keyword);
  els.tracesSummary.textContent = isFiltered
    ? `筛选显示 ${filtered.length}/${traces.length} 条`
    : `${traces.length} 条 Trace`;
  els.traceList.innerHTML = "";
  if (!filtered.length) {
    els.traceList.innerHTML = `<div class="empty small"><strong>暂无匹配 Trace</strong><p>当前筛选条件下没有 Agent Trace 记录。</p></div>`;
    els.traceDetail.innerHTML = `<div class="empty small"><strong>暂无回放数据</strong><p>可清除筛选条件或等待新对话产生。</p></div>`;
    els.traceDetailMeta.textContent = "无记录";
    return;
  }

  for (const trace of filtered) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `trace-item risk-${(trace.riskLevel || "low").toLowerCase()}`;
    btn.dataset.traceId = String(trace.id);
    if (state.selectedTraceId === trace.id) {
      btn.classList.add("active");
    }

    const head = document.createElement("div");
    head.className = "report-head";
    const badges = document.createElement("div");
    badges.className = "inline-badges";
    const idLabel = document.createElement("strong");
    idLabel.textContent = `Trace #${trace.id}`;
    badges.append(
      idLabel,
      makeBadge(trace.intent, "neutral"),
      makeBadge(trace.riskLevel, statusTone(trace.riskLevel))
    );
    if (traceHasSafetyOverride(trace)) {
      badges.append(makeBadge("SAFETY_OVERRIDE", "danger"));
    }
    const { stream } = traceTelemetrySummary(trace);
    if (stream && typeof stream.ttftMs === "number") {
      badges.append(makeBadge(`TTFT ${stream.ttftMs}ms`, "neutral"));
    }
    const ts = document.createElement("span");
    ts.textContent = displayTime(trace.createdAt);
    head.append(badges, ts);

    const preview = document.createElement("p");
    preview.textContent = (trace.sanitizedInput || trace.originalInput || "").slice(0, 110);

    const meta = document.createElement("small");
    const ragCount = (trace.retrievedKnowledge || []).length;
    const redacted = trace.originalInput !== trace.sanitizedInput ? " · PII已脱敏" : "";
    meta.textContent = `用户 ${trace.username || "-"} · 会话 ${(trace.sessionId || "").slice(0, 10)} · RAG ${ragCount} 条${redacted}`;

    btn.append(head, preview, meta);
    btn.addEventListener("click", () => selectTrace(trace.id));
    els.traceList.append(btn);
  }

  const targetId = filtered.some((t) => t.id === state.selectedTraceId) ? state.selectedTraceId : filtered[0].id;
  selectTrace(targetId);
}

function selectTrace(traceId) {
  state.selectedTraceId = traceId;
  for (const item of els.traceList.querySelectorAll(".trace-item")) {
    item.classList.toggle("active", Number(item.dataset.traceId) === traceId);
  }
  const trace = state.traces.find((item) => item.id === traceId);
  if (!trace) return;
  renderTraceDetail(trace);
}

function renderTraceDetail(trace) {
  const hasOverride = traceHasSafetyOverride(trace);
  els.traceDetailMeta.textContent = `Trace #${trace.id} · ${trace.username || "-"} · ${displayTime(trace.createdAt)}`;
  els.traceDetail.innerHTML = "";

  if (hasOverride) {
    const alert = document.createElement("div");
    alert.className = "override-banner";
    alert.textContent = "本轮已触发 SAFETY_OVERRIDE：安全底线强制接管并升级至高风险应急处置。";
    els.traceDetail.append(alert);
  }

  // 0. LLM & Stream Telemetry strip (when available)
  const { llm, stream } = traceTelemetrySummary(trace);
  if (llm || stream) {
    const strip = document.createElement("div");
    strip.className = "telemetry-strip";
    const addChip = (label, value) => {
      const chip = document.createElement("span");
      chip.className = "telemetry-chip";
      const k = document.createElement("span");
      k.textContent = label;
      const v = document.createElement("strong");
      v.textContent = String(value);
      chip.append(k, v);
      strip.append(chip);
    };
    if (stream) {
      if (stream.harnessMs !== undefined) addChip("Harness", `${stream.harnessMs} ms`);
      if (stream.ttftMs !== undefined) addChip("TTFT", `${stream.ttftMs} ms`);
      if (stream.totalMs !== undefined) addChip("Total", `${stream.totalMs} ms`);
    }
    const streamTokens = stream?.streamCall?.totalTokens || 0;
    const totalTokens = (llm?.totalTokens || 0) + streamTokens;
    const totalCalls = (llm?.callCount || 0) + (stream?.streamCall ? 1 : 0);
    if (totalCalls > 0) addChip("LLM 调用", `${totalCalls} 次`);
    if (totalTokens > 0) addChip("Tokens", `${totalTokens}${llm?.estimated || stream?.streamCall?.estimated ? " (est)" : ""}`);
    els.traceDetail.append(strip);
  }

  // 1. PII Comparison
  const piiSec = document.createElement("section");
  piiSec.className = "trace-section";
  const piiHead = document.createElement("div");
  piiHead.className = "inline-badges";
  const piiTitle = document.createElement("h3");
  piiTitle.textContent = "1. PII 脱敏前后对比";
  const redacted = trace.originalInput !== trace.sanitizedInput;
  piiHead.append(piiTitle, makeBadge(redacted ? "已执行脱敏" : "无敏感字段变更", redacted ? "warn" : "ok"));
  const piiGrid = document.createElement("div");
  piiGrid.className = "pii-compare";

  const origBox = document.createElement("div");
  origBox.className = "compare-box";
  const origLabel = document.createElement("span");
  origLabel.className = "panel-label";
  origLabel.textContent = "ORIGINAL INPUT（原始输入）";
  const origPre = document.createElement("pre");
  origPre.textContent = trace.originalInput || "";
  origBox.append(origLabel, origPre);

  const sanBox = document.createElement("div");
  sanBox.className = "compare-box";
  const sanLabel = document.createElement("span");
  sanLabel.className = "panel-label";
  sanLabel.textContent = "SANITIZED INPUT（入模脱敏输入）";
  const sanPre = document.createElement("pre");
  sanPre.textContent = trace.sanitizedInput || "";
  sanBox.append(sanLabel, sanPre);

  piiGrid.append(origBox, sanBox);
  piiSec.append(piiHead, piiGrid);
  if (trace.memoryBrief) {
    const brief = document.createElement("p");
    brief.className = "hint";
    brief.textContent = `记忆摘要：${trace.memoryBrief}`;
    piiSec.append(brief);
  }
  els.traceDetail.append(piiSec);

  // 2. Agent Timeline
  const timelineSec = document.createElement("section");
  timelineSec.className = "trace-section";
  const timelineTitle = document.createElement("h3");
  timelineTitle.textContent = "2. Agent 步进 / 黑板事件时间线";
  timelineSec.append(timelineTitle);

  const rawSteps = trace.agentSteps || [];
  const collabEvents = rawSteps.filter((entry) => entry.kind === "agent_event");
  const legacySteps = rawSteps.filter((entry) => !entry.kind && "action" in entry);
  const timelineItems = collabEvents.length ? collabEvents : legacySteps;

  if (!timelineItems.length) {
    const empty = document.createElement("p");
    empty.className = "hint";
    empty.textContent = "无步骤记录";
    timelineSec.append(empty);
  } else {
    const list = document.createElement("ol");
    list.className = "timeline";
    for (const item of timelineItems) {
      const li = document.createElement("li");
      const eventType = item.type || item.action || "EVENT";
      const actor = item.actor || item.agent || "System";
      const meta = item.metadata || {};
      const isOverride = eventType === "SAFETY_OVERRIDE";
      li.className = isOverride ? "timeline-item timeline-override" : "timeline-item";

      const row = document.createElement("div");
      row.className = "timeline-head";
      const left = document.createElement("div");
      left.className = "inline-badges";
      const actorEl = document.createElement("strong");
      actorEl.textContent = actor;
      left.append(actorEl, makeBadge(eventType, statusTone(eventType)));
      if (meta.parallel) {
        left.append(makeBadge("PARALLEL", "ok"));
      }
      if (meta.durationMs !== undefined && meta.durationMs !== null) {
        left.append(makeBadge(`${meta.durationMs} ms`, "neutral"));
      }
      if (item.artifactId) {
        const art = document.createElement("code");
        art.textContent = item.artifactId;
        left.append(art);
      }
      row.append(left);

      const desc = document.createElement("p");
      desc.textContent = item.message || item.observation || item.detail || "";
      li.append(row);
      if (desc.textContent) li.append(desc);
      list.append(li);
    }
    timelineSec.append(list);
  }
  els.traceDetail.append(timelineSec);

  // 3. RAG Evidence
  const ragSec = document.createElement("section");
  ragSec.className = "trace-section";
  const ragTitle = document.createElement("h3");
  const knowledge = trace.retrievedKnowledge || [];
  ragTitle.textContent = `3. RAG 召回证据列表（${knowledge.length} 条）`;
  ragSec.append(ragTitle);
  if (!knowledge.length) {
    const empty = document.createElement("p");
    empty.className = "hint";
    empty.textContent = "本轮未触发知识库召回（例如普通闲聊或高风险直达应急回复）。";
    ragSec.append(empty);
  } else {
    const ragList = document.createElement("div");
    ragList.className = "rag-evidence-list";
    for (const chunk of knowledge) {
      const box = document.createElement("article");
      box.className = "evidence-card";
      const head = document.createElement("div");
      head.className = "mini-card-head";
      const src = document.createElement("strong");
      src.textContent = chunk.source || "unknown";
      const scoreText = typeof chunk.score === "number" ? `score ${chunk.score.toFixed(4)}` : "score -";
      head.append(src, makeBadge(scoreText, "ok"));
      const body = document.createElement("p");
      body.textContent = chunk.content || "";
      box.append(head, body);
      ragList.append(box);
    }
    ragSec.append(ragList);
  }
  els.traceDetail.append(ragSec);

  // 4. Psychological Assessment JSON
  const assessSec = document.createElement("section");
  assessSec.className = "trace-section";
  const assessTitle = document.createElement("h3");
  assessTitle.textContent = "4. 心理评估 JSON";
  assessSec.append(assessTitle);

  const assessment = trace.assessment || {};
  const summaryGrid = document.createElement("div");
  summaryGrid.className = "assess-kv";
  const fields = [
    ["意图", trace.intent || "-"],
    ["风险等级", trace.riskLevel || assessment.risk || "-"],
    ["情绪标签", assessment.emotion || "-"],
    ["情绪分数", assessment.emotion_score ?? assessment.emotionScore ?? "-"],
    ["置信度", assessment.confidence ?? "-"],
    ["摘要", assessment.summary || "-"]
  ];
  for (const [k, v] of fields) {
    const cell = document.createElement("div");
    cell.className = "kv-cell";
    const keyEl = document.createElement("span");
    keyEl.textContent = k;
    const valEl = document.createElement("strong");
    valEl.textContent = String(v);
    cell.append(keyEl, valEl);
    summaryGrid.append(cell);
  }
  const jsonPre = document.createElement("pre");
  jsonPre.className = "json-pre";
  jsonPre.textContent = JSON.stringify(
    { intent: trace.intent, riskLevel: trace.riskLevel, assessment },
    null,
    2
  );
  assessSec.append(summaryGrid, jsonPre);
  els.traceDetail.append(assessSec);
}

/* ---------- Tab 3: Tool Outbox & Audits ---------- */

function renderDeadLetters(deadLetters) {
  els.deadLetters.innerHTML = "";
  if (!deadLetters.length) {
    els.deadLetters.innerHTML = `<div class="empty small"><strong>死信队列为空</strong><p>当前没有失败超限的工具任务。</p></div>`;
    return;
  }
  for (const dlq of deadLetters) {
    const card = document.createElement("article");
    card.className = "ops-card ops-danger";

    const head = document.createElement("div");
    head.className = "case-head";
    const titleWrap = document.createElement("div");
    titleWrap.className = "inline-badges";
    const title = document.createElement("strong");
    title.textContent = `死信 #${dlq.id} · ${dlq.kind}`;
    titleWrap.append(title, makeBadge(`报告 #${dlq.reportId}`, "neutral"));
    if (dlq.jobId) {
      titleWrap.append(makeBadge(`Job #${dlq.jobId}`, "danger"));
    }

    const retryBtn = document.createElement("button");
    retryBtn.type = "button";
    retryBtn.className = "primary btn-sm";
    retryBtn.textContent = "重试入队";
    retryBtn.addEventListener("click", async () => {
      retryBtn.disabled = true;
      els.dlqActionState.textContent = `正在将死信 #${dlq.id} 重新入队...`;
      try {
        const res = await api(`/api/admin/dead-letters/${dlq.id}/retry`, { method: "POST" });
        const job = await res.json();
        els.dlqActionState.textContent = `死信 #${dlq.id} 已重置 Job #${job.id} 为 ${job.status} 并写入审计日志`;
      } catch (error) {
        els.dlqActionState.textContent = `重试失败：${error.message}`;
        retryBtn.disabled = false;
        return;
      }
      try {
        await loadAdminDashboard();
      } catch (refreshError) {
        els.dlqActionState.textContent += `（列表刷新失败：${refreshError.message}）`;
        retryBtn.disabled = false;
      }
    });

    head.append(titleWrap, retryBtn);

    const reason = document.createElement("p");
    reason.textContent = `失败原因：${dlq.reason || "-"}`;
    const meta = document.createElement("small");
    meta.textContent = `时间 ${displayTime(dlq.createdAt)} · Payload ${dlq.payload || "{}"}`;

    card.append(head, reason, meta);
    els.deadLetters.append(card);
  }
}

function renderToolJobs(jobs) {
  const statusFilter = state.jobStatusFilter;
  const filtered = statusFilter === "ALL"
    ? jobs
    : jobs.filter((job) => (job.status || "").toUpperCase() === statusFilter);
  els.jobsSummary.textContent =
    statusFilter === "ALL" ? `${jobs.length} 个任务` : `筛选 ${statusFilter}：${filtered.length}/${jobs.length} 个`;
  els.toolJobs.innerHTML = "";
  if (!filtered.length) {
    els.toolJobs.innerHTML = `<div class="empty small"><strong>暂无匹配工具任务</strong><p>${jobs.length ? "可切换任务状态查看全部 Outbox 任务。" : "生成心理报告后，Excel 台账、建档与预警任务会进入 Outbox 队列。"}</p></div>`;
    return;
  }
  for (const job of filtered) {
    const card = document.createElement("article");
    card.className = "ops-card";

    const head = document.createElement("div");
    head.className = "case-head";
    const titleWrap = document.createElement("div");
    titleWrap.className = "inline-badges";
    const title = document.createElement("strong");
    title.textContent = `Job #${job.id} · ${job.kind}`;
    titleWrap.append(
      title,
      makeBadge(job.status, statusTone(job.status)),
      makeBadge(`重试 ${job.attempts}/${job.maxAttempts}`, "neutral")
    );
    const ts = document.createElement("span");
    ts.textContent = displayTime(job.updatedAt);
    head.append(titleWrap, ts);

    const meta = document.createElement("small");
    const dep = job.dependsOnJobId ? `依赖 Job #${job.dependsOnJobId}` : "无前置依赖";
    meta.textContent = `报告 #${job.reportId} · ${dep} · 计划执行 ${displayTime(job.runAfter)}`;
    card.append(head, meta);

    if (job.lastError) {
      const err = document.createElement("p");
      err.className = "ops-error";
      err.textContent = `最近错误：${job.lastError}`;
      card.append(err);
    }
    els.toolJobs.append(card);
  }
}

function renderToolAudits(audits) {
  const statusFilter = state.auditStatusFilter;
  const filtered = statusFilter === "ALL"
    ? audits
    : audits.filter((audit) => {
        if (statusFilter === "BLOCKED") return !audit.allowed || (audit.status || "").toUpperCase() === "BLOCKED";
        return (audit.status || "").toUpperCase() === statusFilter;
      });
  els.auditsSummary.textContent =
    statusFilter === "ALL" ? `${audits.length} 条审计` : `筛选 ${statusFilter}：${filtered.length}/${audits.length} 条`;
  els.toolAudits.innerHTML = "";
  if (!filtered.length) {
    els.toolAudits.innerHTML = `<div class="empty small"><strong>暂无匹配策略审计</strong><p>${audits.length ? "可切换审计状态查看全部记录。" : "工具执行授权、拦截及死信重试都会在此留痕。"}</p></div>`;
    return;
  }
  for (const audit of filtered) {
    const card = document.createElement("article");
    card.className = audit.allowed ? "ops-card" : "ops-card ops-danger";

    const head = document.createElement("div");
    head.className = "case-head";
    const titleWrap = document.createElement("div");
    titleWrap.className = "inline-badges";
    const title = document.createElement("strong");
    title.textContent = `Audit #${audit.id} · ${audit.toolName}`;
    titleWrap.append(
      title,
      makeBadge(audit.allowed ? "AUTHORIZED" : "BLOCKED", audit.allowed ? "ok" : "danger"),
      makeBadge(audit.status, statusTone(audit.status))
    );
    const ts = document.createElement("span");
    ts.textContent = displayTime(audit.createdAt);
    head.append(titleWrap, ts);

    const reason = document.createElement("p");
    reason.textContent = `策略 ${audit.policy} · 原因：${audit.reason || "-"}`;
    const meta = document.createElement("small");
    meta.textContent = `Job #${audit.jobId ?? "-"} · 报告 #${audit.reportId ?? "-"}`;

    card.append(head, reason, meta);
    els.toolAudits.append(card);
  }
}

/* ---------- Tab 4: Knowledge Base ---------- */

async function loadKnowledgeStatus() {
  try {
    const response = await api("/api/admin/knowledge/status");
    const status = await response.json();
    const vector = status.vectorAvailable ? `向量 ${status.vectorChunks ?? 0}` : "向量降级/关闭";
    els.knowledgeState.textContent = `DB ${status.databaseChunks} 分块 · ${vector}`;
    els.tabBadgeKnowledge.textContent = String(status.databaseChunks ?? 0);
    renderKnowledgeStatusCards(status);
  } catch (error) {
    els.knowledgeState.textContent = `读取失败：${error.message}`;
  }
}

function renderKnowledgeStatusCards(status) {
  els.knowledgeStatusGrid.innerHTML = "";
  const cards = [
    {
      label: "检索链路说明",
      value: (status.retrievalOrder || []).join(" → ") || `${status.primaryRetrieval || "-"}`,
      tone: "neutral"
    },
    {
      label: "DB 分块数 / 向量分块数",
      value: `${status.databaseChunks ?? 0} / ${status.vectorChunks ?? "未索引"}`,
      tone: status.vectorAvailable ? "ok" : "warn"
    },
    {
      label: "向量健康状态",
      value: `${status.embeddingHealth || (status.vectorAvailable ? "UP" : "DOWN")}（${status.embeddingHealthDetail || (status.vectorEnabled ? "已启用" : "已禁用")}）`,
      tone: status.vectorAvailable ? "ok" : "warn"
    },
    {
      label: "是否强制要求向量",
      value: status.vectorRequired ? "是（Fail-Closed）" : "否（允许 BM25 回退）",
      tone: status.vectorRequired ? "warn" : "ok"
    },
    {
      label: "Embedding Provider / Model",
      value: `${status.embeddingProvider || "-"} / ${status.embeddingModel || "-"}`,
      tone: "neutral"
    },
    {
      label: "Embedding Endpoint",
      value: status.embeddingEndpoint || "未配置",
      tone: "neutral"
    },
    {
      label: "混合融合与主题重排",
      value: `${status.fusionAlgorithm || "weighted_rrf"} (k=${status.rrfK ?? 60}, vec=${status.rrfVectorWeight ?? "-"}, bm25=${status.rrfBm25Weight ?? "-"}) · topicRerank=${status.topicRerankEnabled ? "ON" : "OFF"} · adaptive=${status.adaptiveFusionEnabled ? "ON" : "OFF"}`,
      tone: "ok"
    },
    {
      label: "检索置信度拒答门禁",
      value: `${status.confidenceEnabled ? "已开启" : "未开启"} · failClosed=${status.confidenceFailClosed ? "ON" : "OFF"} · 校准表=${status.confidenceCalibrationLoaded ? "已加载" : "未加载"}`,
      tone: status.confidenceEnabled ? "ok" : "neutral"
    }
  ];

  if (status.vectorError || status.embeddingLastError) {
    cards.push({
      label: "最近向量/Embedding 诊断",
      value: status.vectorError || status.embeddingLastError,
      tone: "danger"
    });
  }

  for (const item of cards) {
    const card = document.createElement("article");
    card.className = `status-card tone-${item.tone}`;
    const label = document.createElement("span");
    label.className = "panel-label";
    label.textContent = item.label;
    const value = document.createElement("p");
    value.textContent = item.value;
    card.append(label, value);
    els.knowledgeStatusGrid.append(card);
  }
}

async function uploadKnowledgeFile(event) {
  event.preventDefault();
  const file = els.knowledgeFile.files?.[0];
  if (!file) {
    els.knowledgeUploadState.textContent = "请先选择文件";
    return;
  }
  const submitBtn = els.knowledgeUploadForm?.querySelector('button[type="submit"]');
  if (submitBtn) submitBtn.disabled = true;
  const data = new FormData();
  data.append("file", file);
  els.knowledgeUploadState.textContent = "正在切分入库...";
  try {
    const response = await api("/api/admin/knowledge/file", { method: "POST", body: data });
    const result = await response.json();
    els.knowledgeUploadState.textContent = `${result.source} 已入库 ${result.chunks} 个片段`;
    els.knowledgeFile.value = "";
    loadKnowledgeStatus();
  } catch (error) {
    els.knowledgeUploadState.textContent = `上传失败：${error.message}`;
  } finally {
    if (submitBtn) submitBtn.disabled = false;
  }
}

async function runKnowledgeAction(kind) {
  const isBackup = kind === "backup";
  const button = isBackup ? els.backupVector : els.rebuildVector;
  const endpoint = isBackup ? "/api/admin/knowledge/backup" : "/api/admin/knowledge/rebuild-vector";
  const original = button.textContent;
  button.disabled = true;
  els.knowledgeUploadState.textContent = isBackup ? "正在备份向量索引..." : "正在重建向量索引...";
  try {
    const response = await api(endpoint, { method: "POST" });
    const result = await response.json();
    els.knowledgeUploadState.textContent = isBackup
      ? `备份完成：${result.snapshot}`
      : `重建完成：${result.indexedChunks} 个片段`;
    loadKnowledgeStatus();
  } catch (error) {
    els.knowledgeUploadState.textContent = `操作失败：${error.message}`;
  } finally {
    button.disabled = false;
    button.textContent = original;
  }
}

/* ---------- Tab 5: Users & System Metrics ---------- */

async function loadOpsPanel() {
  const [usersRes, metricsRes] = await Promise.allSettled([
    fetchJsonPanel(`/api/admin/users?limit=${ADMIN_PAGE_LIMIT}`),
    fetchJsonPanel("/api/admin/metrics?format=json")
  ]);

  if (usersRes.status === "fulfilled") {
    state.users = usersRes.value;
    if (els.tabBadgeOps) els.tabBadgeOps.textContent = String(state.users.length);
    renderUsers(state.users);
  } else if (els.usersSummary) {
    els.usersSummary.textContent = `账号读取失败：${usersRes.reason?.message || "未知错误"}`;
  }

  if (metricsRes.status === "fulfilled") {
    renderOpsMetrics(metricsRes.value);
  } else if (els.metricsState) {
    els.metricsState.textContent = `指标读取失败：${metricsRes.reason?.message || "未知错误"}`;
  }
}

function renderOpsMetrics(snapshot) {
  if (!els.opsMetricsGrid || !els.opsRouteMetrics) return;
  const gauges = snapshot.gauges || {};
  const streams = snapshot.chatStreams || {};
  const llmCalls = snapshot.llmCalls || [];
  const llmTokens = snapshot.llmTokens || [];
  const llmLatency = snapshot.llmLatency || [];

  const totalStreams = Object.values(streams).reduce((acc, v) => acc + Number(v || 0), 0);
  const totalLlmCalls = llmCalls.reduce((acc, item) => acc + Number(item.count || 0), 0);
  const totalLlmErrors = llmCalls
    .filter((item) => item.status !== "ok")
    .reduce((acc, item) => acc + Number(item.count || 0), 0);
  const totalTokens = llmTokens.reduce((acc, item) => acc + Number(item.tokens || 0), 0);

  if (els.metricsState) {
    els.metricsState.textContent = `SSE 流 ${totalStreams} 次 · LLM 调用 ${totalLlmCalls} 次 · Tokens ${totalTokens}`;
  }

  els.opsMetricsGrid.innerHTML = "";
  const cards = [
    {
      label: "Outbox 待执行 / 运行中",
      value: `${gauges.tool_queue_pending ?? 0} PENDING · ${gauges.tool_queue_running ?? 0} RUNNING`,
      tone: (gauges.tool_queue_pending || 0) > 10 ? "warn" : "ok"
    },
    {
      label: "Outbox 死信 / DEAD 任务",
      value: `${gauges.tool_dead_letters_total ?? 0} DLQ · ${gauges.tool_queue_dead ?? 0} DEAD`,
      tone: (gauges.tool_dead_letters_total || 0) > 0 ? "danger" : "ok"
    },
    {
      label: "对话流结果统计（SSE）",
      value: Object.keys(streams).length
        ? Object.entries(streams).map(([k, v]) => `${k}=${v}`).join(" · ")
        : "尚无流式会话记录",
      tone: (streams.error || 0) > 0 ? "warn" : "ok"
    },
    {
      label: "LLM 调用 / Tokens / 异常",
      value: `${totalLlmCalls} 次调用 · ${totalTokens} Tokens · ${totalLlmErrors} 异常`,
      tone: totalLlmErrors > 0 ? "warn" : "neutral"
    }
  ];

  for (const item of cards) {
    const card = document.createElement("article");
    card.className = `status-card tone-${item.tone}`;
    const label = document.createElement("span");
    label.className = "panel-label";
    label.textContent = item.label;
    const value = document.createElement("p");
    value.textContent = item.value;
    card.append(label, value);
    els.opsMetricsGrid.append(card);
  }

  els.opsRouteMetrics.innerHTML = "";
  const routeGroups = Object.entries(snapshot.httpLatencyByGroup || {});
  if (!routeGroups.length && !llmLatency.length) {
    els.opsRouteMetrics.innerHTML = `<div class="empty small"><strong>暂无延迟采样</strong><p>接口调用后这里会显示各路由分组平均延迟与 LLM 耗时。</p></div>`;
    return;
  }
  for (const [group, stat] of routeGroups) {
    const card = document.createElement("article");
    card.className = "ops-card";
    const head = document.createElement("div");
    head.className = "case-head";
    const left = document.createElement("div");
    left.className = "inline-badges";
    const name = document.createElement("strong");
    name.textContent = group;
    left.append(name, makeBadge(`${stat.count} req`, "neutral"), makeBadge(`avg ${stat.avgMs} ms`, stat.avgMs > 1500 ? "warn" : "ok"));
    head.append(left);
    card.append(head);
    els.opsRouteMetrics.append(card);
  }
  for (const item of llmLatency) {
    const card = document.createElement("article");
    card.className = "ops-card";
    const head = document.createElement("div");
    head.className = "case-head";
    const left = document.createElement("div");
    left.className = "inline-badges";
    const name = document.createElement("strong");
    name.textContent = `LLM · ${item.provider} / ${item.model}`;
    left.append(name, makeBadge(`${item.count} calls`, "neutral"), makeBadge(`avg ${item.avgMs} ms`, "ok"));
    head.append(left);
    card.append(head);
    els.opsRouteMetrics.append(card);
  }
}

async function downloadPrometheusMetrics() {
  if (els.downloadPromMetrics) els.downloadPromMetrics.disabled = true;
  try {
    const response = await api("/api/admin/metrics");
    const text = await response.text();
    const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "careharbor-metrics.prom";
    document.body.append(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  } catch (error) {
    if (els.metricsState) els.metricsState.textContent = `导出失败：${error.message}`;
  } finally {
    if (els.downloadPromMetrics) els.downloadPromMetrics.disabled = false;
  }
}

function renderUsers(users) {
  if (!els.usersList || !els.usersSummary) return;
  els.usersSummary.textContent = `${users.length} 个账号`;
  els.usersList.innerHTML = "";
  if (!users.length) {
    els.usersList.innerHTML = `<div class="empty small"><strong>暂无账号</strong><p>可在右侧新建学生或辅导员账号。</p></div>`;
    return;
  }
  for (const user of users) {
    const card = document.createElement("article");
    card.className = "ops-card";
    const head = document.createElement("div");
    head.className = "case-head";
    const left = document.createElement("div");
    left.className = "inline-badges";
    const name = document.createElement("strong");
    name.textContent = `${user.displayName || user.username} (@${user.username})`;
    left.append(name);
    for (const role of user.roles || []) {
      left.append(makeBadge(role, role === "ROLE_ADMIN" ? "warn" : "ok"));
    }
    const ts = document.createElement("span");
    ts.textContent = displayTime(user.createdAt);
    head.append(left, ts);
    const meta = document.createElement("small");
    meta.textContent = `账号 ID #${user.id}`;
    card.append(head, meta);
    els.usersList.append(card);
  }
}

async function submitCreateUser(event) {
  event.preventDefault();
  const username = els.newUserUsername?.value.trim() || "";
  const displayName = els.newUserDisplayName?.value.trim() || "";
  const password = els.newUserPassword?.value || "";
  const role = els.newUserRole?.value || "student";
  if (els.createUserSubmit) els.createUserSubmit.disabled = true;
  if (els.createUserState) els.createUserState.textContent = "正在创建账号...";
  try {
    const response = await api("/api/admin/users", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, displayName, password, role })
    });
    const created = await response.json();
    els.createUserForm?.reset();
    if (els.createUserState) {
      els.createUserState.textContent = `账号 @${created.username}（${created.displayName}）创建成功。`;
    }
    await loadOpsPanel();
  } catch (error) {
    if (els.createUserState) els.createUserState.textContent = `创建失败：${error.message}`;
  } finally {
    if (els.createUserSubmit) els.createUserSubmit.disabled = false;
  }
}

/* ---------- Password Change Dialog ---------- */

function openPasswordDialog() {
  if (!els.passwordDialog) return;
  els.passwordForm?.reset();
  if (els.passwordStatus) els.passwordStatus.textContent = "";
  if (typeof els.passwordDialog.showModal === "function") {
    els.passwordDialog.showModal();
  } else {
    els.passwordDialog.setAttribute("open", "");
  }
  els.currentPasswordInput?.focus();
}

function closePasswordModal() {
  if (!els.passwordDialog) return;
  if (typeof els.passwordDialog.close === "function") {
    els.passwordDialog.close();
  } else {
    els.passwordDialog.removeAttribute("open");
  }
}

async function submitPasswordChange(event) {
  event.preventDefault();
  const currentPassword = els.currentPasswordInput?.value || "";
  const newPassword = els.newPasswordInput?.value || "";
  const confirmPassword = els.confirmPasswordInput?.value || "";
  if (newPassword !== confirmPassword) {
    if (els.passwordStatus) els.passwordStatus.textContent = "两次输入的新密码不一致";
    return;
  }
  if (els.submitPasswordBtn) els.submitPasswordBtn.disabled = true;
  if (els.passwordStatus) els.passwordStatus.textContent = "正在更新密码...";
  try {
    const response = await api("/api/auth/change-password", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ currentPassword, newPassword })
    });
    const data = await response.json();
    const existing = readAuth() || {};
    if (data.accessToken) {
      saveAuth({ ...existing, token: data.accessToken });
    }
    if (els.passwordStatus) els.passwordStatus.textContent = "密码已修改，旧登录令牌已自动吊销。";
    setTimeout(() => closePasswordModal(), 800);
  } catch (error) {
    if (els.passwordStatus) els.passwordStatus.textContent = `修改失败：${error.message || "请检查输入"}`;
  } finally {
    if (els.submitPasswordBtn) els.submitPasswordBtn.disabled = false;
  }
}

async function logout() {
  if (state.conversationController) state.conversationController.abort();
  const auth = readAuth();
  clearAuth();
  if (auth?.token) {
    try {
      await fetch("/api/auth/logout", {
        method: "POST",
        headers: { Authorization: `Bearer ${auth.token}` },
        keepalive: true
      });
    } catch {
      // Ignore network errors while exiting.
    }
  }
  window.location.assign("/");
}

function bindFilterBar(container, attr, onChange) {
  if (!container) return;
  container.addEventListener("click", (event) => {
    const button = event.target.closest(".filter-pill");
    if (!button) return;
    const value = button.dataset[attr] || "ALL";
    for (const pill of container.querySelectorAll(".filter-pill")) {
      pill.classList.toggle("active", pill === button);
    }
    onChange(value);
  });
}

for (const btn of els.tabButtons) {
  btn.addEventListener("click", () => {
    switchTab(btn.dataset.tab);
    if (btn.dataset.tab === "ops") loadOpsPanel();
  });
}
bindFilterBar(els.reportRiskFilters, "risk", (risk) => {
  state.reportRiskFilter = risk;
  renderReports(state.reports);
});
bindFilterBar(els.caseStatusFilters, "value", (status) => {
  state.caseStatusFilter = status;
  renderCases(state.cases);
});
if (els.caseSearchInput) {
  els.caseSearchInput.addEventListener("input", () => {
    state.caseSearch = els.caseSearchInput.value || "";
    renderCases(state.cases);
  });
}
bindFilterBar(els.traceRiskFilters, "risk", (risk) => {
  state.traceRiskFilter = risk;
  renderTraces(state.traces);
});
bindFilterBar(els.traceIntentFilters, "value", (intent) => {
  state.traceIntentFilter = intent;
  renderTraces(state.traces);
});
if (els.traceOverrideToggle) {
  els.traceOverrideToggle.addEventListener("click", () => {
    state.traceOverrideOnly = !state.traceOverrideOnly;
    els.traceOverrideToggle.classList.toggle("active", state.traceOverrideOnly);
    els.traceOverrideToggle.setAttribute("aria-pressed", String(state.traceOverrideOnly));
    renderTraces(state.traces);
  });
}
if (els.traceSearchInput) {
  els.traceSearchInput.addEventListener("input", () => {
    state.traceSearch = els.traceSearchInput.value || "";
    renderTraces(state.traces);
  });
}
bindFilterBar(els.jobStatusFilters, "value", (status) => {
  state.jobStatusFilter = status;
  renderToolJobs(state.jobs);
});
bindFilterBar(els.auditStatusFilters, "value", (status) => {
  state.auditStatusFilter = status;
  renderToolAudits(state.audits);
});

if (els.changePasswordBtn) els.changePasswordBtn.addEventListener("click", openPasswordDialog);
if (els.closePasswordDialog) els.closePasswordDialog.addEventListener("click", closePasswordModal);
if (els.cancelPasswordBtn) els.cancelPasswordBtn.addEventListener("click", closePasswordModal);
if (els.passwordForm) els.passwordForm.addEventListener("submit", submitPasswordChange);
if (els.createUserForm) els.createUserForm.addEventListener("submit", submitCreateUser);
if (els.downloadPromMetrics) els.downloadPromMetrics.addEventListener("click", downloadPrometheusMetrics);

els.switchAccount.addEventListener("click", logout);
els.refreshAdmin.addEventListener("click", () => {
  loadAgentStatus();
  loadAdminDashboard();
  loadKnowledgeStatus();
  loadOpsPanel();
});
els.downloadExcel.addEventListener("click", downloadExcelLedger);
els.knowledgeUploadForm.addEventListener("submit", uploadKnowledgeFile);
els.rebuildVector.addEventListener("click", () => runKnowledgeAction("rebuild"));
els.backupVector.addEventListener("click", () => runKnowledgeAction("backup"));

checkHealth();
loadProfile().then((profile) => {
  if (!profile) return;
  loadAgentStatus();
  loadAdminDashboard();
  loadKnowledgeStatus();
  loadOpsPanel();
});
