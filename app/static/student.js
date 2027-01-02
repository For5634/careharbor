const AUTH_KEY = "careharbor.auth";
const ACTIVE_SESSION_KEY = "careharbor.student.activeSession";

const state = {
  sessionId: null,
  sessions: [],
  sessionLoadSeq: 0,
  sending: false,
  abortController: null,
  profile: null,
  modelName: "mock"
};

const els = {
  serviceState: document.querySelector("#serviceState"),
  modelState: document.querySelector("#modelState"),
  activeAccount: document.querySelector("#activeAccount"),
  changePasswordBtn: document.querySelector("#changePasswordBtn"),
  switchAccount: document.querySelector("#switchAccount"),
  sessionList: document.querySelector("#sessionList"),
  messages: document.querySelector("#messages"),
  chatForm: document.querySelector("#chatForm"),
  messageInput: document.querySelector("#messageInput"),
  sendButton: document.querySelector("#sendButton"),
  stopButton: document.querySelector("#stopButton"),
  newSession: document.querySelector("#newSession"),
  sessionBadge: document.querySelector("#sessionBadge"),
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
  sessionStorage.removeItem(ACTIVE_SESSION_KEY);
}

function setActiveSession(sessionId) {
  state.sessionId = sessionId || null;
  if (state.sessionId) {
    sessionStorage.setItem(ACTIVE_SESSION_KEY, state.sessionId);
  } else {
    sessionStorage.removeItem(ACTIVE_SESSION_KEY);
  }
  renderSessionList();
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
    if (response.status === 401) logout();
    let detail = "";
    try {
      const data = await response.json();
      detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail || data);
    } catch {
      detail = await response.text();
    }
    throw Object.assign(new Error(detail || "请求未完成"), { status: response.status });
  }
  return response;
}

function setPill(el, text, tone = "ok") {
  if (!el) return;
  el.textContent = text;
  el.className = `pill ${tone}`;
}

function isAdmin(profile) {
  return profile.roles?.some((role) => role.authority === "ROLE_ADMIN");
}

function displayModel(model) {
  return (model || "").includes("careharbor-qwen2.5-7b-ft") ? "微调 Qwen2.5-7B" : model;
}

function displayTime(iso) {
  if (!iso) return "";
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return "";
  return dt.toLocaleString("zh-CN", { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" });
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
    if (isAdmin(profile)) {
      window.location.replace("/admin.html");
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
  } catch {
    setPill(els.modelState, "状态读取失败", "warn");
  }
}

function renderSessionList() {
  if (!els.sessionList) return;
  els.sessionList.innerHTML = "";
  if (!state.sessions.length) {
    const hint = document.createElement("p");
    hint.className = "hint";
    hint.textContent = "暂无历史会话";
    els.sessionList.append(hint);
    return;
  }
  for (const item of state.sessions) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "session-item";
    btn.dataset.sessionId = item.sessionId;
    if (item.sessionId === state.sessionId) {
      btn.classList.add("active");
    }
    const title = document.createElement("strong");
    title.textContent = item.title || "心理陪伴会话";
    const meta = document.createElement("small");
    meta.textContent = `${item.messageCount || 0} 条消息 · ${displayTime(item.updatedAt)}`;
    btn.append(title, meta);
    btn.addEventListener("click", () => {
      if (state.sending || item.sessionId === state.sessionId) return;
      openSession(item.sessionId);
    });
    els.sessionList.append(btn);
  }
}

async function loadSessions({ restoreActive = false } = {}) {
  try {
    const response = await api("/api/sessions/me?limit=20");
    state.sessions = await response.json();
    renderSessionList();
    if (restoreActive) {
      const savedId = sessionStorage.getItem(ACTIVE_SESSION_KEY);
      if (savedId && state.sessions.some((s) => s.sessionId === savedId)) {
        await openSession(savedId);
      }
    }
  } catch {
    // Keep student chat usable even if session list fails transiently.
  }
}

async function openSession(sessionId) {
  const seq = ++state.sessionLoadSeq;
  setPill(els.sessionBadge, "加载会话中", "warn");
  try {
    const response = await api(`/api/sessions/me/${encodeURIComponent(sessionId)}`);
    const detail = await response.json();
    if (seq !== state.sessionLoadSeq) return;
    setActiveSession(detail.sessionId);
    els.messages.innerHTML = "";
    if (!detail.messages?.length) {
      els.messages.innerHTML = `<div class="empty"><strong>会话已恢复</strong><p>可以继续在这里倾诉。</p></div>`;
    } else {
      for (const msg of detail.messages) {
        const role = (msg.role || "").toUpperCase() === "USER" ? "user" : "assistant";
        addMessage(role, msg.content || "");
      }
    }
    setPill(els.sessionBadge, "READY");
  } catch {
    if (seq !== state.sessionLoadSeq) return;
    setPill(els.sessionBadge, "会话加载失败", "warn");
  }
}

function clearWelcome() {
  const empty = els.messages.querySelector(".empty");
  if (empty) empty.remove();
}

function isNearBottom(container) {
  return container.scrollHeight - container.scrollTop - container.clientHeight <= 84;
}

function appendInlineMarkdown(parent, text) {
  const tokenRe = /(\*\*([^*]+)\*\*|`([^`]+)`|\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)|\*([^*]+)\*)/g;
  let lastIndex = 0;
  let match;
  while ((match = tokenRe.exec(text)) !== null) {
    if (match.index > lastIndex) {
      parent.append(document.createTextNode(text.slice(lastIndex, match.index)));
    }
    if (match[2] !== undefined) {
      const strong = document.createElement("strong");
      strong.textContent = match[2];
      parent.append(strong);
    } else if (match[3] !== undefined) {
      const code = document.createElement("code");
      code.className = "md-inline-code";
      code.textContent = match[3];
      parent.append(code);
    } else if (match[4] !== undefined && match[5] !== undefined) {
      const link = document.createElement("a");
      link.textContent = match[4];
      link.href = match[5];
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.className = "md-link";
      parent.append(link);
    } else if (match[6] !== undefined) {
      const em = document.createElement("em");
      em.textContent = match[6];
      parent.append(em);
    }
    lastIndex = tokenRe.lastIndex;
  }
  if (lastIndex < text.length) {
    parent.append(document.createTextNode(text.slice(lastIndex)));
  }
}

function renderAssistantMarkdown(container, content) {
  container.replaceChildren();
  const text = String(content || "").replace(/\r\n/g, "\n").replace(/\r/g, "\n");
  if (!text) return;

  const lines = text.split("\n");
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];

    // Fenced code block
    if (line.trimStart().startsWith("```")) {
      const codeLines = [];
      i += 1;
      while (i < lines.length && !lines[i].trimStart().startsWith("```")) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length) i += 1;
      const pre = document.createElement("pre");
      pre.className = "md-code";
      const code = document.createElement("code");
      code.textContent = codeLines.join("\n");
      pre.append(code);
      container.append(pre);
      continue;
    }

    if (!line.trim()) {
      i += 1;
      continue;
    }

    // Headings (# / ## / ###)
    const headingMatch = line.match(/^(#{1,4})\s+(.+)$/);
    if (headingMatch) {
      const h = document.createElement(headingMatch[1].length <= 2 ? "h3" : "h4");
      h.className = "md-heading";
      appendInlineMarkdown(h, headingMatch[2].trim());
      container.append(h);
      i += 1;
      continue;
    }

    // Blockquote
    if (/^\s*>\s?/.test(line)) {
      const quoteLines = [];
      while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
        quoteLines.push(lines[i].replace(/^\s*>\s?/, ""));
        i += 1;
      }
      const bq = document.createElement("blockquote");
      bq.className = "md-quote";
      appendInlineMarkdown(bq, quoteLines.join("\n"));
      container.append(bq);
      continue;
    }

    // Unordered list
    if (/^\s*[-*•]\s+/.test(line)) {
      const ul = document.createElement("ul");
      ul.className = "md-list";
      while (i < lines.length && /^\s*[-*•]\s+/.test(lines[i])) {
        const li = document.createElement("li");
        appendInlineMarkdown(li, lines[i].replace(/^\s*[-*•]\s+/, ""));
        ul.append(li);
        i += 1;
      }
      container.append(ul);
      continue;
    }

    // Ordered list
    if (/^\s*\d+[.)]\s+/.test(line)) {
      const ol = document.createElement("ol");
      ol.className = "md-list";
      while (i < lines.length && /^\s*\d+[.)]\s+/.test(lines[i])) {
        const li = document.createElement("li");
        appendInlineMarkdown(li, lines[i].replace(/^\s*\d+[.)]\s+/, ""));
        ol.append(li);
        i += 1;
      }
      container.append(ol);
      continue;
    }

    // Paragraph lines until blank line or structural marker
    const paraLines = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !lines[i].trimStart().startsWith("```") &&
      !/^(#{1,4})\s+/.test(lines[i]) &&
      !/^\s*>\s?/.test(lines[i]) &&
      !/^\s*[-*•]\s+/.test(lines[i]) &&
      !/^\s*\d+[.)]\s+/.test(lines[i])
    ) {
      paraLines.push(lines[i]);
      i += 1;
    }
    const p = document.createElement("p");
    p.className = "md-p";
    paraLines.forEach((pLine, idx) => {
      if (idx > 0) p.append(document.createElement("br"));
      appendInlineMarkdown(p, pLine);
    });
    container.append(p);
  }
}

function addMessage(role, content) {
  clearWelcome();
  const row = document.createElement("article");
  row.className = `message ${role}`;
  row.innerHTML = `
    <div class="message-role">${role === "user" ? "我" : "CareHarbor"}</div>
    <div class="bubble"></div>
  `;
  const bubble = row.querySelector(".bubble");
  if (role === "assistant") {
    bubble.classList.add("markdown-body");
    renderAssistantMarkdown(bubble, content);
  } else {
    bubble.textContent = content;
  }
  els.messages.append(row);
  els.messages.scrollTop = els.messages.scrollHeight;
  return { row, bubble };
}

function parseSse(buffer, onEvent, flush = false) {
  const normalized = buffer.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
  const parts = normalized.split("\n\n");
  const rest = flush ? "" : parts.pop();
  for (const part of parts) {
    if (!part.trim()) continue;
    const dataLines = part
      .split("\n")
      .filter((line) => line.startsWith("data:"))
      .map((line) => {
        const value = line.slice(5);
        return value.startsWith(" ") ? value.slice(1) : value;
      });
    if (!dataLines.length) continue;
    const payload = dataLines.join("\n").trim();
    if (!payload) continue;
    try {
      onEvent(JSON.parse(payload));
    } catch {
      // Ignore malformed SSE frame instead of breaking the whole stream.
    }
  }
  return rest;
}

function createRequestId() {
  if (typeof globalThis.crypto?.randomUUID === "function") {
    return globalThis.crypto.randomUUID();
  }
  if (typeof globalThis.crypto?.getRandomValues === "function") {
    const bytes = new Uint8Array(16);
    globalThis.crypto.getRandomValues(bytes);
    return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
  }
  return `req_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;
}

async function sendMessage(event) {
  event.preventDefault();
  if (state.sending) return;
  const message = els.messageInput.value.trim();
  if (!message) return;
  if (Array.from(message).length > 8000) {
    setPill(els.sessionBadge, "消息超过 8000 字，请分开发送", "danger");
    return;
  }
  const controller = new AbortController();
  state.sending = true;
  state.abortController = controller;
  els.sendButton.disabled = true;
  if (els.stopButton) els.stopButton.hidden = false;
  setPill(els.sessionBadge, "THINKING", "warn");
  els.messageInput.value = "";
  const userEntry = addMessage("user", message);
  const assistantEntry = addMessage("assistant", "");
  const assistant = assistantEntry.bubble;
  let raw = "";
  let streamFailed = false;
  let completed = false;
  let renderPending = false;

  const flushRender = () => {
    renderPending = false;
    const stickBottom = isNearBottom(els.messages);
    renderAssistantMarkdown(assistant, raw);
    if (stickBottom) {
      els.messages.scrollTop = els.messages.scrollHeight;
    }
  };

  const scheduleRender = () => {
    if (renderPending) return;
    renderPending = true;
    requestAnimationFrame(flushRender);
  };

  const handleEvent = (eventData) => {
    if (eventData.type === "done") completed = true;
    if (eventData.type === "meta" && eventData.sessionId) setActiveSession(eventData.sessionId);
    if (eventData.type === "token") {
      raw += eventData.content || "";
      scheduleRender();
    }
    if (eventData.type === "error") {
      streamFailed = true;
      const errText = eventData.message || "本轮服务异常，请稍后重试。";
      raw = raw ? `${raw}\n\n[提示：${errText}]` : errText;
      flushRender();
      setPill(els.sessionBadge, "ERROR", "danger");
    }
  };

  try {
    const response = await api("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sessionId: state.sessionId, message, requestId: createRequestId() }),
      signal: controller.signal
    });
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        buffer += decoder.decode();
        parseSse(buffer, handleEvent, true);
        break;
      }
      buffer += decoder.decode(value, { stream: true });
      buffer = parseSse(buffer, handleEvent, false);
    }
    flushRender();
    if (!streamFailed) setPill(els.sessionBadge, completed ? "DONE" : "连接中断", completed ? "ok" : "danger");
    loadSessions({ restoreActive: false });
  } catch (error) {
    if (error.name === "AbortError") {
      if (!raw) raw = "已停止本次生成。";
      flushRender();
      setPill(els.sessionBadge, "已停止", "warn");
    } else if (error.status === 422) {
      userEntry.row.remove();
      assistantEntry.row.remove();
      els.messageInput.value = message;
      setPill(els.sessionBadge, "消息格式有误，请修改后重试", "danger");
    } else {
      const fallback = "连接中断，请稍后重试。";
      raw = raw ? `${raw}\n\n[提示：${fallback}]` : fallback;
      flushRender();
      setPill(els.sessionBadge, "ERROR", "danger");
    }
  } finally {
    state.sending = false;
    state.abortController = null;
    els.sendButton.disabled = false;
    if (els.stopButton) els.stopButton.hidden = true;
  }
}

function stopGeneration() {
  if (state.abortController) {
    state.abortController.abort();
  }
}

function resetSession() {
  if (state.sending) return;
  setActiveSession(null);
  els.messages.innerHTML = `<div class="empty"><strong>新会话已开始</strong><p>你可以继续输入新的问题。</p></div>`;
  setPill(els.sessionBadge, "READY");
}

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
  if (state.abortController) state.abortController.abort();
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

document.querySelectorAll("[data-quick]").forEach((button) => {
  button.addEventListener("click", () => {
    els.messageInput.value = button.dataset.quick;
    els.messageInput.focus();
  });
});
els.chatForm.addEventListener("submit", sendMessage);
els.messageInput.addEventListener("keydown", (event) => {
  if (
    event.key === "Enter" &&
    !event.shiftKey &&
    !event.ctrlKey &&
    !event.metaKey &&
    !event.altKey &&
    !event.isComposing &&
    event.keyCode !== 229
  ) {
    event.preventDefault();
    if (!state.sending && els.messageInput.value.trim()) {
      els.chatForm.requestSubmit();
    }
  }
});
if (els.stopButton) els.stopButton.addEventListener("click", stopGeneration);
els.newSession.addEventListener("click", resetSession);
if (els.changePasswordBtn) els.changePasswordBtn.addEventListener("click", openPasswordDialog);
if (els.closePasswordDialog) els.closePasswordDialog.addEventListener("click", closePasswordModal);
if (els.cancelPasswordBtn) els.cancelPasswordBtn.addEventListener("click", closePasswordModal);
if (els.passwordForm) els.passwordForm.addEventListener("submit", submitPasswordChange);
els.switchAccount.addEventListener("click", logout);

checkHealth();
loadProfile().then((profile) => {
  if (!profile) return;
  loadAgentStatus();
  loadSessions({ restoreActive: true });
});
