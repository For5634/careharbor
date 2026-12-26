const AUTH_KEY = "careharbor.auth";

const els = {
  serviceState: document.querySelector("#serviceState"),
  modelState: document.querySelector("#modelState"),
  loginForm: document.querySelector("#loginForm"),
  username: document.querySelector("#username"),
  password: document.querySelector("#password"),
  loginState: document.querySelector("#loginState"),
  demoQuickLogin: document.querySelector("#demoQuickLogin"),
  demoStudentBtn: document.querySelector("#demoStudentBtn"),
  demoAdminBtn: document.querySelector("#demoAdminBtn")
};

function authHeader(token) {
  return `Bearer ${token}`;
}

function isAdmin(profile) {
  return profile.roles?.some((role) => role.authority === "ROLE_ADMIN");
}

function setPill(el, text, tone = "ok") {
  if (!el) return;
  el.textContent = text;
  el.className = `pill ${tone}`;
}

async function api(path, token, options = {}) {
  const headers = { ...(options.headers || {}), Authorization: authHeader(token) };
  const response = await fetch(path, { ...options, headers });
  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || `${response.status} ${response.statusText}`);
  }
  return response;
}

function saveAuth(token, profile) {
  sessionStorage.setItem(AUTH_KEY, JSON.stringify({
    token,
    username: profile.username,
    displayName: profile.displayName,
    roles: profile.roles || []
  }));
}

function readAuth() {
  try {
    return JSON.parse(sessionStorage.getItem(AUTH_KEY) || "null");
  } catch {
    return null;
  }
}

function routeProfile(profile) {
  window.location.assign(isAdmin(profile) ? "/admin.html" : "/student.html");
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

async function resumeExistingLogin() {
  const auth = readAuth();
  if (!auth?.token) {
    setPill(els.modelState, "登录后读取", "warn");
    return;
  }
  try {
    const response = await api("/api/profile", auth.token);
    const profile = await response.json();
    saveAuth(auth.token, profile);
    routeProfile(profile);
  } catch {
    sessionStorage.removeItem(AUTH_KEY);
    setPill(els.modelState, "登录后读取", "warn");
  }
}

let loginInFlight = false;

function setLoginDisabled(disabled) {
  const submitBtn = els.loginForm?.querySelector('button[type="submit"]');
  if (submitBtn) submitBtn.disabled = disabled;
  if (els.demoStudentBtn) els.demoStudentBtn.disabled = disabled;
  if (els.demoAdminBtn) els.demoAdminBtn.disabled = disabled;
}

async function submitLogin(username, password) {
  if (loginInFlight) return;
  loginInFlight = true;
  setLoginDisabled(true);
  els.loginState.textContent = "正在登录...";
  try {
    const response = await fetch("/api/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, password })
    });
    if (!response.ok) {
      let detail = "";
      try {
        const body = await response.json();
        detail = body.detail || JSON.stringify(body);
      } catch {
        detail = await response.text();
      }
      throw new Error(detail || `${response.status} ${response.statusText}`);
    }
    const session = await response.json();
    saveAuth(session.accessToken, session.profile);
    els.loginState.textContent = "登录成功，正在进入工作台";
    routeProfile(session.profile);
  } catch (error) {
    sessionStorage.removeItem(AUTH_KEY);
    els.loginState.textContent = `登录失败：${error.message}`;
  } finally {
    loginInFlight = false;
    setLoginDisabled(false);
  }
}

async function login(event) {
  event.preventDefault();
  await submitLogin(els.username.value.trim(), els.password.value);
}

async function loadDemoInfo() {
  if (!els.demoQuickLogin) return;
  try {
    const response = await fetch("/api/demo/info");
    if (!response.ok) return;
    const info = await response.json();
    if (info?.enabled !== true || !info.accounts) return;
    els.demoQuickLogin.hidden = false;
    if (els.demoStudentBtn && info.accounts.student) {
      els.demoStudentBtn.addEventListener("click", () => {
        els.username.value = info.accounts.student.username;
        els.password.value = info.accounts.student.password;
        submitLogin(info.accounts.student.username, info.accounts.student.password);
      });
    }
    if (els.demoAdminBtn && info.accounts.admin) {
      els.demoAdminBtn.addEventListener("click", () => {
        els.username.value = info.accounts.admin.username;
        els.password.value = info.accounts.admin.password;
        submitLogin(info.accounts.admin.username, info.accounts.admin.password);
      });
    }
  } catch {
    // Keep demo quick login hidden on network failure.
  }
}

els.loginForm.addEventListener("submit", login);
checkHealth();
resumeExistingLogin();
loadDemoInfo();
